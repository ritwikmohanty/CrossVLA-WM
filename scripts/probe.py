"""Checks the facts the robot schemas assume, against the real datasets, backbone and simulators.

python scripts/probe.py --out results   ->  results/probe.json, results/probe_frames.png
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from crossvla.data.lerobot_source import episode_tasks, select_episodes
from crossvla.embodiment.schema import EmbodimentSchema

ROBOTS = ["configs/robots/franka_libero.yaml", "configs/robots/sawyer_metaworld.yaml"]


def probe_dataset(schema: EmbodimentSchema) -> tuple[dict, dict]:
    from huggingface_hub import HfApi
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    repo, revision = schema.data["repo_id"], schema.data.get("revision")
    tasks = episode_tasks(schema)
    instructions = [t["instruction"] for t in schema.data["tasks"]]
    chosen = select_episodes(tasks, instructions)
    per_task = {t: sum(1 for i in chosen.values() if i == t) for t in instructions}

    ds = LeRobotDataset(repo, revision=revision, episodes=sorted(chosen)[:200])
    actions = torch.stack(list(ds.hf_dataset["action"])).numpy()
    first = ds[0]
    report = {
        "repo_id": repo,
        "sha": HfApi().dataset_info(repo, revision=revision or "main").sha,
        "codebase_revision": ds.revision,
        "fps": ds.fps,
        "features": {k: v["shape"] for k, v in ds.features.items()},
        "all_task_strings": sorted(set(tasks.values()))[:60],
        "episodes_per_task": per_task,
        "missing_tasks": [t for t, n in per_task.items() if n == 0],
        "action_p1_p50_p99": np.percentile(actions, [1, 50, 99], axis=0).round(4).tolist(),
        "gripper_trace_first_episode": _compress(actions[: ds.meta.episodes[sorted(chosen)[0]]["length"], -1]),
    }
    frames = {cam: (first[key].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for cam, key in schema.cameras.items()}
    return report, frames


def _compress(trace: np.ndarray) -> list:
    """Runs of the gripper command: [(value, count), ...]. Shows which sign means close."""
    runs, prev, count = [], None, 0
    for v in np.round(trace, 2):
        if v == prev:
            count += 1
        else:
            if prev is not None:
                runs.append([float(prev), count])
            prev, count = v, 1
    runs.append([float(prev), count])
    return runs


def probe_env(schema: EmbodimentSchema) -> tuple[dict, dict]:
    from crossvla.eval.envs import make_env

    report = {}
    env = make_env(schema, 0, 0)
    obs = env.reset()
    obs, done, success = env.step(np.zeros(len(schema.action)))
    report["state_shape"] = list(obs.state.shape)
    report["image_shapes"] = {k: list(v.shape) for k, v in obs.images.items()}
    report["max_steps"] = env.max_steps
    if "suite" in schema.data:
        from libero.libero import benchmark

        suite = benchmark.get_benchmark_dict()[schema.data["suite"]]()
        report["suite_task_language"] = [suite.get_task(t["env"]).language for t in schema.data["tasks"]]
        report["suite_ids_match_instructions"] = report["suite_task_language"] == [t["instruction"] for t in schema.data["tasks"]]
    return report, obs.images


def probe_backbone() -> dict:
    from crossvla.data.vision import SMOLVLM2, VisionEncoder
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(SMOLVLM2)
    enc = VisionEncoder.from_pretrained(SMOLVLM2, tokens_per_image=64)
    out = enc.features(torch.zeros(1, 3, 512, 512))
    return {
        "hidden_size": model.config.text_config.hidden_size,
        "num_lm_layers": len(model.model.text_model.layers),
        "tokens_per_512px_image": out.shape[1],
        "has_paths": all(hasattr(model.model, p) for p in ("vision_model", "connector", "text_model")),
    }


def save_frames(path: Path, rows: list[tuple[str, np.ndarray, np.ndarray]]) -> None:
    from PIL import Image

    tiles = []
    for _, data_frame, env_frame in rows:
        a = Image.fromarray(data_frame).resize((256, 256))
        b = Image.fromarray(env_frame).resize((256, 256))
        tile = Image.new("RGB", (512, 256))
        tile.paste(a, (0, 0))
        tile.paste(b, (256, 0))
        tiles.append(tile)
    sheet = Image.new("RGB", (512, 256 * len(tiles)))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, (0, 256 * i))
    sheet.save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    report, rows = {"backbone": probe_backbone()}, []
    for path in ROBOTS:
        schema = EmbodimentSchema.load(path)
        report[schema.name] = {}
        report[schema.name]["dataset"], data_frames = probe_dataset(schema)
        try:
            report[schema.name]["env"], env_frames = probe_env(schema)
            rows += [(f"{schema.name}/{cam}", data_frames[cam], env_frames[cam]) for cam in data_frames]
        except Exception as e:  # a broken simulator install should not hide the dataset facts
            report[schema.name]["env"] = {"error": repr(e)}
        (out / "probe.json").write_text(json.dumps(report, indent=2))
    save_frames(out / "probe_frames.png", rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
