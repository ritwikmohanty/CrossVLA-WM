"""Checks the facts the robot schemas assume, against the real datasets, backbone and simulators.

python scripts/probe.py --out results   ->  results/probe.json, results/probe_frames.png
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from crossvla.data.lerobot_source import episode_tasks, open_dataset, select_episodes
from crossvla.embodiment.schema import EmbodimentSchema

ROBOTS = ["configs/robots/franka_libero.yaml", "configs/robots/sawyer_metaworld.yaml"]


def probe_dataset(schema: EmbodimentSchema) -> tuple[dict, dict]:
    from huggingface_hub import HfApi

    repo, revision = schema.data["repo_id"], schema.data.get("revision")
    tasks = episode_tasks(schema)
    instructions = [t["instruction"] for t in schema.data["tasks"]]
    chosen = select_episodes(tasks, instructions)
    per_task = {t: sum(1 for i in chosen.values() if i == t) for t in instructions}

    ds = open_dataset(schema, sorted(chosen)[:200])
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


def probe_env_isolated(path: str, out: Path) -> tuple[dict, dict]:
    """probe_env in a child process: a crash in the simulator's native rendering code (a segfault kills the
    process) is recorded with its native traceback instead of losing the whole probe."""
    env = dict(os.environ)
    if sys.platform == "linux":  # headless GPU rendering; PyOpenGL must use the same platform as MuJoCo
        env.setdefault("MUJOCO_GL", "egl")
        env.setdefault("PYOPENGL_PLATFORM", env["MUJOCO_GL"])
    cmd = [sys.executable, "-X", "faulthandler", __file__, "--env", path, "--out", str(out)]
    proc = subprocess.run(cmd, env=env, input="N\n", capture_output=True, text=True)  # "N": LIBERO's first-run prompt
    name = EmbodimentSchema.load(path).name
    if proc.returncode != 0:
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-40:]
        return {"error": f"exit code {proc.returncode}", "gl": {k: env.get(k) for k in ("MUJOCO_GL", "PYOPENGL_PLATFORM")},
                "log_tail": tail}, {}
    frames = dict(np.load(out / f"env_{name}.npz"))
    return json.loads((out / f"env_{name}.json").read_text()), frames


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
    parser.add_argument("--env", help="internal: probe one robot's simulator (run in a child process)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    if args.env:
        schema = EmbodimentSchema.load(args.env)
        report, frames = probe_env(schema)
        (out / f"env_{schema.name}.json").write_text(json.dumps(report, indent=2))
        np.savez(out / f"env_{schema.name}.npz", **frames)
        return

    def save() -> None:  # after every step, so a later failure keeps what was learned
        (out / "probe.json").write_text(json.dumps(report, indent=2))

    report, rows = {}, []
    for path in ROBOTS:
        schema = EmbodimentSchema.load(path)
        report[schema.name] = {}
        report[schema.name]["dataset"], data_frames = probe_dataset(schema)
        save()
        report[schema.name]["env"], env_frames = probe_env_isolated(path, out)
        save()
        rows += [(f"{schema.name}/{cam}", data_frames[cam], env_frames[cam]) for cam in data_frames if cam in env_frames]
    report["backbone"] = probe_backbone()
    save()
    if rows:
        save_frames(out / "probe_frames.png", rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
