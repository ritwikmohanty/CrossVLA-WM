"""Roll out a trained policy on fixed initial states and log every episode.

python scripts/evaluate.py --run runs/joint_semantic_s0_... --robot sawyer_metaworld [--tasks 0 1] [--world-model runs/world_model_...]

Writes <run>/eval/<robot>/task00.json (+ task00.npz with per-step latents). Finished tasks are skipped, so an
evaluation split across sessions or machines resumes where it stopped.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from crossvla.control.controller import Controller
from crossvla.data.vision import SMOLVLM2, VisionEncoder
from crossvla.eval.envs import make_env
from crossvla.eval.rollout import already_evaluated, run_episode
from crossvla.train import load_policy, resolve_device
from crossvla.train_world_model import load_world_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--robot", required=True)
    parser.add_argument("--tasks", type=int, nargs="*")
    parser.add_argument("--world-model", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-inits", type=int, help="first N initial states only (smoke tests)")
    args = parser.parse_args()

    device = str(resolve_device(args.device))
    policy, robots = load_policy(args.run, device)
    policy.eval()
    robot = robots[args.robot]
    tokens = policy_config(args.run)["model"]["tokens_per_image"]
    vision = VisionEncoder.from_pretrained(SMOLVLM2, tokens, device)
    world_model = load_world_model(args.world_model, device) if args.world_model else None
    inits = yaml.safe_load(Path("configs/eval/init_states.yaml").read_text())[args.robot][: args.num_inits]
    tasks = args.tasks if args.tasks is not None else range(len(robot.schema.data["tasks"]))

    out = args.run / "eval" / args.robot
    out.mkdir(parents=True, exist_ok=True)
    for t in tasks:
        path = out / f"task{t:02d}.json"
        if already_evaluated(path, args.world_model.name if args.world_model else None, inits):
            continue
        records = []
        for init in inits:
            controller = Controller(policy, robot, vision, world_model=world_model, device=device, seed=init)
            records.append(run_episode(make_env(robot.schema, t, init), controller, t, init))
            print(f"{args.robot} task {t} init {init}: success={records[-1].success} steps={records[-1].steps}", flush=True)
        latents = {f"z_now_{r.init_id}": r.z_now for r in records}
        latents |= {f"z_pred_{r.init_id}": r.z_pred for r in records if r.z_pred is not None}
        np.savez_compressed(out / f"task{t:02d}.npz", **latents)
        result = {"run": args.run.name, "robot": args.robot, "task_index": t,
                  "instruction": robot.schema.data["tasks"][t]["instruction"],
                  "world_model": args.world_model.name if args.world_model else None,
                  "episodes": [r.summary() for r in records]}
        path.write_text(json.dumps(result, indent=1))


def policy_config(run: Path) -> dict:
    return yaml.safe_load((run / "config.yaml").read_text())


if __name__ == "__main__":
    main()
