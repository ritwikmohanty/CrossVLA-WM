"""Surprise as an early-warning signal (E8). Needs an evaluation run made with --world-model.

python scripts/analyze_surprise.py --run runs/joint_semantic_s0_... --robot sawyer_metaworld \
    --world-model runs/world_model_s0_... --cache cache

The threshold is the 95th percentile of surprise on held-out successful demonstrations of the same robot.
Writes <run>/eval/<robot>/surprise.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from crossvla.data.cache import FeatureStore
from crossvla.data.dataset import CrossEmbodimentDataset, build_robot_data, collate
from crossvla.embodiment.schema import EmbodimentSchema
from crossvla.eval.stats import surprise_trace
from crossvla.eval.surprise import surprise_metrics
from crossvla.train import resolve_device, to_device
from crossvla.train_world_model import load_world_model, with_latent

OFFSET = 1  # the 8-step prediction, matching n_exec = 8


@torch.no_grad()
def demo_surprise(world_model, store: FeatureStore, schema: EmbodimentSchema, device, batches: int = 40) -> np.ndarray:
    ds = CrossEmbodimentDataset(store, [build_robot_data(store, schema)], "heldout")
    loader = DataLoader(ds, 128, shuffle=True, collate_fn=collate, generator=torch.Generator().manual_seed(0))
    errors = []
    for _, batch in zip(range(batches), loader):
        b = with_latent(to_device(batch, device))
        pred = world_model.predict(b["z_now"], b["state"], b["action"][:, None], b["action_mask"], b["robot_id"])
        err = 1 - (pred[:, 0, OFFSET] * b["future_feats"][:, OFFSET]).sum(-1)
        errors.append(err[b["future_valid"][:, OFFSET]].cpu())
    return torch.cat(errors).numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--robot", required=True)
    parser.add_argument("--world-model", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    schema = EmbodimentSchema.load(f"configs/robots/{args.robot}.yaml")
    world_model = load_world_model(args.world_model, str(device))
    world_model.check_schema(schema)
    threshold = float(np.percentile(demo_surprise(world_model, FeatureStore(args.cache), schema, device), 95))

    out = args.run / "eval" / args.robot
    episodes = []
    for result_path in sorted(out.glob("task*.json")):
        result = json.loads(result_path.read_text())
        latents = np.load(result_path.with_suffix(".npz"))
        for ep in result["episodes"]:
            trace = surprise_trace(latents[f"z_now_{ep['init_id']}"], latents[f"z_pred_{ep['init_id']}"])
            episodes.append({"success": ep["success"], "steps": ep["steps"], "surprise": trace})

    metrics = surprise_metrics(episodes, threshold) | {"world_model": args.world_model.name}
    (out / "surprise.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
