"""Encode every demonstration frame once with the frozen SmolVLM2 vision encoder and store it with its actions.

python scripts/cache_features.py --robot configs/robots/franka_libero.yaml --out cache --device cuda
"""

import argparse
import json
from pathlib import Path

from crossvla.data.cache import heldout_split, write_episode, write_index
from crossvla.data.lerobot_source import iter_episodes
from crossvla.data.vision import SMOLVLM2, VisionEncoder
from crossvla.embodiment.schema import EmbodimentSchema


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", required=True)
    parser.add_argument("--out", default="cache")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--max-per-task", type=int, default=None)
    args = parser.parse_args()

    schema = EmbodimentSchema.load(args.robot)
    encoder = VisionEncoder.from_pretrained(SMOLVLM2, args.tokens, args.device)
    entries = []
    for ep in iter_episodes(schema, args.max_per_task):
        write_episode(args.out, schema.name, ep.id, ep.images, ep.action, ep.state, ep.instruction, encoder)
        entries.append({"id": ep.id, "length": len(ep.action), "task": ep.instruction})
        print(f"episode {ep.id}: {len(ep.action)} frames, {ep.instruction}", flush=True)

    split = heldout_split({e["id"]: e["task"] for e in entries})
    write_index(args.out, schema.name, [{**e, "split": split[e["id"]]} for e in entries])
    source = {"repo_id": schema.data["repo_id"], "revision": schema.data.get("revision"), "model": SMOLVLM2,
              "tokens_per_image": args.tokens, "schema_hash": schema.hash()}
    (Path(args.out) / schema.name / "source.json").write_text(json.dumps(source, indent=2))


if __name__ == "__main__":
    main()
