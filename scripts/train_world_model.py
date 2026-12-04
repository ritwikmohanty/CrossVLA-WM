"""python scripts/train_world_model.py --config configs/experiments/world_model.yaml --seed 0 [--set ...]"""

import argparse

from crossvla.config import load_config
from crossvla.train_world_model import train_world_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments/world_model.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    print(train_world_model(load_config(args.config, [f"seed={args.seed}", *args.set])))


if __name__ == "__main__":
    main()
