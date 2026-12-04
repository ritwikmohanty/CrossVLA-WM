"""python scripts/train.py --config configs/experiments/joint_semantic.yaml --seed 0 [--set train.steps=200 ...]"""

import argparse

from crossvla.config import load_config
from crossvla.train import train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. train.steps=200")
    args = parser.parse_args()
    cfg = load_config(args.config, [f"seed={args.seed}", *args.set])
    print(train(cfg))


if __name__ == "__main__":
    main()
