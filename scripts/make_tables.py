"""python scripts/make_tables.py [--runs results/runs] [--reference results/reference] [--readme README.md]

Writes results/tables.md, and with --readme replaces the block between the results markers in README.md.
"""

import argparse
from pathlib import Path

from crossvla.eval.report import load_references, load_runs, render, replace_block


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="results/runs", type=Path)
    parser.add_argument("--reference", default="results/reference", type=Path)
    parser.add_argument("--readme", type=Path)
    args = parser.parse_args()
    tables = render(load_runs(args.runs), load_references(args.reference))
    Path("results/tables.md").write_text(tables + "\n")
    if args.readme:
        args.readme.write_text(replace_block(args.readme.read_text(), tables))
    print(tables)


if __name__ == "__main__":
    main()
