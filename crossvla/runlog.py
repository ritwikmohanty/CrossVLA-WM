import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

CHECKPOINT = "checkpoint.pt"


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


@dataclass
class RunLog:
    """One run directory: resolved config, provenance, metrics and checkpoint."""

    dir: Path

    @classmethod
    def create(cls, root: Path, name: str, cfg: DictConfig, extra_meta: dict) -> "RunLog":
        run_dir = Path(root) / f"{name}_s{cfg.seed}_{time.strftime('%Y%m%d-%H%M%S')}"
        run_dir.mkdir(parents=True, exist_ok=False)
        OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
        meta = {"git_commit": git_commit(), "seed": cfg.seed, "torch_version": torch.__version__, **extra_meta}
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        return cls(run_dir)

    def log(self, step: int, **metrics: float) -> None:
        with open(self.dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"step": step, **metrics}) + "\n")

    def save_checkpoint(self, state: dict) -> None:
        torch.save(state, self.dir / CHECKPOINT)


def load_checkpoint(run_dir: Path, map_location: str = "cpu") -> dict:
    return torch.load(Path(run_dir) / CHECKPOINT, map_location=map_location, weights_only=False)
