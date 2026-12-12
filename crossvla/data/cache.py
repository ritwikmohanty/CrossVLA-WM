"""On-disk cache: frozen image features (fp16) plus each episode's actions, state and instruction.

Layout: <root>/<robot>/<camera>/ep00007.npy   [T, tokens, D] float16
        <root>/<robot>/episodes/ep00007.npz   action [T, d_action], state [T, d_state], task
        <root>/<robot>/index.json             episode ids, lengths, tasks, train/heldout split
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from torch import Tensor

from crossvla.data.vision import VisionEncoder


def write_episode(
    root: Path,
    robot: str,
    episode: int,
    images: dict[str, Tensor],
    action: np.ndarray,
    state: np.ndarray,
    task: str,
    encoder: VisionEncoder,
) -> None:
    base = Path(root) / robot
    for camera, frames in images.items():
        (base / camera).mkdir(parents=True, exist_ok=True)
        np.save(base / camera / f"ep{episode:05d}.npy", encoder.encode(frames).numpy())
    (base / "episodes").mkdir(parents=True, exist_ok=True)
    np.savez(base / "episodes" / f"ep{episode:05d}.npz", action=action, state=state, task=np.array(task))


def write_index(root: Path, robot: str, episodes: list[dict]) -> None:
    """episodes: [{"id": int, "length": int, "task": str, "split": "train" | "heldout"}]."""
    (Path(root) / robot / "index.json").write_text(json.dumps(episodes, indent=1))


def heldout_split(tasks: dict[int, str], per_task: int = 2, seed: int = 0) -> dict[int, str]:
    """Hold out `per_task` episodes of every task, chosen with a fixed seed."""
    rng = np.random.default_rng(seed)
    split = {ep: "train" for ep in tasks}
    for task in sorted(set(tasks.values())):
        eps = sorted(ep for ep, t in tasks.items() if t == task)
        for ep in rng.choice(eps, size=min(per_task, len(eps) - 1), replace=False):
            split[int(ep)] = "heldout"
    return split


class FeatureStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    def index(self, robot: str) -> list[dict]:
        return json.loads((self.root / robot / "index.json").read_text())

    def features(self, robot: str, episode: int, camera: str) -> np.ndarray:
        return _mmap(self.root / robot / camera / f"ep{episode:05d}.npy")

    def episode(self, robot: str, episode: int) -> dict:
        with np.load(self.root / robot / "episodes" / f"ep{episode:05d}.npz") as f:
            return {"action": f["action"], "state": f["state"], "task": str(f["task"])}


@lru_cache(maxsize=256)  # each open memmap holds a file descriptor, per DataLoader worker
def _mmap(path: Path) -> np.ndarray:
    return np.load(path, mmap_mode="r")
