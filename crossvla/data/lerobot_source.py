"""Reads a robot's demonstrations from its LeRobot dataset. The only module that touches the dataset format."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch

from crossvla.embodiment.schema import EmbodimentSchema


@dataclass
class RawEpisode:
    id: int
    instruction: str
    images: dict[str, torch.Tensor]  # camera slot -> uint8 [T, H, W, 3]
    action: np.ndarray  # [T, d_action]
    state: np.ndarray  # [T, d_state]


def _norm(text: str) -> str:
    return text.strip().rstrip(".").lower()


def select_episodes(episode_tasks: dict[int, str], instructions: list[str], max_per_task: int | None = None) -> dict[int, str]:
    """Episode id -> the schema's instruction, for episodes whose dataset task matches one of `instructions`."""
    wanted = {_norm(t): t for t in instructions}
    chosen: dict[int, str] = {}
    counts: dict[str, int] = {}
    for ep, task in sorted(episode_tasks.items()):
        instruction = wanted.get(_norm(task))
        if instruction is None or counts.get(instruction, 0) == max_per_task:
            continue
        counts[instruction] = counts.get(instruction, 0) + 1
        chosen[ep] = instruction
    return chosen


def episode_tasks(schema: EmbodimentSchema) -> dict[int, str]:
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(schema.data["repo_id"], revision=schema.data.get("revision"))
    return {int(e["episode_index"]): e["tasks"][0] for e in meta.episodes}


def iter_episodes(schema: EmbodimentSchema, max_per_task: int | None = None, workers: int = 4) -> Iterator[RawEpisode]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    instructions = [t["instruction"] for t in schema.data["tasks"]]
    chosen = select_episodes(episode_tasks(schema), instructions, max_per_task)
    dataset = LeRobotDataset(schema.data["repo_id"], revision=schema.data.get("revision"), episodes=sorted(chosen))
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, num_workers=workers, shuffle=False)

    frames: list[dict] = []
    for batch in loader:
        for i in range(len(batch["episode_index"])):
            frame = {k: v[i] for k, v in batch.items() if isinstance(v, torch.Tensor)}
            if frames and int(frame["episode_index"]) != int(frames[0]["episode_index"]):
                yield _episode(frames, schema, chosen)
                frames = []
            frames.append(frame)
    if frames:
        yield _episode(frames, schema, chosen)


def _episode(frames: list[dict], schema: EmbodimentSchema, chosen: dict[int, str]) -> RawEpisode:
    ep = int(frames[0]["episode_index"])
    images = {
        cam: (torch.stack([f[key] for f in frames]).permute(0, 2, 3, 1) * 255).round().to(torch.uint8)
        for cam, key in schema.cameras.items()
    }
    return RawEpisode(
        id=ep,
        instruction=chosen[ep],
        images=images,
        action=torch.stack([f["action"] for f in frames]).numpy().astype(np.float32),
        state=torch.stack([f["observation.state"] for f in frames]).numpy().astype(np.float32),
    )
