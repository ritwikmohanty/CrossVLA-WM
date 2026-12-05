from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from crossvla.data.cache import FeatureStore
from crossvla.data.vision import VisionEncoder
from crossvla.data.windows import OFFSETS, make_windows
from crossvla.embodiment.mapper import Mapper
from crossvla.embodiment.normalizer import Normalizer
from crossvla.embodiment.schema import EmbodimentSchema
from crossvla.embodiment.slots import CAMERA_SLOTS

Tokenize = Callable[[list[str]], tuple[Tensor, Tensor]]


@dataclass
class RobotData:
    schema: EmbodimentSchema
    mapper: Mapper
    action_norm: Normalizer
    state_norm: Normalizer
    episodes: list[dict]  # index entries: id, length, task, split


def build_robot_data(store: FeatureStore, schema: EmbodimentSchema) -> RobotData:
    """Fit this robot's action and state normalizers on its training episodes only."""
    mapper = Mapper(schema)
    episodes = store.index(schema.cache_name)
    train = [store.episode(schema.cache_name, e["id"]) for e in episodes if e["split"] == "train"]
    actions = mapper.to_canonical(torch.from_numpy(np.concatenate([ep["action"] for ep in train])))
    states, state_mask = mapper.state_to_canonical(torch.from_numpy(np.concatenate([ep["state"] for ep in train])))
    return RobotData(
        schema,
        mapper,
        Normalizer.fit(actions, mapper.action_mask, schema.hash()),
        Normalizer.fit(states, state_mask, schema.hash()),
        episodes,
    )


class CrossEmbodimentDataset(Dataset):
    """Windows from every robot, in canonical space. Items from robot r occupy one contiguous index range."""

    def __init__(self, store: FeatureStore, robots: list[RobotData], split: str, H: int = 16, stride: int = 1):
        self.store = store
        self.robots = robots
        self.items: list[tuple[int, object]] = []
        self.robot_sizes: list[int] = []
        self.episode_keys: list[tuple[str, int]] = []
        for r, robot in enumerate(robots):
            start = len(self.items)
            for ep in robot.episodes:
                if ep["split"] == split:
                    self.episode_keys.append((robot.schema.name, ep["id"]))
                    self.items += [(r, w) for w in make_windows(ep["id"], ep["length"], H, OFFSETS, stride)]
            self.robot_sizes.append(len(self.items) - start)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        r, w = self.items[i]
        robot = self.robots[r]
        name = robot.schema.cache_name
        ep = self.store.episode(name, w.episode)

        feats = {cam: self.store.features(name, w.episode, cam) for cam in robot.schema.cameras}
        main = torch.from_numpy(np.array(feats["main"][w.t])).float()
        img_feats = torch.zeros(len(CAMERA_SLOTS), *main.shape)
        for c, cam in enumerate(CAMERA_SLOTS):
            if cam in feats:
                img_feats[c] = torch.from_numpy(np.array(feats[cam][w.t])).float()

        action = robot.mapper.to_canonical(torch.from_numpy(ep["action"][w.action_idx]).float())
        state, state_mask = robot.mapper.state_to_canonical(torch.from_numpy(ep["state"][w.t]).float())
        future = torch.from_numpy(np.array(feats["main"][w.future_idx])).float()

        return {
            "img_feats": img_feats,
            "cam_mask": torch.tensor([cam in feats for cam in CAMERA_SLOTS]),
            "instruction": ep["task"],
            "state": robot.state_norm.normalize(state),
            "state_mask": state_mask,
            "action": robot.action_norm.normalize(action),
            "action_mask": robot.mapper.action_mask,
            "action_pad": torch.from_numpy(w.action_pad),
            "robot_id": robot.schema.robot_id,
            "future_feats": VisionEncoder.pooled(future),
            "future_valid": torch.from_numpy(w.future_valid),
            "progress": w.progress,
        }


def collate(items: list[dict], tokenize: Tokenize | None = None) -> dict[str, Tensor]:
    """Stacks items. Instructions are tokenized only when a tokenizer is given (the world model needs none)."""
    batch = {k: torch.stack([it[k] for it in items]) for k in items[0] if isinstance(items[0][k], Tensor)}
    batch["robot_id"] = torch.tensor([it["robot_id"] for it in items])
    batch["progress"] = torch.tensor([it["progress"] for it in items])
    if tokenize is not None:
        batch["instruction_ids"], batch["instruction_mask"] = tokenize([it["instruction"] for it in items])
    return batch
