"""A tiny two-robot feature cache built with the random TinyVisionEncoder, shared by data, model and training tests."""

import numpy as np
import pytest
import torch

from crossvla.data.cache import FeatureStore, heldout_split, write_episode, write_index
from crossvla.data.vision import TinyVisionEncoder
from crossvla.embodiment.schema import EmbodimentSchema

ROBOTS = {
    "franka_libero": {"cameras": ["main", "wrist"], "action": 7, "state": 8},
    "sawyer_metaworld": {"cameras": ["main"], "action": 4, "state": 4},
}
EPISODES_PER_TASK = 3
TASKS = ["pick the bowl", "open the drawer"]
LENGTH = 40


def schema(name: str) -> EmbodimentSchema:
    return EmbodimentSchema.load(f"configs/robots/{name}.yaml")


def build_store(root, seed: int = 0) -> FeatureStore:
    rng = np.random.default_rng(seed)
    encoder = TinyVisionEncoder()
    for robot, spec in ROBOTS.items():
        tasks = {}
        for ep in range(EPISODES_PER_TASK * len(TASKS)):
            task = TASKS[ep % len(TASKS)]
            tasks[ep] = task
            images = {cam: torch.randint(0, 255, (LENGTH, 32, 32, 3), dtype=torch.uint8) for cam in spec["cameras"]}
            action = rng.normal(size=(LENGTH, spec["action"])).astype(np.float32)
            state = rng.normal(size=(LENGTH, spec["state"])).astype(np.float32)
            write_episode(root, robot, ep, images, action, state, task, encoder)
        split = heldout_split(tasks, per_task=1)
        write_index(root, robot, [{"id": e, "length": LENGTH, "task": t, "split": split[e]} for e, t in tasks.items()])
    return FeatureStore(root)


@pytest.fixture(scope="session")
def store(tmp_path_factory) -> FeatureStore:
    return build_store(tmp_path_factory.mktemp("cache"))
