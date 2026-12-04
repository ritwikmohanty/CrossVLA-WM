"""Simulator adapters. Each returns observations in its robot's *dataset* conventions (image orientation,
state layout), so the policy sees at test time exactly what it saw in training."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from crossvla.embodiment.schema import EmbodimentSchema


@dataclass
class Obs:
    images: dict[str, np.ndarray]  # camera slot -> uint8 [H, W, 3]
    state: np.ndarray  # native state, same layout as the dataset's observation.state
    instruction: str


class EnvAdapter(Protocol):
    max_steps: int

    def reset(self) -> Obs: ...

    def step(self, action: np.ndarray) -> tuple[Obs, bool, bool]:
        """Returns (obs, done, success)."""


def quat_to_axis_angle(q: np.ndarray) -> np.ndarray:
    """xyzw quaternion -> axis-angle, as LeRobot's LIBERO processor computes the dataset's state."""
    w = np.clip(q[3], -1.0, 1.0)
    den = np.sqrt(max(1.0 - w * w, 0.0))
    if den < 1e-10:
        return np.zeros(3)
    return q[:3] / den * 2.0 * np.arccos(w)


class LiberoAdapter:
    """LIBERO renders frames upside down relative to HuggingFaceVLA/libero; we rotate them 180 degrees."""

    def __init__(self, suite: str, task_id: int, instruction: str, init_id: int, size: int = 256):
        from libero.libero import benchmark
        from lerobot.envs.libero import TASK_SUITE_MAX_STEPS, LiberoEnv

        self.env = LiberoEnv(
            task_suite=benchmark.get_benchmark_dict()[suite](),
            task_id=task_id,
            task_suite_name=suite,
            obs_type="pixels_agent_pos",
            observation_width=size,
            observation_height=size,
            episode_index=init_id,  # selects the benchmark's fixed initial state
        )
        self.instruction = instruction
        self.max_steps = TASK_SUITE_MAX_STEPS[suite]

    def _obs(self, raw: dict) -> Obs:
        robot = raw["robot_state"]
        state = np.concatenate([robot["eef"]["pos"], quat_to_axis_angle(robot["eef"]["quat"]), robot["gripper"]["qpos"]])
        images = {"main": raw["pixels"]["image"][::-1, ::-1], "wrist": raw["pixels"]["image2"][::-1, ::-1]}
        return Obs({k: np.ascontiguousarray(v) for k, v in images.items()}, state.astype(np.float32), self.instruction)

    def reset(self) -> Obs:
        raw, _ = self.env.reset()
        return self._obs(raw)

    def step(self, action: np.ndarray) -> tuple[Obs, bool, bool]:
        raw, _, terminated, _, info = self.env.step(action)
        return self._obs(raw), bool(terminated), bool(info["is_success"])


class MetaWorldAdapter:
    """LeRobot's wrapper already un-flips the corner2 camera; the seed fixes object and goal positions."""

    max_steps = 500  # the longest demonstrations in lerobot/metaworld_mt50 are 500 steps

    def __init__(self, task: str, instruction: str, seed: int):
        from lerobot.envs.metaworld import MetaworldEnv

        self.env = MetaworldEnv(task=task, obs_type="pixels_agent_pos")
        self.instruction = instruction
        self.seed = seed

    def _obs(self, raw: dict) -> Obs:
        return Obs({"main": np.ascontiguousarray(raw["pixels"])}, raw["agent_pos"].astype(np.float32), self.instruction)

    def reset(self) -> Obs:
        raw, _ = self.env.reset(seed=self.seed)
        return self._obs(raw)

    def step(self, action: np.ndarray) -> tuple[Obs, bool, bool]:
        raw, _, terminated, truncated, info = self.env.step(action)
        return self._obs(raw), bool(terminated or truncated), bool(info["is_success"])


def make_env(schema: EmbodimentSchema, task_index: int, init_id: int) -> EnvAdapter:
    task = schema.data["tasks"][task_index]
    if "suite" in schema.data:
        return LiberoAdapter(schema.data["suite"], task["env"], task["instruction"], init_id)
    return MetaWorldAdapter(task["env"], task["instruction"], seed=init_id)
