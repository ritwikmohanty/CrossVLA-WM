from dataclasses import dataclass, field

import numpy as np

from crossvla.control.controller import Controller
from crossvla.eval.envs import EnvAdapter


@dataclass
class EpisodeRecord:
    task_index: int
    init_id: int
    success: bool = False
    steps: int = 0
    latency_ms: list[float] = field(default_factory=list)
    z_now: np.ndarray | None = None  # [control steps, D] latent reached at each control step
    z_pred: np.ndarray | None = None  # [control steps, D] world-model prediction made at that step

    def summary(self) -> dict:
        return {"task_index": self.task_index, "init_id": self.init_id, "success": self.success, "steps": self.steps,
                "latency_ms": [round(x, 2) for x in self.latency_ms]}


def run_episode(env: EnvAdapter, controller: Controller, task_index: int, init_id: int) -> EpisodeRecord:
    record = EpisodeRecord(task_index, init_id)
    z_now, z_pred = [], []
    obs = env.reset()
    done = False
    while not done:
        chunk, info = controller.act(obs)
        z_now.append(info["z_now"])
        z_pred.append(info["z_pred"])
        record.latency_ms.append(info["latency_ms"])
        for action in chunk:
            obs, done, record.success = env.step(action)
            record.steps += 1
            if record.success or done or record.steps >= env.max_steps:
                done = True
                break
    record.z_now = np.stack(z_now)
    record.z_pred = None if z_pred[0] is None else np.stack(z_pred)
    return record
