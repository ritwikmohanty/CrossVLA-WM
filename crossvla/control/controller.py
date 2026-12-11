import time

import numpy as np
import torch

from crossvla.data.dataset import RobotData
from crossvla.data.vision import VisionEncoder
from crossvla.embodiment.slots import CAMERA_SLOTS
from crossvla.eval.envs import Obs
from crossvla.model.policy import Policy
from crossvla.model.world_model import WorldModel

SURPRISE_OFFSET = 1  # index of the 8-step offset in (4, 8, 16), matching n_exec = 8


class Controller:
    """One control step: encode the observation, sample an action chunk, map it back to the robot's native
    actions. With a world model, also predicts the latent the scene should reach after n_exec steps."""

    def __init__(self, policy: Policy, robot: RobotData, vision: VisionEncoder, n_exec: int = 8,
                 world_model: WorldModel | None = None, device: str = "cpu", seed: int = 0):
        self.policy, self.robot, self.vision = policy, robot, vision
        self.n_exec, self.world_model, self.device = n_exec, world_model, torch.device(device)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        if world_model is not None:
            world_model.check_schema(robot.schema)

    @torch.no_grad()
    def act(self, obs: Obs) -> tuple[np.ndarray, dict]:
        start = time.perf_counter()
        schema, mapper = self.robot.schema, self.robot.mapper
        feats = {cam: self.vision.encode(torch.from_numpy(obs.images[cam])[None])[0] for cam in schema.cameras}
        main = feats["main"]
        img_feats = torch.stack([feats.get(cam, torch.zeros_like(main)) for cam in CAMERA_SLOTS]).float()
        state, state_mask = mapper.state_to_canonical(torch.from_numpy(obs.state).float())
        ids, text_mask = self.policy.backbone.tokenize([obs.instruction])
        batch = {
            "img_feats": img_feats[None],
            "cam_mask": torch.tensor([[cam in feats for cam in CAMERA_SLOTS]]),
            "state": self.robot.state_norm.normalize(state)[None],
            "state_mask": state_mask[None],
            "action_mask": mapper.action_mask[None],
            "robot_id": torch.tensor([schema.robot_id]),
            "instruction_ids": ids,
            "instruction_mask": text_mask,
        }
        batch = {k: v.to(self.device) for k, v in batch.items()}

        chunk = self.policy.sample(*self.policy.encode(batch), batch["action_mask"], n=1, generator=self.generator)[0, 0]
        native = mapper.from_canonical(self.robot.action_norm.unnormalize(chunk.cpu()))[: self.n_exec]

        z_now = VisionEncoder.pooled(main[None])[0]
        info = {"z_now": z_now.numpy(), "z_pred": None}
        if self.world_model is not None:
            pred = self.world_model.predict(z_now[None].to(self.device), batch["state"], chunk[None, None],
                                            batch["action_mask"], batch["robot_id"])
            info["z_pred"] = pred[0, 0, SURPRISE_OFFSET].cpu().numpy()
        info["latency_ms"] = (time.perf_counter() - start) * 1000
        return native.numpy(), info
