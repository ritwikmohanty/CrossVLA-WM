import numpy as np
import pytest
import torch

from conftest import schema, tiny_policy
from crossvla.control.controller import Controller
from crossvla.data.dataset import build_robot_data
from crossvla.data.vision import TinyVisionEncoder, VisionEncoder
from crossvla.eval.envs import Obs
from crossvla.eval.rollout import run_episode
from crossvla.model.world_model import WorldModel


class FakeEnv:
    max_steps = 100

    def __init__(self, cameras, d_state, succeed_at=20):
        self.cameras, self.d_state, self.succeed_at, self.t = cameras, d_state, succeed_at, 0

    def _obs(self):
        rng = np.random.default_rng(self.t)
        images = {c: rng.integers(0, 255, (48, 48, 3), dtype=np.uint8) for c in self.cameras}
        return Obs(images, rng.normal(size=self.d_state).astype(np.float32), "Reach a goal position")

    def reset(self):
        self.t = 0
        return self._obs()

    def step(self, action):
        self.t += 1
        return self._obs(), False, self.t >= self.succeed_at


@pytest.fixture
def sawyer(store):
    return build_robot_data(store, schema("sawyer_metaworld"))


def controller(robot, world_model=None):
    return Controller(tiny_policy().eval(), robot, TinyVisionEncoder(), n_exec=8, world_model=world_model)


def test_act_returns_native_chunk(sawyer):
    action, info = controller(sawyer).act(FakeEnv(["main"], 4).reset())
    assert action.shape == (8, 4) and info["latency_ms"] > 0


def test_act_uses_same_encoder_path_as_cache(sawyer):
    obs = FakeEnv(["main"], 4).reset()
    _, info = controller(sawyer).act(obs)
    expected = VisionEncoder.pooled(TinyVisionEncoder().encode(torch.from_numpy(obs.images["main"])[None]))[0]
    torch.testing.assert_close(torch.as_tensor(info["z_now"]), expected)


def test_episode_stops_at_success(sawyer):
    record = run_episode(FakeEnv(["main"], 4, succeed_at=20), controller(sawyer), task_index=0, init_id=3)
    assert record.success and record.steps == 20 and record.init_id == 3


def test_records_one_latent_per_control_step(sawyer):
    record = run_episode(FakeEnv(["main"], 4, succeed_at=20), controller(sawyer), task_index=0, init_id=0)
    assert record.z_now.shape[0] == 3 and len(record.latency_ms) == 3  # control steps at t = 0, 8, 16
    assert record.z_pred is None


def test_world_model_prediction_recorded(sawyer):
    wm = WorldModel(32, d=16, layers=1, heads=2, d_emb=4).eval()
    record = run_episode(FakeEnv(["main"], 4, succeed_at=20), controller(sawyer, wm), task_index=0, init_id=0)
    assert record.z_pred.shape == record.z_now.shape


def test_failure_when_time_runs_out(sawyer):
    env = FakeEnv(["main"], 4, succeed_at=10_000)
    env.max_steps = 30
    record = run_episode(env, controller(sawyer), task_index=0, init_id=0)
    assert not record.success and record.steps == 30


def test_world_model_trained_on_other_schema_rejected(sawyer):
    wm = WorldModel(32, d=16, layers=1, heads=2, d_emb=4, schema_hashes={"franka_libero": "abc"}).eval()
    with pytest.raises(ValueError, match="schema"):
        controller(sawyer, wm)


def test_resume_skips_only_matching_world_model(tmp_path):
    import json

    from crossvla.eval.rollout import already_evaluated

    path = tmp_path / "task00.json"
    assert not already_evaluated(path, None, [0, 1])
    path.write_text(json.dumps({"world_model": None, "episodes": [{"init_id": 0}, {"init_id": 1}]}))
    assert already_evaluated(path, None, [0, 1]) and not already_evaluated(path, "world_model_s0", [0, 1])


def test_resume_reruns_a_partial_smoke_test(tmp_path):
    import json

    from crossvla.eval.rollout import already_evaluated

    path = tmp_path / "task00.json"
    path.write_text(json.dumps({"world_model": None, "episodes": [{"init_id": 0}, {"init_id": 1}]}))
    assert not already_evaluated(path, None, list(range(20)))
