import numpy as np
import pytest

from crossvla.eval.envs import quat_to_axis_angle


def test_identity_quaternion_is_zero_rotation():
    assert np.allclose(quat_to_axis_angle(np.array([0.0, 0.0, 0.0, 1.0])), 0)


def test_quarter_turn_about_z():
    q = np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)])  # xyzw, 90 degrees about z
    assert np.allclose(quat_to_axis_angle(q), [0, 0, np.pi / 2])


def test_metaworld_adapter_reset_and_step():
    pytest.importorskip("metaworld")
    from crossvla.eval.envs import MetaWorldAdapter

    env = MetaWorldAdapter("reach-v3", "Reach a goal position", seed=0)
    obs = env.reset()
    assert obs.images["main"].dtype == np.uint8 and obs.images["main"].ndim == 3
    assert obs.state.shape == (4,)
    obs, done, success = env.step(np.zeros(4))
    assert isinstance(success, bool)


def test_metaworld_seed_fixes_initial_state():
    pytest.importorskip("metaworld")
    from crossvla.eval.envs import MetaWorldAdapter

    a = MetaWorldAdapter("reach-v3", "", seed=3).reset().state
    b = MetaWorldAdapter("reach-v3", "", seed=3).reset().state
    assert np.allclose(a, b)
