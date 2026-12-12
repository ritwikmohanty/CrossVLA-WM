import pytest
import torch

from crossvla.embodiment.mapper import Mapper
from crossvla.embodiment.schema import DimSpec, EmbodimentSchema

ROBOTS = ["franka_libero", "sawyer_metaworld", "sawyer_metaworld_padded"]


def load(name: str) -> EmbodimentSchema:
    return EmbodimentSchema.load(f"configs/robots/{name}.yaml")


@pytest.mark.parametrize("name", ROBOTS)
def test_round_trip_exact(name):
    schema = load(name)
    mapper = Mapper(schema)
    a = torch.rand(5, 16, len(schema.action)) * 2 - 1  # within every simulator's command bounds
    assert torch.equal(mapper.from_canonical(mapper.to_canonical(a)), a)


def test_metaworld_mask():
    assert Mapper(load("sawyer_metaworld")).action_mask.int().tolist() == [1, 1, 1, 0, 0, 0, 1]


def test_padded_puts_gripper_in_rot_x():
    assert Mapper(load("sawyer_metaworld_padded")).action_mask.int().tolist() == [1, 1, 1, 1, 0, 0, 0]


@pytest.mark.parametrize("name", ROBOTS)
def test_invalid_slots_are_zero(name):
    schema = load(name)
    mapper = Mapper(schema)
    c = mapper.to_canonical(torch.randn(4, len(schema.action)))
    assert (c[..., ~mapper.action_mask] == 0).all()


def test_gripper_flip_applied_both_ways():
    base = load("sawyer_metaworld")
    flipped = EmbodimentSchema(
        name="f", robot_id=1, action=[*base.action[:3], DimSpec("gripper", "absolute", flip=True)],
        state=base.state, cameras=base.cameras,
    )
    mapper = Mapper(flipped)
    a = torch.tensor([[0.1, 0.2, 0.3, 1.0]])
    assert mapper.to_canonical(a)[0, 6] == -1.0
    assert torch.equal(mapper.from_canonical(mapper.to_canonical(a)), a)


def test_state_drops_unmapped_dims():
    mapper = Mapper(load("franka_libero"))
    state, mask = mapper.state_to_canonical(torch.arange(8.0))
    assert state.tolist() == [0, 1, 2, 3, 4, 5, 6] and mask.all()


def test_state_flip_applied():
    base = load("sawyer_metaworld")
    schema = EmbodimentSchema(
        name="f", robot_id=1, action=base.action, state=[*base.state[:3], DimSpec("gripper", flip=True)],
        cameras=base.cameras,
    )
    state, _ = Mapper(schema).state_to_canonical(torch.tensor([0.0, 0.0, 0.0, 0.5]))
    assert state[6] == -0.5


def test_demo_actions_clipped_to_simulator_bounds():  # Meta-World clips xyz commands to ±1; its demos reach ±11
    m = Mapper(load("sawyer_metaworld"))
    out = m.to_canonical(torch.tensor([[10.9, -3.3, 0.5, 0.6]]))
    assert out[0, [0, 1, 2, 6]].tolist() == pytest.approx([1.0, -1.0, 0.5, 0.6])
