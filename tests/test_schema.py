import pytest
import yaml

from crossvla.embodiment.schema import EmbodimentSchema

ROBOTS = "configs/robots"


def write(tmp_path, action, state=None):
    doc = {
        "name": "r",
        "robot_id": 0,
        "action": action,
        "state": state or [{"slot": "pos_x"}],
        "cameras": {"main": "observation.image"},
    }
    path = tmp_path / "r.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


def test_loads_franka():
    schema = EmbodimentSchema.load(f"{ROBOTS}/franka_libero.yaml")
    assert len(schema.action) == 7
    assert [d.slot for d in schema.action][-1] == "gripper"


def test_unknown_slot_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown slot"):
        EmbodimentSchema.load(write(tmp_path, [{"slot": "elbow", "mode": "delta"}]))


def test_duplicate_slot_rejected(tmp_path):
    action = [{"slot": "pos_x", "mode": "delta"}, {"slot": "pos_x", "mode": "delta"}]
    with pytest.raises(ValueError, match="duplicate"):
        EmbodimentSchema.load(write(tmp_path, action))


def test_absolute_mode_rejected_for_delta_slot(tmp_path):
    with pytest.raises(ValueError, match="mode"):
        EmbodimentSchema.load(write(tmp_path, [{"slot": "pos_x", "mode": "absolute"}]))


def test_action_dim_must_map_to_a_slot(tmp_path):
    with pytest.raises(ValueError, match="action"):
        EmbodimentSchema.load(write(tmp_path, [{"slot": None, "mode": "delta"}]))


def test_state_dim_may_be_dropped(tmp_path):
    schema = EmbodimentSchema.load(write(tmp_path, [{"slot": "pos_x", "mode": "delta"}], [{"slot": None}]))
    assert schema.state[0].slot is None


def test_hash_changes_with_content(tmp_path):
    a = EmbodimentSchema.load(write(tmp_path, [{"slot": "pos_x", "mode": "delta"}]))
    b = EmbodimentSchema.load(write(tmp_path, [{"slot": "pos_y", "mode": "delta"}]))
    assert a.hash() != b.hash() and len(a.hash()) == 12
