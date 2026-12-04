import numpy as np
import pytest
import torch

from conftest import build_store, schema
from crossvla.data.dataset import CrossEmbodimentDataset, build_robot_data, collate


def dataset(store, split="train", robots=("franka_libero", "sawyer_metaworld")):
    data = [build_robot_data(store, schema(r)) for r in robots]
    return CrossEmbodimentDataset(store, data, split)


def first_of(ds, robot_id):
    return next(ds[i] for i in range(len(ds)) if ds[i]["robot_id"] == robot_id)


def test_item_shapes(store):
    item = dataset(store)[0]
    assert item["img_feats"].shape == (2, 16, 32)
    assert item["action"].shape == (16, 7) and item["future_feats"].shape == (3, 32)
    assert item["state"].shape == (7,) and item["future_valid"].dtype == torch.bool


def test_metaworld_item_has_absent_wrist(store):
    item = first_of(dataset(store), 1)
    assert item["cam_mask"].tolist() == [True, False]
    assert item["img_feats"][1].abs().sum() == 0


def test_action_normalized_and_masked(store):
    item = first_of(dataset(store), 1)
    assert item["action"][:, ~item["action_mask"]].abs().sum() == 0
    assert item["action"].abs().max() <= 1


def test_heldout_disjoint_from_train(store):
    train, held = dataset(store, "train"), dataset(store, "heldout")
    assert not set(train.episode_keys) & set(held.episode_keys)
    assert len(held) > 0


def test_normalizer_fit_on_train_only(tmp_path):
    store = build_store(tmp_path)
    before = build_robot_data(store, schema("sawyer_metaworld")).action_norm.p99.clone()
    held = next(e["id"] for e in store.index("sawyer_metaworld") if e["split"] == "heldout")
    path = tmp_path / "sawyer_metaworld" / "episodes" / f"ep{held:05d}.npz"
    ep = store.episode("sawyer_metaworld", held)
    np.savez(path, action=ep["action"] * 100, state=ep["state"], task=np.array(ep["task"]))
    assert torch.equal(build_robot_data(store, schema("sawyer_metaworld")).action_norm.p99, before)


def test_collate_tokenizes_instructions(store):
    ds = dataset(store)
    batch = collate([ds[0], ds[1]], tokenize=lambda texts: (torch.ones(len(texts), 5, dtype=torch.long), torch.ones(len(texts), 5, dtype=torch.bool)))
    assert batch["instruction_ids"].shape == (2, 5) and batch["action"].shape == (2, 16, 7)


def test_robot_sizes(store):
    ds = dataset(store)
    assert sum(ds.robot_sizes) == len(ds) and len(ds.robot_sizes) == 2
