import json
import shutil

import pytest
import torch

from conftest import make_batch
from crossvla.config import load_config
from crossvla.train import load_policy, train

ROBOTS = ["configs/robots/franka_libero.yaml", "configs/robots/sawyer_metaworld.yaml"]


def tiny_cfg(store, tmp_path, robots=ROBOTS, **train):
    overrides = [
        "name=tiny", f"cache_dir={store.root}", f"runs_dir={tmp_path}", "model.backbone=tiny", "model.d_emb=8",
        "model.head.d=32", "model.head.layers=2", "model.head.heads=4", "model.conditioning=film",
        "train.batch_size=8", "train.grad_accum=1", "train.warmup=0", "train.num_workers=0", "train.device=cpu",
        "train.log_every=1", "train.heldout_windows=16", "train.lr_head=1e-3",
        *[f"train.{k}={v}" for k, v in train.items()],
    ]
    cfg = load_config("configs/base.yaml", overrides)
    cfg.robots = list(robots)
    return cfg


def losses(run_dir):
    return [json.loads(line)["loss"] for line in (run_dir / "metrics.jsonl").read_text().splitlines() if "loss" in line]


def test_overfit_one_batch(store, tmp_path):  # G3 on the tiny backbone
    run = train(tiny_cfg(store, tmp_path, steps=300, overfit_one_batch=True))
    curve = losses(run)
    assert curve[-1] < 0.05 * curve[0]


def test_checkpoint_round_trip(store, tmp_path):
    run = train(tiny_cfg(store, tmp_path, steps=3))
    policy, robots = load_policy(run, "cpu")
    policy.eval()
    batch = make_batch(store, ("sawyer_metaworld",), size=2, tokenize=policy.backbone.tokenize)
    a = policy.sample(*policy.encode(batch), batch["action_mask"], n=2, generator=torch.Generator().manual_seed(0))
    again, _ = load_policy(run, "cpu")
    again.eval()
    b = again.sample(*again.encode(batch), batch["action_mask"], n=2, generator=torch.Generator().manual_seed(0))
    assert torch.equal(a, b) and set(robots) == {"franka_libero", "sawyer_metaworld"}


def test_schema_hash_mismatch_raises(store, tmp_path):  # Review Focus 5
    edited = tmp_path / "sawyer_metaworld.yaml"
    shutil.copy(ROBOTS[1], edited)
    run = train(tiny_cfg(store, tmp_path, robots=[ROBOTS[0], str(edited)], steps=1))
    edited.write_text(edited.read_text().replace("- {slot: gripper, mode: absolute}", "- {slot: gripper, mode: absolute, flip: true}"))
    with pytest.raises(ValueError, match="schema"):
        load_policy(run, "cpu")


def test_run_dir_has_provenance(store, tmp_path):
    run = train(tiny_cfg(store, tmp_path, steps=1))
    meta = json.loads((run / "meta.json").read_text())
    assert {"git_commit", "dataset_revisions", "schema_hashes", "seed"} <= meta.keys()
    assert (run / "heldout.json").exists()


def test_mixture_logged(store, tmp_path):
    run = train(tiny_cfg(store, tmp_path, steps=2))
    first = json.loads((run / "metrics.jsonl").read_text().splitlines()[0])
    assert len(first["mixture"]) == 2 and sum(first["mixture"]) == pytest.approx(1)
