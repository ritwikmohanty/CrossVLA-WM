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


@pytest.mark.parametrize("conditioning", ["none", "token", "film"])  # E3 trains and reloads all three
def test_checkpoint_round_trip(store, tmp_path, conditioning):
    cfg = tiny_cfg(store, tmp_path, steps=3)
    cfg.model.conditioning = conditioning
    run = train(cfg)
    policy, robots = load_policy(run, "cpu")
    policy.eval()
    batch = make_batch(store, ("sawyer_metaworld",), size=2, tokenize=policy.backbone.tokenize)
    a = policy.sample(*policy.encode(batch), batch["action_mask"], n=2, generator=torch.Generator().manual_seed(0))
    again, _ = load_policy(run, "cpu")
    again.eval()
    b = again.sample(*again.encode(batch), batch["action_mask"], n=2, generator=torch.Generator().manual_seed(0))
    assert torch.equal(a, b) and set(robots) == {"franka_libero", "sawyer_metaworld"}


def test_auxiliary_run_logs_both_losses_and_reloads(store, tmp_path):  # E6 auxiliary mode
    cfg = tiny_cfg(store, tmp_path, steps=2)
    cfg.model.wm_aux = {"weight": 10.0, "d": 32, "layers": 2, "heads": 4, "d_emb": 8}
    run = train(cfg)
    first = json.loads((run / "metrics.jsonl").read_text().splitlines()[0])
    assert first["loss"] == pytest.approx(first["fm"] + 10.0 * first["wm"], rel=1e-4)
    policy, _ = load_policy(run, "cpu")
    assert policy.world_model is not None


def test_config_from_before_the_auxiliary_mode_loads(store, tmp_path):  # round-2 runs predate model.wm_aux
    cfg = tiny_cfg(store, tmp_path, steps=1)
    del cfg.model.wm_aux
    policy, _ = load_policy(train(cfg), "cpu")
    assert policy.world_model is None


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


def test_mixture_weights_reach_the_sampler(store, tmp_path):
    cfg = tiny_cfg(store, tmp_path, steps=25)  # 200 samples: enough to tell 80% from the sizes' 47%
    cfg.data.mixture_weights = [0.2, 0.8]
    run = train(cfg)
    first = json.loads((run / "metrics.jsonl").read_text().splitlines()[0])
    assert first["mixture"][1] == pytest.approx(0.8, abs=0.08)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a non-CPU device")
def test_heldout_metrics_on_accelerator(store, tmp_path):  # review: CPU generator on GPU/MPS crashed
    run = train(tiny_cfg(store, tmp_path, steps=1, device="mps"))
    assert (run / "heldout.json").exists()


def test_token_count_must_match_cache(store, tmp_path):
    cfg = tiny_cfg(store, tmp_path, steps=1)
    cfg.model.tokens_per_image = 64
    with pytest.raises(ValueError, match="tokens"):
        train(cfg)


def test_missing_trained_weights_raise(store, tmp_path):
    run = train(tiny_cfg(store, tmp_path, steps=1))
    ckpt = torch.load(run / "checkpoint.pt", weights_only=False)
    ckpt["policy"].pop(next(k for k in ckpt["policy"] if k.startswith("head.")))
    torch.save(ckpt, run / "checkpoint.pt")
    with pytest.raises(ValueError, match="missing"):
        load_policy(run, "cpu")


def test_robot_table_sized_from_schemas(store, tmp_path):
    from crossvla.train import build_policy

    third = tmp_path / "third.yaml"
    third.write_text(open(ROBOTS[1]).read().replace("robot_id: 1", "robot_id: 2").replace("name: sawyer_metaworld", "name: third"))
    cfg = tiny_cfg(store, tmp_path, robots=[*ROBOTS, str(third)])
    assert build_policy(cfg, 32).conditioner.table.num_embeddings == 3


def test_world_model_gradients_clipped_apart_from_the_policy():  # its random start must not shrink the policy's step
    from conftest import tiny_policy
    from crossvla.train import clip_gradients

    policy = tiny_policy(wm_weight=1.0)
    for name, p in policy.named_parameters():
        p.grad = torch.full_like(p, 100.0 if name.startswith("world_model.") else 1e-4)
    norm = clip_gradients(policy, max_norm=1.0)
    policy_grads = [p.grad for n, p in policy.named_parameters() if not n.startswith("world_model.")]
    assert all(torch.all(g == 1e-4) for g in policy_grads) and norm < 1.0
    assert torch.norm(torch.stack([p.grad.norm() for p in policy.world_model.parameters()])) == pytest.approx(1.0, rel=1e-3)
