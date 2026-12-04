import torch
import torch.nn.functional as F

from crossvla.model.world_model import WorldModel, copy_current_baseline, evaluate_wm, wm_loss, wm_step

D, B = 16, 64


def synthetic_batch(seed: int) -> dict:
    """Future latents depend on the action chunk, so only a model that reads actions can predict them."""
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(16 * 7, D, generator=torch.Generator().manual_seed(123))
    z_now = F.normalize(torch.randn(B, D, generator=g), dim=-1)
    action = torch.randn(B, 16, 7, generator=g)
    future = torch.stack([F.normalize(z_now + k * action.flatten(1) @ mix / 10, dim=-1) for k in (1, 2, 3)], dim=1)
    return {
        "z_now": z_now, "state": torch.zeros(B, 7), "action": action, "action_mask": torch.ones(B, 7, dtype=torch.bool),
        "robot_id": torch.zeros(B, dtype=torch.long), "future_feats": future, "future_valid": torch.ones(B, 3, dtype=torch.bool),
    }


def model() -> WorldModel:
    torch.manual_seed(0)
    return WorldModel(D, d=32, layers=2, heads=4, d_emb=8)


def test_output_unit_norm_and_shape():
    b = synthetic_batch(0)
    out = model().predict(b["z_now"], b["state"], b["action"][:, None].expand(-1, 3, -1, -1), b["action_mask"], b["robot_id"])
    assert out.shape == (B, 3, 3, D)
    torch.testing.assert_close(out.norm(dim=-1), torch.ones(B, 3, 3), atol=1e-4, rtol=0)


def test_invalid_offsets_ignored():
    pred, target = F.normalize(torch.randn(4, 3, D), dim=-1), F.normalize(torch.randn(4, 3, D), dim=-1)
    valid = torch.tensor([[True, True, False]] * 4)
    changed = target.clone()
    changed[:, 2] = -changed[:, 2]
    assert wm_loss(pred, target, valid) == wm_loss(pred, changed, valid)


def test_copy_current_is_exact_when_scene_static():
    z = F.normalize(torch.randn(4, D), dim=-1)
    assert wm_loss(copy_current_baseline(z), z[:, None].expand(-1, 3, -1), torch.ones(4, 3, dtype=torch.bool)) < 1e-6


def test_learns_action_dependence():  # the property gate G6 checks on real data
    wm = model()
    opt = torch.optim.AdamW(wm.parameters(), lr=1e-3)
    for step in range(300):
        wm_step(wm, opt, synthetic_batch(step))
    res = evaluate_wm(wm, [synthetic_batch(10_000 + i) for i in range(4)])
    assert res["model"][1] < res["shuffled"][1]
    assert res["model"][1] < res["copy_current"][1]
