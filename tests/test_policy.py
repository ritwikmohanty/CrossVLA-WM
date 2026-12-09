import torch

from conftest import make_batch, tiny_policy
from crossvla.model.policy import flow_loss

MW_MASK = torch.tensor([1, 1, 1, 0, 0, 0, 1], dtype=torch.bool)


def test_masked_slots_get_zero_gradient(store):  # G1: unused slots carry no gradient
    policy = tiny_policy()
    policy.loss(make_batch(store, ("sawyer_metaworld",)))["loss"].backward()
    grad = policy.head.out.weight.grad
    assert grad[[3, 4, 5]].abs().sum() == 0 and grad[[0, 1, 2, 6]].abs().sum() > 0


def test_loss_divides_by_mask_sum():
    v, target = torch.randn(2, 16, 7), torch.randn(2, 16, 7)
    loss = flow_loss(v, target, MW_MASK.expand(2, 7), torch.zeros(2, 16, dtype=torch.bool))
    expected = ((v - target)[..., MW_MASK] ** 2).mean()
    torch.testing.assert_close(loss, expected)


def test_pad_steps_excluded():
    v, target = torch.randn(1, 16, 7), torch.randn(1, 16, 7)
    pad = torch.zeros(1, 16, dtype=torch.bool)
    pad[:, 10:] = True
    changed = target.clone()
    changed[:, 10:] += 100
    mask = MW_MASK.expand(1, 7)
    assert flow_loss(v, target, mask, pad) == flow_loss(v, changed, mask, pad)


def test_sample_shape_mask_and_clip(store):  # Review Focus 4: actions stay inside the training range
    policy = tiny_policy()
    batch = make_batch(store, ("sawyer_metaworld",), size=2)
    ctx, ctx_mask, film = policy.encode(batch)
    s = policy.sample(ctx, ctx_mask, film, batch["action_mask"], n=4, generator=torch.Generator().manual_seed(0))
    assert s.shape == (2, 4, 16, 7)
    assert (s[..., 3:6] == 0).all() and s.abs().max() <= 1


def test_sample_is_deterministic_given_generator(store):
    policy = tiny_policy().eval()
    batch = make_batch(store, ("franka_libero",), size=1)
    enc = policy.encode(batch)
    a = policy.sample(*enc, batch["action_mask"], n=2, generator=torch.Generator().manual_seed(1))
    b = policy.sample(*enc, batch["action_mask"], n=2, generator=torch.Generator().manual_seed(1))
    assert torch.equal(a, b)


def test_tau_weighted_toward_noise():
    from crossvla.model.policy import sample_tau

    tau = sample_tau(100_000, torch.Generator().manual_seed(0))
    assert 0 < tau.min() and tau.max() <= 1 and tau.mean() < 0.5


def test_detached_by_default(store):  # E6: without the auxiliary weight the policy trains on the flow loss alone
    assert tiny_policy().loss(make_batch(store, ("sawyer_metaworld",))).keys() == {"loss", "fm"}


def test_auxiliary_world_model_loss_trains_the_backbone(store):  # E6 auxiliary mode, H7
    policy = tiny_policy(wm_weight=2.0)
    out = policy.loss(make_batch(store, ("franka_libero", "sawyer_metaworld")), torch.Generator().manual_seed(0))
    torch.testing.assert_close(out["loss"], out["fm"] + 2.0 * out["wm"])
    out["wm"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.backbone.parameters())
