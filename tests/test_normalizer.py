import torch

from crossvla.embodiment.normalizer import Normalizer

MASK = torch.tensor([1, 1, 1, 0, 0, 0, 1], dtype=torch.bool)


def data(n: int = 10_000, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n, 7, generator=g) * torch.tensor([1.0, 2.0, 0.5, 0, 0, 0, 1.0])
    return a


def test_percentiles_map_to_unit_range():
    a = data()
    norm = Normalizer.fit(a, MASK, "h")
    edges = torch.stack([norm.p1, norm.p99])
    out = norm.normalize(edges)
    torch.testing.assert_close(out[:, MASK], torch.tensor([[-1.0] * 4, [1.0] * 4]), atol=1e-5, rtol=0)


def test_clips_outliers():
    norm = Normalizer.fit(data(), MASK, "h")
    assert norm.normalize(torch.full((1, 7), 1e6)).abs().max() <= 1


def test_round_trip_inside_range():
    a = data()
    norm = Normalizer.fit(a, MASK, "h")
    inside = a[((a >= norm.p1) & (a <= norm.p99)).all(dim=1)]
    torch.testing.assert_close(norm.unnormalize(norm.normalize(inside)), inside, atol=1e-5, rtol=0)


def test_constant_dim_is_safe():
    a = data()
    a[:, 6] = 0.7
    norm = Normalizer.fit(a, MASK, "h")
    out = norm.normalize(a[:5])
    assert not out.isnan().any() and (out[:, 6] == 0).all()
    torch.testing.assert_close(norm.unnormalize(out)[:, 6], torch.full((5,), 0.7))


def test_masked_slots_untouched():
    norm = Normalizer.fit(data(), MASK, "h")
    x = torch.zeros(3, 7)
    assert (norm.normalize(x)[:, ~MASK] == 0).all() and (norm.unnormalize(x)[:, ~MASK] == 0).all()


def test_fit_uses_only_given_split():
    train = data(seed=0)
    both = torch.cat([train, data(seed=1) * 5])
    assert not torch.equal(Normalizer.fit(train, MASK, "h").p99, Normalizer.fit(both, MASK, "h").p99)


def test_state_dict_round_trip():
    norm = Normalizer.fit(data(), MASK, "abc")
    again = Normalizer.from_state_dict(norm.state_dict())
    assert again.schema_hash == "abc" and torch.equal(again.p99, norm.p99)
