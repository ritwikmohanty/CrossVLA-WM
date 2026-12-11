import torch

from crossvla.model.conditioning import Conditioner

IDS = torch.tensor([0, 1])


def test_film_starts_as_identity():
    gamma, beta = Conditioner("film", 2, film_dims=[64, 64]).film(IDS)[0]
    assert gamma.shape == (2, 64) and gamma.abs().sum() == 0 and beta.abs().sum() == 0


def test_none_has_no_parameters_and_no_outputs():
    cond = Conditioner("none", 2)
    assert sum(p.numel() for p in cond.parameters()) == 0
    assert cond.token(IDS) is None and cond.film(IDS) is None


def test_token_shape():
    assert Conditioner("token", 2, d_lm=32).token(IDS).shape == (2, 1, 32)


def test_robots_get_different_embeddings():
    e = Conditioner("film", 2, film_dims=[8]).embedding(IDS)
    assert not torch.equal(e[0], e[1])
