import numpy as np
import pytest

from crossvla.eval.stats import paired_bootstrap, surprise_trace, wilson_interval


def test_wilson_known_value():
    lo, hi = wilson_interval(15, 20)
    assert lo == pytest.approx(0.531, abs=1e-3) and hi == pytest.approx(0.888, abs=1e-3)


def test_wilson_edges():
    assert wilson_interval(0, 20)[0] == 0 and wilson_interval(20, 20)[1] == 1


def test_bootstrap_identical_is_zero():
    a = np.random.default_rng(0).integers(0, 2, 200).astype(float)
    assert paired_bootstrap(a, a) == (0.0, 0.0, 0.0)


def test_bootstrap_detects_a_real_gap():
    rng = np.random.default_rng(0)
    b = rng.integers(0, 2, 400).astype(float)
    a = np.maximum(b, rng.random(400) < 0.3)
    diff, lo, hi = paired_bootstrap(a, b)
    assert diff > 0 and lo > 0


def test_bootstrap_requires_alignment():
    with pytest.raises(ValueError):
        paired_bootstrap(np.ones(5), np.ones(4))


def test_surprise_compares_prediction_with_next_latent():
    z = np.eye(3)
    pred = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # step 0 predicts step 1 exactly
    s = surprise_trace(z, pred)
    assert s.shape == (2,) and s[0] == pytest.approx(0) and s[1] == pytest.approx(1)
