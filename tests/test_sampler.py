import pytest

from crossvla.data.sampler import TemperatureSampler


def test_sampler_delivers_requested_ratio():
    s = TemperatureSampler([900, 100], alpha=1.0, num_samples=20_000, seed=0)
    list(s)
    assert s.delivered()[0] == pytest.approx(0.9, abs=0.01)


def test_sampler_uniform():
    s = TemperatureSampler([900, 100], alpha=0.0, num_samples=20_000, seed=0)
    list(s)
    assert s.delivered()[0] == pytest.approx(0.5, abs=0.01)


def test_indices_stay_inside_each_robot_range():
    s = TemperatureSampler([5, 3], alpha=0.0, num_samples=1000, seed=0)
    idx = list(s)
    assert min(idx) == 0 and max(idx) == 7


def test_epochs_differ():
    s = TemperatureSampler([50, 50], alpha=1.0, num_samples=100, seed=0)
    first = list(s)
    s.set_epoch(1)
    assert list(s) != first


def test_explicit_weights_override_dataset_sizes():  # E5: 80% Sawyer although the datasets are about equal
    s = TemperatureSampler([530, 470], alpha=1.0, num_samples=20_000, seed=0, weights=[0.2, 0.8])
    list(s)
    assert s.delivered()[1] == pytest.approx(0.8, abs=0.01)


@pytest.mark.parametrize("weights", [[1.0], [0.5, -0.5], [0.0, 0.0]])
def test_weights_must_be_one_non_negative_share_per_robot(weights):
    with pytest.raises(ValueError):
        TemperatureSampler([5, 3], alpha=1.0, num_samples=10, seed=0, weights=weights)
