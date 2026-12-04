import numpy as np
import pytest

from crossvla.eval.surprise import surprise_metrics


def episode(success: bool, surprise: list[float], steps: int = 80):
    return {"success": success, "steps": steps, "surprise": np.array(surprise)}


def test_perfect_separation():
    eps = [episode(True, [0.1, 0.1, 0.1, 0.1]), episode(False, [0.9, 0.9, 0.1, 0.1])] * 5
    m = surprise_metrics(eps, threshold=0.5, n_exec=8)
    assert m["auroc"] == 1.0 and m["false_alarm_rate"] == 0.0
    assert m["median_lead_steps"] == 80 - 8  # first crossing at control step 1 (surprise index 0), t = 8


def test_auroc_undefined_with_one_class():
    assert surprise_metrics([episode(True, [0.1, 0.2])] * 3, threshold=0.5)["auroc"] is None


def test_only_first_half_scored():
    late = [episode(False, [0.1, 0.1, 0.9, 0.9]), episode(True, [0.2, 0.2, 0.2, 0.2])]
    assert surprise_metrics(late, threshold=0.5)["auroc"] == 0.0
