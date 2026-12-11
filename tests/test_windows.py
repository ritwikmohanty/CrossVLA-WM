import pytest

from crossvla.data.windows import make_windows


def test_interior_window():
    w = make_windows(0, 100)[10]
    assert w.action_idx.tolist() == list(range(10, 26))
    assert not w.action_pad.any()


def test_tail_window_padded():
    w = make_windows(0, 100)[95]
    assert w.action_idx.tolist()[-1] == 99
    assert w.action_pad.sum() == 11


def test_future_beyond_end_invalid():
    w = make_windows(0, 100)[90]
    assert w.future_valid.tolist() == [True, True, False]
    assert w.future_idx.max() <= 99


def test_progress():
    windows = make_windows(0, 100)
    assert windows[0].progress == pytest.approx(16 / 100)
    assert windows[-1].progress == 1.0


def test_stride():
    assert [w.t for w in make_windows(3, 10, stride=4)] == [0, 4, 8]
