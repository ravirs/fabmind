import numpy as np
import pytest

torch = pytest.importorskip("torch")
from fabmind import labeller  # noqa: E402


def test_split_keeps_groups_whole_and_covers_classes():
    rng = np.random.default_rng(0)
    group = np.sort(rng.integers(0, 400, 3000))
    label = rng.choice(8, 3000, p=[.3, .05, .2, .2, .1, .02, .05, .08])
    part = labeller.split(label, group)
    assert (part >= 0).all()
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert not set(group[part == a]) & set(group[part == b])
    assert all(len(set(label[part == p])) == 8 for p in range(3))
    assert 0.6 < np.mean(part == 0) < 0.8


def test_macro_f1():
    assert labeller.macro_f1(np.arange(8), np.arange(8))[0] == 1.0
    assert labeller.macro_f1(np.zeros(8, int), np.arange(8))[0] == pytest.approx((2 / 9) / 8)
