import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import secom  # noqa: E402


def _fake(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 50))
    x[:, 1] = 3.0
    x[rng.random(n) < 0.3, 2] = np.nan
    fail = rng.random(n) < 1 / (1 + np.exp(3 - 2.5 * x[:, 0]))
    return x, fail, pd.Series(pd.date_range("2008-07-19", periods=n, freq="3h"))


def test_the_real_tools_find_a_planted_sensor():
    x, fail, time = _fake()
    d = secom.links(secom.as_case(x, fail, time))
    assert d.p.idxmin() == 0 and d["corr"][0] < 0 and d.p[0] * 50 < 0.05
    assert not d.usable[1] and d.usable.sum() == 49


def test_prediction_learns_only_from_the_training_records():
    x, fail, time = _fake()
    lot = pd.factorize(time.dt.date)[0]
    early = np.arange(600) < 400
    a = secom.fit_predict(x, fail, lot, early, ~early, "fabmind")
    assert secom.ber(fail[~early], a > 0)["ber"] < 35
    other = fail.copy()
    other[~early] = ~other[~early]
    assert np.array_equal(a, secom.fit_predict(x, other, lot, early, ~early, "fabmind"))


def test_balanced_error_rate():
    f = np.array([1, 1, 0, 0, 0, 0], bool)
    assert secom.ber(f, f)["ber"] == 0 and secom.ber(f, ~f)["ber"] == 100 and secom.ber(f, f | True)["ber"] == 50
