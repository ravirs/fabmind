"""Statistical tests the investigator can run. Each answers one question.

Wafers in a lot travel together, so they are not independent. Every p-value
here therefore treats the lot, not the wafer, as the unit of evidence.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import stats

from .view import CaseView, Factor


@dataclass
class TestResult:
    __test__ = False  # not a pytest class
    test: str
    question: str
    effect: float            # in the units named by `unit`
    unit: str
    p_value: float           # already corrected for looks made inside this test
    comparisons: int         # how many looks that was
    n_exposed: int
    detail: dict = field(default_factory=dict)

    def as_dict(self):
        return asdict(self)


def _clustered(x, y, lot):
    """Slope of y on x (both centred) with lot-clustered error."""
    sxx = float(x @ x)
    if sxx < 1e-9:
        return 0.0, 1.0, 0
    b = float(x @ y) / sxx
    score = np.bincount(lot, x * (y - b * x))
    info = np.bincount(lot, x * x)
    g = int((info > 1e-9).sum())
    eff = info.sum() ** 2 / (info ** 2).sum()   # effective number of lots
    if g < 3 or eff < 2.5:
        return b, 1.0, g
    se = np.sqrt((score ** 2).sum() * g / (g - 1)) / sxx
    return b, float(2 * stats.t.sf(abs(b) / max(se, 1e-12), eff - 1)), g


def _center(a, strata):
    n = np.bincount(strata)
    return a - (np.bincount(strata, a) / n)[strata]


def matched_compare(v: CaseView, factor: Factor, match: tuple[Factor, ...] = (), since_hours: float | None = None):
    """Do exposed wafers yield less than others that match on the given factors?"""
    m = v.exposed(factor)
    i = v.step_index(factor.step)
    if since_hours is not None:
        m = m & (v.hours[:, i] >= since_hours)
    keys = [np.unique(v.product, return_inverse=True)[1]] + [v.exposed(f).astype(int) for f in match]
    strata = np.unique(np.stack(keys, 1), axis=0, return_inverse=True)[1].ravel()
    x = _center(m.astype(float), strata)
    b, p, lots = _clustered(x, _center(v.yield_, strata), v.lot)
    separable = float(x @ x) / max(float(((m - m.mean()) ** 2).sum()), 1e-9)
    return TestResult("matched_compare", f"Yield of {factor.entity} at {factor.step} against matched wafers",
                      b, "yield difference", p, 1, int(m.sum()),
                      dict(lots=lots, share_separable=round(separable, 3), matched_on=[f.entity for f in match]))


def sensor_link(v: CaseView, factor: Factor):
    """Among exposed wafers, do sensor readings at that step track yield?"""
    m, i = v.exposed(factor), v.step_index(factor.step)
    best = (1.0, 0.0, 0)
    k = v.sensors.shape[2]
    for s in range(k):
        r = v.sensors[:, i, s]
        ok = m & np.isfinite(r)
        if ok.sum() < 20 or r[ok].std() < 1e-9:
            continue
        x, y = r[ok] - r[ok].mean(), v.y[ok] - v.y[ok].mean()
        b, p, _ = _clustered(x, y, v.lot[ok])
        corr = b * x.std() / max(y.std(), 1e-12)
        if p < best[0]:
            best = (p, corr, s + 1)
    return TestResult("sensor_link", f"Do sensors at {factor.step} track yield on {factor.entity}?",
                      best[1], "correlation", min(best[0] * k, 1.0), k, int(m.sum()), dict(sensor=f"sensor_{best[2]}"))


def onset(v: CaseView, factor: Factor, grid: int = 25):
    """When did exposed wafers start losing yield, suddenly or gradually?

    Compares the times with maintenance on the tool. The p-value comes from a
    permutation of lots in time, which accounts for searching over dates.
    """
    m, i = v.exposed(factor), v.step_index(factor.step)
    t, y, lot = v.hours[m, i], v.y[m], v.lot[m]
    lots, inv = np.unique(lot, return_inverse=True)
    n = np.bincount(inv)
    lt, ly = np.bincount(inv, t) / n, np.bincount(inv, y) / n
    o = np.argsort(lt)
    lt, ly = lt[o], ly[o]
    if len(lt) < 6:
        return TestResult("onset", f"When did {factor.entity} change?", 0.0, "yield difference", 1.0, 1, int(m.sum()),
                          dict(reason="too few lots"))
    cuts = np.unique(np.linspace(2, len(lt) - 2, min(grid, len(lt) - 3)).astype(int))
    step = np.stack([(np.arange(len(lt)) >= c).astype(float) for c in cuts])
    ramp = np.stack([np.clip(lt - lt[c], 0, None) for c in cuts])

    def gain(X, yy):
        X = X - X.mean(1, keepdims=True)
        yy = yy - yy.mean()
        b = X @ yy / np.maximum((X ** 2).sum(1), 1e-12)
        return np.where(b < 0, b ** 2 * (X ** 2).sum(1), 0.0)

    gs, gr = gain(step, ly), gain(ramp, ly)
    rng = np.random.default_rng(0)
    null = [max(gain(step, q).max(), gain(ramp, q).max()) for q in (rng.permutation(ly) for _ in range(499))]
    p = (1 + sum(x >= max(gs.max(), gr.max()) - 1e-15 for x in null)) / 500
    shape = "gradual" if gr.max() > gs.max() else "sudden"
    c = int(cuts[int(np.argmax(gr if shape == "gradual" else gs))])
    d = dict(shape=shape, hours=round(float(lt[c]), 1), previous_lot_hours=round(float(lt[c - 1]), 1))
    if factor.column in ("tool", "chamber", "tool+slot"):
        name = factor.entity.split("/")[0]
        pm = v.maintenance.loc[v.maintenance["tool"] == name, "time"].to_numpy()
        hrs = (pm - v.t0) / np.timedelta64(1, "h")
        d["maintenance_hours"] = [round(float(h), 1) for h in hrs]
        # Consistent with maintenance when an event falls between the last good and first bad lot.
        d["maintenance_at_onset"] = bool(((hrs > lt[c - 1] - 1) & (hrs <= lt[c] + 1)).any())
    return TestResult("onset", f"When did {factor.entity} at {factor.step} change?",
                      float(ly[c:].mean() - ly[:c].mean()), "yield difference", p, 1, int(m.sum()), d)


def queue_scan(v: CaseView, quantiles=(0.6, 0.7, 0.75, 0.8, 0.9)):
    """Does waiting too long before any step cost yield? Returns the worst step."""
    y, best, looks = _center(v.yield_, np.unique(v.product, return_inverse=True)[1]), None, 0
    for i, s in enumerate(v.steps):
        q = v.col["queue_hours"][:, i]
        for u in np.unique(np.quantile(q, quantiles)):
            x = (q > u).astype(float)
            if not 0 < x.sum() < v.n:
                continue
            looks += 1
            b, p, _ = _clustered(x - x.mean(), y, v.lot)
            gain = b * b * float(((x - x.mean()) ** 2).sum()) if b < 0 else 0.0
            if best is None or gain > best[0]:
                best = (gain, b, p, s, float(u), int(x.sum()))
    _, b, p, s, u, n = best
    return TestResult("queue_scan", "Does a long wait before any step cost yield?", b, "yield difference",
                      min(p * looks, 1.0), looks, n, dict(step=s, factor=f">{u:.2f}"))


def slot_scan(v: CaseView, first: int = 3):
    """Do the first wafers in each lot suffer on any tool? Compares within lots."""
    early, best, looks = v.slot <= first, None, 0
    gap = np.array([v.y[(v.lot == g) & early].mean() - v.y[(v.lot == g) & ~early].mean() for g in range(v.lot.max() + 1)])
    head = np.array([np.flatnonzero(v.lot == g)[0] for g in range(v.lot.max() + 1)])
    for i, s in enumerate(v.steps):
        tool = v.col["tool"][head, i]
        for t in np.unique(tool.astype(str)):
            a, b = gap[tool == t], gap[tool != t]
            if len(a) < 4 or len(b) < 4:
                continue
            looks += 1
            r = stats.ttest_ind(a, b, equal_var=False, alternative="less")
            if best is None or r.pvalue < best[0]:
                best = (float(r.pvalue), float(a.mean() - b.mean()), s, t, len(a) * first)
    p, d, s, t, n = best
    return TestResult("slot_scan", "Do the first wafers of each lot suffer on any tool?", d, "yield difference",
                      min(p * looks, 1.0), looks, n, dict(step=s, factor=f"{t}/1-{first}"))
