"""Hand-made examples where the right answer is known in advance."""
import numpy as np
import pandas as pd
import pytest

from fabmind import simulator as sim, tools
from fabmind.detector import detect
from fabmind.view import CaseView, Factor

A = Factor("S1", "tool", "A")
X = Factor("S2", "tool", "X")


def fab(effect, tool1, tool2=None, product=None, queue=None, sensor=None, pm=(), lots=40, per=10, seed=0):
    """Lots pass two steps one day apart. `effect(lot, slot)` is the yield change."""
    rng = np.random.default_rng(seed)
    L, W = np.repeat(np.arange(lots), per), np.tile(np.arange(1, per + 1), lots)
    prod = np.array(product if product is not None else ["P"] * lots)[L]
    y = 0.9 + rng.normal(0, 0.005, lots)[L] + rng.normal(0, 0.01, lots * per) + np.array([effect(l, s) for l, s in zip(L, W)])
    y = y - 0.1 * (prod == "Q")
    wafers = pd.DataFrame(dict(wafer=[f"L{l}-{s}" for l, s in zip(L, W)], lot=[f"L{l}" for l in L], slot=W,
                               product=prod, die_yield=y))
    t0 = pd.Timestamp("2026-01-01")
    tool2 = tool2 or ["X" if rng.random() < .5 else "Y" for _ in range(lots)]
    parts = []
    for k, (s, tl) in enumerate((("S1", tool1), ("S2", tool2))):
        q = np.array(queue if (queue is not None and k == 1) else rng.uniform(1, 5, lots))[L]
        sv = np.array(sensor)[L] + rng.normal(0, .2, len(L)) if (sensor is not None and k == 0) else rng.normal(0, 1, len(L))
        parts.append(pd.DataFrame(dict(wafer=wafers.wafer, lot=wafers.lot, step=s, tool=np.array(tl)[L], chamber="",
                                       recipe="R1", material="", start_time=t0 + pd.to_timedelta(L * 24 + k, unit="h"),
                                       queue_hours=q, sensor_1=sv)))
    maint = pd.DataFrame([(t, t0 + pd.Timedelta(hours=h)) for t, h in pm], columns=["tool", "time"])
    maint["time"] = pd.to_datetime(maint["time"])
    return CaseView(dict(wafers=wafers, history=pd.concat(parts), maintenance=maint))


ALT = ["A" if l % 2 else "B" for l in range(40)]


def test_matched_compare_finds_size_of_effect():
    r = tools.matched_compare(fab(lambda l, s: -0.05 * (l % 2), ALT), A)
    assert r.effect == pytest.approx(-0.05, abs=0.01) and r.p_value < 1e-6


def test_matched_compare_clears_an_innocent_paired_tool():
    paired = ["X" if (l % 2) != (l % 10 == 0) else "Y" for l in range(40)]
    v = fab(lambda l, s: -0.05 * (l % 2), ALT, paired)
    assert tools.matched_compare(v, X).p_value < 1e-3          # looks guilty alone
    r = tools.matched_compare(v, X, (A,))
    assert abs(r.effect) < 0.01 and r.p_value > 0.01           # cleared once matched
    assert tools.matched_compare(v, A, (X,)).p_value < 0.01    # the real one survives


def test_matched_compare_ignores_product_mix():
    prod = ["Q" if t == "A" else "P" for t in ALT]
    prod[0], prod[1], prod[2], prod[3] = "Q", "P", "Q", "P"
    assert tools.matched_compare(fab(lambda l, s: 0, ALT, product=prod), A).p_value > 0.01


def test_identical_exposure_cannot_be_separated():
    v = fab(lambda l, s: -0.05 * (l % 2), ALT, ["X" if t == "A" else "Y" for t in ALT])
    r = tools.matched_compare(v, X, (A,))
    assert r.p_value == 1.0 and r.detail["share_separable"] == 0


def test_false_positive_rate_with_lot_effects():
    p = [tools.matched_compare(fab(lambda l, s: 0, ALT, seed=s), A).p_value for s in range(200)]
    assert np.mean(np.array(p) < 0.05) < 0.10


def test_sensor_link():
    bad = [float(l % 2 and l > 20) for l in range(40)]
    v = fab(lambda l, s: -0.05 * bad[l], ALT, sensor=bad)
    r = tools.sensor_link(v, A)
    assert r.p_value < 0.001 and r.effect < -0.8
    # An innocent tool is flagged no more often than chance allows.
    null = [tools.sensor_link(fab(lambda l, s: -0.05 * bad[l], ALT, sensor=bad, seed=i), X).p_value for i in range(100)]
    assert np.mean(np.array(null) < 0.05) < 0.12


@pytest.mark.parametrize("pm,expected", [((("A", 20.5 * 24),), True), ((("A", 100.0),), False), ((("B", 20.5 * 24),), False)])
def test_onset_sudden_and_maintenance(pm, expected):
    r = tools.onset(fab(lambda l, s: -0.05 * (l > 20), ["A"] * 40, pm=pm), A)
    assert r.p_value < 0.01 and r.detail["shape"] == "sudden"
    assert abs(r.detail["hours"] - 21 * 24) <= 48
    assert r.detail["maintenance_at_onset"] is expected


def test_onset_gradual_and_none():
    r = tools.onset(fab(lambda l, s: -0.004 * max(l - 15, 0), ["A"] * 40), A)
    assert r.detail["shape"] == "gradual" and r.p_value < 0.01
    assert tools.onset(fab(lambda l, s: 0, ["A"] * 40), A).p_value > 0.01


def test_queue_scan():
    q = [6.0 if l % 4 == 0 else 2.0 + l / 100 for l in range(40)]
    r = tools.queue_scan(fab(lambda l, s: -0.05 * (l % 4 == 0), ALT, queue=q))
    assert r.detail["step"] == "S2" and 2 < float(r.detail["factor"][1:]) < 6 and r.p_value < 0.001
    assert tools.queue_scan(fab(lambda l, s: 0, ALT)).p_value > 0.01


def test_slot_scan():
    r = tools.slot_scan(fab(lambda l, s: -0.08 * (l % 2 and s <= 3), ALT))
    assert (r.detail["step"], r.detail["factor"]) == ("S1", "A/1-3") and r.p_value < 0.001
    assert tools.slot_scan(fab(lambda l, s: 0, ALT)).p_value > 0.01


def test_unknown_factor_is_an_error():
    v = fab(lambda l, s: 0, ALT)
    for f in (Factor("S9", "tool", "A"), Factor("S1", "tool", "Z"), Factor("S1", "colour", "A")):
        with pytest.raises(ValueError):
            v.exposed(f)


def test_detector_quiet_and_loud():
    quiet = [bool(detect(CaseView(sim.make_case((44, i), "none").tables))) for i in range(6)]
    assert sum(quiet) <= 1
    c = sim.make_case((44, 1), "single", ("chamber_fault",))
    v = CaseView(c.tables)
    found = np.concatenate([p.wafers for p in detect(v)])
    f = c.faults[0]
    assert v.exposed(Factor(f.step, f.column, f.entity))[found].mean() > 0.8
