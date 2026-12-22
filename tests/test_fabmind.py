import json
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from fabmind import baseline, scorer, simulator as sim


@pytest.fixture(scope="module", params=sim.FAULT_TYPES)
def case(request):
    return sim.make_case((1, 2), "single", (request.param,))


def test_same_seed_same_data():
    a, b = (sim.make_case((7, 0), "misleading", ("tool_offset",)) for _ in range(2))
    for k in a.tables:
        pd.testing.assert_frame_equal(a.tables[k], b.tables[k])
    assert a.faults == b.faults
    c = sim.make_case((8, 0), "misleading", ("tool_offset",))
    assert not a.tables["wafers"].equals(c.tables["wafers"])


def exposed(c, f):
    h = c.tables["history"].merge(c.tables["wafers"][["wafer", "slot"]], on="wafer")
    h = h[h["step"] == f.step]
    if f.column == "queue_hours":
        m = h["queue_hours"] > float(f.entity[1:])
    elif f.column == "tool+slot":
        m = (h["tool"] == f.entity.split("/")[0]) & (h["slot"] <= 3)
    else:
        m = h[f.column] == f.entity
    m &= h["start_time"] >= sim.T0 + pd.Timedelta(hours=f.onset_hours) - pd.Timedelta(seconds=2)
    return set(h.loc[m, "wafer"])


def test_planted_cause_is_in_tables_and_hurts_yield(case):
    f = case.faults[0]
    w = case.tables["wafers"]
    hit = w["wafer"].isin(exposed(case, f))
    assert hit.sum() >= f.affected_wafers
    assert w.loc[~hit, "die_yield"].mean() - w.loc[hit, "die_yield"].mean() > 0.04


def test_table_shapes_and_map_yield(case):
    t = case.tables
    n = sim.N_LOTS * sim.WAFERS_PER_LOT
    assert len(t["wafers"]) == t["wafers"]["wafer"].nunique() == n
    assert len(t["history"]) == n * sim.N_STEPS
    first = t["wafer_maps"]["map"].iloc[0]
    assert first.count(1) / (first.count(1) + first.count(2)) == pytest.approx(t["wafers"]["die_yield"].iloc[0], abs=1e-4)


def test_post_maintenance_starts_at_a_maintenance_event():
    c = sim.make_case((3, 1), "single", ("post_maintenance",))
    f, m = c.faults[0], c.tables["maintenance"]
    gap = (m.loc[m["tool"] == f.entity, "time"] - sim.T0).dt.total_seconds() / 3600 - f.onset_hours
    assert gap.abs().min() < 0.001


def test_answers_kept_apart(tmp_path):
    c = sim.make_case((1, 1), "none")
    with pytest.raises(ValueError):
        sim.write_case(c, "x", tmp_path, tmp_path / "answers")
    sim.write_case(c, "x", tmp_path / "d", tmp_path / "a")
    assert not list((tmp_path / "d").rglob("*.json"))
    assert json.loads((tmp_path / "a/x.json").read_text())["faults"] == []
    assert set(sim.load_tables(tmp_path / "d/x")) == set(c.tables)


def test_split_mix():
    dev, sealed = sim.plan_split("dev", 1), sim.plan_split("sealed", 1)
    assert (len(dev), len(sealed)) == (60, 120)
    assert sim.SEALED_ONLY not in {f for _, fs in dev for f in fs}
    assert {f for _, fs in sealed for f in fs} == set(sim.FAULT_TYPES)


def test_wrong_fault_count_rejected():
    with pytest.raises(ValueError):
        sim.make_case(1, "double", ("tool_offset",))


def test_commonality_on_a_hand_made_example():
    wafers = pd.DataFrame(dict(wafer=[f"w{i}" for i in range(40)], product="P1",
                               die_yield=[0.5] * 10 + [0.90, 0.91, 0.92] * 10))
    hist = pd.DataFrame(dict(wafer=wafers["wafer"], step="S1", tool=["A"] * 12 + ["B"] * 28,
                             chamber="", recipe="R1", material=""))
    out = baseline.commonality(dict(wafers=wafers, history=hist))
    assert [s.entity for s in out] == ["A"]


def test_scorer():
    f = [dict(step="S1", column="tool", entity="A"), dict(step="S2", column="tool", entity="B")]
    s = [NS(**x) for x in f] + [NS(step="S3", column="tool", entity="C")]
    assert scorer.score([s[2], s[0]], dict(kind="double", faults=f)) == dict(kind="double", top1=False, part1=False, top3=False)
    assert scorer.score([s[1], s[2], s[0]], dict(kind="double", faults=f)) == dict(kind="double", top1=True, part1=True, top3=True)
    assert scorer.score([], dict(kind="none", faults=[]))["false_alarm"] is False
