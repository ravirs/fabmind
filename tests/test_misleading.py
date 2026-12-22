"""Misleading cases must hold an innocent factor that shadows the real cause."""
import pytest

from fabmind import simulator as sim


@pytest.mark.parametrize("ft", ["tool_offset", "chamber_fault", "recipe_change", "material_batch", "queue_time"])
def test_lookalike_overlaps_but_is_not_the_cause(ft):
    c = sim.make_case((5, 5), "misleading", (ft,))
    f, h = c.faults[0], c.tables["history"]
    col = "tool" if f.column == "queue_hours" else f.column
    lots = h.drop_duplicates(["lot", "wafer", "step"])
    if f.column == "queue_hours":
        cause = set(lots[(lots.step == f.step) & (lots.queue_hours > float(f.entity[1:]))].wafer)
    else:
        cause = set(lots[(lots.step == f.step) & (lots[col] == f.entity)].wafer)
    best = 0.0
    for key, g in lots[lots[col] != ""].groupby(["step", col]):
        if key != (f.step, f.entity):
            w = set(g.wafer)
            best = max(best, len(cause & w) / len(cause))
    assert best > 0.8
