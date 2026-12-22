from fabmind import scripted, simulator as sim
from fabmind.view import CaseView


def test_finds_a_clear_cause_and_stays_quiet_without_one():
    c = sim.make_case((61, 3), "single", ("tool_offset",))
    s = scripted.investigate(CaseView(c.tables))
    assert (s[0].step, s[0].entity) == (c.faults[0].step, c.faults[0].entity)
    assert scripted.investigate(CaseView(sim.make_case((61, 4), "none").tables)) == []
