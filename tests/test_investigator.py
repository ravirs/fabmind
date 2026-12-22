"""The investigator with a stand-in model. No paid calls."""
import json
from types import SimpleNamespace as NS

import pytest

from fabmind import evaluate, scorer, simulator as sim
from fabmind.investigator import TOOLS, investigate
from fabmind.session import Refused, Session, unsupported_numbers


def asdicts(c):
    from dataclasses import asdict
    return dict(kind=c.kind, faults=[asdict(f) for f in c.faults])


@pytest.fixture(scope="module")
def pair():
    return sim.make_case((12, 1), "hard", ("tool_pair",))


def conds(case):
    return [dict(step=s, column=c, value=v) for s, c, v in case.faults[0].parts]


class StandIn:
    """Plays a list of turns. A turn is a list of (tool, input) or a function of the messages."""
    def __init__(self, turns, tokens=1000, stop=None):
        self.turns, self.tokens, self.stop, self.requests = list(turns), tokens, stop, []
        self.beta = NS(messages=self)

    def create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw, default=lambda b: vars(b))))
        t = self.turns.pop(0) if self.turns else []
        t = t(kw["messages"]) if callable(t) else t
        blocks = [NS(type="tool_use", id=f"u{len(self.requests)}_{i}", name=n, input=x) for i, (n, x) in enumerate(t)]
        return NS(content=blocks or [NS(type="text", text="hm")], stop_reason=self.stop or ("tool_use" if t else "end_turn"),
                  usage=NS(input_tokens=1000, output_tokens=min(self.tokens, kw["max_tokens"]), cache_read_input_tokens=0, cache_creation_input_tokens=0))


def report(c, tid, finding, summary="Two tools together cause the loss."):
    return [("submit_report", dict(summary=summary, causes=[dict(
        conditions=conds(c), since_hours=None, mechanism="combination", confidence="high",
        evidence=[dict(test_id=tid, finding=finding)], confirming_experiment="Split a lot across the other tool.")]))]


COMPARE = lambda c: [("compare", dict(conditions=conds(c), since_hours=None, match_on=[]))]  # noqa: E731


def test_full_run_refuses_a_made_up_number_then_scores(pair):
    model = StandIn([[("rank_factors", dict(adjust_for=[]))], COMPARE(pair),
                     report(pair, "t2", "Yield falls by 73.21 points."), report(pair, "t2", "Yield is clearly lower.")])
    run = investigate(pair.tables, model)
    assert run.stopped == "reported" and run.refused_reports == 1 and run.turns == 4
    assert "73.21" in model.requests[3]["messages"][-1]["content"][0]["content"]
    assert scorer.score(run.suspects, asdicts(pair))["top1"]


def test_history_only_grows(pair):
    model = StandIn([[("queue_scan", {}), ("slot_scan", {})], [("read_notes", dict(contains=""))], []])
    investigate(pair.tables, model)
    a, b = model.requests[0]["messages"], model.requests[1]["messages"]
    assert b[:len(a)] == a and len(b[-1]["content"]) == 2  # both results come back in one message


def test_no_answer_reaches_the_model(pair):
    model = StandIn([[("read_notes", dict(contains=""))], []])
    investigate(pair.tables, model, max_turns=2)
    sent = json.dumps(model.requests[-1]["messages"])
    assert "tool_pair" not in sent and "yield_loss\": 0.0" not in sent and "fault_type" not in sent


@pytest.mark.parametrize("make,why", [
    (lambda c: report(c, "t9", "Lower."), "not in the log"),
    (lambda c: report(c, "t1", "Lower."), "exactly these conditions")])
def test_report_needs_the_right_test(pair, make, why):
    s = Session(pair.tables)
    s.rank_factors()
    with pytest.raises(Refused, match=why):
        s.submit_report(**make(pair)[0][1])


def test_significance_uses_every_look(pair):
    s = Session(pair.tables)
    p = s.compare(conds(pair))["p_value"]
    s.looks = int(0.06 / p) + 2
    with pytest.raises(Refused, match="stays significant"):
        s.submit_report(**report(pair, "t1", "Lower.")[0][1])


def test_innocent_factor_is_refused():
    c = sim.make_case((12, 5), "none")
    s = Session(c.tables)
    tool = c.tables["history"]["tool"].iloc[0]
    k = [dict(step=c.tables["history"]["step"].iloc[0], column="tool", value=tool)]
    s.compare(k)
    with pytest.raises(Refused):
        s.submit_report("Nothing.", [dict(conditions=k, mechanism="other", confidence="low", confirming_experiment="",
                                          evidence=[dict(test_id="t1", finding="Lower.")])])
    assert s.submit_report("No cause holds up.", [])["accepted"]


def test_quoted_numbers():
    r = [dict(yield_difference=-0.0834, p_value=1.2e-9, wafers=164)]
    assert unsupported_numbers("8.3 points lower on 164 wafers of ETCH02-A at S14_etch, p 1.2e-9, see t7", r) == []
    assert unsupported_numbers("9.1 points lower on 200 wafers", r) == ["9.1", "200"]


def test_spending_stops_at_the_limit(pair):
    model = StandIn([[("queue_scan", {})]] * 30, tokens=10000)   # about $0.20 a turn
    run = investigate(pair.tables, model, max_dollars=1.0)
    assert run.stopped == "out_of_budget" and run.dollars <= 1.0
    assert "nearly spent" in json.dumps(model.requests[-1]["messages"])


@pytest.mark.parametrize("stop,expected", [("refusal", "refused"), (None, "gave_up")])
def test_other_endings(pair, stop, expected):
    assert investigate(pair.tables, StandIn([], stop=stop)).stopped == expected


def test_bad_requests_are_returned_as_errors(pair):
    model = StandIn([[("compare", dict(conditions=[], since_hours=None, match_on=[])), ("nope", {}),
                      ("onset", dict(step="S99", column="tool", value="A"))], []])
    investigate(pair.tables, model, max_turns=2)
    assert [r["is_error"] for r in model.requests[1]["messages"][-1]["content"][:3]] == [True] * 3


def test_every_tool_runs(pair):
    s, k = Session(pair.tables), conds(pair)
    one = dict(step=k[0]["step"], column="tool", value=k[0]["value"])
    s.split_wafers(k[:1]), s.interaction(k[:1], k[1:]), s.sensor_link(**one), s.onset(**one), s.queue_scan(), s.slot_scan()
    assert s.yield_table(k[0]["step"], ["tool", "shift"], 48)["rows"]
    assert s.split_wafers(k[:1])["top"][0]["value"] == k[1]["value"]     # finds the second tool
    json.dumps(s.log)
    assert {t["name"] for t in TOOLS} <= set(dir(s))


@pytest.mark.parametrize("ft", sim.HARD_TYPES)
def test_true_hard_cause_passes_the_report_check(ft):
    c = sim.make_case((13, 2), "hard", (ft,))
    s = Session(c.tables)
    s.compare(conds(c))
    s.submit_report("One cause explains the loss.", report(c, "t1", "Yield is lower.")[0][1]["causes"])
    assert scorer.score(s.report, asdicts(c))["top1"]


def test_evaluation_stops_before_the_total_limit(tmp_path, pair, capsys):
    for i in range(3):
        sim.write_case(pair, f"c{i}", tmp_path / "d", tmp_path / "a")
    model = StandIn([x for _ in range(3) for x in (COMPARE(pair), report(pair, "t1", "Lower."))], tokens=10000)
    cases = sorted((tmp_path / "d").iterdir())
    df = evaluate.evaluate(cases, tmp_path / "a", model, total_dollars=1.6, per_case=1.0, out=tmp_path / "o")
    ai = df[df.method == "ai"]
    assert len(ai) == 2 and ai.top1.all() and not df[df.method == "scripted"].top1.any()
    assert "stopped at" in capsys.readouterr().out
