import json

import pytest

from fabmind import casefile as cf, simulator as sim
from fabmind.view import Factor


def _parts(f):
    return [Factor(*p) for p in f.parts] if f.parts else [Factor(f.step, f.column, f.entity)]


@pytest.fixture(scope="module")
def double():
    return sim.make_case((2701, 3), "double", ("tool_offset", "queue_time"))


@pytest.fixture(scope="module")
def answer(double, tmp_path_factory):
    d = tmp_path_factory.mktemp("w")
    sim.write_case(double, "c", d / "data", d / "answers")
    return json.loads((d / "answers" / "c.json").read_text())


def test_every_finding_comes_from_a_logged_test(double):
    c = cf.CaseFile("c", double.tables)
    ids = {e["id"] for e in c.session.log}
    assert c.suspicions and all(s.evidence and {e["entry"]["id"] for e in s.evidence} <= ids for s in c.suspicions)
    assert c.session.looks > 1000   # the script's own search is counted
    assert all(c.explain(e)[0] in (cf.SUPPORTS, cf.AGAINST, cf.NEUTRAL) for s in c.suspicions for e in s.evidence)


@pytest.mark.parametrize("d,p,want", [(-0.10, 0.2, cf.NEUTRAL), (-0.01, 0.2, cf.AGAINST), (0.02, 0.01, cf.AGAINST),
                                      (-0.08, 0.001, cf.SUPPORTS)])
def test_thin_proof_is_not_evidence_against(double, d, p, want):
    c = cf.CaseFile("c", double.tables)
    e = dict(purpose="rival", rival="X at S1", alone=-0.09,
             entry=dict(result=dict(yield_difference=d, p_value=p, wafers=300, separable=0.5)))
    assert c.explain(e)[0] == want


def test_answer_stays_shut_until_the_review_is_finished(double, answer):
    c = cf.CaseFile("c", double.tables)
    with pytest.raises(ValueError):
        cf.check(c, answer)
    with pytest.raises(ValueError):
        c.finish()
    for s in c.suspicions:
        c.decide(s, "rejected")
    c.finish()
    assert all(f["result"] != "found" for f in cf.check(c, answer)["faults"])
    with pytest.raises(ValueError):
        c.decide(c.suspicions[0], "accepted")


def test_check_tells_right_from_wrong(double, answer):
    c = cf.CaseFile("c", double.tables)
    for s in c.suspicions:
        c.decide(s, "rejected")
    for f in double.faults:
        s = c.test(_parts(f))
        c.decide(next((x for x in c.suspicions if x.key == s.key), s), "accepted")
    wrong = c.test([Factor(c.v.steps[0], "shift", "night")])
    c.decide(wrong, "accepted")
    c.finish()
    r = cf.check(c, answer)
    assert [f["result"] for f in r["faults"]] == ["found", "found"] and r["wrong"] == [cf.name(wrong.parts)]


def test_review_survives_a_restart(double, tmp_path):
    c = cf.CaseFile("c", double.tables)
    c.decide(c.suspicions[0], "accepted", " fits the sensor ")
    own = c.test([Factor(c.v.steps[2], "shift", "night")])
    c.decide(own, "rejected", "no")
    c.save(tmp_path)
    d = cf.CaseFile("c", double.tables)
    assert d.restore(tmp_path) and not d.finished
    assert [(s.key, s.source, s.decision, s.comment) for s in d.suspicions] == \
           [(s.key, s.source, s.decision, s.comment) for s in c.suspicions]
    (tmp_path / "c.json").write_text("{broken")
    assert not cf.CaseFile("c", double.tables).restore(tmp_path)


def test_shared_supply_case_lists_each_suspect_once_and_reopens(tmp_path):
    # A case like this once listed one tool twice, and its finished review reopened as unfinished.
    for i in range(4):
        case = sim.make_case((86839, i), "hard", ("shared_supply",))
        c = cf.CaseFile("s", case.tables)
        assert len({s.key for s in c.suspicions}) == len(c.suspicions)
        for s in c.suspicions:
            c.decide(s, "accepted")
        c.finish()
        c.save(tmp_path)
        again = cf.CaseFile("s", case.tables)
        assert again.restore(tmp_path) and again.finished


def test_combination_can_be_tested_and_found():
    case = sim.make_case((4242, 1), "hard", ("tool_pair",))
    c = cf.CaseFile("h", case.tables)
    s = c.test(_parts(case.faults[0]))
    assert c.explain(s.evidence[0])[0] == cf.SUPPORTS
    assert c.explained([s]) > max(c.explained([x]) for x in c.suspicions) if c.suspicions else True


def test_app_from_empty_folder_to_checked_answer(tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    for n in ("data", "answers", "reviews"):
        monkeypatch.setenv(f"FABMIND_{n.upper()}", str(tmp_path / n))
    at = testing.AppTest.from_file("../app.py", default_timeout=60).run()
    assert not at.exception and "practice" in at.header[0].value
    for i, (k, f) in enumerate([("single", ("tool_offset",)), ("none", ())]):
        sim.write_case(sim.make_case((2701, i), k, f), f"case-{i}", tmp_path / "data", tmp_path / "answers")
    at = testing.AppTest.from_file("../app.py", default_timeout=60).run()
    assert not at.exception

    def button(label):
        return next(b for b in at.button if b.label == label)

    assert button("Finish the review").disabled
    seen = " ".join(m.value for m in at.markdown)
    assert "was a real cause" not in seen
    button("Test it").click().run()
    assert not at.exception
    n = len(at.get("button_group"))
    assert n >= 1
    for k in range(n):
        at.get("button_group")[k].set_value("Accept" if k == 0 else "Reject").run()
        assert not at.exception
    button("Finish the review").click().run()
    assert not at.exception
    assert any("You found it" in s.value for s in at.success)
    assert json.loads((tmp_path / "reviews" / "case-0.json").read_text())["finished"]
    at.selectbox(key="case").set_value("case-1").run()
    assert not at.exception and any("No yield problem" in s.value for s in at.success)
    button("Finish the review").click().run()
    assert not at.exception and any("healthy all along" in m.value for m in at.markdown)
