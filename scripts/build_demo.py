"""Record real runs on development cases for the static demo page.

    python scripts/build_demo.py DATA_DIR ANSWER_DIR docs/demo-data.js
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fabmind import baseline, scripted, simulator as sim, tools  # noqa: E402
from fabmind.detector import bad_wafers, detect  # noqa: E402
from fabmind.scorer import matches  # noqa: E402
from fabmind.view import CaseView, Factor  # noqa: E402


def r(x, n=4):
    return round(float(x), n)


def record(folder, answer):
    t = sim.load_tables(folder)
    v = CaseView(t)
    problems = detect(v)
    script = scripted.investigate(v)
    usual = baseline.commonality(t)
    chosen, why = [], {}
    for who, found in (("FabMind", script[:3]), ("usual", usual[:1])):
        for k, s in enumerate(found):
            f = Factor(s.step, s.column, s.entity)
            if f not in chosen:
                chosen.append(f)
            why.setdefault(f, {})[who] = k + 1
    order = np.argsort([v.hours[v.lot == g, 0].min() for g in range(v.lot.max() + 1)])
    bad = bad_wafers(v)
    suspects = []
    for f in chosen:
        m = v.exposed(f)
        rival = next((g for g in chosen if g != f), None)
        alone, link = tools.matched_compare(v, f), tools.sensor_link(v, f)
        matched = tools.matched_compare(v, f, (rival,)) if rival else None
        on = tools.onset(v, f)
        suspects.append(dict(
            step=f.step, column=f.column, entity=f.entity, rank=why[f].get("FabMind"), usual=why[f].get("usual"),
            correct=any(matches(f, x) for x in answer["faults"]), wafers=int(m.sum()),
            lots=[[r(v.y[(v.lot == g) & m].mean()) if ((v.lot == g) & m).any() else None,
                   r(v.y[(v.lot == g) & ~m].mean()) if ((v.lot == g) & ~m).any() else None] for g in order],
            alone=dict(effect=r(alone.effect), p=float(f"{alone.p_value:.2g}")),
            matched=matched and dict(rival=rival.entity, effect=r(matched.effect), p=float(f"{matched.p_value:.2g}"),
                                     separable=matched.detail["share_separable"]),
            sensor=dict(name=link.detail["sensor"], corr=r(link.effect, 2), p=float(f"{link.p_value:.2g}")),
            onset=dict(p=r(on.p_value, 3), **{k: on.detail.get(k) for k in ("shape", "hours", "maintenance_at_onset")})))
    healthy = (v.maps[~bad] == 2).mean(0)
    maps = [dict(wafers=len(p.wafers), loss=r(p.mean_loss, 3),
                 cells=[[int(round(100 * x)) if on else -1 for x, on in zip(row, o)]
                        for row, o in zip(np.clip((v.maps[p.wafers] == 2).mean(0) - healthy, 0, 1), sim.ON_WAFER)])
            for p in problems]
    if not maps:
        maps = [dict(wafers=0, loss=0, cells=[[int(round(100 * x)) if on else -1 for x, on in zip(row, o)]
                                              for row, o in zip(np.clip(healthy - np.median(healthy), 0, 1), sim.ON_WAFER)])]
    return dict(id=folder.name, kind=answer["kind"], suspects=suspects, maps=maps, bad=int(bad.sum()),
                faults=[{k: f[k] for k in ("fault_type", "step", "entity")} for f in answer["faults"]])


if __name__ == "__main__":
    data, ans, out = map(Path, sys.argv[1:4])
    cases = []
    for d in sorted(data.iterdir()):
        cases.append(record(d, json.loads((ans / f"{d.name}.json").read_text())))
    if len(sys.argv) > 4:
        cases = [next(c for c in cases if c["id"] == i) for i in sys.argv[4].split(",")]
    out.write_text("// Recorded by scripts/build_demo.py from simulated development cases.\nconst CASES = "
                   + json.dumps(cases, separators=(",", ":")) + ";\n")
    for c in cases:
        print(c["id"], c["kind"], c["faults"], [(s["entity"], s["rank"], s["usual"], s["correct"], s["matched"] and s["matched"]["p"], s["sensor"]["p"]) for s in c["suspects"]])
