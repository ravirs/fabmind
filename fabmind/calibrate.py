"""Week 1 gate: does the standard check work on clear cases and fail on misleading ones?

Uses fresh cases built in memory, apart from the development and sealed sets.
python -m fabmind.calibrate [cases per kind] [seed]
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import pandas as pd

from . import baseline, scorer, scripted, simulator as sim
from .detector import detect
from .view import CaseView

TYPES = [f for f in sim.FAULT_TYPES if f != sim.SEALED_ONLY]


def one(a):
    i, kind, seed = a
    ft = TYPES[i % len(TYPES)]
    fts = {"none": (), "double": (ft, TYPES[(i + 1 + i // len(TYPES) % (len(TYPES) - 1)) % len(TYPES)])}.get(kind, (ft,))
    c = sim.make_case((seed, sim.KINDS.index(kind), i), kind, fts)
    v = CaseView(c.tables)
    problems = detect(v)
    ans = dict(kind=kind, faults=[asdict(f) for f in c.faults])
    rows = [dict(method=m, fault=ft, detected=bool(problems), n_problems=len(problems), **scorer.score(fn(), ans))
            for m, fn in (("plain", lambda: baseline.commonality(c.tables)),
                          ("adjusted", lambda: baseline.commonality_adjusted(c.tables)),
                          ("scripted", lambda: scripted.investigate(v)))]
    return rows


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 140
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 90210
    with ProcessPoolExecutor() as ex:
        rows = [r for rs in ex.map(one, [(i, k, seed) for k in ("single", "misleading", "double", "none") for i in range(n)],
                                   chunksize=4) for r in rs]
    d = pd.DataFrame(rows)
    d[["top1", "top3", "false_alarm"]] = d[["top1", "top3", "false_alarm"]].astype(float)
    print(d.groupby(["method", "kind"])[["top1", "top3", "false_alarm"]].mean().round(3).to_string())
    one_each = d[d.method == "plain"]
    print("\ndetector: share of cases flagged, mean number of problems")
    print(one_each.groupby("kind")[["detected", "n_problems"]].mean().round(3).to_string())
    f = d[d.kind.isin(["single", "misleading"])]
    print(f.pivot_table(index="fault", columns=["method", "kind"], values="top1").round(2).to_string())
