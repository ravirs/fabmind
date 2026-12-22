"""Week 1 gate: does the standard check work on clear cases and fail on misleading ones?

Uses fresh cases built in memory, apart from the development and sealed sets.
python -m fabmind.calibrate [cases per kind] [seed]
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import pandas as pd

from . import baseline, scorer, simulator as sim

TYPES = [f for f in sim.FAULT_TYPES if f != sim.SEALED_ONLY]


def one(a):
    i, kind, seed = a
    ft = TYPES[i % len(TYPES)]
    c = sim.make_case((seed, sim.KINDS.index(kind), i), kind, () if kind == "none" else (ft,))
    ans = dict(kind=kind, faults=[asdict(f) for f in c.faults])
    return [dict(method=m, fault=ft, **scorer.score(fn(c.tables), ans))
            for m, fn in (("plain", baseline.commonality), ("adjusted", baseline.commonality_adjusted))]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 140
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 90210
    with ProcessPoolExecutor() as ex:
        rows = [r for rs in ex.map(one, [(i, k, seed) for k in ("single", "misleading", "none") for i in range(n)],
                                   chunksize=4) for r in rs]
    d = pd.DataFrame(rows)
    d[["top1", "top3", "false_alarm"]] = d[["top1", "top3", "false_alarm"]].astype(float)
    print(d.groupby(["method", "kind"])[["top1", "top3", "false_alarm"]].mean().round(3).to_string())
    f = d[d.kind != "none"]
    print(f.pivot_table(index="fault", columns=["method", "kind"], values="top1").round(2).to_string())
