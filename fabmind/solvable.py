"""Check that hard cases can be solved, and that no single factor solves them.

For each fresh case, compares how much yield variation the true cause explains
with the best single factor the script would consider.
python -m fabmind.solvable [cases per type] [seed]
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np
import pandas as pd

from . import baseline, scorer, scripted, simulator as sim, tools
from .view import CaseView, Factor


def share(x, y, strata):
    x = tools._center(x.astype(float), strata)
    return float((x @ y) ** 2 / max(x @ x, 1e-9) / (y @ y))


def one(a):
    ft, i, seed = a
    c = sim.make_case((seed, sim.HARD_TYPES.index(ft), i), "hard", (ft,))
    v, f = CaseView(c.tables), c.faults[0]
    strata = np.unique(v.product, return_inverse=True)[1]
    y = tools._center(v.yield_, strata)
    rule = [Factor(*p) for p in f.parts]
    m = v.exposed(rule)
    if f.onset_hours and f.fault_type == "shared_supply":
        i_s = v.step_index(f.step)
        m &= v.hours[:, i_s] >= f.onset_hours - (v.t0 - np.datetime64(sim.T0)) / np.timedelta64(1, "h") - 0.01
    best = max(share(k.x, y, strata) for k in scripted._candidates(v))
    ans = dict(kind="hard", faults=[asdict(f)])
    s = {k: scorer.score(r, ans) for k, r in (("scripted", scripted.investigate(v)),
                                             ("adjusted", baseline.commonality_adjusted(c.tables)))}
    return dict(type=ft, truth=share(m, y, strata), best_single=best,
                **{f"{k}_{q}": s[k][q] for k in s for q in ("top1", "part1")})


if __name__ == "__main__":
    n, seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20, int(sys.argv[2]) if len(sys.argv) > 2 else 4242
    with ProcessPoolExecutor() as ex:
        d = pd.DataFrame(ex.map(one, [(t, i, seed) for t in sim.HARD_TYPES for i in range(n)], chunksize=2))
    d["truth_wins"] = d.truth > d.best_single
    print(d.groupby("type").mean(numeric_only=False).astype(float).round(2).to_string())
    print("\nall", d.drop(columns="type").astype(float).mean().round(2).to_dict())
