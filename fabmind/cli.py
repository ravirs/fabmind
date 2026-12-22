"""python -m fabmind.cli generate|baseline"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from . import baseline, scorer, scripted, simulator as sim
from .view import CaseView


def _gen(a):
    i, kind, fts, split, seed, data, ans = a
    sim.write_case(sim.make_case((seed, i), kind, fts), f"{split}-{i + 1:03d}", data, ans)


def _base(a):
    folder, ans = a
    t = sim.load_tables(folder)
    answer = json.loads((Path(ans) / f"{folder.name}.json").read_text())
    return [dict(case=folder.name, method=m, faults="+".join(f["fault_type"] for f in answer["faults"]),
                 **scorer.score(fn(t), answer))
            for m, fn in (("commonality", baseline.commonality), ("adjusted", baseline.commonality_adjusted),
                          ("scripted", lambda t: scripted.investigate(CaseView(t))))]


def summary(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["method", "kind"])[["top1", "top3", "false_alarm"]].agg(
        lambda s: pd.to_numeric(s, errors="coerce").mean())


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--split", choices=["dev", "sealed"], default="dev")
    g.add_argument("--seed", type=int, required=True)
    b = sub.add_parser("baseline")
    b.add_argument("--out", default="baseline.csv")
    for q in (g, b):
        q.add_argument("--data", required=True, type=Path)
        q.add_argument("--answers", required=True, type=Path)
    a = p.parse_args()
    with ProcessPoolExecutor() as ex:
        if a.cmd == "generate":
            jobs = [(i, k, f, a.split, a.seed, a.data, a.answers)
                    for i, (k, f) in enumerate(sim.plan_split(a.split, a.seed))]
            print(len(list(ex.map(_gen, jobs))), "cases written")
        else:
            dirs = sorted(d for d in a.data.iterdir() if d.is_dir())
            df = pd.DataFrame([r for rs in ex.map(_base, [(d, a.answers) for d in dirs]) for r in rs])
            df.to_csv(a.out, index=False)
            print(summary(df).round(3).to_string())


if __name__ == "__main__":
    main()
