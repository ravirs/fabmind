"""Score the AI investigator against the scripted one on written cases.

    python -m fabmind.evaluate DATA ANSWERS --total-dollars 20 --per-case 2

Costs money. It stops starting cases once the total limit could be passed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import scorer, scripted
from .investigator import investigate
from .simulator import load_tables
from .view import CaseView


def evaluate(cases, answers, client, total_dollars, per_case, out: Path, **kw) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    rows, spent = [], 0.0
    for d in cases:
        if spent + per_case > total_dollars:
            print(f"stopped at ${spent:.2f}: the next case could pass the ${total_dollars:.2f} limit")
            break
        tables = load_tables(d)
        run = investigate(tables, client, per_case, **kw)
        spent += run.dollars
        (out / f"{d.name}.json").write_text(json.dumps(run.as_dict()))
        # The answer is opened only after the investigation has ended.
        ans = json.loads((Path(answers) / f"{d.name}.json").read_text())
        faults = "+".join(f["fault_type"] for f in ans["faults"])
        for m, found in (("ai", run.suspects), ("scripted", scripted.investigate(CaseView(tables)))):
            rows.append(dict(case=d.name, method=m, faults=faults, dollars=run.dollars if m == "ai" else 0,
                             stopped=run.stopped if m == "ai" else "", **scorer.score(found, ans)))
        pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)  # keep paid results if a later case fails
        print(f"{d.name}  {run.stopped}  ${run.dollars:.2f}  total ${spent:.2f}", flush=True)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("answers", type=Path)
    p.add_argument("--total-dollars", type=float, required=True)
    p.add_argument("--per-case", type=float, default=2.0)
    p.add_argument("--limit", type=int)
    p.add_argument("--out", type=Path, default=Path("runs"))
    a = p.parse_args()
    import anthropic
    from .cli import summary
    cases = sorted(d for d in a.data.iterdir() if d.is_dir())[:a.limit]
    df = evaluate(cases, a.answers, anthropic.Anthropic(), a.total_dollars, a.per_case, a.out)
    if len(df):
        print(summary(df).round(3).to_string())


if __name__ == "__main__":
    main()
