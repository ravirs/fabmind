"""The standard check: what do the bad wafers have in common?

Two versions. `commonality` compares all wafers. `commonality_adjusted` first
removes each product's normal yield, which is what a careful engineer does.
Both see tools, chambers, recipes and material batches, so they are not limited
to tool faults.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

COLUMNS = ("tool", "chamber", "recipe", "material")


@dataclass
class Suspect:
    step: str
    column: str
    entity: str
    p_value: float   # corrected for every comparison made
    lift: float


def flag_bad(wafers: pd.DataFrame, by_product: bool, z: float = 2.5) -> pd.Series:
    y = wafers["die_yield"]
    groups = wafers["product"] if by_product else pd.Series("all", index=wafers.index)
    med = y.groupby(groups).transform("median")
    mad = (y - med).abs().groupby(groups).transform("median") * 1.4826
    return y < med - z * mad.clip(lower=1e-6)


def commonality(tables: dict[str, pd.DataFrame], by_product: bool = False, alpha: float = 0.01,
                top: int = 10) -> list[Suspect]:
    wafers = tables["wafers"]
    bad = pd.Series(flag_bad(wafers, by_product).to_numpy(), index=wafers["wafer"])
    N, K = len(bad), int(bad.sum())
    if K == 0:
        return []
    h = tables["history"]
    h = h.assign(bad=h["wafer"].map(bad))
    rows = []
    for col in COLUMNS:
        g = h[h[col] != ""].groupby(["step", col])["bad"].agg(["size", "sum"]).reset_index()
        g.columns = ["step", "entity", "n", "k"]
        rows.append(g.assign(column=col))
    r = pd.concat(rows, ignore_index=True)
    r = r[r["n"] < N]  # a value shared by every wafer explains nothing
    r["p"] = np.minimum(hypergeom.sf(r["k"] - 1, N, K, r["n"]) * len(r), 1.0)
    r["lift"] = (r["k"] / r["n"]) / (K / N)
    r["logsf"] = hypergeom.logsf(r["k"] - 1, N, K, r["n"])
    r = r[r["p"] < alpha].sort_values(["logsf", "lift"], ascending=[True, False]).head(top)
    return [Suspect(x.step, x.column, x.entity, float(x.p), float(x.lift)) for x in r.itertuples()]


def commonality_adjusted(tables, **kw):
    return commonality(tables, by_product=True, **kw)
