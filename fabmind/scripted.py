"""A fixed investigation that uses the test tools without a language model.

It is a second, stronger baseline: the AI investigator has to beat this too,
otherwise the language model adds nothing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import tools
from .baseline import Suspect
from .detector import detect
from .view import CaseView, Factor


@dataclass
class _Cand:
    factor: Factor
    x: np.ndarray        # exposed wafers, from the best start time


def _candidates(v: CaseView) -> list[_Cand]:
    fs = v.factors()
    for i, s in enumerate(v.steps):
        fs += [Factor(s, "queue_hours", f">{u:.2f}") for u in np.quantile(v.col["queue_hours"][:, i], (0.6, 0.7, 0.75, 0.8, 0.9))]
        tool = v.col["tool"][:, i].astype(str)
        fs += [Factor(s, "tool+slot", f"{t}/1-3") for t in np.unique(tool) if (tool == t).sum() >= 100]
    out = []
    for f in fs:
        m, i = v.exposed(f), v.step_index(f.step)
        cols = [m]
        if f.column in ("tool", "chamber"):
            cols += [m & (v.hours[:, i] >= t) for t in np.quantile(v.hours[m, i], (0.1, 0.2, 0.3, 0.4, 0.5))]
        for x in cols:
            if x.sum() >= 25:
                out.append(_Cand(f, x.astype(float)))
    return out


def investigate(v: CaseView, alpha: float = 0.01, max_causes: int = 2, top: int = 5) -> list[Suspect]:
    if not detect(v):
        return []
    cands = _candidates(v)
    X = np.stack([c.x for c in cands])
    strata = np.unique(v.product, return_inverse=True)[1]
    X = np.stack([tools._center(x, strata) for x in X])
    y = tools._center(v.yield_, strata)
    firsts: list[Suspect] = []
    rest: list[Suspect] = []
    for _ in range(max_causes):
        sxx = np.maximum((X ** 2).sum(1), 1e-9)
        b = X @ y / sxx
        gain = np.where((b < 0) & (sxx > 5), b * b * sxx, 0) / float(y @ y)
        # Keep each factor's best start time.
        best: dict[Factor, int] = {}
        for k in np.argsort(-gain):
            best.setdefault(cands[k].factor, int(k))
            if len(best) >= 8:
                break
        ranked = []
        for f, k in best.items():
            p = tools._clustered(X[k], y, v.lot)[1] * len(cands)
            # A sensor that tracks yield on this factor breaks near-ties.
            link = 1.0 if f.column in ("queue_hours", "material") else tools.sensor_link(v, f).p_value
            clue = 0.25 * min(-np.log10(max(link, 1e-12)), 6) / 6
            ranked.append((gain[k] * (1 + clue), gain[k], min(p, 1.0), f, k))
        ranked.sort(key=lambda r: -r[0])
        ranked = [r for r in ranked if r[2] < alpha and r[1] > 0.02]
        if not ranked:
            break
        s = [Suspect(r[3].step, r[3].column, r[3].entity, r[2], float(r[1])) for r in ranked]
        firsts.append(s[0])
        rest += s[1:]
        x = X[ranked[0][4]].copy()
        y = y - (x @ y) / (x @ x) * x
        X = X - np.outer(X @ x / (x @ x), x)
    out: list[Suspect] = []
    seen = set()
    for s in firsts + rest:
        # Name each suspect once. Waits before one step count as one suspect, whatever the limit.
        k = (s.step, s.column) if s.column == "queue_hours" else (s.step, s.column, s.entity)
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out[:top]
