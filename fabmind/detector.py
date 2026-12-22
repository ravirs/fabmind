"""Find yield loss and split it into separate problems by failure shape."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .view import CaseView


@dataclass
class Problem:
    wafers: np.ndarray       # row numbers in the wafer table
    lots: list[str]
    start: pd.Timestamp
    end: pd.Timestamp
    mean_loss: float         # yield below normal for the product
    shape: np.ndarray        # average extra failures over the wafer, 0 to 1


def bad_wafers(v: CaseView, z: float = 3.0) -> np.ndarray:
    # Spread comes from the better half, so a large problem cannot hide itself.
    centre = np.empty(v.n)
    for p in np.unique(v.product):
        m = v.product == p
        centre[m] = np.quantile(v.yield_[m], 0.6)
    r = v.yield_ - centre
    upper = r[r > 0]
    sigma = max(float(np.quantile(upper, 0.6827)), 1e-4) if len(upper) else 1e-4
    return r < -z * sigma


def _features(v: CaseView, idx: np.ndarray, healthy: np.ndarray) -> np.ndarray:
    fail = (v.maps == 2).astype(float)
    extra = fail[idx] - fail[healthy].mean(0)
    side = fail.shape[1]
    cell = np.minimum(np.arange(side) * 6 // side, 5)
    f = np.zeros((len(idx), 36))
    for a in range(6):
        for b in range(6):
            f[:, a * 6 + b] = extra[:, cell == a][:, :, cell == b].mean((1, 2))
    return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)


def _two_means(f, rng, tries=8, rounds=30):
    best = None
    for _ in range(tries):
        c = f[rng.choice(len(f), 2, replace=False)]
        for _ in range(rounds):
            g = (f @ c.T).argmax(1)
            if g.min() == g.max():
                break
            c = np.stack([f[g == k].mean(0) for k in (0, 1)])
            c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-9)
        s = (f @ c.T).max(1).sum()
        if best is None or s > best[0]:
            best = (s, g, c)
    return best[1], best[2]


def detect(v: CaseView, alpha: float = 1e-3, min_share: float = 0.12, max_similarity: float = 0.7) -> list[Problem]:
    bad = bad_wafers(v)
    n_lots = v.lot.max() + 1
    size, k = np.bincount(v.lot, minlength=n_lots), np.bincount(v.lot, bad, minlength=n_lots)
    # A healthy lot is allowed 4% bad wafers, well above the chance level.
    lot_bad = stats.binom.sf(k - 1, size, 0.04) < alpha / n_lots
    if lot_bad.sum() < 2:
        return []
    idx = np.flatnonzero(bad & lot_bad[v.lot])
    healthy = np.flatnonzero(~bad & ~lot_bad[v.lot])
    if len(healthy) < 50:
        healthy = np.flatnonzero(~bad)
    groups = np.zeros(len(idx), int)
    if v.maps is not None and len(idx) >= 40:
        g, c = _two_means(_features(v, idx, healthy), np.random.default_rng(0))
        # Keep the split only when both parts are sizeable and look different.
        if min(np.mean(g == 0), np.mean(g == 1)) >= min_share and float(c[0] @ c[1]) < max_similarity:
            groups = g
    out = []
    normal = np.median(v.y[healthy])
    for g in np.unique(groups):
        w = idx[groups == g]
        extra = np.zeros((1, 1))
        if v.maps is not None:
            extra = np.clip((v.maps[w] == 2).mean(0) - (v.maps[healthy] == 2).mean(0), 0, None)
            extra = extra / max(extra.max(), 1e-9)
        t = v.wafers["lot"].to_numpy()[w]
        when = v.col["start_time"][w]
        out.append(Problem(w, sorted(set(t)), pd.Timestamp(when.min()), pd.Timestamp(when.max()),
                           float(normal - v.y[w].mean()), extra))
    return sorted(out, key=lambda p: -len(p.wafers))
