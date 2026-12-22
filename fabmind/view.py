"""Fast, read-only access to one case, and the way a suspected cause is named."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CATEGORICAL = ("tool", "chamber", "recipe", "material")


@dataclass(frozen=True, order=True)
class Factor:
    """A possible cause: a step, a history column and a value of that column.

    Besides the history columns:
    queue_hours  ">4.5"                 waited longer than this before the step
    tool+slot    "ETCH02-A/1-3"         these positions in the lot on this tool
    tools        "ETCH02-A|ETCH02-B"    any of these tools
    shift        "night" or "day"       night is 22:00 to 06:00
    window       "120-160"              hours since the first wafer started
    """
    step: str
    column: str
    entity: str


class CaseView:
    def __init__(self, tables: dict[str, pd.DataFrame]):
        w = tables["wafers"].reset_index(drop=True)
        self.wafers, self.maintenance = w, tables["maintenance"]
        self.n = len(w)
        self.lot = pd.factorize(w["lot"])[0]
        self.product = w["product"].to_numpy()
        self.slot = w["slot"].to_numpy()
        self.yield_ = w["die_yield"].to_numpy()
        h = tables["history"]
        self.steps = list(pd.unique(h["step"]))
        si = pd.Categorical(h["step"], self.steps).codes
        wi = pd.Categorical(h["wafer"], w["wafer"]).codes
        if (wi < 0).any() or len(h) != self.n * len(self.steps):
            raise ValueError("history must hold one row per wafer and step")
        self.col = {}
        for c in CATEGORICAL + ("start_time", "queue_hours"):
            a = np.empty((self.n, len(self.steps)), dtype=h[c].to_numpy().dtype)
            a[wi, si] = h[c].to_numpy()
            self.col[c] = a
        self.t0 = self.col["start_time"].min()
        self.hours = (self.col["start_time"] - self.t0) / np.timedelta64(1, "h")
        names = [c for c in h.columns if c.startswith("sensor_")]
        self.sensors = np.empty((self.n, len(self.steps), len(names)))
        self.sensors[wi, si] = h[names].to_numpy()
        self.notes = tables.get("notes")
        self.maps = None
        if "wafer_maps" in tables:
            m = tables["wafer_maps"].set_index("wafer")["map"].loc[w["wafer"]]
            a = np.frombuffer(b"".join(m), np.uint8).reshape(self.n, -1)
            side = int(round(a.shape[1] ** 0.5))
            self.maps = a.reshape(self.n, side, side)
        # Yield with each product's normal level removed.
        s = pd.Series(self.yield_)
        self.y = (s - s.groupby(self.product).transform("median")).to_numpy()

    def step_index(self, step: str) -> int:
        try:
            return self.steps.index(step)
        except ValueError:
            raise ValueError(f"unknown step {step!r}") from None

    def exposed(self, f) -> np.ndarray:
        """Wafers that meet a factor, or every factor in a list."""
        if not isinstance(f, Factor):
            m = np.logical_and.reduce([self.exposed(x) for x in f])
            if not m.any():
                raise ValueError("no wafer meets all of these conditions together")
            return m
        i = self.step_index(f.step)
        if f.column == "queue_hours":
            return self.col["queue_hours"][:, i] > float(f.entity.lstrip(">"))
        if f.column == "tool+slot":
            tool, slots = f.entity.rsplit("/", 1)
            lo, hi = map(int, slots.split("-"))
            m = (self.col["tool"][:, i] == tool) & (self.slot >= lo) & (self.slot <= hi)
        elif f.column == "tools":
            m = np.isin(self.col["tool"][:, i].astype(str), f.entity.split("|"))
        elif f.column == "shift":
            if f.entity not in ("night", "day"):
                raise ValueError("shift must be night or day")
            hour = pd.DatetimeIndex(self.col["start_time"][:, i]).hour
            m = ((hour >= 22) | (hour < 6)) == (f.entity == "night")
        elif f.column == "window":
            lo, hi = map(float, f.entity.split("-"))
            m = (self.hours[:, i] >= lo) & (self.hours[:, i] <= hi)
        elif f.column in CATEGORICAL:
            m = self.col[f.column][:, i] == f.entity
        else:
            raise ValueError(f"unknown column {f.column!r}")
        if not m.any():
            raise ValueError(f"no wafer has {f}")
        return m

    def factors(self, min_wafers: int = 30) -> list[Factor]:
        """Every categorical value that some wafers have and some do not."""
        out = []
        for i, s in enumerate(self.steps):
            for c in CATEGORICAL:
                v, n = np.unique(self.col[c][:, i].astype(str), return_counts=True)
                out += [Factor(s, c, str(e)) for e, k in zip(v, n) if e and min_wafers <= k <= self.n - min_wafers]
        return out
