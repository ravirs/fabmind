"""One investigation: runs tests for the AI, logs them all, and checks its report.

The model never computes a statistic. It can only ask for a test here, and its
report is refused unless the claims trace back to tests in the log.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import tools
from .detector import bad_wafers, detect
from .view import CATEGORICAL, CaseView, Factor

MECHANISMS = ("sudden_fault", "gradual_drift", "after_maintenance", "recipe", "material", "waiting_time",
              "first_wafers", "combination", "shared_supply", "shift", "temporary_event", "other")
ALPHA = 0.05  # after correcting for every look in the log


@dataclass
class Cause:
    parts: list[Factor]
    mechanism: str = ""
    since_hours: float | None = None
    confidence: str = ""
    evidence: list[dict] = field(default_factory=list)
    confirming_experiment: str = ""


class Refused(ValueError):
    """The request or report breaks a rule. The message tells the model why."""


def _numbers(x) -> list[float]:
    """Every number in a logged result, in the forms a writer might quote it."""
    if isinstance(x, dict):
        return [n for v in x.values() for n in _numbers(v)]
    if isinstance(x, (list, tuple)):
        return [n for v in x for n in _numbers(v)]
    if isinstance(x, bool) or x is None:
        return []
    if isinstance(x, (int, float)):
        return [abs(float(x)), abs(float(x)) * 100]
    return [abs(float(n)) for n in re.findall(r"\d+(?:\.\d+)?", str(x))]


# A number that stands alone, not one inside a name such as ETCH02-A, S14_etch or t7.
_QUOTED = re.compile(r"(?<![\w.\-/])\d[\d,]*(?:\.\d+)?(?:[eE]-?\d+)?(?![\w/]|-\w)")


def unsupported_numbers(text: str, results: list[dict]) -> list[str]:
    known = _numbers(results)
    bad = []
    for q in _QUOTED.findall(text):
        q = q.rstrip(",")
        v = float(q.replace(",", ""))
        digits = len(q.split(".")[1]) if "." in q and "e" not in q.lower() else 0
        slack = 0.5 * 10 ** -digits if "e" not in q.lower() else abs(v) * 0.06
        if not any(abs(v - k) <= slack + 1e-9 for k in known):
            bad.append(q)
    return bad


class Session:
    def __init__(self, tables: dict[str, pd.DataFrame]):
        self.v = CaseView(tables)
        self.log: list[dict] = []
        self.looks = 0          # every comparison made, reported or not
        self.report: list[Cause] | None = None
        self.summary = ""
        self.bad = bad_wafers(self.v)
        self.strata = np.unique(self.v.product, return_inverse=True)[1]
        self.y = tools._center(self.v.yield_, self.strata)

    # ---- helpers -------------------------------------------------------
    def _rule(self, conditions) -> list[Factor]:
        if not conditions:
            raise Refused("give at least one condition")
        return [Factor(c["step"], c["column"], c["value"]) for c in conditions]

    def _mask(self, conditions, since_hours=None):
        rule = self._rule(conditions)
        m = self.v.exposed(rule)
        if since_hours is not None:
            m = m & (self.v.hours[:, self.v.step_index(rule[0].step)] >= since_hours)
            if not m.any():
                raise Refused("no wafer is left after since_hours")
        return m

    def _record(self, name, args, result, looks=0):
        self.looks += looks
        rid = f"t{len(self.log) + 1}"
        self.log.append(dict(id=rid, tool=name, input=args, looks=looks, result=result))
        return dict(id=rid, **result)

    def _match(self, rules):
        keys = [self.strata] + [self._mask(r).astype(int) for r in rules or []]
        return np.unique(np.stack(keys, 1), axis=0, return_inverse=True)[1].ravel()

    # ---- what the model sees first -------------------------------------
    def overview(self) -> dict:
        v = self.v
        problems = detect(v)
        return dict(
            wafers=v.n, lots=int(v.lot.max() + 1), products=sorted(set(v.product)),
            bad_wafers=int(self.bad.sum()), hours_covered=round(float(v.hours.max()), 1),
            first_wafer_started=str(pd.Timestamp(v.t0)),
            problems=[dict(wafers=len(p.wafers), lots=len(p.lots), yield_loss=round(p.mean_loss, 3),
                           failure_zone=self._zone(p.shape)) for p in problems],
            steps={s: dict(tools=sorted(set(v.col["tool"][:, i].astype(str))),
                           chambers=bool((v.col["chamber"][:, i] != "").any()),
                           recipes=sorted(set(v.col["recipe"][:, i].astype(str))),
                           material_batches=sorted(set(v.col["material"][:, i].astype(str)) - {""}))
                   for i, s in enumerate(v.steps)})

    @staticmethod
    def _zone(shape):
        n = shape.shape[0]
        if n < 5:
            return "unknown"
        g = np.linspace(-1, 1, n)
        r = np.hypot(*np.meshgrid(g, g))
        w = shape / max(shape.sum(), 1e-9)
        return dict(centre=round(float(w[r < 0.4].sum()), 2), middle=round(float(w[(r >= 0.4) & (r < 0.8)].sum()), 2),
                    edge=round(float(w[(r >= 0.8) & (r <= 1)].sum()), 2))

    # ---- tests ---------------------------------------------------------
    def rank_factors(self, adjust_for=()):
        """Single factors by share of yield variation explained."""
        strata = self._match(adjust_for)
        y = tools._center(self.v.yield_, strata)
        fs = self.v.factors()
        X = np.stack([tools._center(self.v.exposed(f).astype(float), strata) for f in fs])
        sxx = np.maximum((X ** 2).sum(1), 1e-9)
        b = X @ y / sxx
        gain = np.where((b < 0) & (sxx > 5), b * b * sxx, 0) / max(float(y @ y), 1e-12)
        top = [dict(step=fs[k].step, column=fs[k].column, value=fs[k].entity, explains=round(float(gain[k]), 3),
                    yield_difference=round(float(b[k]), 4), wafers=int(self.v.exposed(fs[k]).sum()))
               for k in np.argsort(-gain)[:12]]
        return self._record("rank_factors", dict(adjust_for=list(adjust_for)), dict(top=top, compared=len(fs)), len(fs))

    def split_wafers(self, conditions, since_hours=None):
        """Among these wafers, which other factor best separates low from high yield?"""
        m = self._mask(conditions, since_hours)
        if m.sum() < 40:
            raise Refused("fewer than 40 wafers meet these conditions")
        y = np.where(m, self.y - self.y[m].mean(), 0)
        rows, fs = [], self.v.factors(10)
        for s in self.v.steps:
            fs += [Factor(s, "shift", "night")]
        for f in fs:
            x = self.v.exposed(f)[m].astype(float)
            if not 10 <= x.sum() <= len(x) - 10:
                continue
            x -= x.mean()
            b = float(x @ y[m]) / float(x @ x)
            rows.append((b * b * float(x @ x) / max(float(y[m] @ y[m]), 1e-12), b, f))
        rows.sort(key=lambda r: -r[0])
        top = [dict(step=f.step, column=f.column, value=f.entity, explains=round(g, 3), yield_difference=round(b, 4))
               for g, b, f in rows[:10]]
        return self._record("split_wafers", dict(conditions=conditions, since_hours=since_hours),
                            dict(wafers=int(m.sum()), top=top, compared=len(rows)), len(rows))

    def yield_table(self, step, by, hours_per_bin=None):
        """Mean yield from normal, by columns at a step and optionally by time."""
        i = self.v.step_index(step)
        allowed = CATEGORICAL + ("shift", "product", "slot")
        if any(c not in allowed for c in by):
            raise Refused(f"by must use {', '.join(allowed)}")
        d = pd.DataFrame(dict(y=self.v.y, bad=self.bad, lot=self.v.lot))
        for c in by:
            d[c] = (np.where(self.v.exposed(Factor(step, "shift", "night")), "night", "day") if c == "shift" else
                    self.v.product if c == "product" else self.v.slot if c == "slot" else self.v.col[c][:, i].astype(str))
        keys = list(by)
        if hours_per_bin:
            if hours_per_bin < 8:
                raise Refused("hours_per_bin must be at least 8")
            d["from_hour"] = (self.v.hours[:, i] // hours_per_bin * hours_per_bin).astype(int)
            keys.append("from_hour")
        if not keys:
            raise Refused("give by, hours_per_bin or both")
        g = d.groupby(keys).agg(wafers=("y", "size"), lots=("lot", "nunique"), yield_from_normal=("y", "mean"),
                                bad_share=("bad", "mean")).round(3).reset_index()
        if len(g) > 120:
            raise Refused(f"{len(g)} rows is too many; use fewer columns or longer bins")
        return self._record("yield_table", dict(step=step, by=list(by), hours_per_bin=hours_per_bin),
                            dict(columns=list(g.columns), rows=json.loads(g.to_json(orient="values"))), len(g))

    def compare(self, conditions, since_hours=None, match_on=()):
        """Exposed against unexposed wafers, matched on product and any given rules."""
        m, strata = self._mask(conditions, since_hours), self._match(match_on)
        x = tools._center(m.astype(float), strata)
        b, p, lots = tools._clustered(x, tools._center(self.v.yield_, strata), self.v.lot)
        y = tools._center(self.v.yield_, strata)
        return self._record("compare", dict(conditions=conditions, since_hours=since_hours, match_on=list(match_on)), dict(
            yield_difference=round(b, 4), p_value=float(f"{p:.3g}"), wafers=int(m.sum()), lots=lots,
            explains=round(float((x @ y) ** 2 / max(x @ x, 1e-9) / max(y @ y, 1e-12)), 3),
            separable=round(float(x @ x) / max(float(((m - m.mean()) ** 2).sum()), 1e-9), 3)), 1)

    def interaction(self, first, second):
        """Is the loss with both conditions more than the two separate losses added up?"""
        a, b = self._mask(first), self._mask(second)
        both = a & b
        if min(both.sum(), (a & ~b).sum(), (b & ~a).sum()) < 10:
            raise Refused("too few wafers in one of the four groups")
        cells = {n: dict(wafers=int(k.sum()), yield_from_normal=round(float(self.y[k].mean()), 4))
                 for n, k in (("both", both), ("first_only", a & ~b), ("second_only", b & ~a), ("neither", ~a & ~b))}
        Z = np.stack([a, b, np.ones(len(a))], 1).astype(float)
        fit = lambda t: t - Z @ np.linalg.lstsq(Z, t, rcond=None)[0]  # noqa: E731
        d, p, _ = tools._clustered(fit(both.astype(float)), fit(self.y), self.v.lot)
        return self._record("interaction", dict(first=first, second=second),
                            dict(extra_loss_together=round(d, 4), p_value=float(f"{p:.3g}"), **cells), 1)

    def _simple(self, name, factor, fn):
        r = fn(self.v, factor) if factor is not None else fn(self.v)
        args = dict(step=factor.step, column=factor.column, value=factor.entity) if factor else {}
        out = {r.unit.replace(" ", "_"): round(float(r.effect), 4), "p_value": float(f"{r.p_value:.3g}"),
               "wafers": r.n_exposed, **r.detail}
        return self._record(name, args, out, 1)

    def sensor_link(self, step, column, value):
        return self._simple("sensor_link", Factor(step, column, value), tools.sensor_link)

    def onset(self, step, column, value):
        return self._simple("onset", Factor(step, column, value), tools.onset)

    def queue_scan(self):
        return self._simple("queue_scan", None, tools.queue_scan)

    def slot_scan(self):
        return self._simple("slot_scan", None, tools.slot_scan)

    def read_notes(self, contains=""):
        n = self.v.notes
        rows = [] if n is None else [
            dict(hour=round(float((pd.Timestamp(t) - pd.Timestamp(self.v.t0)) / pd.Timedelta(hours=1)), 1), text=x)
            for t, x in zip(n["time"], n["text"]) if contains.lower() in x.lower()]
        return self._record("read_notes", dict(contains=contains), dict(notes=rows))

    # ---- the report ----------------------------------------------------
    def submit_report(self, summary, causes):
        by_id = {e["id"]: e for e in self.log}
        out, problems = [], []
        for k, c in enumerate(causes, 1):
            rule = self._rule(c["conditions"])
            self.v.exposed(rule)
            cited = []
            for e in c["evidence"]:
                if e["test_id"] not in by_id:
                    problems.append(f"cause {k}: {e['test_id']} is not in the log")
                    continue
                r = by_id[e["test_id"]]
                cited.append(r)
                bad = unsupported_numbers(e["finding"], [r["result"], r["input"]])
                if bad:
                    problems.append(f"cause {k}: {', '.join(bad)} is not in the result of {e['test_id']}")
            want = {(f.step, f.column, f.entity) for f in rule}
            direct = [r for r in cited if r["tool"] == "compare" and
                      {(x["step"], x["column"], x["value"]) for x in r["input"]["conditions"]} == want]
            passed = [r for r in direct if r["result"]["yield_difference"] < 0
                      and r["result"]["p_value"] * max(self.looks, 1) < ALPHA]
            if not direct:
                problems.append(f"cause {k}: cite a compare test of exactly these conditions")
            elif not passed:
                problems.append(f"cause {k}: no cited compare test is a loss that stays significant after correcting "
                                f"for {self.looks} looks (p must be below {ALPHA / max(self.looks, 1):.2g})")
            out.append(Cause(rule, c["mechanism"], c.get("since_hours"), c["confidence"], c["evidence"],
                             c["confirming_experiment"]))
        bad = unsupported_numbers(summary, [e["result"] for e in self.log] + [e["input"] for e in self.log]
                                  + [self.overview(), len(causes)])
        if bad:
            problems.append(f"summary: {', '.join(bad)} is not in any logged result")
        if problems:
            raise Refused("Report refused. " + "; ".join(problems))
        self.report, self.summary = out, summary
        return dict(accepted=True, causes=len(out), looks_corrected_for=self.looks)
