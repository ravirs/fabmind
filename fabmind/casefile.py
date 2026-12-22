"""Everything a reviewer sees about one case: evidence, decisions and the check.

No screen code here. The free scripted investigation finds the suspects, and a
Session tests each one, so every number shown comes from a logged test.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import scripted, simulator as sim, tools
from .detector import detect
from .scorer import matches
from .session import ALPHA, Session
from .view import Factor

SUPPORTS, AGAINST, NEUTRAL = "supports", "against", "neutral"
DECISIONS = ("accepted", "rejected")


def name(parts) -> str:
    """A cause in words."""
    def one(f):
        e = f.entity
        return {"queue_hours": f"waiting more than {e.lstrip('>')} hours before {f.step}",
                "recipe": f"recipe {e} at {f.step}", "material": f"material batch {e} at {f.step}",
                "chamber": f"chamber {e} at {f.step}", "shift": f"the {e} shift at {f.step}",
                "window": f"hours {e} at {f.step}", "tool+slot": f"lot positions {e.split('/')[-1]} on {e.split('/')[0]}",
                "tools": f"tools {' and '.join(e.split('|'))} at {f.step}"}.get(f.column, f"{e} at {f.step}")
    s = " together with ".join(one(f) for f in parts)
    return s[0].upper() + s[1:]


def _cond(parts):
    return [dict(step=f.step, column=f.column, value=f.entity) for f in parts]


class Suspicion:
    """One possible cause with its evidence and the reviewer's decision."""

    def __init__(self, parts, source):
        self.parts, self.source = list(parts), source
        self.evidence: list[dict] = []     # entries of the session log, with what they are for
        self.decision: str | None = None
        self.comment = ""

    @property
    def key(self):
        return tuple(sorted(self.parts))


class CaseFile:
    def __init__(self, case_id: str, tables: dict):
        self.id, self.session = case_id, Session(tables)
        self.v = self.session.v
        self.problems = detect(self.v)
        self.finished = False
        self.suspicions: list[Suspicion] = []
        found = scripted.investigate(self.v)[:3]
        # The script's own search counts as looks, so later tests are corrected for it.
        self.session._record("scripted_investigation", {}, dict(
            suspects=[dict(step=s.step, column=s.column, value=s.entity, explains=round(s.lift, 3)) for s in found]),
            len(scripted._candidates(self.v)) if self.problems else 0)
        for s in found:
            self.suspicions.append(Suspicion([Factor(s.step, s.column, s.entity)], "script"))
        for s in self.suspicions:
            rival = next((r for r in self.suspicions if r is not s), None)
            self._gather(s, rival)

    # ---- evidence ------------------------------------------------------
    def _add(self, s, purpose, **extra):
        s.evidence.append(dict(purpose=purpose, entry=self.session.log[-1], **extra))

    def _gather(self, s, rival=None):
        alone = self.session.compare(_cond(s.parts))["yield_difference"]
        self._add(s, "loss")
        if rival is not None:
            self.session.compare(_cond(s.parts), match_on=[_cond(rival.parts)])
            self._add(s, "rival", rival=name(rival.parts), alone=alone)
        if len(s.parts) == 1:
            f = s.parts[0]
            self.session.sensor_link(f.step, f.column, f.entity)
            self._add(s, "sensor")
            if f.column in ("tool", "chamber"):
                self.session.onset(f.step, f.column, f.entity)
                self._add(s, "onset")
                r = self.session.log[-1]["result"]
                if r["p_value"] < ALPHA and r["yield_difference"] < 0:
                    self.session.compare(_cond(s.parts), since_hours=r["hours"])
                    self._add(s, "since", hour=r["hours"])

    def test(self, parts) -> Suspicion:
        """Test a cause the reviewer thought of. It is logged but not yet in the report."""
        s = Suspicion(parts, "reviewer")
        self._gather(s, next((r for r in self.suspicions if r.key != s.key), None))
        return s

    def explain(self, e: dict) -> tuple[str, str]:
        """(supports, against or neutral; the finding in one or two sentences)"""
        r = e["entry"]["result"]
        looks = max(self.session.looks, 1)
        if e["purpose"] in ("loss", "rival", "since"):
            d, sure = r["yield_difference"], r["p_value"] * looks < ALPHA
            size = f"{abs(100 * d):.1f} points {'lower' if d < 0 else 'higher'}"
            if e["purpose"] != "rival":
                t = f"Counting only from hour {e['hour']:.0f}, yield" if e["purpose"] == "since" else "Yield"
                t += f" is {size} on the {r['wafers']:,} wafers it touched than on other wafers of the same product. "
                return (SUPPORTS if sure and d < 0 else NEUTRAL if d < 0 else AGAINST), t + (
                    f"That holds up after correcting for all {looks:,} comparisons made." if sure and d < 0 else
                    f"After correcting for all {looks:,} comparisons made, that could be chance." if d < 0 else
                    "A cause of loss should lower it.")
            if r["separable"] < 0.05:
                return NEUTRAL, f"It touched almost the same wafers as {_low(e['rival'])}, so yield alone cannot separate the two."
            t = f"Among wafers that match on {_low(e['rival'])}, yield is still {size}. "
            if d < 0 and r["p_value"] < ALPHA:
                return SUPPORTS, t + "The loss is not explained away by that suspect."
            if d < 0 and d <= e["alone"] / 2:   # most of the loss is still there, only the proof is thin
                return NEUTRAL, t + "Too few lots differ on the two to be sure, so this does not settle it."
            return AGAINST, (f"Among wafers that match on {_low(e['rival'])}, the difference is {100 * d:+.1f} points and could be "
                             "chance. That suspect may explain the loss instead.")
        if e["purpose"] == "sensor":
            if r["p_value"] < 0.01:
                return SUPPORTS, f"Readings of {r['sensor']} at this step move with yield (correlation {r['correlation']:+.2f})."
            return NEUTRAL, "No sensor at this step moves clearly with yield. Many real causes leave no sensor trace."
        if r["p_value"] >= ALPHA:
            return NEUTRAL, "There is no clear start time for the loss."
        when = f"The loss begins {'suddenly' if r.get('shape') == 'sudden' else 'gradually'} around hour {r['hours']:.0f}"
        if r.get("maintenance_at_onset"):
            return SUPPORTS, when + ", right after maintenance on this tool."
        return SUPPORTS, when + "."

    def lot_yields(self, parts) -> list[dict]:
        """Mean yield from normal in each lot, for wafers with and without the cause."""
        v, m = self.v, self.v.exposed(parts)
        start = v.hours[:, v.step_index(parts[0].step)]
        out = []
        for g in range(v.lot.max() + 1):
            for on in (True, False):
                k = (v.lot == g) & (m == on)
                if k.any():
                    out.append(dict(lot=str(v.wafers["lot"].to_numpy()[k][0]), hour=round(float(start[k].mean()), 1),
                                    touched=on, points=round(100 * float(v.y[k].mean()), 2), wafers=int(k.sum())))
        return out

    def explained(self, suspicions=None) -> float:
        """Share of yield variation the accepted causes explain together."""
        chosen = [s for s in self.suspicions if s.decision == "accepted"] if suspicions is None else suspicions
        if not chosen:
            return 0.0
        strata = self.session.strata
        X = np.stack([tools._center(self.v.exposed(s.parts).astype(float), strata) for s in chosen], 1)
        y = self.session.y
        rest = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        return float(1 - (rest @ rest) / (y @ y))

    # ---- the review ----------------------------------------------------
    def decide(self, s: Suspicion, decision: str | None, comment: str = ""):
        if self.finished:
            raise ValueError("this review is finished")
        if decision is not None and decision not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS}")
        s.decision, s.comment = decision, comment.strip()
        if all(s.key != x.key for x in self.suspicions):
            self.suspicions.append(s)

    @property
    def undecided(self):
        return [s for s in self.suspicions if s.decision is None]

    def finish(self):
        if self.undecided:
            raise ValueError("decide on every cause first")
        self.finished = True

    def as_dict(self) -> dict:
        return dict(case=self.id, method="scripted investigation, no language model", finished=self.finished,
                    saved_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), comparisons=self.session.looks,
                    causes=[dict(cause=name(s.parts), parts=[[f.step, f.column, f.entity] for f in s.parts],
                                 source=s.source, decision=s.decision, comment=s.comment,
                                 evidence=[dict(test=e["entry"]["id"], verdict=self.explain(e)[0], finding=self.explain(e)[1])
                                           for e in s.evidence]) for s in self.suspicions],
                    log=self.session.log)

    def save(self, folder: Path) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        out, part = folder / f"{self.id}.json", folder / f".{self.id}.part"
        part.write_text(json.dumps(self.as_dict(), indent=1))
        os.replace(part, out)
        return out

    def restore(self, folder: Path) -> bool:
        """Bring back an earlier review. The tests are run again, not trusted from the file."""
        saved = read_review(folder, self.id)
        if saved is None:
            return False
        for c in saved["causes"]:
            parts = [Factor(*p) for p in c["parts"]]
            s = next((x for x in self.suspicions if x.key == tuple(sorted(parts))), None)
            if s is None:
                s = self.test(parts)
                s.source = c["source"]
                self.suspicions.append(s)
            s.decision, s.comment = c["decision"], c["comment"]
        self.finished = saved["finished"] and not self.undecided
        return True


def _low(s):
    return s[0].lower() + s[1:] if s.split()[0] in ("Waiting", "Recipe", "Material", "Chamber", "The", "Hours", "Lot", "Tools") else s


def read_review(folder: Path, case_id: str) -> dict | None:
    p = Path(folder) / f"{case_id}.json"
    try:
        d = json.loads(p.read_text())
        return d if {"causes", "finished"} <= set(d) else None
    except (OSError, ValueError, TypeError):
        return None


def check(case: CaseFile, answer: dict) -> dict:
    """Compare a finished review with the planted answer. Refuses to look before then."""
    if not case.finished:
        raise ValueError("finish the review before opening the answer")
    yes = [s for s in case.suspicions if s.decision == "accepted"]
    no = [s for s in case.suspicions if s.decision == "rejected"]
    faults = []
    for f in answer["faults"]:
        parts = [Factor(*p) for p in f.get("parts") or [[f["step"], f["column"], f["entity"]]]]
        faults.append(dict(cause=name(parts), kind=f["fault_type"].replace("_", " "), loss=f["yield_loss"],
                           result="found" if any(matches(s, f) for s in yes) else
                           "rejected" if any(matches(s, f) for s in no) else "missed"))
    return dict(faults=faults, decoys=answer.get("decoys", []),
                wrong=[name(s.parts) for s in yes if not any(matches(s, f) for f in answer["faults"])])


def make_practice(data: Path, answers: Path, seed: int) -> list[str]:
    """Eight new simulated cases in a random order. Their names give nothing away."""
    rng = np.random.default_rng([seed, 997])
    pool = [f for f in sim.FAULT_TYPES if f != sim.SEALED_ONLY]
    hard = [f for f in sim.HARD_TYPES if f != sim.HARD_SEALED_ONLY]
    plan = [(k, tuple(str(x) for x in rng.choice(pool, n, replace=False)))
            for k, n in (("single", 1), ("single", 1), ("misleading", 1), ("misleading", 1), ("double", 2), ("double", 2), ("none", 0))]
    plan.append(("hard", (str(rng.choice(hard)),)))
    ids = []
    for i, j in enumerate(rng.permutation(len(plan))):
        ids.append(f"practice-{seed}-{i + 1}")
        sim.write_case(sim.make_case((seed, i), *plan[j]), ids[-1], data, answers)
    return ids
