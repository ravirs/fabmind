"""Score ranked suspects against the answer. Only this module reads answers."""
from __future__ import annotations


def matches(suspect, fault: dict) -> bool:
    """Right step and right tool, chamber, recipe or batch."""
    return (suspect.step, suspect.column, suspect.entity) == (fault["step"], fault["column"], fault["entity"])


def score(suspects: list, answer: dict) -> dict:
    faults = answer["faults"]
    if not faults:
        return dict(kind=answer["kind"], false_alarm=bool(suspects))
    top3 = suspects[:3]
    return dict(kind=answer["kind"],
                top1=bool(top3) and any(matches(top3[0], f) for f in faults),
                top3=all(any(matches(s, f) for s in top3) for f in faults))
