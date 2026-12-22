"""Score ranked suspects against the answer. Only this module reads answers."""
from __future__ import annotations


def matches(suspect, fault: dict) -> bool:
    """Right step and right tool, chamber, recipe or batch."""
    if (suspect.step, suspect.column) != (fault["step"], fault["column"]):
        return False
    if fault["column"] == "queue_hours":  # the limit only has to be close
        return abs(float(suspect.entity[1:]) / float(fault["entity"][1:]) - 1) <= 0.25
    return suspect.entity == fault["entity"]


def score(suspects: list, answer: dict) -> dict:
    faults = answer["faults"]
    if not faults:
        return dict(kind=answer["kind"], false_alarm=bool(suspects))
    top3 = suspects[:3]
    return dict(kind=answer["kind"],
                top1=bool(top3) and any(matches(top3[0], f) for f in faults),
                top3=all(any(matches(s, f) for s in top3) for f in faults))
