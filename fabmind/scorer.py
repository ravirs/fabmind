"""Score ranked suspects against the answer. Only this module reads answers."""
from __future__ import annotations


def _same(step, column, entity, part) -> bool:
    if (step, column) != (part[0], part[1]):
        return False
    if column == "queue_hours":  # the limit only has to be close
        return abs(float(entity[1:]) / float(part[2][1:]) - 1) <= 0.25
    if column == "window":       # the periods have to mostly overlap
        a, b = (list(map(float, e.split("-"))) for e in (entity, part[2]))
        return (min(a[1], b[1]) - max(a[0], b[0])) / (max(a[1], b[1]) - min(a[0], b[0])) >= 0.6
    if column == "tools":
        return set(entity.split("|")) == set(part[2].split("|"))
    return entity == part[2]


def _parts(suspect):
    return [(p.step, p.column, p.entity) for p in getattr(suspect, "parts", None) or [suspect]]


def _truth(fault):
    return fault.get("parts") or [[fault["step"], fault["column"], fault["entity"]]]


def matches(suspect, fault: dict) -> bool:
    """Every condition of the cause named, and nothing extra."""
    mine, true = _parts(suspect), _truth(fault)
    return len(mine) == len(true) and all(any(_same(*m, t) for m in mine) for t in true)


def touches(suspect, fault: dict) -> bool:
    """At least one condition of the cause named, for partial credit."""
    return any(_same(*m, t) for m in _parts(suspect) for t in _truth(fault))


def score(suspects: list, answer: dict) -> dict:
    faults = answer["faults"]
    if not faults:
        return dict(kind=answer["kind"], false_alarm=bool(suspects))
    top3 = suspects[:3]
    return dict(kind=answer["kind"],
                top1=bool(top3) and any(matches(top3[0], f) for f in faults),
                part1=bool(top3) and any(touches(top3[0], f) for f in faults),
                top3=all(any(matches(s, f) for s in top3) for f in faults))
