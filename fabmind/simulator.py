"""Fab simulator: builds one yield-loss case with known, planted causes.

A case is a set of tables an engineer would have (lots, wafers, step history,
sensors, maintenance, wafer maps) and a separate answer. The answer is never
written beside the tables. See `write_case`.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

FAULT_TYPES = (
    "tool_offset",       # one tool goes bad suddenly
    "chamber_fault",     # one chamber of a tool goes bad
    "sensor_drift",      # a tool worsens gradually
    "post_maintenance",  # a tool is bad from a maintenance event onward
    "recipe_change",     # a new recipe version at a step hurts yield on every tool
    "material_batch",    # one batch of a consumable is bad on every tool
    "queue_time",        # wafers that wait too long before a step lose yield
    "first_wafer",       # the first wafers of each lot suffer on one tool
)
SEALED_ONLY = "first_wafer"  # never appears in development cases
# Causes outside the scripted investigation: no single factor explains them.
HARD_TYPES = (
    "tool_pair",         # bad only when a wafer meets two particular tools
    "shared_supply",     # two tools fed by one bad supply, recorded only in a note
    "night_shift",       # one step goes wrong at night
    "step_window",       # every tool at one step is bad for a short period
    "recipe_on_tool",    # a new recipe is fine except on one tool
)
HARD_SEALED_ONLY = "recipe_on_tool"
KINDS = ("single", "misleading", "double", "none", "hard")

MODULES = ("litho", "etch", "depo", "implant", "clean", "cmp")
CHAMBERED = {"etch", "depo"}
CONSUMABLE = {"litho", "depo", "cmp"}
N_STEPS, N_LOTS, WAFERS_PER_LOT, N_SENSORS, GRID = 36, 60, 25, 3, 25
SUPPLY = {"depo": "precursor cylinder", "etch": "etch gas cylinder", "cmp": "slurry drum", "clean": "acid drum"}
T0 = pd.Timestamp("2026-01-05")
MIN_AFFECTED, MAX_AFFECTED = 60, 700

_yy, _xx = np.mgrid[-1:1:GRID * 1j, -1:1:GRID * 1j]
RADIUS = np.hypot(_xx, _yy)
ON_WAFER = RADIUS <= 1.0


@dataclass
class Fault:
    fault_type: str
    step: str
    column: str          # history column that identifies the cause
    entity: str          # value of that column, e.g. a tool or a batch
    onset_hours: float
    yield_loss: float
    pattern: str
    has_sensor_signature: bool
    affected_wafers: int = 0
    # Every condition that must hold, as [step, column, entity]. Hard causes have several.
    parts: list = field(default_factory=list)


@dataclass
class Case:
    tables: dict[str, pd.DataFrame]
    faults: list[Fault]
    kind: str
    decoys: list[str] = field(default_factory=list)


def _pattern(name: str, rng: np.random.Generator) -> np.ndarray:
    """A die-failure shape with mean 1 over the wafer."""
    a = rng.uniform(0, 2 * np.pi)
    if name == "center":
        w = np.exp(-(RADIUS / 0.4) ** 2)
    elif name == "edge_ring":
        w = (RADIUS > 0.82).astype(float)
    elif name == "donut":
        w = np.exp(-((RADIUS - 0.5) / 0.14) ** 2)
    elif name == "edge_loc":
        w = np.exp(-(((_xx - 0.75 * np.cos(a)) ** 2 + (_yy - 0.75 * np.sin(a)) ** 2) / 0.1))
    elif name == "scratch":
        w = np.exp(-((_xx * np.cos(a) + _yy * np.sin(a) - 0.2) / 0.07) ** 2)
    elif name == "random":
        w = np.ones_like(RADIUS)
    else:
        raise ValueError(name)
    w = w + 0.05
    return w / w[ON_WAFER].mean()


PATTERNS = ("center", "edge_ring", "donut", "edge_loc", "scratch", "random")


def _route(rng):
    steps = []
    for i in range(N_STEPS):
        mod = MODULES[i % len(MODULES)]
        n_tools = int(rng.integers(2, 5))
        steps.append(dict(step=f"S{i + 1:02d}_{mod}", module=mod,
                          tools=[f"{mod.upper()}{i + 1:02d}-{c}" for c in "ABCD"[:n_tools]]))
    return steps


def _factory(rng, steps, n_lots):
    """Lots, wafers and step history of a healthy fab."""
    product = rng.choice(["P1", "P2"], n_lots, p=[0.65, 0.35])
    start = np.cumsum(rng.exponential(5.0, n_lots))
    lots = pd.DataFrame(dict(lot=[f"L{i + 1:03d}" for i in range(n_lots)], product=product, start=start))

    tool = np.stack([rng.integers(0, len(s["tools"]), n_lots) for s in steps], 1)
    queue = rng.gamma(2.0, 1.5, (n_lots, len(steps)))
    process = rng.uniform(0.8, 1.6, len(steps))
    begin = start[:, None] + np.cumsum(queue, 1) + np.concatenate([[0], np.cumsum(process)[:-1]])
    return lots, tool, queue, begin


def _lookalike(rng, steps, tool, queue, plan, used, decoys) -> dict:
    """Give one innocent factor nearly the same exposure as the real cause.

    Causes that leave a sensor clue may be shadowed completely. Causes that do
    not leave one keep some lots that tell the two apart.
    """
    ft, si, ti = plan
    n_lots = len(tool)
    if ft == "queue_time":
        # Lots wait longest for a slow but innocent tool at the same step.
        waited = queue[:, si] > np.quantile(queue[:, si], 0.75)
        tool[waited & (rng.random(n_lots) < rng.uniform(0.92, 1.0)), si] = ti
        decoys.append(f"slow tool {steps[si]['tools'][ti]} at {steps[si]['step']}")
        return {}
    need = {"chamber_fault": CHAMBERED, "material_batch": CONSUMABLE}.get(ft, set(MODULES))
    sj = int(rng.choice([j for j, s in enumerate(steps) if j not in used and s["module"] in need]))
    used.add(sj)
    if ft in ("recipe_change", "material_batch"):
        what = "recipe released" if ft == "recipe_change" else "batch delivered"
        decoys.append(f"{what} at {steps[sj]['step']} at the same time")
        return dict(step=sj, follow=rng.random(n_lots) < rng.uniform(0.90, 0.97))
    follow = rng.random(n_lots) < rng.uniform(0.92, 1.0)
    tj = int(rng.integers(len(steps[sj]["tools"])))
    on = tool[:, si] == ti
    others = [t for t in range(len(steps[sj]["tools"])) if t != tj]
    tool[on & follow, sj] = tj
    tool[~on & follow, sj] = rng.choice(others, int((~on & follow).sum()))
    decoys.append(f"paired tool {steps[sj]['tools'][tj]} at {steps[sj]['step']}")
    return {}


def _notes(rng, steps, clues, horizon) -> pd.DataFrame:
    """The engineers' shift log. Most entries are routine, some are wrong.

    A true supply change is written exactly like the harmless ones, so a note
    can only suggest a cause. The data has to confirm it.
    """
    rows = []

    def supply(h, i, names):
        kind, tag = SUPPLY[steps[i]["module"]], f"{rng.choice(list('KLMNPQ'))}{rng.integers(100, 999)}"
        a, b = names
        rows.append((h, str(rng.choice([
            f"Swapped the {kind} at {steps[i]['step']}, new one is {tag}. It feeds {a} and {b}.",
            f"{kind.capitalize()} {tag} now on line for {steps[i]['step']} ({a}, {b}). Old one was nearly empty.",
            f"{a} and {b} moved over to {kind} {tag} this shift, no alarms."]))))

    for onset, i, names in clues:
        supply(onset - 0.2, i, names)
    busy = {i for _, i, _ in clues}
    ok = [i for i, s in enumerate(steps) if s["module"] in SUPPLY and len(s["tools"]) >= 2 and i not in busy]
    for i in rng.choice(ok, 5, replace=False):
        supply(float(rng.uniform(0, horizon)), i, sorted(rng.choice(steps[i]["tools"], 2, replace=False)))
    for _ in range(16):
        s = steps[int(rng.integers(len(steps)))]
        t = str(rng.choice(s["tools"]))
        rows.append((float(rng.uniform(0, horizon)), str(rng.choice([
            f"{t} idle for an hour waiting on an operator.", f"Particle count on {t} fine after the weekly check.",
            f"Queue building up in front of {s['step']}, two lots waiting.", f"Reset the door sensor on {t}, back up in ten minutes.",
            "Two trainees on nights this week, please keep an eye on handovers.", f"{t} looks a bit off to me, no data yet.",
            f"Yield review: people suspect {s['step']}, nothing confirmed.", f"Calibration of {t} done, within limits.",
            "Short dip on the cooling water line, recovered on its own.", f"Recipe text for {s['step']} tidied up, no process change."]))))
    rows.sort()
    return pd.DataFrame(dict(time=[T0 + pd.Timedelta(hours=round(h, 2)) for h, _ in rows], text=[x for _, x in rows]))


def _build(rng, kind, fault_types, n_lots, note_rng):
    steps = _route(rng)
    lots, tool, queue, begin = _factory(rng, steps, n_lots)
    decoys: list[str] = []
    look: dict = {}

    # Choose fault locations before misleading patterns, which copy them.
    plans = []
    used: set[int] = set()
    for ft in fault_types:
        ok = [i for i, s in enumerate(steps) if i not in used and i > 0
              and (ft != "chamber_fault" or s["module"] in CHAMBERED)
              and (ft != "material_batch" or s["module"] in CONSUMABLE)
              and (ft != "shared_supply" or (s["module"] in SUPPLY and len(s["tools"]) >= 3))]
        si = int(rng.choice(ok))
        used.add(si)
        plans.append((ft, si, int(rng.integers(len(steps[si]["tools"])))))

    if kind == "misleading":
        ft, si, ti = plans[0]
        # An innocent lookalike shares almost the same wafers as the real cause.
        look = _lookalike(rng, steps, tool, queue, plans[0], used, decoys)
        # The lower-yield product is routed to one innocent tool.
        sk = int(rng.choice([j for j in range(len(steps)) if j not in used]))
        tk = int(rng.integers(len(steps[sk]["tools"])))
        p2 = (lots["product"] == "P2").to_numpy()
        send = p2 & (rng.random(n_lots) < 0.9)
        tool[send, sk] = tk
        used.add(sk)
        decoys.append(f"product mix on {steps[sk]['tools'][tk]} at {steps[sk]['step']}")

    horizon = float(begin.max())
    n_w = n_lots * WAFERS_PER_LOT
    lot_i = np.repeat(np.arange(n_lots), WAFERS_PER_LOT)
    slot = np.tile(np.arange(1, WAFERS_PER_LOT + 1), n_lots)
    wafer = np.array([f"{lots['lot'].iat[i]}-W{s:02d}" for i, s in zip(lot_i, slot)])

    pm = {}
    for s in steps:
        for t in s["tools"]:
            pm[t] = np.sort(rng.uniform(0, horizon, int(rng.integers(1, 4))))

    # Categorical history per wafer and step.
    chamber = np.where(slot[:, None] % 2 == 1, "1", "2")
    chamber = np.repeat(chamber, len(steps), 1)
    material = np.full((n_lots, len(steps)), "", object)
    recipe = np.full((n_lots, len(steps)), "R1", object)
    for i, s in enumerate(steps):
        if s["module"] in CONSUMABLE:
            cuts = np.sort(rng.uniform(begin[:, i].min(), begin[:, i].max(), 4))
            material[:, i] = [f"M{i + 1:02d}-{b + 1}" for b in np.searchsorted(cuts, begin[:, i])]
    for i in rng.choice([j for j in range(len(steps)) if j not in used], 3, replace=False):
        recipe[begin[:, i] > np.quantile(begin[:, i], rng.uniform(0.3, 0.7)), i] = "R2"  # harmless

    # Sensors: tool offsets are normal and harmless.
    sens = rng.normal(0, 1, (n_w, len(steps), N_SENSORS))
    for i, s in enumerate(steps):
        off = rng.normal(0, 0.4, (len(s["tools"]), N_SENSORS))
        sens[:, i] += off[tool[lot_i, i]]
    for _ in range(2):  # harmless sensor shifts
        i = int(rng.choice([j for j in range(len(steps)) if j not in used]))
        t = int(rng.integers(len(steps[i]["tools"])))
        late = begin[lot_i, i] > np.quantile(begin[:, i], 0.5)
        sens[(tool[lot_i, i] == t) & late, i, int(rng.integers(N_SENSORS))] += rng.uniform(1.5, 2.5)
        decoys.append(f"harmless sensor shift on {steps[i]['tools'][t]} at {steps[i]['step']}")

    # Baseline die-failure level: product, lot and wafer variation.
    fail = np.where((lots["product"] == "P2").to_numpy(), 0.13, 0.08)[lot_i]
    fail = fail + rng.normal(0, 0.008, n_lots)[lot_i] + rng.normal(0, 0.008, n_w)
    die_p = np.clip(fail, 0.01, None)[:, None, None] * _pattern("random", rng)

    faults = []
    clues = []
    first_hour = float(begin.min())  # tables show hours since the first wafer started
    for ft, si, ti in plans:
        s, tname = steps[si], steps[si]["tools"][ti]
        t_at = begin[lot_i, si]
        on_tool = tool[lot_i, si] == ti
        onset = float(np.quantile(begin[:, si], rng.uniform(0.1, 0.45)))
        severity, parts = np.ones(n_w), None
        column, entity = "tool", tname
        if ft == "tool_offset":
            hit = on_tool & (t_at >= onset)
        elif ft == "chamber_fault":
            c = str(rng.integers(1, 3))
            hit = on_tool & (chamber[:, si] == c) & (t_at >= onset)
            column, entity = "chamber", f"{tname}/{c}"
        elif ft == "sensor_drift":
            hit = on_tool & (t_at >= onset)
            severity = np.clip((t_at - onset) / max(begin[:, si].max() - onset, 1e-9), 0, 1) * 1.6
        elif ft == "post_maintenance":
            pm[tname] = np.sort(np.append(pm[tname][pm[tname] < onset], onset))
            hit = on_tool & (t_at >= onset)
        elif ft == "recipe_change":
            # Every tool is hit, so start late enough that most wafers stay healthy.
            onset = float(np.quantile(begin[:, si], rng.uniform(0.6, 0.85)))
            new = begin[:, si] >= onset
            recipe[new, si] = "R2"
            if look:
                recipe[np.where(look["follow"], new, ~new), look["step"]] = "R2"
            hit = t_at >= onset
            column, entity = "recipe", "R2"
        elif ft == "material_batch":
            b = rng.choice(np.unique(material[:, si]))
            hit = material[lot_i, si] == b
            if look:
                sj, bad_lot = look["step"], material[:, si] == b
                other = material[:, sj][~bad_lot][0]
                twin = f"M{sj + 1:02d}-6"
                material[:, sj] = np.where(np.where(look["follow"], bad_lot, ~bad_lot), twin, material[:, sj])
                material[(material[:, sj] != twin) & bad_lot, sj] = other
            column, entity, onset = "material", str(b), float(begin[material[:, si] == b, si].min())
        elif ft == "queue_time":
            limit = float(np.quantile(queue[:, si], 0.75))
            hit = queue[lot_i, si] > limit
            column, entity, onset = "queue_hours", f">{limit:.2f}", 0.0
        elif ft == "first_wafer":
            hit = on_tool & (slot <= 3)
            column, entity, onset = "tool+slot", f"{tname}/1-3", 0.0
        elif ft == "tool_pair":
            sj = int(rng.choice([j for j in range(len(steps)) if j not in used]))
            tj = int(rng.integers(len(steps[sj]["tools"])))
            used.add(sj)
            hit, onset = on_tool & (tool[lot_i, sj] == tj), 0.0
            parts = [[s["step"], "tool", tname], [steps[sj]["step"], "tool", steps[sj]["tools"][tj]]]
        elif ft == "shared_supply":
            pair = sorted(rng.choice(len(s["tools"]), 2, replace=False))
            hit = np.isin(tool[lot_i, si], pair) & (t_at >= onset)
            names = [s["tools"][q] for q in pair]
            column, entity = "tools", "|".join(names)
            clues.append((onset, si, names))
        elif ft == "night_shift":
            hour = (T0.hour + t_at) % 24
            hit, onset = (hour >= 22) | (hour < 6), 0.0
            column, entity = "shift", "night"
        elif ft == "step_window":
            onset = float(np.quantile(begin[:, si], rng.uniform(0.15, 0.6)))
            end = float(np.quantile(begin[:, si], min((begin[:, si] <= onset).mean() + rng.uniform(0.15, 0.25), 1)))
            hit = (t_at >= onset) & (t_at <= end)
            column, entity = "window", f"{onset - first_hour:.1f}-{end - first_hour:.1f}"
        elif ft == "recipe_on_tool":
            # A split release: lots run both recipes, or this would look like a tool fault.
            recipe[(begin[:, si] >= onset) & (rng.random(n_lots) < 0.6), si] = "R2"
            hit = on_tool & (recipe[lot_i, si] == "R2")
            parts = [[s["step"], "recipe", "R2"], [s["step"], "tool", tname]]
        else:
            raise ValueError(ft)
        hit = hit & (rng.random(n_w) < rng.uniform(0.8, 1.0))  # not every exposed wafer suffers
        loss = float(rng.uniform(0.10, 0.25))
        pattern = str(rng.choice(PATTERNS))
        shape = _pattern(pattern, rng)
        die_p[hit] += (loss * severity[hit])[:, None, None] * shape
        # Misleading cases always leave a sensor clue, or they could be unsolvable.
        physical = column in ("tool", "chamber", "recipe")
        signature = physical and (kind == "misleading" or bool(rng.random() < 0.7))
        if signature:
            k = int(rng.integers(N_SENSORS))
            sens[hit, si, k] += rng.choice([-1, 1]) * rng.uniform(1.5, 3.0) * severity[hit]
        faults.append(Fault(ft, s["step"], column, entity, onset, loss, pattern, signature, int(hit.sum()),
                            parts or [[s["step"], column, entity]]))

    maps = (rng.random(die_p.shape) >= np.clip(die_p, 0, 0.98)) & ON_WAFER
    yld = maps.sum((1, 2)) / ON_WAFER.sum()

    # Tables, with a little missing sensor data as in a real fab.
    W, S = np.repeat(np.arange(n_w), len(steps)), np.tile(np.arange(len(steps)), n_w)
    step_names = np.array([s["step"] for s in steps])
    width = max(len(s["tools"]) for s in steps)
    tool_names = np.array([s["tools"] + [""] * (width - len(s["tools"])) for s in steps])
    tnames = tool_names[S, tool[lot_i[W], S]]
    chambered = np.array([s["module"] in CHAMBERED for s in steps])[S]
    sens = np.where(rng.random(sens.shape) < 0.045, np.nan, sens)
    hist = pd.DataFrame(dict(
        wafer=wafer[W], lot=lots["lot"].to_numpy()[lot_i[W]], step=step_names[S], tool=tnames,
        chamber=np.where(chambered, np.char.add(np.char.add(tnames.astype(str), "/"), chamber[W, S]), ""),
        recipe=recipe[lot_i[W], S], material=material[lot_i[W], S],
        start_time=T0 + pd.to_timedelta(begin[lot_i[W], S].round(4), unit="h"),
        queue_hours=queue[lot_i[W], S].round(3),
        **{f"sensor_{k + 1}": sens[W, S, k].round(4) for k in range(N_SENSORS)}))
    notes = _notes(note_rng, steps, clues, horizon)
    lots = lots.assign(start=T0 + pd.to_timedelta(lots["start"].round(4), unit="h"))
    wafers = pd.DataFrame(dict(wafer=wafer, lot=lots["lot"].to_numpy()[lot_i], slot=slot,
                               product=lots["product"].to_numpy()[lot_i], die_yield=yld.round(5)))
    maint = pd.DataFrame([(t, T0 + pd.Timedelta(hours=round(float(h), 4))) for t, hs in pm.items() for h in hs],
                         columns=["tool", "time"]).sort_values("time", ignore_index=True)
    codes = np.where(ON_WAFER, np.where(maps, 1, 2), 0).astype(np.uint8)  # WM-811K coding
    wm = pd.DataFrame(dict(wafer=wafer, map=[c.ravel().tobytes() for c in codes]))
    return Case(dict(lots=lots, wafers=wafers, history=hist, maintenance=maint, wafer_maps=wm, notes=notes), faults, kind, decoys)


def make_case(seed, kind: str, fault_types: tuple[str, ...] = (), n_lots: int = N_LOTS) -> Case:
    """Build one case. The same arguments always give identical data."""
    expected = {"none": 0, "double": 2}.get(kind, 1)
    if kind not in KINDS or len(fault_types) != expected:
        raise ValueError(f"{kind!r} needs {expected} fault type(s), got {fault_types}")
    for attempt in range(200):
        key = [*np.atleast_1d(seed), attempt]
        case = _build(np.random.default_rng(key), kind, fault_types, n_lots, np.random.default_rng([*key, 71]))
        scale = n_lots / N_LOTS
        if all(MIN_AFFECTED * scale <= f.affected_wafers <= MAX_AFFECTED * scale for f in case.faults):
            return case
    raise RuntimeError(f"no usable case for seed {seed}, {fault_types}")


def plan_split(split: str, seed: int) -> list[tuple[str, tuple[str, ...]]]:
    """Kinds and fault types for the 60 development or 120 sealed cases."""
    n = {"dev": (20, 20, 10, 10), "sealed": (40, 40, 20, 20)}[split]
    pool = [f for f in FAULT_TYPES if split == "sealed" or f != SEALED_ONLY]
    rng = np.random.default_rng([seed, 999])
    plan = []
    for kind, count in zip(KINDS, n):
        # Cycle through shuffled types so each one is covered evenly.
        deck = np.concatenate([rng.permutation(pool) for _ in range(2 * count // len(pool) + 2)])
        for i in range(count):
            if kind == "none":
                fts = ()
            elif kind == "double":
                fts = tuple(str(x) for x in rng.choice(pool, 2, replace=False))
            else:
                fts = (str(deck[i]),)
            plan.append((kind, fts))
    return [plan[i] for i in rng.permutation(len(plan))]


def plan_hard(split: str, seed: int) -> list[tuple[str, tuple[str, ...]]]:
    """Hard cases: 24 for development, 40 sealed. One type is sealed only."""
    pool = [f for f in HARD_TYPES if split == "sealed" or f != HARD_SEALED_ONLY]
    n = {"dev": 24, "sealed": 40}[split]
    plan = [("hard", (pool[i % len(pool)],)) for i in range(n)]
    return [plan[i] for i in np.random.default_rng([seed, 998]).permutation(n)]


def write_case(case: Case, case_id: str, data_root: Path, answer_root: Path) -> None:
    """Write tables and the answer to separate folders."""
    data_root, answer_root = Path(data_root).resolve(), Path(answer_root).resolve()
    if data_root == answer_root or data_root in answer_root.parents or answer_root in data_root.parents:
        raise ValueError("answers must live outside the data folder")
    out = data_root / case_id
    out.mkdir(parents=True, exist_ok=True)
    for name, df in case.tables.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
    answer_root.mkdir(parents=True, exist_ok=True)
    (answer_root / f"{case_id}.json").write_text(json.dumps(
        dict(case=case_id, kind=case.kind, faults=[asdict(f) for f in case.faults], decoys=case.decoys), indent=1))


def load_tables(folder: Path) -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_parquet(p) for p in sorted(Path(folder).glob("*.parquet"))}
