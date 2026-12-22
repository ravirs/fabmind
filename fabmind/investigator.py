"""The AI investigator: a language model that plans tests and weighs evidence.

    python -m fabmind.investigator CASE_DIR --max-dollars 2

Runs the loop here, not on a hosted agent service, because every test has to
pass through the local log before the model sees its result.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .session import MECHANISMS, Refused, Session
from .simulator import load_tables

MODEL = "claude-opus-5-6"
# Dollars per million tokens: input, output, cache read, cache write.
PRICES = {"claude-opus-5-6": (4.00, 20.00, 0.20, 5.00)}

SYSTEM = """You investigate yield loss in a chip factory. Find what caused the loss, or say that nothing did.

You cannot see raw data. You ask for statistical tests, and each result has an id such as t3. The tests treat a lot, not a wafer, as one piece of evidence, because wafers in a lot travel together.

What to keep in mind:
- A factor can look guilty only because the same wafers passed through the real cause. Match on the rival and compare again. If "separable" is near 0, the data cannot tell the two apart that way, so use sensors, timing or notes.
- A cause can need two conditions together, such as two tools, or a recipe on one tool. If a factor explains only part of the loss, look inside its wafers.
- A cause can be something no column names: a shift, a short period at one step, or a supply shared by some tools. Look at yield over time and by shift when no factor explains the loss well.
- The shift log can hold a clue, but most entries are routine and some are wrong. Only a test can confirm a note.
- There can be two separate causes. After finding one, adjust for it and look again.
- If no problem was detected and nothing holds up, report no causes. A false alarm costs a factory real money.

Conditions name a step, a column and a value. All conditions in a list must hold. Columns and values:
- tool, chamber, recipe, material: as listed for the step. A chamber is written like ETCH02-A/1.
- tools: any of several tools at one step, like CMP12-A|CMP12-C
- queue_hours: waited longer than this before the step, like >4.5
- tool+slot: positions in the lot on a tool, like ETCH02-A/1-3
- shift: night (22:00 to 06:00) or day
- window: a period at the step in hours since the first wafer started, like 120-160

Before you report a cause, run compare on exactly its conditions. The report is checked by code: it is refused if a cause has no such test, if the loss is not significant after correcting for every comparison you made, or if a number you quote is not in the result you cite. Fix what it names and submit again.

Name the most specific cause the evidence supports, with no extra conditions. List the most certain cause first. Finish by calling submit_report."""

_COND = {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["step", "column", "value"],
         "properties": {"step": {"type": "string"}, "column": {"type": "string", "enum": [
             "tool", "chamber", "recipe", "material", "tools", "queue_hours", "tool+slot", "shift", "window"]},
             "value": {"type": "string"}}}}
_SINCE = {"type": ["number", "null"], "description": "Count only wafers that reached the first condition's step at or after this hour. Null for all."}
_ONE = {k: _COND["items"]["properties"][k] for k in ("step", "column", "value")}


def _tool(name, description, **props):
    return dict(name=name, description=description, strict=True,
                input_schema=dict(type="object", properties=props, required=list(props), additionalProperties=False))


TOOLS = [
    _tool("rank_factors", "Rank every single tool, chamber, recipe and material batch by the share of yield variation it "
          "explains. Give rules in adjust_for to remove causes already found. This is a screen, not proof.",
          adjust_for={"type": "array", "items": _COND}),
    _tool("split_wafers", "Among wafers that meet some conditions, find what best separates low yield from high yield. "
          "Use it to find a second condition.", conditions=_COND, since_hours=_SINCE),
    _tool("yield_table", "Average yield from normal at one step, grouped by columns and optionally by time. "
          "Shows when a loss started or ended, and on which tools.", step={"type": "string"},
          by={"type": "array", "items": {"type": "string", "enum": ["tool", "chamber", "recipe", "material", "shift", "product", "slot"]}},
          hours_per_bin={"type": ["number", "null"]}),
    _tool("compare", "Test whether wafers that meet the conditions yield less than wafers that do not, matched on product "
          "and on any rules in match_on. The main test of a cause.", conditions=_COND, since_hours=_SINCE,
          match_on={"type": "array", "items": _COND}),
    _tool("interaction", "Test whether two sets of conditions together lose more than the two losses added up.",
          first=_COND, second=_COND),
    _tool("sensor_link", "Among wafers with this factor, test whether sensors at the step move with yield. "
          "Supports a physical fault there. No link does not clear it.", **_ONE),
    _tool("onset", "Find when wafers with this factor started to lose yield, whether suddenly or gradually, and whether "
          "that matches maintenance on the tool.", **_ONE),
    _tool("queue_scan", "Test whether waiting too long before any step costs yield."),
    _tool("slot_scan", "Test whether the first three wafers of each lot suffer on any tool."),
    _tool("read_notes", "Read the engineers' shift log. Give text to filter by, or an empty string for all.",
          contains={"type": "string"}),
    _tool("submit_report", "Submit the final report. Use an empty list of causes if nothing holds up.",
          summary={"type": "string", "description": "Two to four plain sentences for a yield engineer."},
          causes={"type": "array", "items": {
              "type": "object", "additionalProperties": False,
              "required": ["conditions", "since_hours", "mechanism", "confidence", "evidence", "confirming_experiment"],
              "properties": {"conditions": _COND, "since_hours": _SINCE,
                             "mechanism": {"type": "string", "enum": list(MECHANISMS)},
                             "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                             "evidence": {"type": "array", "items": {
                                 "type": "object", "additionalProperties": False, "required": ["test_id", "finding"],
                                 "properties": {"test_id": {"type": "string"}, "finding": {"type": "string"}}}},
                             "confirming_experiment": {"type": "string"}}}}),
]
NAMES = {t["name"] for t in TOOLS}


@dataclass
class Run:
    session: Session
    stopped: str            # reported, out_of_budget, out_of_turns, refused or gave_up
    dollars: float
    turns: int
    refused_reports: int = 0
    usage: dict = field(default_factory=dict)

    @property
    def suspects(self):
        return self.session.report or []

    def as_dict(self):
        return dict(stopped=self.stopped, dollars=round(self.dollars, 4), turns=self.turns, usage=self.usage,
                    refused_reports=self.refused_reports, looks=self.session.looks, summary=self.session.summary,
                    causes=[asdict(c) for c in self.suspects], log=self.session.log)


def cost(usage, model=MODEL) -> float:
    i, o, read, write = PRICES[model]
    g = lambda k: getattr(usage, k, 0) or 0  # noqa: E731
    return (g("input_tokens") * i + g("output_tokens") * o + g("cache_read_input_tokens") * read
            + g("cache_creation_input_tokens") * write) / 1e6


def _run_tool(session: Session, name: str, args: dict):
    if name not in NAMES:
        raise Refused(f"no tool called {name}")
    return getattr(session, name)(**args)


def investigate(tables, client, max_dollars: float = 2.0, max_turns: int = 30, effort: str = "medium",
                model: str = MODEL, on_step=None) -> Run:
    """Run one investigation. `client` is an anthropic.Anthropic() or a stand-in."""
    s = Session(tables)
    messages = [{"role": "user", "content": "Investigate this case.\n\n" + json.dumps(s.overview())}]
    run = Run(s, "out_of_turns", 0.0, 0)
    warned, quiet = False, 0
    # Tokens in the next request, counted generously before the first real figure arrives.
    sent = len(SYSTEM + json.dumps(TOOLS) + messages[0]["content"]) / 2.5
    for _ in range(max_turns):
        # Reserve the cost of sending the conversation, then let the reply use only what is left.
        room = (max_dollars - run.dollars - sent * PRICES[model][3] / 1e6) * 1e6 / PRICES[model][1]
        if room < 2000:
            run.stopped = "out_of_budget"
            break
        r = client.beta.messages.create(
            model=model, max_tokens=int(min(16000, room)), system=SYSTEM, tools=TOOLS, messages=messages,
            thinking={"type": "adaptive"}, output_config={"effort": effort}, cache_control={"type": "ephemeral"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        run.turns += 1
        run.dollars += cost(r.usage, model)
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            run.usage[k] = run.usage.get(k, 0) + (getattr(r.usage, k, 0) or 0)
        u = r.usage
        sent = 4000 + sum(getattr(u, k, 0) or 0 for k in run.usage)  # plus the coming tool results
        if r.stop_reason == "refusal":
            run.stopped = "refused"
            break
        if r.stop_reason == "schema_enforcement_failed":
            continue  # discard the reply and ask again, as the API advises
        messages.append({"role": "assistant", "content": r.content})
        calls = [b for b in r.content if b.type == "tool_use"]
        if r.stop_reason != "tool_use":
            quiet += 1
            if quiet > 2:
                run.stopped = "gave_up"
                break
            cut = [{"type": "tool_result", "tool_use_id": b.id, "is_error": True, "content": "Cut off before it ran."} for b in calls]
            messages.append({"role": "user", "content": cut + [{"type": "text", "text": "Go on, or call submit_report to finish."}]})
            continue
        results = []
        for b in calls:
            try:
                out, err = json.dumps(_run_tool(s, b.name, dict(b.input))), False
            except (Refused, ValueError, KeyError, TypeError) as e:
                out, err = str(e) or type(e).__name__, True
                run.refused_reports += b.name == "submit_report"
            if on_step:
                on_step(b.name, dict(b.input), out, err)
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, "is_error": err})
        if s.report is not None:
            run.stopped = "reported"
            break
        if not warned and (run.dollars > 0.75 * max_dollars or run.turns >= max_turns - 4):
            warned = True
            results.append({"type": "text", "text": "The budget is nearly spent. Submit the report now with what the tests support."})
        messages.append({"role": "user", "content": results})
    return run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case", type=Path)
    p.add_argument("--max-dollars", type=float, required=True, help="hard limit for this case")
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    import anthropic
    run = investigate(load_tables(a.case), anthropic.Anthropic(), a.max_dollars, effort=a.effort,
                      on_step=lambda n, i, o, e: print(("! " if e else "  ") + n, json.dumps(i)[:160], flush=True))
    d = run.as_dict()
    if a.out:
        a.out.write_text(json.dumps(d, indent=1))
    print(json.dumps({k: v for k, v in d.items() if k != "log"}, indent=1))


if __name__ == "__main__":
    main()
