"""The FabMind review app:  streamlit run app.py

Uses the free scripted investigation. Nothing here calls a paid model.
"""
import json
import os
import secrets
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from fabmind import casefile as cf, simulator as sim
from fabmind.view import CATEGORICAL, Factor

DATA, ANSWERS, REVIEWS = (Path(os.environ.get(f"FABMIND_{n.upper()}", n)) for n in ("data", "answers", "reviews"))
ICON = {cf.SUPPORTS: ":material/check_circle:", cf.AGAINST: ":material/cancel:", cf.NEUTRAL: ":material/remove:"}
WORD = {cf.SUPPORTS: "Supports", cf.AGAINST: "Against", cf.NEUTRAL: "Neutral"}
KINDS = {"tool": "Tool", "chamber": "Chamber", "recipe": "Recipe", "material": "Material batch",
         "queue_hours": "Long wait", "shift": "Shift", "window": "Period"}

st.set_page_config(page_title="FabMind", page_icon=":material/troubleshoot:", layout="wide")
DARK = st.context.theme.type == "dark"
RED, BLUE = ("#e5484d", "#3d8fd9") if DARK else ("#c1121f", "#0b5fa5")
EMPTY = "#2b2f36" if DARK else "#f0f1f3"


# ---- charts --------------------------------------------------------------
def wafer_map(p):
    cells = [dict(x=x, y=y, share=float(p.shape[y, x])) for y in range(p.shape.shape[0]) for x in range(p.shape.shape[1])
             if p.shape.shape == sim.ON_WAFER.shape and sim.ON_WAFER[y, x]]
    size = dict(paddingInner=0.08, paddingOuter=0)
    return alt.Chart(pd.DataFrame(cells)).mark_rect().encode(
        x=alt.X("x:O", axis=None, scale=alt.Scale(**size)), y=alt.Y("y:O", axis=None, scale=alt.Scale(**size)),
        color=alt.Color("share:Q", scale=alt.Scale(range=[EMPTY, RED], domain=[0, 1], interpolate="rgb"), legend=None),
        tooltip=[alt.Tooltip("share:Q", title="Extra failures, share of worst spot", format=".0%")],
    ).properties(width=230, height=230)


def lot_chart(rows):
    d = pd.DataFrame(rows)
    d["Wafers"] = d.touched.map({True: "Touched by it", False: "Not touched"})
    return alt.Chart(d).mark_point(filled=True, size=70, opacity=0.9).encode(
        x=alt.X("hour:Q", title="Hours since the first wafer started"),
        y=alt.Y("points:Q", title="Yield from normal, points"),
        color=alt.Color("Wafers:N", scale=alt.Scale(domain=["Touched by it", "Not touched"], range=[RED, BLUE]),
                        legend=alt.Legend(orient="top", title=None)),
        shape=alt.Shape("Wafers:N", scale=alt.Scale(domain=["Touched by it", "Not touched"], range=["circle", "diamond"])),
        tooltip=["lot", "Wafers", alt.Tooltip("wafers", title="Wafer count"), alt.Tooltip("points", title="Yield from normal"),
                 alt.Tooltip("hour", title="Hour")],
    ).properties(height=250)


def show_evidence(case, s, key):
    left, right = st.columns([5, 6], gap="large")
    with left:
        for e in s.evidence:
            verdict, text = case.explain(e)
            st.markdown(f"{ICON[verdict]} **{WORD[verdict]}.** {text} :gray[Test {e['entry']['id']}]")
    with right:
        rows = case.lot_yields(s.parts)
        st.altair_chart(lot_chart(rows), width="stretch", key=f"chart-{key}")
        with st.expander("Show these points as a table"):
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", key=f"table-{key}")


# ---- choosing a case -----------------------------------------------------
def cases():
    return sorted(d.name for d in DATA.iterdir() if (d / "history.parquet").exists()) if DATA.is_dir() else []


def status(c):
    r = cf.read_review(REVIEWS, c)
    return "reviewed" if r and r["finished"] else "started" if r else "new"


def add_cases():
    with st.spinner("Making eight simulated cases"):
        ids = cf.make_practice(DATA, ANSWERS, secrets.randbelow(90000) + 10000)
    st.session_state.case = ids[0]


with st.sidebar:
    st.title("FabMind")
    st.caption("Find what is lowering chip yield, check the evidence, and decide.")
    ids = cases()
    if ids:
        if st.session_state.get("case") not in ids:
            st.session_state.case = ids[0]
        st.selectbox("Case", ids, key="case")
        marks = {c: status(c) for c in ids}
        st.caption({"new": "Not reviewed yet.", "started": "Review started.", "reviewed": "Review finished."}[
            marks[st.session_state.case]] + f" {list(marks.values()).count('reviewed')} of {len(ids)} cases finished.")
    st.button("Make 8 practice cases", on_click=add_cases, icon=":material/add:", width="stretch")
    st.divider()
    st.caption("All data is simulated. Suspects come from a fixed script, not from AI.")
    st.caption("**AI investigator: off.** It costs money and has not been run on a real model yet.")

if not ids:
    st.header("Start with some practice cases")
    st.write("Each case is a simulated factory with 1,500 wafers. Most have a hidden cause of lost yield, some have two, "
             "and some have none. Your job is to decide which suspects to believe.")
    st.button("Make 8 practice cases to start", on_click=add_cases, type="primary")
    st.stop()

cid = st.session_state.case
files = st.session_state.setdefault("files", {})
if cid not in files:
    with st.spinner("Running the investigation"):
        try:
            opened = cf.CaseFile(cid, sim.load_tables(DATA / cid))
            opened.restore(REVIEWS)
        except Exception as e:  # a damaged or half-written case should not take the app down
            st.error(f"{cid} could not be opened: {e}")
            st.stop()
        files.clear()   # keep one case in memory
        files[cid] = opened
case = files[cid]
v = case.v

# ---- 1. what went wrong --------------------------------------------------
st.header(cid)
a, b, c, d = st.columns(4)
a.metric("Wafers", f"{v.n:,}")
b.metric("Wafers with low yield", f"{int(case.session.bad.sum()):,}")
c.metric("Separate problems", len(case.problems))
d.metric("Comparisons made", f"{case.session.looks:,}", help="Every comparison raises the bar for the next one to count.")

st.subheader("1. What went wrong")
if not case.problems:
    st.success("No yield problem found. A few low wafers are normal, and these are not concentrated in any lot.",
               icon=":material/check_circle:")
else:
    for col, p in zip(st.columns(max(len(case.problems), 3)), case.problems):
        with col:
            st.markdown(f"**{len(p.wafers):,} wafers in {len(p.lots)} lots**, losing {100 * p.mean_loss:.0f} points of yield")
            st.altair_chart(wafer_map(p), width="content")
    st.caption("Each map shows where on the wafer the extra chips fail. Stronger red means more failures. Hover for the share.")


# ---- 2. suspects ---------------------------------------------------------
def decide(s, key):
    choice = st.session_state.get(f"d-{key}")
    case.decide(s, {"Accept": "accepted", "Reject": "rejected"}.get(choice), st.session_state.get(f"c-{key}", ""))
    case.save(REVIEWS)


def add_own(s):
    case.decide(s, "accepted")
    case.save(REVIEWS)
    st.session_state.pop("own", None)


st.subheader("2. Suspects")
if not case.suspicions:
    st.write("The script has no suspects." + (" There is a problem, though, so you may want to test ideas of your own below."
                                             if case.problems else ""))
for n, s in enumerate(case.suspicions, 1):
    key = f"{cid}-{n}"
    with st.container(border=True):
        st.markdown(f"#### {n}. {cf.name(s.parts)}")
        if s.source == "reviewer":
            st.caption("Added by you")
        show_evidence(case, s, key)
        x, y = st.columns([2, 5], vertical_alignment="bottom")
        x.segmented_control("Your decision", ["Accept", "Reject"], key=f"d-{key}", on_change=decide, args=(s, key),
                            default={"accepted": "Accept", "rejected": "Reject"}.get(s.decision), disabled=case.finished)
        y.text_input("Why (optional)", value=s.comment, key=f"c-{key}", on_change=decide, args=(s, key), disabled=case.finished)

# ---- 3. the reviewer's own idea -------------------------------------------
if not case.finished:
    st.subheader("3. Test your own idea")

    def condition(k):
        cols = st.columns(3)
        i = v.steps.index(cols[0].selectbox("Step", v.steps, key=f"s{k}-{cid}"))
        kinds = [c for c in KINDS if c not in CATEGORICAL or (v.col[c][:, i] != "").any()]
        kind = cols[1].selectbox("What", kinds, format_func=KINDS.get, key=f"k{k}-{cid}")
        box = cols[2]
        if kind == "queue_hours":
            value = f">{box.number_input('Waited longer than, hours', 0.1, 100.0, 4.0, 0.5, key=f'q{k}-{cid}'):g}"
        elif kind == "shift":
            value = box.selectbox("Value", ["night", "day"], key=f"h{k}-{cid}")
        elif kind == "window":
            end = int(v.hours.max()) + 1
            value = "{}-{}".format(*box.slider("Hours", 0, end, (0, end // 4), key=f"w{k}-{cid}"))
        else:
            value = box.selectbox("Value", sorted(set(v.col[kind][:, i].astype(str)) - {""}), key=f"v{k}-{cid}-{kind}-{i}")
        return Factor(v.steps[i], kind, value)

    parts = [condition(1)]
    if st.checkbox("Only when a second condition is also true", key=f"two-{cid}"):
        parts.append(condition(2))
    if st.button("Test it"):
        try:
            if len(set(parts)) < len(parts):
                raise ValueError("pick two different conditions")
            st.session_state.own = (cid, case.test(parts))
        except ValueError as e:
            st.session_state.pop("own", None)
            st.warning(str(e).capitalize())
        else:
            st.rerun()
    if st.session_state.get("own", ("",))[0] == cid:
        own = st.session_state.own[1]
        with st.container(border=True):
            st.markdown(f"#### {cf.name(own.parts)}")
            show_evidence(case, own, f"own-{case.session.looks}")
            if any(own.key == s.key for s in case.suspicions):
                st.caption("This is already on the list above.")
            else:
                st.button("Add it as an accepted cause", on_click=add_own, args=(own,))

    notes = v.notes
    if notes is not None and len(notes):
        with st.expander(f"Engineers' notes ({len(notes)}). Most are routine and some are wrong."):
            st.dataframe(notes, hide_index=True, width="stretch")

# ---- 4. finish and check --------------------------------------------------
def finish():
    case.finish()
    case.save(REVIEWS)
    st.session_state.pop("own", None)


st.subheader("4. Finish and check" if not case.finished else "3. How you did")
if not case.finished:
    left = len(case.undecided)
    st.write(f"Decide on {left} more suspect{'s' if left > 1 else ''} first." if left else
             "Finishing locks your decisions and shows what was really planted in this case.")
    if any(s.decision == "accepted" for s in case.suspicions):
        st.write(f"The causes you accepted explain {100 * case.explained():.0f}% of the yield variation.")
    st.button("Finish the review", type="primary", disabled=bool(left), on_click=finish)
else:
    path = ANSWERS / f"{cid}.json"
    if not path.exists():
        st.info("There is no answer file for this case, so the review cannot be checked.")
    else:
        r = cf.check(case, json.loads(path.read_text()))
        if not r["faults"]:
            st.write("Nothing was planted in this case. It was healthy all along.")
        for f in r["faults"]:
            line = f"**{f['cause']}** was a real cause ({f['kind']}, {100 * f['loss']:.0f} points of yield)."
            if f["result"] == "found":
                st.success("You found it. " + line, icon=":material/check_circle:")
            else:
                st.error(("You rejected it. " if f["result"] == "rejected" else "It was missed. ") + line, icon=":material/cancel:")
        for w in r["wrong"]:
            st.warning(f"You accepted **{w}**, which was not a cause, or not exactly the cause.", icon=":material/warning:")
        if not r["wrong"] and all(f["result"] == "found" for f in r["faults"]):
            st.write("Every decision was right.")
    st.download_button("Download the review", json.dumps(case.as_dict(), indent=1), f"{cid}-review.json", "application/json")

with st.expander(f"Every test in this investigation ({len(case.session.log)})"):
    st.dataframe(pd.DataFrame([dict(test=e["id"], tool=e["tool"].replace("_", " "), comparisons=e["looks"],
                                    asked=json.dumps(e["input"]), result=json.dumps(e["result"])) for e in case.session.log]),
                 hide_index=True, width="stretch")
