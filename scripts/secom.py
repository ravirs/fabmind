"""Reality check on SECOM: real factory records with sensor readings and pass or fail.

    python scripts/secom.py FOLDER_WITH_SECOM_DATA results/secom.json

The plan below was fixed before any result was seen:
1. Sensor test. Run fabmind.tools.sensor_link, unchanged, on each sensor, with the
   production day as the lot. Look for sensors in the first 60% of records, and see
   whether they hold up in the last 40%.
2. Honesty of the p-values. Slide the pass/fail column against the sensors, so any
   link is chance but both keep their drift over time. About 5% of p-values should
   then fall below 0.05.
3. Detector. Run fabmind.detector.detect, unchanged, with days as lots. Shuffle
   pass/fail between records to see how often it raises a false alarm.
4. Prediction. Ridge classifier on 40 sensors, no tuning, scored on later records,
   and also with random 10-fold cross-validation as the published baseline did.

Added after seeing those results, and reported separately under "follow_up":
the best sensor over all records judged against the slid data instead of a
formula, the chance check with records shuffled instead of slid, the detector
with weeks as lots, and the ranking quality (AUC) of the predictions.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fabmind.detector import detect  # noqa: E402
from fabmind.tools import _clustered, sensor_link  # noqa: E402
from fabmind.view import CaseView, Factor  # noqa: E402

TRAIN_SHARE, KEEP, RIDGE = 0.6, 40, 100.0
PUBLISHED = {"S2N": 34.5, "Ttest": 33.7, "Relief": 40.1, "Pearson": 34.1, "Ftest": 33.5, "Gram Schmidt": 35.6}


def load(folder: Path):
    x = pd.read_csv(folder / "secom.data", sep=" ", header=None).to_numpy(float)
    lab = pd.read_csv(folder / "secom_labels.data", sep=" ", header=None, names=["y", "time"])
    time = pd.to_datetime(lab["time"], format="%d/%m/%Y %H:%M:%S")
    assert x.shape == (1567, 590) and time.is_monotonic_increasing
    return x, (lab["y"] == 1).to_numpy(), time


def as_case(x, fail, time, unit="%Y-%m-%d") -> CaseView:
    """The records in FabMind's own format: one step per sensor, one tool, days as lots."""
    n, k = x.shape
    wafer = np.array([f"R{i:04d}" for i in range(n)])
    steps = np.array([f"X{j:03d}" for j in range(k)])
    day = time.dt.strftime(unit).to_numpy()
    wafers = pd.DataFrame(dict(wafer=wafer, lot=day, slot=1, product="all", die_yield=1.0 - fail))
    hist = pd.DataFrame(dict(wafer=np.repeat(wafer, k), step=np.tile(steps, n), tool="line", chamber="", recipe="",
                             material="", start_time=np.repeat(time.to_numpy(), k), queue_hours=0.0, sensor_1=x.ravel()))
    return CaseView(dict(wafers=wafers, history=hist, maintenance=pd.DataFrame(dict(tool=[], time=[]))))


def links(v: CaseView) -> pd.DataFrame:
    r = [sensor_link(v, Factor(s, "tool", "line")) for s in v.steps]
    return pd.DataFrame(dict(sensor=v.steps, corr=[a.effect for a in r], p=[a.p_value for a in r],
                             usable=[np.isfinite(q := v.sensors[:, j, 0]).sum() >= 20 and np.nanstd(q) > 1e-9
                                     for j in range(len(v.steps))]))


def _null(a):
    """Share of sensors below 0.05 when pass/fail is slid against them: FabMind's test, then a plain one."""
    x, fail, lot, shift = a             # a negative number shuffles instead
    y = (np.roll(fail, shift) if shift >= 0 else np.random.default_rng(-shift).permutation(fail)).astype(float)
    ours, plain = [], []
    for j in range(x.shape[1]):
        ok = np.isfinite(x[:, j])
        if ok.sum() < 20 or x[ok, j].std() < 1e-9:
            continue
        r, q = x[ok, j] - x[ok, j].mean(), y[ok] - y[ok].mean()
        ours.append(_clustered(r, q, lot[ok])[1])
        plain.append(_clustered(r, q, np.arange(ok.sum()))[1])
    return np.mean(np.array(ours) < 0.05), np.mean(np.array(plain) < 0.05), min(ours) * len(ours) < 0.05, min(ours)


def _false_alarm(a):
    x, fail, time, seed = a
    return bool(detect(as_case(x, np.random.default_rng(seed).permutation(fail), time)))


def ber(fail, guess) -> dict:
    tp, tn = float(guess[fail].mean()), float((~guess[~fail]).mean())
    return dict(ber=100 * (1 - (tp + tn) / 2), fails_caught=100 * tp, passes_right=100 * tn)


def fit_predict(x, fail, lot, train, test, pick) -> np.ndarray:
    a, b, y = x[train], x[test], fail[train]
    med = np.nanmedian(np.where(np.isfinite(a).any(0), a, 0), 0)
    a, b = np.where(np.isfinite(a), a, med), np.where(np.isfinite(b), b, med)
    mu, sd = a.mean(0), a.std(0)
    ok = sd > 1e-9
    a, b = (np.clip((z[:, ok] - mu[ok]) / sd[ok], -5, 5) for z in (a, b))
    c = y - y.mean()
    if pick == "fabmind":      # smallest p with the day as the unit of evidence
        z = a - a.mean(0)
        score = -np.array([_clustered(z[:, j], c, lot[train])[1] for j in range(a.shape[1])])
    else:                      # t-test, as in the published baseline
        score = np.abs(a[y].mean(0) - a[~y].mean(0)) / np.sqrt(a[y].var(0) / y.sum() + a[~y].var(0) / (~y).sum() + 1e-12)
    top = np.argsort(-score, kind="stable")[:KEEP]
    a, b = a[:, top], b[:, top]
    w = np.where(y, 0.5 / y.mean(), 0.5 / (1 - y.mean()))      # both classes count the same
    t = np.where(y, 1.0, -1.0)
    m = (w @ a) / w.sum()
    A = a - m
    beta = np.linalg.solve((A * w[:, None]).T @ A + RIDGE * np.eye(KEEP), (A * w[:, None]).T @ t)
    return (b - m) @ beta


def main():
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    x, fail, time = load(folder)
    n, cut = len(x), int(TRAIN_SHARE * len(x))
    lot = pd.factorize(time.dt.date)[0]
    early, late = np.arange(n) < cut, np.arange(n) >= cut
    r = dict(records=n, fails=int(fail.sum()), days=int(lot.max() + 1), split=dict(
        first_records=cut, first_fails=int(fail[early].sum()), last_records=n - cut, last_fails=int(fail[late].sum()),
        last_starts=str(time[cut].date())))
    with ProcessPoolExecutor() as ex:
        parts = list(ex.map(as_case, (x[early], x[late], x), (fail[early], fail[late], fail),
                            (time[early].reset_index(drop=True), time[late].reset_index(drop=True), time)))
        first, last, whole = ex.map(links, parts)
        usable = first.usable & last.usable
        looks = int(first.usable.sum())
        found = first[first.p * looks < 0.05]
        top = first[usable].sort_values("p").head(20)
        same = lambda d: [int(((np.sign(last["corr"][i]) == np.sign(d["corr"][i])) and last.p[i] < 0.05)) for i in d.index]  # noqa: E731
        r["sensor_test"] = dict(sensors_tested=looks, below_0_05=int((first.p < 0.05).sum()), expected_by_chance=round(looks * 0.05, 1),
                                significant_after_correction=found.sensor.tolist(), those_that_held_later=int(sum(same(found))),
                                top20=top.sensor.tolist(), top20_same_direction_later=int(sum(np.sign(last["corr"][top.index]) == np.sign(top["corr"]))),
                                top20_held_later=int(sum(same(top))))
        shifts = np.linspace(100, n - 100, 100).astype(int)
        null = np.array(list(ex.map(_null, [(x, fail, lot, s) for s in shifts], chunksize=4)), float)
        r["chance_check"] = dict(slides=len(shifts), fabmind_below_0_05=round(100 * null[:, 0].mean(), 1),
                                 plain_test_below_0_05=round(100 * null[:, 1].mean(), 1),
                                 slides_with_a_corrected_false_find=int(null[:, 2].sum()))
        probs = detect(parts[2])
        days = pd.DataFrame(dict(day=time.dt.date, fail=fail)).groupby("day").fail.agg(["size", "sum"])
        flagged = sorted({d for p in probs for d in p.lots})
        alarms = list(ex.map(_false_alarm, [(x[:, :1], fail, time, s) for s in range(400)], chunksize=20))
        r["detector"] = dict(problems=len(probs), days_flagged={d: [int(q) for q in days.loc[pd.Timestamp(d).date()]] for d in flagged},
                             false_alarm_share_when_shuffled=round(100 * float(np.mean(alarms)), 1),
                             fail_rate=round(100 * float(fail.mean()), 1), healthy_rate_assumed=4.0)
        shuffled = np.array(list(ex.map(_null, [(x, fail, lot, -s) for s in range(1, 101)], chunksize=4)), float)
        best = whole.loc[whole.p.idxmin()]
        r["follow_up"] = dict(
            best_sensor_all_records=best.sensor, its_p=float(f"{best.p:.2g}"),
            formula_p_after_correction=float(f"{min(1, best.p * int(whole.usable.sum())):.2g}"),
            share_of_slides_with_a_sensor_as_strong=round(float((null[:, 3] <= best.p).mean()), 2),
            shuffled_below_0_05=round(100 * shuffled[:, 0].mean(), 1), shuffles_with_a_corrected_false_find=int(shuffled[:, 2].sum()),
            detector_problems_with_weeks_as_lots=len(detect(as_case(x[:, :1], fail, time, "%G-W%V"))),
            fail_rate_first_60=round(100 * float(fail[early].mean()), 1), fail_rate_last_40=round(100 * float(fail[late].mean()), 1),
            auc_on_later_records={})
        r["prediction"] = dict(published_10_fold=PUBLISHED)
        for pick in ("fabmind", "ttest"):
            later = ber(fail[late], fit_predict(x, fail, lot, early, late, pick) > 0)
            folds = []
            for seed in range(5):
                g, guess = np.random.default_rng(seed).permutation(n) % 10, np.empty(n, bool)
                for k in range(10):
                    guess[g == k] = fit_predict(x, fail, lot, g != k, g == k, pick) > 0
                folds.append(ber(fail, guess))
            rng, idx = np.random.default_rng(0), np.flatnonzero(late)
            score = fit_predict(x, fail, lot, early, late, pick)
            guess = score > 0
            order = pd.Series(score).rank().to_numpy()[fail[late]]
            nf = len(order)
            r["follow_up"]["auc_on_later_records"][pick] = round(float((order.sum() - nf * (nf + 1) / 2) / nf / (len(score) - nf)), 2)
            boot = []
            for _ in range(2000):              # resample whole days
                d = rng.choice(np.unique(lot[idx]), len(np.unique(lot[idx])))
                j = np.concatenate([np.flatnonzero(lot[idx] == q) for q in d])
                if fail[idx][j].any():
                    boot.append(ber(fail[idx][j], guess[j])["ber"])
            r["prediction"][pick] = dict(later_records={k: round(v, 1) for k, v in later.items()},
                                         later_ber_95=[round(float(q), 1) for q in np.quantile(boot, (0.025, 0.975))],
                                         random_10_fold={k: round(float(np.mean([f[k] for f in folds])), 1) for k in later})
    out.write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
