# FabMind

An AI investigator for chip yield loss. It proposes likely process causes, tests
each one against fab data, and reports a ranked list with evidence.

Status: week 3 of 5. The simulator, baselines, detector, test tools, wafer-map
labeller and review app work. The AI investigator is built and tested with a stand-in model. It
has not yet run on a real model, so there is no AI result to report.

## Try the review app

```
pip install -e ".[app]"
streamlit run app.py
```

Press "Make 8 practice cases". For each case you see what went wrong, up to three
suspects with the evidence for and against, and buttons to accept or reject each
one. You can test your own idea, including two conditions together. When you
finish, the app shows what was really planted. It is free: the suspects come
from the scripted investigation, and the app never calls a paid model. Reviews
are saved in `reviews/`.

![The review app](docs/app.png)

## Run it

```
pip install -e ".[dev,labeller]"
pytest
python -m fabmind.cli generate --split dev --seed 2701 --data data --answers answers
python -m fabmind.cli baseline --data data --answers answers
python -m fabmind.calibrate 70 777
```

To run the AI investigator (this costs money, and both limits are required):

```
pip install -e ".[ai]"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m fabmind.cli generate --split dev --hard --seed 2703 --data hard --answers hard-answers
python -m fabmind.investigator hard/dev-hard-001 --max-dollars 2
python -m fabmind.evaluate hard hard-answers --total-dollars 20 --per-case 2
```

To repeat the SECOM check, unzip
[SECOM](https://archive.ics.uci.edu/static/public/179/secom.zip) into `data-secom/`, then:

```
python scripts/secom.py data-secom results/secom.json
```

To train the labeller, download
[WM-811K](http://mirlab.org/dataSet/public/MIR-WM811K.zip), then:

```
python -I scripts/prepare_wm811k.py WM811K.pkl wm811k_defects.npz
python -m fabmind.labeller train wm811k_defects.npz models/labeller.pt
python -m fabmind.labeller test  wm811k_defects.npz models/labeller.pt
```

## What is here

- `simulator.py` builds a case: 60 lots, 1,500 wafers, 36 steps, sensors,
  maintenance, wafer maps, and 8 kinds of planted fault. Misleading cases add an
  innocent factor that shares nearly the same wafers as the real cause.
- `baseline.py` is the standard check for what bad wafers have in common, with
  and without adjusting for each product's normal yield.
- `detector.py` flags bad lots and splits them into problems by failure shape.
- `tools.py` holds the tests: matched comparison, sensor link, onset against
  maintenance, long waits, and first wafers of a lot. The lot is the unit of
  evidence, because wafers in a lot are not independent.
- `casefile.py` gathers the evidence for the app and keeps the answer shut until a
  review is finished. `app.py` is the screen.
- `scripted.py` runs a fixed investigation with no language model.
- `session.py` runs tests for the AI, logs every one, and refuses a report that
  quotes a number its cited test did not produce, or a cause that is not
  significant after correcting for every comparison made.
- `investigator.py` is the AI loop, with a spending limit per case.
- `evaluate.py` scores it beside the script, with a total spending limit.
- `labeller.py` names the failure pattern on a wafer map.
- `scorer.py` compares suspects with the answer. It checks location, not yet the
  fault type. Answers are always written outside the data folder.

## Demo page

`docs/` holds a static page with four recorded development cases, chosen to
show a misleading case, two causes, a false alarm and a miss. Rebuild its data
with `scripts/build_demo.py`.

## Results on fresh cases

`fabmind.calibrate 70 777`: 70 cases of each kind, true cause ranked first.

| Method | One cause | Misleading | Two causes | False alarms |
| --- | --- | --- | --- | --- |
| Commonality | 79% | 56% | 54% | 24% |
| Commonality, product-adjusted | 81% | 66% | 56% | 9% |
| Scripted, no language model | 90% | 90% | 90% | 0% |

The detector flagged 209 of 210 faulty cases and none of the 70 healthy ones.

The scripted result flatters it. The same author wrote the simulator and the
script, and the script checks exactly the kinds of cause the simulator plants,
including the same three-wafer rule and one of the same waiting-time limits.

## Cases the script cannot solve

The AI has to earn its place here. Each hard case has a cause that no single
factor explains: two tools together, a night shift, a bad period at one step, a
new recipe on one tool, or a bad supply feeding two tools that only the
engineers' notes mention. Most notes are routine and some are wrong.

`fabmind.solvable` checked 100 fresh hard cases. The script named none of the
full causes. Named exactly, the true cause explained about 80% of the yield
variation, against 43% for the best single factor, so the answers are there to
be found. (The recipe type was then changed to make it identifiable; a rerun on
40 cases gave 79% and 36%.)

The script was written before these cases and never looks for combinations,
shifts or periods. A script extended to do so would solve some of them. Only the
shared supply needs the notes to be read.

## Labeller result

Macro F1 0.890 over 8 defect classes on 3,827 held-back WM-811K wafers (target
0.80). Wafers from the same lot, and exact duplicates, stay on one side of the
split. Weakest class: Scratch, 0.779. Near-full has only 22 test wafers. The
model was picked on separate validation wafers and tested once.

It has only seen defective wafers, so it cannot say "no pattern". The detector
decides which wafers are bad.

## Check on real factory data (SECOM)

SECOM holds 1,567 real production records with 590 sensor readings and a pass or
fail result. It names no causes, so it can test the tools but not a diagnosis.
Run it with `scripts/secom.py`; every figure is in `results/secom.json`.

| Balanced error rate (50% is guessing) | Random 10-fold | Trained on earlier, tested on later records |
| --- | --- | --- |
| Published baselines | 33.5% to 40.1% | not reported |
| FabMind's choice of 40 sensors | 34.7% | 52.9% (45.0% to 57.6%) |
| Plain t-test choice of 40 sensors | 34.2% | 53.9% (47.7% to 57.5%) |

- **Prediction does not carry forward.** The same simple model matches the
  published score when records are mixed at random, and does no better than
  guessing on later records. The later part has only 28 fails.
- **The sensor test found nothing it could stand behind.** In the first 60% of
  records no sensor passed the correction. Of the 20 strongest, 1 held up later.
- **The p-values are too optimistic on this data.** When pass/fail was slid
  against the sensors, so that any link was chance, 9.7% of p-values fell below
  0.05 instead of 5%, and 49 of 100 slides gave at least one false find even after
  correction. Shuffling the records gave 47 of 100, so rare pass/fail results are
  part of the problem, not only drift. On pass/fail data, judge a sensor against
  slid data, not the formula. The simulated cases use a continuous yield, where
  the 0.05 rate checked out at 5.3%.
- **The detector raised no alarm.** The fail rate fell from 8.1% to 4.5% between
  the two parts. With days as lots the detector misses a change that slow; with
  weeks as lots, tried afterwards, it flags one problem. Nobody knows which
  answer is right, because SECOM does not record real incidents.

The plan was fixed before the results were seen, except the parts marked
`follow_up` in the results file.

## Known limits

- Simulated wafer maps use drawn shapes, not real WM-811K patterns yet.
- Fault sizes and rates are assumptions and no yield engineer has reviewed them.
- The sealed cases do not exist yet. Generate them with a fresh seed only after
  the code is frozen in week 4.

## Data credit

M. McCann and A. Johnston, SECOM, UCI Machine Learning Repository, 2008,
https://archive.ics.uci.edu/dataset/179/secom, CC BY 4.0.

M.-J. Wu, J.-S. R. Jang and J.-L. Chen, "Wafer Map Failure Pattern Recognition
and Similarity Ranking for Large-Scale Data Sets," IEEE Transactions on
Semiconductor Manufacturing, vol. 28, no. 1, pp. 1-12, Feb. 2015.
MIR-WM811K: Dataset for wafer map failure pattern recognition, 2015,
http://mirlab.org/dataset/public/. Copyright 2015 Jyh-Shing Roger Jang.
