# FabMind

An AI investigator for chip yield loss. It proposes likely process causes, tests
each one against fab data, and reports a ranked list with evidence.

Status: week 2 of 5. The simulator, baselines, scorer, detector, test tools and
wafer-map labeller work. The AI investigator is not built yet.

## Run it

```
pip install -e ".[dev,labeller]"
pytest
python -m fabmind.cli generate --split dev --seed 2701 --data data --answers answers
python -m fabmind.cli baseline --data data --answers answers
python -m fabmind.calibrate 70 777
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
- `scripted.py` runs a fixed investigation with no language model.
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

## Labeller result

Macro F1 0.890 over 8 defect classes on 3,827 held-back WM-811K wafers (target
0.80). Wafers from the same lot, and exact duplicates, stay on one side of the
split. Weakest class: Scratch, 0.779. Near-full has only 22 test wafers. The
model was picked on separate validation wafers and tested once.

It has only seen defective wafers, so it cannot say "no pattern". The detector
decides which wafers are bad.

## Known limits

- Simulated wafer maps use drawn shapes, not real WM-811K patterns yet.
- Fault sizes and rates are assumptions and no yield engineer has reviewed them.
- The sealed cases do not exist yet. Generate them with a fresh seed only after
  the code is frozen in week 4.

## Data credit

M.-J. Wu, J.-S. R. Jang and J.-L. Chen, "Wafer Map Failure Pattern Recognition
and Similarity Ranking for Large-Scale Data Sets," IEEE Transactions on
Semiconductor Manufacturing, vol. 28, no. 1, pp. 1-12, Feb. 2015.
MIR-WM811K: Dataset for wafer map failure pattern recognition, 2015,
http://mirlab.org/dataset/public/. Copyright 2015 Jyh-Shing Roger Jang.
