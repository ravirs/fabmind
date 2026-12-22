# FabMind

An AI investigator for chip yield loss. It proposes likely process causes, tests
each one against fab data, and reports a ranked list with evidence.

Status: week 1 of 5. The simulator, baseline and scorer work. The investigator
is not built yet.

## Run it

```
pip install -e ".[dev]"
pytest
python -m fabmind.cli generate --split dev --seed 2701 --data data --answers answers
python -m fabmind.cli baseline --data data --answers answers
python -m fabmind.calibrate 140
```

## What is here

- `fabmind/simulator.py` builds a case: 60 lots, 1,500 wafers, 36 steps, sensors,
  maintenance, wafer maps, and 8 kinds of planted fault. Misleading cases add an
  innocent factor that shares nearly the same wafers as the real cause.
- `fabmind/baseline.py` is the standard check for what bad wafers have in common,
  with and without adjusting for each product's normal yield.
- `fabmind/scorer.py` compares suspects with the answer. A match needs the right
  step and the right tool, chamber, recipe or batch. Fault type is not scored for
  the baseline, which cannot name one.
- Answers are always written outside the data folder.

## Week 1 result

420 fresh cases, 140 of each kind (`fabmind.calibrate`), adjusted baseline:

| Cases | True cause first | In top three | False alarms |
| --- | --- | --- | --- |
| One clear cause | 80% | 84% | |
| Misleading | 61% | 84% | |
| No fault | | | 6% |

The baseline scores zero on queue-time faults because it does not look at
waiting time. That is one seventh of the clear and misleading cases.

The first simulator version was too easy: misleading cases scored close to clear
ones on 60 cases. Lookalikes were then added for every fault type.

## Known limits

- Wafer maps use drawn shapes, not real WM-811K patterns yet.
- Fault sizes and rates are assumptions and no yield engineer has reviewed them.
- The sealed cases do not exist yet. Generate them with a fresh seed only after
  the code is frozen in week 4.
