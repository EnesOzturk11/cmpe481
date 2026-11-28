# CS:GO Round Winner at 40 Seconds

CMPE 481 "Data Analysis and Visualization" term project. From the game-state snapshot taken about 40 s into a
professional CS:GO round (74-76 s left on the clock, bomb not planted), how well can the round winner (CT or T) be
predicted, and does a model beat the rule "the side with more players alive wins"? Rows of the dataset are
snapshots, so matches and rounds are rebuilt from the file order and every split, fold and confidence interval is
grouped by match. On 120 held-out matches (2,180 rounds) a random forest on players alive, health, armor, helmets and
defuse kits reaches accuracy 0.734 [0.716, 0.752] against 0.675 [0.654, 0.694] for the players-alive rule: a paired
difference of **+0.060, 95% CI [+0.038, +0.082]** (match-level cluster bootstrap), gained almost entirely in rounds
where players alive are tied. Logistic regression is indistinguishable from the random forest. The result holds only
for rounds still running without a planted bomb at that moment, and it is predictive association, not a causal
effect.

**Report:** [`docs/report.md`](docs/report.md). Generated numbers and tables: [`reports/eda.md`](reports/eda.md)
(validation, reconstruction, selection effect, hold-out) and [`reports/model.md`](reports/model.md) (cross-validation,
ablation, leakage demonstration, test evaluation). Figures: `reports/figures/fig01`-`fig12`.

## Data

Kaggle dataset "CS:GO Round Winner Classification"
(<https://www.kaggle.com/datasets/christianlillelund/csgo-round-winner-classification>; 122,410 snapshots, 97 columns,
professional matches from 2019-2020). Download `csgo_round_snapshots.csv` and place it at `data/raw/csgo_round_snapshots.csv` (git-ignored).

## Setup and run

Requires Python 3.13 (developed on 3.13.5). `requirements.txt` pins the direct dependencies only; their own
dependencies (for example joblib, threadpoolctl, pillow) are resolved by pip at install time.

```bash
make install   # python3 -m venv .venv, then .venv/bin/python -m pip install -r requirements.txt
make all       # src.eda then src.model: reports/eda.md, reports/model.md, reports/figures/fig01-fig12
make test      # pytest; the raw-file test skips when the CSV is absent
```

`make all` regenerates every number and figure from the raw CSV in about 140 s on a laptop (measured with
`time make all`: real 140.22 s; the EDA part takes a few seconds, the rest is the model script). Seeds are fixed
(42) and two runs give byte-identical outputs.

## Limitations

- Selection effect: only 58.1% of rounds have a qualifying snapshot; results hold only for rounds still running
  without a planted bomb about 40 s in.
- Predictive association only; no causal claims (for example about the first kill).
- Professional CS:GO from 2019-2020 only; no generalisation to CS2, the current meta or amateur play.
- Team identities are unknown, so two maps of the same series can fall on both sides of the split.
- Snapshots come every 20 s, so the exclusion reason of some rounds (bomb plant or round end) is not exact.

Details: section 9 of the report.

## Files

- `src/core.py`: loading, match and round ids, validation asserts, study filter, selection status, features, grouped hold-out and folds, players-alive rule, cluster bootstrap, plot style
- `src/eda.py`: writes `reports/eda.md` and figures 1-5
- `src/model.py`: grouped-CV baselines, feature-group ablation, model choice, leakage demonstration and the single test evaluation; writes `reports/model.md` and figures 6-12
- `tests/test_core.py`: one check per non-trivial rule
- `docs/report.md`: the project report
- `docs/plan.md`: project plan and recorded decisions
- `Makefile`, `requirements.txt`: setup and run commands, pinned dependencies
