# Rework Plan: CS:GO Round Winner at 40 Seconds

Goal: predict `round_winner` (CT or T) from the snapshot with `74 <= time_left <= 76` and no planted bomb,
with match-grouped splits, honest baselines, cluster-bootstrap uncertainty and stated limitations.
Stack: Python 3.13 venv, pandas, numpy, scikit-learn, matplotlib, pytest. Raw data: `data/raw/csgo_round_snapshots.csv`
(Kaggle "CS:GO Round Winner Classification", git-ignored).

## 1. What is wrong now, and what happens to each file

The current code assumes rounds and matches cannot be rebuilt. That is false: file order keeps matches
and rounds (section 2). Consequences: a random row split (stratified shuffle on label and map), no
grouped cross-validation, no tuning, no clustered uncertainty, a leakage "figure" drawn from an invented
constant, a tie rule fixed to CT without data, and documents quoting a leakage range that no code
produced. Also wrong: the 6 "constant columns" are constant in the full file, not in the subset (the
subset has 11); `seaborn`/`jupyter` are installed but not needed; `make all` reinstalls on every run.

| Path | Action | Reason |
|---|---|---|
| `src/__init__.py` | keep | needed for `python -m src.<script>` |
| `src/data.py`, `src/features.py`, `src/split.py`, `src/baselines.py`, `src/models.py`, `src/eval.py`, `src/train.py` | delete | replaced by `src/core.py` + `src/model.py` |
| `src/eda.py` | rewrite | figures 1-5 and `reports/eda.md` |
| `src/core.py` | new | load, ids, validation, filter, features, split, bootstrap, plot style (shared by both scripts) |
| `src/model.py` | new | CV protocol, baselines, ablation, leakage demo, test evaluation, figures 6-12, `reports/model.md` |
| `tests/test_*.py` (5 files) | delete | test the wrong design |
| `tests/test_core.py` | new | one small check per non-trivial rule (section 11) |
| `data/processed/` (`filtered.csv`, `.gitkeep`) | delete | derived, regenerated in seconds, not a deliverable |
| `reports/figures/*.png`, `reports/metrics.json` | delete | produced by the wrong pipeline |
| `reports/eda.md`, `reports/model.md` | new, generated | every table and number, written by code ("generated, do not edit" header) |
| `docs/plan.md` | replaced by this file | |
| `docs/EDA.md` | delete | content moves into the report |
| `docs/report.md` | rewrite | the single narrative deliverable (section 10) |
| `README.md`, `Makefile` | rewrite | short; how to regenerate |
| `requirements.txt` | trim | keep `numpy pandas scipy scikit-learn matplotlib pytest` at the pinned versions (scipy is a scikit-learn dependency); drop jupyter, nbconvert, nbformat, ipykernel, seaborn |
| `.gitignore` | keep | already ignores `data/raw/`, `.venv/` |

Final tree: `src/{__init__,core,eda,model}.py`, `tests/test_core.py`, `reports/{eda,model}.md`,
`reports/figures/fig01..fig12*.png`, `docs/{plan,report}.md`, `README.md`, `Makefile`, `requirements.txt`, `.gitignore`.

## 2. Data validation (`core.validate(df)`; every rule is an `assert`, every count goes to `reports/eda.md`)

Load: `load(path="data/raw/csgo_round_snapshots.csv") -> DataFrame`. Then `add_ids(df)` on the **full file in
original order**, before any filter, sort, shuffle or de-duplication:
- `tot = ct_score + t_score`; `match_start = (map != map.shift()) | (tot < tot.shift())`; `match_id = match_start.cumsum()`.
- `round_start = match_start | (ct_score != ct_score.shift()) | (t_score != t_score.shift())`; `round_id = round_start.cumsum()`.
- `pos = groupby(round_id).cumcount()` (0 = first row of the round).

Assertions (all verified on 2026-11-29 with the probes listed in section 13):
1. Shape `(122410, 97)`; no nulls; `bomb_planted` dtype is `bool`; `round_winner` in {CT, T}; 8 maps.
2. All numeric cells `>= 0`; all numeric columns except `time_left` are whole numbers; `0 <= time_left <= 175`.
3. `ct/t_players_alive` in 0..5 except exactly one row (`t_players_alive = 6`, `t_health = 600`, `time_left = 175`):
   assert it is the only one and that it lies outside the study subset; drop it in the full-file demo (section 5).
4. Per side: `health <= 100*alive`, `armor <= 100*alive`, `helmets <= alive`, `ct_defuse_kits <= ct_players_alive`
   (0 violations each), weapon count `<= 2*alive` in the subset (0 violations).
5. `match_id.nunique() == 701`, `round_id.nunique() == 18703`; 697 matches start at 0-0; rounds per match min 8, median 26, max 66.
6. Inside a round `bomb_planted` never goes True -> False (0 cases).
7. Inside a round `time_left` rises only at a plant row (2,073) or in capped freeze time (previous and current `>= 156`, 2,761); unexplained rises == 0.
8. Labels: the rows with `pos > 0` of each round share one `round_winner` (100 %). The `pos == 0` row carries the
   **previous** round's label (matches the previous winner in 99.2 %, its own in 63.9 %). Rule: any full-file
   analysis drops `pos == 0`; the study subset contains no `pos == 0` row (assert).
9. Score-implied winner, `implied_winner(rounds) -> Series` on a per-round table (first score of the round, next
   round's first score in the same match). Sides swap only when the next total is 15 (half time) or an overtime
   half: `switch = (ntot == 15) | ((ntot > 30) & ((ntot - 30) % 6 == 3))` (totals 33, 39, 45, ...; 31 and 36 are not
   switches). At a switch only the swap pattern counts: CT won if `next == (t, ct+1)`, T won if `next == (t+1, ct)`.
   Elsewhere only the plain step counts: CT won if `next == (ct+1, t)`, T if `next == (ct, t+1)`. Last round of a
   match -> "unknown". Because the rule is strict, a tied score at a switch is not ambiguous.
   Assert 0 unexplained steps over all 18,002 within-match transitions (795 of them swaps). Full-file check: the
   last `pos > 0` label of every non-last round equals the implied winner (18,002 of 18,002). Subset: 10,441 agree,
   **0 disagree**, 417 unknown. Labels are kept unchanged. This corrects the brief's "95 disagree / ambiguous": those
   95 came from a swap-unaware check (section 14, F1).
10. Duplicates (`df.duplicated()` on the 97 raw columns): 4,962 in the full file (freeze time), 0 in the subset (assert).
    Full-file duplicates are kept: 99.98 % have `time_left` > 115 (freeze time); 206 of the 1,942 groups of identical
    rows recur across different rounds (`reports/eda.md`).

## 3. Study filter and selection effect

`study(df) = df[(df.time_left >= 74) & (df.time_left <= 76) & ~df.bomb_planted]`, applied after `add_ids`.
Asserts: 10,858 rows (CT 5,593 / T 5,265), one row per `round_id`, 613 matches, 7 maps (no `de_cache`).
Snapshot timing: snapshots come every 20 s; in-play rows (`pos > 0`, unplanted, `time_left <= 115`) of a round share a
phase `time_left % 20` (spread > 0.1 s in only 203 of 18,701 rounds). Never compute `115 - time_left` on all rows:
values above 115 are freeze time + 155 capped at 175, and planted rows show the bomb timer.

`selection_status(df) -> Series` per round, mutually exclusive, using rows with `pos > 0`:
- `included`: the round has a study row (10,858).
- `(a) timing skip`: not included, but has an unplanted row with `time_left < 74` -> it was running without a bomb
  through the window and no snapshot fell into it (4,748). Unrelated to game state.
- `(b) bomb before window`: not (a), has a planted row (1,445).
- `(c) ended before window`: neither (1,652): last snapshot above 76, no bomb.
Resolution caveat, reported as a cross-tab: when the round's 20-s grid point near 75 s lies in [74, 76] (750 of
(b), 1,005 of (c)) the status is exact; otherwise the plant or end happened between two snapshots 20 s apart and
may fall just after 74 s. Round label for this table = `round_winner` of the round's last row (fully consistent
with the scores, assertion 9). Report per status: rounds, share, CT win share with 95 % match-cluster bootstrap CI,
all produced by `eda.py` (no hard-coded values). Expected reading (probe): (a) close to the included rounds; (b)
T-leaning and (c) CT-leaning, missing by design, so results hold only for rounds still undecided and unplanted at 40 s.

## 4. Features (`core.add_diffs(df)`, row-wise, no fitting, so no leakage)

Raw inputs: `ct/t_players_alive, ct/t_health, ct/t_armor, ct/t_helmets, ct_defuse_kits, ct/t_money,
ct/t_score, map`, 34 `ct_weapon_*`, 34 `t_weapon_*`, 12 `*_grenade_*`. Never inputs: `round_winner`,
`time_left` (constant by construction), `bomb_planted` (all False), ids, `pos`.
Engineered CT-minus-T differences: `alive_diff, health_diff, armor_diff, helmets_diff, money_diff, score_diff`.
Money means team bank at snapshot time, not equipment value; low money can mean it was already spent on guns.
Preprocessing, always inside one `Pipeline` per model (`core.make_pipeline(model, cols)`): when `"map" in cols`,
`ColumnTransformer([("map", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["map"])], remainder="passthrough")`;
otherwise no encoder (groups G1-G5 have no map) -> `StandardScaler()` (logistic regression only) -> model.
No variance filter: the 11 subset-constant weapon columns (section 13) are harmless to trees, to L2 logistic
regression and to `StandardScaler` (zero-variance columns stay unscaled); they are listed in `reports/eda.md` as a finding.
Cumulative ablation groups (`core.GROUPS`, an ordered dict of name -> added columns):
- `G1 alive`: ct/t_players_alive, alive_diff
- `G2 +health/armor`: ct/t_health, ct/t_armor, health_diff, armor_diff
- `G3 +helmets/kits`: ct/t_helmets, ct_defuse_kits, helmets_diff
- `G4 +weapons/grenades`: all `*_weapon_*` and `*_grenade_*`
- `G5 +money`: ct/t_money, money_diff
- `G6 +score/map`: ct/t_score, score_diff, map

## 5. Split, cross-validation and leakage demonstration

Seed `SEED = 42` everywhere (`random_state`, `np.random.default_rng`).
- Hold-out: `core.holdout(sub) -> (train_idx, test_idx)` = first split of
  `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(sub, sub.round_winner, sub.match_id)`
  (about 80/20, stratified). Assert no `match_id` on both sides; report rows, matches and CT share per side as a
  table in `reports/eda.md` (probe: 8,678 / 2,180 rows, 493 / 120 matches, CT 0.515 / 0.516).
- All EDA figures that inform modelling (figures 3-5) use training rows only, with no test labels drawn in them; the
  test part is used once, in milestone 3.
- CV folds: `folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(Xtr, ytr, gtr))`, computed once
  and passed as `cv=folds` to every `GridSearchCV`, every model and every feature group.
Leakage demonstration (`model.leakage_demo()`, labelled as a demonstration, training matches only, no test rows):
- Schemes, 5 folds each: `random` = `StratifiedKFold(5, shuffle=True, random_state=42)`; `match` = the
  `StratifiedGroupKFold` above; `block` = `GroupKFold(5)` on contiguous match blocks
  (`block = match_rank * 5 // n_matches`, match_rank in file order), which also keeps neighbouring maps of one series together.
- Models with fixed settings: RF(`n_estimators=300, min_samples_leaf=5`), LR(`C=1`).
- Population (a): the study training part, features G6. Population (b): all rows of training matches with
  `pos > 0`, minus the anomalous row, features = G6 + `time_left` + `bomb_planted`.
- Report mean and SD of accuracy per scheme. Probe (other seed, for planning only): subset RF 0.733 / 0.730 / 0.730,
  full RF 0.825 / 0.718 / 0.715. Whatever the final numbers are, report them; a near-zero gap on the subset is the
  expected and legitimate finding (one row per round), the full-file gap shows why grouping matters.

## 6. Baselines (fitted on the training part only)

- Majority: `DummyClassifier(strategy="most_frequent")`.
- Players-alive rule: `fit_tie_rule(alive_diff, y) -> label` and `predict_rule(alive_diff, tie) -> labels`.
  `alive_diff > 0` -> CT, `< 0` -> T, `== 0` -> the majority winner among **training** rows with `alive_diff == 0`
  (if exactly equal, the overall training majority). Declared before any test use. Why: ties are 48.7 % of rows, so
  a fixed guess would decide half the score; learning it from training data is the only defensible default. (The old
  code used CT; the probe shows ties are 49.2 % CT, so T is likely.) Inside CV the tie side is re-fitted per fold.
- Reference baseline: the baseline with the higher grouped-CV accuracy on the training part (the same numbers as
  the gray line in fig06). Written to `reports/model.md` in the CV section, before any test evaluation.

## 7. Models and selection

| Model | Grid |
|---|---|
| `LogisticRegression(max_iter=2000)` | `C` in {0.01, 0.1, 1, 10} |
| `DecisionTreeClassifier(random_state=42)` | `max_depth` in {3, 5, 7, 10}, `min_samples_leaf` in {20, 50} |
| `RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)` | `max_features` in {"sqrt", 0.33}, `min_samples_leaf` in {1, 5, 20} |

`GridSearchCV(pipe, grid, cv=folds, scoring=["accuracy", "f1_macro"], refit="accuracy")`. Selection metric:
accuracy (classes are 51.5/48.5, macro-F1 is reported beside it). Ablation: run the search for every model and
group G1..G6; report best mean and SD across the 5 folds (best-of-grid is slightly optimistic, equally for all groups).
Final feature set (one set for all models): find the (model, group) pair with the highest CV mean accuracy; call
that model M, its mean `best_mean` and its fold SD `best_sd`. Scan only M's curve over G1..G6 and choose the
smallest group whose mean is `>= best_mean - best_sd/sqrt(5)` (one-standard-error rule). Refit each model's search on
the whole training part with that group. Final best model = the model with the highest grouped-CV accuracy on the
chosen group (used for permutation importance and slices). Chosen group, reference baseline and final best model
are written to `reports/model.md` before the test section is computed. These three frozen pipelines plus the two
baselines are evaluated on the test set once.

## 8. Evaluation on the test set (`model.evaluate()`)

- Per model and baseline: accuracy, macro-F1, confusion matrix (counts), Brier score (models only).
- Cluster bootstrap `core.cluster_bootstrap(y, preds: dict, groups, metric, n_boot=2000, seed=42) -> dict[name, ndarray]`:
  resample test `match_id`s with replacement, rebuild rows, apply `metric` to every prediction set on the **same**
  resample. CI = 2.5 and 97.5 percentiles. Paired differences = percentile CI of `samples[a] - samples[b]` for each
  model minus the reference baseline (section 6) and for each model pair (LR-DT, LR-RF, DT-RF).
- Multiplicity: all intervals are per comparison and descriptive, not adjusted. The primary, pre-declared comparison
  is final best model minus reference baseline. For the 6 paired differences the table also gives a Bonferroni-width
  interval (0.42 and 99.58 percentiles, i.e. 99.17 %), and for the 3 paired Brier differences between models one at
  98.33 %; the report says so and claims nothing from a single
  secondary CI (slices, ablation curves, model pairs).
- CV spread: mean and SD across the 5 folds for every searched configuration that is reported.
- Calibration: `CalibrationDisplay.from_predictions(..., n_bins=10, strategy="quantile")` per model; Brier score per
  model with a cluster-bootstrap CI and paired Brier differences between models, from the same resamples.
- Permutation importance: `permutation_importance(final_best_model, Xtest, ytest, scoring="accuracy",
  n_repeats=10, random_state=42)` on the pipeline input columns (map permuted as one column). Called
  "predictive association"; correlated inputs (raw vs diff) share importance, which is stated.
- Slices: test accuracy of the rule and of every model by `alive_diff` in {<= -2, -1, 0, +1, >= +2}, with n and cluster CIs.

## 9. Figures (`reports/figures/`, 150 dpi, 6.5 in wide, one takeaway title each)

Style in `core.py`: CT `#0072B2` (blue) from the Okabe-Ito colorblind-safe set, used for the CT side only (every
side-specific quantity is plotted as the CT win share, so no T color is drawn; the 74-76 s window is neutral gray);
models LR `#009E73`, DT `#CC79A7`, RF `#000000` with distinct markers; baselines gray `#7F7F7F`; light gray grid,
no top/right spines, axis labels with units, 95 % intervals as error bars with the method in a caption line.
Data validity is a table in `reports/eda.md` (assertions with counts); counts of zero violations do not need a chart.

| File | Script | Question | Form and encodings | Takeaway to check |
|---|---|---|---|---|
| `fig01_snapshot_timing.png` | eda | When are snapshots taken; what does the window catch? | two panels for `pos>0` unplanted rows: left, histogram of `time_left` (1 s bins), shaded freeze zone > 115 s, band at 74-76 s labelled "75 s left = 40 s elapsed"; right, zoom on 70-80 s with 0.05 s bins and the 74-76 band | snapshots sit on a 20-s grid with a varying phase; the window catches 74.97 but misses 76.03 |
| `fig02_selection.png` | eda | Which rounds are missing and are they different? | left: bar of rounds per status; right: CT win share per status, dot + cluster CI, line at overall share | (a) matches included; (b) T-leaning, (c) CT-leaning |
| `fig03_map_balance.png` | eda | Is the target balanced overall and per map? | training rows only: dot + CI of CT win share per map (n in labels), overall training share as reference line, 50 % line | near 50/50; map differences are small |
| `fig04_alive_diff.png` | eda | How strongly does the man advantage predict the winner? | CT win share vs `alive_diff` (-4..+4), dot + cluster CI, n under each point, 50 % line | monotone; ties near 50 %, so ties are where models can beat the rule |
| `fig05_money_score.png` | eda | Do money and score add visible signal? | two panels, shared y: CT win share by `money_diff` quintile and by `score_diff` bucket (<=-3..>=3), dot + CI | weak, non-causal association; bank money caveat in caption |
| `fig06_ablation.png` | model | What does each feature group add? | CV accuracy mean ± SD vs cumulative group, one line per model, both baselines' CV accuracy as gray lines | most gain from alive + health/armor; chosen group marked |
| `fig07_leakage.png` | model | How much does a random row split inflate CV? | two panels (subset, full file), dot ± SD per scheme, colour per model | gap near 0 on subset, large on full file |
| `fig08_test_comparison.png` | model | Do models beat the baselines on unseen matches? | left: test accuracy and macro-F1 with cluster CIs per model/baseline; right: paired difference vs reference baseline with 95 % CI and 0 line | CI of the difference excludes or includes 0, as computed |
| `fig09_confusion.png` | model | Which side is mispredicted? | 1x4 `ConfusionMatrixDisplay` (rule, LR, DT, RF), counts with row percentages, single-hue gray map | rule over-predicts its tie side |
| `fig10_calibration.png` | model | Are probabilities trustworthy? | reliability curves for 3 models + diagonal; legend gives Brier with 95 % cluster CI | stated from the Brier CIs (e.g. "LR and RF indistinguishable"), not from curve shape alone |
| `fig11_importance.png` | model | Which inputs does the final model rely on? | top 12 permutation importances, bar ± SD | alive and health dominate; association, not effect |
| `fig12_slices.png` | model | Where does the model beat the rule? | test accuracy by `alive_diff` slice, rule vs best model, dot + CI, n labels | gain is concentrated in ties |

## 10. Narrative deliverables

`docs/report.md` (single report, renders on GitHub, figures embedded by relative path, numbers copied only from
`reports/eda.md` and `reports/model.md`):
1. Question and scope (snapshot at 40 s, unplanted, 2019-2020 professional CS:GO).
2. Data and validation: columns and semantics (money = bank, weapons = counts, health/armor = team totals, score = current), validation table, label integrity.
3. Reconstructing matches and rounds: rules, evidence, stale first-row label, side switch.
4. Study population and selection effect (fig01, fig02, status table).
5. Exploratory analysis (fig03-05).
6. Method: split, folds, pipelines, baselines with tie rule, grids, ablation, feature choice rule.
7. Leakage demonstration (fig07, table) and what it means for the subset.
8. Results on the test set (fig08-12, metrics table with CIs, paired differences).
9. Limitations: selection effect (only rounds undecided and unplanted at 40 s); no causal claims (predictive association,
   the first-kill effect is not measured); 2019-2020 pro CS:GO only, not CS2 or amateur play; reconstruction assumes
   file order (map change or score drop starts a match); team identity unknown, so maps of one
   series can land on both sides (block CV as check); money is bank, not equipment value; 20-s snapshot resolution;
   unadjusted per-comparison intervals.
10. Reproduction (commands, runtime).
`README.md`: one-paragraph summary with the headline test result and CI, data download (Kaggle dataset name, place the
CSV at `data/raw/csgo_round_snapshots.csv`), setup (`python -m venv .venv`, `pip install -r requirements.txt`),
`make all` / `make test`, measured runtime, file map (one line per file), link to `docs/report.md`.
`Makefile`: `install`, `eda` (`python -m src.eda`), `model` (`python -m src.model`), `all: eda model`, `test`.

## 11. Tests (`tests/test_core.py`, synthetic frames unless marked)

1. `add_ids`: map change and score drop start matches; score change starts rounds; ids computed before filtering.
2. `implied_winner`: plain +1 step; switch at total 15: `(8,6) -> (6,9)` is CT, `(7,7) -> (7,8)` is CT, `(7,7) -> (8,7)`
   is T; OT switch at total 33: `(16,16) -> (16,17)` is CT; no swap at total 31 (OT start): `(15,15) -> (16,15)` is CT;
   last round unknown.
3. `study`: keeps 74.0 and 76.0, drops 73.99, 76.01 and planted rows.
4. `holdout`: no group on both sides; test share between 0.15 and 0.25.
5. `fit_tie_rule` / `predict_rule`: ties follow the training majority; non-ties follow the sign.
6. `cluster_bootstrap`: same seed gives same samples; identical clusters give a zero-width interval; paired samples share resamples.
7. `selection_status`: one synthetic round per status gets the right label.
8. Raw CSV (`pytest.mark.skipif` when the file is absent): `validate(add_ids(load()))` passes; 701, 18,703, 10,858.
9. (M2) CV folds index only training rows and no fold puts a match on both sides.

## 12. Milestones (each its own branch from develop, merged with `git merge --no-ff`, never pushed)

**M1 `refactor/data-pipeline`**: delete the files marked delete; trim `requirements.txt`; write `src/core.py`
(load, add_ids, implied_winner, validate, study, selection_status, add_diffs, GROUPS, holdout, cluster_bootstrap,
style), `src/eda.py`, `tests/test_core.py`, new `Makefile`, short accurate `README.md` (no results yet).
Done when: `.venv/bin/python -m pytest -q` passes (8 tests); `.venv/bin/python -m src.eda` exits 0, writes
`fig01`-`fig05` and `reports/eda.md` containing 701 matches, 18,703 rounds, 10,858 study rows, 0 unexplained score
steps, subset labels 10,441 agree / 0 disagree / 417 unknown, the 11 subset-constant columns, the train/test balance table,
the four status counts summing to 18,703, the train/test match counts with zero overlap; `git grep` finds none of the old leakage range, the old invented constant or the old row-split class (section 15, D1).

**M2 `feat/grouped-model-selection`**: `src/model.py` CV part: folds, baselines in CV, ablation over G1..G6 x 3 models,
feature-set choice, leakage demo, `fig06`, `fig07`, CV sections of `reports/model.md`. The test indices are not used.
Done when: `python -m src.model` exits 0; `reports/model.md` lists per group and model mean ± SD over 5 folds, the
chosen group and best parameters, and the leakage table for both populations; a test asserts `folds` contain only
training rows; rerunning gives identical `reports/model.md` (`git diff --exit-code reports/`).

**M3 `feat/test-evaluation`**: refit frozen models, single test evaluation, bootstrap CIs and paired differences,
calibration, permutation importance, slices, `fig08`-`fig12`, test sections of `reports/model.md`.
Done when: `make all` exits 0 and writes 12 figures; `reports/model.md` holds a table of accuracy, macro-F1 (point
and 95 % CI) for 2 baselines + 3 models, paired differences vs the reference baseline and between models (95 % and
Bonferroni-width), Brier scores with CIs, slice table;
second run is byte-identical; pytest passes.

**M4 `docs/final-report`**: write `docs/report.md` and the full `README.md`; measure runtime of `make all` (`time make all`)
and record it. Done when: every number in report and README occurs in `reports/eda.md` or `reports/model.md`
(check with a grep loop over the numbers); every figure is referenced; limitations section covers the nine items in section 10;
`git status` is clean on develop after the merge.

## 13. Risks and open questions (default decision in bold)

- Exact-count assertions fail on another copy of the CSV. **Keep them**: they pin the analysed file; the message names the expected value.
- Status (b)/(c) timing is ambiguous for rounds whose grid misses the window. **Report the exact/ambiguous cross-tab, do not re-classify.**
- Same-series maps split across sides. **State as limitation; block CV is the robustness check.**
- One-SE rule may pick a small group that ignores score/map. **Accept; report the full-group CV score beside it.**
- RF probabilities may be poorly calibrated. **Report, do not recalibrate** (out of scope, would need another held-out part).
- Bootstrap with about 123 test matches gives wide intervals. **Report them as they are; no claim without a CI.**
- Permutation importance splits credit between raw and diff columns. **State it; no grouped importance.**
- Runtime: probe timings (RF CV on 8.7k rows about 1 s per 5 folds, on 85k rows about 13 s) give an expected
  **3-6 min** for `make all` on a laptop with `n_jobs=-1`; if over 10 min, reduce RF trees to 200 and record it.
- Verification probes used for this plan (not committed): the provided grouping check reproduced 701 matches, 18,703
  rounds, 10,858 rows; additional probes confirmed the half-switch rule, the selection statuses, the subset constant columns
  (`ct_weapon_bizon, ct_weapon_g3sg1, ct_weapon_m249, t_weapon_m249, t_weapon_mag7, ct_weapon_negev, t_weapon_negev,
  ct_weapon_r8revolver, t_weapon_r8revolver, ct_weapon_sawedoff, t_weapon_scar20`), 7 maps, 48.7 % ties and 81.8 % rule accuracy on non-ties.

## 14. Review log

| Id | Disposition | Reason |
|---|---|---|
| F1 | accepted | Probe: strict switch rule (15; 33, 39, ... via `% 6 == 3`; swap only at a switch) explains all 18,002 transitions; subset 10,441 / 0 / 417; "ambiguous" removed, test 2 rewritten. |
| F2 | accepted | Hard-coded status shares removed; `eda.py` computes them with cluster CIs from the last-row label. |
| F3 | accepted | One-SE scan limited to the best model's curve; final best model fixed by CV and recorded before testing. |
| F4 | accepted | Reference baseline chosen by grouped-CV accuracy on the training part and recorded before testing. |
| F5 | accepted | fig03 uses training rows only; train/test balance moved to a table in `reports/eda.md`. |
| F6 | accepted | Intervals declared per comparison; primary comparison pre-declared; Bonferroni-width interval for the 6 paired differences. |
| F7 | accepted | Brier CIs and paired Brier differences; fig01 gains a 70-80 s zoom panel with 0.05 s bins. |
| F8 | accepted | VarianceThreshold dropped (constant columns are harmless, listed as a finding); map encoder only when `map` is in the group. |

## 15. Decisions and deviations

| Id | Milestone | Deviation | Reason |
|---|---|---|---|
| D1 | M1 | Section 1 and the M1 done criterion no longer spell out the old leakage range, the old constant or the old split class. | The done criterion is a `git grep` for those strings; quoting them in this file would make the check fail on the plan itself. |
| D2 | M1 | `docs/report.md` deleted in M1 instead of rewritten in M4. | Its numbers and claims came from the row-level split; M4 writes the report from scratch. |
| D3 | M1 | `Makefile` has `install`, `eda`, `all: eda`, `test`; M2 adds `model` and extends `all`. | `src/model.py` does not exist yet; a target that cannot run is not added. |
| D4 | M1 | `fit_tie_rule`, `predict_rule`, `round_table`, `group_cols` and `ci` live in `core.py`. | Test 5 needs the tie rule in M1; the others are small helpers shared by both scripts. |
| D5 | M1 | fig01 zooms on 68-82 s with a log y axis; its takeaway is "most rounds have a snapshot at about 74.9 s, rounds on another phase (e.g. 70 s) have none", not "misses 76.03". | Measured: 10,710 of 10,858 included rounds have phase about 15 s; excluded (a) rounds mostly have phase about 7-13 s; snapshots at 76.03 s are rare. |
| D6 | M1 | With the swap-aware rule the first row of a round carries the previous round's label in 100.0 % of checkable rounds (own round 63.8 %), not 99.2 % / 63.9 %. | The earlier figures came from a swap-unaware check; `reports/eda.md` holds the computed values. |
| D7 | M1 | `validate()` runs before `add_diffs()`. | Diff columns are legitimately negative and would break the non-negativity assertion. |
| D8 | M2 | `cv_folds(train)` lives in `core.py` next to `holdout`. | Test 9 checks it beside the hold-out test, and the leakage demo reuses it for its match-grouped scheme on both populations. |
| D9 | M2 | The ablation searches use `refit=False`; best grid points come from `cv_results_` (first maximum of mean accuracy). Refitting the three models on the whole training part with the chosen group is left to M3. | Refitting 18 searches that are never scored would only add runtime; M3 builds the frozen pipelines from the recorded best parameters. |
| D10 | M2 | fig06's takeaway is "health and armor add most, then helmets and kits; later groups are flat", not "most gain from alive + health/armor". | Measured: on group G1 every model equals the players-alive rule (0.665); the gains start at G2 (`reports/model.md`). |
| D11 | M2 | Final best model RF is ahead of LR on the chosen group by less than 0.001 CV accuracy; the rule (highest mean) is applied as declared and the unrounded values are printed in `reports/model.md`. | The choice rule was fixed in section 7; a near-tie is reported, not re-decided. |
| D12 | M2 | Fold SD is the population SD (ddof 0) as returned by scikit-learn, also inside the one-SE bar. | One convention for all reported SDs. |
| D13 | M2 | `python -m src.model` (CV part) takes about 140 s wall on the development laptop; most of it is the random-forest grid. | Within the 3-6 min budget of section 13; no reduction of trees needed. |
| D14 | M3 | fig11 shows all 13 columns of the chosen group, not the top 12. | The chosen group G3 has only 13 inputs; dropping one would hide the smallest value for no gain. |
| D15 | M3 | fig11's takeaway is generated from the data: on the test part the random forest loses most accuracy when `armor_diff`, `ct_defuse_kits` or `health_diff` is permuted; the players-alive columns rank low, not "alive and health dominate". | Health and armor totals are zero for dead players, so they carry the players-alive information; permutation importance splits credit between correlated inputs (stated in the caption and report). |
| D16 | M3 | Accuracy and macro-F1 inside the bootstrap are computed with two small numpy functions (`acc`, `macro_f1` in `src/model.py`) instead of `sklearn.metrics`. | About 30,000 metric calls; the numpy versions are much faster and were checked to equal `accuracy_score` / `f1_score(average="macro")`, including the all-one-class majority prediction. |
| D17 | M3 | Figure titles of fig08-fig12 are built from the computed values (difference and CI, miss rates, Brier comparisons, largest slice gain). | A title stating the takeaway must not drift from the numbers in `reports/model.md`. |
| D18 | M3 | `make all` takes about 135 s wall on the development laptop (EDA about 5 s, model script about 130 s including the test evaluation). | Within the 3-6 min budget of section 13. |
| D19 | M4 | The number check for `docs/report.md` and `README.md` exempts fixed constants (clock values 115, 155, 175; data years 2019-2020; the course number; figure and section labels) and the measured runtime of `make all`. | These are not results of the analysis; the runtime is measured with `time make all` (real 140.22 s on the development laptop) and cannot appear in the generated reports, which must stay byte-identical between runs. Every other number was checked to occur in `reports/eda.md` or `reports/model.md`. |
| D20 | M4 | The branch `docs/final-report` from the first implementation (already merged into develop) was deleted with `git branch -d` and recreated from the current develop. | The milestone branch name was taken by a fully merged branch; its commits stay in develop's history, so nothing is rewritten. |
| D21 | Review 1 | `validate()` also counts groups of identical rows and those spanning more than one round (1,942 / 206) and the freeze-time share of duplicates (99.98 %); the report no longer says duplicates lie "inside one round". | Measured: 206 identical states recur across different rounds. |
| D22 | Review 1 | Paired Brier differences between the 3 model pairs also get a Bonferroni-width 98.33 % interval; fig10's title is decided by those intervals and built in one f-string. | The "DT probabilities worse than LR and RF" claim must not rest on unadjusted secondary intervals; it holds at 98.33 % (LR - DT [-0.0105, -0.0017], DT - RF [+0.0029, +0.0108]). |
| D23 | Review 1 | fig04/fig05 dots use smaller markers (3.5 pt) and thicker interval lines; fig04's caption names the single-outcome bins (-4, +4) whose percentile interval has zero width. | The intervals were hidden behind the markers, and a zero-width interval must not read as certainty. |
| D24 | Review 1 | fig01 shades the 74-76 s window in neutral gray `#BBBBBB`; the unused T color constant is removed and the baselines' gray joins `MODEL_COLORS` (the one-line color helper in `model.py` is gone). | Orange is reserved for the T side; no figure draws T separately because side quantities are plotted as the CT win share. |
| D25 | Review 1 | Tests now separate the tie-side majority from the overall majority, cover a round boundary on a `t_score`-only change and a stale first row inside the window. | Mutations of each of these rules previously left the suite green; each now fails one test. |
| D26 | Review 1 | README gains a Limitations list, the dataset URL, the Python version (3.13) and the statement that only direct dependencies are pinned; five fully merged branches of the first implementation were deleted with `git branch -d`. | Reproducibility and repository hygiene; no history is rewritten. |
| D27 | Review 2 | Wording only: fig09 takes the tie side from the fitted rule instead of fixed text; fig03 title says the map shares range with wide intervals; fig01 caption says "unplanted rows, freeze time included"; the snapshot-resolution caveat states the direction of the possible misclassification; the tied-rounds gain is called "concentrated", a descriptive slice comparison. | Round 2 minor findings; no number changed. Left as is: fixed takeaway wording in fig02/fig04/fig06 titles (the CSV is pinned by `validate`) and the scipy pin (a scikit-learn dependency). |
