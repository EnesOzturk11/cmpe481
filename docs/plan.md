# Rework Plan: CS:GO Round Winner at 40 Seconds

Goal: predict `round_winner` (CT or T) from the snapshot with `74 <= time_left <= 76` and no planted bomb,
with match-grouped splits, honest baselines, cluster-bootstrap uncertainty and stated limitations.
Stack: Python 3.13 venv, pandas, numpy, scikit-learn, matplotlib, pytest. Raw data: `data/raw/csgo_round_snapshots.csv`
(Kaggle "CS:GO Round Winner Classification", git-ignored).

## 1. What is wrong now, and what happens to each file

The current code assumes rounds and matches cannot be rebuilt. That is false: file order keeps matches
and rounds (section 2). Consequences: a random row split (`StratifiedShuffleSplit` on label and map), no
grouped cross-validation, no tuning, no clustered uncertainty, a leakage "figure" drawn from an invented
2.5 % constant, a tie rule fixed to CT without data, and documents claiming "2-5 % leakage" that no code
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
   round's first score in the same match). A half switch happens when the next total is 15 or (next total > 30 and
   `(next_total - 30) % 3 == 0`). CT won if `next == (ct+1, t)`, or at a half switch if `next == (t, ct+1)`; T symmetric.
   If both hold (tied score at a switch) -> "ambiguous"; last round of a match -> "unknown".
   Assert every non-last round is explained (0 irregular steps left). Subset result: 10,346 agree, **0 disagree**,
   95 ambiguous (tied at a half switch), 417 unknown. This refines the brief's "95 disagree": with switches limited
   to real half boundaries those 95 are ambiguous, not wrong. Labels are kept unchanged.
10. Duplicates (`df.duplicated()` on the 97 raw columns): 4,962 in the full file (freeze time), 0 in the subset (assert).
    Full-file duplicates are kept: they are separate moments with identical state inside one round.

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
may fall just after 74 s. Round label for this table = `round_winner` of the round's last row.
Report per status: rounds, share, CT win share with 95 % match-cluster bootstrap CI. Probe values (CT share):
included 0.516, (a) 0.512, (b) 0.227, (c) 0.715. Reading: (a) looks like the included rounds; (b) and (c) are
strongly one-sided and are missing by design, so results hold only for rounds still undecided and unplanted at 40 s.

## 4. Features (`core.add_diffs(df)`, row-wise, no fitting, so no leakage)

Raw inputs: `ct/t_players_alive, ct/t_health, ct/t_armor, ct/t_helmets, ct_defuse_kits, ct/t_money,
ct/t_score, map`, 34 `ct_weapon_*`, 34 `t_weapon_*`, 12 `*_grenade_*`. Never inputs: `round_winner`,
`time_left` (constant by construction), `bomb_planted` (all False), ids, `pos`.
Engineered CT-minus-T differences: `alive_diff, health_diff, armor_diff, helmets_diff, money_diff, score_diff`.
Money means team bank at snapshot time, not equipment value; low money can mean it was already spent on guns.
Preprocessing, always inside one `Pipeline` per model (`core.make_pipeline(model, cols)`):
`ColumnTransformer([("map", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["map"])], remainder="passthrough")`
-> `VarianceThreshold(0.005)` (drops constant and near-constant count columns, about "non-zero in < 0.5 % of rows",
re-fitted on each training fold) -> `StandardScaler()` (logistic regression only) -> model.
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
  (about 80/20, stratified). Assert no `match_id` on both sides; report rows, matches and CT share per side.
- All EDA figures that inform modelling (figures 3-5) use the training part only; the test part is used once, in milestone 3.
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

## 7. Models and selection

| Model | Grid |
|---|---|
| `LogisticRegression(max_iter=2000)` | `C` in {0.01, 0.1, 1, 10} |
| `DecisionTreeClassifier(random_state=42)` | `max_depth` in {3, 5, 7, 10}, `min_samples_leaf` in {20, 50} |
| `RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)` | `max_features` in {"sqrt", 0.33}, `min_samples_leaf` in {1, 5, 20} |

`GridSearchCV(pipe, grid, cv=folds, scoring=["accuracy", "f1_macro"], refit="accuracy")`. Selection metric:
accuracy (classes are 51.5/48.5, macro-F1 is reported beside it). Ablation: run the search for every model and
group G1..G6; report best mean and SD across the 5 folds (best-of-grid is slightly optimistic, equally for all groups).
Final feature set (one set for all models): take the model with the highest CV accuracy over all groups; choose the
smallest group whose mean is `>= best_mean - best_sd/sqrt(5)` (one-standard-error rule). Refit each model's search on
the whole training part with that group. These three frozen pipelines plus the two baselines are evaluated on the test set once.

## 8. Evaluation on the test set (`model.evaluate()`)

- Per model and baseline: accuracy, macro-F1, confusion matrix (counts), Brier score (models only).
- Cluster bootstrap `core.cluster_bootstrap(y, preds: dict, groups, metric, n_boot=2000, seed=42) -> dict[name, ndarray]`:
  resample test `match_id`s with replacement, rebuild rows, apply `metric` to every prediction set on the **same**
  resample. CI = 2.5 and 97.5 percentiles. Paired differences = percentile CI of `samples[a] - samples[b]` for each
  model minus the better baseline (the rule) and for each model pair (LR-DT, LR-RF, DT-RF).
- CV spread: mean and SD across the 5 folds for every searched configuration that is reported.
- Calibration: `CalibrationDisplay.from_predictions(..., n_bins=10, strategy="quantile")` per model.
- Permutation importance: `permutation_importance(final_best_model, Xtest, ytest, scoring="accuracy",
  n_repeats=10, random_state=42)` on the pipeline input columns (map permuted as one column). Called
  "predictive association"; correlated inputs (raw vs diff) share importance, which is stated.
- Slices: test accuracy of the rule and of every model by `alive_diff` in {<= -2, -1, 0, +1, >= +2}, with n and cluster CIs.

## 9. Figures (`reports/figures/`, 150 dpi, 6.5 in wide, one takeaway title each)

Style in `core.py`: CT `#0072B2` (blue), T `#E69F00` (orange) from the Okabe-Ito colorblind-safe set, used for sides only;
models LR `#009E73`, DT `#CC79A7`, RF `#000000` with distinct markers; baselines gray `#7F7F7F`; light gray grid,
no top/right spines, axis labels with units, 95 % intervals as error bars with the method in a caption line.
Data validity is a table in `reports/eda.md` (assertions with counts); counts of zero violations do not need a chart.

| File | Script | Question | Form and encodings | Takeaway to check |
|---|---|---|---|---|
| `fig01_snapshot_timing.png` | eda | When are snapshots taken; what does the window catch? | histogram of `time_left` (1 s bins) for `pos>0` unplanted rows; shaded freeze zone > 115 s; band at 74-76 s labelled "75 s left = 40 s elapsed" | snapshots sit on a 20-s grid; the window catches the 74.9 s grid line |
| `fig02_selection.png` | eda | Which rounds are missing and are they different? | left: bar of rounds per status; right: CT win share per status, dot + cluster CI, line at overall share | (a) matches included; (b) T-leaning, (c) CT-leaning |
| `fig03_map_balance.png` | eda | Is the target balanced overall, per map and per split side? | dot + CI of CT win share per map (n in labels), overall train and test shares as reference marks, 50 % line | near 50/50; map differences are small |
| `fig04_alive_diff.png` | eda | How strongly does the man advantage predict the winner? | CT win share vs `alive_diff` (-4..+4), dot + cluster CI, n under each point, 50 % line | monotone; ties near 50 %, so ties are where models can beat the rule |
| `fig05_money_score.png` | eda | Do money and score add visible signal? | two panels, shared y: CT win share by `money_diff` quintile and by `score_diff` bucket (<=-3..>=3), dot + CI | weak, non-causal association; bank money caveat in caption |
| `fig06_ablation.png` | model | What does each feature group add? | CV accuracy mean ± SD vs cumulative group, one line per model, rule's CV accuracy as gray line | most gain from alive + health/armor; chosen group marked |
| `fig07_leakage.png` | model | How much does a random row split inflate CV? | two panels (subset, full file), dot ± SD per scheme, colour per model | gap near 0 on subset, large on full file |
| `fig08_test_comparison.png` | model | Do models beat the baselines on unseen matches? | left: test accuracy and macro-F1 with cluster CIs per model/baseline; right: paired difference vs rule with CI and 0 line | CI of the difference excludes or includes 0, as computed |
| `fig09_confusion.png` | model | Which side is mispredicted? | 1x4 `ConfusionMatrixDisplay` (rule, LR, DT, RF), counts with row percentages, single-hue gray map | rule over-predicts its tie side |
| `fig10_calibration.png` | model | Are probabilities trustworthy? | reliability curves for 3 models + diagonal, Brier in legend | which model is closest to the diagonal |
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
   file order (map change or score drop starts a match), 95 ambiguous labels kept; team identity unknown, so maps of one
   series can land on both sides (block CV as check); money is bank, not equipment value; 20-s snapshot resolution.
10. Reproduction (commands, runtime).
`README.md`: one-paragraph summary with the headline test result and CI, data download (Kaggle dataset name, place the
CSV at `data/raw/csgo_round_snapshots.csv`), setup (`python -m venv .venv`, `pip install -r requirements.txt`),
`make all` / `make test`, measured runtime, file map (one line per file), link to `docs/report.md`.
`Makefile`: `install`, `eda` (`python -m src.eda`), `model` (`python -m src.model`), `all: eda model`, `test`.

## 11. Tests (`tests/test_core.py`, synthetic frames unless marked)

1. `add_ids`: map change and score drop start matches; score change starts rounds; ids computed before filtering.
2. `implied_winner`: plain +1 step, switch at total 15 (`(8,6) -> (6,9)` is CT), tied switch is ambiguous, last round unknown.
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
`fig01`-`fig05` and `reports/eda.md` containing 701 matches, 18,703 rounds, 10,858 study rows, 0 label disagreements,
the four status counts summing to 18,703, the train/test match counts with zero overlap; `git grep -n "2-5\|2.5%\|StratifiedShuffleSplit"` returns nothing.

**M2 `feat/grouped-model-selection`**: `src/model.py` CV part: folds, baselines in CV, ablation over G1..G6 x 3 models,
feature-set choice, leakage demo, `fig06`, `fig07`, CV sections of `reports/model.md`. The test indices are not used.
Done when: `python -m src.model` exits 0; `reports/model.md` lists per group and model mean ± SD over 5 folds, the
chosen group and best parameters, and the leakage table for both populations; a test asserts `folds` contain only
training rows; rerunning gives identical `reports/model.md` (`git diff --exit-code reports/`).

**M3 `feat/test-evaluation`**: refit frozen models, single test evaluation, bootstrap CIs and paired differences,
calibration, permutation importance, slices, `fig08`-`fig12`, test sections of `reports/model.md`.
Done when: `make all` exits 0 and writes 12 figures; `reports/model.md` holds a table of accuracy, macro-F1 (point
and 95 % CI) for 2 baselines + 3 models, paired differences vs the rule and between models, Brier scores, slice table;
second run is byte-identical; pytest passes.

**M4 `docs/final-report`**: write `docs/report.md` and the full `README.md`; measure runtime of `make all` (`time make all`)
and record it. Done when: every number in report and README occurs in `reports/eda.md` or `reports/model.md`
(check with a grep loop over the numbers); every figure is referenced; limitations section covers the nine items in section 10;
`git status` is clean on develop after the merge.

## 13. Risks and open questions (default decision in bold)

- Exact-count assertions fail on another copy of the CSV. **Keep them**: they pin the analysed file; the message names the expected value.
- Status (b)/(c) timing is ambiguous for rounds whose grid misses the window. **Report the exact/ambiguous cross-tab, do not re-classify.**
- 95 ambiguous labels at tied half switches. **Keep labels, report the count.**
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
