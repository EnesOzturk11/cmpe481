# Predicting the CS:GO Round Winner 40 Seconds In

CMPE 481 "Data Analysis and Visualization", term project report.

Every number in this report is copied from the generated files [`reports/eda.md`](../reports/eda.md) and
[`reports/model.md`](../reports/model.md), which `src/eda.py` and `src/model.py` write from the raw CSV.
The only exceptions are fixed constants of the game clock (115 s round; freeze time shown as 155 s plus the freeze
clock, capped at 175 s), the years of the source data and the measured runtime in the last section.

## Summary

From the game-state snapshot taken about 40 s into a professional CS:GO round (74-76 s left on the clock, bomb not
planted), a random forest on players alive, health, armor, helmets and defuse kits predicts the round winner on
unseen matches with accuracy **0.734 [0.716, 0.752]**. The rule "the side with more players alive wins" (ties go to
T, the side learned from training data) reaches **0.675 [0.654, 0.694]**, and always predicting the majority class
reaches 0.516 [0.491, 0.541]. The pre-declared primary comparison, random forest minus the players-alive rule, is
**+0.060, 95% CI [+0.038, +0.082]**. The gain is concentrated in rounds where both sides have the same number
of players alive (slice accuracy 0.627 vs 0.510; a descriptive slice comparison without a paired interval). Logistic regression is indistinguishable from the random forest in
accuracy and Brier score; the decision tree's probabilities are worse than both. All intervals are 95% match-level
cluster-bootstrap intervals on the test part (2,000 resamples). The results hold only for rounds that are still
running without a planted bomb about 40 s in, and they describe predictive association, not causal effects.

## 1. Question and scope

- **Question.** How well can the winner (CT or T) of a professional CS:GO round be predicted from the snapshot taken
  about 40 s into the round, and does a model beat the simple players-alive rule?
- **Population.** Snapshots with `74 <= time_left <= 76` and `bomb_planted == False`. A normal round lasts 115 s, so
  75 s left means 40 s elapsed. When the bomb is planted, `time_left` shows the bomb timer, so planted rows are
  excluded rather than reinterpreted. Values above 115 s are freeze time, so elapsed time is never computed over
  all rows.
- **Data.** Kaggle "CS:GO Round Winner Classification": professional matches from 2019-2020.
- **Models.** Logistic regression (LR), decision tree (DT) and random forest (RF), compared with two baselines: the
  majority class and the players-alive rule.

## 2. Data and validation

The file has 122,410 rows and 97 columns. Each row is a momentary snapshot of one round, not a round and not a match.
Column meanings used throughout:

- `ct_money`, `t_money`: the team's bank at the snapshot, not equipment value or money spent. A low bank can mean
  the money has already been spent on better weapons.
- `*_weapon_*`, `*_grenade_*`: per-team counts. `ct_health`, `ct_armor` (and the T columns): team totals, so dead
  players contribute 0.
- `ct_score`, `t_score`: the score at the snapshot, not the final score.
- `round_winner`: the target, never an input.

No missing cells does not mean valid data, so `core.validate` asserts every rule below and stops otherwise
(full table in `reports/eda.md`):

| check | result |
| --- | --- |
| null cells | 0 |
| negative numeric cells; non-integer cells outside `time_left` | 0; 0 |
| rows with players alive > 5 | 1 (freeze time, outside the subset) |
| health or armor > 100 x alive; helmets or kits > alive | 0 |
| bomb goes planted -> not planted inside a round | 0 |
| `time_left` rises inside a round | 2,073 at a bomb plant, 2,761 in capped freeze time, 0 unexplained |
| exact duplicate rows, full file / study subset | 4,962 / 0 |
| columns constant in the study subset | 11 (6 of them constant in the full file) |

Almost all full-file duplicates are freeze-time rows (99.98% have `time_left` > 115); 206 of the 1,942 groups of
identical rows recur across different rounds. They are kept. The constant
columns are harmless to the pipelines (no variance filter is used) and are listed in `reports/eda.md`.

## 3. Reconstructing matches and rounds

The dataset has no match or round identifier, but the file order keeps them. On the full file, in original order and
before any filtering:

- a **new match** starts where `map` changes or `ct_score + t_score` drops: **701** matches, 697 of them start at 0-0,
  rounds per match min 8, median 26, max 66;
- a **new round** starts at a match start or where either score changes: **18,703** rounds.

Evidence that these ids are right:

- Inside a round the bomb never goes from planted to not planted, and `time_left` rises only at a bomb plant or in
  capped freeze time (section 2).
- **Side switch.** At half time and at each overtime half the two scores swap. With a strict switch rule (a switch
  only when the next total score is 15, or 33, 39, ... in overtime) every one of the 18,002 within-match round
  transitions is explained by exactly one round win (795 of them at a side switch); unexplained score steps: **0**.
- **Labels.** In every non-last round the last label equals the winner implied by the next round's score (18,002 of
  18,002). In the study subset the label agrees with the score-implied winner in 10,441 rounds, disagrees in 0 and
  is unknown in 417 (last round of a match). Labels are kept unchanged.
- **Stale first row.** The first row of a round carries the label of the previous round in 100.0% of checkable rounds
  and its own round's label in only 63.8%. Any full-file analysis therefore drops the first row of each round. The
  study subset contains no such row.

## 4. Study population and selection effect

The filter keeps **10,858** rows (CT 5,593 / T 5,265), exactly one per round, from 613 matches and 7 maps
(`de_cache` does not occur in the window; the full file has 8 maps).

![Snapshot timing](../reports/figures/fig01_snapshot_timing.png)

*Figure 1.* Snapshots come every 20 s with a phase that differs between rounds. Most rounds have one snapshot at
just under 75 s left, inside the window; rounds on another phase have none in it.

The subset does not represent all rounds. Every round gets exactly one status:

| status | rounds | share of rounds | CT win share [95% CI] |
| --- | --- | --- | --- |
| included (snapshot in 74-76 s, no bomb) | 10,858 | 58.1% | 0.515 [0.504, 0.526] |
| (a) no snapshot fell in the window | 4,748 | 25.4% | 0.521 [0.503, 0.540] |
| (b) bomb planted before the window | 1,445 | 7.7% | 0.246 [0.223, 0.269] |
| (c) round ended before the window | 1,652 | 8.8% | 0.715 [0.691, 0.738] |

![Selection effect](../reports/figures/fig02_selection.png)

*Figure 2.* Rounds missed only because of the snapshot phase (a) look like the included ones, consistent with this part of the
exclusion being unrelated to the game state. Rounds with an early plant (b) lean T and rounds already over (c) lean CT;
they are missing by design. The status is exact where the round's 20-s grid point lies inside the window (750 of
1,445 (b) rounds and 1,005 of 1,652 (c) rounds); otherwise a plant or round end between two snapshots may fall just
after 74 s.

## 5. Exploratory analysis

The grouped hold-out (section 6) was drawn first; figures 3-5 use the 8,678 training rows only.

![Map balance](../reports/figures/fig03_map_balance.png)

*Figure 3.* The target is close to balanced (CT share 0.515 in the training part). Per-map shares differ, with wide
intervals because each map covers only part of the matches.

![Players alive](../reports/figures/fig04_alive_diff.png)

*Figure 4.* The CT win share rises steeply with the CT-minus-T difference in players alive. Players alive are tied in
48.7% of subset rows, and those rounds sit near 50%. On non-tied training rows the players-alive rule is right in
81.5% (4,450 rows). Ties are therefore where a model can improve on the rule. The bins -4 and +4 contain a single
outcome, so their percentile bootstrap interval has zero width; that reflects small bins, not certainty.

![Money and score](../reports/figures/fig05_money_score.png)

*Figure 5.* Bank money difference and score difference show weaker associations than players alive. Money is the
bank, not equipment value, so a low bank can mean the team has already bought weapons.

## 6. Method

- **Hold-out.** First split of `StratifiedGroupKFold(5, shuffle=True, random_state=42)` on `match_id`, stratified on
  the label: train 8,678 rows / 493 matches / CT share 0.515; test 2,180 rows / 120 matches / CT share 0.516.
  Matches on both sides: 0 (asserted).
- **Cross-validation.** Five `StratifiedGroupKFold` folds on `match_id` inside the training part, computed once and
  shared by every baseline, model and feature group. No match is in both the fit and the validation part of a fold.
- **Pipelines.** All preprocessing is inside one scikit-learn `Pipeline` per model: one-hot encoding of `map` (only
  when `map` is an input) and `StandardScaler` (LR only). CT-minus-T differences (`alive_diff`, `health_diff`,
  `armor_diff`, `helmets_diff`, `money_diff`, `score_diff`) are computed row by row and need no fitting.
- **Baselines.** Majority class (`DummyClassifier`). Players-alive rule: more players alive wins; a tie goes to the
  majority winner among the tied training rows, declared before any test use. The tie side was T in all 5 folds and
  on the whole training part.
- **Grids.** LR: `C`; DT: `max_depth`, `min_samples_leaf`; RF (300 trees): `max_features`, `min_samples_leaf` (values
  in `docs/plan.md` section 7). Selection metric: accuracy, with macro-F1 reported beside it.
- **Feature groups.** Cumulative: G1 players alive; G2 + health and armor; G3 + helmets and defuse kits; G4 + weapons
  and grenades; G5 + money; G6 + score and map. Every model is searched on every group with the same folds.
- **Choice rule (fixed in advance).** Take the best (model, group) pair by mean CV accuracy and choose the smallest
  group on that model's curve within one standard error. The final best model is the one with the highest CV
  accuracy on that group. Then refit LR, DT and RF once on the whole training part and evaluate them, with both
  baselines, once on the test part.

![Ablation](../reports/figures/fig06_ablation.png)

*Figure 6.* Grouped-CV accuracy (mean ± SD over 5 folds) per cumulative feature group. On G1 the models only equal
the rule (LR 0.665 ± 0.008, rule 0.665 ± 0.008). Health and armor add most, helmets and kits add a little more, and
weapons, money, score and map add nothing visible.

| group | DT | LR | RF |
| --- | --- | --- | --- |
| G1 alive | 0.663 ± 0.006 | 0.665 ± 0.008 | 0.662 ± 0.005 |
| G2 +health/armor | 0.717 ± 0.008 | 0.720 ± 0.010 | 0.720 ± 0.008 |
| G3 +helmets/kits | 0.722 ± 0.004 | 0.732 ± 0.008 | 0.732 ± 0.009 |
| G4 +weapons/grenades | 0.719 ± 0.009 | 0.733 ± 0.008 | 0.731 ± 0.009 |
| G5 +money | 0.717 ± 0.004 | 0.733 ± 0.009 | 0.732 ± 0.007 |
| G6 +score/map | 0.714 ± 0.007 | 0.733 ± 0.010 | 0.733 ± 0.007 |

The best pair is LR on G6 (0.733 ± 0.010). The one-standard-error bar 0.733 - 0.010/sqrt(5) = 0.729 selects
**G3 +helmets/kits (13 columns)** for every model. Best parameters on G3: LR C=0.1; DT max_depth=5,
min_samples_leaf=50; RF max_features=sqrt, min_samples_leaf=20. The final best model is **RF** (CV accuracy RF 0.7322,
LR 0.7317, DT 0.7224); the RF-LR gap is far inside one fold SD, so this choice is a formality. The reference baseline
is the **alive rule** (CV accuracy 0.665 ± 0.008 vs majority 0.515 ± 0.001). All of this was fixed before the test
part was used.

## 7. Leakage demonstration

A demonstration on training matches only, not part of model selection: three 5-fold schemes (random rows,
match-grouped, contiguous blocks of matches in file order) on two populations.

| population | rows | rounds | model | random rows | match-grouped | contiguous blocks |
| --- | --- | --- | --- | --- | --- | --- |
| study subset | 8,678 | 8,678 | LR | 0.730 ± 0.006 | 0.731 ± 0.010 | 0.730 ± 0.003 |
| study subset | 8,678 | 8,678 | RF | 0.731 ± 0.010 | 0.730 ± 0.009 | 0.729 ± 0.006 |
| all snapshots | 73,472 | 13,046 | LR | 0.722 ± 0.002 | 0.717 ± 0.004 | 0.715 ± 0.004 |
| all snapshots | 73,472 | 13,046 | RF | 0.836 ± 0.003 | 0.717 ± 0.002 | 0.717 ± 0.004 |

![Leakage](../reports/figures/fig07_leakage.png)

*Figure 7.* On the study subset (one row per round) random-row CV gives the same accuracy as match-grouped CV: the
gap is null there, and that is the finding. On all snapshots (first row of each round and the anomalous row dropped;
inputs G6 + `time_left` + `bomb_planted`) a round contributes several rows with the same label, and random-row CV lets
the random forest recognise rounds it has already seen: 0.836 vs 0.717. Grouping by match keeps the estimate honest
when rows repeat. The contiguous-block scheme, which also keeps neighbouring maps of one series together, gives about
the same values as match grouping.

## 8. Results on the test part

The test part (2,180 rounds, 120 matches, CT share 0.516) was used once. Intervals: 95% match-level cluster bootstrap,
2,000 resamples, all predictors scored on the same resamples, so differences are paired.

| predictor | accuracy [95% CI] | macro-F1 [95% CI] | Brier [95% CI] |
| --- | --- | --- | --- |
| majority | 0.516 [0.491, 0.541] | 0.340 [0.329, 0.351] | - |
| alive rule | 0.675 [0.654, 0.694] | 0.662 [0.641, 0.682] | - |
| LR | 0.736 [0.718, 0.754] | 0.735 [0.717, 0.753] | 0.168 [0.161, 0.176] |
| DT | 0.722 [0.703, 0.740] | 0.719 [0.699, 0.736] | 0.174 [0.167, 0.181] |
| RF | 0.734 [0.716, 0.752] | 0.734 [0.715, 0.751] | 0.167 [0.161, 0.174] |

The test accuracies agree with the CV estimates (rule 0.665, LR 0.732, DT 0.722, RF 0.732), so nothing suggests
overfitting to the folds.

![Test comparison](../reports/figures/fig08_test_comparison.png)

*Figure 8.* Left: test scores with 95% CIs. Right: paired accuracy differences against the alive rule (thick bar 95%,
thin bar Bonferroni-width 99.17%).

| comparison | accuracy difference | 95% CI | Bonferroni-width 99.17% CI |
| --- | --- | --- | --- |
| LR - alive rule | +0.061 | [+0.041, +0.083] | [+0.034, +0.088] |
| DT - alive rule | +0.047 | [+0.025, +0.071] | [+0.016, +0.077] |
| **RF - alive rule (primary)** | **+0.060** | **[+0.038, +0.082]** | [+0.030, +0.088] |
| LR - DT | +0.014 | [+0.001, +0.028] | [-0.004, +0.034] |
| LR - RF | +0.002 | [-0.010, +0.014] | [-0.013, +0.019] |
| DT - RF | -0.012 | [-0.027, +0.003] | [-0.033, +0.008] |

Reading: all three models beat the rule, also at Bonferroni width. LR and RF are indistinguishable. LR - DT excludes
0 at 95% but not at Bonferroni width, so no accuracy difference between LR and DT is claimed.

![Confusion matrices](../reports/figures/fig09_confusion.png)

*Figure 9.* Because ties go to T, the rule calls 598 of 1,124 CT wins for T, while it misses only 111 of 1,056 T
wins. The models spread their errors more evenly (RF: 265 CT wins and 314 T wins mispredicted).

![Calibration](../reports/figures/fig10_calibration.png)

*Figure 10.* Reliability curves (10 quantile bins). Paired Brier differences with Bonferroni-width 98.33% intervals
for the 3 model pairs: LR - RF +0.0009 [-0.0022, +0.0042], so LR and RF are indistinguishable; LR - DT -0.0059
[-0.0105, -0.0017] and DT - RF +0.0068 [+0.0029, +0.0108], so the tree's probabilities are worse than both, also at
Bonferroni width. No recalibration was done.

![Permutation importance](../reports/figures/fig11_importance.png)

*Figure 11.* Drop in RF test accuracy when one input is permuted (10 repeats): `armor_diff` 0.0182 ± 0.0044,
`ct_defuse_kits` 0.0116 ± 0.0035, `health_diff` 0.0111 ± 0.0052; `t_players_alive` 0.0000 ± 0.0009. This is
predictive association inside this model, not the effect of the game state on the outcome. Health and armor totals
are 0 for dead players, so they also carry the players-alive information, and correlated raw and difference columns
share credit; a low rank for the players-alive columns does not mean that players alive do not matter.

![Slices](../reports/figures/fig12_slices.png)

*Figure 12.* Test accuracy by players-alive difference (secondary analysis; no claim rests on a single slice
interval):

| slice | n | alive rule | RF |
| --- | --- | --- | --- |
| <= -2 | 165 | 0.976 [0.950, 0.994] | 0.976 [0.950, 0.994] |
| -1 | 318 | 0.764 [0.722, 0.808] | 0.764 [0.723, 0.805] |
| 0 (tie) | 1,060 | 0.510 [0.476, 0.544] | 0.627 [0.600, 0.655] |
| +1 | 406 | 0.764 [0.715, 0.807] | 0.781 [0.735, 0.823] |
| >= +2 | 231 | 0.935 [0.903, 0.964] | 0.931 [0.898, 0.962] |

Where one side has more players alive the model mostly agrees with the rule. The improvement comes from tied rounds,
where the rule can only guess one side and the model uses health, armor, helmets and kits.

## 9. Limitations

- **Selection effect.** Only 58.1% of rounds have a qualifying snapshot. Rounds with an early bomb plant (T-leaning)
  and rounds already over (CT-leaning) are missing by design, so the results hold only for rounds still undecided and
  without a planted bomb about 40 s in.
- **No causal claims.** All results are predictive associations. The project does not measure the effect of the first
  kill or of any other event; permutation importance is not an effect size.
- **Scope of the data.** Professional CS:GO from 2019-2020 only; no generalisation to CS2, the current meta or amateur
  play.
- **Reconstruction assumes file order.** Matches and rounds are rebuilt from the row order (a map change or a score
  drop starts a match). All checks pass (0 unexplained score steps), but two consecutive matches on the same map
  would be merged if the total score did not drop between them.
- **Team identity unknown.** Two maps of the same series (same teams) are different `match_id` values and can land on
  both sides of the split. The contiguous-block CV, which keeps neighbouring maps together, gives about the same
  accuracy as match grouping, so the effect looks small, but it is not ruled out.
- **Money is bank, not equipment value.** A low bank can mean money already spent on weapons. The money group did not
  improve CV accuracy and is not in the chosen feature set.
- **Snapshot resolution.** Snapshots come every 20 s, so for 695 (b) and 645 (c) rounds a plant or round end between
  two snapshots is not located exactly: some of these rounds may still have been running unplanted inside the window
  and would then belong to (a).
- **Unadjusted intervals.** All intervals are per comparison and descriptive, not adjusted for the number of
  comparisons. Only the primary comparison (RF - alive rule) was pre-declared; Bonferroni-width intervals are given
  for the 6 paired accuracy differences and the 3 paired Brier differences, and no claim rests on a single secondary
  95% interval (model pairs, slices, ablation curves).
- **Small test part.** With 120 test matches, differences as small as LR - RF (+0.002 [-0.010, +0.014])
  cannot be resolved.
- **Best-of-grid CV scores** are slightly optimistic, equally for every model and group; the test part, used once,
  gives the final estimate.

## 10. Reproduction

```bash
make install   # python3 -m venv .venv; pip install -r requirements.txt (direct dependencies pinned)
make all       # src.eda then src.model: reports/eda.md, reports/model.md, reports/figures/fig01-fig12
make test      # pytest; the test that needs the raw CSV skips when it is absent
```

The raw CSV goes to `data/raw/csgo_round_snapshots.csv`. All seeds are fixed (42), and two runs give byte-identical
reports and figures. Measured runtime of `make all` on the development laptop: 140 s wall time (`time make all`: real 140.22 s), almost all of it in `src.model`.
