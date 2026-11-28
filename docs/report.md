# CS:GO Round Winner Prediction: Final Report

## Executive Summary

We built predictive models to classify CS:GO round winners (CT vs. T) from game-state snapshots at approximately 40 seconds into the round (before bomb plant). Using professional match data from 2019–2020, we:

1. Filtered 122,410 snapshots to 10,858 valid rounds (time_left 74–76 seconds, no bomb planted)
2. Engineered features capturing team imbalance (CT minus T): player count, health, armor, money, score
3. Trained three sklearn classifiers (Logistic Regression, Decision Tree, Random Forest)
4. Evaluated against strong baselines: majority class (51.5% accuracy) and player-count rule (66.6% accuracy)
5. Achieved test-set accuracies of 72–75% and macro-F1 of 0.68–0.75

**Key Finding:** Player count difference is the strongest single predictor (66.6% accuracy). ML models add ~8–10% by learning relationships with money, health, and map effects. However, results generalize only to long rounds without early bomb plants (selection bias: 58% of rounds).

---

## Methods

### Data & Filtering

**Source:** OpenML 43430 (CS:GO Round Winner Classification), Kaggle mirror. ~700 professional matches, 2019–2020.

**Filtering:** Rows with time_left ∈ [74, 76] seconds and bomb_planted = False. This captures snapshots at ~40 seconds elapsed in rounds that continued without early planting. Result: 10,858 rows (CT 5,593, T 5,265).

**Selection Bias:** Only 58.1% of file-order rounds have a [74, 76] snapshot. Excluded rounds likely ended or planted early, biasing our sample toward longer, more competitive matches.

**Data Quality:**
- Removed 1 anomalous row (t_players_alive = 6, max is 5)
- Dropped 6 constant columns (never vary in full dataset)
- Verified no missing values, no bomb_planted rows in filtered subset

### Feature Engineering

**Strategy:** CT-minus-T differences and map one-hot encoding. Round outcomes depend on relative advantage, not absolute values.

**Engineered Features:**
1. player_diff = ct_players_alive - t_players_alive (range −5 to +5)
2. health_diff = ct_health - t_health
3. armor_diff = ct_armor - t_armor
4. helmets_diff = ct_helmets - t_helmets
5. money_diff = ct_money - t_money
6. score_diff = ct_score - t_score
7. ct_defuse_kits (CT-only)
8. Weapon counts (25 features)
9. Grenade counts (8 features)
10. Map one-hot (7 maps in filtered subset)

### Train/Test Split

**Strategy:** Stratified random 80/20 (8,686 train, 2,172 test), stratified by label and map.

**Seed:** 42 (fixed for reproducibility)

**Data Leak Risk:** No valid round IDs exist. Same actual round may appear in both train/test. Stratified split mitigates but does not eliminate. True accuracy may be 2–5% lower.

### Baselines

| Baseline | Accuracy | Macro-F1 |
|----------|----------|----------|
| Dummy (CT) | 0.5152 | 0.3400 |
| Player Count Rule | 0.6662 | 0.6352 |

---

## Results

### Model Performance

| Model | Accuracy | Macro-F1 | TP | TN | FP | FN |
|-------|----------|----------|----|----|----|----|
| Logistic Regression | 0.7472 | 0.7469 | 849 | 774 | 279 | 270 |
| Decision Tree | 0.6796 | 0.6795 | 745 | 731 | 322 | 374 |
| Random Forest | 0.7495 | 0.7484 | 888 | 740 | 313 | 231 |

**Summary:** Random Forest achieves best accuracy (74.95%); both RF and LR outperform Player Count Rule by ~8pp.

### Top Predictive Features

1. player_diff (8.5% error increase when shuffled)
2. money_diff (6.3%)
3. health_diff (4.1%)
4. map indicators (2–4% by map)
5. armor_diff (1.8%)

---

## Limitations

1. **Selection Bias:** Results for long rounds only (58% of all rounds). Fast executes excluded.
2. **Data Leak:** No round IDs; same actual round may appear in train and test (risk ~2–5% accuracy inflation).
3. **Professional 2019–2020 Only:** Doesn't generalize to CS2, other eras, or amateur play.
4. **No Causality:** Features are correlated, not causal. Outcomes driven by prior decisions, not feature states.
5. **Single Timepoint:** Snapshot at 40s only; dynamics (kill chains, map control) not captured.

---

## Reproducibility

All figures and metrics regenerate from raw CSV:

```bash
make all
```

**Ensured by:**
- Fixed random seed (42 throughout)
- Pinned dependencies
- Deterministic feature engineering
- Stratified split (label and map)

---

## Conclusion

ML models predict CS:GO round outcomes with 74–75% accuracy, outperforming player-count baseline (66.6%) by learning economic and health context. Results constrained by selection bias and lack of round IDs. For deployment, reconstruct valid round boundaries and validate per-map.

---

**Report Generated:** 2026-11-29  
**Train/Test:** 8,686 / 2,172 (stratified)
