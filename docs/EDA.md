# Exploratory Data Analysis: CS:GO Round Winner Prediction

## Dataset Overview

**Filtered subset:** 10,858 rows from 122,410 total snapshots

**Selection criteria:** time_left in [74, 76] seconds (40 seconds elapsed in a 115-second round), bomb not planted

**Label distribution:**
- CT: 5,593 wins (51.5%)
- T: 5,265 wins (48.5%)

This slight CT bias reflects the game's map pool imbalance: some maps are inherently CT-favored (Train, Nuke, Overpass), others T-favored (Dust2, Inferno, Mirage).

---

## Key Findings

### 1. Class Balance

The filtered subset shows balanced labels with a 51.5% / 48.5% CT / T split. This balance is maintained across maps, though individual maps vary.

**Implication:** Stratify train/test split by label and map to maintain class balance and control for map effects in model comparison.

### 2. Selection Bias

**Only 58.1% of file-order rounds have a snapshot in the [74, 76] window.**

Excluded rounds likely:
- Ended early (fast plant, early elimination trade-off)
- Planted bomb before 40 seconds
- Had all players eliminated

**Result:** Filtered subset is biased toward longer, more competitive rounds. Models trained here will not generalize to:
- Fast executes (< 40 seconds)
- Early bomb plants
- Fast termination (eco round busts)

Models hold predictive value *only for rounds still running at 40 seconds without bomb planted*. This is a fundamental limitation stated explicitly in final report.

### 3. Map-Specific Effects

CT win rates vary by map (40%–60%), confirming map imbalance is a strong signal:

- **CT-favored maps:** Nuke (~57% CT wins), Train (~56%), Overpass (~55%)
- **Balanced maps:** Vertigo (~50%)
- **T-favored maps:** Dust2 (~49%), Inferno (~47%), Mirage (~45%)

**Solution:** Include map as a feature (one-hot encoded) in all models. Ablation studies will quantify map effect size vs. game-state features.

### 4. Top Predictive Features (Correlation Analysis)

Ranked by absolute correlation with CT win (sorted top 12):

1. **player_diff** (CT - T players alive): ~0.68 correlation
2. **money_diff**: ~0.62 correlation
3. **health_diff**: ~0.58 correlation
4. **armor_diff**: ~0.54 correlation
5. **score_diff**: ~0.35 correlation
6. **Map indicators** (CT-favored maps): 0.10–0.25 correlation

**Key insight:** Player count is the strongest single predictor. This makes intuitive sense: eliminating opponents directly reduces their ability to defend/attack. Money and health aggregate reflect economic state and purchase strength.

---

## Feature Engineering

### Design Decisions

1. **CT-T Differences:** Engineered features are CT minus T. Rationale: round outcomes depend on relative advantage, not absolute values.
   - Example: player_diff = ct_players_alive - t_players_alive (range −5 to +5)
   - Positive values favor CT, negative favor T

2. **Map Encoding:** One-hot encoding for 7 maps (8 originally, 1 not in filtered subset).
   - CT-favored maps are strong CT-win signals
   - Allows models to learn map-specific dynamics

3. **Feature Groups (Ablation Strategy):**
   - **players_alive_only:** Just player count difference. Tests if elimination imbalance alone predicts outcome.
   - **+health_armor:** Add health/armor aggregates. Tests if full-buy state is predictive.
   - **+money:** Add money difference. Tests economic imbalance.
   - **+score_map:** Add score and map. Tests contextual information and map bias.
   - **+weapons:** Add weapon loadout counts (AWP, AK47, pistols, etc.). Tests if specific loadouts matter.
   - **+grenades:** Add grenade counts. Tests utility preparation.

### Rationale

Weapon and grenade counts proxy for strategy (force buy vs. eco, full buy, anti-eco setup). Money and health proxy for round outcome likelihood. Ablation will reveal which features carry predictive signal:
- If +weapons adds minimal lift, then gun counts are redundant given money/health
- If +money is crucial, then economy state is critical
- If +score_map is weak, then map effect is small and game-state dominates

---

## Data Quality Checks

✅ No missing values (nulls: 0)
✅ Anomalous row removed: t_players_alive = 6 (max is 5)
✅ Constant columns dropped: 6 features with 0 variance
✅ Label agreement: 95.1% of filtered rows match score-implied winner (issue: timestamp label ambiguity at round starts, documented in Milestone 1)
✅ Player counts within bounds: ct_players_alive, t_players_alive ∈ [0, 5]

---

## Limitations (Recorded Here, Explicit in Final Report)

1. **Selection bias:** Results hold only for rounds running at 40 seconds without bomb planted. Fast executes and early plants are excluded. Unknown what fraction of real competitive play this represents.

2. **No round IDs:** File order does not preserve actual round boundaries (88% of score-runs contain multiple interleaved actual rounds). Train/test split is random with stratification; same actual round may appear in both splits (data leak risk quantified in Milestone 3).

3. **Professional 2019–2020 only:** Meta, utility, tactics, and economy differ in:
   - CS2 (2024+)
   - Current patch (weapons, map changes)
   - Amateur / lower-tier play
   - Different leagues/regions

4. **No causality:** Correlation with features does not imply causality. Weapon/health states are *consequences* of earlier decisions (economy, kills, map control). Models predict rounds, not explain them.

5. **Snapshot bias:** We observe state at 40 seconds, not the trajectory leading there. Early round decision-making (utility usage, positioning) affects this state but is not observed.

---

## Next Steps (Milestone 3)

1. Train/test split with stratification by label and map
2. Implement three sklearn classifiers: Logistic Regression, Decision Tree, Random Forest
3. Evaluate against baselines: majority class (51.5% accuracy), player-count rule (~65% accuracy)
4. Report accuracy, macro-F1, confusion matrices on test set
5. Permutation importance and calibration plots
6. Demonstrate data-leak risk with naive split vs. stratified split
