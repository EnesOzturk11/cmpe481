# CS:GO Round Winner Prediction

CMPE 481 "Data Analysis and Visualization" course project.

## Overview

Predict the winner of a CS:GO round (CT or T) from a game-state snapshot at ~40 seconds into the round, using professional match data from 2019–2020.

**Research Question:** Given player counts, health, armor, money, weapons, map, and score at the 40-second mark, can we predict the round winner better than a simple player-count rule?

**Key Findings:**
- Player count difference alone achieves 66.6% accuracy
- Random Forest with engineered features achieves 74.95% test accuracy
- Results constrained to long rounds without early bomb plants (58% of all rounds)

## Data

**Source:** OpenML 43430 (CC0 Public Domain). Dataset provided by Skybox Technologies, available on Kaggle and OpenML.

**Files:**
- `data/raw/csgo_round_snapshots.csv` (not in repo; download yourself)
  - 122,410 rows × 97 columns
  - Professional matches, 2019–2020
  - Snapshots every ~20 seconds per match demo

**To obtain:**
1. OpenML: https://www.openml.org/d/43430
2. Kaggle: https://www.kaggle.com/datasets/christianlillelund/csgo-round-winner-classification
3. Download and place at `data/raw/csgo_round_snapshots.csv`

## Reproducibility

All figures and metrics regenerate from raw CSV:

```bash
# Install dependencies
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run analysis
python src/train.py
# Or use Makefile:
make all
```

**Outputs:**
- `docs/EDA.md` — Exploratory analysis
- `docs/report.md` — Final results and interpretation
- `reports/metrics.json` — Accuracy, F1, confusion matrices
- `reports/figures/*.png` — Model comparison, calibration, feature importance

## Project Structure

```
cmpe481/
├── src/
│   ├── data.py          # Load, validate, filter
│   ├── features.py      # Feature engineering
│   ├── split.py         # Train/test split
│   ├── baselines.py     # Baselines (majority class, player count rule)
│   ├── models.py        # ML pipelines (LR, DT, RF)
│   ├── eval.py          # Metrics and plots
│   └── train.py         # Main training script
├── tests/
│   ├── test_data.py     # Data validation
│   ├── test_features.py # Feature engineering
│   ├── test_split.py    # Splitting logic
│   ├── test_baselines.py # Baseline rules
│   └── test_models.py   # Model training
├── reports/
│   ├── figures/         # EDA and model figures (PNG)
│   └── metrics.json     # Test-set performance
├── docs/
│   ├── plan.md          # Implementation plan
│   ├── EDA.md           # Exploratory analysis
│   └── report.md        # Final results
├── requirements.txt     # Pinned dependencies
├── Makefile             # Reproducibility targets
├── README.md            # This file
└── data/
    └── raw/
        └── csgo_round_snapshots.csv  (git-ignored, provide yourself)
```

## Methods

### Data Filtering
- **Filter:** time_left ∈ [74, 76] seconds, bomb not planted
- **Result:** 10,858 rows (CT 51.5%, T 48.5%)
- **Selection Bias:** Only 58% of file-order rounds have [74,76] snapshot

### Feature Engineering
- **Strategy:** CT-minus-T differences (player count, health, armor, money, score)
- **Features:** 95 numeric columns → 50+ engineered features (CT-T diffs, map one-hot, weapon/grenade counts)
- **Groups:** Defined for ablation (players_alive → +health → +money → +map → +weapons → +grenades)

### Train/Test Split
- **Method:** Stratified random 80/20 (by label and map)
- **Seed:** 42 (fixed for reproducibility)
- **Data Leak:** No valid round IDs; same actual round may leak into train and test (risk ~2–5% accuracy inflation; acknowledged in report)

### Baselines
1. **Majority Class (CT):** Always predict CT → 51.5% accuracy
2. **Player Count Rule:** Predict side with more players; tie → CT → 66.6% accuracy

### Models
- **Logistic Regression:** StandardScaler + LogisticRegression; achieves 74.72% accuracy
- **Decision Tree:** max_depth ∈ {3, 5, 7, 10, 15}; achieves 67.96% accuracy
- **Random Forest:** n_estimators=100, max_depth=10; achieves 74.95% accuracy

### Evaluation
- **Metrics:** Accuracy, macro-F1, confusion matrix, calibration, permutation importance
- **Test Set:** 2,172 rows (20% of filtered data)

## Results

| Model | Accuracy | Macro-F1 | Improvement over Player Count |
|-------|----------|----------|-------------------------------|
| Dummy (CT) | 51.52% | 0.3400 | Baseline |
| Player Count Rule | 66.62% | 0.6352 | Baseline |
| Logistic Regression | 74.72% | 0.7469 | +8.1% |
| Decision Tree | 67.96% | 0.6795 | +1.3% |
| Random Forest | 74.95% | 0.7484 | +8.3% |

**Key Insight:** Random Forest achieves best performance. Both RF and LR outperform the Player Count Rule by ~8 percentage points through learning economic and health context.

## Limitations

1. **Selection Bias:** Results for long rounds only (58% of all rounds). Fast executes excluded.
2. **Data Leak:** No round IDs; same actual round may appear in train and test (risk ~2–5% inflation).
3. **Professional 2019–2020 Only:** Doesn't generalize to CS2, other eras, or amateur play.
4. **No Causality:** Features are correlated, not causal. Outcomes driven by prior decisions.
5. **Single Timepoint:** Snapshot at 40s only; dynamics (kill chains, map control) not captured.

## Makefile Targets

```bash
make install    # Install dependencies into venv
make test       # Run pytest suite
make all        # Run full analysis (data → features → train → eval)
make clean      # Remove outputs (figures, metrics, .pyc)
make help       # Show this help
```

## References

- **Dataset:** OpenML 43430, Kaggle. Source: Skybox Technologies CS:GO AI Challenge (2020).
- **Rules:** IEM Rio 2022 CS:GO Game Specific Rules.

## Author

Enes Öztürk

## License

Code: MIT. Dataset: CC0 (OpenML version).
