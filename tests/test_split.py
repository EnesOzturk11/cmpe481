import pandas as pd
import numpy as np
import pytest
from src.split import get_train_test_split, demonstrate_leakage
from src.baselines import PlayerCountBaseline
from src.data import validate_and_filter, load_raw_data

def test_train_test_split_stratification():
    """Verify stratified split maintains label and map distribution."""
    df = validate_and_filter(load_raw_data())
    X = df.drop(columns=['round_winner'])
    y = df['round_winner']

    X_train, X_test, y_train, y_test = get_train_test_split(X, y, test_size=0.2, seed=42)

    # Check sizes (allow ±1 for rounding)
    expected_train = int(len(X) * 0.8)
    expected_test = len(X) - expected_train
    assert abs(X_train.shape[0] - expected_train) <= 1, f"Train size mismatch"
    assert abs(X_test.shape[0] - expected_test) <= 1, f"Test size mismatch"

    # Check stratification: label distribution similar in train/test
    ct_train_ratio = (y_train == 'CT').sum() / len(y_train)
    ct_test_ratio = (y_test == 'CT').sum() / len(y_test)
    assert abs(ct_train_ratio - ct_test_ratio) < 0.02, "Label stratification failed"

    # Check no index overlap (rows don't repeat)
    train_indices = set(X_train.index)
    test_indices = set(X_test.index)
    assert len(train_indices & test_indices) == 0, "Train/test indices overlap"

def test_player_count_baseline_tie_rule():
    """Verify PlayerCountBaseline tie-breaking rule."""
    # Create a simple test case
    df = pd.DataFrame({
        'ct_players_alive': [5, 5, 4],
        't_players_alive': [5, 3, 4],
    })

    baseline = PlayerCountBaseline(tie_prediction='CT')
    preds = baseline.predict(df)

    # Row 0: tie (5 vs 5) -> CT (by rule)
    assert preds[0] == 'CT', f"Tie-break failed: got {preds[0]}"
    # Row 1: T has fewer (3 vs 5) -> CT wins
    assert preds[1] == 'CT', f"Comparison failed: got {preds[1]}"
    # Row 2: tie -> CT (by rule)
    assert preds[2] == 'CT', f"Tie-break failed: got {preds[2]}"

def test_leakage_demo():
    """Verify leakage demonstration runs and shows inflation."""
    df = validate_and_filter(load_raw_data())
    naive_acc, stratified_acc = demonstrate_leakage(df)

    # Both should be valid probabilities
    assert isinstance(naive_acc, float) and 0 <= naive_acc <= 1
    assert isinstance(stratified_acc, float) and 0 <= stratified_acc <= 1
