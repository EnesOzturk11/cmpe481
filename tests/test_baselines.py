import pandas as pd
import pytest
from src.baselines import DummyClassifierCT, PlayerCountBaseline
from src.data import validate_and_filter, load_raw_data

def test_dummy_majority_class():
    """DummyClassifier always predicts CT (majority class)."""
    df = validate_and_filter(load_raw_data())
    X = df.drop(columns=['round_winner'])
    y = df['round_winner']

    dummy = DummyClassifierCT()
    dummy.fit(X, y)
    preds = dummy.predict(X)

    # All predictions should be CT
    assert all(p == 'CT' for p in preds), "Not all predictions are CT"

    # Accuracy should be ~51.5%
    accuracy = (preds == y).sum() / len(y)
    assert 0.50 < accuracy < 0.53, f"Accuracy {accuracy} not in [0.50, 0.53]"

def test_player_count_baseline_on_filtered():
    """PlayerCountBaseline achieves reasonable accuracy on filtered subset."""
    df = validate_and_filter(load_raw_data())
    X = df.drop(columns=['round_winner'])
    y = df['round_winner']

    baseline = PlayerCountBaseline(tie_prediction='CT')
    preds = baseline.predict(X)

    # Overall accuracy
    accuracy = (preds == y).sum() / len(y)
    print(f"PlayerCountBaseline accuracy: {accuracy:.4f}")
    # Should be better than majority class (~51.5%)
    assert accuracy > 0.60, f"Player count baseline accuracy {accuracy} too low"
