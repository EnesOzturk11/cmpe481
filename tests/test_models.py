import pandas as pd
import pytest
from src.models import build_logistic_regression, build_decision_tree, build_random_forest
from src.split import get_train_test_split
from src.data import validate_and_filter, load_raw_data
from src.features import FeatureEngineer

def test_model_pipelines_train_and_predict():
    """Verify models train and generate predictions."""
    df = validate_and_filter(load_raw_data())
    X = df.drop(columns=['round_winner'])
    y = df['round_winner']

    # Split on original X (needs map for stratification), then apply FE
    X_train, X_test, y_train, y_test = get_train_test_split(X, y, test_size=0.2, seed=42)
    fe = FeatureEngineer()
    fe.fit(X_train)
    X_train_fe = fe.transform(X_train)
    X_test_fe = fe.transform(X_test)
    numeric_cols = X_train_fe.select_dtypes(include=['number']).columns
    X_train = X_train_fe[numeric_cols]
    X_test = X_test_fe[numeric_cols]

    # Build and train models
    lr_model = build_logistic_regression()
    dt_model = build_decision_tree()
    rf_model = build_random_forest()

    for model in [lr_model, dt_model, rf_model]:
        # Encode target for model
        y_train_enc = (y_train == 'CT').astype(int)
        y_test_enc = (y_test == 'CT').astype(int)

        model.fit(X_train, y_train_enc)
        preds = model.predict(X_test)

        assert len(preds) == len(y_test), f"Prediction count mismatch"
        assert all(p in [0, 1] for p in preds), f"Predictions not binary"

        # Score should be reasonable (> random)
        accuracy = (preds == y_test_enc).sum() / len(y_test_enc)
        assert accuracy > 0.5, f"Model accuracy {accuracy} not better than random"
