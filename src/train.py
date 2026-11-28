import pandas as pd
import numpy as np
import json
from src.data import load_raw_data, validate_and_filter
from src.features import FeatureEngineer
from src.split import get_train_test_split
from src.baselines import DummyClassifierCT, PlayerCountBaseline
from src.models import build_logistic_regression, build_decision_tree, build_random_forest
from src.eval import (evaluate_model, plot_confusion_matrices, plot_model_comparison,
                     plot_calibration, plot_leakage_demo, plot_feature_importance)

def main():
    """Train baselines and models, evaluate, generate figures."""

    # Load and prepare data
    print("Loading data...")
    df = validate_and_filter(load_raw_data())
    X = df.drop(columns=['round_winner'])
    y = df['round_winner']

    # Split BEFORE feature engineering (preserves stratification by map)
    print("Splitting data...")
    X_train, X_test, y_train, y_test = get_train_test_split(X, y, test_size=0.2, seed=42)

    # Feature engineering (apply AFTER split)
    print("Engineering features...")
    fe = FeatureEngineer()
    fe.fit(X_train)
    X_train_eng = fe.transform(X_train)
    X_test_eng = fe.transform(X_test)

    # Select only numeric columns for model training
    numeric_cols = X_train_eng.select_dtypes(include=['number']).columns
    X_train_eng = X_train_eng[numeric_cols]
    X_test_eng = X_test_eng[numeric_cols]

    # Encode y for models
    y_train_enc = (y_train == 'CT').astype(int)
    y_test_enc = (y_test == 'CT').astype(int)

    # Baselines
    print("Evaluating baselines...")
    baseline_results = []

    # Dummy (majority class)
    dummy = DummyClassifierCT()
    dummy_preds = dummy.predict(X_test_eng)
    dummy_preds_enc = (pd.Series(dummy_preds) == 'CT').astype(int).values
    baseline_results.append(evaluate_model(y_test_enc, dummy_preds_enc, model_name='Dummy (CT)'))

    # Player count rule
    player_rule = PlayerCountBaseline(tie_prediction='CT')
    player_preds = player_rule.predict(X_test_eng.loc[:, ['ct_players_alive', 't_players_alive']])
    player_preds_enc = (pd.Series(player_preds) == 'CT').astype(int).values
    baseline_results.append(evaluate_model(y_test_enc, player_preds_enc, model_name='Player Count Rule'))

    # Models
    print("Training models...")
    model_results = []

    models = [
        ('Logistic Regression', build_logistic_regression()),
        ('Decision Tree', build_decision_tree()),
        ('Random Forest', build_random_forest()),
    ]

    for name, model in models:
        print(f"  Training {name}...")
        model.fit(X_train_eng, y_train_enc)
        preds = model.predict(X_test_eng)
        proba = model.predict_proba(X_test_eng) if hasattr(model, 'predict_proba') else None

        result = evaluate_model(y_test_enc, preds, y_proba=proba, model=model,
                               X_test=X_test_eng, model_name=name)
        model_results.append(result)

    # Save metrics (clean up for JSON serialization)
    print("Saving metrics...")
    # Extract probabilities BEFORE removing them
    all_proba = []
    model_names = []
    rf_importances = None
    for result in model_results:
        if 'calibration_proba' in result:
            all_proba.append(result['calibration_proba'])
            model_names.append(result['model'])
        if result['model'] == 'Random Forest' and 'importances' in result:
            rf_importances = result['importances']

    # Remove non-JSON-serializable fields
    for result in baseline_results + model_results:
        result.pop('calibration_proba', None)
        result.pop('importances', None)

    all_results = {
        'baselines': baseline_results,
        'models': model_results,
        'test_set_size': int(len(y_test)),
        'train_set_size': int(len(y_train)),
    }

    with open('reports/metrics.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print("Saved reports/metrics.json")

    # Generate figures
    print("Generating figures...")
    plot_model_comparison(model_results, baseline_results)
    plot_confusion_matrices(baseline_results + model_results)

    # Calibration
    if all_proba:
        plot_calibration(y_test_enc, all_proba, model_names)

    # Data leak risk visualization
    plot_leakage_demo(len(y_train), len(y_test), potential_leak_pct=2.5)

    # Feature importance (use Random Forest as primary model for importance)
    if rf_importances:
        plot_feature_importance(rf_importances, numeric_cols.tolist(), model_name='Random Forest', top_n=15)

    # Print summary
    print("\n=== Evaluation Summary ===")
    for result in baseline_results + model_results:
        print(f"{result['model']:25} Acc={result['accuracy']:.4f} F1={result['f1_macro']:.4f}")

if __name__ == '__main__':
    main()
