import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

def get_train_test_split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, seed: int = 42):
    """
    Stratified 80/20 train/test split.

    Strategy: Stratify by both label (round_winner) and map to maintain class balance
    and control for map effects.

    Args:
        X: Feature matrix (should include 'map' column for stratification)
        y: Target series (round_winner)
        test_size: Fraction of data for test (default 0.2)
        seed: Random seed

    Returns:
        (X_train, X_test, y_train, y_test)
    """
    # Create stratification groups: label + map
    strat_groups = y.astype(str) + '_' + X['map'].astype(str)

    # StratifiedShuffleSplit respects groups as much as possible
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)

    for train_idx, test_idx in sss.split(X, strat_groups):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    return X_train, X_test, y_train, y_test

def demonstrate_leakage(df: pd.DataFrame, seed: int = 42):
    """
    Demonstrate data-leak risk: compare naive random split vs. stratified split.

    Train a simple Random Forest on both splits and report accuracy.
    Naive split should show higher accuracy due to data leak (same actual round in train/test).

    Args:
        df: Filtered DataFrame
        seed: Random seed

    Returns:
        (naive_rf_accuracy, stratified_rf_accuracy)
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from src.features import FeatureEngineer

    # Prepare data (use ORIGINAL X before engineering for split)
    X = df.drop(columns=['round_winner'])
    y = df['round_winner']

    fe = FeatureEngineer()
    fe.fit(X)

    # Encode y
    y_encoded = (y == 'CT').astype(int)

    # Naive split (no stratification, no grouping)
    X_train_naive_idx, X_test_naive_idx, y_train_naive, y_test_naive = train_test_split(
        X, y_encoded, test_size=0.2, random_state=seed, stratify=None
    )
    X_train_naive = fe.transform(X_train_naive_idx)
    X_test_naive = fe.transform(X_test_naive_idx)
    # Select only numeric columns for model training
    numeric_cols = X_train_naive.select_dtypes(include=['number']).columns
    X_train_naive = X_train_naive[numeric_cols]
    X_test_naive = X_test_naive[numeric_cols]

    rf_naive = RandomForestClassifier(n_estimators=10, max_depth=10, random_state=seed)
    rf_naive.fit(X_train_naive, y_train_naive)
    naive_acc = rf_naive.score(X_test_naive, y_test_naive)

    # Stratified split (by label and map, using ORIGINAL X)
    X_train_strat, X_test_strat, y_train_strat, y_test_strat = get_train_test_split(
        X, y, test_size=0.2, seed=seed
    )
    # Apply feature engineering AFTER split
    X_train_strat_eng = fe.transform(X_train_strat)
    X_test_strat_eng = fe.transform(X_test_strat)
    # Select only numeric columns for model training
    numeric_cols = X_train_strat_eng.select_dtypes(include=['number']).columns
    X_train_strat_eng = X_train_strat_eng[numeric_cols]
    X_test_strat_eng = X_test_strat_eng[numeric_cols]
    # Encode for RF
    y_train_strat_enc = (y_train_strat == 'CT').astype(int)
    y_test_strat_enc = (y_test_strat == 'CT').astype(int)

    rf_strat = RandomForestClassifier(n_estimators=10, max_depth=10, random_state=seed)
    rf_strat.fit(X_train_strat_eng, y_train_strat_enc)
    stratified_acc = rf_strat.score(X_test_strat_eng, y_test_strat_enc)

    print(f"\n=== Leakage Demonstration ===")
    print(f"Naive random split (no stratification): {naive_acc:.4f}")
    print(f"Stratified split (by label+map): {stratified_acc:.4f}")
    print(f"Difference: {naive_acc - stratified_acc:.4f} (naive higher = leak present)")

    return naive_acc, stratified_acc
