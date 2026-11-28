import pandas as pd
import numpy as np
import pytest
from src.features import FeatureEngineer
from src.data import load_raw_data, validate_and_filter


def test_feature_groups_complete():
    """Verify all feature groups are defined and non-empty."""
    df = validate_and_filter(load_raw_data())
    fe = FeatureEngineer()
    fe.fit(df)

    groups = fe.get_feature_groups()
    assert 'players_alive_only' in groups
    assert 'health_armor' in groups
    assert 'money' in groups
    assert 'score_map' in groups
    assert 'weapons' in groups
    assert 'grenades' in groups

    # Each group non-empty
    for group_name, features in groups.items():
        assert len(features) > 0, f"{group_name} is empty"
        # Features are strings
        assert all(isinstance(f, str) for f in features)


def test_engineered_features_shape():
    """Verify engineered features have correct shape."""
    df = validate_and_filter(load_raw_data())
    fe = FeatureEngineer()
    fe.fit(df)
    X_eng = fe.transform(df)

    # Should have many features: differences + map one-hot + weapons + grenades
    assert X_eng.shape[0] == df.shape[0]
    assert X_eng.shape[1] > 20  # At least 20 features expected


def test_no_nans_in_engineered():
    """Verify no NaN values in engineered features."""
    df = validate_and_filter(load_raw_data())
    fe = FeatureEngineer()
    fe.fit(df)
    X_eng = fe.transform(df)
    assert X_eng.isnull().sum().sum() == 0, "NaN in engineered features"


def test_map_encoding_complete():
    """Verify map one-hot encoding includes all maps."""
    df = validate_and_filter(load_raw_data())
    unique_maps = df['map'].nunique()

    fe = FeatureEngineer()
    fe.fit(df)
    X_eng = fe.transform(df)

    # Should have map_<name> columns for each map
    map_cols = [col for col in X_eng.columns if col.startswith('map_')]
    assert len(map_cols) == unique_maps, f"Expected {unique_maps} map columns, got {len(map_cols)}"
