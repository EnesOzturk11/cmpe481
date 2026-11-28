import pandas as pd
import pytest
from src.data import load_raw_data, validate_and_filter, get_feature_names


def test_filtered_subset_shape_and_labels():
    """Verify filtered subset has correct shape, labels, and no bomb-planted rows."""
    df = load_raw_data()
    assert df.shape == (122410, 97), f"Expected (122410, 97), got {df.shape}"
    assert df['bomb_planted'].dtype == bool, "bomb_planted must be boolean"
    assert set(df['bomb_planted'].unique()) == {True, False}, "Only True/False allowed"

    filtered = validate_and_filter(df)
    assert filtered.shape[0] == 10858, f"Expected 10858 rows, got {filtered.shape[0]}"
    assert filtered.shape[1] == 90, f"Expected 90 columns (97-6 constant-1 bomb_planted), got {filtered.shape[1]}"

    # No bomb_planted rows in filtered subset
    assert 'bomb_planted' not in filtered.columns, "bomb_planted dropped from filtered"

    # Label distribution ~51/49 CT/T
    ct_count = (filtered['round_winner'] == 'CT').sum()
    t_count = (filtered['round_winner'] == 'T').sum()
    assert ct_count == 5593, f"Expected CT=5593, got {ct_count}"
    assert t_count == 5265, f"Expected T=5265, got {t_count}"

    # time_left in [74, 76]
    assert filtered['time_left'].min() >= 74, f"Min time_left {filtered['time_left'].min()} < 74"
    assert filtered['time_left'].max() <= 76, f"Max time_left {filtered['time_left'].max()} > 76"


def test_player_counts_valid():
    """Verify ct_players_alive and t_players_alive are in [0, 5]."""
    filtered = validate_and_filter(load_raw_data())
    assert filtered['ct_players_alive'].min() >= 0
    assert filtered['ct_players_alive'].max() <= 5
    assert filtered['t_players_alive'].min() >= 0
    assert filtered['t_players_alive'].max() <= 5


def test_no_missing_values():
    """Verify no NaN or nulls in filtered subset."""
    filtered = validate_and_filter(load_raw_data())
    assert filtered.isnull().sum().sum() == 0, "NaN values found"


def test_feature_groups():
    """Verify feature grouping for ablation study."""
    df = load_raw_data()
    groups = get_feature_names(df)
    assert 'players_alive_only' in groups['feature_groups']
    assert isinstance(groups['feature_groups'], dict), "Feature groups should be a dict"
