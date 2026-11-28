import pandas as pd
import numpy as np

# Fixed random seed for reproducibility
RANDOM_SEED = 42


def load_raw_data(filepath: str = "data/raw/csgo_round_snapshots.csv") -> pd.DataFrame:
    """
    Load raw CS:GO snapshot CSV.

    Returns:
        DataFrame with 122410 rows × 97 columns. All dtypes as-read from CSV.
    """
    df = pd.read_csv(filepath)
    return df


def validate_and_filter(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate schema, drop constant columns and anomalous rows, apply study filter.

    Study filter: (time_left >= 74) & (time_left <= 76) & (~bomb_planted)

    Dropped columns:
    - 6 constant columns (never vary): ct_weapon_bizon, ct_weapon_g3sg1,
      t_weapon_m249, ct_weapon_negev, ct_weapon_r8revolver, ct_weapon_sawedoff
    - bomb_planted (redundant after filter; all False)
    - Anomalous row: index 58271 (t_players_alive=6, t_health=600)

    Returns:
        Filtered and cleaned DataFrame (10858 rows × 90 columns).
        Contains: 89 numeric features, map (categorical), round_winner (target).
    """
    # Keep original for filtering
    df_orig = df.copy()

    # Identify constant columns (variance = 0)
    constant_cols = [col for col in df.columns
                     if df[col].dtype in ['int64', 'float64'] and df[col].var() == 0]

    # Drop constants and bomb_planted
    df_clean = df.drop(columns=constant_cols + ['bomb_planted'], errors='ignore')

    # Remove anomalous row: t_players_alive = 6 (max is 5)
    df_clean = df_clean[df_orig['t_players_alive'] <= 5]
    df_orig = df_orig[df_orig['t_players_alive'] <= 5]

    # Apply study filter: time_left in [74, 76], bombs not planted
    bomb_planted = df_orig['bomb_planted']
    df_clean = df_clean[(df_orig['time_left'] >= 74) &
                        (df_orig['time_left'] <= 76) &
                        (~bomb_planted)]

    # Reset index for clean numbering
    df_clean = df_clean.reset_index(drop=True)

    return df_clean


def get_feature_names(df: pd.DataFrame) -> dict:
    """
    Identify feature groups for ablation study.

    Returns:
        Dictionary with keys:
        - 'target': 'round_winner'
        - 'feature_groups': dict of {group_name: [feature_list]}
        - 'excluded': features excluded from modeling
    """
    # Groups for ablation: add iteratively to study signal
    feature_groups = {
        'players_alive_only': [
            'ct_players_alive', 't_players_alive'
        ],
        'health_armor': [
            'ct_health', 't_health', 'ct_armor', 't_armor', 'ct_helmets', 't_helmets'
        ],
        'money': [
            'ct_money', 't_money'
        ],
        'score_map': [
            'ct_score', 't_score', 'map'  # map will be one-hot encoded
        ],
        'weapons': [
            col for col in df.columns if col.startswith(('ct_weapon_', 't_weapon_'))
        ],
        'grenades': [
            col for col in df.columns if col.startswith(('ct_grenade_', 't_grenade_'))
        ],
    }

    return {
        'target': 'round_winner',
        'feature_groups': feature_groups,
        'excluded': ['round_winner', 'time_left'],  # time_left is used for filtering, not modeling
    }


def write_filtered_data(output_path: str = "data/processed/filtered.csv"):
    """Write filtered dataset for downstream use."""
    df = validate_and_filter(load_raw_data())
    df.to_csv(output_path, index=False)
    print(f"Written {output_path}: {df.shape}")
