import pandas as pd
import numpy as np


class FeatureEngineer:
    """
    Feature engineering: CT-T differences, map encoding, feature groups for ablation.

    Design:
    - CT-T differences capture relative advantage
    - Map one-hot encoding for map-specific effects
    - Feature groups cumulative for ablation studies
    """

    def __init__(self):
        self.feature_groups = None
        self.map_categories = None

    def fit(self, X: pd.DataFrame):
        """
        Define feature groups from X.

        Args:
            X: Filtered raw DataFrame (must include 'map' and other required columns)
        """
        # Identify all maps
        self.map_categories = sorted(X['map'].unique())

        # Define feature groups (raw column names for reference)
        exclude_cols = {'round_winner', 'time_left', 'map'}
        numeric_cols = [c for c in X.columns
                       if X[c].dtype in ['int64', 'float64'] and c not in exclude_cols]

        # Player count
        players_cols = ['ct_players_alive', 't_players_alive']

        # Health/armor aggregates
        health_armor_cols = ['ct_health', 't_health', 'ct_armor', 't_armor',
                             'ct_helmets', 't_helmets', 'ct_defuse_kits']

        # Money
        money_cols = ['ct_money', 't_money']

        # Score
        score_cols = ['ct_score', 't_score']

        # Weapons/grenades
        weapon_cols = [c for c in numeric_cols if c.startswith(('ct_weapon_', 't_weapon_'))]
        grenade_cols = [c for c in numeric_cols if c.startswith(('ct_grenade_', 't_grenade_'))]

        self.feature_groups = {
            'raw': {
                'players': players_cols,
                'health_armor': health_armor_cols,
                'money': money_cols,
                'score': score_cols,
                'weapons': weapon_cols,
                'grenades': grenade_cols,
            }
        }

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer features: CT-T differences, map one-hot.

        Returns:
            DataFrame with engineered features.
        """
        X_copy = X.copy()
        X_eng = pd.DataFrame(index=X.index)

        # Difference features (CT - T)
        X_eng['player_diff'] = X_copy['ct_players_alive'] - X_copy['t_players_alive']
        X_eng['health_diff'] = X_copy['ct_health'] - X_copy['t_health']
        X_eng['armor_diff'] = X_copy['ct_armor'] - X_copy['t_armor']
        X_eng['helmets_diff'] = X_copy['ct_helmets'] - X_copy['t_helmets']
        X_eng['money_diff'] = X_copy['ct_money'] - X_copy['t_money']
        X_eng['score_diff'] = X_copy['ct_score'] - X_copy['t_score']
        X_eng['ct_defuse_kits'] = X_copy['ct_defuse_kits']

        # Weapon and grenade counts (keep raw; counts indicate loadout)
        for col in self.feature_groups['raw']['weapons'] + self.feature_groups['raw']['grenades']:
            X_eng[col] = X_copy[col]

        # Map one-hot encoding
        for map_name in self.map_categories:
            X_eng[f'map_{map_name}'] = (X_copy['map'] == map_name).astype(int)

        # Preserve map and player columns for stratification/baseline
        X_eng['map'] = X_copy['map']
        X_eng['ct_players_alive'] = X_copy['ct_players_alive']
        X_eng['t_players_alive'] = X_copy['t_players_alive']

        return X_eng

    def get_feature_groups(self) -> dict:
        """
        Return engineered feature groups for ablation studies.

        Groups are cumulative: each adds to the previous.
        """
        map_features = [f'map_{m}' for m in self.map_categories]

        return {
            'players_alive_only': ['player_diff'],
            'health_armor': ['player_diff', 'health_diff', 'armor_diff', 'helmets_diff'],
            'money': ['player_diff', 'health_diff', 'armor_diff', 'helmets_diff', 'money_diff'],
            'score_map': ['player_diff', 'health_diff', 'armor_diff', 'helmets_diff',
                         'money_diff', 'score_diff', 'ct_defuse_kits'] + map_features,
            'weapons': ['player_diff', 'health_diff', 'armor_diff', 'helmets_diff',
                       'money_diff', 'score_diff', 'ct_defuse_kits'] + map_features
                       + self.feature_groups['raw']['weapons'],
            'grenades': ['player_diff', 'health_diff', 'armor_diff', 'helmets_diff',
                        'money_diff', 'score_diff', 'ct_defuse_kits'] + map_features
                        + self.feature_groups['raw']['weapons']
                        + self.feature_groups['raw']['grenades'],
        }
