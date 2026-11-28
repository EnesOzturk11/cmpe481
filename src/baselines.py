import pandas as pd
import numpy as np

class DummyClassifierCT:
    """Baseline: always predict CT (majority class)."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return ['CT'] * len(X)

    def predict_proba(self, X):
        """Return probabilities: (1 - p_ct, p_ct) = (0, 1) for all rows."""
        return np.array([[0.0, 1.0]] * len(X))

class PlayerCountBaseline:
    """
    Baseline: predict side with more players alive.

    Rule:
    - If ct_players_alive > t_players_alive: predict CT
    - If t_players_alive > ct_players_alive: predict T
    - If tie: predict tie_prediction (CT or T, fixed in advance)

    Rationale: Player count is the strongest single predictor. This baseline shows
    what a simple rule can achieve without learning.
    """

    def __init__(self, tie_prediction: str = 'CT'):
        """
        Args:
            tie_prediction: Which side to predict when player counts are equal.
                           Must be 'CT' or 'T'. Default 'CT' (empirically slight CT bias).
        """
        assert tie_prediction in ['CT', 'T'], f"tie_prediction must be 'CT' or 'T', got {tie_prediction}"
        self.tie_prediction = tie_prediction

    def fit(self, X, y=None):
        """No fitting required for this rule-based baseline."""
        return self

    def predict(self, X):
        """Predict based on player count difference."""
        preds = []
        for idx, row in X.iterrows():
            ct_alive = row['ct_players_alive']
            t_alive = row['t_players_alive']

            if ct_alive > t_alive:
                preds.append('CT')
            elif t_alive > ct_alive:
                preds.append('T')
            else:
                preds.append(self.tie_prediction)

        return np.array(preds)

    def predict_proba(self, X):
        """
        Return probabilities.

        For rows where counts differ: confidence 1.0 / 0.0
        For ties: confidence 0.5 / 0.5 (or deterministic based on tie_prediction)
        """
        probs = []
        for idx, row in X.iterrows():
            ct_alive = row['ct_players_alive']
            t_alive = row['t_players_alive']

            if ct_alive > t_alive:
                probs.append([0.0, 1.0])  # 100% CT
            elif t_alive > ct_alive:
                probs.append([1.0, 0.0])  # 100% T
            else:
                # Tie: predict deterministically, but report as 0.5/0.5 (uncertain)
                if self.tie_prediction == 'CT':
                    probs.append([0.0, 1.0])
                else:
                    probs.append([1.0, 0.0])

        return np.array(probs)
