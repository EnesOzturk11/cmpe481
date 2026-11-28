from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

def build_logistic_regression():
    """
    Logistic Regression pipeline.

    Design:
    - StandardScaler: normalize feature magnitudes (money diff can be 0-80k, player diff -5 to +5)
    - LogisticRegression: l2 regularization (default), max_iter=1000
    - Hyperparameter grid for tuning: C in [0.01, 0.1, 1.0, 10.0]
    """
    return Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LogisticRegression(max_iter=1000, random_state=42, solver='lbfgs'))
    ])

def build_decision_tree():
    """
    Decision Tree pipeline.

    Design:
    - No scaler needed (tree is scale-invariant)
    - Decision Tree: max_depth limited to prevent overfitting on this small dataset
    - Hyperparameter grid for tuning: max_depth in [3, 5, 7, 10, 15]
    """
    return Pipeline([
        ('dt', DecisionTreeClassifier(random_state=42, min_samples_split=10, min_samples_leaf=5))
    ])

def build_random_forest():
    """
    Random Forest pipeline.

    Design:
    - No scaler needed
    - Random Forest: 100 trees, max_depth limited
    - Hyperparameter grid for tuning:
      - n_estimators in [50, 100, 200]
      - max_depth in [5, 10, 15, None]
    """
    return Pipeline([
        ('rf', RandomForestClassifier(n_estimators=100, random_state=42,
                                      max_depth=10, min_samples_split=10, min_samples_leaf=5))
    ])
