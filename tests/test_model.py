import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score

from src import model


def test_pairs_and_bonferroni_follow_the_registry():
    n = len(model.MODELS)
    assert len(model.PAIRS) == n * (n - 1) // 2
    assert model.BONF == 100 - 5 / (n + len(model.PAIRS))
    assert model.BONF_BRIER == 100 - 5 / len(model.PAIRS)


def test_class_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.choice(["CT", "T"], 200), rng.choice(["CT", "T"], 200)
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=["CT", "T"])
    m = model.class_metrics(y, p)
    assert np.allclose([m["CT precision"], m["T precision"]], pr)
    assert np.allclose([m["CT recall"], m["T recall"]], rc)
    assert np.allclose([m["CT F1"], m["T F1"]], f1)
    assert np.isclose(model.macro_f1(y, p), f1_score(y, p, average="macro"))


def test_class_metrics_single_class_prediction():
    y = np.array(["CT", "T", "CT"])
    m = model.class_metrics(y, np.array(["CT"] * 3))
    assert m["T precision"] == 0 and m["T recall"] == 0 and m["T F1"] == 0


def test_roc_auc_matches_sklearn_with_tied_probabilities():
    rng = np.random.default_rng(0)
    y = rng.choice([0.0, 1.0], 300)
    for p in (rng.uniform(size=300), rng.uniform(size=300).round(1)):  # a tree gives only a few distinct values
        assert np.isclose(model.roc_auc(y, p), roc_auc_score(y, p))
