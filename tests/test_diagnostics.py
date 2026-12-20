import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src import core, diagnostics


def frame():
    """12 matches of 20 rounds; the label follows the first column with noise."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(240, 3))
    return pd.DataFrame(X, columns=list("abc")).assign(
        match_id=np.repeat(np.arange(12), 20), round_winner=np.where(X[:, 0] + rng.normal(size=240) > 0, "CT", "T"))


def test_resample_draws_whole_matches():
    groups = np.repeat(["m1", "m2", "m3", "m4"], [3, 5, 2, 4])
    idx = diagnostics.resample_matches(groups, np.random.default_rng(1))
    drawn, counts = np.unique(groups[idx], return_counts=True)
    size = dict(zip(*np.unique(groups, return_counts=True)))
    assert all(c % size[m] == 0 for m, c in zip(drawn, counts))
    for m in drawn:  # every row of a drawn match appears equally often
        assert len(set(np.bincount(idx, minlength=len(groups))[groups == m])) == 1


def test_instability_of_stump_and_full_tree():
    d = frame()
    pipes = {"stump": core.make_pipeline(DecisionTreeClassifier(max_depth=1, random_state=0), list("abc")),
             "full": core.make_pipeline(DecisionTreeClassifier(random_state=0), list("abc"))}
    ins = diagnostics.instability(pipes, d, list("abc"), core.cv_folds(d), n_boot=5)
    assert len(ins) == 2 * 5 and ins.unstable.between(0, 1).all() and ins.acc.between(0, 1).all()
    mean = ins.groupby("model").unstable.mean()
    assert mean["full"] > mean["stump"]
