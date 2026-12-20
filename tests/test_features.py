import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src import core, features


def frame():
    """12 matches of 40 rounds; the label follows ct_a - t_a, column `noise` is unrelated."""
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"ct_a": rng.normal(size=480), "t_a": rng.normal(size=480), "noise": rng.normal(size=480)})
    return d.assign(a_diff=d.ct_a - d.t_a, match_id=np.repeat(np.arange(12), 40),
                    round_winner=np.where(d.ct_a - d.t_a > 0, "CT", "T"))


def test_removal_concepts_partition_g6():
    cols = [c for v in features.REMOVAL.values() for c in v]
    assert sorted(cols) == sorted(features.G6)


def test_permute_keeps_a_concept_aligned():
    X = pd.DataFrame({"a": np.arange(50), "b": np.arange(50) * 2, "c": np.arange(50)})
    P = features.permute(X, ["a", "b"], np.random.default_rng(0))
    assert (P.b == 2 * P.a).all() and (P.c == X.c).all() and not (P.a == X.a).all()
    assert (X.a == np.arange(50)).all()  # the input is not changed


def test_grouped_importance_finds_the_informative_concept():
    d = frame()
    cols = ["ct_a", "t_a", "a_diff", "noise"]
    imp = features.grouped_importance(core.make_pipeline(LogisticRegression(), cols), d, cols, core.cv_folds(d),
                                      {"a": ["ct_a", "t_a", "a_diff"], "noise": ["noise"]}, n_repeats=3)
    assert len(imp) == 5 * 2 * 3
    mean = imp.groupby("concept")["drop"].mean()
    assert mean["a"] > 0.3 and abs(mean["noise"]) < 0.05


def test_lr_effects_are_signed_toward_ct_and_fold_in_the_difference():
    d = frame()
    cols = ["ct_a", "t_a", "a_diff", "noise"]
    pipe = core.make_pipeline(LogisticRegression(), cols).fit(d[cols], d.round_winner)
    assert features.sides(d, cols) == [("ct_a", "t_a", "a_diff")]
    coef, eff = features.lr_effects(pipe, d, cols)
    e = eff.set_index("side").per_sd
    assert e["CT"] > 1 and e["T"] < -1  # more of the CT value favours CT, more of the T value favours T
    assert list(coef.column) == cols
