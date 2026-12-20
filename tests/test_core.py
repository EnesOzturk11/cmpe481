import numpy as np
import pandas as pd
import pytest

from src import core


def frame(rows):
    cols = ["map", "ct_score", "t_score", "time_left", "bomb_planted"]
    return pd.DataFrame(rows, columns=cols)


def test_add_ids_on_file_order():
    df = frame([
        ("de_a", 0, 0, 175.0, False), ("de_a", 0, 0, 95.0, False),
        ("de_a", 1, 0, 175.0, False),                                # ct_score change -> new round
        ("de_a", 1, 1, 175.0, False),                                # t_score change -> new round
        ("de_a", 0, 0, 175.0, False),                                # score drop -> new match
        ("de_b", 0, 0, 175.0, False), ("de_b", 0, 0, 75.0, False),   # map change -> new match
    ])
    out = core.add_ids(df)
    assert out.match_id.tolist() == [1, 1, 1, 1, 2, 3, 3]
    assert out.round_id.tolist() == [1, 1, 2, 3, 4, 5, 5]
    assert out.pos.tolist() == [0, 1, 0, 0, 0, 0, 1]
    # ids belong to the full file: filtering afterwards keeps them
    assert core.study(out).round_id.tolist() == [5]


def test_implied_winner_strict_switch_rule():
    # (ct, t) -> next (ct, t) inside one match, then the last round of the match
    pairs = [((3, 2), (4, 2), "CT"), ((3, 2), (3, 3), "T"),
             ((8, 6), (6, 9), "CT"), ((7, 7), (7, 8), "CT"), ((7, 7), (8, 7), "T"),
             ((16, 16), (16, 17), "CT"), ((15, 15), (16, 15), "CT")]
    rows, want = [], []
    for m, (a, b, w) in enumerate(pairs):
        rows += [(m, *a), (m, *b)]
        want += [w, "unknown"]
    r = pd.DataFrame(rows, columns=["match_id", "ct", "t"])
    assert core.implied_winner(r).tolist() == want
    odd = pd.DataFrame([(0, 3, 2), (0, 5, 2)], columns=["match_id", "ct", "t"])
    assert core.implied_winner(odd).tolist() == ["unexplained", "unknown"]


def test_study_window_and_bomb():
    df = frame([("m", 0, 0, t, b) for t, b in
                [(74.0, False), (76.0, False), (73.99, False), (76.01, False), (75.0, True)]])
    assert core.study(df).time_left.tolist() == [74.0, 76.0]


def test_holdout_is_grouped():
    rng = np.random.default_rng(0)
    sub = pd.DataFrame({"match_id": np.repeat(np.arange(100), 10),
                        "round_winner": rng.choice(["CT", "T"], 1000)})
    tr, te = core.holdout(sub)
    assert not set(sub.match_id.iloc[tr]) & set(sub.match_id.iloc[te])
    assert 0.15 <= len(te) / len(sub) <= 0.25


def test_cv_folds_use_training_rows_only():
    rng = np.random.default_rng(1)
    sub = pd.DataFrame({"match_id": np.repeat(np.arange(100), 10),
                        "round_winner": rng.choice(["CT", "T"], 1000)}, index=np.arange(1000) * 3)
    tr, te = core.holdout(sub)
    train = sub.iloc[tr]
    folds = core.cv_folds(train)
    assert len(folds) == 5
    seen = []
    for fit, val in folds:
        rows = set(train.index[fit]) | set(train.index[val])
        assert rows <= set(sub.index[tr]) and not rows & set(sub.index[te])
        assert not set(train.match_id.iloc[fit]) & set(train.match_id.iloc[val])
        seen += list(val)
    assert sorted(seen) == list(range(len(train)))


def test_tie_rule_learned_from_training():
    diff = np.array([1, -2, 0, 0, 0])
    tie = core.fit_tie_rule(diff, np.array(["CT", "T", "T", "T", "CT"]))
    assert tie == "T"
    assert core.predict_rule(np.array([3, -1, 0]), tie).tolist() == ["CT", "T", "T"]
    # exact tie among ties -> overall training majority
    assert core.fit_tie_rule(np.array([1, 2, 0, 0]), np.array(["CT", "CT", "CT", "T"])) == "CT"
    # tie majority (T) differs from the overall majority (CT): the tie majority wins
    assert core.fit_tie_rule(np.array([1, 1, 1, 0, 0, 0]), np.array(["CT", "CT", "CT", "T", "T", "CT"])) == "T"


def test_cluster_bootstrap():
    y = np.array([1, 1, 0, 0, 1, 0])
    g = np.array([0, 0, 1, 1, 2, 2])
    preds = {"a": np.array([1, 1, 0, 0, 0, 0]), "b": np.array([1, 0, 0, 1, 1, 1])}
    acc = lambda y, p: (y == p).mean()
    s1 = core.cluster_bootstrap(y, preds, g, acc, n_boot=200)
    s2 = core.cluster_bootstrap(y, preds, g, acc, n_boot=200)
    assert np.array_equal(s1["a"], s2["a"])
    # every cluster scores 0.5 for "b", so any resample does too
    assert np.ptp(s1["b"]) == 0
    # paired: "a" is never worse than "b" on the same resample (per cluster: a 1, 1, 0.5; b 0.5, 0.5, 0.5)
    assert (s1["a"] - s1["b"]).min() >= 0 and s1["a"].std() > 0


def test_selection_status():
    rows = [  # map, ct, t, time_left, planted, winner; round 1 opens with a stale first row
        ("m", 0, 0, 175, False), ("m", 0, 0, 94.97, False), ("m", 0, 0, 74.97, False),  # included
        ("m", 1, 0, 175, False), ("m", 1, 0, 96.03, False), ("m", 1, 0, 56.03, False),  # (a) timing skip
        ("m", 2, 0, 175, False), ("m", 2, 0, 95.0, False), ("m", 2, 0, 30.0, True),     # (b) bomb
        ("m", 3, 0, 175, False), ("m", 3, 0, 95.0, False),                              # (c) ended
        ("m", 4, 0, 75.0, False), ("m", 4, 0, 30.0, True),  # stale first row in the window is ignored -> (b)
    ]
    df = core.add_ids(frame(rows))
    assert core.selection_status(df).tolist() == ["included", "a_timing", "b_bomb", "c_ended", "b_bomb"]


@pytest.mark.skipif(not core.RAW.exists(), reason="raw CSV not present")
def test_raw_file():
    df = core.add_ids(core.load())
    v = core.validate(df)
    assert (v["matches"], v["rounds"], v["study_rows"]) == (701, 18703, 10858)


def test_pipeline_scales_all_but_trees():
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    assert "scale" in core.make_pipeline(KNeighborsClassifier(), ["a"]).named_steps
    assert "scale" not in core.make_pipeline(DecisionTreeClassifier(), ["a"]).named_steps


def test_concepts_partition_the_chosen_group():
    cols = [c for v in core.CONCEPTS.values() for c in v]
    assert not cols or sorted(cols) == sorted(core.group_cols("G3 +helmets/kits"))


def test_alive_slices():
    s = core.alive_slice(np.array([-4, -2, -1, 0, 1, 2, 5]))
    assert s.astype(str).tolist() == ["<= -2", "<= -2", "-1", "0", "+1", ">= +2", ">= +2"]
    assert list(s.categories) == ["<= -2", "-1", "0", "+1", ">= +2"]
