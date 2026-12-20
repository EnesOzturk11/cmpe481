"""Shared data logic: loading, match/round reconstruction, validation, study filter,
features, grouped hold-out, cluster bootstrap and plot style."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
RAW = Path(__file__).resolve().parents[1] / "data/raw/csgo_round_snapshots.csv"

# Okabe-Ito colorblind-safe colors; sides keep their color in every figure.
# Every side-specific quantity is plotted as the CT win share, so only the CT color is drawn.
CT, GRAY = "#0072B2", "#7F7F7F"
MODEL_COLORS = {"LR": "#009E73", "DT": "#CC79A7", "RF": "#000000", "KNN": "#E69F00", "SVM": "#56B4E9",
                "MLP": "#D55E00", "majority": GRAY, "alive rule": GRAY}

WEAPONS = ("ak47 aug awp bizon cz75auto elite famas g3sg1 galilar glock m249 m4a1s m4a4 mac10 mag7 mp5sd "
           "mp7 mp9 negev nova p90 r8revolver sawedoff scar20 sg553 ssg08 ump45 xm1014 deagle fiveseven "
           "usps p250 p2000 tec9").split()
GRENADES = "hegrenade flashbang smokegrenade incendiarygrenade molotovgrenade decoygrenade".split()

# Cumulative feature groups: each entry lists the columns it adds to the previous ones.
GROUPS = {
    "G1 alive": ["ct_players_alive", "t_players_alive", "alive_diff"],
    "G2 +health/armor": ["ct_health", "t_health", "ct_armor", "t_armor", "health_diff", "armor_diff"],
    "G3 +helmets/kits": ["ct_helmets", "t_helmets", "ct_defuse_kits", "helmets_diff"],
    "G4 +weapons/grenades": [f"{s}_weapon_{w}" for w in WEAPONS for s in ("ct", "t")]
                            + [f"{s}_grenade_{g}" for g in GRENADES for s in ("ct", "t")],
    "G5 +money": ["ct_money", "t_money", "money_diff"],
    "G6 +score/map": ["ct_score", "t_score", "score_diff", "map"],
}


def group_cols(name):
    """All columns of a cumulative group, e.g. group_cols('G2 +health/armor')."""
    names = list(GROUPS)
    return [c for n in names[:names.index(name) + 1] for c in GROUPS[n]]


# Concept -> columns of the chosen group (G3, 13 columns) that are permuted together in the grouped permutation
# importance of src/features.py. Every column of group_cols("G3 +helmets/kits") must be in exactly one concept.
# One concept per quantity, with the same names as the removal experiment, so that the two analyses can be compared:
# a raw column and its difference column carry the same information and must be permuted together.
CONCEPTS = {
    "players alive": ["ct_players_alive", "t_players_alive", "alive_diff"],
    "health": ["ct_health", "t_health", "health_diff"],
    "armor": ["ct_armor", "t_armor", "armor_diff"],
    "helmets": ["ct_helmets", "t_helmets", "helmets_diff"],
    "defuse kits": ["ct_defuse_kits"],
}


def load(path=RAW):
    return pd.read_csv(path)


def add_ids(df):
    """match_id, round_id and position in round, from the full file in its original order."""
    tot = df.ct_score + df.t_score
    match_start = (df["map"] != df["map"].shift()) | (tot < tot.shift())
    round_start = match_start | (df.ct_score != df.ct_score.shift()) | (df.t_score != df.t_score.shift())
    rid = round_start.cumsum()
    return df.assign(match_id=match_start.cumsum(), round_id=rid, pos=df.groupby(rid).cumcount())


def implied_winner(r):
    """Winner implied by the next round's score, on a per-round table (match_id, ct, t) in file order.
    Sides swap only when the next total is 15 (half time) or 33, 39, 45, ... (overtime halves)."""
    nxt = r.groupby("match_id")[["ct", "t"]].shift(-1)
    ntot = nxt.ct + nxt.t
    switch = (ntot == 15) | ((ntot > 30) & ((ntot - 30) % 6 == 3))
    ct_won = np.where(switch, (nxt.ct == r.t) & (nxt.t == r.ct + 1), (nxt.ct == r.ct + 1) & (nxt.t == r.t))
    t_won = np.where(switch, (nxt.ct == r.t + 1) & (nxt.t == r.ct), (nxt.ct == r.ct) & (nxt.t == r.t + 1))
    out = np.select([nxt.ct.isna(), ct_won, t_won], ["unknown", "CT", "T"], default="unexplained")
    return pd.Series(out, index=r.index, name="implied")


def round_table(df):
    """One row per round: match, map, first score, label of the last row, implied winner."""
    r = df.groupby("round_id").agg(match_id=("match_id", "first"), map=("map", "first"),
                                   ct=("ct_score", "first"), t=("t_score", "first"),
                                   winner=("round_winner", "last"), rows=("pos", "size"))
    return r.assign(implied=implied_winner(r))


def study(df):
    """Study population: snapshot about 40 s into the round (75 s left), bomb not planted."""
    return df[(df.time_left >= 74) & (df.time_left <= 76) & ~df.bomb_planted]


def selection_status(df):
    """Per round, why it is or is not in the study (first row of each round ignored, its label is stale)."""
    d = df[df.pos > 0]
    s = pd.Series("c_ended", index=pd.Index(df.round_id.unique(), name="round_id"), name="status")
    s[s.index.isin(d.round_id[d.bomb_planted])] = "b_bomb"
    s[s.index.isin(d.round_id[~d.bomb_planted & (d.time_left < 74)])] = "a_timing"
    s[s.index.isin(study(d).round_id)] = "included"
    return s


def validate(df):
    """Assert every data rule on the full file (with ids); return the counts for the report."""
    v = {}
    num = df.select_dtypes("number").drop(columns=["match_id", "round_id", "pos"])
    assert df.shape == (122410, 100), df.shape
    assert df.isna().sum().sum() == 0
    assert df.bomb_planted.dtype == bool
    assert set(df.round_winner) == {"CT", "T"}
    v["maps"] = df["map"].nunique()
    assert v["maps"] == 8
    assert (num >= 0).all().all()
    assert (num.drop(columns="time_left") % 1 == 0).all().all()
    assert df.time_left.between(0, 175).all()

    sub = study(df)
    bad = df[(df.ct_players_alive > 5) | (df.t_players_alive > 5)]
    v["alive_over_5"] = len(bad)
    assert len(bad) == 1 and bad.index[0] not in sub.index
    for s in ("ct", "t"):
        alive = df[f"{s}_players_alive"]
        assert (df[f"{s}_health"] <= 100 * alive).all() and (df[f"{s}_armor"] <= 100 * alive).all()
        assert (df[f"{s}_helmets"] <= alive).all()
        guns = sub[[f"{s}_weapon_{w}" for w in WEAPONS]].sum(axis=1)
        assert (guns <= 2 * sub[f"{s}_players_alive"]).all()
    assert (df.ct_defuse_kits <= df.ct_players_alive).all()

    r = round_table(df)
    m = r.groupby("match_id").agg(n=("ct", "size"), ct0=("ct", "first"), t0=("t", "first"))
    v.update(matches=len(m), rounds=len(r), start_0_0=int(((m.ct0 == 0) & (m.t0 == 0)).sum()),
             rounds_per_match=(int(m.n.min()), int(m.n.median()), int(m.n.max())))
    assert (v["matches"], v["rounds"], v["start_0_0"]) == (701, 18703, 697), v

    same = df.round_id == df.round_id.shift()
    prev_planted = df.bomb_planted.shift(fill_value=False)
    v["unplant"] = int((same & ~df.bomb_planted & prev_planted).sum())
    up = same & (df.time_left > df.time_left.shift())
    plant = up & df.bomb_planted & ~prev_planted
    freeze = up & ~plant & (df.time_left >= 156) & (df.time_left.shift() >= 156)
    v.update(rise_plant=int(plant.sum()), rise_freeze=int(freeze.sum()), rise_unexplained=int((up & ~plant & ~freeze).sum()))
    assert v["unplant"] == 0 and v["rise_unexplained"] == 0, v

    # labels: rows after the first share one label; the first row carries the previous round's label
    later = df[df.pos > 0]
    v["rounds_one_label"] = float((later.groupby("round_id").round_winner.nunique() == 1).mean())
    assert v["rounds_one_label"] == 1.0
    known = r[r.implied != "unknown"]
    v.update(transitions=len(known), unexplained_steps=int((known.implied == "unexplained").sum()))
    ntot = r.groupby("match_id")[["ct", "t"]].shift(-1).sum(axis=1, min_count=2)
    v["swaps"] = int(((ntot == 15) | ((ntot > 30) & ((ntot - 30) % 6 == 3))).sum())
    assert v["unexplained_steps"] == 0, v
    last_later = later.groupby("round_id").round_winner.last()
    v["label_eq_implied"] = int((last_later.reindex(known.index) == known.implied).sum())
    assert v["label_eq_implied"] == v["transitions"], v
    first = df[df.pos == 0].set_index("round_id")
    prev = r.groupby("match_id").implied.shift(1)
    ok_prev = prev.isin(["CT", "T"])
    ok_own = r.implied.isin(["CT", "T"])
    v["first_row_prev"] = float((first.round_winner[ok_prev] == prev[ok_prev]).mean())
    v["first_row_own"] = float((first.round_winner[ok_own] == r.implied[ok_own]).mean())

    v["dup_full"] = int(df.drop(columns=["match_id", "round_id", "pos"]).duplicated().sum())
    raw = df.columns.drop(["match_id", "round_id", "pos"])
    dup = df[df.duplicated(raw, keep=False)]
    per_group = dup.groupby(list(raw)).round_id.nunique()
    v.update(dup_groups=len(per_group), dup_groups_multi_round=int((per_group > 1).sum()),
             dup_freeze=float((df.time_left[df.duplicated(raw)] > 115).mean()))
    v["dup_study"] = int(sub.drop(columns=["match_id", "round_id", "pos"]).duplicated().sum())
    assert v["dup_study"] == 0

    lab = sub.round_winner.value_counts()
    imp = r.implied.reindex(sub.round_id).to_numpy()
    v.update(study_rows=len(sub), study_ct=int(lab["CT"]), study_t=int(lab["T"]),
             study_rounds=sub.round_id.nunique(), study_matches=sub.match_id.nunique(),
             study_maps=sorted(sub["map"].unique()), study_pos0=int((sub.pos == 0).sum()),
             study_agree=int((sub.round_winner.to_numpy() == imp).sum()),
             study_unknown=int((imp == "unknown").sum()))
    v["study_disagree"] = v["study_rows"] - v["study_agree"] - v["study_unknown"]
    assert (v["study_rows"], v["study_ct"], v["study_t"], v["study_rounds"], v["study_matches"]) \
        == (10858, 5593, 5265, 10858, 613), v
    assert len(v["study_maps"]) == 7 and "de_cache" not in v["study_maps"] and v["study_pos0"] == 0
    assert not sub.bomb_planted.any() and v["study_disagree"] == 0
    return v


def add_diffs(df):
    """CT-minus-T differences, row-wise (no fitting, so no leakage)."""
    return df.assign(**{f"{k}_diff": df[f"ct_{c}"] - df[f"t_{c}"] for k, c in
                        [("alive", "players_alive"), ("health", "health"), ("armor", "armor"),
                         ("helmets", "helmets"), ("money", "money"), ("score", "score")]})


def make_pipeline(model, cols):
    """Map one-hot encoding (only if map is a feature), scaling for every model except the tree models
    (splits do not depend on the scale; distances and gradients do), then the model."""
    steps = []
    if "map" in cols:
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        steps.append(("enc", ColumnTransformer([("map", enc, ["map"])], remainder="passthrough")))
    if not isinstance(model, (DecisionTreeClassifier, RandomForestClassifier)):
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps + [("model", model)])


def holdout(sub):
    """About 80/20 split of the study rows by match_id, stratified on the label: (train_idx, test_idx)."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    return next(cv.split(sub, sub.round_winner, sub.match_id))


def cv_folds(train):
    """The 5 match-grouped, label-stratified folds of the training part (positions into `train`),
    computed once and shared by every model, feature group and baseline."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    return list(cv.split(train, train.round_winner, train.match_id))


def splits():
    """Validated full file with ids and differences, training part, test part, shared folds of the training part."""
    df = add_ids(load())
    validate(df)
    df = add_diffs(df)
    sub = study(df)
    tr, te = holdout(sub)
    train, test = sub.iloc[tr], sub.iloc[te]
    assert not set(train.match_id) & set(test.match_id)
    return df, train, test, cv_folds(train)


def fit_tie_rule(alive_diff, y):
    """Side predicted on equal players alive: majority among training ties, else the overall majority."""
    y = pd.Series(np.asarray(y))
    ties = y[np.asarray(alive_diff) == 0].value_counts()
    if len(ties) == 1 or (len(ties) == 2 and ties.iloc[0] > ties.iloc[1]):
        return ties.index[0]
    return y.value_counts().index[0]


def predict_rule(alive_diff, tie):
    """The side with more players alive wins; ties go to `tie`."""
    d = np.asarray(alive_diff)
    return np.where(d > 0, "CT", np.where(d < 0, "T", tie))


SLICES = ["<= -2", "-1", "0", "+1", ">= +2"]


def alive_slice(alive_diff):
    """Players-alive difference (CT minus T) in five slices; ties are the middle slice."""
    d = np.clip(np.asarray(alive_diff), -2, 2) + 2
    return pd.Categorical.from_codes(d.astype(int), SLICES)


def cluster_bootstrap(y, preds, groups, metric, n_boot=2000, seed=SEED):
    """Resample whole clusters (matches) with replacement; apply metric to every prediction set on the
    same resample, so differences between sets are paired. Returns {name: array of n_boot values}."""
    y = np.asarray(y)
    preds = {k: np.asarray(p) for k, p in preds.items()}
    codes = pd.factorize(np.asarray(groups))[0]
    order = np.argsort(codes, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    rng = np.random.default_rng(seed)
    out = {k: np.empty(n_boot) for k in preds}
    for b in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        for k, p in preds.items():
            out[k][b] = metric(y[idx], p[idx])
    return out


def ci(samples, level=95):
    a = (100 - level) / 2
    return np.percentile(samples, [a, 100 - a])


def style():
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
                         "font.size": 9, "axes.titlesize": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#E5E5E5",
                         "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.constrained_layout.use": True})
