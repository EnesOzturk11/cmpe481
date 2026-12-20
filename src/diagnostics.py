"""Overfitting and model complexity, training part only: fit-part against validation accuracy, validation curves,
cost-complexity pruning, the frozen tree, instability of a tree against a forest, and a learning curve.
Run: python -m src.diagnostics  -> reports/diagnostics.md, reports/figures/fig15..fig19, reports/tables/*.csv.
Reads reports/tables/chosen.csv and cv_grid.csv (written by python -m src.model); never reads test rows."""
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import cross_validate
from sklearn.tree import plot_tree

from src import core, model
from src.eda import FIG, ROOT, TAB, caption, md, save_table

REPORT = ROOT / "reports/diagnostics.md"
FULL = {"max_depth": None, "min_samples_leaf": 1}  # a tree grown until every leaf is pure
CURVES = [  # curve label, model, parameter, values, parameters fixed instead of the chosen ones
    ("gini", "DT", "max_depth", [*range(1, 16), None], {"min_samples_leaf": 1, "criterion": "gini"}),
    ("entropy", "DT", "max_depth", [*range(1, 16), None], {"min_samples_leaf": 1, "criterion": "entropy"}),
    ("KNN", "KNN", "n_neighbors", [1, 3, 5, 15, 31, 61, 101, 201], {}),
    ("SVM", "SVM", "C", [0.01, 0.1, 1, 10, 100], {}),
    ("RF", "RF", "max_features", [1, 2, 3, 4, 6, 9, 13], {}),
]
MORE = [  # the tree and forest parameters that the grids of src/model.py do not vary or vary little (fig24)
    ("DT", "DT", "min_samples_leaf", [1, 5, 10, 20, 50, 100, 200], {}),
    ("RF", "RF", "n_estimators", [25, 50, 100, 300, 500], {}),
    ("RF", "RF", "max_depth", [2, 4, 6, 8, 12, None], {}),
    ("RF", "RF", "min_samples_leaf", [1, 5, 20, 50, 100], {}),
]
FRACTIONS = [0.1, 0.2, 0.4, 0.7, 1.0]


def pm(m, s):
    return f"{m:.3f} ± {s:.3f}"


def curve(name, param, values, train, folds, on, **fixed):
    """Mean fit-part accuracy and mean and SD of validation accuracy of one model along one parameter."""
    cols = core.group_cols(on.group[name])
    rows = []
    for v in values:
        r = cross_validate(model.build(name, on, **{param: v}, **fixed), train[cols], train.round_winner, cv=folds,
                           return_train_score=True, n_jobs=None if name == "RF" else -1)
        rows.append({"value": v, "train_acc": r["train_score"].mean(), "cv_acc": r["test_score"].mean(),
                     "cv_sd": r["test_score"].std()})
    return pd.DataFrame(rows)


def validation_curves(train, folds, on, spec):
    """Every curve of `spec` (CURVES or MORE) in one long table; an unlimited depth is written as 'unlimited'."""
    out = [curve(name, param, values, train, folds, on, **fixed)
           .assign(curve=label, model=name, param=param, value=["unlimited" if v is None else str(v) for v in values])
           for label, name, param, values, fixed in spec]
    return pd.concat(out, ignore_index=True)[["curve", "model", "param", "value", "train_acc", "cv_acc", "cv_sd"]]


def pruning(train, folds, on):
    """Cost-complexity pruning of the fully grown tree: about 25 values of ccp_alpha from the pruning path of the
    training part, spaced so that the trees shrink geometrically; accuracy from the shared folds, leaves from the
    tree fitted on the whole training part."""
    cols = core.group_cols(on.group["DT"])
    X, y = train[cols], train.round_winner
    path = model.build("DT", on, **FULL).named_steps["model"].cost_complexity_pruning_path(X, y)
    a = np.unique(np.clip(path.ccp_alphas, 0, None))
    alphas = np.sort(a[len(a) - np.unique(np.geomspace(1, len(a), 25).astype(int))])
    leaves = [model.build("DT", on, ccp_alpha=v, **FULL).fit(X, y).named_steps["model"].get_n_leaves() for v in alphas]
    return curve("DT", "ccp_alpha", alphas, train, folds, on, **FULL).rename(columns={"value": "ccp_alpha"}) \
        .assign(leaves=leaves)


def resample_matches(groups, rng):
    """Row positions of one bootstrap resample of whole clusters: a drawn match contributes all of its rows."""
    codes = pd.factorize(np.asarray(groups))[0]
    members = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])
    return np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])


def instability(pipes, train, cols, folds, n_boot=10):
    """Per model and fold: share of validation rounds whose n_boot predictions are not all equal, each prediction
    from a fit on one match-level bootstrap resample of the fit part (the same resamples for every model), and the
    mean validation accuracy of those fits."""
    X, y, g = train[cols], train.round_winner.to_numpy(), train.match_id.to_numpy()
    rng = np.random.default_rng(core.SEED)
    rows = []
    for k, (fit, val) in enumerate(folds):
        boots = [fit[resample_matches(g[fit], rng)] for _ in range(n_boot)]
        for name, pipe in pipes.items():
            p = np.array([clone(pipe).fit(X.iloc[b], y[b]).predict(X.iloc[val]) for b in boots])
            rows.append({"model": name, "fold": k, "unstable": (p != p[0]).any(axis=0).mean(), "acc": (p == y[val]).mean()})
    return pd.DataFrame(rows)


def learning(names, train, folds, on):
    """Validation accuracy per fold when only a share of the fit part's matches is used (whole matches; the
    smaller shares are subsets of the larger ones)."""
    y, g = train.round_winner.to_numpy(), train.match_id.to_numpy()
    rng = np.random.default_rng(core.SEED)
    rows = []
    for k, (fit, val) in enumerate(folds):
        order = rng.permutation(np.unique(g[fit]))
        for f in FRACTIONS:
            sub = fit[np.isin(g[fit], order[:round(f * len(order))])]
            for name in names:
                cols = core.group_cols(on.group[name])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)  # MLP: max_iter is the tuned epoch budget
                    pipe = model.build(name, on).fit(train[cols].iloc[sub], y[sub])
                rows.append({"model": name, "fraction": f, "fold": k, "rounds": len(sub),
                             "acc": pipe.score(train[cols].iloc[val], y[val])})
    return pd.DataFrame(rows)


def fig15(on, lc):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.0), width_ratios=[1.1, 1])
    gap = on.train_acc - on.acc
    for yi, m in zip(np.arange(len(on))[::-1], on.index):
        color = core.MODEL_COLORS[m]
        a.plot([on.acc[m], on.train_acc[m]], [yi, yi], color=color, lw=1.5)
        a.plot(on.acc[m], yi, "o", color=color, ms=5)
        a.plot(on.train_acc[m], yi, "o", color=color, ms=5, mfc="white")
        a.text(max(on.acc[m], on.train_acc[m]) + 0.002, yi, f"{gap[m]:+.3f}", fontsize=7, va="center", color="#555555")
    a.set_yticks(np.arange(len(on))[::-1], on.index)
    a.set(xlabel="Accuracy (filled: validation, open: fit part)", xlim=(on.acc.min() - 0.004, on.train_acc.max() + 0.012))
    for m, t in lc.groupby("model", sort=False):
        b.errorbar(100 * t.fraction, t.acc, yerr=t.acc_sd, color=core.MODEL_COLORS[m], marker=model.MARKERS[m], ms=4,
                   lw=1.2, capsize=0, label=m)
    b.set(xlabel="Share of the fit part's matches used (%)", ylabel="Validation accuracy")
    b.legend(fontsize=7, loc="lower right")
    w = lc.pivot(index="model", columns="fraction", values="acc")
    top = gap.idxmax()
    fig.suptitle(f"{top} fits its training rounds {gap[top]:+.3f} better than it validates; the other models stay "
                 f"within {gap.drop(top).abs().max():.3f}.\nBeyond 40% of the training matches validation accuracy moves "
                 f"by at most {(w[1.0] - w[0.4]).abs().max():.3f}", x=0.02, ha="left", fontsize=10)
    caption(fig, "Training part only, shared match-grouped folds, chosen parameters. Left: mean over the 5 folds.\n"
            "Right: whole matches subsampled from each fold's fit part; error bars ±1 SD across folds.")
    fig.savefig(FIG / "fig15_train_vs_cv.png")
    plt.close(fig)


def chosen_value(name, param, on):
    """The chosen value of a parameter as it is written in the curve tables (registry default if it was not tuned)."""
    v = on.params[name].get(param, model.MODELS[name][0].get_params()[param])
    if v == "sqrt":
        return str(int(np.sqrt(len(core.group_cols(on.group[name])))))
    return "unlimited" if v is None else str(v)


def panels(vc, on):
    """One panel per (model, parameter): fit-part accuracy dashed, validation accuracy with ±1 SD, chosen value dotted."""
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.0))
    for ax, ((name, param), t) in zip(axes.flat, vc.groupby(["model", "param"], sort=False)):
        color = core.MODEL_COLORS[name]
        for (label, c), mfc in zip(t.groupby("curve", sort=False), (color, "white")):
            x = np.arange(len(c))
            ax.plot(x, c.train_acc, color=core.GRAY, lw=1, ls="--")
            ax.errorbar(x, c.cv_acc, yerr=c.cv_sd, color=color, marker=model.MARKERS[name], mfc=mfc, ms=4, lw=1.2,
                        capsize=0, label=label)
        ax.axvline(list(c.value).index(chosen_value(name, param, on)), color="#555555", lw=0.8, ls=":")
        ax.set_xticks(x, c.value, fontsize=6, rotation=90 if len(x) > 10 else 0)
        best = t.loc[t.cv_acc.idxmax()]
        ax.set_title(f"{name}: best {param} {best.value} ({best.cv_acc:.3f})", fontsize=8, loc="left")
        ax.set(xlabel=param, ylabel="Accuracy")
        if t.curve.nunique() > 1:
            ax.legend(fontsize=7, loc="upper left")
    return fig


def fig24(more, on):
    fig = panels(more, on)
    spread = more.groupby(["model", "param"], sort=False).cv_acc.agg(lambda v: v.max() - v.min())
    rf = spread["RF"]
    fig.suptitle(f"Random forest: validation accuracy spans at most {rf.max():.3f} over the values of {rf.idxmax()} "
                 f"(fold SD {on.acc_sd['RF']:.3f});\ntree: {spread['DT'].iloc[0]:.3f} over min_samples_leaf", x=0.02,
                 ha="left", fontsize=10)
    caption(fig, "Training part only, shared folds. Markers: validation accuracy, mean ± 1 SD of the 5 folds; dashed gray:"
            " mean fit-part accuracy.\nDotted line: the chosen value (for parameters outside the grid, the fixed "
            "setting). Other parameters as chosen.")
    fig.savefig(FIG / "fig24_tree_forest_curves.png")
    plt.close(fig)
    return spread


def fig16(vc, on):
    fig = panels(vc, on)
    dt = vc[vc.curve == "gini"].set_index("value")
    best = dt.cv_acc.idxmax()
    fig.suptitle(f"A tree of unlimited depth fits {dt.train_acc['unlimited']:.0%} of its training rounds but validates "
                 f"at {dt.cv_acc['unlimited']:.3f};\nwith gini the best depth is {best} ({dt.cv_acc[best]:.3f})", x=0.02,
                 ha="left", fontsize=10)
    caption(fig, "Training part only, shared folds. Markers: validation accuracy, mean ± 1 SD of the 5 folds; dashed gray:"
            " mean fit-part accuracy.\nDotted line: the chosen value. Other parameters as chosen, except the tree panel, "
            "which uses min_samples_leaf 1.")
    fig.savefig(FIG / "fig16_validation_curves.png")
    plt.close(fig)


def fig17(pr, on, chosen_leaves):
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    color = core.MODEL_COLORS["DT"]
    ax.plot(pr.leaves, pr.train_acc, color=core.GRAY, lw=1, ls="--", label="fit part")
    ax.errorbar(pr.leaves, pr.cv_acc, yerr=pr.cv_sd, color=color, marker="s", ms=4, lw=1.2, capsize=0, label="validation")
    ax.plot(chosen_leaves, on.acc["DT"], "*", color="black", ms=9, label="chosen tree (pre-pruned)")
    ax.set(xscale="log", xlabel="Leaves of the pruned tree (log scale)", ylabel="Accuracy")
    ax.legend(fontsize=7, loc="center right")
    best = pr.loc[pr.cv_acc.idxmax()]
    ax.set_title(f"Best pruned tree: {best.cv_acc:.3f} with {best.leaves:.0f} leaves (ccp_alpha {best.ccp_alpha:.2g});\n"
                 f"chosen pre-pruned tree: {on.acc['DT']:.3f} with {chosen_leaves} leaves", loc="left")
    caption(fig, "Training part only. Fully grown tree pruned by cost complexity; accuracy on the shared folds (mean ± 1 SD),"
            f"\nleaves counted on the tree fitted on the whole training part. The best of {len(pr)} points is slightly "
            "optimistic.")
    fig.savefig(FIG / "fig17_pruning.png")
    plt.close(fig)


def fig18(tree, cols):
    """Top of the frozen tree; returns the first split as (column, threshold, share left, CT share left, CT share right)."""
    t = tree.tree_
    ct = list(tree.classes_).index("CT")
    left, right = t.children_left[0], t.children_right[0]
    share = lambda i: t.value[i][0][ct] / t.value[i][0].sum()
    split = (cols[t.feature[0]], t.threshold[0], t.n_node_samples[left] / t.n_node_samples[0], share(left), share(right))
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    plot_tree(tree, max_depth=2, feature_names=cols, class_names=list(tree.classes_), proportion=True, impurity=False,
              rounded=True, fontsize=6, ax=ax)
    ax.grid(False)
    ax.set_title(f"First split: {split[0]} <= {split[1]:g}. CT wins {split[3]:.0%} of the {split[2]:.0%} of rounds on "
                 f"the left\nand {split[4]:.0%} on the right", loc="left")
    caption(fig, f"Chosen tree fitted on the whole training part ({tree.get_n_leaves()} leaves, depth {tree.get_depth()}); "
            "the top three levels are shown.\nsamples: share of the training rounds; value: share of [CT, T] wins.")
    fig.savefig(FIG / "fig18_tree.png")
    plt.close(fig)
    return split


def fig19(ins):
    sd = lambda v: v.std(ddof=0)
    s = ins.groupby("model", sort=False).agg(unstable=("unstable", "mean"), unstable_sd=("unstable", sd),
                                             acc=("acc", "mean"), acc_sd=("acc", sd))
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
    yy = np.arange(len(s))[::-1]
    for ax, c, label in zip(axes, ("unstable", "acc"), ("Validation rounds with a changing prediction",
                                                         "Validation accuracy of the resampled fits")):
        for yi, m in zip(yy, s.index):
            ax.errorbar(s[c][m], yi, xerr=s[f"{c}_sd"][m], fmt="o", color=core.MODEL_COLORS[m.split()[0]], ms=5,
                        capsize=0, mfc="white" if "unlimited" in m else None)
        ax.set(xlabel=label, ylim=(-0.6, len(s) - 0.4))
    axes[0].set_yticks(yy, s.index)
    axes[0].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    u = s.unstable
    fig.suptitle(f"Across resampled training matches the chosen tree changes its prediction for {u['DT chosen']:.0%} of "
                 f"validation rounds\n({u['DT unlimited']:.0%} if grown fully); the forest for {u['RF chosen']:.0%}",
                 x=0.02, ha="left", fontsize=10)
    caption(fig, "Training part only. Per fold, 10 bootstrap resamples of the fit part's matches, the same for every model;"
            "\na round counts as changing if its 10 predictions are not all equal. Mean ± 1 SD across the 5 folds.")
    fig.savefig(FIG / "fig19_instability.png")
    plt.close(fig)
    return s


def main():
    core.style()
    _, train, _, folds = core.splits()
    on = model.chosen()
    cols = core.group_cols(on.group["DT"])

    vc, more = validation_curves(train, folds, on, CURVES), validation_curves(train, folds, on, MORE)
    pr = pruning(train, folds, on)
    tree = model.build("DT", on).fit(train[cols], train.round_winner).named_steps["model"]
    pipes = {"DT chosen": model.build("DT", on), "DT unlimited": model.build("DT", on, **FULL),
             "RF chosen": model.build("RF", on)}
    ins = instability(pipes, train, cols, folds)
    lc = learning(["LR", "RF", "MLP"], train, folds, on).groupby(["model", "fraction"], sort=False) \
        .agg(rounds=("rounds", "mean"), acc=("acc", "mean"), acc_sd=("acc", lambda v: v.std(ddof=0))).reset_index()
    for name, t in (("validation_curves", pd.concat([vc, more], ignore_index=True)), ("pruning", pr),
                    ("instability", ins), ("learning_curve", lc)):
        save_table(t, name)
    fig15(on, lc)
    fig16(vc, on)
    spread = fig24(more, on)
    fig17(pr, on, tree.get_n_leaves())
    split = fig18(tree, cols)
    s = fig19(ins)

    gap = on.train_acc - on.acc
    gtab = pd.DataFrame({"model": on.index, "fit-part accuracy": on.train_acc.map("{:.3f}".format),
                         "validation accuracy": [pm(a, b) for a, b in zip(on.acc, on.acc_sd)],
                         "gap": gap.map("{:+.3f}".format)})
    grid = pd.read_csv(TAB / "cv_grid.csv").query("model == 'DT' and group == @on.group['DT']")
    dgrid = pd.DataFrame({"grid point": grid.params, "fit-part accuracy": grid.train_acc.map("{:.3f}".format),
                          "validation accuracy": [pm(a, b) for a, b in zip(grid.acc, grid.acc_sd)]})
    dt = vc[vc.model == "DT"].assign(cell=lambda t: [f"{a:.3f} / {pm(b, c)}" for a, b, c in zip(t.train_acc, t.cv_acc, t.cv_sd)])
    dtab = dt.pivot(index="value", columns="curve", values="cell").loc[dt.value.unique()].reset_index() \
        .rename(columns={"value": "max_depth"})
    w = dt.pivot(index="value", columns="curve", values="cv_acc")
    gini = dt[dt.curve == "gini"].set_index("value")
    best_depth = gini.cv_acc.idxmax()
    otab = pd.concat([vc[vc.model != "DT"], more]) \
        .assign(**{"validation accuracy": lambda t: [pm(a, b) for a, b in zip(t.cv_acc, t.cv_sd)],
                   "fit-part accuracy": lambda t: t.train_acc.map("{:.3f}".format)})[
        ["model", "param", "value", "fit-part accuracy", "validation accuracy"]]
    knn = vc[vc.model == "KNN"].set_index("value")
    k = str(on.params["KNN"]["n_neighbors"])
    best = pr.loc[pr.cv_acc.idxmax()]
    ptab = pd.DataFrame({"ccp_alpha": pr.ccp_alpha.map("{:.3g}".format), "leaves": pr.leaves,
                         "fit-part accuracy": pr.train_acc.map("{:.3f}".format),
                         "validation accuracy": [pm(a, b) for a, b in zip(pr.cv_acc, pr.cv_sd)]})
    itab = pd.DataFrame({"model": s.index, "rounds with a changing prediction": [pm(a, b) for a, b in zip(s.unstable, s.unstable_sd)],
                         "validation accuracy": [pm(a, b) for a, b in zip(s.acc, s.acc_sd)]})
    ltab = lc.assign(cell=[pm(a, b) for a, b in zip(lc.acc, lc.acc_sd)], share=(100 * lc.fraction).map("{:.0f}%".format)) \
        .pivot(index=["share", "rounds"], columns="model", values="cell").sort_index(level=1).reset_index() \
        .rename(columns={"rounds": "mean rounds in the fit"})
    lw = lc.pivot(index="model", columns="fraction", values="acc")

    REPORT.write_text(f"""# Overfitting and model complexity

Generated by `python -m src.diagnostics`; do not edit by hand. Everything here uses the training part and its 5
shared match-grouped folds; no test row is read and no chosen parameter is changed. Accuracy is mean ± SD across
the folds. "Fit part" is the four fifths of the training part a fold's model is fitted on.

## Do the models overfit?

Chosen parameters, from `tables/chosen.csv`. `figures/fig15_train_vs_cv.png`.

{md(gtab)}

Largest gap: **{gap.idxmax()}** ({gap.max():+.3f}); every other model is within {gap.drop(gap.idxmax()).abs().max():.3f}.
Validation accuracies of the six models span {on.acc.min():.3f} to {on.acc.max():.3f}; the largest fold SD is
{on.acc_sd.max():.3f}.

## Why depth {on.params["DT"]["max_depth"]} and leaf size {on.params["DT"]["min_samples_leaf"]} for the tree?

The tree was chosen as the best of the {len(grid)} points of its grid (declared before any evaluation):

{md(dgrid)}

The grid is not widened here, because the test part has already been evaluated with this tree. Instead the depth is
followed with `min_samples_leaf=1`, so that nothing else limits the tree (cells: fit-part accuracy / validation
accuracy). `figures/fig16_validation_curves.png`, `tables/validation_curves.csv`.

{md(dtab)}

With gini the best depth is {best_depth} ({gini.cv_acc[best_depth]:.3f}); at unlimited depth the tree fits
{gini.train_acc["unlimited"]:.3f} of its fit part and validates at {gini.cv_acc["unlimited"]:.3f}. The chosen tree
validates at {on.acc["DT"]:.3f}.

## Gini or entropy?

Largest absolute difference in validation accuracy between the two criteria over the {len(w)} depths:
{(w.gini - w.entropy).abs().max():.3f}; at the best depth of each: gini {w.gini.max():.3f}, entropy
{w.entropy.max():.3f}. Fold SD of the chosen tree: {on.acc_sd["DT"]:.3f}.

## Pruning

The fully grown tree is pruned by cost complexity; {len(pr)} values of `ccp_alpha` are taken from the pruning path
of the training part so that the trees shrink geometrically. `figures/fig17_pruning.png`, `tables/pruning.csv`.

{md(ptab)}

Best pruned tree: {best.cv_acc:.3f} with {best.leaves:.0f} leaves (`ccp_alpha` {best.ccp_alpha:.3g}); chosen
pre-pruned tree: {on.acc["DT"]:.3f} with {tree.get_n_leaves()} leaves. The difference is
{best.cv_acc - on.acc["DT"]:+.3f}, against a fold SD of {on.acc_sd["DT"]:.3f}; the best of {len(pr)} points is
slightly optimistic.

## What the tree learned

`figures/fig18_tree.png` shows the top three levels of the chosen tree fitted on the whole training part. First
split: `{split[0]} <= {split[1]:g}`. CT wins {split[3]:.1%} of the {split[2]:.1%} of training rounds on the left
side and {split[4]:.1%} on the right side.

## Does the forest reduce the variance of a single tree?

Per fold, the matches of the fit part are resampled with replacement 10 times (whole matches, the same resamples for
every model); each model is fitted on every resample and predicts the validation part. A round counts as changing
if its 10 predictions are not all equal. `figures/fig19_instability.png`, `tables/instability.csv`.

{md(itab)}

## Other validation curves

Other parameters as chosen. The grids of `src/model.py` vary only `max_features` and `min_samples_leaf` for the
forest and `max_depth` and `min_samples_leaf` (two values) for the tree; the rows for `n_estimators`, `max_depth`
of the forest and the wider `min_samples_leaf` ranges show what the unvaried settings would have changed
(`figures/fig24_tree_forest_curves.png`). The frozen models are not re-tuned with them. Range of the mean
validation accuracy over each of these curves:
{", ".join(f"{m} {p} {v:.3f}" for (m, p), v in spread.items())}; fold SD of the chosen models: DT
{on.acc_sd["DT"]:.3f}, RF {on.acc_sd["RF"]:.3f}.

{md(otab)}

KNN chose the largest `n_neighbors` of its grid ({k}: {knn.cv_acc[k]:.3f}); at 201 the curve gives
{knn.cv_acc["201"]:.3f}, a difference of {knn.cv_acc["201"] - knn.cv_acc[k]:+.3f} against a fold SD of
{knn.cv_sd[k]:.3f}.

## Would more data help?

Whole matches are subsampled from each fold's fit part (smaller shares are subsets of larger ones) and the models,
at their chosen parameters, are scored on the fold's validation part. `tables/learning_curve.csv`.

{md(ltab)}

From 40% to 100% of the matches the validation accuracy changes by
{", ".join(f"{m} {lw[1.0][m] - lw[0.4][m]:+.3f}" for m in lw.index)}.
""")
    print(f"gap {gap.round(4).to_dict()} best depth {best_depth} pruned {best.cv_acc:.4f}/{best.leaves:.0f} leaves "
          f"unstable {s.unstable.round(3).to_dict()}")


if __name__ == "__main__":
    main()
