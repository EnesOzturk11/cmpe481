"""Model selection by match-grouped cross-validation on the training part, the leakage demonstration, and the
single evaluation of the frozen models on the test part.
Run: python -m src.model  -> reports/model.md, reports/figures/fig06..fig12. The test rows are used only in evaluate()."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibrationDisplay
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

from src import core
from src.eda import FIG, ROOT, caption, md

REPORT = ROOT / "reports/model.md"
SD_NOTE = "Error bars: ±1 SD of accuracy across the 5 folds."
MODELS = {
    "LR": (LogisticRegression(max_iter=2000), {"C": [0.01, 0.1, 1, 10]}),
    "DT": (DecisionTreeClassifier(random_state=core.SEED), {"max_depth": [3, 5, 7, 10], "min_samples_leaf": [20, 50]}),
    "RF": (RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=core.SEED),
           {"max_features": ["sqrt", 0.33], "min_samples_leaf": [1, 5, 20]}),
}
MARKERS = {"LR": "o", "DT": "s", "RF": "^"}
SCHEMES = {"random": "random rows", "match": "match-grouped", "block": "contiguous blocks"}


def pm(m, s):
    return f"{m:.3f} ± {s:.3f}"


def baselines_cv(train, folds):
    """Accuracy and macro-F1 per fold of both baselines; the rule's tie side is re-fitted on each fold."""
    y, d = train.round_winner.to_numpy(), train.alive_diff.to_numpy()
    out = {"majority": [], "alive rule": []}
    for fit, val in folds:
        maj = DummyClassifier(strategy="most_frequent").fit(d[fit, None], y[fit]).predict(d[val, None])
        rule = core.predict_rule(d[val], core.fit_tie_rule(d[fit], y[fit]))
        for k, p in (("majority", maj), ("alive rule", rule)):
            out[k].append((accuracy_score(y[val], p), f1_score(y[val], p, average="macro")))
    return {k: np.array(v) for k, v in out.items()}


def ablation(train, folds):
    """Grid search per model and cumulative group on the shared folds; one row per (model, group)."""
    rows = []
    for name, (model, grid) in MODELS.items():
        for g in core.GROUPS:
            cols = core.group_cols(g)
            gs = GridSearchCV(core.make_pipeline(model, cols), {f"model__{k}": v for k, v in grid.items()},
                              cv=folds, scoring=["accuracy", "f1_macro"], refit=False)
            r = gs.fit(train[cols], train.round_winner).cv_results_
            i = int(np.argmax(r["mean_test_accuracy"]))
            rows.append({"model": name, "group": g, "acc": r["mean_test_accuracy"][i], "acc_sd": r["std_test_accuracy"][i],
                         "f1": r["mean_test_f1_macro"][i], "f1_sd": r["std_test_f1_macro"][i],
                         "params": {k.removeprefix("model__"): v for k, v in r["params"][i].items()}})
    return pd.DataFrame(rows)


def one_se(ab):
    """Best (model, group) pair; on that model's curve, the smallest group within one standard error of it."""
    best = ab.loc[ab.acc.idxmax()]
    curve = ab[ab.model == best.model]
    bar = best.acc - best.acc_sd / np.sqrt(5)
    chosen = curve[curve.acc >= bar].group.iloc[0]
    return best, bar, chosen


def schemes(d):
    """Three 5-fold schemes on the same rows: random rows, match-grouped, contiguous match blocks in file order."""
    rank = d.match_id.rank(method="dense").astype(int) - 1
    block = rank * 5 // (rank.max() + 1)
    return {"random": list(StratifiedKFold(5, shuffle=True, random_state=core.SEED).split(d, d.round_winner)),
            "match": core.cv_folds(d),
            "block": list(GroupKFold(5).split(d, d.round_winner, block))}


def leakage_demo(df, train):
    """Demonstration only, training matches only: CV accuracy under the three schemes on two populations."""
    full = df[(df.pos > 0) & df.match_id.isin(train.match_id) & (df.ct_players_alive <= 5) & (df.t_players_alive <= 5)]
    full = full.assign(bomb_planted=full.bomb_planted.astype(int))
    g6 = core.group_cols("G6 +score/map")
    pops = {"study subset": (train, g6), "all snapshots": (full, g6 + ["time_left", "bomb_planted"])}
    models = {"LR": LogisticRegression(C=1, max_iter=2000),
              "RF": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=core.SEED)}
    rows = []
    for pop, (d, cols) in pops.items():
        for sch, folds in schemes(d).items():
            for name, model in models.items():
                s = cross_validate(core.make_pipeline(model, cols), d[cols], d.round_winner, cv=folds)["test_score"]
                rows.append({"population": pop, "rows": len(d), "rounds": d.round_id.nunique(),
                             "matches": d.match_id.nunique(), "scheme": sch, "model": name,
                             "acc": s.mean(), "acc_sd": s.std()})
    return pd.DataFrame(rows)


def fig06(ab, base, chosen):
    groups = list(core.GROUPS)
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.axvspan(groups.index(chosen) - 0.35, groups.index(chosen) + 0.35, color="#EDEDED", zorder=0)
    for (k, b), ls in zip(base.items(), ("--", "-")):
        ax.axhline(b[:, 0].mean(), color=core.GRAY, lw=1, ls=ls)
        ax.text(x[-1] + 0.45, b[:, 0].mean(), f"{k}\n{b[:, 0].mean():.3f}", fontsize=7, color="#555555", va="bottom")
    for j, (m, t) in enumerate(ab.groupby("model", sort=False)):
        ax.errorbar(x + (j - 1) * 0.12, t.acc, yerr=t.acc_sd, color=core.MODEL_COLORS[m], marker=MARKERS[m],
                    ms=5, lw=1.2, capsize=0, label=m)
    ax.text(groups.index(chosen), 0.6, "chosen\n(one-SE rule)", ha="center", va="center", fontsize=7, color="#555555")
    ax.set_xticks(x, [g.replace(" ", "\n", 1).replace("/", "/\n") for g in groups], fontsize=7)
    ax.set(xlim=(-0.5, x[-1] + 1.1), xlabel="Cumulative feature group", ylabel="Grouped CV accuracy")
    ax.legend(loc="lower center", bbox_to_anchor=(0.62, 0.03), ncol=3, fontsize=7, title="Model (best of grid)",
              title_fontsize=7)
    c = ab[ab.model == ab.loc[ab.acc.idxmax(), "model"]].acc.to_numpy()
    ax.set_title(f"Health and armor add most (+{c[1] - c[0]:.3f}), helmets and kits +{c[2] - c[1]:.3f};\n"
                 f"later groups change accuracy by at most {np.abs(np.diff(c[2:])).max():.3f}. {chosen.split()[0]} chosen",
                 loc="left")
    caption(fig, SD_NOTE + " Training part only, folds grouped by match. Gray lines: baselines (same folds).")
    fig.savefig(FIG / "fig06_ablation.png")
    plt.close(fig)


def fig07(lk):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=True)
    x = np.arange(len(SCHEMES))
    for ax, (pop, t) in zip(axes, lk.groupby("population", sort=False)):
        for j, (m, s) in enumerate(t.groupby("model", sort=False)):
            ax.errorbar(x + (j - 0.5) * 0.15, s.acc, yerr=s.acc_sd, fmt=MARKERS[m], color=core.MODEL_COLORS[m],
                        ms=6, capsize=0, label=m)
        ax.set_xticks(x, list(SCHEMES.values()), fontsize=7)
        ax.set_title(f"{pop} ({t.rows.iloc[0]:,} rows, {t.rounds.iloc[0]:,} rounds)", fontsize=8, loc="left")
        ax.set_xlabel("5-fold CV scheme")
    axes[0].set_ylabel("CV accuracy")
    axes[0].legend(fontsize=7, loc="upper right")
    rf = lk[lk.model == "RF"].set_index(["population", "scheme"]).acc
    gap = {p: rf[p, "random"] - rf[p, "match"] for p in ("study subset", "all snapshots")}
    fig.suptitle(f"Random row CV inflates RF accuracy by {gap['all snapshots']:+.3f} when rounds repeat,\n"
                 f"{gap['study subset']:+.3f} on the one-row-per-round study subset", x=0.02, ha="left", fontsize=10)
    caption(fig, "Demonstration on training matches only. " + SD_NOTE + " All snapshots: first row of each round "
            "and one anomalous\nrow removed; features G6 + time_left + bomb_planted. Fixed settings: RF 300 trees, "
            "min_samples_leaf 5; LR C=1.")
    fig.savefig(FIG / "fig07_leakage.png")
    plt.close(fig)


BONF = 100 - 5 / 6  # 6 paired accuracy differences: Bonferroni-width interval, 99.17 %
BONF_BRIER = 100 - 5 / 3  # 3 paired Brier differences between models: 98.33 %
PAIRS = [("LR", "DT"), ("LR", "RF"), ("DT", "RF")]


def acc(y, p):
    return (y == p).mean()


def macro_f1(y, p):
    return np.mean([2 * ((y == c) & (p == c)).sum() / ((y == c).sum() + (p == c).sum()) for c in ("CT", "T")])


def brier(y, p):
    return ((p - y) ** 2).mean()


def frozen(on, cols, train):
    """The three models with their recorded best parameters, refitted once on the whole training part."""
    return {m: core.make_pipeline(clone(model).set_params(**on.params[m]), cols).fit(train[cols], train.round_winner)
            for m, (model, _) in MODELS.items()}


def evaluate(train, test, models, cols, final):
    """Single evaluation on the test part: predictions, cluster-bootstrap samples, slices, importance."""
    y, g = test.round_winner.to_numpy(), test.match_id.to_numpy()
    tie = core.fit_tie_rule(train.alive_diff, train.round_winner)
    pred = {"majority": DummyClassifier(strategy="most_frequent").fit(train[cols], train.round_winner).predict(test[cols]),
            "alive rule": core.predict_rule(test.alive_diff, tie)}
    prob = {}
    for m, pipe in models.items():
        pred[m] = pipe.predict(test[cols])
        prob[m] = pipe.predict_proba(test[cols])[:, list(pipe.classes_).index("CT")]
    yct = (y == "CT").astype(float)
    boot = {"accuracy": core.cluster_bootstrap(y, pred, g, acc), "macro-F1": core.cluster_bootstrap(y, pred, g, macro_f1),
            "Brier": core.cluster_bootstrap(yct, prob, g, brier)}
    point = {"accuracy": {k: acc(y, p) for k, p in pred.items()}, "macro-F1": {k: macro_f1(y, p) for k, p in pred.items()},
             "Brier": {k: brier(yct, p) for k, p in prob.items()}}
    sl = core.alive_slice(test.alive_diff)
    slices = []
    for s in core.SLICES:
        i = np.asarray(sl == s)
        sub = {k: pred[k][i] for k in ["alive rule", *models]}
        b = core.cluster_bootstrap(y[i], sub, g[i], acc)
        for k, p in sub.items():
            slices.append({"slice": s, "predictor": k, "n": int(i.sum()), "matches": len(set(g[i])),
                           "acc": acc(y[i], p), "lo": core.ci(b[k])[0], "hi": core.ci(b[k])[1]})
    pi = permutation_importance(models[final], test[cols], test.round_winner, scoring="accuracy", n_repeats=10,
                                random_state=core.SEED)
    imp = pd.DataFrame({"column": cols, "mean": pi.importances_mean, "sd": pi.importances_std}) \
        .sort_values("mean", ascending=False, kind="stable")
    return {"y": y, "yct": yct, "tie": tie, "pred": pred, "prob": prob, "boot": boot, "point": point,
            "slices": pd.DataFrame(slices), "imp": imp}


def fmt_ci(v, lo, hi, sign=""):
    return f"{v:{sign}.3f} [{lo:{sign}.3f}, {hi:{sign}.3f}]"


def diffs(ev, metric, pairs, bonf):
    """Paired differences a - b on the same resamples, with 95 % and Bonferroni-width (`bonf` %) intervals."""
    rows = []
    for a, b in pairs:
        d = ev["boot"][metric][a] - ev["boot"][metric][b]
        rows.append({"a": a, "b": b, "diff": ev["point"][metric][a] - ev["point"][metric][b],
                     "lo": core.ci(d)[0], "hi": core.ci(d)[1], "blo": core.ci(d, bonf)[0], "bhi": core.ci(d, bonf)[1]})
    return pd.DataFrame(rows)


def fig08(ev, dacc, ref, final):
    names = list(ev["pred"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.0), width_ratios=[1.25, 1])
    yy = np.arange(len(names))[::-1]
    for metric, off, face in (("accuracy", 0.14, None), ("macro-F1", -0.14, "white")):
        for k, yi in zip(names, yy):
            v, (lo, hi) = ev["point"][metric][k], core.ci(ev["boot"][metric][k])
            a.errorbar(v, yi + off, xerr=[[v - lo], [hi - v]], fmt="o", color=core.MODEL_COLORS[k], ms=5, capsize=0,
                       mfc=face or core.MODEL_COLORS[k], label=metric if k == names[-1] else None)
    a.set_yticks(yy, names)
    a.set(xlabel="Test score (accuracy or macro-F1)", xlim=(0.3, 0.8))
    leg = a.legend(loc="lower left", fontsize=7, handletextpad=0.2)
    for h in leg.legend_handles:
        h.set_color("#333333")
    t = dacc[dacc.b == ref].iloc[::-1]
    yd = np.arange(len(t))
    for yi, r in zip(yd, t.itertuples()):
        b.plot([r.blo, r.bhi], [yi, yi], color=core.MODEL_COLORS[r.a], lw=1)
        b.plot([r.lo, r.hi], [yi, yi], color=core.MODEL_COLORS[r.a], lw=3, solid_capstyle="butt")
        b.plot(r.diff, yi, "o", color=core.MODEL_COLORS[r.a], ms=5)
    b.axvline(0, color=core.GRAY, lw=0.8, ls=":")
    b.set_yticks(yd, [f"{x} - {ref}" for x in t.a])
    b.set(xlabel=f"Test accuracy minus {ref} (paired)", ylim=(-0.6, len(t) - 0.4))
    r = dacc[(dacc.a == final) & (dacc.b == ref)].iloc[0]
    fig.suptitle(f"On unseen matches {final} beats the {ref} by {r['diff']:+.3f} accuracy\n"
                 f"(95% CI {r.lo:+.3f} to {r.hi:+.3f}); the majority class is far behind", x=0.02, ha="left", fontsize=10)
    caption(fig, f"Test part: {len(ev['y']):,} rounds. Left: 95% CI, match-level cluster bootstrap (2,000 resamples). "
            "Right: same resamples, paired;\nthick bar 95% CI, thin bar Bonferroni-width (99.17%) interval for 6 comparisons.")
    fig.savefig(FIG / "fig08_test_comparison.png")
    plt.close(fig)


def fig09(ev):
    names = ["alive rule", "LR", "DT", "RF"]
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.9), sharey=True)
    miss = {}
    for ax, k in zip(axes, names):
        d = ConfusionMatrixDisplay.from_predictions(ev["y"], ev["pred"][k], labels=["CT", "T"], normalize="true",
                                                    cmap="Greys", colorbar=False, ax=ax, im_kw={"vmin": 0, "vmax": 1})
        cnt = pd.crosstab(pd.Categorical(ev["y"], ["CT", "T"]), pd.Categorical(ev["pred"][k], ["CT", "T"]), dropna=False).to_numpy()
        for (i, j), txt in np.ndenumerate(d.text_):
            txt.set_text(f"{cnt[i, j]:,}\n{d.confusion_matrix[i, j]:.0%}")
            txt.set_fontsize(7)
        miss[k] = d.confusion_matrix[0, 1]
        ax.set_title(k, fontsize=8)
        ax.set(xlabel="Predicted winner", ylabel="True winner" if k == names[0] else "")
        ax.grid(False)
    fig.suptitle(f"The rule calls {miss['alive rule']:.0%} of CT wins for T (ties go to {ev['tie']}); "
                 f"the models {min(miss[m] for m in names[1:]):.0%}-{max(miss[m] for m in names[1:]):.0%}",
                 x=0.02, ha="left", fontsize=10)
    caption(fig, "Test part. Cells: count and share of the true-winner row; shade = row share.")
    fig.savefig(FIG / "fig09_confusion.png")
    plt.close(fig)


def fig10(ev, dbr):
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    for m, mk in MARKERS.items():
        v, (lo, hi) = ev["point"]["Brier"][m], core.ci(ev["boot"]["Brier"][m])
        CalibrationDisplay.from_predictions(ev["yct"], ev["prob"][m], n_bins=10, strategy="quantile", ax=ax,
                                            ref_line=m == "LR", color=core.MODEL_COLORS[m], marker=mk, ms=4, lw=1.2,
                                            name=f"{m}: Brier {v:.3f} [{lo:.3f}, {hi:.3f}]")
    ax.set(xlabel="Predicted probability of a CT win", ylabel="Observed CT win share", xlim=(0, 1), ylim=(0, 1),
           aspect="equal")
    ax.legend(loc="upper left", fontsize=7)
    r = dbr.set_index(["a", "b"])  # pairs LR-DT, LR-RF, DT-RF; Bonferroni-width intervals decide the title
    lr_rf = "indistinguishable" if r.blo["LR", "RF"] <= 0 <= r.bhi["LR", "RF"] else "different"
    dt = "worse than both" if r.bhi["LR", "DT"] < 0 and r.blo["DT", "RF"] > 0 else "not clearly worse than both"
    ax.set_title(f"Brier score: LR and RF {lr_rf}; DT {dt}\n(paired, Bonferroni-width 98.33% intervals, test part)",
                 loc="left", fontsize=9)
    caption(fig, "Test part, 10 quantile bins per model. Brier: 95% CI, match-level cluster bootstrap.\n"
            "Dotted diagonal: perfect calibration.")
    fig.savefig(FIG / "fig10_calibration.png")
    plt.close(fig)


def fig11(imp, final):
    t = imp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.barh(t.column, t["mean"], xerr=t.sd, color="#4D4D4D", height=0.6, error_kw={"lw": 1, "ecolor": "#999999"})
    ax.axvline(0, color=core.GRAY, lw=0.8)
    ax.set(xlabel="Drop in test accuracy when the column is permuted", ylabel="")
    ax.tick_params(axis="y", labelsize=7)
    top = imp.column.head(2).tolist()
    ax.set_title(f"{final} leans most on {top[0]} and {top[1]} (predictive association, not effect)",
                 loc="left")
    caption(fig, "Permutation importance on the test part, 10 repeats; bars mean ± SD across repeats.\n"
            "Raw and difference columns carry overlapping information and share credit.")
    fig.savefig(FIG / "fig11_importance.png")
    plt.close(fig)


def fig12(slices, ref, final):
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    x = np.arange(len(core.SLICES))
    for j, k in enumerate((ref, final)):
        t = slices[slices.predictor == k]
        ax.errorbar(x + (j - 0.5) * 0.18, t.acc, yerr=[t.acc - t.lo, t.hi - t.acc], fmt="o" if j else "D",
                    color=core.MODEL_COLORS[k], ms=6, capsize=0, label=k)
    n = slices.drop_duplicates("slice").n
    ax.set_xticks(x, [f"{s}\nn={k:,}" for s, k in zip(core.SLICES, n)], fontsize=7)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set(xlabel="Players alive, CT minus T", ylabel="Test accuracy", ylim=(0.4, 1.02))
    ax.legend(loc="lower right", fontsize=7)
    w = slices.pivot(index="slice", columns="predictor", values="acc").reindex(core.SLICES)
    gain = w[final] - w[ref]
    top = gain.idxmax()
    where = "when players alive are tied" if top == "0" else f"at a players-alive difference of {top}"
    ax.set_title(f"{final} gains most over the rule {where} ({w[ref][top]:.0%} to {w[final][top]:.0%});\n"
                 f"elsewhere the two differ by at most {100 * gain.drop(top).abs().max():.1f} percentage points",
                 loc="left")
    caption(fig, "Test part. Error bars: 95% CI, match-level cluster bootstrap (2,000 resamples) within each slice.")
    fig.savefig(FIG / "fig12_slices.png")
    plt.close(fig)


def test_text(ev, test, ref, final, dacc, dbr):
    """Markdown for the test section; every number comes from `ev`."""
    pt, bt = ev["point"], ev["boot"]
    mtab = pd.DataFrame([{"predictor": k, "accuracy [95% CI]": fmt_ci(pt["accuracy"][k], *core.ci(bt["accuracy"][k])),
                          "macro-F1 [95% CI]": fmt_ci(pt["macro-F1"][k], *core.ci(bt["macro-F1"][k])),
                          "Brier [95% CI]": fmt_ci(pt["Brier"][k], *core.ci(bt["Brier"][k])) if k in pt["Brier"] else "-"}
                         for k in ev["pred"]])
    ctab = pd.DataFrame([{"predictor": k, **{f"true {a}, predicted {b}": int(((ev["y"] == a) & (p == b)).sum())
                                             for a in ("CT", "T") for b in ("CT", "T")}} for k, p in ev["pred"].items()])
    dtab = pd.DataFrame({"comparison": [f"{r.a} - {r.b}" for r in dacc.itertuples()],
                         "accuracy difference": [f"{v:+.3f}" for v in dacc["diff"]],
                         "95% CI": [f"[{lo:+.3f}, {hi:+.3f}]" for lo, hi in zip(dacc.lo, dacc.hi)],
                         "Bonferroni-width 99.17% CI": [f"[{lo:+.3f}, {hi:+.3f}]" for lo, hi in zip(dacc.blo, dacc.bhi)],
                         "95% CI excludes 0": ["yes" if lo > 0 or hi < 0 else "no" for lo, hi in zip(dacc.lo, dacc.hi)]})
    btab = pd.DataFrame({"comparison": [f"{r.a} - {r.b}" for r in dbr.itertuples()],
                         "Brier difference": [f"{v:+.4f}" for v in dbr["diff"]],
                         "95% CI": [f"[{lo:+.4f}, {hi:+.4f}]" for lo, hi in zip(dbr.lo, dbr.hi)],
                         "Bonferroni-width 98.33% CI": [f"[{lo:+.4f}, {hi:+.4f}]" for lo, hi in zip(dbr.blo, dbr.bhi)]})
    s = ev["slices"]
    stab = s.assign(cell=[fmt_ci(a, lo, hi) for a, lo, hi in zip(s.acc, s.lo, s.hi)]) \
        .pivot(index=["slice", "n", "matches"], columns="predictor", values="cell") \
        .reindex(core.SLICES, level=0)[["alive rule", *MODELS]].reset_index()
    itab = ev["imp"].assign(**{"accuracy drop": [f"{round(m, 4) + 0:.4f} ± {sd:.4f}" for m, sd in zip(ev["imp"]["mean"], ev["imp"].sd)]})[
        ["column", "accuracy drop"]]
    prim = dacc[(dacc.a == final) & (dacc.b == ref)].iloc[0]
    return f"""## Test evaluation (single use of the test part)

The three models were refitted once on the whole training part with the chosen group and the best parameters above;
the majority baseline and the players-alive rule were fitted on the training part (tie side on the whole training
part: **{ev["tie"]}**). They were then evaluated once on the test part: {len(test):,} rows (= rounds),
{test.match_id.nunique()} matches, CT share {(ev["y"] == "CT").mean():.3f}; no test match is in the training part.

Intervals: 2.5 and 97.5 percentiles of a match-level cluster bootstrap (2,000 resamples of the test matches, seed
{core.SEED}); all predictors are scored on the same resamples, so differences are paired. Intervals are per
comparison and descriptive. The pre-declared primary comparison is the final best model minus the reference baseline:
**{final} - {ref} = {prim['diff']:+.3f}, 95% CI [{prim.lo:+.3f}, {prim.hi:+.3f}]**. For the 6 paired accuracy
differences a Bonferroni-width interval (0.42 and 99.58 percentiles) is also given, and for the 3 paired Brier
differences between models one at 98.33% (0.83 and 99.17 percentiles). Brier score: mean squared error of
the predicted CT-win probability (lower is better; models only).

{md(mtab)}

Confusion counts on the test part:

{md(ctab)}

Paired accuracy differences:

{md(dtab)}

Paired Brier differences between models (negative: the first model is better):

{md(btab)}

### Accuracy by players-alive difference

Test accuracy [95% CI] per slice of `alive_diff` (CT minus T players alive); the bootstrap resamples matches within
each slice. Secondary analysis: no claim rests on a single slice interval.

{md(stab)}

### Permutation importance ({final}, test part)

Drop in test accuracy when one input column is permuted (10 repeats, mean ± SD). This measures predictive
association in this model, not the effect of the game state on the outcome; raw and difference columns carry
overlapping information and share credit.

{md(itab)}
"""


def main():
    core.style()
    df = core.add_ids(core.load())
    core.validate(df)
    df = core.add_diffs(df)
    sub = core.study(df)
    tr_idx, te_idx = core.holdout(sub)
    train, test = sub.iloc[tr_idx], sub.iloc[te_idx]
    assert not set(train.match_id) & set(test.match_id)
    folds = core.cv_folds(train)

    ftab = pd.DataFrame([{"fold": i + 1, "fit rows": len(f), "validation rows": len(v),
                          "validation matches": train.match_id.iloc[v].nunique(),
                          "validation CT share": f"{(train.round_winner.iloc[v] == 'CT').mean():.3f}"}
                         for i, (f, v) in enumerate(folds)])
    base = baselines_cv(train, folds)
    ref = max(base, key=lambda k: base[k][:, 0].mean())
    ab = ablation(train, folds)
    best, bar, chosen = one_se(ab)
    on = ab[ab.group == chosen].set_index("model")
    final = on.acc.idxmax()
    lk = leakage_demo(df, train)
    fig06(ab, base, chosen)
    fig07(lk)

    # Everything above is fixed before this point; the test part is used once, below.
    cols = core.group_cols(chosen)
    ev = evaluate(train, test, frozen(on, cols, train), cols, final)
    dacc = diffs(ev, "accuracy", [(m, ref) for m in MODELS] + PAIRS, BONF)
    dbr = diffs(ev, "Brier", PAIRS, BONF_BRIER)
    fig08(ev, dacc, ref, final)
    fig09(ev)
    fig10(ev, dbr)
    fig11(ev["imp"], final)
    fig12(ev["slices"], ref, final)

    btab = pd.DataFrame([{"baseline": k, "accuracy": pm(b[:, 0].mean(), b[:, 0].std()),
                          "macro-F1": pm(b[:, 1].mean(), b[:, 1].std())} for k, b in base.items()])
    ties = [core.fit_tie_rule(train.alive_diff.iloc[f], train.round_winner.iloc[f]) for f, _ in folds]
    wide = ab.assign(cell=[pm(a, s) for a, s in zip(ab.acc, ab.acc_sd)]).pivot(index="group", columns="model", values="cell")
    wide_f1 = ab.assign(cell=[pm(a, s) for a, s in zip(ab.f1, ab.f1_sd)]).pivot(index="group", columns="model", values="cell")
    ptab = pd.DataFrame({"model": on.index, "accuracy": [pm(a, s) for a, s in zip(on.acc, on.acc_sd)],
                         "macro-F1": [pm(a, s) for a, s in zip(on.f1, on.f1_sd)],
                         "best parameters": [", ".join(f"{k}={v}" for k, v in p.items()) for p in on.params]})
    ltab = lk.assign(accuracy=[pm(a, s) for a, s in zip(lk.acc, lk.acc_sd)]) \
        .pivot(index=["population", "model"], columns="scheme", values="accuracy")[list(SCHEMES)] \
        .rename(columns=SCHEMES).reindex(lk.population.unique(), level=0).reset_index()
    pops = lk.drop_duplicates("population")[["population", "rows", "rounds", "matches"]]

    text = f"""# Modelling

Generated by `python -m src.model`; do not edit by hand. Accuracy and macro-F1 are given as mean ± SD across the
5 cross-validation folds (SD with ddof 0, as reported by scikit-learn).

## Cross-validation setup (training part only)

Training part of the grouped hold-out: {len(train):,} rows, {train.match_id.nunique()} matches. Five folds from
`StratifiedGroupKFold(5, shuffle=True, random_state={core.SEED})` on `match_id`, stratified on the label, computed
once and shared by every baseline, model and feature group. No match is in the fit and validation part of a fold,
and no test row is in any fold. The test part is not used in this section.

{md(ftab)}

## Baselines in cross-validation

Majority class: `DummyClassifier(strategy="most_frequent")` fitted on each fold's fit part. Players-alive rule: the side
with more players alive wins; a tie goes to the majority winner among the fit part's tied rows (re-fitted per fold;
tie side per fold: {", ".join(ties)}).

{md(btab)}

Reference baseline (higher mean CV accuracy): **{ref}**.

## Feature-group ablation

Groups are cumulative: {"; ".join(f"`{g}` adds {len(c)} columns" for g, c in core.GROUPS.items())}.
Per model and group the table gives the best grid point by mean CV accuracy (grids as in `docs/plan.md` section 7;
best-of-grid is slightly optimistic, equally for every cell).

Accuracy:

{md(wide.reset_index())}

Macro-F1 (at the grid point with the best accuracy):

{md(wide_f1.reset_index())}

## Chosen feature group and models

Best pair: **{best.model}** with **{best.group}**, accuracy {pm(best.acc, best.acc_sd)}. One-standard-error rule on
{best.model}'s curve: smallest group with mean accuracy >= {best.acc:.3f} - {best.acc_sd:.3f}/sqrt(5) = {bar:.3f}.

Chosen feature group (used for every model): **{chosen}** ({len(core.group_cols(chosen))} columns).
Full group G6 for comparison: {", ".join(f"{m} {pm(a, s)}" for m, a, s in ab[ab.group == list(core.GROUPS)[-1]][["model", "acc", "acc_sd"]].values)}.

{md(ptab)}

Final best model (highest CV accuracy on the chosen group, unrounded:
{", ".join(f"{m} {a:.4f}" for m, a in on.acc.sort_values(ascending=False).items())}): **{final}**.
Differences in the third decimal are well inside one fold SD; the test part decides nothing about this choice.
Reference baseline: **{ref}**. These choices are fixed before the test part is evaluated.

## Leakage demonstration

A demonstration, not part of model selection, on training matches only. Each population is cross-validated with
three 5-fold schemes: random rows (`StratifiedKFold`), match-grouped (`StratifiedGroupKFold` on `match_id`) and
contiguous blocks of matches in file order (`GroupKFold` on 5 blocks, keeping neighbouring maps of one series
together). Fixed settings: RF(300 trees, min_samples_leaf 5), LR(C=1). The study subset uses group G6; all
snapshots use G6 + `time_left` + `bomb_planted` and drop the first row of each round (stale label) and the one row
with 6 players alive.

{md(pops)}

{md(ltab)}

{test_text(ev, test, ref, final, dacc, dbr)}
## Figures

{chr(10).join(f"- `figures/{f.name}`" for f in sorted(FIG.glob("fig*.png")) if f.name >= "fig06")}
"""
    REPORT.write_text(text)
    rf = lk[lk.model == "RF"].set_index(["population", "scheme"]).acc.round(3).to_dict()
    print(f"train rows {len(train)} folds {[len(v) for _, v in folds]} reference {ref} "
          f"best {best.model}/{best.group} {best.acc:.3f} chosen {chosen} final {final} leakage RF {rf}")
    prim = dacc[(dacc.a == final) & (dacc.b == ref)].iloc[0]
    print(f"test rows {len(test)} matches {test.match_id.nunique()} tie {ev['tie']} accuracy "
          f"{ {k: round(float(v), 3) for k, v in ev['point']['accuracy'].items()} } "
          f"{final}-{ref} {prim['diff']:+.3f} [{prim.lo:+.3f}, {prim.hi:+.3f}]")


if __name__ == "__main__":
    main()
