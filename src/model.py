"""Model selection by match-grouped cross-validation on the training part, and the leakage demonstration.
Run: python -m src.model  -> reports/model.md, reports/figures/fig06, fig07. The test rows are not used here."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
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


def main():
    core.style()
    df = core.add_ids(core.load())
    core.validate(df)
    df = core.add_diffs(df)
    sub = core.study(df)
    tr_idx, _ = core.holdout(sub)  # the test positions are not used in this script
    train = sub.iloc[tr_idx]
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

## Figures

- `figures/fig06_ablation.png`
- `figures/fig07_leakage.png`
"""
    REPORT.write_text(text)
    rf = lk[lk.model == "RF"].set_index(["population", "scheme"]).acc.round(3).to_dict()
    print(f"train rows {len(train)} folds {[len(v) for _, v in folds]} reference {ref} "
          f"best {best.model}/{best.group} {best.acc:.3f} chosen {chosen} final {final} leakage RF {rf}")


if __name__ == "__main__":
    main()
