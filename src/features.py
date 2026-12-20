"""Feature evidence, training part only: removal of one concept at a time, grouped permutation importance,
logistic-regression coefficients, and the tied rounds by health and armor difference.
Run: python -m src.features  -> reports/features.md, reports/figures/fig20..fig23, reports/tables/*.csv.
Reads reports/tables/chosen.csv (written by python -m src.model); never reads test rows."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict, cross_validate

from src import core, model
from src.eda import FIG, ROOT, caption, md, save_table

REPORT = ROOT / "reports/features.md"
G6 = core.group_cols(list(core.GROUPS)[-1])
# Concept -> columns removed together in the removal experiment; a partition of all G6 columns.
REMOVAL = {
    "players alive": ["ct_players_alive", "t_players_alive", "alive_diff"],
    "health": ["ct_health", "t_health", "health_diff"],
    "armor": ["ct_armor", "t_armor", "armor_diff"],
    "helmets": ["ct_helmets", "t_helmets", "helmets_diff"],
    "defuse kits": ["ct_defuse_kits"],
    "weapons": [c for c in G6 if "_weapon_" in c],
    "grenades": [c for c in G6 if "_grenade_" in c],
    "money": ["ct_money", "t_money", "money_diff"],
    "score": ["ct_score", "t_score", "score_diff"],
    "map": ["map"],
}
MIN_CELL = 20  # tied-round cells with fewer rounds are not shown


def pm(m, s):
    return f"{m:.3f} ± {s:.3f}"


def removal(train, folds, on, names=("LR", "RF")):
    """CV accuracy of each model on all G6 columns and with one concept removed, with the paired fold difference to
    the full column set. Parameters are the chosen ones (tuned on the chosen group, not re-tuned here)."""
    rows = []
    for m in names:
        est = clone(model.MODELS[m][0]).set_params(**on.params[m])
        score = lambda cols: cross_validate(core.make_pipeline(clone(est), cols), train[cols], train.round_winner,
                                            cv=folds, n_jobs=None if m == "RF" else -1)["test_score"]
        full = score(G6)
        for concept, drop in {"nothing": [], **REMOVAL}.items():
            s = score([c for c in G6 if c not in drop]) if drop else full
            rows.append({"model": m, "removed": concept, "columns": len(drop), "acc": s.mean(), "acc_sd": s.std(),
                         "diff": (s - full).mean(), "diff_sd": (s - full).std()})
    return pd.DataFrame(rows)


def permute(X, cols, rng):
    """Copy of X whose `cols` are reordered by one shared row permutation, so the columns of a concept stay aligned."""
    out = X.copy()
    out[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
    return out


def grouped_importance(pipe, train, cols, folds, concepts, n_repeats=10):
    """Out-of-fold grouped permutation importance: per fold the pipeline is fitted on the fit part; then, per concept
    and repeat, all columns of the concept are permuted together in the validation part and the drop in validation
    accuracy is recorded. One row per (fold, concept, repeat)."""
    X, y = train[cols], train.round_winner.to_numpy()
    rng = np.random.default_rng(core.SEED)
    rows = []
    for k, (fit, val) in enumerate(folds):
        p = clone(pipe).fit(X.iloc[fit], y[fit])
        base = p.score(X.iloc[val], y[val])
        for concept, cc in concepts.items():
            for r in range(n_repeats):
                rows.append({"fold": k, "concept": concept, "repeat": r,
                             "drop": base - p.score(permute(X.iloc[val], cc, rng), y[val])})
    return pd.DataFrame(rows)


def sides(train, cols):
    """(CT column, T column, difference column) triples found in the data (difference == CT - T); a CT column
    without a T partner gives (CT column, None, None)."""
    out = []
    for ct in (c for c in cols if c.startswith("ct_")):
        t = "t_" + ct[3:]
        d = next((d for d in cols if d.endswith("_diff") and t in cols and (train[d] == train[ct] - train[t]).all()), None)
        out.append((ct, t if t in cols else None, d))
    return out


def lr_effects(pipe, train, cols):
    """Coefficients of the fitted logistic regression, signed toward a CT win: per column on the standardised scale
    (as fitted), and per side the identified effect of one SD of the raw value with the difference column folded in:
    b_ct*ct + b_t*t + b_d*(ct - t) = (b_ct + b_d)*ct + (b_t - b_d)*t."""
    lr, sc = pipe.named_steps["model"], pipe.named_steps["scale"]
    std = pd.Series(lr.coef_[0] * (1 if lr.classes_[1] == "CT" else -1), index=cols)
    sd = pd.Series(sc.scale_, index=cols)
    raw = std / sd
    rows = []
    for ct, t, d in sides(train, cols):
        bd = raw[d] if d else 0.0
        rows.append({"value": ct[3:], "side": "CT", "per_unit": raw[ct] + bd, "per_sd": (raw[ct] + bd) * sd[ct]})
        if t:
            rows.append({"value": ct[3:], "side": "T", "per_unit": raw[t] - bd, "per_sd": (raw[t] - bd) * sd[t]})
    return std.rename("coef").rename_axis("column").reset_index(), pd.DataFrame(rows)


def tied_grid(train, prob):
    """Rounds with equal players alive, by quintile of health_diff and of armor_diff: rounds, observed CT win share
    and mean predicted CT-win probability (`prob`: one out-of-fold probability per training row)."""
    t = train.assign(prob=prob, ct=train.round_winner == "CT")[train.alive_diff == 0]
    t = t.assign(health=pd.qcut(t.health_diff, 5, duplicates="drop"), armor=pd.qcut(t.armor_diff, 5, duplicates="drop"))
    return t.groupby(["health", "armor"], observed=False) \
        .agg(n=("ct", "size"), observed=("ct", "mean"), predicted=("prob", "mean")).reset_index()


def fig20(rm):
    t, full = rm[rm.removed != "nothing"], rm[rm.removed == "nothing"].set_index("model").acc_sd
    order = t[t.model == t.model.iloc[0]].sort_values("diff").removed.tolist()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.axvspan(-full.max(), full.max(), color="#EDEDED", zorder=0)
    ax.axvline(0, color=core.GRAY, lw=0.8, ls=":")
    for j, (m, s) in enumerate(t.groupby("model", sort=False)):
        yy = [len(order) - 1 - order.index(c) + (0.5 - j) * 0.3 for c in s.removed]
        ax.errorbar(s["diff"], yy, xerr=s.diff_sd, fmt=model.MARKERS[m], color=core.MODEL_COLORS[m], ms=5, capsize=0,
                    label=m)
    ax.set_yticks(range(len(order)), order[::-1], fontsize=7)
    ax.set(xlabel="CV accuracy without the concept minus with all columns (paired by fold)")
    ax.legend(fontsize=7, loc="upper right")
    worst = t.loc[t["diff"].idxmin()]
    within = int((t["diff"].abs() < t.model.map(full)).sum())
    ax.set_title(f"Removing {worst.removed} costs {worst.model} most ({worst['diff']:+.3f}); {within} of {len(t)} removals "
                 f"move\nCV accuracy by less than one fold SD of the full model", loc="left")
    caption(fig, f"Training part only, shared folds, all {len(G6)} G6 columns as the full set. Dots: mean paired fold "
            "difference; bars: ±1 SD\nof the 5 differences. Gray band: ±1 fold SD of the full model (the larger of the two).")
    fig.savefig(FIG / "fig20_removal.png")
    plt.close(fig)


def fig21(imp):
    order = imp[imp.model == imp.model.iloc[0]].sort_values("drop", ascending=False).concept.tolist()
    fig, ax = plt.subplots(figsize=(6.5, 0.9 + 0.38 * len(order)))
    ax.axvline(0, color=core.GRAY, lw=0.8, ls=":")
    for j, (m, s) in enumerate(imp.groupby("model", sort=False)):
        yy = [len(order) - 1 - order.index(c) + (0.5 - j) * 0.3 for c in s.concept]
        ax.errorbar(s["drop"], yy, xerr=s.drop_sd, fmt=model.MARKERS[m], color=core.MODEL_COLORS[m], ms=5, capsize=0,
                    label=m)
    ax.set_yticks(range(len(order)), order[::-1], fontsize=7)
    ax.set(xlabel="Drop in validation accuracy when the concept's columns are permuted together")
    ax.legend(fontsize=7, loc="lower right")
    top = imp.loc[imp.groupby("model", sort=False)["drop"].idxmax()]
    ax.set_title("; ".join(f"{r.model} leans most on {r.concept} ({r.drop:+.3f})" for r in top.itertuples())
                 + "\n(predictive association in the model, not an effect)", loc="left")
    caption(fig, "Training part only, out-of-fold on the shared folds, 10 repeats per fold. Dots: mean; bars: ±1 SD of the "
            "5 fold means.")
    fig.savefig(FIG / "fig21_grouped_importance.png")
    plt.close(fig)


def fig22(coef, eff):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.2))
    c = coef.iloc[::-1]
    a.barh(c.column, c.coef, color=core.GRAY, height=0.6)
    a.axvline(0, color="#555555", lw=0.8)
    a.tick_params(axis="y", labelsize=7)
    a.set_title("As fitted (not identified one by one)", fontsize=8, loc="left")
    a.set(xlabel="Coefficient per SD, toward a CT win")
    values = list(dict.fromkeys(eff.value))[::-1]
    for side, face in (("CT", core.MODEL_COLORS["LR"]), ("T", "white")):
        s = eff[eff.side == side]
        b.plot(s.per_sd, [values.index(v) for v in s.value], "o", color=core.MODEL_COLORS["LR"], mfc=face, ms=6,
               label=f"{side} side")
    b.axvline(0, color="#555555", lw=0.8)
    b.set_yticks(range(len(values)), values, fontsize=7)
    b.set_title("Identified effect of each side's value", fontsize=8, loc="left")
    b.set(xlabel="Change in CT log-odds per SD of the value", ylim=(-0.6, len(values) - 0.4))
    b.legend(fontsize=7, loc="lower right")
    top = eff.loc[eff.per_sd.abs().idxmax()]
    fig.suptitle(f"Logistic regression: one SD more {top.value} on the {top.side} side moves the CT log-odds by "
                 f"{top.per_sd:+.2f},\nthe largest of the {len(eff)} identified effects (association, not effect)",
                 x=0.02, ha="left", fontsize=10)
    caption(fig, "Training part only, chosen group. The difference columns equal CT minus T, so the three coefficients of "
            "a value are not\nidentified one by one (left); folding the difference into both sides gives the identified "
            "effects (right).")
    fig.savefig(FIG / "fig22_lr_coefficients.png")
    plt.close(fig)


def fig23(grid):
    label = lambda iv: f"{iv.left:.0f} to {iv.right:.0f}"
    shown = grid.assign(observed=grid.observed.where(grid.n >= MIN_CELL), predicted=grid.predicted.where(grid.n >= MIN_CELL))
    n = grid.pivot(index="health", columns="armor", values="n")
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.3), sharey=True)
    for ax, col, title in zip(axes, ("observed", "predicted"), ("Observed CT win share", "Mean predicted CT probability")):
        m = shown.pivot(index="health", columns="armor", values=col)
        ax.imshow(m.to_numpy(float), cmap="Blues", vmin=0, vmax=1, origin="lower", aspect="auto")
        for (i, j), v in np.ndenumerate(m.to_numpy(float)):
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0%}" + (f"\nn={n.iloc[i, j]}" if col == "observed" else ""), ha="center", va="center",
                        fontsize=7, color="white" if v > 0.6 else "black")
        ax.set_xticks(range(m.shape[1]), [label(iv) for iv in m.columns], fontsize=6, rotation=30, ha="right")
        ax.set_yticks(range(m.shape[0]), [label(iv) for iv in m.index], fontsize=6)
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_xlabel("Armor difference (quintiles)")
        ax.grid(False)
    axes[0].set_ylabel("Health difference (quintiles)")
    s = shown.dropna(subset="observed")
    lo, hi = s.loc[s.observed.idxmin()], s.loc[s.observed.idxmax()]
    gap = np.average((s.observed - s.predicted).abs(), weights=s.n)
    fig.suptitle(f"With players alive tied, CT wins from {lo.observed:.0%} to {hi.observed:.0%} of rounds across health "
                 f"and armor cells;\nthe out-of-fold prediction is off by {gap:.1%} on average", x=0.02, ha="left",
                 fontsize=10)
    caption(fig, f"Training part only: {grid.n.sum():,} rounds with equal players alive. Cells with fewer than {MIN_CELL} "
            "rounds are blank.\nDifferences are CT minus T. Prediction: logistic regression, out-of-fold on the shared "
            "match-grouped folds;\nmean absolute gap weighted by rounds.")
    fig.savefig(FIG / "fig23_tied_grid.png")
    plt.close(fig)
    return lo, hi, gap


def main():
    core.style()
    _, train, _, folds = core.splits()
    on = model.chosen()
    cols = core.group_cols(on.group["LR"])
    assert sorted(c for v in REMOVAL.values() for c in v) == sorted(G6)

    rm = removal(train, folds, on)
    lr = model.build("LR", on).fit(train[cols], train.round_winner)
    coef, eff = lr_effects(lr, train, cols)
    prob = cross_val_predict(model.build("LR", on), train[cols], train.round_winner, cv=folds, method="predict_proba")
    grid = tied_grid(train, prob[:, list(lr.classes_).index("CT")])
    for name, t in (("group_removal", rm), ("lr_coefficients", coef), ("lr_effects", eff),
                    ("tied_grid", grid.astype({"health": str, "armor": str}))):
        save_table(t, name)
    fig20(rm)
    fig22(coef, eff)
    lo, hi, gap = fig23(grid)

    if core.CONCEPTS:
        assert sorted(c for v in core.CONCEPTS.values() for c in v) == sorted(cols), "CONCEPTS must partition the group"
        raw = pd.concat([grouped_importance(model.build(m, on), train, cols, folds, core.CONCEPTS).assign(model=m)
                         for m in dict.fromkeys(["LR", on.acc.idxmax()])], ignore_index=True)
        by_fold = raw.groupby(["model", "concept", "fold"], sort=False)["drop"].mean().reset_index()
        imp = by_fold.groupby(["model", "concept"], sort=False)["drop"].agg(drop="mean", drop_sd=lambda v: v.std(ddof=0)) \
            .reset_index()
        save_table(imp, "grouped_importance")
        fig21(imp)
        itab = imp.assign(cell=[f"{a:+.4f} ± {b:.4f}" for a, b in zip(imp["drop"], imp.drop_sd)],
                          columns=imp.concept.map(lambda c: ", ".join(core.CONCEPTS[c]))) \
            .pivot(index=["concept", "columns"], columns="model", values="cell").loc[list(core.CONCEPTS)].reset_index()
        importance = f"""Per fold the model is fitted on the fit part; then all columns of one concept are permuted together (one row
permutation, so the columns stay aligned) in the validation part and the drop in validation accuracy is recorded
(10 repeats per fold; mean ± SD of the 5 fold means). Models: {" and ".join(imp.model.unique())} (logistic regression and
the model with the highest CV accuracy). `figures/fig21_grouped_importance.png`, `tables/grouped_importance.csv`.

{md(itab)}"""
    else:
        importance = "Skipped: `core.CONCEPTS` is empty, so no concepts are defined and fig21 is not drawn."

    full = rm[rm.removed == "nothing"].set_index("model")
    rtab = rm.assign(cell=[pm(a, b) if c == "nothing" else f"{pm(a, b)} ({d:+.3f} ± {e:.3f})"
                           for a, b, c, d, e in zip(rm.acc, rm.acc_sd, rm.removed, rm["diff"], rm.diff_sd)]) \
        .pivot(index=["removed", "columns"], columns="model", values="cell").loc[["nothing", *REMOVAL]].reset_index()
    t = rm[rm.removed != "nothing"]
    worst = t.loc[t.groupby("model", sort=False)["diff"].idxmin()]
    ctab = coef.assign(coef=coef.coef.map("{:+.3f}".format)).rename(columns={"coef": "coefficient per SD, toward CT"})
    etab = eff.assign(per_unit=eff.per_unit.map("{:+.4f}".format), per_sd=eff.per_sd.map("{:+.3f}".format)) \
        .rename(columns={"per_unit": "CT log-odds per unit", "per_sd": "CT log-odds per SD"})
    gtab = grid.assign(health=grid.health.astype(str), armor=grid.armor.astype(str),
                       observed=[f"{v:.3f}" if k >= MIN_CELL else "-" for v, k in zip(grid.observed, grid.n)],
                       predicted=[f"{v:.3f}" if k >= MIN_CELL else "-" for v, k in zip(grid.predicted, grid.n)])

    REPORT.write_text(f"""# Feature evidence

Generated by `python -m src.features`; do not edit by hand. Everything here uses the training part and its 5
shared match-grouped folds; no test row is read. All statements are about predictive association in a model, not
about the effect of the game state on the outcome.

## Removing one concept at a time

The cumulative ablation of `reports/model.md` adds groups in a fixed order, so a group that is added late can only
show what the earlier groups did not already carry. Here every model starts from all {len(G6)} G6 columns and one
concept (raw columns together with their difference column) is removed; the order plays no role. Parameters are
the chosen ones ({", ".join(f"{m}: {on.params[m]}" for m in full.index)}), not re-tuned. Cells: CV accuracy, and in
parentheses the paired fold difference to the full set (mean ± SD of the 5 differences).
`figures/fig20_removal.png`, `tables/group_removal.csv`.

{md(rtab)}

Most costly removal: {"; ".join(f"{r.model}: {r.removed} ({r['diff']:+.3f} ± {r.diff_sd:.3f})" for _, r in worst.iterrows())}.
{int((t["diff"].abs() < t.model.map(full.acc_sd)).sum())} of the {len(t)} removals change CV accuracy by less than
one fold SD of the full model ({", ".join(f"{m} {s:.3f}" for m, s in full.acc_sd.items())}).

## Grouped permutation importance

{importance}

## Logistic-regression coefficients

Logistic regression at its chosen parameters, fitted on the whole training part with the {len(cols)} standardised
columns of `{on.group["LR"]}`; signs are toward a CT win. `figures/fig22_lr_coefficients.png`,
`tables/lr_coefficients.csv`, `tables/lr_effects.csv`.

{md(ctab)}

The difference columns are exact linear combinations (`alive_diff = ct_players_alive - t_players_alive`, likewise
health, armor and helmets), so the three coefficients of one value are not identified one by one; only the L2
penalty fixes how the weight is spread over them. What is identified is the effect of each side's value with the
difference column folded in, `(b_ct + b_diff)` for the CT value and `(b_t - b_diff)` for the T value:

{md(etab)}

## Tied rounds

Rounds of the training part with equal players alive ({grid.n.sum():,}), by quintile of the health difference and of
the armor difference. Observed: CT win share. Predicted: mean out-of-fold CT-win probability of logistic regression
on the shared folds. Cells with fewer than {MIN_CELL} rounds are not reported. `figures/fig23_tied_grid.png`,
`tables/tied_grid.csv`.

{md(gtab)}

Observed CT win share ranges from {lo.observed:.3f} (health {lo.health}, armor {lo.armor}, n={lo.n}) to
{hi.observed:.3f} (health {hi.health}, armor {hi.armor}, n={hi.n}). Mean absolute gap between observed share and mean
predicted probability, weighted by rounds: {gap:.3f}.
""")
    print(f"worst removal {worst[['model', 'removed', 'diff']].round(4).values.tolist()} tied range "
          f"{lo.observed:.3f}-{hi.observed:.3f} gap {gap:.4f} concepts {list(core.CONCEPTS)}")


if __name__ == "__main__":
    main()
