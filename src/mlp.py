"""Training analysis of the chosen MLP, training part only: loss and accuracy per epoch on the shared folds, spread
across seeds, and an ablation of depth, width, L2 penalty and epoch budget.
Run: python -m src.mlp  -> reports/mlp.md, reports/figures/fig13..fig14, reports/tables/mlp_*.csv.
Reads reports/tables/chosen.csv and cv_grid.csv (written by python -m src.model); never reads test rows."""
import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss
from sklearn.model_selection import cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from torch import nn

from src import core, model
from src.eda import FIG, ROOT, TAB, caption, md, save_table

REPORT = ROOT / "reports/mlp.md"
CLASSES = ["CT", "T"]
EPOCHS = 200  # length of the epoch curves; the grid of src/model.py stops at 100
SEEDS = range(core.SEED, core.SEED + 5)
OFF_SCALE = 0.05  # a variant further than this from the chosen network is written into fig14, not drawn
TORCH_EPOCHS = 60
TORCH_VARIANTS = {"plain": (False, 0.0), "dropout 0.3": (False, 0.3), "batch norm": (True, 0.0),
                  "batch norm + dropout 0.3": (True, 0.3)}  # name -> (batch normalisation, dropout probability)
COLS = ["fold", "epoch", "train_loss", "val_loss", "train_acc", "val_acc"]


def pm(m, s):
    return f"{m:.3f} ± {s:.3f}"


def epoch_curves(X, y, folds, params, epochs, seed):
    """Log-loss and accuracy on the fit and the validation part of every fold after each epoch (one partial_fit
    call is one pass over the fit part). The scaler is fitted on the fit part only."""
    X, y = np.asarray(X, float), np.asarray(y)
    rows = []
    for k, (fit, val) in enumerate(folds):
        sc = StandardScaler().fit(X[fit])
        parts = {"train": (sc.transform(X[fit]), y[fit]), "val": (sc.transform(X[val]), y[val])}
        net = MLPClassifier(**params, random_state=seed)
        for e in range(1, epochs + 1):
            net.partial_fit(*parts["train"], classes=CLASSES)
            row = {"fold": k, "epoch": e}
            for part, (Xp, yp) in parts.items():
                p = net.predict_proba(Xp)
                row[f"{part}_loss"] = log_loss(yp, p, labels=CLASSES)
                row[f"{part}_acc"] = (net.classes_[p.argmax(1)] == yp).mean()
            rows.append(row)
    return pd.DataFrame(rows)[COLS]


def torch_net(n_in, hidden, batch_norm, dropout):
    """Linear -> [BatchNorm] -> ReLU -> [Dropout] for every hidden layer, then one logit for a CT win."""
    layers, a = [], n_in
    for b in hidden:
        layers += [nn.Linear(a, b)] + [nn.BatchNorm1d(b)] * batch_norm + [nn.ReLU()] + [nn.Dropout(dropout)] * (dropout > 0)
        a = b
    return nn.Sequential(*layers, nn.Linear(a, 1))


def torch_curves(X, y, folds, hidden, batch_norm, dropout, epochs, seed):
    """The table of epoch_curves for a PyTorch network (Adam, learning rate 0.001, batches of 200, binary
    cross-entropy, no weight decay). Both parts are scored in evaluation mode: dropout off, batch normalisation
    with its running statistics."""
    X, t = np.asarray(X, float), torch.tensor(np.asarray(y) == "CT", dtype=torch.float32)
    loss_fn, rows = nn.BCEWithLogitsLoss(), []
    for k, (fit, val) in enumerate(folds):
        torch.manual_seed(seed)
        sc = StandardScaler().fit(X[fit])
        parts = {p: (torch.tensor(sc.transform(X[i]), dtype=torch.float32), t[i]) for p, i in (("train", fit), ("val", val))}
        net = torch_net(X.shape[1], hidden, batch_norm, dropout)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        Xf, yf = parts["train"]
        for e in range(1, epochs + 1):
            net.train()
            for idx in torch.randperm(len(Xf)).split(200):
                if len(idx) > 1:  # batch normalisation cannot train on a single row
                    opt.zero_grad()
                    loss_fn(net(Xf[idx]).squeeze(1), yf[idx]).backward()
                    opt.step()
            net.eval()
            row = {"fold": k, "epoch": e}
            with torch.no_grad():
                for part, (Xp, yp) in parts.items():
                    z = net(Xp).squeeze(1)
                    row[f"{part}_loss"] = loss_fn(z, yp).item()
                    row[f"{part}_acc"] = ((z > 0).float() == yp).float().mean().item()
            rows.append(row)
    return pd.DataFrame(rows)[COLS]


def torch_ablation(train, cols, folds, hidden):
    """Epoch curves of every TORCH_VARIANTS network and, per variant, the epoch with the lowest mean validation
    loss, the validation accuracy there (paired by fold with the plain network) and the gap between validation
    and fit-part loss at the last epoch."""
    cur = pd.concat([torch_curves(train[cols], train.round_winner, folds, hidden, bn, p, TORCH_EPOCHS, core.SEED)
                     .assign(variant=v) for v, (bn, p) in TORCH_VARIANTS.items()], ignore_index=True)
    mean, rows, ref = cur.groupby(["variant", "epoch"], sort=False).val_loss.mean(), [], None
    for v in TORCH_VARIANTS:
        t = cur[cur.variant == v]
        e = int(mean[v].idxmin())
        at, end = t[t.epoch == e].set_index("fold"), t[t.epoch == TORCH_EPOCHS]
        ref = at.val_acc if ref is None else ref
        rows.append({"variant": v, "best_epoch": e, "val_loss": at.val_loss.mean(), "acc": at.val_acc.mean(),
                     "acc_sd": at.val_acc.std(ddof=0), "diff": (at.val_acc - ref).mean(),
                     "diff_sd": (at.val_acc - ref).std(ddof=0), "end_gap": (end.val_loss - end.train_loss).mean()})
    return cur, pd.DataFrame(rows)


def cv_acc(pipe, train, cols, folds):
    """Validation accuracy of one pipeline on each shared fold."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # max_iter is the deliberate epoch budget
        return cross_validate(pipe, train[cols], train.round_winner, cv=folds)["test_score"]


def seeds(train, cols, folds, on):
    """CV accuracy of the chosen network for five seeds (weight initialisation and batch order)."""
    s = {seed: cv_acc(model.build("MLP", on, random_state=seed), train, cols, folds) for seed in SEEDS}
    return pd.DataFrame({"seed": list(s), "acc": [v.mean() for v in s.values()],
                         "fold_sd": [v.std() for v in s.values()]})


def variants(on):
    """Label -> (model name, parameters overriding the chosen ones). The first entry is the chosen network."""
    alpha, hidden = on.params["MLP"]["alpha"], model.MODELS["MLP"][0].hidden_layer_sizes
    return {f"chosen {hidden}": ("MLP", {}),
            "one hidden layer (64)": ("MLP", {"hidden_layer_sizes": (64,)}),
            "two hidden layers (64, 32)": ("MLP", {"hidden_layer_sizes": (64, 32)}),
            "wider (128, 64, 32)": ("MLP", {"hidden_layer_sizes": (128, 64, 32)}),
            "no L2 penalty (alpha 0)": ("MLP", {"alpha": 0}),
            f"alpha x 10 ({alpha * 10:g})": ("MLP", {"alpha": alpha * 10}),
            f"alpha x 100 ({alpha * 100:g})": ("MLP", {"alpha": alpha * 100}),
            f"{EPOCHS} epochs": ("MLP", {"max_iter": EPOCHS}),
            "logistic regression": ("LR", {})}


def ablation(train, cols, folds, on):
    """CV accuracy of every variant on the shared folds and its paired fold difference to the chosen network."""
    acc = {k: cv_acc(model.build(m, on, **o), train, cols, folds) for k, (m, o) in variants(on).items()}
    ref = next(iter(acc.values()))
    return pd.DataFrame([{"variant": k, "acc": v.mean(), "acc_sd": v.std(), "diff": (v - ref).mean(),
                          "diff_sd": (v - ref).std()} for k, v in acc.items()])


def fig13(m, s, e, best):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9))
    for ax, kind, label in zip(axes, ("loss", "acc"), ("Log-loss", "Accuracy")):
        for part, color, name in (("train", core.GRAY, "fit part"), ("val", core.MODEL_COLORS["MLP"], "validation part")):
            c = f"{part}_{kind}"
            ax.plot(m.index, m[c], color=color, lw=1.2, label=name)
            ax.fill_between(m.index, m[c] - s[c], m[c] + s[c], color=color, alpha=0.2, lw=0)
        ax.axvline(e, color="#555555", lw=0.8, ls=":")
        ax.set(xscale="log", xlabel="Epoch (log scale)", ylabel=label)
    axes[0].legend(fontsize=7, loc="upper right")
    gap = m.train_acc - m.val_acc
    fig.suptitle(f"Validation loss is lowest at epoch {best} ({m.val_loss[best]:.4f}; {m.val_loss[e]:.4f} at the chosen "
                 f"{e});\nfit-part minus validation accuracy is {gap[e]:+.3f} at epoch {e} and {gap[EPOCHS]:+.3f} at epoch "
                 f"{EPOCHS}", x=0.02, ha="left", fontsize=10)
    caption(fig, "Training part only, shared match-grouped folds. Lines: mean of the 5 folds; bands: ±1 SD. "
            f"Dotted line: the chosen {e} epochs.")
    fig.savefig(FIG / "fig13_mlp_curves.png")
    plt.close(fig)


def fig14(ab):
    sd, t = ab.acc_sd[0], ab.iloc[1:].iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ax.axvspan(-sd, sd, color="#EDEDED", zorder=0)
    ax.axvline(0, color=core.GRAY, lw=0.8, ls=":")
    for yi, r in enumerate(t.itertuples()):
        if abs(r.diff) > OFF_SCALE:
            ax.text(0, yi, f"off scale: {r.diff:+.3f} (accuracy {r.acc:.3f})", fontsize=7, color="#555555",
                    ha="center", va="center")
        else:
            color = core.MODEL_COLORS["LR" if r.variant == "logistic regression" else "MLP"]
            ax.errorbar(r.diff, yi, xerr=r.diff_sd, fmt="o", color=color, ms=5, capsize=0)
    ax.set_yticks(range(len(t)), t.variant, fontsize=7)
    ax.set(xlabel="CV accuracy minus the chosen network (paired by fold)", ylim=(-0.6, len(t) - 0.4))
    d = t["diff"].abs()
    k = d.idxmax()
    ax.set_title(f"Largest change: {t.variant[k]} ({t['diff'][k]:+.3f}, {d[k] / sd:.1f} fold SDs of the chosen network);\n"
                 f"every other variant stays within {d.drop(k).max() / sd:.1f} fold SDs", loc="left")
    caption(fig, "Training part only, shared folds. Dots: mean paired fold difference; bars: ±1 SD of the 5 differences.\n"
            f"Gray band: ±1 fold SD of the chosen network ({sd:.3f}).")
    fig.savefig(FIG / "fig14_mlp_ablation.png")
    plt.close(fig)


def fig25(cur, tab, refs):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.1))
    color, m = core.MODEL_COLORS["MLP"], cur.groupby(["variant", "epoch"], sort=False)[["train_loss", "val_loss"]].mean()
    for v, ls in zip(TORCH_VARIANTS, ("-", "--", ":", "-.")):
        a.plot(m.loc[v].index, m.loc[v].val_loss, color=color, lw=1.3, ls=ls, label=v)
        a.plot(m.loc[v].index, m.loc[v].train_loss, color=core.GRAY, lw=0.9, ls=ls)
    a.set(xlabel="Epoch", ylabel="Log-loss")
    a.legend(fontsize=6.5, loc="upper right")
    yy = np.arange(len(tab))[::-1]
    b.errorbar(tab.acc, yy, xerr=tab.acc_sd, fmt="o", color=color, ms=5, capsize=0)
    for name, v in refs.items():
        b.axvline(v, color=core.MODEL_COLORS[name], lw=0.9, ls=":")
        b.text(v, len(tab) - 0.45, name, fontsize=6.5, color=core.MODEL_COLORS[name], ha="center", va="bottom")
    b.set_yticks(yy, [f"{v}\n(epoch {e})" for v, e in zip(tab.variant, tab.best_epoch)], fontsize=6.5)
    b.set(xlabel="Validation accuracy at the best epoch", ylim=(-0.6, len(tab) - 0.2))
    gap = tab.set_index("variant").end_gap
    fig.suptitle(f"Dropout and batch norm move validation accuracy by at most {tab['diff'].abs().max():.3f} "
                 f"(fold SD {tab.acc_sd[0]:.3f});\nvalidation minus fit-part loss at epoch {TORCH_EPOCHS}: "
                 + ", ".join(f"{g:+.3f} {v}" for v, g in gap.items() if "+" not in v) + f", {gap.iloc[-1]:+.3f} both",
                 x=0.02, ha="left", fontsize=9.5)
    caption(fig, "Training part only, shared folds, PyTorch networks 64-32-16. Left: mean of the 5 folds; colour: validation "
            "part, gray: fit part.\nRight: mean ± 1 SD at the epoch with the lowest mean validation loss; dotted lines: "
            "CV accuracy of the\nscikit-learn MLP and of logistic regression.")
    fig.savefig(FIG / "fig25_mlp_dropout_batchnorm.png")
    plt.close(fig)


def main():
    core.style()
    torch.set_num_threads(1)  # one thread and fixed seeds: the same numbers on every run
    torch.use_deterministic_algorithms(True)
    _, train, _, folds = core.splits()
    on = model.chosen()
    cols = core.group_cols(on.group["MLP"])
    net, e = model.MODELS["MLP"][0], on.params["MLP"]["max_iter"]
    params = {k: v for k, v in {**net.get_params(), **on.params["MLP"]}.items() if k not in ("max_iter", "random_state")}

    cur = epoch_curves(train[cols], train.round_winner, folds, params, EPOCHS, core.SEED)
    g = cur.drop(columns="fold").groupby("epoch")
    m, s = g.mean(), g.std(ddof=0)
    best = int(m.val_loss.idxmin())
    sd_tab, ab = seeds(train, cols, folds, on), ablation(train, cols, folds, on)
    tcur, ttab = torch_ablation(train, cols, folds, net.hidden_layer_sizes)
    for name, t in (("mlp_curves", cur), ("mlp_seeds", sd_tab), ("mlp_ablation", ab), ("mlp_torch_curves", tcur),
                    ("mlp_torch_ablation", ttab)):
        save_table(t, name)
    fig13(m, s, e, best)
    fig14(ab)
    fig25(tcur, ttab, {"MLP": on.acc["MLP"], "LR": on.acc["LR"]})
    ttab_md = pd.DataFrame({"network": ttab.variant, "best epoch": ttab.best_epoch,
                            "validation log-loss": ttab.val_loss.map("{:.4f}".format),
                            "validation accuracy": [pm(a, b) for a, b in zip(ttab.acc, ttab.acc_sd)],
                            "difference to plain (paired)": [f"{a:+.3f} ± {b:.3f}" for a, b in zip(ttab["diff"], ttab.diff_sd)],
                            f"validation minus fit loss, epoch {TORCH_EPOCHS}": ttab.end_gap.map("{:+.4f}".format)})

    sizes = (len(cols), *net.hidden_layer_sizes, 1)
    grid = pd.read_csv(TAB / "cv_grid.csv").query("model == 'MLP'")
    grid = grid.join(pd.DataFrame(grid.params.map(json.loads).tolist(), index=grid.index))
    gtab = grid.assign(cell=[pm(a, b) for a, b in zip(grid.acc, grid.acc_sd)]) \
        .pivot(index="alpha", columns="max_iter", values="cell").rename(columns=lambda c: f"{c} epochs").reset_index()
    ctab = pd.DataFrame([{"epoch": i, "fit log-loss": pm(m.train_loss[i], s.train_loss[i]),
                          "validation log-loss": pm(m.val_loss[i], s.val_loss[i]),
                          "fit accuracy": pm(m.train_acc[i], s.train_acc[i]),
                          "validation accuracy": pm(m.val_acc[i], s.val_acc[i])}
                         for i in sorted({1, 5, 10, 20, e, 100, EPOCHS, best})])
    stab = sd_tab.assign(accuracy=[pm(a, b) for a, b in zip(sd_tab.acc, sd_tab.fold_sd)])[["seed", "accuracy"]]
    atab = pd.DataFrame({"variant": ab.variant, "CV accuracy": [pm(a, b) for a, b in zip(ab.acc, ab.acc_sd)],
                         "difference to chosen (paired)": [f"{a:+.3f} ± {b:.3f}" for a, b in zip(ab["diff"], ab.diff_sd)]})
    d = ab["diff"].iloc[1:].abs()
    lr = ab[ab.variant == "logistic regression"].iloc[0]

    REPORT.write_text(f"""# MLP training analysis

Generated by `python -m src.mlp`; do not edit by hand. Everything here uses the training part and its 5 shared
match-grouped folds; no test row is read. Accuracy is mean ± SD across the folds (ddof 0).

## Network

`MLPClassifier` of scikit-learn on the {len(cols)} standardised columns of `{on.group["MLP"]}`: layers
{" - ".join(map(str, sizes))} ({sum((a + 1) * b for a, b in zip(sizes, sizes[1:])):,} weights and biases),
{net.activation} units, logistic output, cross-entropy loss with an L2 penalty `alpha`, optimiser {net.solver}
(learning rate {net.learning_rate_init}, batches of {min(200, min(len(f) for f, _ in folds))} rounds, reshuffled every epoch).
This implementation has no dropout and no batch normalisation; the L2 penalty and the number of epochs are its
only regularisers. Dropout and batch normalisation are examined with a PyTorch network in the last section.

## How the number of epochs was chosen

The number of epochs (`max_iter`) is a grid parameter, tuned with `alpha` on the shared folds in `src/model.py`.
`early_stopping=True` is not used: it holds out a random 10 % of the rows, so rounds of one match would be on both
sides of that split and the stopping point would be chosen on leaked rounds. CV accuracy of the grid:

{md(gtab)}

Chosen: {", ".join(f"`{k}={v}`" for k, v in on.params["MLP"].items())} (CV accuracy {pm(on.acc["MLP"], on.acc_sd["MLP"])},
mean fit-part accuracy {on.train_acc["MLP"]:.3f}).

## Loss and accuracy per epoch

One network per fold with the chosen `alpha`, trained for {EPOCHS} epochs (seed {core.SEED}); both parts are scored
after every epoch. `figures/fig13_mlp_curves.png`, `tables/mlp_curves.csv`.

{md(ctab)}

The mean validation loss is lowest at epoch {best} ({m.val_loss[best]:.4f}); at the chosen {e} epochs it is
{m.val_loss[e]:.4f}, a difference of {m.val_loss[e] - m.val_loss[best]:.4f} against a fold SD of {s.val_loss[e]:.4f}.
Fit-part accuracy minus validation accuracy is {m.train_acc[e] - m.val_acc[e]:+.3f} at epoch {e} and
{m.train_acc[EPOCHS] - m.val_acc[EPOCHS]:+.3f} at epoch {EPOCHS}.

## Seeds

The chosen network refitted on the shared folds with {len(SEEDS)} seeds (weight initialisation and batch order).
`tables/mlp_seeds.csv`.

{md(stab)}

SD of the mean CV accuracy across seeds: {sd_tab.acc.std(ddof=0):.4f} (range {sd_tab.acc.min():.3f} to
{sd_tab.acc.max():.3f}); mean SD across folds: {sd_tab.fold_sd.mean():.4f}. Logistic regression on the same folds:
{pm(lr.acc, lr.acc_sd)}.

## Ablation

Each variant changes one setting of the chosen network and is scored on the same folds, so its difference to the
chosen network is paired by fold (mean ± SD of the 5 differences). `figures/fig14_mlp_ablation.png`,
`tables/mlp_ablation.csv`.

{md(atab)}

Largest absolute difference: {ab.variant[d.idxmax()]} ({ab["diff"][d.idxmax()]:+.3f}); every other variant differs
by at most {d.drop(d.idxmax()).max():.3f}, against a fold SD of {ab.acc_sd[0]:.3f} for the chosen network.
Logistic regression minus the chosen network: {lr["diff"]:+.3f} ± {lr.diff_sd:.3f}.

## Dropout and batch normalisation (PyTorch)

The evaluated MLP stays the scikit-learn network above. To see what the two regularisers it lacks would do on this
data, the same {" - ".join(map(str, sizes))} network is trained in PyTorch {len(TORCH_VARIANTS)} times on the shared
folds: plain, with dropout, with batch normalisation, and with both (Adam, learning rate 0.001, batches of 200,
binary cross-entropy, no weight decay, {TORCH_EPOCHS} epochs, seed {core.SEED}). Each hidden layer is
`Linear -> [BatchNorm] -> ReLU -> [Dropout]`.

- Dropout sets each hidden unit to zero with probability p during training and rescales the others by 1/(1 - p),
  so the network cannot rely on single units; at prediction time all units are used.
- Batch normalisation replaces a layer's pre-activation z by gamma * (z - mean_B) / sqrt(var_B + eps) + beta, with
  mean and variance taken over the batch B during training (running averages at prediction time) and gamma, beta
  learned. It keeps the scale of each layer's input stable while the earlier layers change.

For every network the epoch with the lowest mean validation loss is taken (best of {TORCH_EPOCHS}, equally
optimistic for all four); differences are paired by fold with the plain network.
`figures/fig25_mlp_dropout_batchnorm.png`, `tables/mlp_torch_ablation.csv`, `tables/mlp_torch_curves.csv`.

{md(ttab_md)}

Largest absolute difference to the plain network: {ttab["diff"].abs().max():.3f}, against a fold SD of
{ttab.acc_sd[0]:.3f}. For comparison, CV accuracy of the scikit-learn MLP is {on.acc["MLP"]:.3f} and of logistic
regression {on.acc["LR"]:.3f}.
""")
    print(f"MLP {on.params['MLP']} best val-loss epoch {best} seeds SD {sd_tab.acc.std(ddof=0):.4f} "
          f"LR - MLP {lr['diff']:+.4f}")


if __name__ == "__main__":
    main()
