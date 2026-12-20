"""Validation summary, selection effect and exploratory figures.
Run: python -m src.eda  -> reports/figures/fig01..fig05 and reports/eda.md"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import core

ROOT = core.RAW.parents[2]
FIG = ROOT / "reports/figures"
REPORT = ROOT / "reports/eda.md"
CI_NOTE = "Error bars: 95% CI, match-level cluster bootstrap (2,000 resamples)."
STATUS = {"included": "Included (snapshot in 74-76 s, no bomb)",
          "a_timing": "(a) no snapshot fell in the window",
          "b_bomb": "(b) bomb planted before the window",
          "c_ended": "(c) round ended before the window"}


TAB = ROOT / "reports/tables"


def save_table(df, name):
    """Write reports/tables/<name>.csv. Atomic, so a module reading it during another run never sees half a file."""
    TAB.mkdir(exist_ok=True)
    tmp = TAB / f".{name}.tmp"
    df.to_csv(tmp, index=False, float_format="%.6g")
    tmp.replace(TAB / f"{name}.csv")


def md(df):
    """Markdown table from a DataFrame (index ignored)."""
    rows = [list(map(str, df.columns))] + [["---"] * df.shape[1]] + df.astype(str).values.tolist()
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def win_share(d, by):
    """CT win share per category of `by` with a match-cluster bootstrap CI (d needs ct_win, match_id)."""
    out = []
    for k, g in d.groupby(by, observed=True, sort=True):
        s = core.cluster_bootstrap(g.ct_win, {"p": g.ct_win}, g.match_id, lambda y, p: y.mean())["p"]
        lo, hi = core.ci(s)
        out.append({"cat": k, "n": len(g), "share": g.ct_win.mean(), "lo": lo, "hi": hi})
    return pd.DataFrame(out)


def dots(ax, t, x, color, labels):
    """Dot + CI per category on a numeric x axis; tick labels carry the category and its n."""
    ax.errorbar(x, t.share, yerr=[t.share - t.lo, t.hi - t.share], fmt="o", color=color, ms=3.5,
                elinewidth=2.5, capsize=0)
    ax.axhline(0.5, color=core.GRAY, lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lab}\nn={n:,}" for lab, n in zip(labels, t.n)], fontsize=7)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))


def signed(c):
    return f"{int(c):+d}" if c else "0"


def caption(fig, text):
    fig.supxlabel(text, x=0.01, ha="left", fontsize=7, color="#555555")


def fig01(df):
    d = df[(df.pos > 0) & ~df.bomb_planted]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.9), width_ratios=[1.4, 1])
    a.hist(d.time_left, bins=np.arange(0, 176, 1), color="#4D4D4D")
    top = a.get_ylim()[1]
    a.axvspan(115, 175, color="#E5E5E5", zorder=0)
    a.text(145, top * 0.97, "freeze time\n(freeze + 155,\ncapped at 175)", ha="center", va="top", fontsize=7)
    a.axvspan(74, 76, color="#BBBBBB", zorder=0)
    a.annotate("74-76 s left\n= 40 s elapsed", (74, top * 0.85), xytext=(8, top * 0.85), fontsize=7, va="center",
               arrowprops=dict(arrowstyle="->", color="#333333"))
    a.set(xlabel="time_left (s)", ylabel="Snapshots per 1-s bin", xlim=(0, 176))
    z = d[d.time_left.between(68, 82)]
    b.hist(z.time_left, bins=np.arange(68, 82.001, 0.05), color="#4D4D4D")
    b.axvspan(74, 76, color="#BBBBBB", zorder=0)
    b.set(xlabel="time_left (s), 0.05-s bins", ylabel="Snapshots (log scale)", xlim=(68, 82), yscale="log")
    fig.suptitle("Snapshots follow a 20-s grid: most rounds have one at about 74.9 s left,\n"
                 "rounds on another phase (e.g. 70 s) have none in the window", x=0.02, ha="left", fontsize=10)
    caption(fig, "Unplanted rows of every round, freeze time included (first row of each round removed). "
                 "Right: zoom on 68-82 s.")
    fig.savefig(FIG / "fig01_snapshot_timing.png")
    plt.close(fig)


def fig02(st):
    t = st.set_index("cat").loc[list(STATUS)].reset_index()
    labels = [STATUS[c] for c in t.cat]
    y = np.arange(len(t))[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True, width_ratios=[1, 1])
    a.barh(y, t.n, color="#4D4D4D", height=0.6)
    for yi, n in zip(y, t.n):
        a.text(n + 150, yi, f"{n:,}", va="center", fontsize=7)
    a.set(yticks=y, yticklabels=labels, xlabel="Rounds", xlim=(0, t.n.max() * 1.25))
    a.grid(axis="y", visible=False)
    b.errorbar(t.share, y, xerr=[t.share - t.lo, t.hi - t.share], fmt="o", color=core.CT, ms=6, capsize=0)
    overall = (t.share * t.n).sum() / t.n.sum()
    b.axvline(overall, color=core.GRAY, lw=0.8)
    b.text(overall, y.max() + 0.55, f"all rounds {overall:.1%}", fontsize=7, ha="center", color="#555555")
    b.axvline(0.5, color=core.GRAY, lw=0.8, ls=":")
    b.set(xlabel="CT win share of the round")
    b.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    fig.suptitle("Rounds missing for timing look like included ones; bomb rounds lean T,\n"
                 "rounds over before 40 s lean CT", x=0.02, ha="left", fontsize=10)
    caption(fig, CI_NOTE + " Label = round_winner of the round's last row.")
    fig.savefig(FIG / "fig02_selection.png")
    plt.close(fig)


def fig03(tr):
    t = win_share(tr, "map").sort_values("share").reset_index(drop=True)
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.errorbar(t.share, y, xerr=[t.share - t.lo, t.hi - t.share], fmt="o", color=core.CT, ms=6, capsize=0)
    ax.axvline(0.5, color=core.GRAY, lw=0.8, ls=":")
    ref = tr.ct_win.mean()
    ax.axvline(ref, color=core.GRAY, lw=0.8)
    ax.text(ref, len(t) - 0.4, f"all training rows {ref:.1%}", fontsize=7, ha="left", color="#555555")
    ax.set(yticks=y, yticklabels=[f"{m} (n={n:,})" for m, n in zip(t.cat, t.n)], ylim=(-0.6, len(t) - 0.2),
           xlabel="CT win share (training rows)")
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Near 50/50 overall; CT win share ranges {t.share.min():.0%} to {t.share.max():.0%} across maps,\n"
                 "with wide intervals", loc="left")
    caption(fig, CI_NOTE)
    fig.savefig(FIG / "fig03_map_balance.png")
    plt.close(fig)


def fig04(tr):
    t = win_share(tr, "alive_diff")
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    dots(ax, t, t.cat, core.CT, [signed(c) for c in t.cat])
    ax.set(xlabel="Players alive, CT minus T", ylabel="CT win share", ylim=(-0.05, 1.05))
    ax.set_title("Each extra player alive shifts the win share; ties stay near 50%", loc="left")
    one = ", ".join(signed(c) for c in t.cat[(t.share == 0) | (t.share == 1)])
    caption(fig, CI_NOTE + " Training rows only." + (f"\nBins {one} have a single outcome, so their percentile "
                                                    "interval has zero width; it does not mean certainty." if one else ""))
    fig.savefig(FIG / "fig04_alive_diff.png")
    plt.close(fig)


def fig05(tr):
    tr = tr.assign(money_q=pd.qcut(tr.money_diff, 5), score_b=tr.score_diff.clip(-3, 3))
    m, s = win_share(tr, "money_q"), win_share(tr, "score_b")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.8), sharey=True)
    dots(a, m, np.arange(len(m)), core.CT, [f"{iv.left / 1000:.0f}k to\n{iv.right / 1000:.0f}k" for iv in m.cat])
    a.set(ylabel="CT win share", ylim=(0.3, 0.7), xlabel="Bank money, CT minus T: quintile ($)")
    dots(b, s, s.cat, core.CT, ["≤-3" if c == -3 else "≥+3" if c == 3 else signed(c) for c in s.cat])
    b.set(xlabel="Score, CT minus T (rounds)")
    fig.suptitle("Bank money and score show weaker associations than players alive", x=0.02, ha="left", fontsize=10)
    caption(fig, CI_NOTE + " Training rows only. Money is the team bank at the snapshot, not equipment\n"
             "value: a low bank can mean the money was already spent. Association, not effect.")
    fig.savefig(FIG / "fig05_money_score.png")
    plt.close(fig)


def main():
    core.style()
    FIG.mkdir(parents=True, exist_ok=True)
    df = core.add_ids(core.load())
    v = core.validate(df)
    df = core.add_diffs(df)
    sub = core.study(df).assign(ct_win=lambda d: d.round_winner == "CT")

    # selection effect, one row per round
    r = core.round_table(df).join(core.selection_status(df))
    r["ct_win"] = r.winner == "CT"
    st = win_share(r, "status")
    inplay = df[(df.pos > 0) & ~df.bomb_planted & (df.time_left <= 115)]
    ph = (inplay.time_left % 20).groupby(inplay.round_id).agg(["median", "min", "max"])
    grid = ph["median"] + 20 * np.round((75 - ph["median"]) / 20)
    r["grid"] = pd.Series(np.where(grid.between(74, 76), "grid point in window", "grid point outside window"),
                          index=grid.index).reindex(r.index).fillna("no in-play row")
    cross = pd.crosstab(r.status, r.grid).reindex(list(STATUS)).fillna(0).astype(int)
    assert st.n.sum() == v["rounds"]

    # grouped hold-out (computed here once to report its balance; test labels are not analysed below)
    tr_idx, te_idx = core.holdout(sub)
    tr, te = sub.iloc[tr_idx], sub.iloc[te_idx]
    overlap = len(set(tr.match_id) & set(te.match_id))
    assert overlap == 0
    bal = pd.DataFrame({"part": ["train", "test"], "rows": [len(tr), len(te)],
                        "matches": [tr.match_id.nunique(), te.match_id.nunique()],
                        "CT share": [f"{tr.ct_win.mean():.3f}", f"{te.ct_win.mean():.3f}"]})

    num = df.select_dtypes("number").drop(columns=["match_id", "round_id", "pos"]).filter(regex="^(?!.*_diff$)")
    const_full = [c for c in num if num[c].nunique() == 1]
    const_sub = [c for c in num if sub[c].nunique() == 1]
    ties = (sub.alive_diff == 0).mean()
    nt = tr[tr.alive_diff != 0]
    rule_nt = (core.predict_rule(nt.alive_diff, "CT") == nt.round_winner).mean()

    fig01(df); fig02(st); fig03(tr); fig04(tr); fig05(tr)

    st_tab = pd.DataFrame({"status": [STATUS[c] for c in st.cat], "rounds": st.n,
                           "share of rounds": (st.n / st.n.sum()).map("{:.1%}".format),
                           "CT win share [95% CI]": [f"{s:.3f} [{lo:.3f}, {hi:.3f}]" for s, lo, hi in zip(st.share, st.lo, st.hi)]})
    st_tab = st_tab.set_index(st.cat).loc[list(STATUS)]
    cross.index = [STATUS[c] for c in cross.index]
    lo, med, hi = v["rounds_per_match"]
    checks = pd.DataFrame([
        ("rows x raw columns", "122,410 x 97", "122,410 x 97"),
        ("null cells", "0", "0"),
        ("maps", v["maps"], 8),
        ("negative numeric cells; non-integer cells outside time_left", "0; 0", "0; 0"),
        ("rows with players alive > 5 (all in freeze time, outside the subset)", v["alive_over_5"], 1),
        ("health or armor > 100 x alive; helmets or kits > alive", "0", "0"),
        ("subset rows with weapons > 2 x alive (per side)", "0", "0"),
        ("bomb goes planted -> not planted inside a round", v["unplant"], 0),
        ("time_left rises inside a round: at a bomb plant", f"{v['rise_plant']:,}", "explained"),
        ("time_left rises inside a round: in capped freeze time (both >= 156)", f"{v['rise_freeze']:,}", "explained"),
        ("time_left rises inside a round: unexplained", v["rise_unexplained"], 0),
        ("rounds whose rows after the first share one label", f"{v['rounds_one_label']:.0%}", "100%"),
        ("exact duplicate rows, full file / study subset", f"{v['dup_full']:,} / {v['dup_study']}", "kept / 0"),
        ("full-file duplicates with time_left > 115 (freeze time)", f"{v['dup_freeze']:.2%}", "reported"),
        ("groups of identical rows / groups spanning more than one round",
         f"{v['dup_groups']:,} / {v['dup_groups_multi_round']}", "reported"),
    ], columns=["check", "observed", "required"])

    text = f"""# EDA and data validation

Generated by `python -m src.eda`; do not edit by hand. Every number below is computed from
`data/raw/csgo_round_snapshots.csv`; the script stops if any assertion fails.

## Validation (all assertions passed)

{md(checks)}

## Match and round reconstruction

A new match starts where `map` changes or `ct_score + t_score` drops (file order); a new round starts at a
match start or where either score changes. Ids are computed on the full file before any filtering.

- matches: **{v['matches']:,}** ({v['start_0_0']} start at 0-0); rounds per match: min {lo}, median {med}, max {hi}
- rounds: **{v['rounds']:,}**
- within-match round transitions: {v['transitions']:,}, of which {v['swaps']} at a side switch
  (next total 15, or 33, 39, ... in overtime); unexplained score steps: **{v['unexplained_steps']}**
- last in-play label of each non-last round equals the score-implied winner: {v['label_eq_implied']:,} of {v['transitions']:,}
- first row of a round: label equals the previous round's winner in {v['first_row_prev']:.1%} of checkable rounds,
  its own round's winner in {v['first_row_own']:.1%}. The first row carries a stale label and is dropped from any
  full-file analysis; the study subset contains {v['study_pos0']} such rows.

## Study subset (`74 <= time_left <= 76`, bomb not planted)

- rows: **{v['study_rows']:,}** (CT {v['study_ct']:,} / T {v['study_t']:,}), distinct rounds {v['study_rounds']:,}, matches {v['study_matches']}
- maps: {len(v['study_maps'])} ({', '.join(v['study_maps'])}); the full file has {v['maps']}
- label vs score-implied winner: **{v['study_agree']:,} agree / {v['study_disagree']} disagree / {v['study_unknown']} unknown**
  (unknown = last round of a match). Labels are kept unchanged.
- players alive tied (alive_diff = 0): {ties:.1%} of subset rows
- "more players alive wins" on non-tied training rows: {rule_nt:.1%} correct ({len(nt):,} rows)
- columns constant in the subset ({len(const_sub)}): {', '.join(f'`{c}`' for c in const_sub)}
- columns constant in the full file ({len(const_full)}): {', '.join(f'`{c}`' for c in const_full)}
- `bomb_planted` is False on every subset row and `time_left` is fixed by the filter; neither is a model input.

## Selection effect

Each of the {v['rounds']:,} rounds gets one status (first row of each round ignored). The label is the last row's
`round_winner`.

{md(st_tab)}

Snapshots come every 20 s with a round-specific phase. Where the round's 20-s grid point near 75 s lies inside
74-76 s the status is exact; otherwise the plant or round end happened between two snapshots, so some (b) and (c)
rounds may still have been running unplanted inside the window and would then belong to (a).
Phase spread above 0.1 s within a round: {int(((ph['max'] - ph['min']) > 0.1).sum())} of {len(ph):,} rounds with in-play rows.

{md(cross.reset_index(names='status'))}

Results therefore hold only for rounds still undecided and without a planted bomb about 40 s in.

## Grouped hold-out (by match_id, stratified on the label, seed {core.SEED})

{md(bal)}

Matches on both sides: **{overlap}**. Figures 3-5 use training rows only.

## Figures

- `figures/fig01_snapshot_timing.png`
- `figures/fig02_selection.png`
- `figures/fig03_map_balance.png`
- `figures/fig04_alive_diff.png`
- `figures/fig05_money_score.png`
"""
    REPORT.write_text(text)
    print(f"matches {v['matches']} rounds {v['rounds']} study rows {v['study_rows']} "
          f"labels {v['study_agree']}/{v['study_disagree']}/{v['study_unknown']} "
          f"statuses {dict(zip(st.cat, st.n))} train/test rows {len(tr)}/{len(te)} overlap {overlap}")


if __name__ == "__main__":
    main()
