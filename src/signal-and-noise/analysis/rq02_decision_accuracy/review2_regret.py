"""ARR rebuttal (Uas1 W1, z9kP Q2): what an unreliable proxy decision costs at the reference.

For every mono-axis design pair a proxy (90M-1B, final checkpoint) picks the
variant it scores higher, and the 1.7B reference says what that pick is worth:

    regret      = |d_ref| if the proxy picks the variant the reference ranks lower,
                  |d_ref| / 2 if the proxy ties, 0 otherwise
    coin flip   = |d_ref| / 2, the expected regret of picking at random
    gain        = 1 - sum(regret) / sum(coin flip): the share of the oracle's advantage
                  over a coin flip that the proxy secures (1 = oracle, 0 = coin flip)

`gain` is the magnitude-weighted counterpart of decision accuracy: a reversal
of a 0.1-point gap costs 0.1, one of a 5-point gap costs 5. A reversal is
"minor" when the reference gap is within two seed standard deviations of a
difference (|d_ref| <= 2 sqrt(2) sd, sd per task from the replicate seeds,
`rq05_design_decisions.analyze.seed_sd`), "costly" otherwise. A reversal is
strict: the proxy and the reference order the pair oppositely. A tie on
either side is not a reversal; `share_tie` reports those decisions (a proxy
tie still costs |d_ref| / 2 in the regret, a reference tie costs nothing).
`minor_among_reversals` is minor / (minor + costly).

Ties: `da` is the paper's DA (sign rule: a proxy tie against an untied
reference is wrong); `da_ties_half` counts that tie half, the convention of
the regret, under which gain = 2 x (gap-weighted da_ties_half) - 1 exactly. A
reference tie has gap 0 and weighs nothing in the gain.

The seed sd is reported on the decision population itself (`sd_median`,
`sd_mean`: the gated tasks, one value per decision), and the regret in units
of the decision's own seed sd (`mean_regret_in_sd`, the mean of regret / sd),
so "a decision costs less than one seed sd" can be read with a CI.

Two decision rules: per task (one decision per benchmark-language task and
pair), and per suite (one decision per pair from the mean gap over the tasks
of one scoring that both variants read at the proxy and at the reference:
what a developer averaging a benchmark suite decides).

95 % CIs: two-way cluster bootstrap over benchmark-language tasks and design
pairs (`review2_common.Boot`, 1,000 draws; the suite rule resamples tasks
inside the mean and pairs outside it).

Writes review2/regret_by_size.csv, regret_by_axis.csv, regret_suite.csv, regret.png (+ regret.csv).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.rq02_decision_accuracy.review2_common import (  # noqa: E402
    PROXIES, SCORINGS, Boot, ci, load_finals, out_dir, pair_table)
from analysis.rq05_design_decisions.analyze import seed_sd  # noqa: E402

UNIT = {"acc": 100.0, "bbpb": 1.0, "bpb": 1.0}      # accuracy gaps in points


def regret_columns(t: pd.DataFrame, sd: pd.Series) -> pd.DataFrame:
    gap = t["d_ref"].abs() * t["scoring"].map(UNIT)
    tie = t["d_proxy"] == 0
    # a reversal is strict: the proxy and the reference order the pair oppositely;
    # a tie on either side is not a reversal (it is counted in `tie`)
    reversal = np.sign(t["d_proxy"]) * np.sign(t["d_ref"]) < 0
    t = t.assign(gap=gap, coin=gap / 2, regret=np.where(tie, gap / 2, np.where(reversal, gap, 0.0)),
                 rel_regret=np.where(tie, 0.5, reversal.astype(float)) * t["d_ref"].abs() / t["ref_mean"].abs() * 100,
                 sd=t["task"].map(sd) * t["scoring"].map(UNIT))
    t["has_sd"] = t["sd"].notna() & (t["sd"] > 0)
    t["regret_in_sd"] = (t["regret"] / t["sd"]).where(t["has_sd"])
    t["costly"] = (reversal & (t["gap"] > 2 * np.sqrt(2) * t["sd"])).astype(float)
    t["minor"] = (reversal & (t["gap"] <= 2 * np.sqrt(2) * t["sd"])).astype(float)
    t["reversal"] = reversal.astype(float)
    t["tie"] = (tie | (t["d_ref"] == 0)).astype(float)       # proxy or reference tied (both tied agrees under DA)
    return t


def by_size(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sc in SCORINGS:
        s = t[t["scoring"] == sc]
        if s.empty:
            continue
        b = Boot(s.reset_index(drop=True))
        for size in PROXIES:
            sel = (b.df["size"] == size).to_numpy()
            if not sel.any():
                continue
            sd_sel = sel & b.df["has_sd"].to_numpy()
            p, d = b.ratio(sel, "regret", "coin")
            row = {"scoring": sc, "size": size, "n_tasks": b.df.loc[sel, "task"].nunique(),
                   "n_pairs": b.df.loc[sel, "pair"].nunique(), "n_decisions": int(sel.sum()),
                   # the seed sd of one run on this decision population (gated tasks, one value per decision)
                   "sd_median": b.df.loc[sd_sel, "sd"].median(), "sd_mean": b.df.loc[sd_sel, "sd"].mean()}
            for k, (num, den, m) in {"da": ("agree", None, sel), "da_ties_half": ("agree_half", None, sel),
                                     "gain": (None, None, sel),
                                     "mean_regret": ("regret", None, sel), "mean_gap": ("gap", None, sel),
                                     "rel_regret_pct": ("rel_regret", None, sel),
                                     "share_reversal": ("reversal", None, sel), "share_tie": ("tie", None, sel),
                                     "share_costly": ("costly", None, sd_sel),
                                     "minor_among_reversals": ("minor", "reversal", sd_sel),
                                     "mean_regret_in_sd": ("regret_in_sd", None, sd_sel)}.items():
                if k == "gain":
                    est = {"est": 1 - p, "lo": 1 - np.nanpercentile(d, 97.5), "hi": 1 - np.nanpercentile(d, 2.5)}
                else:
                    est = ci(*b.ratio(m, num, den))
                row |= {f"{k}{'' if s_ == 'est' else '_' + s_}": v for s_, v in est.items()}
            rows.append(row)
    return pd.DataFrame(rows)


def by_axis(t: pd.DataFrame) -> pd.DataFrame:
    """Per (scoring, design axis), pooled over the proxies: DA, gain recovered, regret, stakes.
    `gain_p` is the two-sided bootstrap p of gain = 0 (resolution 1/1000), `gain_p_holm` its
    Holm adjustment over the six axes of one scoring: "which axes have a gain" is a pick
    among six, so only the Holm column supports a per-axis significance claim."""
    rows = []
    for sc in SCORINGS:
        s = t[t["scoring"] == sc].reset_index(drop=True)
        b = Boot(s)
        for axis in sorted(s["axis"].unique()):
            sel = (s["axis"] == axis).to_numpy()
            p, d = b.ratio(sel, "regret", "coin")
            g = 1 - d[np.isfinite(d)]
            rows.append({"scoring": sc, "axis": axis, "n_pairs": s.loc[sel, "pair"].nunique(),
                         "n_tasks": s.loc[sel, "task"].nunique()}
                        | {f"da_{k}": v for k, v in ci(*b.ratio(sel, "agree")).items()}
                        | {f"gain_{k}": v for k, v in ci(1 - p, 1 - d).items()}
                        | {"gain_p": min(1.0, 2 * min((g <= 0).mean(), (g >= 0).mean()))}
                        | {f"mean_regret_{k}": v for k, v in ci(*b.ratio(sel, "regret")).items()}
                        | {f"mean_gap_{k}": v for k, v in ci(*b.ratio(sel, "gap")).items()})
    out = pd.DataFrame(rows)
    out["gain_p_holm"] = out.groupby("scoring")["gain_p"].transform(lambda p: multipletests(p, method="holm")[1])
    return out


def suite(t: pd.DataFrame, n: int = 1000, seed: int = 1) -> pd.DataFrame:
    """One decision per (pair, size, scoring) from the mean gap over the shared tasks."""
    rng = np.random.default_rng(seed)
    rows = []
    for (sc, size), s in t.groupby(["scoring", "size"]):
        tc, tasks = pd.factorize(s["task"])
        pc, pairs = pd.factorize(s["pair"])
        Dp, Dr, M = (np.zeros((len(tasks), len(pairs))) for _ in range(3))
        Dp[tc, pc], Dr[tc, pc], M[tc, pc] = s["d_proxy"], s["d_ref"], 1.0
        unit = UNIT[sc]

        def stats(wt, wp):
            den = wt @ M
            mp, mr = (wt @ Dp) / den, (wt @ Dr) / den
            ok = den > 0
            agree = (np.sign(mp) == np.sign(mr)) & ok
            gap = np.abs(mr) * unit
            reg = np.where(mp == 0, gap / 2, np.where(agree, 0, gap))
            w = wp * ok
            return (w * agree).sum(-1) / w.sum(-1), 1 - (w * reg).sum(-1) / (w * gap / 2).sum(-1), \
                (w * reg).sum(-1) / w.sum(-1), (w * gap).sum(-1) / w.sum(-1)

        point = stats(np.ones(len(tasks)), np.ones(len(pairs)))
        Wt = np.stack([np.bincount(rng.integers(0, len(tasks), len(tasks)), minlength=len(tasks)) for _ in range(n)])
        Wp = np.stack([np.bincount(rng.integers(0, len(pairs), len(pairs)), minlength=len(pairs)) for _ in range(n)])
        draws = stats(Wt.astype(float), Wp.astype(float))
        row = {"scoring": sc, "size": size, "n_tasks": len(tasks), "n_pairs": len(pairs)}
        for k, p, d in zip(["da", "gain", "mean_regret", "mean_gap"], point, draws):
            row |= {k: p, f"{k}_lo": np.nanpercentile(d, 2.5), f"{k}_hi": np.nanpercentile(d, 97.5)}
        rows.append(row)
    out = pd.DataFrame(rows)
    out["size"] = pd.Categorical(out["size"], PROXIES, ordered=True)
    return out.sort_values(["scoring", "size"])


def figure(per: pd.DataFrame, sui: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    x = np.arange(len(PROXIES))
    for ax, sc in zip(axes, SCORINGS):
        for df, lab, k, off in [(per, "DA, per task", "da", -0.15), (per, "Gain recovered, per task", "gain", -0.05),
                                (sui, "DA, suite mean", "da", 0.05), (sui, "Gain recovered, suite mean", "gain", 0.15)]:
            d = df[df["scoring"] == sc].set_index("size").reindex(PROXIES)
            ax.errorbar(x + off, d[k], yerr=[d[k] - d[f"{k}_lo"], d[f"{k}_hi"] - d[k]], marker="o", ms=4,
                        capsize=2, label=lab, ls="-" if "per task" in lab else "--")
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
        ax.axhline(0.0, color="grey", lw=0.8, ls=":")
        ax.set_xticks(x, PROXIES)
        ax.set_title(SCORINGS[sc])
        ax.set_xlabel("Proxy size")
    axes[0].set_ylabel("Against the 1.7B reference")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    out = out_dir(__file__)
    fin = load_finals("predictivity")
    sd = seed_sd(load_finals("seeds_aboveref"))
    t = regret_columns(pair_table(fin), sd)
    per = by_size(t)
    per.to_csv(out / "regret_by_size.csv", index=False)
    ax = by_axis(t)
    ax.to_csv(out / "regret_by_axis.csv", index=False)
    print(ax.round(3).to_string())
    sui = suite(t)
    sui.to_csv(out / "regret_suite.csv", index=False)
    figure(per, sui, out / "regret.png")
    pd.concat([per.assign(rule="per task"), sui.assign(rule="suite mean")]).to_csv(out / "regret.csv", index=False)  # rule 12
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(per.round(3).to_string())
    print(sui.round(3).to_string())
    # sanity: the magnitude-weighted reading recomputed directly, without the bootstrap class
    s = t[(t["scoring"] == "acc") & (t["size"] == "1B")]
    w = (s["gap"] * (s["agree"] + 0.5 * (s["d_proxy"] == 0))).sum() / s["gap"].sum()     # proxy ties count half
    print("check acc 1B: da", round(s["agree"].mean(), 4), "gain", round(1 - s["regret"].sum() / s["coin"].sum(), 4),
          "2 x gap-weighted DA - 1", round(2 * w - 1, 4), "proxy ties", round((s["d_proxy"] == 0).mean(), 4))


if __name__ == "__main__":
    main()
