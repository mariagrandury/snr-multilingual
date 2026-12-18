"""ARR rebuttal (Uas1 W2 and W3, z9kP W1 and Q1): does the low agreement persist past the ladder?

1. Trend within the ladder: DA-size (mono-axis, 1.7B reference) per proxy
   size and its slope per doubling of the proxy, per scoring.
2. Matched size ratios with the 3B rung (rule 10's opt-in for the size
   question): on the six families trained to 3B, the same pairs and the same
   tasks read as 1B -> 1.7B and 1.7B -> 3B (proxy at 0.56-0.57 of the
   reference), and 600M -> 1.7B and 1B -> 3B (0.32-0.36). If agreement depends
   on the ratio and not on the absolute scale, the pairs read alike.
   Rule 1 at the proxy and at the reference, at 3B with the same rule on the
   3B runs (`above_reference.gate_mask`).
3. Do design effects grow with scale? The gap of every mono-axis pair in seed
   sds of a difference, z = |d| / (sqrt(2) sd), per size from 90M to 3B
   (sd per task from the replicate seeds, `rq05 seed_sd`, pooled over 175M-1B).
   Decisions get easier at scale only if z grows. Rule 1: the tasks above
   chance at every size of the line. Robustness to a seed sd that moves with
   size: the same share with the sd measured at each size where replicates
   exist (175M, 600M, 1B) and at the nearest replicated size elsewhere
   (`share_decisive_size_sd`; `seed_sd_by_size.csv` gives the medians: the
   accuracy sd does not shrink from 175M to 1B). The top rung minus the one
   below it (3B minus 1.7B on the six 3B families) has a paired CI, on the
   (task, pair) present at both and above chance at both (3B gated as in 2),
   a wider population than the whole line's.
4. The 3B grid (Uas1 W3): the 3B cells and the run counts per build and ladder.

95 % CIs: two-way cluster bootstrap over benchmark-language tasks and design pairs.

The claim the CIs support is "no improvement detected", with the upper CI
bound as the largest improvement the data allow: the `[1.7B -> 3B] minus
[1B -> 1.7B]` row of ratio_matched.csv for DA, the `3B minus 1.7B` row of
effect_vs_scale.csv for the share of decisive pairs.

Writes review2/trend.csv, ratio_matched.csv, effect_vs_scale.csv, seed_sd_by_size.csv, grid_3b.csv, grid_runs.csv,
scale_trend.png (+ .csv).
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.rq02_decision_accuracy.review2_common import (  # noqa: E402
    PROXIES, SCORINGS, Boot, ci, load_finals, mono_pairs, out_dir, pair_table, with_meta)
from analysis.rq05_design_decisions.analyze import seed_sd  # noqa: E402
from analysis.rq10_size_generalisation.above_reference import gate_mask  # noqa: E402
from analysis.utils import GRID_SEED, NON_EMB, passes_gate  # noqa: E402

LADDER = PROXIES + ["1.7B", "3B"]
MATCHED = [("1B", "1.7B"), ("1.7B", "3B"), ("600M", "1.7B"), ("1B", "3B")]


def trend(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    x = np.log2([NON_EMB[s] for s in PROXIES])
    for sc in SCORINGS:
        s = t[t["scoring"] == sc].reset_index(drop=True)
        b = Boot(s)
        per = {size: b.ratio((s["size"] == size).to_numpy(), "agree") for size in PROXIES}
        P = np.array([per[k][0] for k in PROXIES])
        D = np.stack([per[k][1] for k in PROXIES], axis=1)
        for size in PROXIES:
            rows.append({"scoring": sc, "what": f"DA-size {size}"} | ci(*per[size]))
        rows.append({"scoring": sc, "what": "slope per doubling"} | ci(np.polyfit(x, P, 1)[0], np.polyfit(x, D.T, 1)[0]))
        rows.append({"scoring": sc, "what": "1B minus 90M"} | ci(P[-1] - P[0], D[:, -1] - D[:, 0]))
    return pd.DataFrame(rows)


def ratio_matched(fin3: pd.DataFrame, mask) -> pd.DataFrame:
    g = fin3[(fin3["seed"] == GRID_SEED) & (fin3["size"] == "3B")]["family"].unique()
    sub = fin3[fin3["family"].isin(g)]
    rows = []
    for which in ["mono-axis", "multi-axis"]:
        pairs = mono_pairs(sub, which)
        t = pd.concat([pair_table(sub, proxies=[p], ref=r, pairs=pairs).assign(comparison=f"{p} -> {r}")
                       for p, r in MATCHED], ignore_index=True)
        t = t[passes_gate(mask, t["task"], "3B").to_numpy()]          # rule 1 at 3B (pair_table gates the rest)
        # one population: the (task, pair) read by all four comparisons
        n = t.groupby(["task", "pair"])["comparison"].transform("nunique")
        t = t[n == len(MATCHED)].reset_index(drop=True)
        for sc in SCORINGS:
            s = t[t["scoring"] == sc].reset_index(drop=True)
            if s.empty:
                continue
            b = Boot(s)
            r = {c: b.ratio((s["comparison"] == c).to_numpy(), "agree") for c in s["comparison"].unique()}
            for c, v in r.items():
                rows.append({"pairs": which, "scoring": sc, "comparison": c, "n_tasks": s["task"].nunique(),
                             "n_pairs": s["pair"].nunique()} | ci(*v))
            for a, c in [("1.7B -> 3B", "1B -> 1.7B"), ("1B -> 3B", "600M -> 1.7B")]:
                rows.append({"pairs": which, "scoring": sc, "comparison": f"[{a}] minus [{c}]"}
                            | ci(r[a][0] - r[c][0], r[a][1] - r[c][1]))
    return pd.DataFrame(rows)


def per_size_sd(fin3: pd.DataFrame, sizes) -> dict:
    """size -> per-task seed sd measured AT that size where it has replicates
    (175M, 600M, 1B), else at the nearest replicated size in log parameters
    (90M -> 175M, 350M -> 600M, 1.7B and 3B -> 1B)."""
    rep = {s: seed_sd(fin3[fin3["size"] == s]) for s in sizes}
    rep = {s: v for s, v in rep.items() if len(v)}
    near = {s: min(rep, key=lambda r: abs(np.log(NON_EMB[r] / NON_EMB[s]))) for s in sizes}
    return {s: rep[near[s]] for s in sizes}


def effect_vs_scale(fin3: pd.DataFrame, sd: pd.Series, mask) -> pd.DataFrame:
    f = with_meta(fin3[fin3["seed"] == GRID_SEED])
    y = f.pivot_table(index=["task", "size"], columns="family", values="y", aggfunc="first")
    meta = f.drop_duplicates("task").set_index("task")["scoring"]
    pairs = mono_pairs(f)
    six = set(f.loc[f["size"] == "3B", "family"])
    sd_size = per_size_sd(fin3, LADDER)
    out = []
    for size in LADDER:
        Y = y.xs(size, level="size")
        for fa, fb, _ in pairs.itertuples(index=False):
            if {fa, fb} <= set(Y.columns):
                d = (Y[fa] - Y[fb]).dropna()
                out.append(pd.DataFrame({"task": d.index, "size": size, "pair": f"{fa}|{fb}", "d": d.to_numpy(),
                                         "six": fa in six and fb in six, "sd_size": d.index.map(sd_size[size])}))
    t = pd.concat(out, ignore_index=True)
    t = t.assign(sd=t["task"].map(sd), scoring=t["task"].map(meta)).dropna(subset=["sd", "sd_size"])
    t = t[(t["sd"] > 0) & (t["sd_size"] > 0)]
    t["z"] = t["d"].abs() / (np.sqrt(2) * t["sd"])
    t["decisive"] = (t["z"] >= 2).astype(float)
    t["z_size_sd"] = t["d"].abs() / (np.sqrt(2) * t["sd_size"])          # robustness: the sd of that size
    t["decisive_size_sd"] = (t["z_size_sd"] >= 2).astype(float)
    rows = []
    for sc in SCORINGS:
        for six_only in (False, True):
            s = t[(t["scoring"] == sc) & (t["six"] | (not six_only))]
            # one population across sizes: (task, pair) present at every size of the line, and the
            # task above chance at every size of the line (rule 1, 3B included)
            sizes = LADDER if six_only else LADDER[:-1]
            line = s[s["size"].isin(sizes)]
            fam = "six 3B families" if six_only else "all"
            # the top of the line against the rung below: (task, pair) at both, gated at both
            # (a wider population than the whole line's, which needs the task above chance from 90M)
            hi, lo = sizes[-1], sizes[-2]
            top = line[line["size"].isin([lo, hi])]
            top = top[top.groupby(["task", "pair"])["size"].transform("nunique") == 2]
            top = top[passes_gate(mask, top["task"], lo, hi).to_numpy()].reset_index(drop=True)
            bt = Boot(top)
            dt = {z: {k: bt.ratio((top["size"] == z).to_numpy(), k) for k in ["z", "decisive", "decisive_size_sd"]}
                  for z in (lo, hi)}
            rows.append({"scoring": sc, "families": fam, "size": f"{hi} minus {lo} (gated at both)",
                         "n_tasks": top["task"].nunique(), "n_pairs": top["pair"].nunique()}
                        | {f"{name}_{k}": v for name, key in [("mean_z", "z"), ("share_decisive", "decisive"),
                                                             ("share_decisive_size_sd", "decisive_size_sd")]
                           for k, v in ci(dt[hi][key][0] - dt[lo][key][0], dt[hi][key][1] - dt[lo][key][1]).items()}
                        | {f"share_decisive_{lo}": dt[lo]["decisive"][0], f"share_decisive_{hi}": dt[hi]["decisive"][0]})
            s = line[line.groupby(["task", "pair"])["size"].transform("nunique") == len(sizes)]
            s = s[passes_gate(mask, s["task"], *sizes).to_numpy()].reset_index(drop=True)
            b = Boot(s)
            per = {}
            for size in sizes:
                sel = (s["size"] == size).to_numpy()
                per[size] = {k: b.ratio(sel, k) for k in ["z", "decisive", "z_size_sd", "decisive_size_sd"]}
                rows.append({"scoring": sc, "families": fam, "size": size,
                             "n_tasks": s.loc[sel, "task"].nunique(), "n_pairs": s.loc[sel, "pair"].nunique()}
                            | {f"mean_z_{k}": v for k, v in ci(*per[size]["z"]).items()}
                            | {f"share_decisive_{k}": v for k, v in ci(*per[size]["decisive"]).items()}
                            | {f"share_decisive_size_sd_{k}": v for k, v in ci(*per[size]["decisive_size_sd"]).items()})
    return pd.DataFrame(rows)


def seed_sd_by_size(fin3: pd.DataFrame) -> pd.DataFrame:
    """Median per-task seed sd at each replicated size, on the tasks replicated at all three."""
    m = with_meta(fin3).drop_duplicates("task").set_index("task")["scoring"]
    w = pd.DataFrame({s: seed_sd(fin3[fin3["size"] == s]) for s in ["175M", "600M", "1B"]}).dropna()
    w["scoring"] = w.index.map(m)
    return w.groupby("scoring").agg(n_tasks=("1B", "size"), sd_175M=("175M", "median"), sd_600M=("600M", "median"),
                                    sd_1B=("1B", "median")).reset_index()


def grids(fin3: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    c = fin3.drop_duplicates("model")
    g3 = c[c["size"] == "3B"][["model", "L", "data", "scheme", "T", "ladder", "seed"]].sort_values(["scheme", "L"])
    runs = c.groupby(["data", "ladder"]).agg(runs=("model", "size"), replicate_runs=("seed", lambda s: int((s != GRID_SEED).sum())),
                                              sizes=("size", lambda s: ",".join(sorted(set(s), key=NON_EMB.get)))).reset_index()
    return g3, runs


def main():
    out = out_dir(__file__)
    fin = load_finals("predictivity")
    fin3 = load_finals("seeds_aboveref")
    sd = seed_sd(fin3)
    tr = trend(pair_table(fin))
    mask = gate_mask(fin3, "predictivity", "3B")
    rm = ratio_matched(fin3, mask)
    ev = effect_vs_scale(fin3, sd, mask)
    sbs = seed_sd_by_size(fin3)
    g3, runs = grids(fin3)
    for name, d in [("trend", tr), ("ratio_matched", rm), ("effect_vs_scale", ev), ("seed_sd_by_size", sbs),
                    ("grid_3b", g3), ("grid_runs", runs)]:
        d.to_csv(out / f"{name}.csv", index=False)
        print(f"== {name}\n{d.round(3).to_string()}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    r = rm[(rm["pairs"] == "multi-axis") & ~rm["comparison"].str.startswith("[")]
    comps = [f"{p} -> {q}" for p, q in MATCHED]
    for i, sc in enumerate(SCORINGS):
        g = r[r["scoring"] == sc].set_index("comparison").reindex(comps)
        axes[0].errorbar(np.arange(4) + (i - 1) * 0.1, g["est"], yerr=[g["est"] - g["lo"], g["hi"] - g["est"]],
                         fmt="o", ms=5, capsize=2, label=SCORINGS[sc])
    axes[0].axhline(0.5, color="grey", lw=0.8, ls=":")
    axes[0].set_xticks(range(4), comps, fontsize=8)
    axes[0].set_ylabel("Decision accuracy")
    axes[0].legend(fontsize=7)
    e = ev[ev["families"] == "six 3B families"]
    for i, sc in enumerate(SCORINGS):
        g = e[e["scoring"] == sc].set_index("size").reindex(LADDER)
        axes[1].errorbar(np.arange(len(LADDER)) + (i - 1) * 0.1, g["share_decisive_est"],
                         yerr=[g["share_decisive_est"] - g["share_decisive_lo"], g["share_decisive_hi"] - g["share_decisive_est"]],
                         marker="o", ms=4, capsize=2, label=SCORINGS[sc])
    axes[1].set_xticks(range(len(LADDER)), LADDER)
    axes[1].set_xlabel("Model size")
    axes[1].set_ylabel("Share of pairs beyond 2 seed sd")
    fig.tight_layout()
    fig.savefig(out / "scale_trend.png", dpi=150)
    pd.concat([r.assign(panel="ratio matched, multi-axis"), e.assign(panel="effect vs scale, six 3B families")]).to_csv(
        out / "scale_trend.csv", index=False)                                        # rule 12
    plt.close(fig)


if __name__ == "__main__":
    main()
