"""ARR review (D, E): beyond the reference scale. At a fixed proxy-to-reference
size ratio, does decision accuracy rise as the reference grows (rankings that
stabilise with scale), or stay flat? Nothing above 3B exists, so the answer is
the trend inside the ladder plus the 3B rung.

Population. Pool `predictivity_seeds` with the rung above the reference
(`above_reference=True`, rq10's rule-10 exemption), read at the finals. The
decisions are the design pairs at the grid seed 1904 (`pair_sets`: multi- and
mono-axis, rule 15); the replicate seeds enter only the seed SD. Three scorings,
never pooled (`auto_reference_noise.rule_of`): benchmark accuracy, the bBPB
twins read against the reference's bBPB, and per-language BPB.
  ladder block  the seed-1904 families with a final at every rung 90M-1.7B (one
                family set for every reference), every proxy p < r, r in
                {350M, 600M, 1B, 1.7B};
  3B block      the six 3B families (`above_reference.DESIGNS["3B"]`), r up to 3B.
A decision counts where the task is above chance at p and at r (rule 1:
`predictivity`'s mask; its 3B column from the Wilson rule on the 3B runs,
`above_reference.gate_mask`) and its (task, p, r) cell has >= 3 pairs (rule 5).
The gate admits more tasks at a larger r, so every row carries its task count
and a `fixed` twin: per (block, scoring, pair set), the (task, design pair)
decisions present at every (p, r) (rule 13, `utils.fixed_population`), so one
set of decisions runs along the whole line (A-L30 has no bBPB at 3B: the 3B
block's fixed bBPB line is the five other families). `size-matched` drops the
decisions that move depth with a 600M cell on either side (RULES.md "Size
matching", `utils.size_matched`; the 3B block has no shallow family, so there
it equals `all gated`). Two decisive strata (ladder block only), against the
floor a DA near chance could be; z = |delta_ref| / (sqrt 2 s), s the
family-pooled replicate-seed SD (`review_reference_noise.family_sd`):
  `decisive at 1.7B (fixed), r<1.7B`  the (task, pair) decisions with z > 2 at
      1.7B, one set, scored against r in {350M, 600M, 1B}: the evaluated
      reference never selects its own decisions. This is the stratum the
      trend is read on.
  `decisive z>2 (per r)`  z > 2 at each evaluated reference: its composition
      changes with r (6.5 % of the decisions at 350M, 10.9 % at 1.7B) and it
      selects on the reference's own noise (a winner's curse), so it is
      descriptive only and never read for the trend.
Every cut is followed by rule 5 again.

Method. Pooled DA per (scoring, pair set, p, r), 95 % two-way cluster bootstrap
(tasks, a task and its twins one cluster, and families, resampled together;
`auto_reference_noise.boot`'s weighting). Trend: OLS over the cells
    DA = b0 + b1 log2(r/p) + b2 log2(r),
refitted on every bootstrap replicate: b2 is the change in DA per doubling of
the reference at a fixed ratio. `adjacent` fits DA = b0 + b2 log2(r) on the
consecutive rungs alone (ratios 2.0 for 175M -> 350M, ~1.7 elsewhere). A
bootstrap replicate that leaves a cell without a decision is NaN there and is
dropped from that line's fit (`n_reps` says how many were kept: all 500 in the
ladder block, fewer in the 3B block, whose CIs are therefore conditional on a
replicate covering every cell; `low_coverage` flags n_reps < 0.8 B). `p_boot` is the
two-sided p of a coefficient = 0 on the bootstrap's normal approximation (SE = CI width /
3.92; the percentile p cannot go below 1/B, which Holm over 30 lines would make 0.06), `p_holm` its Holm adjustment per (block, model,
term) over scorings, pair sets and populations: a slope read as non-zero on one line only
needs `p_holm` < 0.05. A line
whose cells do not vary (BPB at DA = 1) has no fit. Effect vs noise: per size, |delta| of every seed-1904
design pair over the task's seed SD (`auto_reference_noise.seed_table`: the
replicate seeds): first over the SD of the same size where it is replicated
(175M, 600M, 1B), then over the SD pooled over those sizes (`sd_source` says
where that pooled SD is extrapolated: 90M, 350M, 1.7B, 3B), gated at the size;
`fixed` keeps the (task, pair) decisions present at every size. Every row is
restricted to the tasks with a same-size SD at all three replicated sizes, so
the columns share one task set; the replicated configurations still differ
by size (175M and 600M: deep A L1, L2, L50; 1B: deep L1, L2, L30-A, L30-B). Each median carries a 95 %
interval (`_lo`/`_hi`): the weighted median under the same two-way cluster bootstrap (task clusters x
families, B draws); it treats the seed SD as known, so it understates the uncertainty of the ratio.
K = 1 against K > 1: decisions to 1.7B within the K = 1 (100 % English)
families against within K > 1, rule 5 re-applied per (task, proxy, regime),
on the (scoring, pair set, task) cells the K = 1 regime keeps, the difference bootstrapped with
shared weights. Per-language BPB is left out (one task, bpb_dclm, at K = 1).
The two regimes move different axes (`axes_moved`), a confound the table states; the
`mono-axis, deep vs shallow` rows are the like-for-like reading, the one decision both regimes make (the
`arch` pairs of those rows: L1 has one, so rule 5 is met by the regime's (task, proxy) cell, not by the pair).

Outputs (rq10_size_generalisation/pretraining/predictivity/review/):
    scale_trend_da_size_both_axes.csv              DA(p -> r) per block, population, scoring, pair set
    scale_trend_da_size_fit_both_axes.csv          the trend coefficients with their CIs
    scale_trend_da_size_3B_vs_1.7B_both_axes.csv   the 3B families: -> 3B and -> 1.7B on identical decisions
    scale_trend_effect_vs_seed_sd_both_axes.csv    median |delta| / seed SD per size, per block (ladder 90M-1.7B; 3B families to 3B)
    (the seed SD itself is rq02_decision_accuracy/pretraining/predictivity/arr/seed_sd.csv, `seed_table`)
    scale_trend_decisive_share_3B_vs_1.7B_both_axes.csv  the 3B families: share of decisions beyond two noise units
                                                   (family-pooled SD) at 1.7B and 3B on the same decisions, and the change
    scale_trend_da_size_by_L1_both_axes.csv        decisions within K = 1 (100 % English) against within K > 1
                                                   on the K = 1 tasks, the difference with its CI
    scale_trend_da_size_by_axis_mono_axis.csv      DA to 1.7B per moved axis, and without the unmatched 600M depth
                                                   pairs (recipe breadth; activation and optimizer rest on 3 pairs)
    scale_trend_recipe_levels.csv                  families per design level and size (seed 1904)
    scale_trend_3B_configs.csv                     the 3B finals: families and what they are scored on
    scale_trend_da_size_by_reference_both_axes.png / .csv

    cd src/signal-and-noise && python analysis/rq10_size_generalisation/review_scale_trend.py --finals <finals.pkl>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO), str(_REPO.parent)]

from analysis import grids as G  # noqa: E402
from analysis import style as S  # noqa: E402
from analysis.paths import SIZE_GENERALISATION  # noqa: E402
from analysis.rq02_decisive_pairs.auto_reference_noise import pair_frame, pair_sets_of, rule_of, seed_table  # noqa: E402
from analysis.rq02_decisive_pairs.review_reference_noise import family_sd  # noqa: E402
from analysis.rq10_size_generalisation.above_reference import DESIGNS, REFERENCE, gate_mask  # noqa: E402
from analysis.utils import (  # noqa: E402
    ANALYSIS_SIZES, DESIGN_AXES, GRID_SEED, MIN_PAIRS, NON_EMB, TARGET_SIZE, design_axes, finals, fixed_population, ladder_frame,
    pair_sets, passes_gate, size_matched, size_order)

POOL = "predictivity"
OUT = SIZE_GENERALISATION / "pretraining" / POOL / "review"
SCORINGS = ("accuracy", "bbpb", "bpb")
B = 500
plt.rcParams.update(S.RC)


def decisions(fin, rule, sd, mask, fams, refs) -> pd.DataFrame:
    """Every gated decision (rule 1) of every proxy below each reference, rule 5 per (task, p, r) and pair set,
    with its z at the reference over `sd`."""
    out = []
    for r in refs:
        sizes = [s for s in ANALYSIS_SIZES if NON_EMB[s] < NON_EMB[r]]
        d = pair_frame(fin, rule, sd, sd, mask, None, sizes, ref=r, fams=fams)
        out += [x[["task", "size", "pair", "a", "b", "axis", "agree", "rule", "z"]].astype({"z": "float32"}).assign(ref=r, axes=k)
                for k, x in pair_sets_of(d).items()]
    d = pd.concat(out, ignore_index=True)
    return d.astype({c: "category" for c in ("task", "size", "axis", "rule", "ref", "axes")})


def rule5(d: pd.DataFrame, keys=("rule", "axes", "task", "size", "ref")) -> pd.DataFrame:
    """Rule 5 again after a cut: the cells keeping at least MIN_PAIRS pairs."""
    return d[d.groupby(list(keys), observed=True)["pair"].transform("size") >= MIN_PAIRS]


def fixed(d: pd.DataFrame, line=("rule", "axes")) -> pd.DataFrame:
    """The (task, design pair) decisions present at every (p, r) of their line (rule 13)."""
    d = d.assign(tp=d["task"].cat.codes.astype("int64") * 100_000 + d["pair"])
    c = d.assign(pr=d["size"].cat.codes * 100 + d["ref"].cat.codes, n=1)
    keep = fixed_population(c, list(line), "pr", "n", task="tp")
    return d[d["tp"].isin(set(keep["tp"]))].drop(columns="tp")


def boot_cells(d: pd.DataFrame, keys: list, n_fams: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Pooled DA per `keys` and its B two-way cluster-bootstrap replicates (tasks with their twins, and
    families; a pair weighs by the product of its families' multiplicities, as `auto_reference_noise.boot`)."""
    rng = np.random.default_rng(0)
    t = pd.factorize(d["task"].astype(str).map(G.base))[0]
    agg = (d.assign(t=t, y=d["agree"].astype(float)).groupby([*keys, "t", "a", "b"], observed=True)["y"]
           .agg(ys="sum", n="size").reset_index())
    g = agg.groupby(keys, observed=True).ngroup().to_numpy(); ng = g.max() + 1
    tt, a, b, ys, n = (agg[c].to_numpy() for c in ("t", "a", "b", "ys", "n"))
    nt = t.max() + 1
    reps = np.empty((B, ng))
    for i in range(B):
        wt = np.bincount(rng.integers(0, nt, nt), minlength=nt)
        wf = np.bincount(rng.integers(0, n_fams, n_fams), minlength=n_fams)
        w = wt[tt] * wf[a] * wf[b]
        with np.errstate(invalid="ignore"):
            reps[i] = np.bincount(g, w * ys, ng) / np.bincount(g, w * n, ng)
    cells = d.groupby(keys, observed=True).agg(da=("agree", "mean"), n_pairs=("agree", "size"),
                                               n_tasks=("task", "nunique"), n_design_pairs=("pair", "nunique")).reset_index()
    cells["lo"], cells["hi"] = np.nanpercentile(reps, [2.5, 97.5], axis=0)
    return cells, reps


def fits(cells: pd.DataFrame, reps: np.ndarray, line: list) -> pd.DataFrame:
    """Per line, OLS of the cell DAs on log2(r/p) and log2(r) (all cells) and on log2(r) (adjacent rungs),
    with percentile CIs over the bootstrap replicates."""
    rows = []
    lp, lr = np.log2(cells["size"].astype(str).map(NON_EMB)), np.log2(cells["ref"].astype(str).map(NON_EMB))
    order = size_order(set(cells["size"].astype(str)) | set(cells["ref"].astype(str)))
    adjacent = [order.index(r) - order.index(p) == 1 for p, r in zip(cells["size"].astype(str), cells["ref"].astype(str))]
    for key, g in cells.groupby(line, observed=True):
        for model, sel, cols in (("log2(r/p) + log2(r)", np.ones(len(g), bool), ("log2(r/p)", "log2(r)")),
                                 ("adjacent: log2(r)", np.array(adjacent)[g.index], ("log2(r)",))):
            idx = g.index[sel]
            X = np.column_stack([np.ones(len(idx))] + [(lr - lp if c == "log2(r/p)" else lr)[idx] for c in cols])
            if len(idx) <= X.shape[1]:
                continue
            beta = np.linalg.lstsq(X, cells.loc[idx, "da"].to_numpy(), rcond=None)[0]
            R = reps[:, idx]; R = R[~np.isnan(R).any(axis=1)]
            if np.ptp(cells.loc[idx, "da"]) == 0:
                continue
            bb = np.linalg.lstsq(X, R.T, rcond=None)[0]
            for j, c in enumerate(cols, 1):
                lo, hi = np.percentile(bb[j], [2.5, 97.5])
                rows.append(dict(zip(line, key)) | {"model": model, "term": c, "coef": beta[j], "lo": lo, "hi": hi,
                                                    "p_boot_le0": float((bb[j] < 1e-12).mean()), "n_cells": len(idx),
                                                    "n_reps": len(R), "low_coverage": len(R) < .8 * B})
    return pd.DataFrame(rows)


def effect_vs_noise(fin, rule, mask, fams, sizes, sd, per_size) -> pd.DataFrame:
    """Per size, pair set and scoring: |delta| of the seed-1904 design pairs over the seed SD of that size
    (where replicated) and over the pooled one, gated at the size; `fixed` keeps the (task, pair)
    decisions present at every size."""
    grid = fin[(fin["seed"] == GRID_SEED) & fin["family"].isin(fams) & fin["task"].isin(rule.index)]
    sets = pair_sets(design_axes(grid))
    replicated = set(per_size.index.get_level_values("size"))
    long = []
    for size in sizes:
        W = grid[grid["size"] == size].pivot_table(index="task", columns="family", values="primary_score")
        W = W[passes_gate(mask, W.index, size).to_numpy()]
        for axes in ("multi-axis", "mono-axis"):
            pl = [(a, b) for a, b in sets[axes] if a in W and b in W]
            D = pd.DataFrame(np.abs(W[[a for a, _ in pl]].to_numpy() - W[[b for _, b in pl]].to_numpy()), index=W.index,
                             columns=[f"{a}|{b}" for a, b in pl])
            x = D.stack().rename("delta").rename_axis(["task", "pair"]).reset_index().assign(size=size, axes=axes)
            x["size_sd"] = x["task"].map(per_size.xs(size)) if size in replicated else np.nan
            long.append(x)
    x = pd.concat(long, ignore_index=True)
    x["rule"], x["ratio"], x["ratio_size_sd"] = x["task"].map(rule), x["delta"] / x["task"].map(sd), x["delta"] / x["size_sd"]
    have = per_size.unstack("size").reindex(columns=sorted(replicated)).dropna().index     # one task set for every column
    x = x[x["task"].isin(have)].dropna(subset=["ratio"])
    full = x.groupby(["axes", "task", "pair"])["size"].transform("nunique") == len(sizes)
    rows = []
    for pop, y in (("all gated", x), ("fixed", x[full])):
        for (r, axes, size), z in y.groupby(["rule", "axes", "size"]):
            k = 100 if r == "accuracy" else 1
            rows.append({"population": pop, "rule": r, "axes": axes, "size": size, "n_tasks": z["task"].nunique(),
                         "n_decisions": len(z), "median_delta_over_size_sd": z["ratio_size_sd"].median(),
                         "median_delta_over_pooled_sd": z["ratio"].median(),
                         "sd_source": "same size" if size in replicated else "pooled 175M-1B (extrapolated)",
                         "median_abs_delta": k * z["delta"].median(),
                         "median_size_sd": k * z.drop_duplicates("task")["size_sd"].median(),
                         "median_pooled_sd": k * sd.reindex(z["task"].unique()).median(),
                         "share_z_gt_2_pooled_sd": float((z["ratio"] / np.sqrt(2) > 2).mean())})
    out = pd.DataFrame(rows)
    # 95 % intervals of the two medians: weighted medians under the two-way cluster bootstrap (task clusters x
    # families, a decision weighing by its cluster's multiplicity times its two families'), shared draws
    rng = np.random.default_rng(0)
    fi = {f: i for i, f in enumerate(fams)}
    t = pd.factorize(x["task"].map(G.base))[0]; nt = t.max() + 1
    ab = x["pair"].str.split("|", expand=True)
    x = x.assign(t=t, fa=ab[0].map(fi).to_numpy(), fb=ab[1].map(fi).to_numpy())
    draws = [(np.bincount(rng.integers(0, nt, nt), minlength=nt), np.bincount(rng.integers(0, len(fams), len(fams)),
                                                                              minlength=len(fams))) for _ in range(B)]
    full = x.groupby(["axes", "task", "pair"])["size"].transform("nunique") == len(sizes)
    ci = {}
    for pop, y in (("all gated", x), ("fixed", x[full])):
        for key, z in y.groupby(["rule", "axes", "size"]):
            for col in ("ratio_size_sd", "ratio"):
                q = z.dropna(subset=[col]).sort_values(col)
                if q.empty:
                    continue
                v, tt, a, b = (q[c].to_numpy() for c in (col, "t", "fa", "fb"))
                med = []
                for wt, wf in draws:
                    c = np.cumsum(wt[tt] * wf[a] * wf[b])
                    med.append(v[np.searchsorted(c, c[-1] / 2)] if c[-1] > 0 else np.nan)
                ci[(pop, *key, col)] = np.nanpercentile(med, [2.5, 97.5])
    for col, name in (("ratio_size_sd", "median_delta_over_size_sd"), ("ratio", "median_delta_over_pooled_sd")):
        lohi = [ci.get((p, r, a, sz, col), (np.nan, np.nan)) for p, r, a, sz in out[["population", "rule", "axes", "size"]].to_numpy()]
        out[f"{name}_lo"], out[f"{name}_hi"] = np.array(lohi).T
    out["non_emb"] = out["size"].map(NON_EMB)
    return out.sort_values(["population", "rule", "axes", "non_emb"]).drop(columns="non_emb")


def decisive_share(fin, rule, mask, fams, s, sizes=(TARGET_SIZE, REFERENCE)) -> pd.DataFrame:
    """Share of decisive decisions (|delta| / (sqrt 2 s) > 2, s the family-pooled seed SD) at each of `sizes`, on the
    (task, pair) decisions gated at both, with the paired difference; same two-way cluster bootstrap as above."""
    grid = fin[(fin["seed"] == GRID_SEED) & fin["family"].isin(fams) & fin["task"].isin(s.index)]
    sets, fi, rng, rows = pair_sets(design_axes(grid)), {f: i for i, f in enumerate(fams)}, np.random.default_rng(0), []
    for axes in ("mono-axis", "multi-axis"):
        long = []
        for size in sizes:
            W = grid[grid["size"] == size].pivot_table(index="task", columns="family", values="primary_score")
            W = W[passes_gate(mask, W.index, size).to_numpy()]
            pl = [(a, b) for a, b in sets[axes] if a in W and b in W]
            z = np.abs(W[[a for a, _ in pl]].to_numpy() - W[[b for _, b in pl]].to_numpy()) / np.sqrt(2)
            z /= s.reindex(W.index).to_numpy()[:, None]
            D = pd.DataFrame(np.where(np.isnan(z), np.nan, z > 2), W.index, [f"{a}|{b}" for a, b in pl])
            long.append(D.stack().rename(size).rename_axis(["task", "pair"]))      # stack drops the missing decisions
        w = pd.concat(long, axis=1, join="inner").reset_index()
        for r, y in w.groupby(w["task"].map(rule)):
            t = pd.factorize(y["task"].map(G.base))[0]
            ab = y["pair"].str.split("|", expand=True)
            a, b, v = ab[0].map(fi).to_numpy(), ab[1].map(fi).to_numpy(), y[list(sizes)].to_numpy()
            reps = []
            for _ in range(B):
                ww = (np.bincount(rng.integers(0, t.max() + 1, t.max() + 1), minlength=t.max() + 1)[t]
                      * (wf := np.bincount(rng.integers(0, len(fams), len(fams)), minlength=len(fams)))[a] * wf[b])
                reps.append(v.T @ ww / ww.sum() if ww.sum() else [np.nan] * len(sizes))
            reps = np.array(reps)
            row = {"rule": r, "axes": axes, "n_tasks": y["task"].nunique(), "n_decisions": len(y)}
            for i, size in enumerate(sizes):
                row |= {f"share_{size}": v[:, i].mean(), **dict(zip((f"lo_{size}", f"hi_{size}"), np.nanpercentile(reps[:, i], [2.5, 97.5])))}
            d = reps[:, 1] - reps[:, 0]
            rows.append(row | {"diff": v[:, 1].mean() - v[:, 0].mean(), "diff_lo": np.nanpercentile(d, 2.5), "diff_hi": np.nanpercentile(d, 97.5)})
    return pd.DataFrame(rows)


def figure(c: pd.DataFrame, c3: pd.DataFrame, ev: pd.DataFrame, path: Path) -> None:
    """Row 1: DA(p -> r) against the reference size, a line per proxy (ladder block, all gated tasks, mono-axis),
    the 3B families' DA to 3B as open markers (fixed decisions). Row 2: median |delta| / seed SD per size, both
    pair sets, over the same size's SD (markers, where replicated) and over the pooled SD (thin line)."""
    fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.4))
    drawn = []
    for j, (r, lab) in enumerate((("accuracy", "Accuracy"), ("bbpb", "bBPB"), ("bpb", "Per-language BPB"))):
        ax = axs[0, j]
        g = c[(c["rule"] == r) & (c["axes"] == "mono-axis") & (c["population"] == "all gated")]
        for p, h in g.groupby("size", observed=True):
            h = h.assign(x=h["ref"].astype(str).map(NON_EMB)).sort_values("x")
            ax.errorbar(h["x"], h["da"], yerr=[h["da"] - h["lo"], h["hi"] - h["da"]], fmt="-o", ms=3.5, lw=1.2, capsize=2,
                        color=S.SIZE_COLOR[str(p)], label=f"{p} proxy")
            drawn.append(h.assign(panel="ladder"))
        h = c3[(c3["rule"] == r) & (c3["axes"] == "mono-axis") & (c3["ref"] == REFERENCE)]
        for _, q in h.iterrows():
            ax.plot(NON_EMB[REFERENCE], q["da"], "o", mfc="none", color=S.SIZE_COLOR[str(q["size"])], ms=5)
        drawn.append(h.assign(panel="3B families"))
        ax.axhline(.5, color=S.MUTED, lw=.7, ls=":")
        ax.set_xscale("log"); ax.set_xticks([NON_EMB[s] for s in ("350M", "600M", "1B", TARGET_SIZE, REFERENCE)])
        ax.set_xticklabels(["350M", "600M", "1B", TARGET_SIZE, REFERENCE]); ax.minorticks_off()
        ax.set_ylim(.3, 1.02); ax.set_title(f"{lab}: DA to the reference", loc="left", fontsize=9)
        ax.set_xlabel("Reference size"); ax.grid(color=S.GRID, lw=.6); S.clean(ax)
        ax = axs[1, j]
        for axes, ls in (("mono-axis", "-"), ("multi-axis", "--")):
            h = ev[(ev["rule"] == r) & (ev["axes"] == axes) & (ev["population"] == "fixed")]
            h = h.assign(x=h["size"].map(NON_EMB)).sort_values("x")
            q = h.dropna(subset=["median_delta_over_size_sd"])
            ax.errorbar(q["x"], q["median_delta_over_size_sd"], yerr=[q["median_delta_over_size_sd"] - q["median_delta_over_size_sd_lo"],
                        q["median_delta_over_size_sd_hi"] - q["median_delta_over_size_sd"]], ls=ls, marker="o", ms=4,
                        capsize=2, color=S.INK, label=f"{axes}, same-size SD ({int(h['n_tasks'].median()) if len(h) else 0} tasks)")
            ax.plot(h["x"], h["median_delta_over_pooled_sd"], ls=ls, lw=.8, color=S.MUTED, label=f"{axes}, pooled SD")
            ax.fill_between(h["x"], h["median_delta_over_pooled_sd_lo"], h["median_delta_over_pooled_sd_hi"], color=S.MUTED,
                            alpha=.15, lw=0)
            drawn.append(h.assign(panel="effect / seed SD"))
        ax.set_xscale("log"); sz = size_order(ev["size"].unique())
        ax.set_xticks([NON_EMB[s] for s in sz]); ax.set_xticklabels(sz); ax.minorticks_off()
        ax.set_xlabel("Model size"); ax.set_title(f"{lab}: median |Δ| / seed SD", loc="left", fontsize=9)
        if r == "bpb":
            ax.set_yscale("log")
        ax.legend(fontsize=6.5, frameon=False); ax.grid(color=S.GRID, lw=.6); S.clean(ax)
    axs[0, 0].set_ylabel("DA-size, mono-axis (95 % cluster bootstrap)"); axs[1, 0].set_ylabel("Median |Δ| / seed SD")
    axs[0, 0].legend(fontsize=6.5, frameon=False, loc="lower left", ncol=2)
    fig.suptitle("DA(p → r): lines, the 32 seed-1904 families complete to 1.7B, all gated decisions; open markers, the"
                 " six 3B families → 3B, the decisions present at every (p, r) (bBPB: five families);\n"
                 "below: design-pair gap over the seed SD (same size where replicated, else pooled), "
                 "decisions present at every size, multi-axis dashed; bars and bands: 95 % cluster bootstrap of the median "
                 "(tasks x families, seed SD held fixed)", fontsize=8.5)
    fig.tight_layout()
    S.save(fig, path)
    pd.concat(drawn, ignore_index=True).to_csv(path.with_suffix(".csv"), index=False)


def setup(finals_pkl: Path | None):
    """The finals, scorings, gate, family seed SD and the two blocks' families, shared with
    `review_family_reliability.py`."""
    fin = pd.read_pickle(finals_pkl) if finals_pkl else finals(ladder_frame("predictivity_seeds", above_reference=True))
    fin = fin[fin["frac"] > .99]          # the bBPB store stops early on 11 cells: a last row before the end is no final
    rule = rule_of(fin["task"].unique())
    rule = rule[rule.isin(SCORINGS)]
    mask = gate_mask(fin, POOL, REFERENCE)
    per_size, sd, _ = seed_table(fin[fin["size"] != REFERENCE], rule)
    fsd = family_sd(per_size, rule)
    grid = fin[fin["seed"] == GRID_SEED]
    attrs = design_axes(grid)
    have = grid.groupby("family")["size"].agg(set)
    ladder = sorted(f for f, s in have.items() if set(ANALYSIS_SIZES) <= s)
    three = sorted(attrs.index[DESIGNS["3B"](attrs)])
    return fin, rule, mask, per_size, sd, fsd, grid, attrs, have, ladder, three


def main(finals_pkl: Path | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fin, rule, mask, per_size, sd, fsd, grid, attrs, have, ladder, three = setup(finals_pkl)
    print(f"ladder block: {len(ladder)} of {len(have)} seed-1904 families complete 90M-1.7B "
          f"(dropped: {sorted(set(have.index) - set(ladder))}); 3B block: {three}")

    # 3B configurations (review E)
    f3 = fin[fin["size"] == REFERENCE].assign(rule=lambda x: x["task"].map(rule).fillna(x["kind"]))
    cfg = f3.groupby(["family", "seed", "L", "ladder", "data", "rule"])["task"].nunique().unstack("rule", fill_value=0)
    cfg.reset_index().to_csv(OUT / "scale_trend_3B_configs.csv", index=False); print(cfg.to_string())

    # recipe breadth: families per design level and size, at the grid seed
    lv = pd.concat([grid.drop_duplicates(["family", "size"]).groupby([ax, "size"])["family"].nunique()
                    .rename("n_families").reset_index().rename(columns={ax: "level"}).assign(axis=ax)
                    for ax in [*DESIGN_AXES[:-1], "data"]])
    lv = lv.pivot_table(index=["axis", "level"], columns="size", values="n_families", fill_value=0)
    lv[size_order(lv.columns)].reset_index().to_csv(OUT / "scale_trend_recipe_levels.csv", index=False)

    out = {}
    for block, fams, refs in (("ladder", ladder, ["350M", "600M", "1B", TARGET_SIZE]),
                              ("3B", three, ["350M", "600M", "1B", TARGET_SIZE, REFERENCE])):
        d = decisions(fin, rule, fsd, mask, fams, refs)
        arch = design_axes(fin[(fin["seed"] == GRID_SEED) & fin["family"].isin(fams)])["arch"].to_numpy()   # pair_frame's order
        moves_arch = arch[d["a"].to_numpy()] != arch[d["b"].to_numpy()]
        at600 = (d["size"].astype(str) == "600M") | (d["ref"].astype(str) == "600M")
        cs, fs = [], []
        pops = [("all gated", d), ("fixed", rule5(fixed(d))), ("size-matched", rule5(d[~(moves_arch & at600.to_numpy())]))]
        if block == "ladder":
            dec = d.loc[(d["ref"] == TARGET_SIZE) & (d["z"] > 2), ["rule", "axes", "task", "pair"]].drop_duplicates()
            early = d[d["ref"] != TARGET_SIZE].merge(dec, on=["rule", "axes", "task", "pair"])
            pops += [(f"decisive at {TARGET_SIZE} (fixed), r<{TARGET_SIZE}", rule5(early.astype({c: "category" for c in ("task", "size", "ref")}))),
                     ("decisive z>2 (per r)", rule5(d[d["z"] > 2]))]
        for pop, x in pops:
            c, reps = boot_cells(x, ["rule", "axes", "size", "ref"], len(fams))
            cs.append(c.assign(population=pop)); fs.append(fits(c, reps, ["rule", "axes"]).assign(population=pop))
        out[block] = (d, pd.concat(cs, ignore_index=True).assign(block=block), pd.concat(fs, ignore_index=True).assign(block=block))
    cells = pd.concat([out[b][1] for b in out], ignore_index=True)
    cells["ratio"] = cells["ref"].astype(str).map(NON_EMB) / cells["size"].astype(str).map(NON_EMB)
    cells.to_csv(OUT / "scale_trend_da_size_both_axes.csv", index=False)
    fit = pd.concat([out[b][2] for b in out], ignore_index=True)
    # two-sided bootstrap p of b = 0 and Holm per (block, model, term) over scorings, pair sets and populations:
    # "the reference trend is significant on X only" is a pick among those lines
    fit["p_boot"] = 2 * norm.sf(np.abs(fit["coef"]) / ((fit["hi"] - fit["lo"]) / (2 * norm.ppf(.975))))
    fit["p_holm"] = fit.groupby(["block", "model", "term"])["p_boot"].transform(lambda p: multipletests(p, method="holm")[1])
    fit.to_csv(OUT / "scale_trend_da_size_fit_both_axes.csv", index=False)
    print(fit.round(3).to_string())

    # the 3B families: -> 3B against -> 1.7B on identical decisions, the difference bootstrapped with shared weights
    d3 = out["3B"][0]
    d3 = d3[d3["ref"].isin([TARGET_SIZE, REFERENCE]) & (d3["size"].astype(str) != TARGET_SIZE)]
    k = ["rule", "axes", "task", "size", "pair"]
    both = d3.groupby(k, observed=True)["ref"].transform("nunique") == 2
    c, reps = boot_cells(rule5(d3[both]), ["rule", "axes", "size", "ref"], len(three))
    i3 = c.index[c["ref"] == REFERENCE]; i17 = c.index[c["ref"] == TARGET_SIZE]
    diff = reps[:, i3] - reps[:, i17]
    cmp_ = (c.loc[i3, ["rule", "axes", "size", "n_pairs", "n_tasks"]].reset_index(drop=True)
            .assign(da_3B=c.loc[i3, "da"].to_numpy(), da_17B=c.loc[i17, "da"].to_numpy(),
                    diff_lo=np.nanpercentile(diff, 2.5, axis=0), diff_hi=np.nanpercentile(diff, 97.5, axis=0)))
    cmp_.to_csv(OUT / f"scale_trend_da_size_{REFERENCE}_vs_{TARGET_SIZE}_both_axes.csv", index=False)
    print(cmp_.round(3).to_string())

    # K = 1 (100 % English) against K > 1, decisions to 1.7B within one regime, on the English tasks K = 1 trains
    d = out["ladder"][0]
    d = d[(d["ref"] == TARGET_SIZE) & (d["rule"] != "bpb")]
    al = design_axes(grid[grid["family"].isin(ladder)])          # pair_frame's family order
    Ls = al["L"].to_numpy()
    la, lb = Ls[d["a"].to_numpy()], Ls[d["b"].to_numpy()]
    d = d.assign(regime=np.where((la == 1) & (lb == 1), "within K=1", np.where((la > 1) & (lb > 1), "within K>1", "across")))
    d = d[d["regime"] != "across"]
    d = rule5(d, ("rule", "axes", "regime", "task", "size"))
    d = d.merge(d[d["regime"] == "within K=1"][["rule", "axes", "task"]].drop_duplicates(), on=["rule", "axes", "task"])
    c, reps = boot_cells(d, ["rule", "axes", "regime"], len(ladder))
    i1, i2 = c.index[c["regime"] == "within K=1"], c.index[c["regime"] == "within K>1"]
    diff = reps[:, i1] - reps[:, i2]
    c.loc[i1, "diff_vs_K>1"] = c.loc[i1, "da"].to_numpy() - c.loc[i2, "da"].to_numpy()
    c.loc[i1, "diff_lo"], c.loc[i1, "diff_hi"] = np.nanpercentile(diff, 2.5, axis=0), np.nanpercentile(diff, 97.5, axis=0)
    mix = (d[d["axes"] == "mono-axis"].drop_duplicates(["regime", "pair"]).groupby("regime", observed=True)["axis"]
           .agg(lambda v: ", ".join(f"{k} {n}" for k, n in v.value_counts().items() if n)))
    c["axes_moved"] = c["regime"].map(mix).where(c["axes"] == "mono-axis")
    # like for like: the one decision both regimes make, deep vs shallow (the mono-axis `arch` pairs of the
    # rows above, so rule 5 is met by the regime's (task, proxy) cell and the DA reads one of its pairs)
    a = d[(d["axes"] == "mono-axis") & (d["axis"] == "arch")].assign(axes="mono-axis, deep vs shallow")
    ca, reps = boot_cells(a, ["rule", "axes", "regime"], len(ladder))
    j1, j2 = ca.index[ca["regime"] == "within K=1"], ca.index[ca["regime"] == "within K>1"]
    ca.loc[j1, "diff_vs_K>1"] = ca.loc[j1, "da"].to_numpy() - ca.loc[j2, "da"].to_numpy()
    diff = reps[:, j1] - reps[:, j2]
    ca.loc[j1, "diff_lo"], ca.loc[j1, "diff_hi"] = np.nanpercentile(diff, 2.5, axis=0), np.nanpercentile(diff, 97.5, axis=0)
    c = pd.concat([c, ca.assign(axes_moved="arch")], ignore_index=True)
    c.to_csv(OUT / "scale_trend_da_size_by_L1_both_axes.csv", index=False); print(c.round(3).to_string())

    # recipe breadth: DA to 1.7B per moved axis, pooled over the proxies, the 600M depth pairs flagged
    m = out["ladder"][0]
    m = m[(m["ref"] == TARGET_SIZE) & (m["axes"] == "mono-axis")]
    m = m.assign(size_matched=[size_matched(a, p) for a, p in zip(m["axis"].astype(str), m["size"].astype(str))])
    k = ("rule", "axis", "task", "size")
    c, _ = boot_cells(rule5(m, k), ["rule", "axis"], len(ladder))
    c2, _ = boot_cells(rule5(m[m["size_matched"]], k), ["rule", "axis"], len(ladder))
    c = c.merge(c2[["rule", "axis", "da", "n_pairs"]], on=["rule", "axis"], suffixes=("", "_size_matched"))
    c.to_csv(OUT / "scale_trend_da_size_by_axis_mono_axis.csv", index=False); print(c.round(3).to_string())

    ev = pd.concat([effect_vs_noise(fin, rule, mask, ladder, ANALYSIS_SIZES, sd, per_size).assign(block="ladder"),
                    effect_vs_noise(fin, rule, mask, three, [*ANALYSIS_SIZES, REFERENCE], sd, per_size).assign(block="3B")],
                   ignore_index=True)
    ev.to_csv(OUT / "scale_trend_effect_vs_seed_sd_both_axes.csv", index=False); print(ev.round(3).to_string())
    ds = decisive_share(fin, rule, mask, three, fsd)
    ds.to_csv(OUT / "scale_trend_decisive_share_3B_vs_1.7B_both_axes.csv", index=False); print(ds.round(3).to_string())
    figure(cells[cells["block"] == "ladder"], cells[(cells["block"] == "3B") & (cells["population"] == "fixed")],
           ev[ev["block"] == "ladder"], OUT / "scale_trend_da_size_by_reference_both_axes.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--finals", type=Path, help="a pickle of finals(ladder_frame('predictivity_seeds', above_reference=True))")
    main(ap.parse_args().finals)
