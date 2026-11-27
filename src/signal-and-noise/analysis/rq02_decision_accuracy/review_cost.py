"""ARR review L (Uas1 W1, z9kP Q2): what a proxy costs, what its wrong decisions cost, and when it pays.

Population. Exactly review A's (`review_regret.py`): the seed-1904 finals of `predictivity_seeds`, proxies
90M-1B against the 1.7B final, decisions from `auto_reference_noise.pair_frame` (gated at the proxy and at
1.7B, rule 1; >= MIN_PAIRS pairs per (task, size), rule 5), multi- and mono-axis pairs, three scorings never
pooled (accuracy in points; bBPB and per-language BPB in % of the task's mean 1.7B score), regret per decision =
|Δ_ref| when the proxy orders the pair unlike 1.7B, |Δ_ref|/2 on a proxy tie (`review_regret.cost`). Two views:
`per task` (one benchmark-language task decides) and `suite mean` (the mean over the tasks the pair reads,
`review_regret.mean_choice`).

L1 Cost of a proxy. N (non-embedding, `NON_EMB`), D = 100N (`utils.train_tokens`, Table 2), C = 6ND, its share of
a 1.7B run; and the measured pretraining node-hours per run, plan/compute-costs.md "By size" (kept pretrain
node-hours, CSCS only, 2026-10-11) over the cells of that size in the ladder report, eval + bpb node-hours per run
beside it. Azure runs are not in the accounting, so a size partly trained there reads cheaper than it is. A node is
one CSCS Clariden node of four GH200 (`gpus_per_node` of plan/compute-costs.json), so GPU-hours = 4 x node-hours.
The 3B rung (above the reference, rule 10) is written to rq10's review folder, the one place the 3B rung belongs.

L2 Regret in compute units. Slope = the gain per doubling of compute between 1B and 1.7B (log2 of 6ND, 1.59
doublings), per (task, configuration), in the regret's own unit and orientation, on the tasks of the decision
set that are above chance at 1B and 1.7B (rule 1). Compute-equivalent regret = mean regret per decision / mean
slope, in doublings; `extra_compute` = 2^doublings - 1, the share of the reference run that buys the gain a
wrong decision loses, assuming the 1B -> 1.7B slope. Interval: one joint two-way bootstrap (task clusters
`grids.base` x configurations, 1000 reps) of numerator and slope, percentile interval of the ratio;
`slope_lo` <= 0 flags an unstable ratio. The suite-mean view resamples the tasks too (`suite_rows`, as
`review_regret.suite_band`): per replicate each pair's mean gaps and each family's mean slope are recomputed over
the drawn task clusters, the configurations weigh the pairs and the slopes.

Gate (`gate` column, as review A). The per-task view ranks one task against the reference and is gated at the proxy
and at 1.7B (rule 1). The suite mean is a developer's choice made before the reference exists, so it is also read
with the gate at the proxy only (`proxy only`, the reading to quote, rule 11); the slope stays gated at 1B and
1.7B (a cross-size fit, rule 1). Population as review A, including its final-checkpoint filter (`frac` > 0.99: the
bBPB store stops early on 11 cells).

Noise floor. A wrong order against a single-seed reference is partly the reference's noise. Floor = the
normalised regret of a same-size rerun: at 175M, 600M (seeds 64, 313) and 1B (28, 1797), the replicate seed's
order of the replicated configurations (175M/600M: deep A L1, L2, L50; 1B: deep L1, L2, L30-A, L30-B) scored
against seed 1904's at the same size, gated at that size, two-way bootstrap. 3-4 configurations, 3-6 pairs:
descriptive. The 1.7B floor is not measurable (no replicates); the 1B floor stands in for it. Beside it, the 1B
proxy (seed 1904) against 1.7B on exactly the 1B floor's configurations and tasks, so floor and proxy regret are
read on identical decisions.

L3 Frontier and break-even. One point per (scoring, view, pair set, proxy size): x = cost share of a 1.7B run
(FLOPs and measured), y = normalised regret with its 95 % interval, `net_of_floor` = y - the 1B floor (interval:
y_lo - floor_hi, y_hi - floor_lo, conservative). Pareto set on (measured cost, y) per pair set and scoring. Break-even: a
two-way decision costs 2 C_p at the proxy and 2 C_r at 1.7B; the proxy pays while 2 (C_r - C_p) > extra_compute
x C_target, so `breakeven_target` = 2 (1 - C_p/C_r) / extra_compute, in 1.7B runs (C from 6ND;
`breakeven_target_measured` from the measured node-hours), under the assumptions that the 1B -> 1.7B gain and
the 1.7B regret carry to the target (rq10's review_scale_trend bounds that to 3B only) and that the 1.7B decision
itself loses nothing: the regret is read against one 1.7B seed, so part of it is the reference's own noise (the
floor), and break-even is conservative for the proxy. Its interval carries the regret's and the slope's
uncertainty, not the cost's (measured, no interval).

Absolute cost (`_flops`, `_node_h`, intervals carried through the monotone maps from the doubling intervals; the cost
itself is measured, without an interval): `extra_compute` x one 1.7B run is the reference compute a wrong decision's
lost gain is worth, per decision (`regret_doublings`, the expected loss of one proxy decision) and per WRONG decision
(`wrong_doublings` = mean regret over the wrong decisions / slope, a proxy tie counting 1/2); `breakeven_target` x one
1.7B run is the target run at which the proxy stops paying (FLOPs from 6ND, node-hours from the measured cost);
`saving` = 2 (C_r - C_p), what reading a two-way decision at the proxy instead of at 1.7B saves.

Outputs (pretraining/predictivity/review/):
    cost_per_size.csv                         L1 (90M-1.7B); rq10's review/cost_per_size_above_reference.csv the 3B rung
    cost_noise_floor_da_size_multi_axes.csv   the floor
    cost_regret_da_size_both_axes.csv / .png  L2 + L3, one row per (pairs, rule, view, size); the frontier figure.
                                              Two rules beside the three scorings (CSV only, not drawn): `bbpb_acc`,
                                              the accuracy decisions ordered by the bBPB twin at the proxy and scored
                                              in accuracy at 1.7B, and `accuracy_twin`, the same decisions ordered by
                                              accuracy (the accuracy decisions whose two configurations both have a
                                              bBPB twin score); both read the accuracy noise floor
    cost_bbpb_vs_accuracy_da_size_both_axes.csv  bbpb_acc - accuracy_twin per (gate, pairs, view, size): DA,
                                              normalised and mean regret, regret in doublings, each with its 95 %
                                              interval on the same two-way bootstrap draws of identical decisions

    cd src/signal-and-noise && PYTHONPATH=$PWD:$PWD/.. OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 \\
      ../../.venv/bin/python analysis/rq02_decision_accuracy/review_cost.py --finals <finals_seeds_aboveref.pkl>
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO), str(_REPO.parent)]

from analysis import grids as G  # noqa: E402
from analysis import style as S  # noqa: E402
from analysis.paths import DECISION_ACCURACY, SIZE_GENERALISATION  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import load_mask  # noqa: E402
from analysis.rq02_decision_accuracy.review_regret import RULES, SIGN, cost  # noqa: E402
from analysis.rq02_decisive_pairs.auto_reference_noise import CFG, min_pairs, pair_frame, pair_sets_of, rule_of, seed_table  # noqa: E402
from analysis.utils import (GRID_SEED, MIN_PAIRS, NON_EMB, SMALL_SIZES, TARGET_SIZE, design_axes, passes_gate,
                            train_tokens)  # noqa: E402

POOL = "predictivity"
OUT = DECISION_ACCURACY / "pretraining" / POOL / "review"
OUT_ABOVE = SIZE_GENERALISATION / "pretraining" / POOL / "review"     # the 3B rung's cost (rule 10: rq10 only)
COSTS_MD = Path(__file__).resolve().parents[4] / "plan" / "compute-costs.md"
SIZES = SMALL_SIZES + [TARGET_SIZE]
SLOPE_FROM = "1B"
K_WAY = 2
N_BOOT = 1000
STATS = ("da", "norm_regret", "mean_regret", "slope", "regret_doublings", "wrong_doublings")


def flops(size: str) -> float:
    return 6 * NON_EMB[size] * train_tokens(size, "deep")


def cost_table(fin: pd.DataFrame, sizes=SIZES) -> pd.DataFrame:
    """L1: per size, FLOPs and measured node-hours per run, as shares of a 1.7B run (`sizes` must hold it)."""
    md = COSTS_MD.read_text().split("## By size")[1].split("##")[0]
    nh = {}
    for line in md.splitlines():
        c = [x.strip() for x in line.strip("|").split("|")]
        if len(c) > 7 and c[0] in NON_EMB:
            kept = lambda s: float(s.split("/")[0].replace(",", ""))
            nh[c[0]] = {"pretrain": kept(c[4]), "eval_bpb": kept(c[5]) + kept(c[6])}
    cells = fin.groupby("size")["model"].nunique()
    rows = []
    gpus = json.loads(COSTS_MD.with_suffix(".json").read_text())["gpus_per_node"]
    for s in sizes:
        rows.append({"size": s, "N": NON_EMB[s], "D": train_tokens(s, "deep"), "C_6ND": flops(s),
                     "C_6N_100N": 600 * NON_EMB[s] ** 2,          # the nominal D = 100 N; C_6ND uses the trained D
                     "flops_share": flops(s) / flops(TARGET_SIZE), "cells": int(cells.get(s, 0)),
                     "pretrain_node_h": nh[s]["pretrain"], "pretrain_node_h_per_run": nh[s]["pretrain"] / cells[s],
                     "eval_bpb_node_h_per_run": nh[s]["eval_bpb"] / cells[s]})
    t = pd.DataFrame(rows)
    t["pretrain_gpu_h_per_run"] = t["pretrain_node_h_per_run"] * gpus
    t["cluster"] = f"CSCS Clariden, {gpus} GH200 per node, kept node-hours to 2026-10-11, Azure runs not included"
    t["measured_share"] = t["pretrain_node_h_per_run"] / t.set_index("size").at[TARGET_SIZE, "pretrain_node_h_per_run"]
    return t


def two_way(n_boot: int, clusters: np.ndarray, n_fams: int, rng) -> list:
    """`n_boot` (task-cluster weights, family weights) draws of the two-way cluster bootstrap."""
    nt = clusters.max() + 1
    return [(np.bincount(rng.integers(0, nt, nt), minlength=nt), np.bincount(rng.integers(0, n_fams, n_fams), minlength=n_fams))
            for _ in range(n_boot)]


def ratio_rows(dec: pd.DataFrame, slope: pd.DataFrame, keys: list, fams: list, n_fams: int,
               reps_out: dict | None = None) -> pd.DataFrame:
    """Per `keys` group: DA, normalised and mean regret, mean slope and their ratio, all on one set of two-way
    bootstrap weights. `dec` has cluster, a, b, agree, wrong, g_u (the reference gap in units); `slope` has
    cluster, fam, slope; both share the `keys` columns. `fams` = the family columns of `dec` (one for the
    suite-mean view, whose cluster column is constant)."""
    cl = pd.factorize(pd.concat([dec["cluster"], slope["cluster"]]))[0]
    cd, cs = cl[:len(dec)], cl[len(dec):]
    rng = np.random.default_rng(0)
    draws = two_way(N_BOOT, cl, n_fams, rng)
    rows = []
    for k, g in dec.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        sel = np.ones(len(slope), bool)
        for c, v in zip(keys, k):
            sel &= (slope[c] == v).to_numpy()
        i = dec.index.get_indexer(g.index)
        reg, gu, ag, wr = (g["wrong"] * g["g_u"]).to_numpy(), g["g_u"].to_numpy(), g["agree"].to_numpy(float), g["wrong"].to_numpy()
        sl, fs, ts = slope.loc[sel, "slope"].to_numpy(), slope.loc[sel, "fam"].to_numpy(), cs[sel]

        def est(wt, wf):
            w = wt[cd[i]] * np.prod([wf[g[f].to_numpy()] for f in fams], axis=0)
            v = wt[ts] * wf[fs]
            m_reg, m_sl = (w * reg).sum() / w.sum(), (v * sl).sum() / v.sum()
            return np.array([(w * ag).sum() / w.sum(), (w * reg).sum() / (w * gu).sum(), m_reg, m_sl, m_reg / m_sl,
                             (w * reg).sum() / (w * wr).sum() / m_sl])
        with np.errstate(invalid="ignore", divide="ignore"):
            pt = est(np.ones(cl.max() + 1), np.ones(n_fams))
            reps = np.array([est(*d) for d in draws])
        if reps_out is not None:                # every group shares `draws`: two groups' reps are paired by draw
            reps_out[k] = (pt, reps)
        lo, hi = np.nanpercentile(reps, [2.5, 97.5], axis=0)
        r = dict(zip(keys, k)) | {"n_decisions": len(g), "n_tasks": g["task"].nunique() if "task" in g else np.nan,
                                  "n_pairs": g["pair"].nunique(), "n_slope": int(sel.sum())}
        for j, name in enumerate(STATS):
            r |= {name: pt[j], f"{name}_lo": lo[j], f"{name}_hi": hi[j]}
        rows.append(r)
    return pd.DataFrame(rows)


def suite_rows(x: pd.DataFrame, slope: pd.DataFrame, keys: list, n_fams: int, mean_over=("pair",),
               reps_out: dict | None = None) -> pd.DataFrame:
    """The suite-mean view (one decision per `mean_over` group: the mean gaps over its tasks) with the two-way
    bootstrap of `ratio_rows` reaching inside the means: per replicate the task-cluster weights recompute each
    pair's mean proxy and reference gaps and each family's mean slope over the drawn tasks, the family weights weigh
    the pairs (product of their two) and the slopes. `x` has task, a, b, dp_u, dr_u and the `keys`; `slope` has task,
    fam, slope and the `keys`."""
    cl = pd.factorize(pd.concat([x["task"], slope["task"]]).map(G.base))[0]
    cx, cs = cl[:len(x)], cl[len(x):]
    draws = two_way(N_BOOT, cl, n_fams, np.random.default_rng(0))
    rows = []
    for k, g in x.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        sel = np.ones(len(slope), bool)
        for c, v in zip(keys, k):
            sel &= (slope[c] == v).to_numpy()
        pk = g.groupby(list(mean_over), sort=False).ngroup().to_numpy(); npk = pk.max() + 1
        first = g.groupby(pk)[["a", "b"]].first()
        fa, fb = first["a"].to_numpy(), first["b"].to_numpy()
        ti, dp, dr = cx[x.index.get_indexer(g.index)], g["dp_u"].to_numpy(), g["dr_u"].to_numpy()
        si, sf, sv = cs[sel], slope.loc[sel, "fam"].to_numpy(), slope.loc[sel, "slope"].to_numpy()

        def est(wt, wf):
            n = np.bincount(pk, wt[ti], npk)
            p_, r_ = np.bincount(pk, wt[ti] * dp, npk) / n, np.bincount(pk, wt[ti] * dr, npk) / n
            pw = wf[fa] * wf[fb] * (n > 0)
            p_, r_ = np.nan_to_num(p_), np.nan_to_num(r_)
            reg = cost(p_, r_) * np.abs(r_)
            ns = np.bincount(sf, wt[si], n_fams)
            s_f = np.bincount(sf, wt[si] * sv, n_fams) / ns
            m_sl = np.nansum(wf * s_f * (ns > 0)) / np.sum(wf * (ns > 0))
            m_reg = (pw * reg).sum() / pw.sum()
            return np.array([(pw * (np.sign(p_) == np.sign(r_))).sum() / pw.sum(), (pw * reg).sum() / (pw * np.abs(r_)).sum(),
                             m_reg, m_sl, m_reg / m_sl, (pw * reg).sum() / (pw * cost(p_, r_)).sum() / m_sl])
        with np.errstate(invalid="ignore", divide="ignore"):
            pt = est(np.ones(cl.max() + 1), np.ones(n_fams))
            reps = np.array([est(*d) for d in draws])
        if reps_out is not None:                # every group shares `draws`: two groups' reps are paired by draw
            reps_out[k] = (pt, reps)
        lo, hi = np.nanpercentile(reps, [2.5, 97.5], axis=0)
        r = dict(zip(keys, k)) | {"n_decisions": npk, "n_tasks": g["task"].nunique(), "n_pairs": g["pair"].nunique(),
                                  "n_slope": int(sel.sum())}
        for j, name in enumerate(STATS):
            r |= {name: pt[j], f"{name}_lo": lo[j], f"{name}_hi": hi[j]}
        rows.append(r)
    return pd.DataFrame(rows)


def noise_floor(fin: pd.DataFrame, rule: pd.Series, mask) -> pd.DataFrame:
    """`kind` = `rerun`: a replicate seed's order of the replicated configurations against seed 1904's at the
    same size (gated at that size; at 1B also at 1.7B, so the next kind reads the same tasks); `kind` = `proxy
    1B -> 1.7B`: seed 1904 at 1B against seed 1904 at 1.7B on exactly the 1B rerun's configurations and tasks.
    Per task and on the suite mean (`suite_rows`: one decision per (seed, pair), tasks and configurations resampled)."""
    grid = fin.assign(cfg=fin[["L", "ladder", "data"]].astype(str).agg("-".join, axis=1))
    rows = []
    for size, g in grid[grid["size"].isin(["175M", "600M", "1B"])].groupby("size"):
        n = g.groupby("cfg")["seed"].nunique()
        cfgs = sorted(n[n >= 2].index)
        W = grid[grid["cfg"].isin(cfgs) & grid["task"].isin(rule.index)].pivot_table(
            index="task", columns=["size", "seed", "cfg"], values="primary_score")
        gate = (size,) + ((TARGET_SIZE,) if size == "1B" else ())
        W = W[passes_gate(mask, W.index, *gate).to_numpy()]
        ref = W[size][GRID_SEED].reindex(columns=cfgs)
        comps = [("rerun", seed, W[size][seed].reindex(columns=cfgs), ref) for seed in W[size].columns.get_level_values(0).unique()
                 if seed != GRID_SEED]
        if size == "1B":
            comps.append(("proxy 1B -> 1.7B", GRID_SEED, ref, W[TARGET_SIZE][GRID_SEED].reindex(columns=cfgs)))
        for kind, seed, P, R in comps:
            unit = pd.Series(np.where(rule.reindex(W.index) == "accuracy", 100, 100 / R.mean(axis=1).abs()), W.index)
            pu = pd.Series(np.where(rule.reindex(W.index) == "accuracy", 100, 100 / P.mean(axis=1).abs()), W.index)
            for (ia, ca), (ib, cb) in combinations(enumerate(cfgs), 2):
                dp, dr = (P[ca] - P[cb]) * pu, (R[ca] - R[cb]) * unit
                ok = (dp.notna() & dr.notna()).to_numpy()
                dp, dr = dp[ok].to_numpy(), dr[ok].to_numpy()
                rows.append(pd.DataFrame({"kind": kind, "size": size, "seed": seed, "task": W.index[ok], "pair": ia * 10 + ib,
                                          "a": ia, "b": ib, "rule": rule.reindex(W.index[ok]).to_numpy(), "dp_u": dp, "dr_u": dr,
                                          "agree": np.sign(dp) == np.sign(dr), "wrong": cost(dp, dr), "g_u": np.abs(dr)}))
    d = pd.concat(rows, ignore_index=True)
    d = d[d.groupby(["kind", "size", "seed", "task"])["pair"].transform("size") >= MIN_PAIRS].reset_index(drop=True)   # rule 5
    # identical decisions for every comparison of a size (both rerun seeds and, at 1B, the proxy)
    comp = d["kind"] + d["seed"].astype(str)
    full = comp.groupby([d["size"], d["task"], d["pair"]]).transform("nunique") == comp.groupby(d["size"]).transform("nunique")
    d = d[full].reset_index(drop=True)
    d["cluster"] = d["task"].map(G.base)
    no_slope = pd.DataFrame({"kind": [], "size": [], "rule": [], "cluster": [], "fam": np.array([], int), "slope": []})
    keys = ["kind", "size", "rule"]
    # configurations resampled among the size's own (3 at 175M/600M, 4 at 1B); the suite mean is one decision per
    # (seed, pair), the tasks behind it resampled too
    per = pd.concat([ratio_rows(g.reset_index(drop=True), no_slope, keys, ["a", "b"], g["b"].max() + 1)
                     for _, g in d.groupby("size")], ignore_index=True).assign(view="per task")
    suite = pd.concat([suite_rows(g.reset_index(drop=True), no_slope.assign(task=[]), keys, g["b"].max() + 1, ("seed", "pair"))
                       for _, g in d.groupby("size")], ignore_index=True).assign(view="suite mean")
    # proxy - rerun on the 1B decisions, paired: one set of two-way weights for both kinds
    b1 = d[d["size"] == "1B"].reset_index(drop=True)
    cl = pd.factorize(b1["cluster"])[0]
    diff = []
    for r, g in b1.groupby("rule"):
        i = g.index.to_numpy()
        nr = lambda w, k: (w * (g["kind"] == k) * g["wrong"] * g["g_u"]).sum() / (w * (g["kind"] == k) * g["g_u"]).sum()
        f = lambda wt, wf: nr(wt[cl[i]] * wf[g["a"].to_numpy()] * wf[g["b"].to_numpy()], "proxy 1B -> 1.7B") \
            - nr(wt[cl[i]] * wf[g["a"].to_numpy()] * wf[g["b"].to_numpy()], "rerun")
        with np.errstate(invalid="ignore", divide="ignore"):
            reps = [f(*w) for w in two_way(N_BOOT, cl, 4, np.random.default_rng(0))]
        lo, hi = np.nanpercentile(reps, [2.5, 97.5])
        diff.append({"kind": "proxy - rerun (paired)", "size": "1B", "rule": r, "view": "per task",
                     "norm_regret": f(np.ones(cl.max() + 1), np.ones(4)), "norm_regret_lo": lo, "norm_regret_hi": hi,
                     "n_decisions": len(g), "n_tasks": g["task"].nunique()})
    out = pd.concat([per, suite, pd.DataFrame(diff)], ignore_index=True)
    out = out.drop(columns=[c for c in out if c.startswith(("slope", "regret_doublings", "wrong_doublings", "n_slope"))])
    return out.assign(configurations=out["size"].map(d.groupby("size")["b"].max() + 1),
                      seeds=out["size"].map(d[d["kind"] == "rerun"].groupby("size")["seed"].unique().map(lambda x: ", ".join(map(str, x)))))


def pareto(t: pd.DataFrame, x: str, y: str) -> pd.Series:
    """True where no other point is at most as costly and has lower regret (point estimates)."""
    return pd.Series([not ((t[x] <= r[x]) & (t[y] < r[y]) | (t[x] < r[x]) & (t[y] <= r[y])).any() for _, r in t.iterrows()],
                     index=t.index)


def figure(t: pd.DataFrame, floor: float, path: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    marks = {"per task": "o", "suite mean": "s"}
    for ax, pairs in zip(axs, ("mono-axis", "multi-axis")):
        g = t[t["pairs"] == pairs]
        for k, (r, lab) in enumerate(RULES.items()):
            for view, mk in marks.items():
                x = g[(g["rule"] == r) & (g["view"] == view)].sort_values("measured_share")
                ax.errorbar(x["measured_share"], x["norm_regret"], yerr=[x["norm_regret"] - x["norm_regret_lo"],
                                                                         x["norm_regret_hi"] - x["norm_regret"]],
                            fmt=mk + "-", ms=4, lw=.8, capsize=1.5, color=S.SERIES[k], mfc=S.SURFACE if view == "suite mean" else S.SERIES[k],
                            label=f"{lab}, {view}")
        p = g[g["pareto"] & g["rule"].isin(RULES)]          # bbpb_acc, accuracy_twin: CSV only
        ax.scatter(p["measured_share"], p["norm_regret"], s=90, facecolor="none", edgecolor=S.INK, lw=.8, label="Pareto set")
        ax.axhline(.5, color=S.MUTED, lw=.8, ls=":", label="Random choice")
        ax.axhline(floor, color=S.MUTED, lw=.8, ls="--", label=f"Noise floor: 1B rerun vs 1B, accuracy per task ({floor:.2f})")
        ax.set_xscale("log"); ax.set_xlabel("Proxy pretraining cost, share of one 1.7B run (measured node-hours)")
        ax.set_title(f"{pairs} pairs", loc="left", fontsize=9); ax.grid(color=S.GRID, lw=.6); S.clean(ax)
    axs[0].set_ylabel("Normalised regret (share of the 1.7B gain lost)")
    axs[1].legend(fontsize=6, frameon=False, loc="upper right", ncol=2)
    fig.suptitle("What a proxy decision costs against what the proxy costs: one point per (scoring, view, proxy size 90M-1B). "
                 "Regret = |Δ at 1.7B| on decisions the proxy orders wrongly, over Σ|Δ|;\nbars: 95 % two-way cluster bootstrap "
                 "(task clusters x configurations, the suite mean's tasks resampled inside it). Accuracy gated at proxy and 1.7B "
                 "(per task) or at the proxy only (suite mean).\nCost: CSCS pretrain node-hours per run (compute-costs.md, 2026-10-11).",
                 fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    t.to_csv(path.with_suffix(".csv"), index=False)


def main(finals: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(S.RC)
    fin = pd.read_pickle(finals)
    fin = fin[(fin["size"] != "3B") & (fin["frac"] > .99)]       # review A's population: rule 10, finals only
    costs = cost_table(pd.read_pickle(finals), SIZES + ["3B"])
    costs[costs["size"] == "3B"].to_csv(OUT_ABOVE / "cost_per_size_above_reference.csv", index=False)
    costs = costs[costs["size"] != "3B"]
    costs.to_csv(out / "cost_per_size.csv", index=False)
    print(costs.round(4).to_string(index=False))

    rule = rule_of(fin["task"].unique())
    mask = load_mask(POOL)
    _, sd, _ = seed_table(fin, rule)
    # review_regret's units: accuracy in points, bBPB/BPB in % of the task's 1.7B mean over configurations (the proxy
    # in % of its own mean, no reference information)
    grid = fin[fin["seed"] == GRID_SEED]
    W = grid[grid["task"].isin(rule.index)].pivot_table(index="task", columns=["size", "family"], values="primary_score")
    fams = np.array(design_axes(grid).index)
    unit_r = pd.Series(np.where(rule.reindex(W.index) == "accuracy", 100, 100 / W[TARGET_SIZE].mean(axis=1)), W.index)
    pmean = pd.concat({s: W[s].mean(axis=1) for s in SMALL_SIZES}, names=["size", "task"])
    sc = grid.set_index(["task", "size", "family"])["primary_score"]

    def frame(m) -> pd.DataFrame:
        """pair_frame's decisions under gate mask `m`, gaps in review A's units."""
        d = pair_frame(fin, rule, sd, sd, m, None, SMALL_SIZES)
        dp = (sc.reindex(pd.MultiIndex.from_arrays([d["task"], d["size"], fams[d["a"]]])).to_numpy()
              - sc.reindex(pd.MultiIndex.from_arrays([d["task"], d["size"], fams[d["b"]]])).to_numpy())
        unit_p = np.where(d["rule"] == "accuracy", 100, 100 / pmean.reindex(pd.MultiIndex.from_arrays([d["size"], d["task"]])).to_numpy())
        d = d.assign(dr_u=d["gap"] * d["task"].map(unit_r).to_numpy(), dp_u=dp * unit_p, cluster=d["task"].map(G.base))
        assert ((np.sign(d["dp_u"]) == np.sign(d["gap"])) == d["agree"]).all()
        return d.assign(wrong=cost(d["dp_u"].to_numpy(), d["gap"].to_numpy()), g_u=d["dr_u"].abs())
    def bbpb_decides(d: pd.DataFrame) -> pd.DataFrame:
        """d's accuracy decisions ordered instead by the task's bBPB twin at the proxy (oriented higher-is-better, in %
        of the proxy's own mean) and still scored in accuracy at 1.7B (`bbpb_acc`), plus the same decisions ordered by
        accuracy (`accuracy_twin`), so the two scorings are compared on identical decisions. A decision is dropped from
        both when either configuration has no bBPB twin score at that size (13 tasks have no twin, the store misses
        some cells)."""
        x = d[d["rule"] == "accuracy"]
        tw, idx = "bbpb_" + x["task"], lambda f: pd.MultiIndex.from_arrays(["bbpb_" + x["task"], x["size"], fams[x[f]]])
        dp = (SIGN["bbpb"] * (sc.reindex(idx("a")).to_numpy() - sc.reindex(idx("b")).to_numpy()) * 100
              / pmean.reindex(pd.MultiIndex.from_arrays([x["size"], tw])).to_numpy())
        x, dp = x[~np.isnan(dp)], dp[~np.isnan(dp)]
        return pd.concat([x.assign(rule="bbpb_acc", dp_u=dp, agree=np.sign(dp) == np.sign(x["gap"].to_numpy()),
                                   wrong=cost(dp, x["gap"].to_numpy())), x.assign(rule="accuracy_twin")], ignore_index=True)
    gates = {"proxy and 1.7B": frame(mask), "proxy only": frame(mask.drop(columns=TARGET_SIZE))}

    def paired(reps: dict) -> pd.DataFrame:
        """bbpb_acc - accuracy_twin per size, on the same bootstrap draws of identical decisions."""
        rows = []
        for (r, size), (pt, rp) in reps.items():
            if r == "bbpb_acc":
                pa, ra = reps[("accuracy_twin", size)]
                row = {"size": size}
                for j, name in enumerate(STATS):
                    if name in ("da", "norm_regret", "mean_regret", "regret_doublings"):
                        lo, hi = np.nanpercentile(rp[:, j] - ra[:, j], [2.5, 97.5])
                        row |= {f"{name}_accuracy": pa[j], f"{name}_bbpb": pt[j],
                                f"{name}_diff": pt[j] - pa[j], f"{name}_diff_lo": lo, f"{name}_diff_hi": hi}
                rows.append(row)
        return pd.DataFrame(rows)

    # slope 1B -> 1.7B per (task, family), oriented and in the reference unit, gated at both sizes (rule 1)
    dbl = np.log2(flops(TARGET_SIZE) / flops(SLOPE_FROM))
    fi = {f: i for i, f in enumerate(fams)}
    gain = (W[TARGET_SIZE].reindex(columns=fams) - W[SLOPE_FROM].reindex(columns=fams))
    gain = gain.mul(unit_r * rule.reindex(W.index).map(SIGN), axis=0) / dbl
    gain = gain[passes_gate(mask, gain.index, SLOPE_FROM, TARGET_SIZE).to_numpy()]
    sl = gain.stack().rename("slope").reset_index().rename(columns={"family": "f"})
    sl["fam"] = sl["f"].map(fi)
    sl["rule"], sl["cluster"] = sl["task"].map(rule), sl["task"].map(G.base)
    print(f"!!! slope: {dbl:.2f} doublings of 6ND from {SLOPE_FROM} to {TARGET_SIZE}, {sl['task'].nunique()} tasks gated at both")

    rows, diffs = [], []
    for gate, d in gates.items():
        for pairs, x in pair_sets_of(d).items():
            new = bbpb_decides(x)               # rule 5 per rule: a twinned task appears under three rules
            x = pd.concat([x, *(min_pairs(g) for _, g in new.groupby("rule", sort=False))], ignore_index=True)
            # the slope over the tasks the decision set holds at each proxy size (per family: the suite mean's)
            # (per rule: bbpb_acc and accuracy_twin read the accuracy slope of their own accuracy tasks)
            s = pd.concat([sl[sl["task"].isin(set(g["task"]))].assign(size=size, rule=r)
                           for (r, size), g in x.groupby(["rule", "size"])], ignore_index=True)
            lab = dict(pairs=pairs, gate=gate)
            if gate == "proxy and 1.7B":            # per task: ranks one task against the reference, gated at both
                reps = {}
                rows.append(ratio_rows(x, s, ["rule", "size"], ["a", "b"], len(fams), reps).assign(view="per task", **lab))
                diffs.append(paired(reps).assign(view="per task", **lab))
            # suite mean: one decision per (pair, size, rule) on the mean over its tasks, tasks and configurations resampled
            reps = {}
            rows.append(suite_rows(x, s, ["rule", "size"], len(fams), reps_out=reps).assign(view="suite mean", **lab))
            diffs.append(paired(reps).assign(view="suite mean", **lab))
    pd.concat(diffs, ignore_index=True).to_csv(out / "cost_bbpb_vs_accuracy_da_size_both_axes.csv", index=False)
    t = pd.concat(rows, ignore_index=True)
    for col, src in (("extra_compute", "regret_doublings"), ("extra_compute_per_wrong", "wrong_doublings")):
        for b in ("", "_lo", "_hi"):
            t[f"{col}{b}"] = 2 ** t[f"{src}{b}"] - 1
    t["unstable_slope"] = t["slope_lo"] <= 0
    c = costs.set_index("size")
    t["flops_share"], t["measured_share"] = t["size"].map(c["flops_share"]), t["size"].map(c["measured_share"])
    for b in ("", "_lo", "_hi"):        # a larger regret pays off sooner: the bounds swap
        for c, sfx in (("flops_share", ""), ("measured_share", "_measured")):
            t[f"breakeven_target{sfx}{b}"] = K_WAY * (1 - t[c]) / t[f"extra_compute{ {'': '', '_lo': '_hi', '_hi': '_lo'}[b] }"]
    # absolute: one 1.7B run in FLOPs (6ND) and in measured CSCS node-hours
    c = costs.set_index("size")
    ref = c.loc[TARGET_SIZE]
    for b in ("", "_lo", "_hi"):
        for col in ("extra_compute", "extra_compute_per_wrong"):
            t[f"{col}_flops{b}"], t[f"{col}_node_h{b}"] = t[f"{col}{b}"] * ref["C_6ND"], t[f"{col}{b}"] * ref["pretrain_node_h_per_run"]
        t[f"breakeven_target_flops{b}"] = t[f"breakeven_target{b}"] * ref["C_6ND"]
        t[f"breakeven_target_node_h{b}"] = t[f"breakeven_target_measured{b}"] * ref["pretrain_node_h_per_run"]
    t["saving_flops"] = K_WAY * (ref["C_6ND"] - t["size"].map(c["C_6ND"]))
    t["saving_node_h"] = K_WAY * (ref["pretrain_node_h_per_run"] - t["size"].map(c["pretrain_node_h_per_run"]))

    fl = noise_floor(fin, rule, mask)
    fl.to_csv(out / "cost_noise_floor_da_size_multi_axes.csv", index=False)
    f1 = fl[(fl["kind"] == "rerun") & (fl["size"] == "1B")].set_index(["rule", "view"])
    key = pd.MultiIndex.from_arrays([t["rule"].replace({"bbpb_acc": "accuracy", "accuracy_twin": "accuracy"}), t["view"]])
    for k in ("", "_lo", "_hi"):
        t[f"floor_1B{k}"] = f1[f"norm_regret{k}"].reindex(key).to_numpy()
    t["net_of_floor"] = t["norm_regret"] - t["floor_1B"]
    t["net_of_floor_lo"], t["net_of_floor_hi"] = t["norm_regret_lo"] - t["floor_1B_hi"], t["norm_regret_hi"] - t["floor_1B_lo"]
    # the frontier is drawn on the quotable reading of each view: per task gated at both ends, the suite mean at the
    # proxy only (its `proxy and 1.7B` twin stays in the table, `pareto` False)
    t["pareto"] = False                     # within one target: a BPB regret is not an accuracy regret
    drawn = t[(t["view"] == "per task") | (t["gate"] == "proxy only")]
    for _, g in drawn.groupby(["pairs", "rule"]):
        t.loc[g.index, "pareto"] = pareto(g, "measured_share", "norm_regret")
    figure(t[t.index.isin(drawn.index)], f1.at[("accuracy", "per task"), "norm_regret"], out / "cost_regret_da_size_both_axes.png")

    pd.set_option("display.width", 250)
    print(fl.round(3).to_string(index=False))
    cols = ["gate", "pairs", "view", "rule", "size", "n_decisions", "da", "norm_regret", "norm_regret_lo", "norm_regret_hi",
            "mean_regret", "slope", "slope_lo", "slope_hi", "regret_doublings", "regret_doublings_lo", "regret_doublings_hi",
            "extra_compute", "breakeven_target", "breakeven_target_lo", "breakeven_target_hi", "net_of_floor", "pareto"]
    print(t[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finals", type=Path, required=True,
                    help="pickle of finals(ladder_frame('predictivity_seeds', above_reference=True))")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    main(a.finals, a.out)
