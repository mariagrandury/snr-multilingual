"""ARR review A (Uas1 W1, z9kP Q2): what a wrong proxy decision costs at the reference.

Population. The seed-1904 finals of the `predictivity_seeds` pool (trained languages, parent tasks,
90M-1.7B), the proxies 90M-1B against the 1.7B final. Decisions are `auto_reference_noise.pair_frame`'s:
every (task, proxy size, design pair) both sizes read, the task above chance at the proxy AND at 1.7B
(rule 1, committed `predictivity` mask; it gates accuracy only, bBPB and BPB have no chance level and are
never gated, so the three scorings rest on different task populations), >= MIN_PAIRS pairs per (task, size) (rule 5); multi-axis = every
design pair at seed 1904, mono-axis = the pairs moving one design axis (`utils.pair_sets`). Scorings:
accuracy (in points; f1/mcc tasks left out, `rule_of`), bBPB and per-language BPB (in % of the task's mean
1.7B score over the configurations, so tasks of different scale weigh alike).

Method.
  Per decision: regret = |Δ_ref| when the proxy orders the pair unlike 1.7B, |Δ_ref|/2 when the proxy ties
  (a coin flip), else 0; the DA column keeps the paper's convention (a proxy tie is a miss). Normalised regret = Σ regret / Σ |Δ_ref| (the share of the attainable gain lost; random
  choice 0.5, an oracle 0) = 1 − |Δ_ref|-weighted DA. In noise units: regret / s, s the seed SD of
  `auto_reference_noise.seed_table` (pooled within configuration over the replicate seeds, 175M-1B, used at
  1.7B unchanged) pooled over the task's benchmark family (`review_reference_noise.family_sd`, the primary sd
  there: a per-task sd rests on 2-10 df and inflates z); a costly reversal is a strict reversal (proxy not tied) with |Δ_ref| > 2√2 s (z > 2), the rest of the
  reversals are within seed noise; regret / s is averaged per decision and per wrong decision. The `_task_sd` columns redo the
  costly-reversal reading with the per-task sd (`seed_table`'s pooled-over-sizes sd of the task alone) as a
  sensitivity: with 2-10 df that sd is often an underestimate, which inflates z and the costly share.
  (2026-11-25: costly reversals 2.9-4.9 % with the family sd, 5.0-6.9 % with the task sd. On accuracy the task
  sd is a median 0.81x the family sd; the within-family spread of log sd is 0.52 against 0.125 expected from
  sampling alone: item count explains 36 % of it (slope 0.92 on -log(n)/2, binomial), tier 12-15 %, so the
  item-scaled family sd of review_reference_noise (`items`) is the refinement, not a family x tier pool.) Tasks without replicates
  have no s and are left out of the s-based columns only. `share_decisive` (`_task_sd`) is the share of decisions with
  z > 2, the base rate `costly_among_wrong` is read against; `weighted_da_minus_da` is |Δ_ref|-weighted DA minus plain
  DA, paired on each bootstrap replicate.
  Developer view: (i) choose between two configurations by the mean over the tasks of one benchmark
  (`benchmark_family`, a twin is its own benchmark) or over the suite mean of one scoring, i.e. over the
  tasks both configurations are evaluated on that the per-decision view keeps (accuracy: 40-555 per pair at
  1B, median about 102; trained languages differ across L) (the proxy
  normalises bBPB/BPB by its own task means, no reference information), regret read on the reference mean,
  also as `regret_vs_random` = normalised regret / 0.5 (the random pick's), the footing of (ii);
  (ii) best of a set: configurations that differ along ONE axis with every other axis fixed (>= 2 members,
  every pair inside a mono-axis pair), per task and on the suite mean, over the tasks the per-decision
  mono-axis view keeps at that size (gate + rule 5): regret = best reference score − reference score of the
  proxy's argmax (a proxy tie averages over the tied members), against the random pick's (best − mean).
  Gate of the developer views (`gate` column): a developer chooses the tasks before the reference is trained, so
  (i) and (ii) are read on two populations, `proxy only` (accuracy tasks above chance at the proxy; the reading to
  quote, no reference information in the choice, rule 11) and `proxy and 1.7B` (the per-decision view's).
  On multi-axis pairs the two agree from 175M up (suite-mean normalised regret within 0.01); on mono-axis pairs
  they differ at every size (1B: 0.106 both ends, 0.147 proxy only). At 90M the proxy-only gate admits 14 more
  accuracy tasks, eight of them cultural_bench_easy countries above chance at 90M and not at 1.7B with mean
  |Δ_ref| 12-22 points (the median task: about 1), and these few tasks turn the unweighted suite mean
  (2026-11-25: DA 0.48 multi / 0.44 mono).
  Intervals: 95 % two-way cluster bootstrap (1000 reps, as `auto_reference_noise.boot`): task clusters
  (`grids.base`, an original with its rf_/rfgm_/bbpb_ twins; a BPB language alone; for (i) a benchmark with
  its twins) and configurations (a pair weighs by the product of its two families' multiplicities); the
  suite mean resamples task clusters and configurations, recomputing each pair's mean over the drawn tasks
  (`suite_band`, for da, norm_regret and mean_regret; the other suite-mean columns resample configurations
  only); best-of-set resamples task clusters and sets (sets share
  configurations, so that interval is optimistic). Lines on fewer than 5 pairs or sets (T, optimizer,
  activation) are flagged `descriptive`.

Outputs (--out): regret_da_size_both_axes.csv (per decision; pairs × scoring × size × axis),
regret_da_size_benchmark_mean_both_axes.csv, regret_da_size_suite_mean_both_axes.csv (developer view i),
regret_best_of_set_mono_axis.csv (ii), regret_da_size_weighted_both_axes.png/.csv (the figure).

    cd src/signal-and-noise && PYTHONPATH=$PWD:$PWD/.. OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 \\
      ../../.venv/bin/python analysis/rq02_decision_accuracy/review_regret.py --finals <finals_seeds_aboveref.pkl>
"""

from __future__ import annotations

import argparse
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
from analysis.paths import DECISION_ACCURACY  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import load_mask  # noqa: E402
from analysis.rq02_decisive_pairs.auto_reference_noise import pair_frame, pair_sets_of, rule_of, seed_table  # noqa: E402
from analysis.rq02_decisive_pairs.review_reference_noise import family_sd  # noqa: E402
from analysis.utils import (  # noqa: E402
    DESIGN_AXES, GRID_SEED, SMALL_SIZES, TARGET_SIZE, benchmark_family, design_axes, pair_sets, passes_gate)

POOL = "predictivity"
OUT = DECISION_ACCURACY / "pretraining" / POOL / "review"
RULES = {"accuracy": "Accuracy", "bbpb": "bBPB", "bpb": "BPB"}
SIGN = {"accuracy": 1, "bbpb": -1, "bpb": -1}          # oriented so that higher is better
COSTLY = 2                                             # z = |Δ_ref| / (√2 s) above it: a costly reversal
N_BOOT = 1000


def boot_ratios(d: pd.DataFrame, keys: list, spec: dict, cluster: str, fams: list, diffs: dict | None = None) -> pd.DataFrame:
    """Σ num / Σ den per `keys` group for every (num, den) of `spec`, with the 95 % two-way cluster
    bootstrap of `auto_reference_noise.boot` (the `cluster` column and the `fams` columns resampled,
    a row weighed by its cluster's multiplicity times the product of its families'). `boot` itself bootstraps
    the mean of one `agree` column; regret needs ratios of two weighted sums on one replicate's weights.
    `diffs` {name: (a, b)}: the paired difference of two `spec` ratios, a - b on each replicate."""
    rng = np.random.default_rng(0)
    g = d.groupby(keys, sort=False).ngroup().to_numpy(); ng = g.max() + 1
    t = pd.factorize(d[cluster])[0]; nt = t.max() + 1
    f = [d[c].to_numpy() for c in fams]; nf = max(x.max() for x in f) + 1

    def est(w):
        with np.errstate(invalid="ignore", divide="ignore"):
            return {k: np.bincount(g, w * n, ng) / np.bincount(g, w * dn, ng) for k, (n, dn) in spec.items()}
    point = est(np.ones(len(d)))
    reps = {k: np.empty((N_BOOT, ng)) for k in spec}
    for i in range(N_BOOT):
        wt = np.bincount(rng.integers(0, nt, nt), minlength=nt)
        wf = np.bincount(rng.integers(0, nf, nf), minlength=nf)
        w = wt[t] * np.prod([wf[x] for x in f], axis=0)
        for k, v in est(w).items():
            reps[k][i] = v
    out = d.groupby(keys, sort=False).agg(n=(cluster, "size"), n_clusters=(cluster, "nunique"),
                                          n_units=(fams[0] if len(fams) == 1 else "pair", "nunique"))
    if "task" in d:
        out["n_tasks"] = d.groupby(keys, sort=False)["task"].nunique().to_numpy()
    out["descriptive"] = out["n_units"] < 5            # 3-4 pairs or sets: read the interval as descriptive
    for k in spec:
        out[k] = point[k]
        out[f"{k}_lo"], out[f"{k}_hi"] = np.nanpercentile(reps[k], [2.5, 97.5], axis=0)
    for k, (a, b) in (diffs or {}).items():
        out[k] = point[a] - point[b]
        out[f"{k}_lo"], out[f"{k}_hi"] = np.nanpercentile(reps[a] - reps[b], [2.5, 97.5], axis=0)
    return out.reset_index()


def cost(dp, dr) -> np.ndarray:
    """The share of |Δ_ref| a decision loses: 1 when the proxy orders the pair against the reference, 1/2 when
    the proxy ties (a coin flip), 0 when it agrees or the reference ties (nothing to lose)."""
    return np.where(dr == 0, 0.0, np.where(dp == 0, 0.5, (np.sign(dp) != np.sign(dr)).astype(float)))


def regret_spec(agree, wrong, g_u) -> dict:
    """Plain DA (the paper's convention: a proxy tie is a miss), |Δ_ref|-weighted DA, normalised and mean
    regret (regret = `wrong` × |Δ_ref|, `wrong` from `cost`) of decisions with gap |Δ_ref| = g_u."""
    one, reg = np.ones(len(agree)), g_u * wrong
    return {"da": (agree, one), "weighted_da": (g_u - reg, g_u), "norm_regret": (reg, g_u),
            "regret_vs_random": (2 * reg, g_u), "mean_regret": (reg, one), "mean_abs_gap": (g_u, one)}


def mean_choice(x: pd.DataFrame, by: list) -> pd.DataFrame:
    """Developer view (i): per `by` + pair, the proxy's mean signed gap and the reference's, over the tasks."""
    m = x.groupby(by + ["pair", "a", "b"], observed=True).agg(dp=("dp_u", "mean"), dr=("dr_u", "mean"),
                                                              n_tasks=("task", "size")).reset_index()
    return m.assign(agree=(np.sign(m["dp"]) == np.sign(m["dr"])).astype(float), wrong=cost(m["dp"], m["dr"]),
                    g_u=m["dr"].abs())


def suite_band(x: pd.DataFrame, keys: list) -> pd.DataFrame:
    """95 % intervals of the suite-mean view's ratios with the tasks resampled too: per replicate the task clusters
    (`grids.base`) and the families are drawn as in `boot_ratios`, each pair's mean gaps are recomputed over its
    drawn tasks, and the pair weighs by the product of its families' multiplicities. A suite mean that resampled
    the configurations only would treat the task sample behind each mean as fixed."""
    rng = np.random.default_rng(0)
    k = x.groupby(keys + ["pair"], observed=True, sort=False).ngroup().to_numpy(); nk = k.max() + 1
    first = pd.DataFrame({"k": k, "a": x["a"].to_numpy(), "b": x["b"].to_numpy()}).drop_duplicates("k").sort_values("k")
    grp = pd.MultiIndex.from_frame(x[keys]).take(pd.Series(np.arange(len(x))).groupby(k).first().to_numpy())
    g, cells = pd.factorize(grp); ng = len(cells)
    t = pd.factorize(x["task"].map(G.base))[0]; nt = t.max() + 1
    fa, fb = first["a"].to_numpy(), first["b"].to_numpy(); nf = max(fa.max(), fb.max()) + 1
    dp, dr = x["dp_u"].to_numpy(), x["dr_u"].to_numpy()
    reps = {c: np.empty((N_BOOT, ng)) for c in ("da", "norm_regret", "mean_regret")}
    for i in range(N_BOOT):
        wt = np.bincount(rng.integers(0, nt, nt), minlength=nt)[t]
        wf = np.bincount(rng.integers(0, nf, nf), minlength=nf)
        n = np.bincount(k, wt, nk)
        with np.errstate(invalid="ignore", divide="ignore"):
            p_, r_ = np.bincount(k, wt * dp, nk) / n, np.bincount(k, wt * dr, nk) / n
            pw = wf[fa] * wf[fb] * (n > 0)
            p_, r_ = np.nan_to_num(p_), np.nan_to_num(r_)
            reg = cost(p_, r_) * np.abs(r_)
            reps["da"][i] = np.bincount(g, pw * (np.sign(p_) == np.sign(r_)), ng) / np.bincount(g, pw, ng)
            reps["norm_regret"][i] = np.bincount(g, pw * reg, ng) / np.bincount(g, pw * np.abs(r_), ng)
            reps["mean_regret"][i] = np.bincount(g, pw * reg, ng) / np.bincount(g, pw, ng)
    out = pd.DataFrame(list(cells), columns=keys)
    for c, r in reps.items():
        out[f"{c}_lo"], out[f"{c}_hi"] = np.nanpercentile(r, [2.5, 97.5], axis=0)
    return out


def best_of_set(sets: list, W: pd.DataFrame, rule: pd.Series, mask, unit_r: pd.Series, pmean: dict,
                kept: dict) -> pd.DataFrame:
    """Developer view (ii), per task and on the suite mean, over the tasks every member reads at both sizes
    among `kept[size]` (the per-decision view's mono-axis tasks: gate + rule 5 at that size). A proxy tie
    between the best-looking members costs the mean regret over the tied members."""
    rows = []
    for sid, (axis, members) in enumerate(sets):
        R = W[TARGET_SIZE].reindex(columns=members)
        for size in SMALL_SIZES:
            P = W[size].reindex(columns=members)
            ok = (P.notna().all(axis=1) & R.notna().all(axis=1) & passes_gate(mask, W.index, size, TARGET_SIZE)
                  & W.index.isin(kept[size])).to_numpy()
            for r, tasks in rule[W.index[ok]].groupby(rule[W.index[ok]]).groups.items():
                s = SIGN[r]
                pu = 100 if r == "accuracy" else 100 / pmean[size].reindex(tasks).to_numpy()[:, None]
                p = s * P.loc[tasks].to_numpy() * pu
                q = s * R.loc[tasks].to_numpy() * unit_r.reindex(tasks).to_numpy()[:, None]
                for view, pp, qq, tt in (("per task", p, q, list(tasks)), ("suite mean", p.mean(0, keepdims=True),
                                                                            q.mean(0, keepdims=True), ["suite"])):
                    tied = pp == pp.max(1, keepdims=True)
                    pick = (qq * tied).sum(1) / tied.sum(1)
                    rows.append(pd.DataFrame({"view": view, "axis": axis, "set": sid, "members": len(members), "proxy_tie": tied.sum(1) > 1,
                                              "rule": r, "size": size, "task": tt,
                                              "regret": qq.max(1) - pick, "random": qq.max(1) - qq.mean(1),
                                              "spread": qq.max(1) - qq.min(1)}))
    return pd.concat(rows, ignore_index=True)


def axis_sets(attrs: pd.DataFrame) -> list:
    """(axis, members): the seed-1904 configurations equal on every other axis (and on the data build where
    the axis is not a data axis), every pair inside a mono-axis pair of `pair_sets` on that axis."""
    a = attrs[attrs["seed"] == GRID_SEED]
    mono = set(pair_sets(attrs)["mono-axis"])
    out = []
    for ax in [k for k in DESIGN_AXES if k != "seed"]:
        key = [k for k in DESIGN_AXES if k != ax] + (["data"] if ax not in ("scheme", "T") else [])
        for _, g in a.groupby(key):
            m = sorted(g.index)
            if len(m) >= 2:
                assert all(p in mono for p in combinations(m, 2)), (ax, m)
                out.append((ax, m))
    return out


def figure(t: pd.DataFrame, path: Path) -> None:
    """Tick labels carry the mono-axis tasks behind each point (the gate moves them along x, rule 13)."""
    npairs = t.groupby("pairs")["n_units"].max()
    acc = t[t["rule"] == "accuracy"]
    tie = (acc["share_proxy_tie"] * acc["n"]).sum() / acc["n"].sum()
    plt.rcParams.update(S.RC)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    x = np.arange(len(SMALL_SIZES))
    for ax, (r, lab) in zip(axs, RULES.items()):
        for pairs, ls, c in (("mono-axis", "-", S.SERIES[0]), ("multi-axis", "--", S.SERIES[1])):
            g = t[(t["pairs"] == pairs) & (t["rule"] == r)].set_index("size").reindex(SMALL_SIZES)
            ax.plot(x, g["norm_regret"], ls=ls, marker="o", ms=3.5, color=c, label=f"Normalised regret, {pairs}")
            ax.fill_between(x, g["norm_regret_lo"], g["norm_regret_hi"], color=c, alpha=.15, lw=0)
            ax.plot(x, 1 - g["da"], ls=":", marker="x", ms=3.5, color=c, lw=1, label=f"1 − DA, {pairs}")
        ax.axhline(.5, color=S.MUTED, lw=.8, ls=":", label="Random choice")
        n = t[(t["pairs"] == "mono-axis") & (t["rule"] == r)].set_index("size").reindex(SMALL_SIZES)["n_tasks"]
        ax.set_xticks(x); ax.set_xticklabels([f"{s}\n{int(k)} tasks" for s, k in zip(SMALL_SIZES, n)], fontsize=7)
        ax.set_xlabel("Proxy size"); ax.set_ylim(0, .65)
        ax.set_title(lab, loc="left", fontsize=9); ax.grid(color=S.GRID, lw=.6); S.clean(ax)
    axs[0].set_ylabel("Share of the 1.7B gain lost")
    axs[0].legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.suptitle("Normalised regret = Σ|Δ_ref| over wrong decisions / Σ|Δ_ref| (= 1 − |Δ_ref|-weighted DA), proxies "
                 "against the 1.7B final; gated at proxy and 1.7B; band = 95 % cluster bootstrap "
                 f"(task clusters × configurations)\n{npairs['mono-axis']} mono-axis / {npairs['multi-axis']} multi-axis "
                 f"design pairs at every size; a proxy tie ({tie:.1%} of accuracy decisions) "
                 "costs |Δ_ref|/2, DA counts it a miss.\nBPB at 600M: the depth pairs are not size-matched "
                 "(shallow 600M +3.7 % parameters) and seed 1904 sits off its 600M replicates (seed_offset.csv)",
                 fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    t.to_csv(path.with_suffix(".csv"), index=False)


def main(finals: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fin = pd.read_pickle(finals)
    fin = fin[(fin["size"] != "3B") & (fin["frac"] > .99)]          # rule 10; frac: the bBPB store stops early on 11 cells
    rule = rule_of(fin["task"].unique())
    mask = load_mask(POOL)
    per_size, sd_task, _ = seed_table(fin, rule)
    sd = family_sd(per_size, rule)       # review_reference_noise's primary sd: a per-task sd (2-10 df) inflates z
    print(f"!!! seed SD: replicate seeds 175M-1B pooled per benchmark family, applied at {TARGET_SIZE}; "
          f"{sd.reindex(rule.index).notna().sum()} of {len(rule)} tasks have one")

    grid = fin[fin["seed"] == GRID_SEED]
    attrs = design_axes(grid)
    fams = np.array(attrs.index)
    W = grid[grid["task"].isin(rule.index)].pivot_table(index="task", columns=["size", "family"], values="primary_score")
    unit_r = pd.Series(np.where(rule.reindex(W.index) == "accuracy", 100, 100 / W[TARGET_SIZE].mean(axis=1)), W.index)
    # bBPB/BPB in % of a task mean: the 1.7B mean over configurations for the reference's regret, the proxy's own
    # mean over configurations at its size for what the proxy sees (no reference information, rule 11)
    pmean = {s: W[s].mean(axis=1) for s in SMALL_SIZES}
    sc = grid.set_index(["task", "size", "family"])["primary_score"]

    def frame(m) -> pd.DataFrame:
        """pair_frame's decisions under gate mask `m`, with the proxy's and the reference's gaps in units."""
        d = pair_frame(fin, rule, sd, sd_task, m, None, SMALL_SIZES)   # z: family sd; z05: the per-task sd (sensitivity)
        dp = (sc.reindex(pd.MultiIndex.from_arrays([d["task"], d["size"], fams[d["a"]]])).to_numpy()
              - sc.reindex(pd.MultiIndex.from_arrays([d["task"], d["size"], fams[d["b"]]])).to_numpy())
        unit_p = np.where(d["rule"] == "accuracy", 100,
                          100 / pd.concat(pmean, names=["size", "task"]).reindex(
                              pd.MultiIndex.from_arrays([d["size"], d["task"]])).to_numpy())
        d = d.assign(dr_u=d["gap"] * d["task"].map(unit_r).to_numpy(), dp_u=dp * unit_p,
                     cluster=d["task"].map(G.base), benchmark=d["task"].map(benchmark_family))
        assert ((np.sign(d["dp_u"]) == np.sign(d["gap"])) == d["agree"]).all()      # dp is pair_frame's proxy gap
        return d.assign(wrong=cost(d["dp_u"].to_numpy(), d["gap"].to_numpy()))

    # the per-decision view ranks against the reference, so it is gated at both ends (rule 1); the developer views
    # choose the tasks before the reference exists, so they are read under the proxy-side gate as well (rule 11)
    gates = {"proxy and 1.7B": pair_sets_of(frame(mask)), "proxy only": pair_sets_of(frame(mask.drop(columns=TARGET_SIZE)))}
    sets = gates["proxy and 1.7B"]
    print("!!! RULE 1: the developer views (benchmark mean, suite mean, best of set) are also read with the gate at "
          "the proxy only (`gate` = proxy only): a developer picks the tasks before the reference is trained")

    # per decision
    long = []
    for name, x in sets.items():
        long.append(x.assign(pairs=name, line="all"))
        if name == "mono-axis":
            long.append(x.assign(pairs=name, line=x["axis"]))
    L = pd.concat(long, ignore_index=True)
    agree, wrong, g_u = L["agree"].to_numpy(float), L["wrong"].to_numpy(), L["dr_u"].abs().to_numpy()
    zf = np.isfinite(L["z"].to_numpy()); z = np.nan_to_num(L["z"].to_numpy())
    rev = (wrong == 1).astype(float)
    zt = L["z05"].to_numpy(); ztf = np.isfinite(zt); zt = np.nan_to_num(zt)          # the per-task sd
    one = np.ones(len(L))
    spec = regret_spec(agree, wrong, g_u) | {
        "share_proxy_tie": ((L["dp_u"] == 0).to_numpy(float), one),
        "share_ref_tie": ((L["gap"] == 0).to_numpy(float), one),
        "mean_regret_sd_per_decision": (wrong * z * np.sqrt(2), zf.astype(float)),       # regret / s
        "mean_regret_sd_per_wrong": (wrong * z * np.sqrt(2), wrong * zf),
        # a reversal is a strict one (the proxy orders the pair against the reference): a proxy tie costs 1/2 in
        # regret but reverses nothing, so it is not counted half a costly reversal
        "share_costly_reversal": (rev * (z > COSTLY), zf.astype(float)),
        "share_wrong_within_noise": (rev * (z <= COSTLY) * zf, zf.astype(float)),
        "costly_among_wrong": (rev * (z > COSTLY), rev * zf),
        # sensitivity: the per-task replicate sd (2-10 df, its 1/s biased up) in place of the family-pooled one
        "share_costly_reversal_task_sd": (rev * (zt > COSTLY), ztf.astype(float)),
        "costly_among_wrong_task_sd": (rev * (zt > COSTLY), rev * ztf),
        "mean_regret_sd_per_decision_task_sd": (wrong * zt * np.sqrt(2), ztf.astype(float)),
        "mean_regret_sd_per_wrong_task_sd": (wrong * zt * np.sqrt(2), wrong * ztf),
        # the base rate a costly-among-wrong share is read against: the decisions the reference separates by z > 2
        "share_decisive": ((z > COSTLY) * zf, zf.astype(float)),
        "share_decisive_task_sd": ((zt > COSTLY) * ztf, ztf.astype(float))}
    # what weighting by |Δ_ref| adds to plain DA, paired on each replicate
    per = boot_ratios(L, ["pairs", "rule", "size", "line"], spec, "cluster", ["a", "b"],
                      {"weighted_da_minus_da": ("weighted_da", "da")})
    per.to_csv(out / "regret_da_size_both_axes.csv", index=False)

    # developer view (i): benchmark means resample benchmarks with their twins (grids.base) and configurations;
    # the suite mean is one decision per pair, so `suite_band` resamples the tasks inside each mean and the
    # configurations. Per-language BPB is
    # one "benchmark" whose mean IS the suite mean, so it has no benchmark-mean row.
    dev = {"benchmark mean": [], "suite mean": []}
    for gate, gs in gates.items():
        for name, x in gs.items():
            for view, by in (("benchmark mean", ["rule", "size", "benchmark"]), ("suite mean", ["rule", "size"])):
                m = mean_choice(x if view == "suite mean" else x[x["rule"] != "bpb"], by).assign(pairs=name, gate=gate)
                m["cluster"] = m["benchmark"].map(G.base) if view == "benchmark mean" else name
                t = boot_ratios(m, ["gate", "pairs", "rule", "size"],
                                regret_spec(m["agree"].to_numpy(), m["wrong"].to_numpy(), m["g_u"].to_numpy()),
                                "cluster", ["a", "b"])
                if view == "suite mean":            # the tasks behind each mean resampled too
                    band = suite_band(x.assign(pairs=name, gate=gate), ["gate", "pairs", "rule", "size"])
                    t = t.drop(columns=[c for c in band if c.endswith(("_lo", "_hi"))]).merge(band, on=band.columns[:4].tolist())
                dev[view].append(t)
    dev = {v: pd.concat(t, ignore_index=True) for v, t in dev.items()}
    dev["benchmark mean"].to_csv(out / "regret_da_size_benchmark_mean_both_axes.csv", index=False)
    dev["suite mean"].to_csv(out / "regret_da_size_suite_mean_both_axes.csv", index=False)

    # developer view (ii)
    # sets over the configurations with a scored task at the reference (lm-L1-swiglu has only train_loss)
    members = axis_sets(design_axes(grid[grid["task"].isin(rule.index) & (grid["size"] == TARGET_SIZE)]))
    bs = pd.concat([best_of_set(members, W, rule, m, unit_r, pmean,
                                {s: set(g["task"]) for s, g in gates[gate]["mono-axis"].groupby("size")}).assign(gate=gate)
                    for gate, m in (("proxy and 1.7B", mask), ("proxy only", mask.drop(columns=TARGET_SIZE)))],
                   ignore_index=True)
    print(f"!!! best-of-set: {bs['set'].nunique()} sets; the interval resamples task clusters and sets, but sets "
          "share configurations, so it is narrower than a configuration resample would be")
    bs = pd.concat([bs.assign(line="all"), bs.assign(line=bs["axis"])], ignore_index=True)
    one = np.ones(len(bs))
    bspec = {"mean_regret": (bs["regret"], one), "random_regret": (bs["random"], one),
             "regret_vs_random": (bs["regret"], bs["random"]), "regret_vs_spread": (bs["regret"], bs["spread"]),
             "share_best_picked": ((bs["regret"] <= 1e-12).astype(float), one),
             "share_proxy_tie": (bs["proxy_tie"].astype(float), one)}
    bs["cluster"] = bs["task"].map(G.base)
    # one bootstrap per view: the suite-mean rows are one cluster, which must not draw weight 0 against the tasks
    best = pd.concat([boot_ratios(g.reset_index(drop=True), ["gate", "view", "rule", "size", "line"],
                                  {k: (np.asarray(n)[g.index], np.asarray(dn)[g.index]) for k, (n, dn) in bspec.items()},
                                  "cluster", ["set"]) for _, g in bs.groupby(["gate", "view"])], ignore_index=True)
    best.to_csv(out / "regret_best_of_set_mono_axis.csv", index=False)

    figure(per[per["line"] == "all"], out / "regret_da_size_weighted_both_axes.png")
    print("!!! BPB at 600M: the depth pairs are not size-matched (utils.UNMATCHED_PAIRS) and seed 1904 sits off "
          "its 600M replicates on BPB (arr/seed_offset.csv)")

    pd.set_option("display.width", 250)
    cols = ["n", "n_clusters", "n_units", "da", "weighted_da", "norm_regret", "norm_regret_lo",
            "norm_regret_hi", "mean_regret", "mean_abs_gap", "mean_regret_sd_per_decision", "mean_regret_sd_per_wrong",
            "share_proxy_tie", "share_ref_tie", "share_costly_reversal",
            "share_wrong_within_noise", "costly_among_wrong"]
    print(per[per["line"] == "all"].set_index(["pairs", "rule", "size"])[cols].round(3).to_string())
    print(per[per["line"] != "all"].set_index(["line", "rule", "size"])[["n", "n_units", "da", "norm_regret",
                                                                         "norm_regret_lo", "norm_regret_hi", "mean_regret", "descriptive"]].round(3).to_string())
    for v, t in dev.items():
        print(v); print(t.set_index(["gate", "pairs", "rule", "size"])[["n", "n_clusters", "da", "norm_regret", "norm_regret_lo",
                                                               "norm_regret_hi", "mean_regret", "mean_abs_gap"]].round(3).to_string())
    print(best[best["line"] == "all"].set_index(["gate", "view", "rule", "size"]).drop(columns="line").round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finals", type=Path, required=True,
                    help="pickle of finals(ladder_frame('predictivity_seeds', above_reference=True))")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    main(a.finals, a.out)
