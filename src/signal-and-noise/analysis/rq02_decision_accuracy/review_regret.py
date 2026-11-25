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
  choice 0.5, an oracle 0) = 1 − |Δ_ref|-weighted DA. In noise units: regret / s, s the per-task seed SD of
  `auto_reference_noise.seed_table` (pooled within configuration over the replicate seeds, 175M-1B, used at
  1.7B unchanged); a costly reversal is wrong with |Δ_ref| > 2√2 s (z > 2), the rest of the wrong ones are
  within seed noise; regret / s is averaged per decision and per wrong decision. Tasks without replicates
  have no s and are left out of the s-based columns only.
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
  Intervals: 95 % two-way cluster bootstrap (1000 reps, as `auto_reference_noise.boot`): task clusters
  (`grids.base`, an original with its rf_/rfgm_/bbpb_ twins; a BPB language alone; for (i) a benchmark with
  its twins) and configurations (a pair weighs by the product of its two families' multiplicities); the
  suite mean resamples configurations only; best-of-set resamples task clusters and sets (sets share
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
from analysis.utils import (  # noqa: E402
    DESIGN_AXES, GRID_SEED, SMALL_SIZES, TARGET_SIZE, benchmark_family, design_axes, pair_sets, passes_gate)

POOL = "predictivity"
OUT = DECISION_ACCURACY / "pretraining" / POOL / "review"
RULES = {"accuracy": "Accuracy", "bbpb": "bBPB", "bpb": "BPB"}
SIGN = {"accuracy": 1, "bbpb": -1, "bpb": -1}          # oriented so that higher is better
COSTLY = 2                                             # z = |Δ_ref| / (√2 s) above it: a costly reversal
N_BOOT = 1000


def boot_ratios(d: pd.DataFrame, keys: list, spec: dict, cluster: str, fams: list) -> pd.DataFrame:
    """Σ num / Σ den per `keys` group for every (num, den) of `spec`, with the 95 % two-way cluster
    bootstrap of `auto_reference_noise.boot` (the `cluster` column and the `fams` columns resampled,
    a row weighed by its cluster's multiplicity times the product of its families'). `boot` itself bootstraps
    the mean of one `agree` column; regret needs ratios of two weighted sums on one replicate's weights."""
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
    fin = fin[fin["size"] != "3B"]                                   # rule 10
    rule = rule_of(fin["task"].unique())
    mask = load_mask(POOL)
    _, sd, _ = seed_table(fin, rule)
    d = pair_frame(fin, rule, sd, sd, mask, None, SMALL_SIZES)       # the sd05 slot only feeds z05, unused here
    print(f"!!! seed SD: replicate seeds 175M-1B pooled per task, applied at {TARGET_SIZE}; "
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
    dp = (sc.reindex(pd.MultiIndex.from_arrays([d["task"], d["size"], fams[d["a"]]])).to_numpy()
          - sc.reindex(pd.MultiIndex.from_arrays([d["task"], d["size"], fams[d["b"]]])).to_numpy())
    unit_p = np.where(d["rule"] == "accuracy", 100,
                      100 / pd.concat(pmean, names=["size", "task"]).reindex(
                          pd.MultiIndex.from_arrays([d["size"], d["task"]])).to_numpy())
    d = d.assign(dr_u=d["gap"] * d["task"].map(unit_r).to_numpy(), dp_u=dp * unit_p,
                 cluster=d["task"].map(G.base), benchmark=d["task"].map(benchmark_family))
    assert ((np.sign(d["dp_u"]) == np.sign(d["gap"])) == d["agree"]).all()      # dp is pair_frame's proxy gap
    d["wrong"] = cost(d["dp_u"].to_numpy(), d["gap"].to_numpy())
    sets = pair_sets_of(d)

    # per decision
    long = []
    for name, x in sets.items():
        long.append(x.assign(pairs=name, line="all"))
        if name == "mono-axis":
            long.append(x.assign(pairs=name, line=x["axis"]))
    L = pd.concat(long, ignore_index=True)
    agree, wrong, g_u = L["agree"].to_numpy(float), L["wrong"].to_numpy(), L["dr_u"].abs().to_numpy()
    zf = np.isfinite(L["z"].to_numpy()); z = np.nan_to_num(L["z"].to_numpy())
    one = np.ones(len(L))
    spec = regret_spec(agree, wrong, g_u) | {
        "share_proxy_tie": ((L["dp_u"] == 0).to_numpy(float), one),
        "share_ref_tie": ((L["gap"] == 0).to_numpy(float), one),
        "mean_regret_sd_per_decision": (wrong * z * np.sqrt(2), zf.astype(float)),       # regret / s
        "mean_regret_sd_per_wrong": (wrong * z * np.sqrt(2), wrong * zf),
        "share_costly_reversal": (wrong * (z > COSTLY), zf.astype(float)),
        "share_wrong_within_noise": (wrong * (z <= COSTLY) * zf, zf.astype(float)),
        "costly_among_wrong": (wrong * (z > COSTLY), wrong * zf)}
    per = boot_ratios(L, ["pairs", "rule", "size", "line"], spec, "cluster", ["a", "b"])
    per.to_csv(out / "regret_da_size_both_axes.csv", index=False)

    # developer view (i): benchmark means resample benchmarks with their twins (grids.base) and configurations;
    # the suite mean is one cluster, so its interval resamples the configurations only. Per-language BPB is
    # one "benchmark" whose mean IS the suite mean, so it has no benchmark-mean row.
    dev = {"benchmark mean": [], "suite mean": []}
    for name, x in sets.items():
        for view, by in (("benchmark mean", ["rule", "size", "benchmark"]), ("suite mean", ["rule", "size"])):
            m = mean_choice(x if view == "suite mean" else x[x["rule"] != "bpb"], by).assign(pairs=name)
            m["cluster"] = m["benchmark"].map(G.base) if view == "benchmark mean" else name
            dev[view].append(boot_ratios(m, ["pairs", "rule", "size"],
                                         regret_spec(m["agree"].to_numpy(), m["wrong"].to_numpy(), m["g_u"].to_numpy()),
                                         "cluster", ["a", "b"]))
    dev = {v: pd.concat(t, ignore_index=True) for v, t in dev.items()}
    dev["benchmark mean"].to_csv(out / "regret_da_size_benchmark_mean_both_axes.csv", index=False)
    dev["suite mean"].to_csv(out / "regret_da_size_suite_mean_both_axes.csv", index=False)

    # developer view (ii)
    # sets over the configurations with a scored task at the reference (lm-L1-swiglu has only train_loss)
    kept = {s: set(g["task"]) for s, g in sets["mono-axis"].groupby("size")}
    bs = best_of_set(axis_sets(design_axes(grid[grid["task"].isin(rule.index) & (grid["size"] == TARGET_SIZE)])),
                     W, rule, mask, unit_r, pmean, kept)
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
    best = pd.concat([boot_ratios(g.reset_index(drop=True), ["view", "rule", "size", "line"],
                                  {k: (np.asarray(n)[g.index], np.asarray(dn)[g.index]) for k, (n, dn) in bspec.items()},
                                  "cluster", ["set"]) for _, g in bs.groupby("view")], ignore_index=True)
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
        print(v); print(t.set_index(["pairs", "rule", "size"])[["n", "n_clusters", "da", "norm_regret", "norm_regret_lo",
                                                               "norm_regret_hi", "mean_regret", "mean_abs_gap"]].round(3).to_string())
    print(best[best["line"] == "all"].set_index(["view", "rule", "size"]).drop(columns="line").round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finals", type=Path, required=True,
                    help="pickle of finals(ladder_frame('predictivity_seeds', above_reference=True))")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    main(a.finals, a.out)
