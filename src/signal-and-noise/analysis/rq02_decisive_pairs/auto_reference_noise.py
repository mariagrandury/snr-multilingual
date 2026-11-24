"""ARR review W2 and W3.5: how much of the proxy-reference disagreement the
reference's own seed noise explains.

Seed sd: per task, the pooled within-configuration variance of the final score
over the replicated configurations (175M/600M deep A L1/L2/L50, 1B deep
L1/L2/L30-A/L30-B) from the two REPLICATE seeds only: the seed-1904 runs of
some of these configurations sit off their replicates on BPB (600M L2/L50,
seed_offset.csv), so they are left out of the noise estimate. Pooled over sizes
and used at 1.7B, which has no replicate (no extrapolation). z = |Δ_ref| / (√2 sd)
for every design pair of the seed-1904 runs, m² = max(z² − 1, 0) the plug-in
squared true gap. Per set of pairs: the seed-to-seed expectation mean Φ(m)² +
Φ(−m)² (two equally noisy draws of the reference agree), the oracle bound mean
Φ(m) (a noiseless proxy against one noisy reference), and the reviewer's pooled
1/2 + arcsin(r)/π, r = max(0, 1 − 1/mean z²), kept for comparison.

Writes into --out: seed_sd.csv, seed_offset.csv, test_retest.csv, ceiling.csv,
da_by_z.csv, logit_axis.csv, ref_avg.csv, decisive_check.csv, table9_candidates.csv,
ref3b.csv, da_size_by_ref_gap_mono_axis.png / .csv.

    python analysis/rq02_decisive_pairs/arr_reference_noise.py --out <dir> --cache <frame.pkl>
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from scipy.stats import norm

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO), str(_REPO.parent)]

from analysis import grids as G  # noqa: E402
from analysis.paths import DECISION_ACCURACY  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import load_mask  # noqa: E402
from analysis.rq02_decision_accuracy.reliable_tasks import load_reliable  # noqa: E402
from analysis.rq02_decision_accuracy.seed_uncertainty import scores  # noqa: E402
from evals.scripts.utils.configs import load_tasks  # noqa: E402
from analysis.rq05_design_decisions.analyze import seed_sd  # noqa: E402
from analysis.rq10_size_generalisation.above_reference import DESIGNS, gate_mask  # noqa: E402
from analysis.utils import (  # noqa: E402
    FRAC_TOL, GRID_SEED, MIN_PAIRS, SMALL_SIZES, TARGET_SIZE, at_fraction, design_axes, finals, ladder_frame,
    moved_axes, pair_sets, passes_gate)

POOL = "predictivity"
EDGES, LABELS = [0, 1, 2, 3, np.inf], ["<1", "1-2", "2-3", ">3"]
FINE = [0, .5, 1, 1.5, 2, 3, 4, 6, np.inf]


def arcsin_ceiling(z) -> float:
    r = max(0.0, 1 - 1 / np.mean(np.square(z)))
    return 0.5 + np.arcsin(r) / np.pi


def expectation(z) -> tuple[float, float]:
    """(seed-to-seed expectation, oracle bound) with the per-pair plug-in m² = max(z² − 1, 0):
    two draws of a gap with true δ/σ = m agree w.p. Φ(m)² + Φ(−m)²; a noiseless proxy w.p. Φ(m)."""
    m = np.sqrt(np.clip(np.square(np.asarray(z, float)) - 1, 0, None))
    return float(np.mean(norm.cdf(m) ** 2 + norm.cdf(-m) ** 2)), float(np.mean(norm.cdf(m)))


NOT_POINTS = {"f1", "mcc", "exact_match"}       # metrics that are no accuracy in points


def rule_of(tasks) -> pd.Series:
    fam = G.add_meta(pd.DataFrame({"task": list(tasks)})).set_index("task")["family"]
    fam = fam[fam != "loss"]
    meta = load_tasks()
    r = pd.Series(np.where(fam == "bpb", "bpb", np.where(fam.str.startswith("bbpb_"), "bbpb", "accuracy")), fam.index)
    other = [meta.get(t, meta.get(G.base(t), {})).get("metric") in NOT_POINTS for t in r.index]
    return r[~((r == "accuracy") & np.array(other))]


CFG = ["size", "L", "ladder", "data"]


def seed_offset(fin: pd.DataFrame, rule: pd.Series) -> pd.DataFrame:
    """Per replicated configuration and rule: seed 1904 minus the mean of its two replicates, against
    the replicates' own spread — a shift shared by every task is no seed noise of the replicates."""
    f = fin[fin.groupby(CFG + ["task"])["seed"].transform("nunique") >= 3].assign(rule=lambda x: x["task"].map(rule))
    w = f.dropna(subset=["rule"]).pivot_table(index=CFG + ["rule", "task"], columns="seed", values="primary_score")
    rows = []
    for key, g in w.groupby(level=CFG + ["rule"]):
        g = g.dropna(axis=1, how="all").dropna()
        reps = [c for c in g.columns if c != GRID_SEED]
        off = g[GRID_SEED] - g[reps].mean(axis=1)
        rows.append(dict(zip(CFG + ["rule"], key)) | {
            "n_tasks": len(g), "median_offset": off.median(), "share_positive": (off > 0).mean(),
            "replicate_abs_diff": (g[reps[0]] - g[reps[1]]).abs().median(),
            "offset_in_rep_sd": off.median() / (np.sqrt(((g[reps[0]] - g[reps[1]]) ** 2 / 2).mean()))})
    return pd.DataFrame(rows)


def seed_table(fin: pd.DataFrame, rule: pd.Series):
    """Per (size, task) pooled within-configuration variance of the replicate seeds, its pooled-over-sizes
    sd, and the summary (with the three-seed estimate and rq05's beside it)."""
    v3 = fin.groupby(CFG + ["task"])["primary_score"].agg(["var", "count"]).reset_index()
    sd3 = np.sqrt(v3[v3["count"] >= 2].groupby("task")["var"].mean())
    v = fin[fin["seed"] != GRID_SEED].groupby(CFG + ["task"])["primary_score"].agg(["var", "count"]).reset_index()
    v = v[v["count"] >= 2]
    per_size = np.sqrt(v.groupby(["size", "task"])["var"].mean()).replace(0, np.nan)   # identical replicates: no sd
    pooled = np.sqrt(v.groupby("task")["var"].mean()).replace(0, np.nan)
    old = seed_sd(fin)
    rows = []
    for r, tasks in rule.groupby(rule).groups.items():
        k = 100 if r == "accuracy" else 1
        for size in ["175M", "600M", "1B", "pooled"]:
            s = (pooled if size == "pooled" else per_size.xs(size)).reindex(tasks).dropna()
            rows.append({"rule": r, "size": size, "n_tasks": len(s), "median_sd": k * s.median(),
                         "q25": k * s.quantile(.25), "q75": k * s.quantile(.75),
                         "n_configs": int(v[v["task"].isin(tasks) & ((v["size"] == size) | (size == "pooled"))]
                                          .groupby(["size", "L", "ladder", "data"]).ngroups),
                         "rq05_median_sd": k * old.reindex(tasks).median() if size == "pooled" else np.nan,
                         "three_seed_median_sd": k * sd3.reindex(tasks).median() if size == "pooled" else np.nan})
        common = per_size.unstack("size").reindex(tasks).dropna()
        for a, b in (("175M", "600M"), ("600M", "1B"), ("175M", "1B")):
            rows.append({"rule": r, "size": f"ratio {b}/{a}", "n_tasks": len(common),
                         "median_sd": (common[b] / common[a]).median() if len(common) else np.nan})
    return per_size, pooled, pd.DataFrame(rows)


def test_retest(fin: pd.DataFrame, rule: pd.Series, mask, per_size: pd.Series) -> pd.DataFrame:
    """seed_uncertainty's test-retest view, per scoring rule and on every trained language: per seed pair
    and task, the design pairs both seeds read (≥ MIN_PAIRS, rule 5), their agreement, and the
    expectation predicted from the same pairs' gaps (both draws' z)."""
    fin = fin.assign(design="L" + fin["L"].astype(int).astype(str) + "-" + fin["ladder"] + "-" + fin["data"])
    rows = []
    for size in ["175M", "600M", "1B"]:
        at = fin[fin["size"] == size]
        nseed = at.groupby("design")["seed"].nunique()
        designs = sorted(nseed[nseed >= 3].index)
        seeds = sorted(set.intersection(*[set(at.loc[at["design"] == d, "seed"]) for d in designs]))
        sd = per_size.xs(size)
        for r, tasks in rule.groupby(rule).groups.items():
            tasks = sorted(set(tasks) & set(at["task"]))
            tasks = {t for t, ok in zip(tasks, passes_gate(mask, tasks, size, TARGET_SIZE)) if ok}
            sc = {s: scores(at, size, s) for s in seeds}
            for s1, s2 in combinations(seeds, 2):
                agree, z, ts = [], [], set()
                for t in tasks:
                    p, q, k = sc[s1].get(t, {}), sc[s2].get(t, {}), sd.get(t, np.nan)
                    pl = [(a, b) for a, b in combinations(designs, 2) if a in p and b in p and a in q and b in q]
                    if len(pl) < MIN_PAIRS or not np.isfinite(k):
                        continue
                    ts.add(t)
                    agree += [np.sign(p[a] - p[b]) == np.sign(q[a] - q[b]) for a, b in pl]
                    z += [abs(x[a] - x[b]) / (np.sqrt(2) * k) for x in (p, q) for a, b in pl]
                if not agree:
                    continue
                exp, orc = expectation(z)
                rows.append({"size": size, "rule": r, "seed": s1, "seed_b": s2, "designs": len(designs),
                             "da": np.mean(agree), "decisions": len(agree), "tasks": len(ts),
                             "expectation": exp, "oracle": orc, "arcsin": arcsin_ceiling(z), "mean_z2": np.mean(np.square(z))})
    return pd.DataFrame(rows)


def pair_frame(fin: pd.DataFrame, rule: pd.Series, sd: pd.Series, sd05: pd.Series, mask, ref_alt: pd.DataFrame,
               sizes, ref: str = TARGET_SIZE, fams=None) -> pd.DataFrame:
    """One row per (task, proxy size, design pair) the proxy and the reference both read, gated at both
    sizes (rule 1); `axis` is the moved axis of a mono-axis pair, else NaN."""
    grid = fin[fin["seed"] == GRID_SEED]
    if fams is not None:
        grid = grid[grid["family"].isin(fams)]
    attrs = design_axes(grid)
    multi = pair_sets(attrs)["multi-axis"]
    axis = [(lambda m: m[0] if len(m) == 1 else None)(moved_axes(attrs.loc[a], attrs.loc[b])) for a, b in multi]
    fams = list(attrs.index); fi = {f: i for i, f in enumerate(fams)}
    I, J = np.array([fi[a] for a, b in multi]), np.array([fi[b] for a, b in multi])
    W = grid[grid["task"].isin(rule.index)].pivot_table(index="task", columns=["size", "family"], values="primary_score")
    tasks = W.index
    R = W[ref].reindex(columns=fams).to_numpy()
    RA = ref_alt.reindex(index=tasks, columns=fams).to_numpy() if ref_alt is not None else R * np.nan
    dR, dA = R[:, I] - R[:, J], (R[:, I] + RA[:, I]) / 2 - (R[:, J] + RA[:, J]) / 2
    s = sd.reindex(tasks).to_numpy()[:, None] * np.sqrt(2)
    s05 = sd05.reindex(tasks).to_numpy()[:, None] * np.sqrt(2)
    out = []
    for size in sizes:
        P = W[size].reindex(columns=fams).to_numpy()
        dP = P[:, I] - P[:, J]
        ok = passes_gate(mask, tasks, size, ref).to_numpy()[:, None] & np.isfinite(dP) & np.isfinite(dR)
        t, p = np.nonzero(ok)
        out.append(pd.DataFrame({"task": tasks[t], "size": size, "pair": p, "a": I[p], "b": J[p],
                                 "axis": np.array(axis, dtype=object)[p], "gap": dR[t, p],
                                 "z": np.abs(dR[t, p]) / s[t, 0], "z05": np.abs(dR[t, p]) / s05[t, 0], "zp": np.abs(dP[t, p]) / s[t, 0],
                                 "agree": np.sign(dP[t, p]) == np.sign(dR[t, p]),
                                 "agree_avg": np.where(np.isfinite(dA[t, p]), np.sign(dP[t, p]) == np.sign(dA[t, p]), np.nan)}))
    d = pd.concat(out, ignore_index=True)
    d["rule"] = d["task"].map(rule)
    return d


def min_pairs(d: pd.DataFrame) -> pd.DataFrame:
    """Rule 5 per (task, size) cell of one pair set."""
    return d[d.groupby(["task", "size"])["pair"].transform("size") >= MIN_PAIRS]


def pair_sets_of(d: pd.DataFrame) -> dict:
    return {"multi-axis": min_pairs(d), "mono-axis": min_pairs(d[d["axis"].notna()])}


def boot(d: pd.DataFrame, keys: list, n_fams: int, B: int = 1000) -> pd.DataFrame:
    """Pooled DA per `keys` with a two-way cluster bootstrap (tasks and families resampled with replacement;
    a pair weighs by the product of its families' multiplicities)."""
    rng = np.random.default_rng(0)
    g = d.groupby(keys, sort=False).ngroup().to_numpy(); ng = g.max() + 1
    t = pd.factorize(d["task"].map(G.base))[0]; nt = t.max() + 1      # a task and its twins are one cluster
    a, b, y = d["a"].to_numpy(), d["b"].to_numpy(), d["agree"].to_numpy(float)
    reps = np.empty((B, ng))
    for i in range(B):
        wt = np.bincount(rng.integers(0, nt, nt), minlength=nt)
        wf = np.bincount(rng.integers(0, n_fams, n_fams), minlength=n_fams)
        w = wt[t] * wf[a] * wf[b]
        with np.errstate(invalid="ignore"):
            reps[i] = np.bincount(g, w * y, ng) / np.bincount(g, w, ng)
    lo, hi = np.nanpercentile(reps, [2.5, 97.5], axis=0)
    out = d.groupby(keys, sort=False).agg(da=("agree", "mean"), n_pairs=("agree", "size"), n_tasks=("task", "nunique"))
    return out.assign(lo=lo, hi=hi).reset_index()


def axis_spread(y: np.ndarray, axis_of_pair: np.ndarray, pair: np.ndarray, n_ax: int) -> float:
    """Pair-weighted variance across axes of the mean residual agreement."""
    a = axis_of_pair[pair]
    n = np.bincount(a, minlength=n_ax)
    m = np.bincount(a, y, minlength=n_ax) / np.maximum(n, 1)
    return float(np.sum(n * m ** 2) / n.sum())


def logit_axis(mono: pd.DataFrame, n_perm: int = 2000) -> pd.DataFrame:
    """agree ~ axis + size [+ z bins] (logistic): raw and z-adjusted DA per axis. With 3-4 design pairs on
    the small axes no cluster-robust p-value is trustworthy, so the axis term is tested by permuting the
    axis labels across design pairs: the statistic is the spread across axes of the agreement left after
    the (size, z bin) stratum means. An axis whose pairs miss z bins that hold ≥ 5 % of all pairs has an
    adjusted value extrapolated outside its support (`outside_z_support`)."""
    rng = np.random.default_rng(0)
    rows = []
    for r, d in mono.dropna(subset=["z"]).groupby("rule"):
        d = d.assign(zb=pd.cut(d["z"], FINE, right=False).astype(str), y=d["agree"].astype(float))
        res = {m: smf.glm(f, d, family=sm.families.Binomial()).fit()
               for m, f in (("axis only", "y ~ C(axis) + C(size)"), ("with z bins", "y ~ C(axis) + C(size) + C(zb)"))}
        for m, strata in (("axis only", ["size"]), ("with z bins", ["size", "zb"])):
            resid = (d["y"] - d.groupby(strata)["y"].transform("mean")).to_numpy()
            pid, pairs = pd.factorize(d["pair"])
            ax_of = pd.Series(d["axis"].to_numpy(), index=pid).groupby(level=0).first().sort_index()
            codes, levels = pd.factorize(ax_of)
            obs = axis_spread(resid, codes, pid, len(levels))
            null = [axis_spread(resid, rng.permutation(codes), pid, len(levels)) for _ in range(n_perm)]
            p = (1 + np.sum(np.array(null) >= obs)) / (n_perm + 1)
            share = d["zb"].value_counts(normalize=True)
            for ax in sorted(d["axis"].unique()):
                sub = d[d["axis"] == ax]
                rows.append({"rule": r, "model": m, "axis": ax, "design_pairs": sub["pair"].nunique(),
                             "raw_da": sub["y"].mean(), "n_pairs": len(sub), "median_z": sub["z"].median(),
                             "adjusted_da": res[m].predict(d.assign(axis=ax)).mean(),
                             "perm_p_axis": p, "n_design_pairs_total": len(pairs),
                             "outside_z_support": m == "with z bins" and bool((share[share >= .05].index.difference(sub["zb"].unique())).size)})
    return pd.DataFrame(rows)


def ceilings(sets: dict, sel: set) -> pd.DataFrame:
    rows = []
    for name, d in sets.items():
        d = d.dropna(subset=["z"])
        pops = [(r, x) for r, x in d.groupby("rule")] + [("Figure 3 tasks (acc+bBPB)", d[d["task"].isin(sel)])]
        for r, x in pops:
            lines = [("all pairs", x)] + ([(a, y) for a, y in x.groupby("axis")] if name == "mono-axis" else [])
            for line, y in lines:
                for size, q in y.groupby("size"):
                    exp, orc = expectation(q["z"])
                    rows.append({"pairs": name, "rule": r, "line": line, "size": size, "n_pairs": len(q),
                                 "n_tasks": q["task"].nunique(), "mean_z2": np.mean(q["z"] ** 2),
                                 "expectation": exp, "oracle": orc, "arcsin": arcsin_ceiling(q["z"]),
                                 "da_pooled": q["agree"].mean(),
                                 "da_task_mean": q.groupby("task")["agree"].mean().mean(),
                                 "share_z_lt_2": (q["z"] < 2).mean()})
    return pd.DataFrame(rows)


def figure(bz: pd.DataFrame, ceil: pd.DataFrame, path: Path) -> None:
    """DA-size by standardized reference gap, one panel per scoring rule (mono-axis pairs), with the
    seed-to-seed expectation (dashed), the oracle bound (dotted) and the all-pairs DA (black); the
    drawn values go to the CSV of the same stem."""
    import matplotlib.pyplot as plt
    from analysis import style as S
    plt.rcParams.update(S.RC)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    x = np.arange(len(SMALL_SIZES))
    for ax, (r, lab) in zip(axs, (("accuracy", "Accuracy"), ("bbpb", "bBPB"), ("bpb", "BPB"))):
        for i, zb in enumerate(LABELS):
            g = bz[(bz["pairs"] == "mono-axis") & (bz["rule"] == r) & (bz["zbin"] == zb)].set_index("size").reindex(SMALL_SIZES)
            ax.errorbar(x + (i - 1.5) * .08, g["da"], yerr=[g["da"] - g["lo"], g["hi"] - g["da"]], fmt="-o", ms=3.5,
                        lw=1.2, capsize=2, color=S.RAMP[min(i, len(S.RAMP) - 1)] if len(S.RAMP) > 3 else None, label=f"$z$ {zb}")
        g = bz[(bz["pairs"] == "mono-axis") & (bz["rule"] == r) & (bz["zbin"] == "all")].set_index("size").reindex(SMALL_SIZES)
        ax.plot(x, g["da"], "-s", ms=3.5, color=S.INK, lw=1.6, label="All pairs")
        c = ceil[(ceil["pairs"] == "mono-axis") & (ceil["rule"] == r) & (ceil["line"] == "all pairs")].set_index("size").reindex(SMALL_SIZES)
        ax.plot(x, c["expectation"], ls="--", color=S.MUTED, lw=1.2, label="Seed-to-seed expectation")
        ax.plot(x, c["oracle"], ls=(0, (1, 1.5)), color=S.MUTED, lw=1.2, label="Oracle bound")
        ax.axhline(.5, color=S.MUTED, lw=.7, ls=":")
        ax.set_xticks(x); ax.set_xticklabels(SMALL_SIZES); ax.set_xlabel("Proxy size"); ax.set_ylim(.3, 1.02)
        ax.set_title(lab, loc="left", fontsize=9); ax.grid(color=S.GRID, lw=.6); S.clean(ax)
    axs[0].set_ylabel(f"Decision accuracy against {TARGET_SIZE}")
    axs[0].legend(fontsize=6.5, frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    m = ceil[(ceil["pairs"] == "mono-axis") & (ceil["line"] == "all pairs")][["rule", "size", "expectation", "oracle"]]
    (bz[bz["pairs"] == "mono-axis"].merge(m, on=["rule", "size"], how="left")
     .to_csv(path.with_suffix(".csv"), index=False))


def main(out: Path, cache: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_pickle(cache) if cache.exists() else ladder_frame("predictivity_seeds", above_reference=True)
    df.to_pickle(cache)
    fin = finals(df)
    rule = rule_of(fin["task"].unique())
    mask = load_mask(POOL)

    so = seed_offset(fin, rule)
    so.to_csv(out / "seed_offset.csv", index=False); print(so.round(4).to_string())
    per_size, sd, st = seed_table(fin[fin["size"] != "3B"], rule)
    st.to_csv(out / "seed_sd.csv", index=False); print(st.round(3).to_string())
    sd05 = seed_sd(fin)
    tr = test_retest(fin, rule, mask, per_size)
    tr.to_csv(out / "test_retest.csv", index=False); print(tr.round(3).to_string())

    r17 = df[(df["size"] == TARGET_SIZE) & (df["seed"] == GRID_SEED)]
    alt = at_fraction(r17, 0.95, tol=FRAC_TOL).pivot_table(index="task", columns="family", values="primary_score")
    d = pair_frame(fin[fin["size"] != "3B"], rule, sd, sd05, mask, alt, SMALL_SIZES)
    n_fams = d[["a", "b"]].max().max() + 1
    sets = pair_sets_of(d)
    sel = set(load_reliable(DECISION_ACCURACY / "pretraining" / POOL, "above_66_either", axes="mono-axis")["task"])

    ceil = ceilings(sets, sel)
    ceil.to_csv(out / "ceiling.csv", index=False)

    long = []
    for name, x in sets.items():
        x = x.dropna(subset=["z"])
        long += [x.assign(pairs=name, zbin=pd.cut(x["z"], EDGES, labels=LABELS, right=False).astype(str)),
                 x.assign(pairs=name, zbin="all")]
    bz = boot(pd.concat(long, ignore_index=True), ["pairs", "rule", "size", "zbin"], n_fams)
    bz.to_csv(out / "da_by_z.csv", index=False)
    figure(bz, ceil, out / "da_size_by_ref_gap_mono_axis.png")

    logit_axis(sets["mono-axis"]).to_csv(out / "logit_axis.csv", index=False)

    ra = []
    for name, x in sets.items():
        x = min_pairs(x.dropna(subset=["agree_avg"]))
        ra.append(x.groupby(["rule", "size"]).agg(da_final=("agree", "mean"), da_avg_95_100=("agree_avg", "mean"),
                                                  n_pairs=("agree", "size"), n_tasks=("task", "nunique"))
                  .reset_index().assign(pairs=name))
    pd.concat(ra).to_csv(out / "ref_avg.csv", index=False)
    print("1.7B rows at 95 %:", alt.notna().sum().sum(), "of", r17[r17["frac"] > .99].shape[0])

    # the paper's "two seed sds" (decisive_pairs, k = 2), rebuilt here with rq05's sd and with the pooled sd
    dc = []
    m = sets["multi-axis"]; m = m[m["rule"].isin(["accuracy", "bbpb"])]
    for col in ("z05", "z"):
        k = m[m[col] > 2]
        k = k[k.groupby(["task", "size"])["pair"].transform("size") >= MIN_PAIRS]
        dc.append(k.groupby("size").agg(da=("agree", "mean"), n_pairs=("agree", "size"), n_tasks=("task", "nunique"))
                  .assign(sd=col, cell_mean=k.groupby(["size", "task"])["agree"].mean().groupby("size").mean()).reset_index())
    pd.concat(dc).to_csv(out / "decisive_check.csv", index=False)

    # Table 9 has no generator in the repo: cumulative counts of accuracy pairs within eps pp, per candidate population
    t9 = []
    for name, x in sets.items():
        for popn, y in (("all gated", x), ("Figure 3 tasks", x[x["task"].isin(sel)])):
            y = y[y["rule"] == "accuracy"]
            for eps in (0.1, 0.25, 0.5, 1, 2):
                w = y[np.abs(y["gap"]) * 100 <= eps + 1e-9]
                t9.append({"pairs": name, "population": popn, "eps": eps, "within": len(w),
                           "reversed": int((~w["agree"]).sum()), "already": int(w["agree"].sum()), "total": len(y)})
    pd.DataFrame(t9).to_csv(out / "table9_candidates.csv", index=False)

    # the 3B check against the same noise units
    attrs = design_axes(fin[fin["seed"] == GRID_SEED])
    fams3 = [f for f in attrs.index[DESIGNS["3B"](attrs)] if ((fin["family"] == f) & (fin["size"] == "3B")).any()]
    m3 = gate_mask(df, POOL, "3B")
    d3 = pair_frame(fin, rule, sd, sd05, m3, None, [TARGET_SIZE], ref="3B", fams=fams3)
    rows = []
    for name, x in pair_sets_of(d3).items():
        for r, y in x.dropna(subset=["z"]).groupby("rule"):
            rows.append({"pairs": name, "rule": r, "n_pairs": len(y), "n_tasks": y["task"].nunique(),
                         "da_17_to_3B": y["agree"].mean(), "share_z3B_lt_1": (y["z"] < 1).mean(),
                         "share_z3B_lt_2": (y["z"] < 2).mean(), "share_z17_lt_2": (y["zp"] < 2).mean(),
                         "arcsin_3B": arcsin_ceiling(y["z"]),
                         "expectation_3B": expectation(y["z"])[0], "oracle_3B": expectation(y["z"])[1],
                         "expectation_17": expectation(y["zp"].dropna())[0]})
    pd.DataFrame(rows).to_csv(out / "ref3b.csv", index=False)
    print(len(fams3), "3B families"); print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True, help="pickle of the loaded ladder frame, reused when present")
    a = ap.parse_args()
    main(a.out, a.cache)
