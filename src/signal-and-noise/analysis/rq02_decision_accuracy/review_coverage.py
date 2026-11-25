"""ARR z9kP Q3: how sensitive are the DA-size findings to benchmark coverage,
in particular for the low-resource languages?

Population: the decision rows behind the paper's DA-size table
(`auto_da_size_table`: scale_convergence's `decisions` -> `reliability` ->
`keep_cells` on the finals of pool `predictivity_seeds`, seed-1904 pairs, gate
`predictivity` at the proxy and at 1.7B, >= MIN_PAIRS pairs), multi-axis and
mono-axis pair sets, proxies 90M-1B against the 1.7B final, scorings accuracy,
bBPB, per-language BPB (and acc+bBPB pooled). Trained languages only (the 50
of L50). A language's resource tier is `language_tier.tier_of_language` (the
smallest scheme-A L that trains it: L8 high-resource ... L50 lowest); its L50
token share is language_tier's committed per-language table (none for bs: 49
languages). Coverage = the number of benchmarks with an accuracy task in the
language (`auto_decision_guide.per_task`), in three quantile bins.

Pairs. `all pairs` is the paper's reading: a task is read on the pairs whose
two members train its language, so an L50-tier task reads only the four L50
families (median 4 mono-axis / 6 multi-axis pairs per task, against 51 / 276
for an L8 task; the figure legend prints the medians). The tier means agree
with `auto_decision_guide.tiers()` (own pairs, mono-axis) to within 0.003.
`L50 pairs` reads every task on the pairs among those
four families (mono-axis: two depth pairs, deep vs shallow at A and at AT3, and
two temperature pairs, A vs AT3 at deep and at shallow), the same decisions in
every tier. Without the T pairs that set has two pairs, below MIN_PAIRS, so the
axis split is a per-pair decomposition (`per_pair_decomposition`: one pair's
share of tasks agreeing, not a DA) beside the pair's effect at the reference,
the median |score_a - score_b| at 1.7B, raw and in seed SDs of a difference
(rq05 `seed_sd`). A T = 3 build moves tokens to the low-resource languages: on
the L50 tier the T pairs differ by 2.8 seed SDs in bBPB (11-12 in BPB) against
0.9-1.4 on the other tiers, and the depth pairs by 0.6-1.1 everywhere. The
tier gap is an effect-size property of the design, not of benchmark coverage.

Intervals: the two-way bootstrap as in `auto_da_size_table`, with languages in
place of its twin clusters (Poisson(1) weights on every configuration family, a
pair weighted by the product of its two, times Poisson(1) weights on every
language; 1000 draws, seeded per call), so the headline intervals here are not
the paper's. Applied to every row, to the L8 - L50 tier gap, to the same gap
within benchmark family and to the 1B - 90M rise. The within-benchmark gap is a
fixed contrast (equal weight on every family both tiers have): a draw that
leaves a family without one of its tiers is dropped, and `nan_share` says how
many were (up to 0.93: an L50 family often rests on one or two languages).
`sign_share` = share of the remaining draws on the other side of 0. Per-language tests (descriptive: the
languages share pairs, so the permutation p, (1 + #|null| >= |rho|) / 5001,
treats dependent points as independent): Spearman rho over languages between a
language's DA-size and its L50 share, its coverage, and coverage within tier
(ranks demeaned within tier, shuffled within tier). Benchmark scorings keep the
languages with >= MIN_LANG_TASKS tasks (rule 8); BPB has one task per language.
Sensitivity: the headline per scoring and proxy on each tier, L8 without
English, L30+L50, English left out, and each benchmark family left out (not
for BPB, a single family).

Verdict (2026-11 report): accuracy DA rises 0.03 (mono) to 0.05 (multi) from
90M to 1B; the multi-axis rise is borderline (sign share 0.03; its interval
excludes 0 in 6 of 42 leave-one-family-out subsets), flat in the mono L8 tier;
bBPB and BPB do not rise. No detectable dependence of accuracy DA on tier or
coverage at 1B, with low power for the L50 tier; at 90M the within-benchmark
gap favours the high-resource languages (+0.18 mono, +0.20 multi, sign share
0.00 over the 16-19 % of draws that keep every family).

Outputs in pretraining/predictivity/review/, prefix `coverage_`:
    by_language.csv                              per language x size: tasks, benchmarks, above chance, kept, tier, share
    da_size_by_tier_and_coverage_both_axes.csv   DA-size by tier and coverage bin, two readings
    da_size_tests_both_axes.csv                  tier gaps (pooled, within benchmark), Spearman tests
    da_size_sensitivity_both_axes.csv            headline on subsets, leave-one-family-out, 1B - 90M rise
    per_pair_decomposition_by_tier_mono_axis.csv L50 mono-axis pairs: share of tasks agreeing and 1.7B gap, per tier
    da_size_by_tier_both_axes.png (+ .csv)       DA-size per tier, all-pairs reading

    cd src/signal-and-noise && PYTHONPATH=$PWD:$PWD/.. HF_HUB_OFFLINE=1 \
      python analysis/rq02_decision_accuracy/review_coverage.py --finals <finals_predictivity_seeds.pkl> --cache <dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from analysis import grids as G  # noqa: E402
from analysis import style as St  # noqa: E402
from analysis.rq02_decision_accuracy.auto_da_size_table import scoring_of  # noqa: E402
from analysis.rq02_decision_accuracy.auto_decision_guide import dropouts, per_task  # noqa: E402
from analysis.rq02_decision_accuracy.language_tier import TIERS, tier_of_language  # noqa: E402
from analysis.rq05_design_decisions.analyze import seed_sd  # noqa: E402
from analysis.rq02_decision_accuracy.scale_convergence import L_COLOUR, decisions, keep_cells, reliability  # noqa: E402
from analysis.utils import (MIN_LANG_TASKS, SMALL_SIZES, benchmark_family, design_axes, moved_axes,  # noqa: E402
                            pair_sets)

GATE_POOL = "predictivity"
DA_DIR = Path(__file__).resolve().parent / "pretraining" / GATE_POOL
OUT = DA_DIR / "review"
SCORINGS = ("accuracy", "bBPB", "BPB", "acc+bBPB")
KEYS = ["axes", "reading", "scoring", "size"]
LABELS = [*KEYS, "breakdown", "level"]
TIER = tier_of_language()
SHARE = (pd.read_csv(DA_DIR / "reliability_da_size_vs_language_share_multi_axes.csv")
         .drop_duplicates("language").set_index("language")["share_L50"])


def load(fin_path: Path, cache: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(kept cells with a `cell` id, the decision rows behind them, design axes, the finals)."""
    fin = pd.read_pickle(fin_path)
    fin = fin[fin["size"].isin([*SMALL_SIZES, "1.7B"])]
    attrs = design_axes(fin)
    st = fin_path.stat()                              # the cache is keyed on the finals file it was built from
    f = cache / f"coverage_decisions_{fin_path.stem}_{st.st_size}_{int(st.st_mtime)}.pkl"
    if f.is_file():
        dec = pd.read_pickle(f)
    else:
        sets, l50 = pair_sets(attrs), set(attrs.index[attrs["L"] == 50])
        groups = {f"{a}|{r}": [p for p in sets[a] if r == "all pairs" or (p[0] in l50 and p[1] in l50)]
                  for a in ("multi-axis", "mono-axis") for r in ("all pairs", "L50 pairs")}
        dec = decisions(fin.assign(frac=1.0), groups, SMALL_SIZES, fin)
        dec.to_pickle(f)
    kept = keep_cells(reliability(dec), GATE_POOL)
    kept["tier"] = kept["language"].map(TIER)
    kept = kept[kept["tier"].notna()].reset_index(drop=True)          # trained languages only
    kept["cell"] = np.arange(len(kept))
    kept[["axes", "reading"]] = kept["group"].str.split("|", expand=True)
    kept["scoring"] = scoring_of(kept)
    kept["bench"] = kept["task"].map(lambda t: "bpb" if t.startswith("bpb_") else benchmark_family(G.base(t)))
    dec = dec.astype({c: str for c in ("task", "group", "size", "family_a", "family_b")})
    dec = dec.merge(kept[["task", "group", "size", "cell"]], on=["task", "group", "size"])
    kept = pd.concat([kept, kept[kept["scoring"] != "BPB"].assign(scoring="acc+bBPB")], ignore_index=True)
    return kept, dec, attrs, fin


def two_way(kept: pd.DataFrame, dec: pd.DataFrame, mem: pd.DataFrame, n_boot: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """auto_da_size_table's stats(): task-mean DA of every row of `mem` (row, cell), at unit weights
    and under n_boot draws of Poisson family x language weights."""
    C, R = kept["cell"].max() + 1, mem["row"].max() + 1
    M = sparse.csr_matrix((np.ones(len(mem)), (mem["row"], mem["cell"])), shape=(R, C))
    fam = pd.Index(sorted(set(dec["family_a"]) | set(dec["family_b"])))
    fa, fb = fam.get_indexer(dec["family_a"]), fam.get_indexer(dec["family_b"])
    cell, match = dec["cell"].to_numpy(), dec["match"].to_numpy(float)
    lang = kept.drop_duplicates("cell").set_index("cell")["language"].reindex(range(C))
    lc = pd.Index(sorted(lang.unique())).get_indexer(lang)

    def stats(wf, wl):
        pw = wf[fa] * wf[fb]
        num, den = np.bincount(cell, pw * match, C), np.bincount(cell, pw, C)
        da = np.divide(num, den, out=np.zeros(C), where=den > 0)
        cw = wl[lc] * (den > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return M @ (cw * da) / (M @ cw)
    rng = np.random.default_rng(0)
    point = stats(np.ones(len(fam)), np.ones(lc.max() + 1))
    boot = np.array([stats(rng.poisson(1.0, len(fam)).astype(float), rng.poisson(1.0, lc.max() + 1).astype(float))
                     for _ in range(n_boot)])
    return point, boot


def band(est: float, draws: np.ndarray) -> dict:
    d = draws[~np.isnan(draws)]
    return {"estimate": est, "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5),
            "sign_share": float(np.mean(d <= 0) if est > 0 else np.mean(d >= 0)), "nan_share": 1 - len(d) / len(draws)}


def spearman(x, y, strata=None, n: int = 5000) -> tuple[float, float]:
    """Spearman rho (ranks demeaned within `strata` when given) and its descriptive permutation p."""
    rx, ry = rankdata(x), rankdata(y)
    s = np.zeros(len(x), int) if strata is None else pd.factorize(strata)[0]
    for v in (rx, ry):
        v -= pd.Series(v).groupby(s).transform("mean").to_numpy()
    norm = np.sqrt((rx @ rx) * (ry @ ry))
    rng = np.random.default_rng(0)
    perm = np.tile(np.arange(len(x)), (n, 1))
    for k in np.unique(s):
        i = np.flatnonzero(s == k)
        perm[:, i] = rng.permuted(np.tile(i, (n, 1)), axis=1)
    rho = rx @ ry / norm
    return rho, (1 + np.sum(np.abs(ry[perm] @ rx / norm) >= abs(rho) - 1e-12)) / (n + 1)


def main(fin_path: Path, cache: Path) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    # 1. coverage per language
    t = per_task()
    cov = dropouts(t).merge(t[t["scoring"] == "acc"].groupby("language")["benchmark"].nunique()
                            .rename("n_acc_benchmarks"), on="language")
    cov["share_L50"] = cov["language"].map(SHARE)
    n_bench = cov.drop_duplicates("language").set_index("language")["n_acc_benchmarks"]
    e = np.floor(n_bench.quantile([0, 1 / 3, 2 / 3, 1])).astype(int).to_numpy()
    bins = pd.cut(n_bench, [e[0] - 1, e[1], e[2], e[3]],
                  labels=[f"{e[0]}-{e[1]} benchmarks", f"{e[1] + 1}-{e[2]} benchmarks", f"{e[2] + 1}-{e[3]} benchmarks"])
    cov["coverage_bin"] = cov["language"].map(bins.astype(str))
    kept, dec, attrs, fin = load(fin_path, cache)
    kept["coverage"] = kept["language"].map(bins.astype(str))
    n_kept = (kept[(kept["axes"] == "mono-axis") & (kept["reading"] == "all pairs")]
              .groupby(["language", "size", "scoring"]).size().unstack("scoring", fill_value=0)
              .add_prefix("kept_mono_").reset_index())
    cov.merge(n_kept, on=["language", "size"], how="left").to_csv(OUT / "coverage_by_language.csv", index=False)

    # every row the bootstrap reads: tiers and coverage bins (both readings), benchmark x tier (the
    # within-benchmark gap), and the headline subsets (all-pairs reading)
    h = kept[kept["reading"] == "all pairs"]
    subsets = {"headline": h, "L8 tier without English": h[(h["tier"] == "L8") & (h["language"] != "en")],
               "L30+L50 tiers (low-resource)": h[h["tier"].isin(["L30", "L50"])], "English left out": h[h["language"] != "en"]}
    nb = h[h["scoring"] != "BPB"]                     # BPB is one family: leaving a benchmark out does not touch it
    subsets |= {f"without {b}": nb[nb["bench"] != b] for b in sorted(nb["bench"].unique())}
    two = kept[kept["tier"].isin(["L8", "L50"])]
    mem = pd.concat([kept.assign(breakdown="tier", level=kept["tier"]),
                     kept.assign(breakdown="coverage", level=kept["coverage"]),
                     two.assign(breakdown="bench:" + two["bench"], level=two["tier"]),
                     *[g.assign(breakdown="subset", level=s) for s, g in subsets.items()]], ignore_index=True)
    mem["row"] = mem.groupby(LABELS, sort=False).ngroup()
    point, boot = two_way(kept, dec, mem)
    info = mem.groupby("row").agg(**{c: (c, "first") for c in LABELS}, n_tasks=("task", "nunique"),
                                   n_languages=("language", "nunique"), median_pairs=("n_comparable", "median"))
    info = info.assign(da=point[info.index], lo=np.nanpercentile(boot, 2.5, axis=0)[info.index],
                       hi=np.nanpercentile(boot, 97.5, axis=0)[info.index])
    idx = {tuple(r): i for i, r in zip(info.index, info[LABELS].itertuples(index=False))}

    # 2. + 4. DA-size by tier and coverage bin (BPB = the coverage-free reading)
    tab = info[info["breakdown"].isin(["tier", "coverage"])]
    tab.to_csv(OUT / "coverage_da_size_by_tier_and_coverage_both_axes.csv", index=False)

    tests = []
    for k, g in kept.groupby(KEYS):
        key = dict(zip(KEYS, k))
        a, b = idx.get((*k, "tier", "L8")), idx.get((*k, "tier", "L50"))
        if a is not None and b is not None:
            tests.append({**key, "test": "L8 - L50 tier gap", **band(point[a] - point[b], boot[:, a] - boot[:, b])})
            pairs = [(idx[(*k, f"bench:{f}", "L8")], idx[(*k, f"bench:{f}", "L50")]) for f in g["bench"].unique()
                     if (*k, f"bench:{f}", "L8") in idx and (*k, f"bench:{f}", "L50") in idx]
            if len(pairs) > 1:
                i, j = map(list, zip(*pairs))
                d = boot[:, i] - boot[:, j]          # a draw counts only with every family in both tiers: one fixed contrast
                tests.append({**key, "test": "L8 - L50 gap within benchmark", "n_benchmarks": len(pairs),
                              **band(np.mean(point[i] - point[j]), np.where(np.isnan(d).any(1), np.nan, d.mean(1)))})
        lg = g.groupby("language")["da"].agg(["mean", "size"])
        if k[2] != "BPB":
            lg = lg[lg["size"] >= MIN_LANG_TASKS]                       # rule 8
        lg = lg.assign(tier=lg.index.map(TIER), share=lg.index.map(SHARE), cov=lg.index.map(n_bench))
        for name, x, strata in (("Spearman vs L50 token share", "share", None),
                                ("Spearman vs n benchmarks", "cov", None),
                                ("Spearman vs n benchmarks within tier", "cov", "tier")):
            d = lg.dropna(subset=[x])
            if len(d) >= 5:
                rho, p = spearman(d[x].to_numpy(float), d["mean"].to_numpy(), None if strata is None else d[strata])
                tests.append({**key, "test": name, "estimate": rho, "p_perm_descriptive": p, "n_languages": len(d)})
    pd.DataFrame(tests).to_csv(OUT / "coverage_da_size_tests_both_axes.csv", index=False)

    # 3. sensitivity of the headline, and the 1B - 90M rise in every subset
    sens = info[(info["breakdown"] == "subset") | ((info["breakdown"] == "tier") & (info["reading"] == "all pairs"))]
    sens = sens.assign(subset=np.where(sens["breakdown"] == "tier", sens["level"] + " tier", sens["level"]))
    sens = sens.merge(sens[sens["subset"] == "headline"][["axes", "scoring", "size", "da"]]
                      .rename(columns={"da": "headline"}), on=["axes", "scoring", "size"])
    sens["delta"] = sens["da"] - sens["headline"]
    rise = []
    for (ax_, sc, s, b, lv), g in sens.groupby(["axes", "scoring", "subset", "breakdown", "level"]):
        i, j = idx.get((ax_, "all pairs", sc, "1B", b, lv)), idx.get((ax_, "all pairs", sc, "90M", b, lv))
        if i is not None and j is not None:
            rise.append({"axes": ax_, "scoring": sc, "subset": s, "size": "1B - 90M",
                         **band(point[i] - point[j], boot[:, i] - boot[:, j])})
    pd.concat([sens, pd.DataFrame(rise)], ignore_index=True).to_csv(OUT / "coverage_da_size_sensitivity_both_axes.csv",
                                                                   index=False)

    # per-pair decomposition of the L50 mono-axis reading (not a DA: one pair's share of tasks agreeing),
    # with the pair's effect at the reference: median |score_a - score_b| at 1.7B, raw and in seed SDs of a difference
    l50 = dec[dec["group"] == "mono-axis|L50 pairs"].merge(kept[["cell", "scoring", "tier"]], on="cell")
    pa = {p: "/".join(moved_axes(attrs.loc[p[0]], attrs.loc[p[1]])) for p in set(zip(l50["family_a"], l50["family_b"]))}
    l50["axis"] = [pa[p] for p in zip(l50["family_a"], l50["family_b"])]
    ref = fin[fin["size"] == "1.7B"].set_index(["task", "family"])["primary_score"]   # families carry their seed
    at = lambda fam: ref.reindex(pd.MultiIndex.from_arrays([l50["task"], l50[fam]])).to_numpy()
    l50["ref_gap"] = np.abs(at("family_a") - at("family_b"))
    l50["ref_gap_seed_sd"] = l50["ref_gap"] / (np.sqrt(2) * l50["task"].map(seed_sd(fin)))
    (l50.groupby(["family_a", "family_b", "axis", "scoring", "size", "tier"])
     .agg(share_tasks_agree=("match", "mean"), n_tasks=("match", "size"), median_ref_gap=("ref_gap", "median"),
          median_ref_gap_seed_sd=("ref_gap_seed_sd", "median")).reset_index()
     .to_csv(OUT / "coverage_per_pair_decomposition_by_tier_mono_axis.csv", index=False))

    # figure: DA-size per tier, all-pairs reading
    f = tab[(tab["breakdown"] == "tier") & (tab["reading"] == "all pairs") & (tab["scoring"] != "acc+bBPB")]
    stem = OUT / "coverage_da_size_by_tier_both_axes"
    f.to_csv(stem.with_suffix(".csv"), index=False)
    fig, grid = plt.subplots(2, 3, figsize=(10.5, 6.2), sharey=True, sharex=True)
    x = np.arange(len(SMALL_SIZES))
    for i, ax_ in enumerate(("mono-axis", "multi-axis")):
        for j, sc in enumerate(SCORINGS[:3]):
            ax = grid[i, j]
            for k, tr in enumerate(TIERS):
                g = f[(f["axes"] == ax_) & (f["scoring"] == sc) & (f["level"] == tr)].set_index("size").reindex(SMALL_SIZES)
                ax.errorbar(x + (k - 1.5) * .08, g["da"], yerr=[g["da"] - g["lo"], g["hi"] - g["da"]], color=L_COLOUR[tr],
                            marker="o", ms=3, lw=1.1, capsize=0, elinewidth=.7,
                            label=f"{tr} tier ({int(g['n_languages'].max())} lang., median {g['median_pairs'].median():g} pairs)")
            ax.axhline(.5, color=St.MUTED, lw=.6, ls=":")
            ax.set_xticks(x, SMALL_SIZES); ax.grid(color=St.GRID, lw=.5); St.clean(ax)
            grid[0, j].set_title(sc, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"DA-size vs 1.7B, {ax_} pairs")
            if i == 1:
                ax.set_xlabel("Proxy size")
            ax.legend(fontsize=5.5, frameon=False, loc="lower left") if j == 1 else None
    fig.suptitle("DA-size by language resource tier (smallest scheme-A L training the language): task mean, 95% two-way "
                 "bootstrap (families x languages).\nGate predictivity at proxy and 1.7B, >= 3 pairs; each task on the pairs "
                 "whose members train its language, so the L50 tier reads only the four L50 families.", fontsize=7.5)
    fig.tight_layout()
    St.save(fig, stem.with_suffix(".png"), 200)

    pd.set_option("display.width", 250)
    print(sens[sens["subset"] == "headline"].pivot_table(index=["axes", "scoring"], columns="size", values="da")[SMALL_SIZES].round(3))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--finals", type=Path, required=True, help="pickled finals(ladder_frame('predictivity_seeds'))")
    p.add_argument("--cache", type=Path, required=True, help="where the decision rows are cached, keyed on the finals file")
    a = p.parse_args()
    main(a.finals, a.cache)
