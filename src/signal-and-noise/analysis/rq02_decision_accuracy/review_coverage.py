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
within benchmark family and to the 1B - 90M rise. The within-benchmark gap is the
mean over the families both tiers have (equal weight per family); a draw that
leaves a family without one of its tiers averages the families it keeps
(`share_draws_all_families` says how many draws keep all: down to 0.07, an L50
family often rests on one or two languages; dropping the other draws, as
before 2026-11-25, conditioned the interval on the draws that keep every thin
family and narrowed it).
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
coverage at 1B, with low power for the L50 tier.

The L8 - L50 gap within benchmark (headline: `within_gap`, the hierarchical
bootstrap and the exact within-family permutation test). It rests on 10
benchmark families at 90M and 13 at 1B, a median of 6 L50 languages per family
(3 families at 90M with one). 90M all pairs: +0.175 [-0.175, 0.386] mono and
+0.204 [-0.082, 0.402] multi, permutation p < 0.001 in both (`perm_p_holm`, Holm over the 8
accuracy rows at 90M/1B: < 0.01); 90M L50 pairs (every task on the same four
families' decisions): +0.10 [-0.11, 0.36] / +0.11 [-0.10, 0.37], p 0.11 / 0.07;
1B: -0.06 to +0.04, p 0.16-0.66. The permutation test is conditional on these
families (do L8 languages read higher than L50 ones within them?); the
hierarchical interval generalises to new families and languages and includes 0
everywhere. Reading: at 90M, within these families, L8-tier tasks agree more
often, but only when they are read on more and different decisions (all
pairs); on common decisions the gap halves and is not significant, and it does
not generalise beyond the ten families. No tier gap at 1B. Beside it, in the
tests table: the nanmean interval (a draw averages the families it keeps,
+0.175 [-0.097, 0.276]) and the pre-2026-11-25 conditional one (the 16-19 % of
draws that keep every family, [+0.075, +0.272]), which conditions each thin
family's Poisson weight on >= 1 and is too narrow.

Intervals added 2026-11-25 for the rebuttal's coverage numbers: the tier means of `tasks_by_tier` resample the
languages of the tier (1000 draws); a Spearman test resamples languages (`lo`/`hi`, 1000 draws: the languages share
pairs, so it is descriptive like the p); a sensitivity `delta` (subset minus headline, leave-one-family-out
included) carries `delta_lo`/`delta_hi` from the same two-way draws as both DAs (paired); a per-pair
`median_ref_gap_seed_sd` carries a task-bootstrap interval (1000 draws, the seed SD held fixed).

Outputs in pretraining/predictivity/review/, prefix `coverage_`:
    by_language.csv                              per language x size: tasks, benchmarks, above chance, kept, tier, share
    tasks_by_tier.csv                            per tier x size: mean accuracy tasks, benchmarks, tasks above chance
    da_size_by_tier_and_coverage_both_axes.csv   DA-size by tier and coverage bin, two readings
    da_size_tests_both_axes.csv                  tier gaps (pooled, within benchmark: nanmean and conditional), Spearman tests
    da_size_within_benchmark_gap_both_axes.csv   the within-benchmark gap: hierarchical bootstrap, permutation p, counts
    da_size_sensitivity_both_axes.csv            headline on subsets, leave-one-family-out, 1B - 90M rise
    per_pair_decomposition_by_tier_mono_axis.csv L50 mono-axis pairs: share of tasks agreeing and 1.7B gap, per tier
    da_size_by_tier_both_axes.png (+ .csv)       DA-size per tier, all-pairs reading

    cd src/signal-and-noise && PYTHONPATH=$PWD:$PWD/.. HF_HUB_OFFLINE=1 \
      python analysis/rq02_decision_accuracy/review_coverage.py --finals <finals_predictivity_seeds.pkl> --cache <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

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
    fin = fin[fin["size"].isin([*SMALL_SIZES, "1.7B"]) & (fin["frac"] > .99)]   # the bBPB store stops early on 11 cells
    attrs = design_axes(fin)
    st = fin_path.stat()                              # the cache is keyed on the finals file and on the code that builds it
    code = hashlib.sha1((inspect.getsource(decisions) + inspect.getsource(load) + str(SMALL_SIZES)).encode()).hexdigest()[:10]
    f = cache / f"coverage_decisions_{fin_path.stem}_{st.st_size}_{int(st.st_mtime)}_{code}.pkl"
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


def within_gap(kept: pd.DataFrame, dec: pd.DataFrame, n_boot: int = 1000, n_perm: int = 5000) -> pd.DataFrame:
    """The L8 - L50 gap within benchmark family (the mean over the families with both tiers of DA(L8) - DA(L50),
    each tier's DA the task mean of `two_way`), per (axes, reading, scoring, size):
    hierarchical bootstrap: Poisson(1) weights on the configuration families (pair weight = their product, as
    `two_way`), then the benchmark families resampled with replacement and, inside each drawn family, its
    languages resampled within each tier (stratified), so every drawn family keeps both tiers and the set of
    families never changes with the draw; and the exact within-family permutation test: the tier labels shuffled
    among a family's languages (counts kept), unit weights, two-sided p of the mean within-family gap."""
    rng = np.random.default_rng(0)
    R = kept[kept["tier"].isin(["L8", "L50"])].copy()
    grp = ["axes", "reading", "scoring", "size"]
    both = R.groupby([*grp, "bench"])["tier"].transform("nunique") == 2
    R = R[both].reset_index(drop=True)
    R["g"] = R.groupby(grp, sort=False).ngroup()
    R["gf"] = R.groupby([*grp, "bench"], sort=False).ngroup()
    R["s"] = R.groupby([*grp, "bench", "tier"], sort=False).ngroup()
    R["u"] = R.groupby([*grp, "bench", "tier", "language"], sort=False).ngroup()
    U, Sn, GF, Gn = R["u"].max() + 1, R["s"].max() + 1, R["gf"].max() + 1, R["g"].max() + 1
    unit = R.drop_duplicates("u").sort_values("u")
    u_s, s_gf = unit["s"].to_numpy(), R.drop_duplicates("s").sort_values("s")
    s_tier, s_gf = (s_gf["tier"] == "L8").to_numpy(), s_gf["gf"].to_numpy()
    gf_g = R.drop_duplicates("gf").sort_values("gf")["g"].to_numpy()
    # stratum slots: language draws within each (family, tier)
    s_units = [np.flatnonzero(u_s == k) for k in range(Sn)]
    s_size = np.array([len(x) for x in s_units]); s_start = np.r_[0, np.cumsum(s_size)[:-1]]
    flat = np.concatenate(s_units)
    gf_of_g = [np.flatnonzero(gf_g == k) for k in range(Gn)]
    C = kept["cell"].max() + 1
    fam = pd.Index(sorted(set(dec["family_a"]) | set(dec["family_b"])))
    fa, fb = fam.get_indexer(dec["family_a"]), fam.get_indexer(dec["family_b"])
    cell, match = dec["cell"].to_numpy(), dec["match"].to_numpy(float)
    rc, ru = R["cell"].to_numpy(), R["u"].to_numpy()

    def gaps(wf, wu, wgf):
        pw = wf[fa] * wf[fb]
        num, den = np.bincount(cell, pw * match, C), np.bincount(cell, pw, C)
        da = np.divide(num, den, out=np.zeros(C), where=den > 0)
        nu, du = np.bincount(ru, da[rc], U), np.bincount(ru, (den > 0)[rc].astype(float), U)
        with np.errstate(invalid="ignore", divide="ignore"):
            ds = np.bincount(u_s, wu * nu, Sn) / np.bincount(u_s, wu * du, Sn)
            l8, l50 = np.full(GF, np.nan), np.full(GF, np.nan)
            l8[s_gf[s_tier]], l50[s_gf[~s_tier]] = ds[s_tier], ds[~s_tier]
            gap = l8 - l50
            ok = np.isfinite(gap)
            return np.bincount(gf_g, np.where(ok, wgf * gap, 0), Gn) / np.bincount(gf_g, wgf * ok, Gn)

    point = gaps(np.ones(len(fam)), np.ones(U), np.ones(GF))
    boot = np.empty((n_boot, Gn))
    for i in range(n_boot):
        slots = flat[s_start.repeat(s_size) + (rng.random(len(flat)) * s_size.repeat(s_size)).astype(int)]
        wgf = np.zeros(GF)
        for k in range(Gn):
            np.add.at(wgf, rng.choice(gf_of_g[k], len(gf_of_g[k])), 1)
        boot[i] = gaps(rng.poisson(1.0, len(fam)).astype(float), np.bincount(slots, minlength=U).astype(float), wgf)
    # permutation: unit weights; per family, the tier labels shuffled among its languages
    pw = np.ones(len(fam))
    da = np.divide(np.bincount(cell, match, C), np.bincount(cell, None, C), out=np.zeros(C), where=np.bincount(cell, None, C) > 0)
    v = (np.bincount(ru, da[rc], U) / np.bincount(ru, None, U))            # per language: the mean over its tasks
    w = np.bincount(ru, None, U)                                           # its task count (two_way's task mean)
    u_gf, u_l8 = unit["gf"].to_numpy(), s_tier[u_s]
    perm = np.empty((n_perm, Gn))
    order = np.argsort(u_gf, kind="stable")
    for i in range(n_perm):
        key = u_gf * 2.0 + rng.random(U)                                  # shuffle within family
        o = np.argsort(key)
        lab = np.empty(U, bool); lab[o] = u_l8[order]                      # same L8 count per family, new languages
        with np.errstate(invalid="ignore", divide="ignore"):
            m8 = np.bincount(u_gf, w * v * lab, GF) / np.bincount(u_gf, w * lab, GF)
            m50 = np.bincount(u_gf, w * v * ~lab, GF) / np.bincount(u_gf, w * ~lab, GF)
        perm[i] = np.bincount(gf_g, m8 - m50, Gn) / np.bincount(gf_g, None, Gn)
    rows = []
    for k, g in R.groupby("g"):
        n50 = g[g["tier"] == "L50"].groupby("bench")["language"].nunique()
        n8 = g[g["tier"] == "L8"].groupby("bench")["language"].nunique()
        b = boot[:, k]
        rows.append(dict(zip(grp, g[grp].iloc[0])) | {
            "gap": point[k], "hier_lo": np.nanpercentile(b, 2.5), "hier_hi": np.nanpercentile(b, 97.5),
            "hier_sign_share": float(np.mean(b <= 0) if point[k] > 0 else np.mean(b >= 0)),
            "hier_nan_share": float(np.isnan(b).mean()),
            "perm_p": (1 + np.sum(np.abs(perm[:, k]) >= abs(point[k]) - 1e-12)) / (n_perm + 1),
            "n_benchmarks": g["bench"].nunique(), "L50_languages_per_benchmark_median": n50.median(),
            "L50_languages_per_benchmark_min": n50.min(), "L8_languages_per_benchmark_median": n8.median(),
            "benchmarks_one_L50_language": int((n50 == 1).sum())})
    return pd.DataFrame(rows)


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


def tier_means(cov: pd.DataFrame, cols=("n_acc_tasks", "n_acc_benchmarks", "above_chance"), n_boot: int = 1000) -> pd.DataFrame:
    """Per (tier, size): the mean over the tier's languages of `cols`, a language-bootstrap interval, and the
    languages with no accuracy task above chance."""
    rng = np.random.default_rng(0)
    rows = []
    for (tier, size), g in cov.groupby(["tier", "size"]):
        v = g[list(cols)].to_numpy(float)
        lo, hi = np.percentile(v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1), [2.5, 97.5], axis=0)
        rows.append({"tier": tier, "size": size, "n_languages": len(g)} | dict(zip(cols, v.mean(0)))
                    | {f"{c}_lo": x for c, x in zip(cols, lo)} | {f"{c}_hi": x for c, x in zip(cols, hi)}
                    | {"languages_none_above_chance": ", ".join(sorted(g.loc[g["above_chance"] == 0, "language"]))})
    return pd.DataFrame(rows)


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
    tier_means(cov).to_csv(OUT / "coverage_tasks_by_tier.csv", index=False)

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
                d = boot[:, i] - boot[:, j]          # a draw averages the families that keep both tiers in it
                with np.errstate(invalid="ignore"):          # (conditioning on all of them kept 16-19 % of the draws)
                    tests.append({**key, "test": "L8 - L50 gap within benchmark", "n_benchmarks": len(pairs),
                                  **band(np.mean(point[i] - point[j]), np.nanmean(d, axis=1)),
                                  "share_draws_all_families": float(np.mean(~np.isnan(d).any(1))),
                                  # the pre-2026-11-25 reading: only the draws that keep every family (conditional)
                                  **dict(zip(("conditional_lo", "conditional_hi"),
                                             np.percentile(np.mean(d[~np.isnan(d).any(1)], axis=1), [2.5, 97.5])
                                             if (~np.isnan(d).any(1)).any() else (np.nan, np.nan)))})
        lg = g.groupby("language")["da"].agg(["mean", "size"])
        if k[2] != "BPB":
            lg = lg[lg["size"] >= MIN_LANG_TASKS]                       # rule 8
        lg = lg.assign(tier=lg.index.map(TIER), share=lg.index.map(SHARE), cov=lg.index.map(n_bench))
        for name, x, strata in (("Spearman vs L50 token share", "share", None),
                                ("Spearman vs n benchmarks", "cov", None),
                                ("Spearman vs n benchmarks within tier", "cov", "tier")):
            d = lg.dropna(subset=[x])
            if len(d) >= 5:
                xs, ys, ss = d[x].to_numpy(float), d["mean"].to_numpy(), None if strata is None else d[strata].to_numpy()
                rho, p = spearman(xs, ys, ss)
                rng = np.random.default_rng(0)            # languages resampled: descriptive, they share pairs
                bs = [spearman(xs[i], ys[i], None if ss is None else ss[i], n=0)[0]
                      for i in (rng.integers(0, len(d), len(d)) for _ in range(1000))]
                lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                tests.append({**key, "test": name, "estimate": rho, "lo": lo, "hi": hi, "p_perm_descriptive": p,
                              "n_languages": len(d)})
    pd.DataFrame(tests).to_csv(OUT / "coverage_da_size_tests_both_axes.csv", index=False)
    wg = within_gap(kept, dec)
    # Holm over the rows of one scoring (pair sets x readings x sizes): "significant at 90M, not at 1B" is a pick
    wg["perm_p_holm"] = wg.groupby("scoring")["perm_p"].transform(lambda p: multipletests(p, method="holm")[1])
    wg.to_csv(OUT / "coverage_da_size_within_benchmark_gap_both_axes.csv", index=False)
    print(wg[wg["size"].isin(["90M", "1B"])].round(3).to_string())

    # 3. sensitivity of the headline, and the 1B - 90M rise in every subset
    sens = info[(info["breakdown"] == "subset") | ((info["breakdown"] == "tier") & (info["reading"] == "all pairs"))]
    sens = sens.assign(subset=np.where(sens["breakdown"] == "tier", sens["level"] + " tier", sens["level"]), row=sens.index)
    sens = sens.merge(sens[sens["subset"] == "headline"][["axes", "scoring", "size", "da", "row"]]
                      .rename(columns={"da": "headline", "row": "headline_row"}), on=["axes", "scoring", "size"])
    sens["delta"] = sens["da"] - sens["headline"]
    with np.errstate(invalid="ignore"):          # paired: subset and headline on the same two-way draws
        sens["delta_lo"], sens["delta_hi"] = np.nanpercentile(boot[:, sens["row"]] - boot[:, sens["headline_row"]],
                                                              [2.5, 97.5], axis=0)
    sens = sens.drop(columns=["row", "headline_row"])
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
    rng = np.random.default_rng(0)
    med_band = lambda v: pd.Series(np.nanpercentile(np.nanmedian(v.to_numpy()[rng.integers(0, len(v), (1000, len(v)))], 1),
                                                    [2.5, 97.5]), ["median_ref_gap_seed_sd_lo", "median_ref_gap_seed_sd_hi"])
    pp = l50.groupby(["family_a", "family_b", "axis", "scoring", "size", "tier"])
    (pp.agg(share_tasks_agree=("match", "mean"), n_tasks=("match", "size"), median_ref_gap=("ref_gap", "median"),
            median_ref_gap_seed_sd=("ref_gap_seed_sd", "median"))
     .join(pp["ref_gap_seed_sd"].apply(med_band).unstack()).reset_index()      # tasks resampled, the seed SD fixed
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
