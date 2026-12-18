"""ARR review LHi5 W2: do the surrogates of Figure 4 fail on English too, on the same ladder?

Every rho is a Spearman rho with DA-size (proxy final -> reference final, multi-axis
pairs) with a 95 % cluster bootstrap (`auto_surrogates.boot_rho`; a cluster is a
(benchmark, language) task with its rf_ and bbpb_ twins, `grids.base`).

1. Figure 4's population split by the language of the text. Exactly
   `analyze.surrogates`' rows (pool `predictivity`, seed 1904, every cell;
   benchmark tasks, accuracy and bBPB twins; above chance at the proxy and at 1.7B,
   rule 1; an SNR at the proxy) and its eight statistics (`analyze.candidates`; the
   scaling-fit R2 refitted on the rungs up to the proxy, rule 11, from cached finals).
   ENGLISH_TEXT (INCLUDE v2 EN, CulturalBench, BLEnD: English text tagged with the
   culture's language) is left out of both groups, so a group is the language of the text. Groups: English, non-English, and the non-English tasks with
   >= MANY_PAIRS pairs (English DA runs over 378-496 pairs, non-English over a
   median of 78; every-benchmark stratum only). Two more readings (2026-11-25): the
   one-language-group families (SINGLE stratum: English-only families such as BBH and
   ACP-Bench, and the non-English-only ones), where the every-benchmark English rho
   falls; and `all tasks (Figure 4)`, every task of the every-benchmark stratum with the
   ENGLISH_TEXT families kept (Figure 4's own population), for every statistic,
   pooled scorings, with the cluster interval Figure 4 does not draw. The difference
   rho_English - rho_non-English per statistic (2026-11-30; pooled, every proxy, ranks
   within proxy) is bootstrapped by benchmark family, a family carrying its tasks of
   both languages so the two rhos share each replicate (rq13 review_english_reading's
   layer 2, there for the SNR alone); the three rhos carry the same family interval. Strata: every benchmark, and the PRIMARY one, the parallel
   benchmarks (families with both English and non-English tasks), which removes
   the English-only families (BBH, ACP-Bench, ...). Ranks within each proxy for
   `all proxies`; scorings pooled, within scoring, within benchmark family,
   accuracy, bBPB. Matched draws: N_MATCH draws of whole non-English clusters,
   as many as English has (every benchmark: uniform over clusters; parallel: per
   family, English's cluster count of that family), every scoring of a cluster
   kept, so what is matched is the cluster count (and, on the parallel stratum,
   the family mix).
2. Four-family groups on English tasks: rq13's mirrored groups (L1 = the only
   English-only models: DCLM-Edu deep and shallow, DCLM deep, FineWeb deep; L2,
   L15, L30 = four multilingual families built the same way), seed 1904, 6 pairs,
   on rq13's `surrogate()` population (`shared`: the English tasks above chance
   at the proxy and 1.7B that every family of every group has; the bBPB twins, 74 %
   of it, have no chance level and pass the gate by rule 1). rel_std SNR only.
   The decisions differ by group: at L1 three of six pairs move the English
   corpus, at L >= 15 they move non-English data, so English DA is near a coin
   flip there (mean DA reported beside rho, `mean_da_lo`/`_hi` resampling task
   clusters with the six pairs held fixed).
3. DataDecide subsampled to our design: the cached `core` split (last five
   checkpoints of 25 recipes, seed index 2) on the nine OLMES tasks of rq13's
   `allenai_snr.py`, read on rq07's metric mapping; rel_std SNR with the
   detrended noise over those five checkpoints; DA-size 150M/300M/750M -> 1B;
   N_SUBSETS random subsets of k recipes (k = 4 is our 6 pairs). All 25 recipes
   carry a 95 % bootstrap over the 8 benchmark families (ARC easy and challenge
   one family, as rq13's review_english_reading); a subset's range is over recipe
   draws only. Differences from rq07/rq13's DataDecide table (0.89 [0.44, 0.96],
   intermediate split): the core split's window is its last five checkpoints
   (about 86.5-100 % of the run) rather than rule 4's k/20 grid; not gated
   (neither is rq13's); three proxies against a 1B reference. The two all-recipe
   values estimate one quantity on two checkpoint windows; the subsets are drawn
   from the core split, so the core value is the one to set them against.
5. Verdict. On benchmarks present in both languages, the surrogate-DA correlation is
   the same for English and non-English tasks (the language of the benchmark is not
   the driver). The English-only control (L1, 4 designs, 6 pairs) gives rho 0.46 on
   the nine OLMES tasks, inside what DataDecide itself gives when cut to 4 recipes,
   so with as few designs per decision as our English-only cells the surrogate is as
   weak on DataDecide as on our ladder. At K >= 15 the English-task correlation
   collapses because those decisions change non-English data and English DA is a
   coin flip: a mismatch between the benchmark's language and what the decision
   changes. The Figure 4 English reading is not a design-count effect (496 pairs).
4. Literature, repo files only: Heineman et al. 2025 as reported (`literature.md`),
   our code on DataDecide and per K on the nine OLMES tasks (rq13 summary).

Outputs (pretraining/predictivity/review/), STEM = review_english_surrogates_da_size:
    STEM_multi_axes.csv                 reading 1
    STEM_matched_multi_axes.csv         reading 1, the cluster-matched draws summarised
    STEM_en_minus_non_en_multi_axes.csv reading 1, rho English - non-English per statistic, family bootstrap
    STEM_en_minus_non_en_22_definitions_multi_axes.csv/.tex  the same for rq03's 22 SNR definitions (the .tex is
                                        the paper's tables/english_control_22.tex, copied by make_rq_figures.py)
    STEM_four_family_multi_axes.csv     reading 2
    STEM_datadecide_subsets_multi_axes.csv  reading 3, one row per (k, subset)
    STEM_literature_multi_axes.csv      readings 2-4 side by side
    STEM_figure_multi_axes.png/.csv     the figure and the rows it draws

    cd src/signal-and-noise && PYTHONPATH=$PWD:$PWD/.. python analysis/rq04_surrogates/review_english_surrogates.py \
        --finals <cache>/finals_seeds_aboveref.pkl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[3])]

from analysis import grids as G  # noqa: E402
from analysis import style as S  # noqa: E402
from analysis.paths import DECISION_ACCURACY, GATE_AND_CURVES, NOISE_AND_SNR, SURROGATES  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import load_mask  # noqa: E402
from analysis.rq01_scaling_predictability.analyze import MIN_RUNGS, fit_table  # noqa: E402
from analysis.rq04_surrogates.analyze import MIN_TASKS, candidates, populations  # noqa: E402
from analysis.rq04_surrogates.auto_surrogates import boot_rho  # noqa: E402
from analysis.rq07_external_frameworks.build_allenai_variants import APERTUS_TASK, DATADECIDE_METRIC  # noqa: E402
from analysis.rq13_english_only.allenai_snr import TASKS as OLMES  # noqa: E402
from analysis.rq13_english_only.english_only import MIRROR  # noqa: E402
from analysis.utils import (BBPB, EVAL_SIZES, SMALL_SIZES, TARGET_SIZE, assign_language, benchmark_family,  # noqa: E402
                            checkpoint_noise, languages_only, pair_agreement, passes_gate)
from evals.scripts.utils.configs import accuracy_metric  # noqa: E402
from snr.constants import DATA_DIR  # noqa: E402
from snr.snr_variants import rel_std_snr  # noqa: E402

POOL = "predictivity"
OUT = SURROGATES / "pretraining" / POOL / "review"
STEM, AX = "review_english_surrogates_da_size", "_multi_axes"
RQ13 = Path(__file__).resolve().parents[1] / "rq13_english_only" / "pretraining" / POOL
DD_CORE = Path(DATA_DIR) / "data" / "core-00000-of-00001.parquet"
DD_SIZES, DD_REF = ["150M", "300M", "750M"], "1B"
EN, NON_EN, MANY = "English", "non-English", "non-English, >= 190 pairs"
TEXT, ALL_TASKS = "English text, culture's language", "all tasks (Figure 4)"
SINGLE = "one-language-group families"     # the families of one group only: English-only (BBH, ACP-Bench, ...) or non-English-only
MANY_PAIRS = 190          # the languages >= 20 families train (es, de, ja, zh, ru, it, fr, fa)
# English text tagged with the culture's language (configs/tasks.json prompts): in neither group
ENGLISH_TEXT = ("include_v2_en", "cultural_bench_easy", "cultural_bench_hard", "blend_sample")
ALL_B, PARALLEL = "every benchmark", "parallel benchmarks"
SNR = "SNR, relative std"
ALL = "all proxies"
N_BOOT, N_MATCH, N_SUBSETS = 500, 1000, 2000
SCORINGS = ("pooled", "within scoring", "within benchmark", "accuracy", "bBPB")
META = ("task", "language", "proxy", "da", "n_pairs", "scoring", "cluster", "family", "group", "parallel")


def fit_r2(finals: Path) -> pd.DataFrame:
    """`analyze.proxy_fit_r2` on cached finals instead of a ladder-frame load."""
    fin = pd.read_pickle(finals)
    fin = fin[fin["frac"] > .99]          # the bBPB store stops early on 11 cells: a last row before the end is no final
    out = {}
    for s in SMALL_SIZES:
        rungs = EVAL_SIZES[:EVAL_SIZES.index(s) + 1]
        if len(rungs) >= MIN_RUNGS:
            out[s] = fit_table(fin[fin["size"].isin(rungs)], POOL)[0].groupby("task")["r2"].median()
    return pd.DataFrame(out)


def long_frame(finals: Path) -> pd.DataFrame:
    """One row per (task, proxy) of Figure 4's benchmark population, one column per statistic."""
    v = pd.read_csv(NOISE_AND_SNR / "pretraining" / POOL / "snr_variants_per_task.csv", index_col=0)
    v = languages_only(v.rename_axis("task").reset_index().assign(language=lambda x: x["task"].map(assign_language)))
    scores = pd.read_csv(GATE_AND_CURVES / "pretraining" / POOL / "above_random_scores.csv")
    pairs = pd.read_csv(DECISION_ACCURACY / "pretraining" / POOL / "da_all_n_pairs_per_task_both_axes.csv")
    pairs = pairs[pairs["axes"] == "multi-axis"].set_index("task")
    r2, mask = fit_r2(finals), load_mask(POOL)
    rows = []
    for s in SMALL_SIZES:
        keep = (v[f"snr_rel_std_{s}"].notna() & passes_gate(mask, v["task"], s, TARGET_SIZE).to_numpy()
                & populations(v["task"])["benchmark tasks"] & v[f"decision_acc_size_{s}"].notna())
        c = {k: pd.to_numeric(x, errors="coerce") for k, x in candidates(v, s, scores, r2).items() if x is not None}
        rows.append(pd.DataFrame({"task": v["task"], "language": v["language"], "proxy": s,
                                  "da": v[f"decision_acc_size_{s}"], "n_pairs": v["task"].map(pairs[f"decision_acc_size_{s}"]),
                                  **c})[keep])
    d = pd.concat(rows, ignore_index=True)
    d["scoring"] = np.where(d["task"].str.startswith(BBPB), "bBPB", "accuracy")
    d["cluster"] = d["task"].map(G.base)
    d["family"] = d["task"].map(lambda t: G.base(benchmark_family(t)))
    print(f"in neither group ({ENGLISH_TEXT}, English text): {d['family'].isin(ENGLISH_TEXT).sum()} (task, proxy) rows")
    # kept for the all-task (Figure 4) reading only: no English / non-English group, no family of both
    d["group"] = np.where(d["family"].isin(ENGLISH_TEXT), TEXT, np.where(d["language"] == "en", EN, NON_EN))
    both = d[d["group"] != TEXT].groupby("family")["group"].nunique()
    d["parallel"] = d["family"].isin(both[both == 2].index)
    print("parallel families:", sorted(both[both == 2].index))
    return d


def within(g: pd.DataFrame, proxy: str, sc: str) -> pd.Series | None:
    """The group label ranks are taken inside: the proxy for `all proxies`, plus the scoring or the family."""
    parts = ([g["proxy"]] if proxy == ALL else []) + ([g["scoring"]] if sc == "within scoring" else []) \
        + ([g["family"]] if sc == "within benchmark" else [])
    return pd.Series(pd.MultiIndex.from_arrays([x.to_numpy() for x in parts]).factorize()[0], index=g.index) if parts else None


def select(g: pd.DataFrame, proxy: str, sc: str) -> pd.DataFrame:
    g = g if proxy == ALL else g[g["proxy"] == proxy]
    return g[g["scoring"] == sc] if sc in ("accuracy", "bBPB") else g


def stats(d: pd.DataFrame) -> list[str]:
    return [c for c in d.columns if c not in META]


def strata(d: pd.DataFrame):
    yield ALL_B, d
    yield PARALLEL, d[d["parallel"]]


def split_rho(d: pd.DataFrame) -> pd.DataFrame:
    """Per stratum, group, proxy, scoring and statistic. Beside the matched strata: the English tasks of the
    one-language-group families (where the every-benchmark English rho falls), and Figure 4's whole population
    (every task, the English-text families included), pooled."""
    rows = []
    single = d[~d["parallel"] & (d["group"] != TEXT)]
    for stratum, ds in [*strata(d), (SINGLE, single)]:
        groups = [(EN, ds[ds["group"] == EN]), (NON_EN, ds[ds["group"] == NON_EN])]
        if stratum == ALL_B:          # the pair-count control on the full population only
            groups += [(MANY, ds[(ds["group"] == NON_EN) & (ds["n_pairs"] >= MANY_PAIRS)]), (ALL_TASKS, ds)]
        for grp, g in groups:
            for proxy in SMALL_SIZES + [ALL]:
                for sc in (("pooled",) if grp == ALL_TASKS else SCORINGS):
                    gs = select(g, proxy, sc)
                    for st in stats(d):
                        x = gs[gs[st].notna() & np.isfinite(gs[st])]
                        if len(x) < MIN_TASKS:
                            continue
                        w = within(x, proxy, sc)
                        r, lo, hi, n, nc = boot_rho(x[st], x["da"], x["cluster"], N_BOOT, within=w)
                        rows.append({"stratum": stratum, "group": grp, "proxy": proxy, "scoring": sc, "statistic": st,
                                     "rho": r, "lo": lo, "hi": hi, "n": n, "n_clusters": nc, "mean_da": x["da"].mean(),
                                     "sd_da": x["da"].std(), "median_pairs": x["n_pairs"].median()})
    return pd.DataFrame(rows)


def rho_within(x: pd.Series, y: pd.Series, w: pd.Series | None) -> float:
    """boot_rho's rho: percentile ranks inside each `w` group, then Pearson (Spearman when `w` is None)."""
    if w is None:
        return spearmanr(x, y).statistic
    return np.corrcoef(x.groupby(w.to_numpy()).rank(pct=True), y.groupby(w.to_numpy()).rank(pct=True))[0, 1]


def differences(d: pd.DataFrame) -> pd.DataFrame:
    """Per stratum and statistic (pooled, every proxy, ranks within proxy): rho of every task, of English, of
    non-English and English - non-English, one family bootstrap (N_BOOT draws) shared by the four."""
    rows = []
    for stratum, ds in strata(d):
        for st in stats(d):
            x = ds[ds[st].notna() & np.isfinite(ds[st])].reset_index(drop=True)
            def f(g):
                r = {grp: rho_within(h[st], h["da"], h["proxy"]) for grp, h in
                     ((ALL_TASKS, g), (EN, g[g["group"] == EN]), (NON_EN, g[g["group"] == NON_EN]))}
                return r | {f"{EN} - {NON_EN}": r[EN] - r[NON_EN]}
            rng, idx = np.random.default_rng(0), x.groupby("family").indices
            reps = pd.DataFrame([f(x.iloc[np.concatenate([idx[k] for k in rng.choice(list(idx), len(idx))])])
                                 for _ in range(N_BOOT)])
            groups = {ALL_TASKS: x, EN: x[x["group"] == EN], NON_EN: x[x["group"] == NON_EN]}
            for q, r in f(x).items():
                g = groups.get(q, x[x["group"] != TEXT])
                rows.append({"stratum": stratum, "statistic": st, "quantity": q, "rho": r,
                             "lo": np.nanpercentile(reps[q], 2.5), "hi": np.nanpercentile(reps[q], 97.5), "n": len(g),
                             "n_tasks": g["cluster"].nunique(), "n_families": g["family"].nunique()})
    return pd.DataFrame(rows)


def definitions(d: pd.DataFrame) -> pd.DataFrame:
    """`differences` for rq03's 22 SNR definitions on the same rows: one row per (stratum, definition)."""
    rq03 = NOISE_AND_SNR / "pretraining" / POOL
    defs = pd.read_csv(rq03 / "snr_variants_definitions.csv")
    v = pd.read_csv(rq03 / "snr_variants_per_task.csv", index_col=0)
    x = d[list(META)].assign(**{var: [v.at[t, f"snr_{var}_{p}"] for t, p in zip(d["task"], d["proxy"])]
                                for var in defs["variant"]})
    t, q = differences(x).pivot(index=["stratum", "statistic"], columns="quantity"), f"{EN} - {NON_EN}"
    out = pd.DataFrame({"rho_English": t["rho", EN], "rho_non_English": t["rho", NON_EN], "diff": t["rho", q],
                        "lo": t["lo", q], "hi": t["hi", q], "n_tasks_English": t["n_tasks", EN],
                        "n_tasks_non_English": t["n_tasks", NON_EN]}).reset_index().rename(columns={"statistic": "variant"})
    out.insert(2, "definition", out["variant"].map(defs.set_index("variant")["title"]))
    order = {var: i for i, var in enumerate(defs["variant"])}
    return out.sort_values(["stratum", "variant"], key=lambda s: s.map(order) if s.name == "variant" else s,
                           ascending=[False, True], ignore_index=True)       # parallel benchmarks first


def definitions_table(t: pd.DataFrame, path: Path) -> None:
    """The paper table (tabular only; make_rq_figures.py copies it to tables/english_control_22.tex): rho English and
    non-English on the parallel benchmarks, the difference with its interval on both strata, bold where it excludes 0."""
    num = lambda r: f"{r:.2f}".replace("-", "$-$")
    sgn = lambda r: f"{r:+.2f}".replace("-", "$-$")   # differences and their bounds carry a sign
    def diff(r):
        s = f"{sgn(r['diff'])} [{sgn(r['lo'])}, {sgn(r['hi'])}]"
        return f"\\textbf{{{s}}}" if r["lo"] > 0 or r["hi"] < 0 else s
    p, a = (t[t["stratum"] == s].set_index("variant") for s in (PARALLEL, ALL_B))
    lines = ["\\begin{tabular}{lrrrr}", "\\toprule",
             " & \\multicolumn{3}{c}{Benchmarks in English and other languages} & Every benchmark \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-5}",
             "Definition & $\\rho$ En & $\\rho$ non-En & Difference [95\\% CI] & Difference [95\\% CI] \\\\", "\\midrule"]
    lines += [f"\\texttt{{{var.replace('_', chr(92) + '_')}}} & {num(r['rho_English'])} & {num(r['rho_non_English'])} & "
              f"{diff(r)} & {diff(a.loc[var])} \\\\" for var, r in p.iterrows()]
    path.write_text("\n".join(lines + ["\\bottomrule", "\\end{tabular}", ""]))


def matched(d: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Draws of whole non-English clusters with English's cluster count (per family on the parallel stratum)."""
    rng = np.random.default_rng(0)
    ref = t[t["group"] == EN].set_index(["stratum", "proxy", "scoring", "statistic"])["rho"]
    rows = []
    for stratum, ds in strata(d):
        en, ne = ds[ds["group"] == EN], ds[ds["group"] == NON_EN]
        by = ["family"] if stratum == PARALLEL else []
        want = en.groupby(by)["cluster"].nunique() if by else pd.Series({"": en["cluster"].nunique()})
        pools = {f: ne[ne["family"] == f]["cluster"].unique() if by else ne["cluster"].unique() for f in want.index}
        idx = ne.groupby("cluster").indices
        draws = {}
        for _ in range(N_MATCH):
            cl = np.concatenate([rng.choice(pools[f], m, replace=len(pools[f]) < m) for f, m in want.items()])
            g = ne.iloc[np.concatenate([idx[c] for c in cl])]
            for proxy in SMALL_SIZES + [ALL]:
                for sc in SCORINGS:
                    gs = select(g, proxy, sc)
                    for st in stats(d):
                        x = gs[gs[st].notna() & np.isfinite(gs[st])]
                        if len(x) >= MIN_TASKS and (stratum, proxy, sc, st) in ref.index:
                            draws.setdefault((proxy, sc, st), []).append(rho_within(x[st], x["da"], within(x, proxy, sc)))
        for (proxy, sc, st), r in draws.items():
            q = np.nanpercentile(r, [2.5, 50, 97.5])
            e = ref[(stratum, proxy, sc, st)]
            rows.append({"stratum": stratum, "proxy": proxy, "scoring": sc, "statistic": st,
                         "matched": f"{want.sum()} non-English clusters" + (" (English's count per family)" if by else ""),
                         "rho_english": e, "matched_median": q[1], "matched_lo": q[0], "matched_hi": q[2],
                         "share_draws_le_english": np.mean(np.array(r) <= e), "n_draws": len(r)})
    return pd.DataFrame(rows)


def four_family() -> pd.DataFrame:
    """Reading 2: rq13's mirrored groups on `surrogate()`'s population, rel_std SNR against DA-size (6 pairs)."""
    snr = pd.read_csv(RQ13 / "english_only_snr_per_task.csv")
    snr = snr[snr["families"] == MIRROR]
    da = pd.read_csv(RQ13 / "english_only_da_size_per_task_both_axes.csv")
    da = da[(da["axes"] == "multi-axis") & (da["population"] == "all benchmarks") & da["shared"]].dropna(subset=["da"])
    p = da.merge(snr[["task", "group", "size", "snr"]], on=["task", "group", "size"]).dropna(subset=["snr"])
    p = p[p["size"].isin(SMALL_SIZES)].assign(cluster=lambda x: x["task"].map(G.base))
    rows = []
    for grp, g in p.groupby("group", sort=False):
        for proxy in SMALL_SIZES + [ALL]:
            gp = g if proxy == ALL else g[g["size"] == proxy]
            for sc in ("pooled", "accuracy", "bBPB"):
                gs = gp if sc == "pooled" else gp[gp["scoring"] == {"accuracy": "acc", "bBPB": "bbpb"}[sc]]
                if len(gs) < MIN_TASKS:
                    continue
                r, lo, hi, n, nc = boot_rho(gs["snr"], gs["da"], gs["cluster"], N_BOOT,
                                            within=gs["size"] if proxy == ALL else None)
                rng = np.random.default_rng(0)      # mean DA: task clusters resampled (the six pairs held fixed)
                idx = list(gs.groupby("cluster").indices.values())
                da_v = gs["da"].to_numpy()
                mlo, mhi = np.percentile([np.mean(np.concatenate([da_v[idx[j]] for j in rng.integers(0, len(idx), len(idx))]))
                                          for _ in range(N_BOOT)], [2.5, 97.5])
                rows.append({"group": grp, "models": "English-only (K=1)" if grp == "L1" else f"multilingual (K={grp[1:]})",
                             "proxy": proxy, "scoring": sc, "statistic": SNR, "rho": r, "lo": lo, "hi": hi, "n": n,
                             "n_clusters": nc, "n_pairs": int(gs["n_pairs"].iloc[0]), "mean_da": gs["da"].mean(),
                             "mean_da_lo": mlo, "mean_da_hi": mhi, "sd_da": gs["da"].std()})
    return pd.DataFrame(rows)


def datadecide_subsets() -> pd.DataFrame:
    """Reading 3: rho(rel_std SNR, DA-size) over the nine OLMES tasks x three proxies on k-recipe subsets."""
    df = pd.read_parquet(DD_CORE, columns=["task", "size", "mix", "step", "metrics"])
    df = df[df["task"].isin(OLMES.values()) & df["size"].isin(DD_SIZES + [DD_REF]) & df["step"].notna()]
    df = df[df["mix"].isin(df.loc[df["size"] == DD_SIZES[0], "mix"].unique())]       # the 25 recipes
    ours = {v: k for k, v in OLMES.items()}
    metric = {t: DATADECIDE_METRIC[accuracy_metric(APERTUS_TASK[t]) or "acc"] for t in df["task"].unique()}
    df["score"] = [m[metric[t]] for m, t in zip(df["metrics"], df["task"])]
    df["frac"] = df["step"] / df.groupby(["size", "mix"])["step"].transform("max")
    per = {}                                          # (task, size) -> per-recipe final, noise, window mean
    for (task, size), g in df.groupby(["task", "size"]):
        g = g.sort_values("step").groupby("mix")
        per[task, size] = pd.DataFrame({"final": g["score"].last(), "last_n": g["score"].mean(),
                                        "noise": g.apply(lambda x: checkpoint_noise(x["frac"], x["score"]))})
    recipes = per[next(iter(per))].index.to_numpy()
    rng = np.random.default_rng(0)
    rows = []
    for k in (4, 8, len(recipes)):
        for i in range(1 if k == len(recipes) else N_SUBSETS):
            sub = rng.choice(recipes, k, replace=False)
            pts = []
            for task in OLMES.values():
                ref = per[task, DD_REF].loc[sub, "final"].to_dict()
                for s in DD_SIZES:
                    q = per[task, s].loc[sub]
                    snr = rel_std_snr(q["noise"].to_numpy(), q["final"].to_numpy(),
                                      np.full(k, q["final"].std(ddof=0)), q["last_n"].to_numpy())[2]
                    pts.append((s, snr, pair_agreement(q["final"].to_dict(), ref)[0], G.base(benchmark_family(ours[task]))))
            p = pd.DataFrame(pts, columns=["proxy", "snr", "da", "family"]).dropna()
            # all recipes: the interval resamples benchmark families (ARC easy + challenge one), as rq13's 0.89
            ci = boot_rho(p["snr"], p["da"], p["family"], N_BOOT)[1:3] if k == len(recipes) else (np.nan, np.nan)
            rows.append({"k_recipes": k, "n_pairs": k * (k - 1) // 2, "subset": i, "n_points": len(p),
                         "rho_pooled": spearmanr(p["snr"], p["da"]).statistic,
                         "rho_pooled_lo": ci[0], "rho_pooled_hi": ci[1], "n_families": p["family"].nunique(),
                         "rho_within_proxy": rho_within(p["snr"], p["da"], p["proxy"]), "mean_da": p["da"].mean(),
                         "tasks": ",".join(ours[t] for t in OLMES.values())})
    return pd.DataFrame(rows)


def literature(t: pd.DataFrame, k: pd.DataFrame, dd: pd.DataFrame) -> pd.DataFrame:
    """Readings 2-4 side by side, each row with its file and whether it is gated."""
    here = "analysis/rq04_surrogates/pretraining/predictivity/review/"
    lit = [{"source": "Heineman et al. 2025, as reported", "file": "analysis/rq04_surrogates/literature.md",
            "population": "DataDecide 60M-750M -> 1B, 25 recipes, their benchmarks", "gated": "no",
            "statistic": "SNR vs DA, correlation R (as reported)", "value": 0.79, "lo": np.nan, "hi": np.nan, "n": np.nan}]
    s = pd.read_csv(RQ13 / "english_only_allenai_snr_da_summary.csv")
    lit += [{"source": f"rq13 allenai_snr.py, {r.group}", "file": "analysis/rq13_english_only/pretraining/predictivity/"
             "english_only_allenai_snr_da_summary.csv",
             "population": ("DataDecide intermediate split, 150M-750M -> 1B, 25 recipes (300 pairs)" if r.group == "DataDecide"
                            else f"ladder {r.group} four families, 90M-1B -> 1.7B (6 pairs)") + ", 9 OLMES tasks",
             "gated": "no" if r.group == "DataDecide" else "yes (rule 1)",
             "statistic": "Spearman rho, log10 rel_std SNR vs DA-size, (task, proxy) points pooled", "value": r.rho,
             "lo": r.ci_low, "hi": r.ci_high, "n": r.n_points} for r in s.itertuples()]
    for kk, g in dd.groupby("k_recipes"):
        q = np.nanpercentile(g["rho_pooled"], [2.5, 50, 97.5])
        if len(g) == 1:                                   # all recipes: one value, its family-bootstrap interval
            q = [g["rho_pooled_lo"].iloc[0], g["rho_pooled"].iloc[0], g["rho_pooled_hi"].iloc[0]]
        lit.append({"source": f"this script, DataDecide {kk} recipes" + (" (all)" if len(g) == 1 else f" ({len(g)} subsets)"),
                    "file": here + f"{STEM}_datadecide_subsets{AX}.csv",
                    "population": f"DataDecide core split (last 5 checkpoints), 150M-750M -> 1B, {kk * (kk - 1) // 2} pairs, "
                                  "9 OLMES tasks", "gated": "no",
                    "statistic": "Spearman rho, rel_std SNR vs DA-size, (task, proxy) points pooled; " + (
                        "95 % bootstrap over the 8 benchmark families" if len(g) == 1 else "median and 95 % range over subsets"), "value": q[1], "lo": q[0], "hi": q[2],
                    "n": g["n_points"].median()})
    for grp in (EN, NON_EN):
        r = t.query("stratum == @PARALLEL and group == @grp and proxy == @ALL and scoring == 'pooled' "
                    "and statistic == @SNR").iloc[0]
        lit.append({"source": f"this script, Figure 4 population, {grp}, parallel benchmarks",
                    "file": here + f"{STEM}{AX}.csv", "gated": "yes (rule 1)",
                    "population": f"ladder every cell, 90M-1B -> 1.7B (median {r.median_pairs:.0f} pairs), {grp} tasks "
                                  "of the benchmark families with both English and non-English tasks",
                    "statistic": "Spearman rho (ranks within proxy), rel_std SNR vs DA-size", "value": r.rho, "lo": r.lo,
                    "hi": r.hi, "n": r.n})
    n = k[k["proxy"] == ALL].pivot_table(index="group", columns="scoring", values="n")
    bbpb = n["bBPB"] / n["pooled"]
    for r in k.query("proxy == @ALL and scoring == 'pooled'").itertuples():
        lit.append({"source": f"this script, four-family group {r.group} ({r.models})",
                    "file": here + f"{STEM}_four_family{AX}.csv", "gated": "yes (rule 1)",
                    "population": f"ladder {r.group} four families, 90M-1B -> 1.7B (6 pairs), English benchmark tasks "
                                  f"every family has ({bbpb[r.group]:.0%} bBPB twins); mean DA-size {r.mean_da:.2f}",
                    "statistic": "Spearman rho (ranks within proxy), rel_std SNR vs DA-size", "value": r.rho, "lo": r.lo,
                    "hi": r.hi, "n": r.n})
    return pd.DataFrame(lit)


def plot(t: pd.DataFrame, m: pd.DataFrame, lit: pd.DataFrame) -> None:
    mpl.rcParams.update(S.RC)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.1, 1, 1.2]})
    colors = {EN: S.SERIES[0], NON_EN: S.SERIES[1]}
    tp, mp = t[(t["stratum"] == PARALLEL) & (t["scoring"] == "pooled")], m[(m["stratum"] == PARALLEL) & (m["scoring"] == "pooled")]
    # (a) every statistic, every proxy (ranks within proxy), parallel benchmarks
    a = tp[(tp["proxy"] == ALL) & tp["group"].isin(colors)]
    order = a[a["group"] == NON_EN].sort_values("rho")["statistic"].tolist()
    mm = mp[mp["proxy"] == ALL].set_index("statistic").reindex(order)
    y = np.arange(len(order))
    ax[0].barh(y, mm["matched_hi"] - mm["matched_lo"], left=mm["matched_lo"], height=.7, color=S.GRID,
               label=f"non-English, {mm['matched'].iloc[0]}")
    for j, (grp, c) in enumerate(colors.items()):
        g = a[a["group"] == grp].set_index("statistic").reindex(order)
        ax[0].errorbar(g["rho"], y + (j - .5) * .25, xerr=[g["rho"] - g["lo"], g["hi"] - g["rho"]], fmt="o", ms=4,
                       capsize=2, color=c, label=f"{grp} (n = {int(g['n'].max())} task x proxy)")
    ax[0].set_yticks(y); ax[0].set_yticklabels(order, fontsize=7.5)
    ax[0].set_xlabel("Spearman ρ with DA-size (every proxy, ranks within proxy)")
    ax[0].set_title("(a) Figure 4's statistics, parallel benchmarks", loc="left")
    # (b) the SNR per proxy, with n per point
    x = np.arange(len(SMALL_SIZES))
    mb = mp[mp["statistic"] == SNR].set_index("proxy").reindex(SMALL_SIZES)
    ax[1].fill_between(x, mb["matched_lo"], mb["matched_hi"], color=S.GRID, label="non-English, cluster-matched draws")
    for j, (grp, c) in enumerate(colors.items()):
        g = tp[(tp["statistic"] == SNR) & (tp["group"] == grp)].set_index("proxy").reindex(SMALL_SIZES)
        ax[1].errorbar(x + (j - .5) * .12, g["rho"], yerr=[g["rho"] - g["lo"], g["hi"] - g["rho"]], fmt="o-", ms=4,
                       capsize=2, color=c, label=grp)
        for xi, (r, n) in enumerate(zip(g["rho"], g["n"])):
            ax[1].annotate(f"n={int(n)}", (xi + (j - .5) * .12, r), xytext=(4, -9 if j else 5), textcoords="offset points",
                           fontsize=5.5, color=c)
    ax[1].set_xticks(x); ax[1].set_xticklabels(SMALL_SIZES); ax[1].set_xlabel("Proxy model size")
    ax[1].set_ylabel("Spearman ρ, relative-std SNR vs DA-size")
    ax[1].set_title("(b) Relative-std SNR, parallel benchmarks", loc="left")
    # (c) the like-for-like forest: DataDecide full and subsampled, the ladder on the same nine tasks, then wider
    c = lit[lit["population"].str.contains("9 OLMES")].iloc[::-1].reset_index(drop=True)   # like for like only
    yc = np.arange(len(c))
    ax[2].errorbar(c["value"], yc, xerr=[c["value"] - c["lo"], c["hi"] - c["value"]], fmt="o", ms=4, capsize=2,
                   color=S.SERIES[0])
    ax[2].set_yticks(yc); ax[2].set_yticklabels([s.replace("this script, ", "").replace("rq13 allenai_snr.py, ", "9 OLMES, ")
                                                  for s in c["source"]], fontsize=6.5)
    ax[2].set_xlabel("Spearman ρ, SNR vs DA-size (95 % CI or subset range)")
    ax[2].set_title("(c) 9 OLMES tasks, (task, proxy) points pooled", loc="left")
    for a_ in ax:
        (a_.axvline if a_ is not ax[1] else a_.axhline)(0, color=S.MUTED, lw=.6)
        S.clean(a_)
    ax[0].legend(frameon=False, fontsize=6.5, loc="lower right"); ax[1].legend(frameon=False, fontsize=6.5)
    top = G._header(fig, "Do the surrogates of Figure 4 fail on English too?",
                    f"Spearman ρ with DA-size (proxy final → reference final, multi-axis), 95 % cluster bootstrap ((benchmark, "
                    f"language) with its twins); (a, b) Figure 4's tasks above chance at the proxy and {TARGET_SIZE}, benchmark "
                    "families with both English and non-English tasks, grey = draws of non-English clusters, English's count per "
                    "family; (c) the same nine OLMES tasks: DataDecide with all 25 recipes and random 4- and 8-recipe subsets "
                    "(ungated, core split) against our four-family groups (6 pairs, gated), rho pooled over proxies")
    fig.tight_layout(rect=(0, 0, 1, top))
    pd.concat([a.assign(panel="a"), tp[tp["statistic"] == SNR].assign(panel="b"), c.assign(panel="c")]).to_csv(
        OUT / f"{STEM}_figure{AX}.csv", index=False)
    S.save_figure(fig, OUT, f"{STEM}_figure{AX}")


def main(finals: Path) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = long_frame(finals)
    print(d.groupby(["proxy", "parallel", "group", "scoring"]).size().unstack([1, 2, 3]).reindex(SMALL_SIZES).to_string())
    dd = datadecide_subsets()
    dd.to_csv(OUT / f"{STEM}_datadecide_subsets{AX}.csv", index=False)
    print(dd.groupby("k_recipes")[["rho_pooled", "rho_within_proxy", "mean_da"]].describe(percentiles=[.025, .5, .975]).T.round(3))
    k = four_family()
    k.to_csv(OUT / f"{STEM}_four_family{AX}.csv", index=False)
    t = split_rho(d)
    t.to_csv(OUT / f"{STEM}{AX}.csv", index=False)
    diff = differences(d)
    diff.to_csv(OUT / f"{STEM}_en_minus_non_en{AX}.csv", index=False)
    print(diff.round(3).to_string(index=False))
    defs = definitions(d)
    defs.to_csv(OUT / f"{STEM}_en_minus_non_en_22_definitions{AX}.csv", index=False)
    definitions_table(defs, OUT / f"{STEM}_en_minus_non_en_22_definitions{AX}.tex")
    m = matched(d, t)
    m.to_csv(OUT / f"{STEM}_matched{AX}.csv", index=False)
    lit = literature(t, k, dd)
    lit.to_csv(OUT / f"{STEM}_literature{AX}.csv", index=False)
    plot(t, m, lit)
    print(lit[["source", "gated", "value", "lo", "hi", "n"]].round(2).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--finals", type=Path, required=True,
                   help="pickle of finals(ladder_frame('predictivity_seeds')) (the frame analyze.proxy_fit_r2 fits on)")
    main(p.parse_args().finals)
