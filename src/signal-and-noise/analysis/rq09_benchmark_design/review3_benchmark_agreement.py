"""Benchmark agreement (review, third pass): do the language versions of a benchmark
rank the configurations alike, does one benchmark at a proxy predict another at the
reference, and which benchmark characteristics go with either?

Population. The finals of pool `predictivity` (seed 1904, every ladder and data build,
90M-1.7B, rule 10), read from the review pickle (`--finals`, the driver's
`finals_seeds_aboveref.pkl`, 3B and the replicate seeds dropped here); trained languages
only (rule 2, the pool), parent tasks only (rule 6), no `multi` (rule 7, `with_meta`);
the mono-axis design pairs (rule 15, `mono_pairs`: 77 pairs, the paper's DA pair set).
A task's sign on a pair is the sign of the oriented score gap (higher is better,
`lower_is_better`), NaN where a family lacks the task or the task is at chance at that
size (rule 1, `passes_gate`). Two tasks AGREE on a pair when the signs match (a tie on
both sides agrees, `decision_acc_fast`'s rule); a (task, task) cell counts only with
>= MIN_PAIRS shared pairs (rule 5). 2 x agreement - 1 is Kendall's tau_a up to ties
(rq02 README), so agreement is the only statistic reported. The families named in
ENGLISH_TEXT (English text tagged with the culture's language) are left out of every
same-language reading and kept in the within-benchmark one.

1. Within-benchmark agreement (`within`): the pairs of tasks of one benchmark family in
   two different languages, at the same size (each size 90M-1.7B). Against it the
   between-benchmark agreement of the same tasks (`between`): the pairs of tasks of one
   language from two different benchmarks (a different `grids.base`, so no twin), and the
   twins (`twin`: same language, same base, another formulation or scoring, the same
   items). A benchmark's value pools its (task pair, design pair) comparisons; a pooled
   value over benchmarks weights each benchmark equally (`eq_ratio`).
2. Cross-benchmark DA-size (`cross`): X's final at a proxy (90M-1B) against Y's final at
   1.7B, X and Y in the same language, X any scoring (accuracy, bBPB, per-language BPB),
   Y an accuracy task; X gated at the proxy, Y at 1.7B. `own` is X = Y (rq02's per-task
   DA-size), `sibling` the same base and another task (twins, Belebele scripts, ARC-Easy
   vs -Challenge, a suite's subtasks), `other` another base. Pooled values weight each
   target benchmark equally.
3. Characteristics: rq09's `design_da.correlations` (Spearman rho over the accuracy
   benchmarks against each FAMILY_META characteristic, 95 % bootstrap over benchmarks)
   on the within-benchmark agreement, the own DA-size and the DA-size others reach on
   the benchmark, plus the language count.

Intervals: 95 % percentile, N_BOOT draws of the two-way cluster bootstrap
(`review2_common.Boot`) over benchmark bases (a benchmark with its twins; for the
cross-benchmark readings the TARGET's base) and design pairs. A single benchmark's
interval therefore resamples design pairs only.

Outputs (pretraining/predictivity/review3/):
    review3_within_benchmark_agreement_mono_axis.csv      per (benchmark, size): within, between, twin, within - between
                                                          (`within_task_pairs`: the unordered task pairs behind the
                                                          best-covered design pair, summed over the sizes for 90M-1B)
    review3_agreement_summary_mono_axis.csv               the pooled readings of 1 (all, by format/scoring, common set)
    review3_within_vs_between_agreement_mono_axis.png/.csv  the figure of 1
    review3_cross_benchmark_da_size_summary_mono_axis.csv  own / sibling / other by predictor scoring and proxy
    review3_cross_benchmark_da_size_by_language_mono_axis.csv  own vs other per language
    review3_cross_benchmark_da_size_predictors_mono_axis.csv   per predictor family: DA-size on other targets,
                                                          and minus the targets' own DA-size on the same cells
    review3_cross_benchmark_da_size_matrix_mono_axis.csv   predictor family x target family, pooled
    review3_cross_benchmark_da_size_common_mono_axis.png/.csv  the matrix over the commonly used benchmarks
    review3_predictor_da_size_mono_axis.png/.csv          the predictor ranking figure
    review3_cross_benchmark_da_size_{summary,predictors}_by_target_filter_mono_axis.csv
                                                          2 again on three target sets (`target_filter`): unfiltered,
                                                          above chance at the proxy too, and above_66_either
    review3_cross_benchmark_da_size_{summary,predictors}_by_target_scoring_mono_axis.csv
                                                          2 on accuracy, bBPB and per-language BPB targets
    review3_agreement_by_scoring_heatmap_mono_axis.png/.csv,
    review3_cross_benchmark_da_size_by_target_heatmap_mono_axis.png/.csv
                                                          1 and 2 by scoring and target filter, drawn as tables
    review3_task_agreement_da_all_mono_axis.csv           1 and 2 per task (interval over design pairs)
    review3_group_agreement_da_all_mono_axis.csv, _by_{script,category}_mono_axis.png/.csv
                                                          1 and 2 by language, script and category
    review3_characteristics_agreement_mono_axis.csv       3
    `_paper` twins (style.save_paper) of the two table heatmaps, the common matrix and the within figure.

    cd src/signal-and-noise && PYTHONPATH=$PWD:$PWD/.. python \
        analysis/rq09_benchmark_design/review3_benchmark_agreement.py --finals <cache>/finals_seeds_aboveref.pkl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO), str(_REPO.parent)]

from analysis import grids as G  # noqa: E402
from analysis import style as S  # noqa: E402
from analysis.paths import DECISION_ACCURACY  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import load_mask  # noqa: E402
from analysis.rq02_decision_accuracy.reliable_tasks import load_reliable  # noqa: E402
from analysis.rq02_decision_accuracy.review2_common import Boot, ci, fmt, mono_pairs, with_meta  # noqa: E402
from analysis.rq09_benchmark_design.analyze import task_domain  # noqa: E402
from analysis.rq09_benchmark_design.design_da import correlations, features  # noqa: E402
from evals.scripts.utils.configs import load_languages  # noqa: E402
from analysis.utils import ANALYSIS_SIZES, GRID_SEED, MIN_PAIRS, SMALL_SIZES, TARGET_SIZE, passes_gate  # noqa: E402

OUT = Path(__file__).resolve().parent / "pretraining" / "predictivity" / "review3"
SFX = "_mono_axis"
DIV = S.DIV.with_extremes(bad="white")   # rule 12: an empty cell is white (no value); grey stays for gated
N_BOOT = 1000
# English text tagged with the culture's language (rq04 review_english_surrogates.ENGLISH_TEXT)
ENGLISH_TEXT = ("include_v2_en", "cultural_bench_easy", "cultural_bench_hard", "blend_sample")
# the benchmarks commonly used in model development (paper, English-control appendix): ARC easy and
# challenge, HellaSwag, OpenBookQA, and the cloze (RF) forms of MMLU, Global-MMLU, Belebele, CommonsenseQA
COMMON = ["arc", "hellaswag", "openbookqa", "rf_mmlu", "rf_global_mmlu_full", "rf_belebele", "rf_commonsense_qa"]
PROXIES = list(SMALL_SIZES)
SCORINGS = {"acc": "Accuracy", "bbpb": "bBPB", "bpb": "Per-language BPB"}     # every table reads all three
SIZE_GROUPS = {TARGET_SIZE: [TARGET_SIZE], "90M-1B": PROXIES}
LANGS = load_languages()["languages"]
mpl.rcParams.update(S.RC)


# --- signs and the agreement kernel ---------------------------------------------------------

def load(finals: Path):
    fin = pd.read_pickle(finals)
    fin = fin[(fin["frac"] > 0.99) & (fin["seed"] == GRID_SEED) & fin["size"].isin(ANALYSIS_SIZES)]
    f = with_meta(fin)
    pairs = mono_pairs(f)
    meta = f.drop_duplicates("task").set_index("task")[["scoring", "benchmark", "language"]]
    meta["base"] = meta["benchmark"].map(G.base)
    meta["variant"] = np.where(meta["scoring"] != "acc", meta["scoring"],
                               meta["benchmark"].str.extract(r"^(rfgm|rf)_", expand=False).fillna("original"))
    y = f.pivot_table(index=["task", "size"], columns="family", values="y", aggfunc="first")
    y = y.reindex(columns=sorted(set(pairs["family_a"]) | set(pairs["family_b"])))
    mask = load_mask("predictivity")
    signs = {}
    for s in ANALYSIS_SIZES:
        ys = y.xs(s, level="size")
        ys = ys[passes_gate(mask, ys.index, s).to_numpy()]                            # rule 1 at this size
        d = ys[pairs["family_a"]].to_numpy() - ys[pairs["family_b"]].to_numpy()
        signs[s] = pd.DataFrame(np.sign(d), index=ys.index)
    pairs["pair"] = pairs["family_a"] + "|" + pairs["family_b"]
    return meta, pairs, signs


def agree3(a: np.ndarray, b: np.ndarray):
    """(agree, valid), Ta x Tb x P, from two sign arrays (NaN = no sign); a cell with fewer
    than MIN_PAIRS shared pairs is emptied (rule 5)."""
    va, vb = np.isfinite(a), np.isfinite(b)
    valid = va[:, None, :] & vb[None, :, :]
    agree = valid & (a[:, None, :] == b[None, :, :])
    small = valid.sum(-1) < MIN_PAIRS
    valid[small] = False
    agree[small] = False
    return agree, valid


def reduce(agree, valid, keep, ka, kb, pairs, names=("key_a", "key_b")) -> pd.DataFrame:
    """Long sums per (ka[i], kb[j], design pair) over the cells `keep` (Ta x Tb): agreeing pairs,
    compared pairs and (task, task) cells."""
    i, j = np.nonzero(keep & valid.any(-1))
    if not len(i):
        return pd.DataFrame()
    idx = pd.MultiIndex.from_arrays([np.asarray(ka)[i], np.asarray(kb)[j]], names=list(names))
    a = pd.DataFrame(agree[i, j].astype(float), index=idx, columns=pairs).groupby(level=[0, 1]).sum()
    n = pd.DataFrame(valid[i, j].astype(float), index=idx, columns=pairs).groupby(level=[0, 1]).sum()
    cells = pd.Series(1, index=idx).groupby(level=[0, 1]).sum().rename("cells")
    out = pd.concat({"agree": a.stack(), "n": n.stack()}, axis=1).rename_axis(list(names) + ["pair"]).reset_index()
    out = out[out["n"] > 0]
    return out.join(cells, on=list(names))


# --- 1. within- and between-benchmark agreement --------------------------------------------

def agreement_rows(meta, pairs, signs) -> pd.DataFrame:
    rows = []
    for s in ANALYSIS_SIZES:
        sg = signs[s]
        m = meta.loc[sg.index]
        for fam, g in m.groupby("benchmark"):                                             # within
            if g["language"].nunique() < 2:
                continue
            a = sg.loc[g.index].to_numpy()
            ag, va = agree3(a, a)
            lang = g["language"].to_numpy()
            r = reduce(ag, va, lang[:, None] != lang[None, :], g["scoring"].to_numpy(), g.index.to_numpy(), pairs["pair"])
            rows.append(r.assign(relation="within", size=s))
        ml = m[~m["base"].isin(ENGLISH_TEXT)]
        for lang, g in ml.groupby("language"):                                            # between, twin
            a = sg.loc[g.index].to_numpy()
            ag, va = agree3(a, a)
            base, fam = g["base"].to_numpy(), g["benchmark"].to_numpy()
            for rel, keep in (("between", base[:, None] != base[None, :]),
                              ("twin", (base[:, None] == base[None, :]) & (fam[:, None] != fam[None, :]))):
                r = reduce(ag, va, keep, g["scoring"].to_numpy(), g.index.to_numpy(), pairs["pair"])
                rows.append(r.assign(relation=rel, language=lang, size=s))
    t = pd.concat(rows, ignore_index=True).rename(columns={"key_a": "partner_scoring", "key_b": "task"})
    t["benchmark"] = t["task"].map(meta["benchmark"])
    t["scoring"] = t["benchmark"].map(meta.drop_duplicates("benchmark").set_index("benchmark")["scoring"])
    t["base"] = t["benchmark"].map(G.base)
    return t


def eq_ratio(boot: Boot, sel: np.ndarray, unit: str):
    """sum(agree) / sum(n) over the rows `sel`, each level of `unit` weighted equally (its rows
    rescaled by its total n): the mean over the units of their pooled agreement."""
    idx = np.flatnonzero(np.asarray(sel, bool))
    sub = boot.df.iloc[idx]
    tot = sub.groupby(unit, observed=True)["n"].transform("sum").to_numpy()
    num, den = sub["agree"].to_numpy() / tot, sub["n"].to_numpy() / tot
    with np.errstate(invalid="ignore", divide="ignore"):     # a draw that resamples none of the units: NaN, dropped by ci()
        return num.sum() / den.sum(), boot._sums(idx, num) / boot._sums(idx, den)   # Boot.ratio on row positions


def row(label, est_draws, **kw) -> dict:
    p, d = est_draws
    return {**kw, "reading": label, **ci(p, d)}


def diff(a, b):
    return a[0] - b[0], a[1] - b[1]


def agreement_tables(t: pd.DataFrame, meta: pd.DataFrame, signs: dict):
    # languages with a task above chance, per (benchmark, size); over the proxies, the most at any one
    langs = pd.DataFrame({s: meta.loc[signs[s].index].groupby("benchmark")["language"].nunique() for s in ANALYSIS_SIZES})
    langs = langs.fillna(0).assign(**{"90M-1B": lambda x: x[PROXIES].max(axis=1)})
    keys = ["relation", "partner_scoring", "benchmark", "scoring", "base", "size", "pair"]
    d = t.groupby(keys, observed=True)[["agree", "n", "cells"]].sum().reset_index()     # languages summed
    boot = Boot(d, clusters=("base", "pair"), n=N_BOOT)
    per, summ = [], []
    sizes = {s: (d["size"] == s).to_numpy() for s in ANALYSIS_SIZES} | {"90M-1B": d["size"].isin(PROXIES).to_numpy()}
    # one benchmark: its own pooled comparisons (the base cluster cancels: pairs only); intervals at the
    # reference and over the proxies pooled, the single proxies as points
    for fam in sorted(d.loc[d["relation"] == "within", "benchmark"].unique()):
        f = (d["benchmark"] == fam).to_numpy()
        sc = meta.loc[meta["benchmark"] == fam, "scoring"].iloc[0]
        same = d["partner_scoring"] == (sc if sc != "bpb" else "acc")       # BPB's one task per language: read against accuracy
        for s, sz in sizes.items():
            w, b, tw = (f & sz & (d["relation"] == r) & (same | (r != "between")) for r in ("within", "between", "twin"))
            if not w.any():
                continue
            rw = eq_ratio(boot, w, "benchmark")
            rec = {"benchmark": fam, "name": G.paper_name(fam), "scoring": sc, "size": s,
                   "n_languages": int(langs.at[fam, s]),
                   "within_task_pairs": int(d.loc[w].groupby("pair")["cells"].sum().max()) // 2}   # both orders counted
            rec |= {f"within_{k}": v for k, v in ci(*rw).items()}
            if b.any():
                rb = eq_ratio(boot, b, "benchmark")
                rec |= {f"between_{k}": v for k, v in ci(*rb).items()}
                rec |= {f"within_minus_between_{k}": v for k, v in ci(*diff(rw, rb)).items()}
            if tw.any():
                rec |= {f"twin_{k}": v for k, v in ci(*eq_ratio(boot, tw, "benchmark")).items()}
            per.append(rec)
    # pooled over benchmarks, each weighted equally
    groups = {"every accuracy benchmark": (d["scoring"] == "acc"),
              "accuracy, original format": d["benchmark"].map(meta.drop_duplicates("benchmark").set_index("benchmark")["variant"]).eq("original") & (d["scoring"] == "acc"),
              "accuracy, RF (cloze)": d["benchmark"].str.startswith("rf_"),
              "accuracy, LLM-RF": d["benchmark"].str.startswith("rfgm_"),
              "bBPB": d["scoring"] == "bbpb",
              "per-language BPB": d["scoring"] == "bpb",
              "commonly used (7)": d["benchmark"].isin(COMMON)}
    for g, gm in groups.items():
        sc = "acc" if g not in ("bBPB",) else "bbpb"
        for s, sz in sizes.items():
            w = gm & sz & (d["relation"] == "within")
            b = gm & sz & (d["relation"] == "between") & (d["partner_scoring"] == sc)
            tw = gm & sz & (d["relation"] == "twin")
            if not w.any():
                continue
            rw = eq_ratio(boot, w, "benchmark")
            nb = d.loc[w, "benchmark"].nunique()
            summ.append(row("within", rw, group=g, size=s, n_benchmarks=nb))
            if b.any():
                # the between reading over the same benchmarks that have a within value
                b &= d["benchmark"].isin(d.loc[w, "benchmark"].unique())
                rb = eq_ratio(boot, b, "benchmark")
                summ.append(row("between (same language, another benchmark)", rb, group=g, size=s,
                                n_benchmarks=d.loc[b, "benchmark"].nunique()))
                summ.append(row("within - between", diff(rw, rb), group=g, size=s, n_benchmarks=nb))
            if tw.any():
                summ.append(row("twin (same language, same items)", eq_ratio(boot, tw, "benchmark"), group=g, size=s,
                                n_benchmarks=d.loc[tw, "benchmark"].nunique()))
    return pd.DataFrame(per), pd.DataFrame(summ)


# --- 2. cross-benchmark DA-size ---------------------------------------------------------------

def cross_rows(meta, pairs, signs, target_filter: str = "unfiltered", reliable: set | None = None,
               target_scoring: str = "acc"):
    """`target_filter`: `unfiltered` (Y above chance at 1.7B), `above_chance_proxy` (Y above chance at the
    proxy as well, the cells where Y's own DA-size exists) or `above_66_either` (those cells, Y one of the
    paper's reliable tasks, `reliable`). `target_scoring`: Y's scoring (acc, bbpb, bpb). Returns the family-level
    rows and the task-level ones (`side`: `x_out` a predictor task on every other-base target, `y_in` a target
    task from every other-base predictor of one scoring, `own` a target task's own DA-size)."""
    ref = signs[TARGET_SIZE]
    ok = meta[~meta["base"].isin(ENGLISH_TEXT)]
    yt_all = ok.index[(ok["scoring"] == target_scoring) & ok.index.isin(ref.index)]
    rows, trows = [], []
    for s in PROXIES:
        xs = signs[s]
        xt_all = ok.index[ok.index.isin(xs.index)]
        for lang in sorted(set(ok.loc[yt_all, "language"])):
            xt = xt_all[ok.loc[xt_all, "language"] == lang]
            yt = yt_all[ok.loc[yt_all, "language"] == lang]
            if target_filter != "unfiltered":
                yt = yt[yt.isin(xs.index) & (yt.isin(reliable) if target_filter == "above_66_either" else True)]
            if not (len(xt) and len(yt)):
                continue
            ag, va = agree3(xs.loc[xt].to_numpy(), ref.loc[yt].to_numpy())
            same_task = xt.to_numpy()[:, None] == yt.to_numpy()[None, :]
            same_base = ok.loc[xt, "base"].to_numpy()[:, None] == ok.loc[yt, "base"].to_numpy()[None, :]
            for rel, keep in (("own", same_task), ("sibling", same_base & ~same_task), ("other", ~same_base)):
                r = reduce(ag, va, keep, ok.loc[xt, "benchmark"].to_numpy(), ok.loc[yt, "benchmark"].to_numpy(),
                           pairs["pair"], names=("x_family", "y_family"))
                rows.append(r.assign(relation=rel, language=lang, size=s))
            xn, yn = xt.to_numpy(), yt.to_numpy()
            for side, keep, ka, kb in (("x_out", ~same_base, xn, np.full(len(yn), "other")),
                                       ("y_in", ~same_base, ok.loc[xt, "scoring"].to_numpy(), yn),
                                       ("own", same_task, np.full(len(xn), target_scoring), yn)):
                r = reduce(ag, va, keep, ka, kb, pairs["pair"])
                if len(r):
                    trows.append(pd.DataFrame({"side": side, "size": s, "pair": r["pair"], "agree": r["agree"], "n": r["n"],
                                               "task": r["key_a"] if side == "x_out" else r["key_b"],
                                               "x_scoring": r["key_a"] if side != "x_out" else None}))
    tt = pd.concat(trows, ignore_index=True)
    t = pd.concat(rows, ignore_index=True)
    fam = meta.drop_duplicates("benchmark").set_index("benchmark")
    t["x_scoring"] = t["x_family"].map(fam["scoring"])
    t["y_base"] = t["y_family"].map(G.base)
    return t, tt


def cross_tables(t: pd.DataFrame):
    boot = Boot(t, clusters=("y_base", "pair"), n=N_BOOT)
    summ, by_lang, pred = [], [], []
    sizes = {s: t["size"] == s for s in PROXIES} | {"90M-1B": t["size"].notna()}
    own = t["relation"] == "own"
    readings = {"own (X = Y, rq02's DA-size)": own,
                "sibling (same items or same benchmark, another task)": t["relation"] == "sibling",
                "other benchmark, accuracy": (t["relation"] == "other") & (t["x_scoring"] == "acc"),
                "other benchmark, bBPB": (t["relation"] == "other") & (t["x_scoring"] == "bbpb"),
                "per-language BPB": (t["relation"] == "other") & (t["x_scoring"] == "bpb"),
                "own bBPB twin (bbpb_Y)": (t["relation"] == "sibling") & (t["x_family"] == "bbpb_" + t["y_family"])}
    for s, sz in sizes.items():
        r_own = eq_ratio(boot, own & sz, "y_family")
        for name, sel in readings.items():
            if not (sel & sz).any():                  # a reading the target scoring cannot have (BPB on BPB targets)
                continue
            r = eq_ratio(boot, sel & sz, "y_family")
            summ.append(row(name, r, size=s, n_targets=t.loc[sel & sz, "y_family"].nunique(),
                            n_languages=t.loc[sel & sz, "language"].nunique()))
            if name != next(iter(readings)):
                summ.append(row(f"{name} - own", diff(r, r_own), size=s))
        for c in ("acc", "bbpb", "bpb"):
            # the common set, own vs each predictor scoring
            cm = t["y_family"].isin(COMMON) & sz
            o = (t["relation"] == "other") & (t["x_scoring"] == c) & cm
            if o.any():
                summ.append(row(f"commonly used targets: other benchmark, {c}", eq_ratio(boot, o, "y_family"), size=s,
                                n_targets=t.loc[o, "y_family"].nunique()))
        cm = t["y_family"].isin(COMMON) & sz & own
        if cm.any():
            summ.append(row("commonly used targets: own", eq_ratio(boot, cm, "y_family"), size=s,
                        n_targets=t.loc[cm, "y_family"].nunique()))
    allp = t["size"].notna()
    for lang in sorted(t["language"].unique()):
        lm = (t["language"] == lang) & allp
        o, x = lm & own, lm & (t["relation"] == "other") & (t["x_scoring"] == "acc")
        if not (o.any() and x.any()):
            continue
        ro, rx = eq_ratio(boot, o, "y_family"), eq_ratio(boot, x, "y_family")
        by_lang.append({"language": lang, "n_targets": t.loc[o, "y_family"].nunique(),
                        "n_predictors": t.loc[x, "x_family"].nunique(),
                        **{f"own_{k}": v for k, v in ci(*ro).items()},
                        **{f"other_acc_{k}": v for k, v in ci(*rx).items()},
                        **{f"other_minus_own_{k}": v for k, v in ci(*diff(rx, ro)).items()}})
    # predictors: X on every other-base target, and against those targets' own DA-size on the same
    # (language, proxy, target) cells
    cell = t["language"] + "|" + t["size"] + "|" + t["y_family"]
    for x in sorted(t.loc[t["relation"] == "other", "x_family"].unique()):
        sel = (t["relation"] == "other") & (t["x_family"] == x)
        o = own & cell.isin(set(cell[sel]))
        if len(set(cell[sel])) < 2 or not o.any():                # at least two (language, proxy, target) cells
            continue
        rx, ro = eq_ratio(boot, sel, "y_family"), eq_ratio(boot, o, "y_family")
        pred.append({"x_family": x, "name": G.paper_name(x), "x_scoring": t.loc[sel, "x_scoring"].iloc[0],
                     "n_targets": t.loc[sel, "y_family"].nunique(), "n_languages": t.loc[sel, "language"].nunique(),
                     **{f"da_size_{k}": v for k, v in ci(*rx).items()},
                     **{f"targets_own_{k}": v for k, v in ci(*ro).items()},
                     **{f"minus_own_{k}": v for k, v in ci(*diff(rx, ro)).items()}})
    # the matrix's diagonal is the own DA-size alone: a family's sibling tasks (ARC-Easy -> -Challenge,
    # Belebele's scripts, a suite's subtasks) are left out of it
    t = t[~((t["relation"] == "sibling") & (t["x_family"] == t["y_family"]))]
    mat = (t.groupby(["x_family", "y_family"]).agg(agree=("agree", "sum"), n_compared=("n", "sum"),
                                                     n_languages=("language", "nunique"), n_cells=("cells", "sum"))
           .reset_index())
    mat["da_size"] = mat["agree"] / mat["n_compared"]
    return pd.DataFrame(summ), pd.DataFrame(by_lang), pd.DataFrame(pred).sort_values("da_size_est", ascending=False), mat


# --- 3. characteristics -----------------------------------------------------------------------

def characteristics(per: pd.DataFrame, cross: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    feat = features()
    acc = per[(per["scoring"] == "acc") & per["benchmark"].isin(feat.index)].set_index("benchmark")
    own = cross[cross["relation"] == "own"].groupby("y_family")[["agree", "n"]].sum()
    inc = cross[(cross["relation"] == "other") & (cross["x_scoring"] == "acc")].groupby("y_family")[["agree", "n"]].sum()
    values = {"within agreement, 1.7B": acc.loc[acc["size"] == TARGET_SIZE, "within_est"],
              "within agreement, 90M-1B": acc.loc[acc["size"] == "90M-1B", "within_est"],
              "own DA-size, 90M-1B": (own["agree"] / own["n"]).reindex(feat.index).dropna(),
              "DA-size from other benchmarks, 90M-1B": (inc["agree"] / inc["n"]).reindex(feat.index).dropna()}
    c = correlations(values, feat)
    # the language count, the one characteristic FAMILY_META does not carry
    # and the within agreement itself against each DA reading: is a consistent benchmark a better proxy?
    nl = meta[meta["scoring"] == "acc"].groupby("benchmark")["language"].nunique()
    within = values["within agreement, 1.7B"]
    rng = np.random.default_rng(0)
    extra = []
    for reading, v, x, (char, label) in [(r, v, nl, ("n_languages", "Languages")) for r, v in values.items()] + \
            [(r, values[r], within, ("within_1.7B", "Within agreement, 1.7B")) for r in list(values)[2:]]:
        v = v.dropna()
        x = x.reindex(v.index)
        v = v[x.notna()]
        x = x.dropna()
        rho = stats.spearmanr(x, v).statistic
        draws = []
        for _ in range(N_BOOT):
            k = rng.integers(0, len(v), len(v))
            draws.append(stats.spearmanr(x.iloc[k], v.iloc[k]).statistic)
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        extra.append({"reading": reading, "characteristic": char, "label": label, "kind": "continuous",
                      "statistic": "spearman_rho", "value": rho, "n_benchmarks": len(v), "n_tasks": len(v),
                      "ci_low": lo, "ci_high": hi})
    return pd.concat([c, pd.DataFrame(extra)], ignore_index=True)


# --- task level: every (benchmark, language) task, then by language, script and category -----

def script_of(task: str, lang: str) -> str:
    """The language's script (configs/languages.json); a romanized task (`..._Latn` of a non-Latin language)
    reads as its own level."""
    sc = LANGS.get(lang, {}).get("script", "unknown")
    return "Latin (romanized)" if task.endswith("_Latn") and sc != "Latin" else sc


def category_of(task: str, bench: str) -> str:
    """rq09's domain of the task (a bBPB twin its original's); per-language BPB is its own category."""
    if bench == "bpb":
        return "language modelling (BPB)"
    t, f = (task[len("bbpb_"):], bench[len("bbpb_"):]) if bench.startswith("bbpb_") else (task, bench)
    return task_domain(t, f) or "unknown"


def task_long(a: pd.DataFrame, tts: dict, meta: pd.DataFrame) -> pd.DataFrame:
    """One row per (reading, size group, task, design pair) with its agreeing and compared pairs.
    within / between: Q1 (between against the tasks of the anchor's scoring, BPB's against accuracy);
    own DA-size, predicts other accuracy benchmarks (the task as X, accuracy targets), predicted by other
    <scoring> (the task as Y, from every other-base predictor of that scoring): Q2, 90M-1B pooled."""
    grp = {s: g for g, ss in SIZE_GROUPS.items() for s in ss}
    q1 = a[(a["relation"] == "within") | ((a["relation"] == "between")
            & (a["partner_scoring"] == a["scoring"].replace({"bpb": "acc"})))]
    parts = [q1.assign(reading=q1["relation"], size=q1["size"].map(grp))]
    for ts, tt in tts.items():
        r = np.select([tt["side"] == "own", tt["side"] == "x_out"],
                      ["own DA-size", "predicts other accuracy benchmarks"],
                      "predicted by other " + tt["x_scoring"].fillna("").map(lambda x: SCORINGS.get(x, x)))
        keep = tt["side"] != "x_out" if ts != "acc" else slice(None)
        parts.append(tt.assign(reading=r, size="90M-1B")[keep])
    d = pd.concat([p_[["reading", "size", "task", "pair", "agree", "n"]] for p_ in parts], ignore_index=True)
    d = d.dropna(subset=["size"]).groupby(["reading", "size", "task", "pair"], observed=True)[["agree", "n"]].sum().reset_index()
    m = meta.loc[d["task"].unique()]
    info = pd.DataFrame({"benchmark": m["benchmark"], "base": m["base"], "language": m["language"], "scoring": m["scoring"],
                         "script": [script_of(t, l) for t, l in zip(m.index, m["language"])],
                         "category": [category_of(t, b) for t, b in zip(m.index, m["benchmark"])]})
    return d.join(info, on="task")


def pair_ci(d: pd.DataFrame, keys: list) -> pd.DataFrame:
    """Per `keys` level: sum(agree) / sum(n) and its 95 % interval over N_BOOT multinomial draws of the design
    pairs (the one cluster a single task has)."""
    a = d.pivot_table(index=keys, columns="pair", values="agree", aggfunc="sum", fill_value=0)
    n = d.pivot_table(index=keys, columns="pair", values="n", aggfunc="sum", fill_value=0).reindex_like(a)
    k = a.shape[1]
    rng = np.random.default_rng(0)
    w = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(N_BOOT)]).T.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = (a.to_numpy(float) @ w) / (n.to_numpy(float) @ w)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=1)
    return pd.DataFrame({"est": a.sum(1) / n.sum(1), "lo": lo, "hi": hi, "n_compared": n.sum(1)}, index=a.index).reset_index()


def task_table(d: pd.DataFrame) -> pd.DataFrame:
    t = pair_ci(d, ["reading", "size", "task"])
    info = d.drop_duplicates("task").set_index("task")[["benchmark", "language", "script", "category", "scoring"]]
    return t.join(info, on="task")


def group_table(d: pd.DataFrame) -> pd.DataFrame:
    """By language, script and category (and every task pooled), per scoring, reading and size group: the
    pooled agreement with each benchmark weighted equally, 95 % two-way bootstrap over benchmark bases and
    design pairs."""
    rows = []
    for g in ("all", "language", "script", "category"):
        x = d.assign(all="all tasks")
        x = x.groupby([g, "scoring", "reading", "size", "benchmark", "base", "pair"], observed=True)[["agree", "n"]].sum().reset_index()
        boot = Boot(x, clusters=("base", "pair"), n=N_BOOT)
        for key, ix in x.groupby([g, "scoring", "reading", "size"], observed=True).indices.items():
            sel = np.zeros(len(x), bool)
            sel[ix] = True
            rows.append(row(key[2], eq_ratio(boot, sel, "benchmark"), grouping=g, level=key[0], scoring=key[1],
                            size=key[3], n_benchmarks=x.loc[sel, "benchmark"].nunique()))
        n = d.assign(all="all tasks").groupby([g, "scoring", "reading", "size"], observed=True)["task"].nunique()
        rows[-len(n):] = [r | {"n_tasks": int(n.get((r["level"], r["scoring"], r["reading"], r["size"]), 0))}
                          for r in rows[-len(n):]]
    return pd.DataFrame(rows)


# --- figures ----------------------------------------------------------------------------------

def _finish(fig, path: Path, title: str, note: str, paper: bool) -> None:
    """The analysis figure with its title and the note under it (rule 12), or the bare `_paper` twin
    (rule 18) through `style.save_paper`."""
    if paper:
        fig.tight_layout()
        S.save_paper(fig, path.with_name(path.stem + "_paper"))
    else:
        top = G._header(fig, title, note)
        fig.tight_layout(rect=(0, 0, 1, top))
        S.save(fig, path)


def heatmap(t: pd.DataFrame, path: Path, *, title: str, note: str, paper: bool = False, width: float = 1.25) -> None:
    """A table drawn as a heatmap: `t` has `row`, `col`, `est`, `lo`, `hi` and `centre` (0.5 for an agreement,
    0 for a difference); colour = est - centre, text = est [lo, hi], an asterisk where the interval excludes the
    centre. White: no value."""
    t = t.reset_index(drop=True)
    rows = list(dict.fromkeys(t["row"]))
    cols = list(dict.fromkeys(t.sort_values("col_order", kind="stable")["col"])) if "col_order" in t else list(dict.fromkeys(t["col"]))
    g = t.set_index(["row", "col"])
    v = np.full((len(rows), len(cols)), np.nan)
    fig, ax = plt.subplots(figsize=(2.4 + width * len(cols), 1.4 + 0.5 * len(rows) + (0 if paper else 1.3)))
    for (r, c), x in g.iterrows():
        v[rows.index(r), cols.index(c)] = x["est"] - x["centre"]
    im = ax.imshow(np.ma.masked_invalid(v), cmap=DIV, vmin=-0.2, vmax=0.2, aspect="auto")
    for (r, c), x in g.iterrows():
        if np.isfinite(x["est"]):
            star = "*" if (x["lo"] > x["centre"] or x["hi"] < x["centre"]) else ""
            ax.text(cols.index(c), rows.index(r), f"{x['est']:.2f}{star}\n[{x['lo']:.2f}, {x['hi']:.2f}]",
                    ha="center", va="center", fontsize=6, color="white" if abs(x["est"] - x["centre"]) > 0.13 else S.INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=30, ha="right", fontsize=7)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=7)
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Value minus chance (0.5) or minus 0")
    t.to_csv(path.with_name(path.stem + ("_paper" if paper else "") + ".csv"), index=False)
    _finish(fig, path, title, note, paper)


def fig_within(per: pd.DataFrame, path: Path, paper: bool = False) -> None:
    p = per[(per["scoring"] == "acc") & per["size"].isin([TARGET_SIZE, "90M-1B"])]
    ref = p[(p["size"] == TARGET_SIZE) & (p["n_languages"] >= 3)].dropna(subset=["between_est"])
    order = ref.sort_values("within_est")["benchmark"].tolist()
    p = p[p["benchmark"].isin(order)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.24 * len(order) + 1.9), sharey=True)
    for ax, s in zip(axes, [TARGET_SIZE, "90M-1B"]):
        q = p[p["size"] == s].set_index("benchmark").reindex(order)
        yy = np.arange(len(order))
        for col, colour, mk, lab in (("within", S.SERIES[0], "o", "Within benchmark (two languages)"),
                                     ("between", S.SERIES[1], "s", "Between benchmarks (one language)")):
            ax.errorbar(q[f"{col}_est"], yy + (0.15 if col == "between" else -0.15),
                        xerr=[q[f"{col}_est"] - q[f"{col}_lo"], q[f"{col}_hi"] - q[f"{col}_est"]],
                        fmt=mk, ms=3.5, color=colour, elinewidth=0.8, label=lab)
        ax.axvline(0.5, color=S.MUTED, lw=0.6, ls=":")
        ax.set_yticks(yy)
        ax.set_yticklabels([f"{G.paper_name(b)} ({int(q.loc[b, 'n_languages'])})" for b in order], fontsize=6.5)
        ax.set_xlabel("Agreement on the mono-axis design pairs")
        ax.set_title("At the 1.7B reference" if s == TARGET_SIZE else "At the proxies 90M-1B, pooled", fontsize=8.5)
        S.clean(ax)
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    note = ("Accuracy benchmarks with tasks above chance at 1.7B in at least three trained languages (count in brackets). Within: the share of "
            "design pairs two language versions of the benchmark order alike. Between: the same tasks against the other "
            "benchmarks of their language. Seed 1904, mono-axis pairs, gated at the size read, >= 3 pairs per task pair; "
            "95 % bootstrap over design pairs.")
    p.to_csv(path.with_name(path.stem + ("_paper" if paper else "") + ".csv"), index=False)
    _finish(fig, path, "Do the language versions of a benchmark rank the configurations alike?", note, paper)


def fig_common(cross: pd.DataFrame, path: Path, paper: bool = False) -> None:
    rows = COMMON + ["bpb"] + [f"bbpb_{c}" for c in COMMON]
    t = cross[cross["x_family"].isin(rows) & cross["y_family"].isin(COMMON)
              & ~((cross["relation"] == "sibling") & (cross["x_family"] == cross["y_family"]))]
    g = t.groupby(["x_family", "y_family"]).agg(agree=("agree", "sum"), n=("n", "sum"), n_languages=("language", "nunique"))
    g["da_size"] = g["agree"] / g["n"]
    m = g["da_size"].unstack().reindex(index=rows, columns=COMMON)
    nl = g["n_languages"].unstack().reindex(index=rows, columns=COMMON)
    fig, ax = plt.subplots(figsize=(7.2, 7.4))
    im = ax.imshow(np.ma.masked_invalid(m.to_numpy(float)), cmap=DIV, vmin=0.3, vmax=0.7, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}\n{int(nl.iat[i, j])}", ha="center", va="center", fontsize=5.6,
                        color="white" if abs(v - 0.5) > 0.14 else S.INK)
        if rows[i] in COMMON:
            ax.add_patch(plt.Rectangle((COMMON.index(rows[i]) - 0.5, i - 0.5), 1, 1, fill=False, ec=S.INK, lw=1.2))
    ax.set_xticks(range(len(COMMON)))
    ax.set_xticklabels([G.paper_name(c) for c in COMMON], rotation=40, ha="right", fontsize=7)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(["Per-language BPB" if r == "bpb" else G.paper_name(r) for r in rows], fontsize=7)
    ax.set_xlabel("Target Y, its accuracy ranking at 1.7B")
    ax.set_ylabel("Predictor X, its ranking at the proxies 90M-1B")
    fig.colorbar(im, ax=ax, shrink=0.6, label="DA-size, X at a proxy against Y at 1.7B")
    note = ("Each cell pools the (language, proxy, design pair) comparisons of X and Y in one language; number = languages. "
            "Boxed: X = Y on the same task, the paper's DA-size (a family's sibling tasks left out). Seed 1904, mono-axis pairs, X gated at the proxy and Y at 1.7B, >= 3 pairs "
            "per task pair. White: no language with both above chance.")
    m.join(nl, rsuffix="_n_languages").rename_axis("x_family").to_csv(path.with_name(path.stem + ("_paper" if paper else "") + ".csv"))
    _finish(fig, path, "Does a commonly used benchmark at small scale predict another at 1.7B?", note, paper)


def fig_predictors(pred: pd.DataFrame, path: Path) -> None:
    p = pred[pred["n_targets"] >= 15].sort_values("minus_own_est")
    fig, ax = plt.subplots(figsize=(6.4, 0.2 * len(p) + 1.8))
    yy = np.arange(len(p))
    colours = {"acc": S.SERIES[0], "bbpb": S.SERIES[1], "bpb": S.SERIES[2]}
    for sc, lab in (("acc", "accuracy"), ("bbpb", "bBPB"), ("bpb", "per-language BPB")):
        q = p["x_scoring"] == sc
        ax.errorbar(p.loc[q, "minus_own_est"], yy[q.to_numpy()],
                    xerr=[p.loc[q, "minus_own_est"] - p.loc[q, "minus_own_lo"], p.loc[q, "minus_own_hi"] - p.loc[q, "minus_own_est"]],
                    fmt="o", ms=3, color=colours[sc], elinewidth=0.7, label=lab)
    ax.axvline(0, color=S.MUTED, lw=0.6, ls=":")
    ax.set_yticks(yy)
    ax.set_yticklabels([("per-language BPB" if x == "bpb" else n) + f" ({k})" for x, n, k in
                        zip(p["x_family"], p["name"], p["n_targets"])], fontsize=6)
    ax.set_xlabel("DA-size of X on other benchmarks minus their own DA-size")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    S.clean(ax)
    note = ("Per predictor X (targets in brackets, at least 15): DA-size of X at the proxies 90M–1B on every other "
            "accuracy benchmark Y of the same language at 1.7B, minus Y's own DA-size on the same (language, proxy, Y) "
            "cells, each target weighted equally. Seed 1904, mono-axis pairs, gated, >= 3 pairs; 95 % bootstrap over target "
            "benchmarks and design pairs.")
    top = G._header(fig, "Which benchmarks predict others better than the others predict themselves?", note)
    fig.tight_layout(rect=(0, 0, 1, top))
    p.to_csv(path.with_suffix(".csv"), index=False)
    S.save(fig, path)


def table_heatmaps(summ: pd.DataFrame, fs: pd.DataFrame, fp: pd.DataFrame) -> None:
    """The two proposed paper tables as heatmaps (analysis version and `_paper` twin)."""
    groups = {"acc": "every accuracy benchmark", "bbpb": "bBPB", "bpb": "per-language BPB"}
    q1 = {"within": ("Within benchmark", 0.5), "between (same language, another benchmark)": ("Between benchmarks", 0.5),
          "twin (same language, same items)": ("Twins, same items", 0.5), "within - between": ("Within minus between", 0.0)}
    h1 = [{"row": q1[r.reading][0], "col": f"{SCORINGS[sc]}, {r['size']}", "est": r.est, "lo": r.lo, "hi": r.hi,
           "centre": q1[r.reading][1]}
          for sc, g in groups.items() for size in (TARGET_SIZE, "90M-1B")
          for _, r in summ[(summ["group"] == g) & (summ["size"] == size)].iterrows() if r.reading in q1]
    h1 = pd.DataFrame(h1)
    h1["col_order"] = pd.factorize(h1["col"])[0]
    h1["row"] = pd.Categorical(h1["row"], [v[0] for v in q1.values()])
    h1 = h1.sort_values("row", kind="stable").astype({"row": str})
    note1 = ("Agreement of two tasks = share of mono-axis design pairs they order alike. Within: one benchmark, two languages. "
             "Between: one language, two benchmarks (no twin). Twins: one language, the same items in another format or scoring. "
             "Each benchmark weighted equally; 95 % bootstrap over benchmarks and design pairs; * the interval excludes 0.5 "
             "(agreements) or 0 (differences). Seed 1904, gated at the size read.")
    for paper in (False, True):
        heatmap(h1, OUT / f"review3_agreement_by_scoring_heatmap{SFX}.png", paper=paper,
                title="Within- and between-benchmark agreement, by scoring", note=note1)
    q2 = {"own (X = Y, rq02's DA-size)": "Own DA-size", "other benchmark, accuracy": "Other benchmark, accuracy",
          "other benchmark, bBPB": "Other benchmark, bBPB", "per-language BPB": "Per-language BPB"}
    cols = {("acc", "unfiltered"): "Accuracy targets", ("acc", "above_chance_proxy"): "Accuracy, above chance at both",
            ("acc", "above_66_either"): "Accuracy, above_66_either", ("bbpb", "unfiltered"): "bBPB targets",
            ("bpb", "unfiltered"): "Per-language BPB targets"}
    h2 = []
    for (ts, tf), col in cols.items():
        s_ = fs[(fs["target_scoring"] == ts) & (fs["target_filter"] == tf) & (fs["size"] == "90M-1B")].set_index("reading")
        p_ = fp[(fp["target_scoring"] == ts) & (fp["target_filter"] == tf)].set_index("x_family")
        for r, lab in q2.items():
            for rr, ll, c in ((r, lab, 0.5), (f"{r} - own", f"{lab} minus own", 0.0)):
                if rr in s_.index:
                    h2.append({"row": ll, "col": col, "est": s_.at[rr, "est"], "lo": s_.at[rr, "lo"], "hi": s_.at[rr, "hi"], "centre": c})
        for x, lab in (("hellaswag", "HellaSwag accuracy"), ("bbpb_hellaswag", "HellaSwag bBPB")):
            if x in p_.index:
                h2.append({"row": lab, "col": col, "est": p_.at[x, "da_size_est"], "lo": p_.at[x, "da_size_lo"],
                           "hi": p_.at[x, "da_size_hi"], "centre": 0.5})
                h2.append({"row": f"{lab} minus own", "col": col, "est": p_.at[x, "minus_own_est"],
                           "lo": p_.at[x, "minus_own_lo"], "hi": p_.at[x, "minus_own_hi"], "centre": 0.0})
    order = [*q2.values(), "HellaSwag accuracy", "HellaSwag bBPB"]
    order += [f"{o} minus own" for o in order[1:]]
    h2 = pd.DataFrame(h2)
    h2["col_order"] = pd.factorize(h2["col"])[0]
    h2["row"] = pd.Categorical(h2["row"], order)
    h2 = h2.sort_values("row", kind="stable").astype({"row": str})
    note2 = ("DA-size of a predictor X at the proxies 90M-1B (pooled) against a target Y of the same language at 1.7B, mono-axis "
             "pairs, each target benchmark weighted equally; minus own: against Y's own DA-size on the same cells (rows "
             "Own and Other: all cells). Columns: the target's scoring, then accuracy targets above chance at the proxy and "
             "1.7B, and the paper's above_66_either targets (selected on their own DA, which favours own). 95 % bootstrap "
             "over target benchmarks and design pairs; * excludes 0.5 or 0.")
    for paper in (False, True):
        heatmap(h2, OUT / f"review3_cross_benchmark_da_size_by_target_heatmap{SFX}.png", paper=paper,
                title="Which predictor at a proxy reproduces the 1.7B ranking?", note=note2)


def group_heatmaps(gt: pd.DataFrame) -> None:
    """By script and by category: within agreement at 1.7B and own DA-size over the proxies, per scoring."""
    reads = [("within", TARGET_SIZE, "within, 1.7B"), ("own DA-size", "90M-1B", "own DA-size, 90M-1B"),
             ("predicted by other Per-language BPB", "90M-1B", "from per-language BPB, 90M-1B")]
    for g in ("script", "category"):
        rows = []
        for r, size, lab in reads:
            for sc, scn in SCORINGS.items():
                x = gt[(gt["grouping"] == g) & (gt["reading"] == r) & (gt["size"] == size) & (gt["scoring"] == sc)]
                rows += [{"row": v.level, "col": f"{scn}, {lab}", "est": v.est, "lo": v.lo, "hi": v.hi, "centre": 0.5,
                          "n_benchmarks": v.n_benchmarks} for v in x.itertuples()]
        if rows:
            h = pd.DataFrame(rows)
            h["col_order"] = pd.factorize(h["col"])[0]
            nb = h.groupby("row")["n_benchmarks"].max()
            h["row"] = h["row"] + " (" + h["row"].map(nb).astype(str) + ")"
            h["_r"] = h["row"]
            heatmap(h.sort_values("_r", kind="stable").drop(columns="_r"), OUT / f"review3_group_agreement_da_all_by_{g}{SFX}.png", width=1.0,
                    title=f"Agreement and DA-size by {g}, per scoring",
                    note=(f"Tasks grouped by {g} (benchmarks in brackets, the most in any column). Within: agreement with the "
                          "benchmark's other languages at 1.7B. Own DA-size and DA-size from per-language BPB: accuracy, bBPB or "
                          "BPB targets at 1.7B, proxies 90M-1B pooled. Each benchmark weighted equally; 95 % bootstrap over "
                          "benchmarks and design pairs; * excludes 0.5. Seed 1904, mono-axis pairs, gated."))


def main(finals: Path) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta, pairs, signs = load(finals)
    print(f"{len(pairs)} mono-axis pairs; tasks per size: " + ", ".join(f"{s} {len(v)}" for s, v in signs.items()))
    a = agreement_rows(meta, pairs, signs)
    per, summ = agreement_tables(a, meta, signs)
    per.to_csv(OUT / f"review3_within_benchmark_agreement{SFX}.csv", index=False)
    summ.to_csv(OUT / f"review3_agreement_summary{SFX}.csv", index=False)
    for paper in (False, True):
        fig_within(per, OUT / f"review3_within_vs_between_agreement{SFX}.png", paper)
    # Q2 on accuracy, bBPB and per-language BPB targets, then the accuracy targets under the two filters
    # (CLAUDE.md #17: above_66_either selects targets on their own DA, which lifts own and not the cross readings)
    rel = set(load_reliable(DECISION_ACCURACY / "pretraining" / "predictivity", "above_66_either", axes="mono-axis")["task"])
    fs, fp, tts = [], [], {}
    for ts in SCORINGS:
        c_, tts[ts] = cross_rows(meta, pairs, signs, target_scoring=ts)
        cs_, cl_, cp_, cm_ = cross_tables(c_)
        fs.append(cs_.assign(target_scoring=ts, target_filter="unfiltered"))
        fp.append(cp_.assign(target_scoring=ts, target_filter="unfiltered"))
        if ts == "acc":
            c, cs, cl, cp, cm = c_, cs_, cl_, cp_, cm_
    for tf in ("above_chance_proxy", "above_66_either"):
        s_, _, p_, _ = cross_tables(cross_rows(meta, pairs, signs, tf, rel)[0])
        fs.append(s_.assign(target_scoring="acc", target_filter=tf))
        fp.append(p_.assign(target_scoring="acc", target_filter=tf))
    fs, fp = pd.concat(fs), pd.concat(fp)
    cs.to_csv(OUT / f"review3_cross_benchmark_da_size_summary{SFX}.csv", index=False)
    cl.to_csv(OUT / f"review3_cross_benchmark_da_size_by_language{SFX}.csv", index=False)
    cp.to_csv(OUT / f"review3_cross_benchmark_da_size_predictors{SFX}.csv", index=False)
    cm.to_csv(OUT / f"review3_cross_benchmark_da_size_matrix{SFX}.csv", index=False)
    fs[fs["target_filter"] != "unfiltered"].pipe(lambda x: pd.concat([fs[(fs["target_filter"] == "unfiltered") & (fs["target_scoring"] == "acc")], x])) \
        .to_csv(OUT / f"review3_cross_benchmark_da_size_summary_by_target_filter{SFX}.csv", index=False)
    fp[fp["target_filter"] != "unfiltered"].pipe(lambda x: pd.concat([fp[(fp["target_filter"] == "unfiltered") & (fp["target_scoring"] == "acc")], x])) \
        .to_csv(OUT / f"review3_cross_benchmark_da_size_predictors_by_target_filter{SFX}.csv", index=False)
    fs[fs["target_filter"] == "unfiltered"].to_csv(OUT / f"review3_cross_benchmark_da_size_summary_by_target_scoring{SFX}.csv", index=False)
    fp[fp["target_filter"] == "unfiltered"].to_csv(OUT / f"review3_cross_benchmark_da_size_predictors_by_target_scoring{SFX}.csv", index=False)
    for paper in (False, True):
        fig_common(c, OUT / f"review3_cross_benchmark_da_size_common{SFX}.png", paper)
    fig_predictors(cp, OUT / f"review3_predictor_da_size{SFX}.png")
    table_heatmaps(summ, fs, fp)
    # the task level, and by language, script and category
    d = task_long(a, tts, meta)
    task_table(d).to_csv(OUT / f"review3_task_agreement_da_all{SFX}.csv", index=False)
    gt = group_table(d)
    gt.to_csv(OUT / f"review3_group_agreement_da_all{SFX}.csv", index=False)
    group_heatmaps(gt)
    ch = characteristics(per, c, meta)
    ch.to_csv(OUT / f"review3_characteristics_agreement{SFX}.csv", index=False)
    for _, r in summ[summ["size"].isin([TARGET_SIZE, "90M-1B"])].iterrows():
        print(f"[1] {r['group']:28s} {r['size']:7s} {r['reading']:45s} {fmt(r)}")
    for _, r in fs[fs["size"] == "90M-1B"].iterrows():
        print(f"[2] {r['target_scoring']:4s} {r['target_filter']:18s} {r['reading']:60s} {fmt(r)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--finals", type=Path, required=True)
    main(p.parse_args().finals)
