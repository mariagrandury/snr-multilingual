"""ARR review checks on the surrogates of Figure 4 (the rq3 surrogates heatmap)
and Figure 19 (the overall top variants), on the tables those figures read.

  W4(f)  per-benchmark Spearman rho of early-checkpoint agreement and of the
         relative-std SNR with DA-size, one point per task (language) = its
         mean over the proxies 90M-1B, and per proxy; 95 % cluster bootstrap.
  W3     (i) split-half selection of the SNR definition: Figure 19's criterion
         (mean over languages of the per-language Pearson r of log10 SNR with
         DA-size, `snr_definition_postprocess._table`) chosen on a random half
         of the languages, read on the other half.
         (ii) Figure 4 by scoring: n, mean DA and median SNR per scoring, rho per
         scoring and pooled, and the within-scoring rho (ranks taken inside each
         scoring), each with a 95 % cluster bootstrap.
  W7.3   the relative-std SNR with three checkpoint noises: the residual SD
         around a line through 80-100 % (the paper's, rule 4), the raw SD over
         80-100 % (`ckpt_noise_raw`), and the raw SD over 95 % and 100 % only
         (recomputed from the ladder frame with rq03's `per_model_inputs`).

Population and DA are exactly analyze.py's: the benchmark tasks (accuracy and
bBPB twins) above chance at the proxy and at 1.7B with an SNR at the proxy,
multi-axis pairs. A bootstrap resamples (benchmark, language) clusters
(`grids.base`: a task with its rf_ and bbpb_ twins), so twins move together.

    auto_surrogates.png/.csv  rho per proxy: by scoring (left), by checkpoint noise (middle), and the
                              held-out r of the split-half selection (right)

    python analysis/rq04_surrogates/auto_surrogates.py [--cache <frame.pkl>] [--no-window]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[3])]

from analysis import grids as G  # noqa: E402
from analysis import style as S  # noqa: E402
from analysis.paths import NOISE_AND_SNR, SURROGATES  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import load_mask  # noqa: E402
from analysis.rq02_decision_accuracy.compute_da import _frac_label  # noqa: E402
from analysis.rq03_noise_and_snr.run_apertus_snr_variants import per_model_inputs  # noqa: E402
from analysis.rq04_surrogates import snr_definition_postprocess as P  # noqa: E402
from analysis.utils import (BBPB, CKPT_DA_EARLY_FRACS, FRAC_TOL, SMALL_SIZES, TARGET_SIZE, assign_language,  # noqa: E402
                            benchmark_family, ladder_frame, languages_only, passes_gate)
from snr.snr_variants import rel_std_snr  # noqa: E402

POOL = "predictivity"
EARLY = "early-checkpoint agreement"
SNR = "SNR, relative std"


def long_frame(v: pd.DataFrame, mask) -> pd.DataFrame:
    """One row per (task, proxy) of Figure 4's benchmark population."""
    rows = []
    for s in SMALL_SIZES:
        ok = (v[f"snr_rel_std_{s}"].notna() & ~v["task"].str.startswith("bpb_")
              & passes_gate(mask, v["task"], s, TARGET_SIZE).to_numpy() & v[f"decision_acc_size_{s}"].notna())
        g = v[ok]
        rows.append(pd.DataFrame({
            "task": g["task"], "proxy": s, "da": g[f"decision_acc_size_{s}"],
            EARLY: g[f"decision_acc_ckpt_{_frac_label(CKPT_DA_EARLY_FRACS[0])}_{s}"],
            SNR: g[f"snr_rel_std_{s}"],
            "SNR, raw-SD noise": g[f"snr_rel_std_{s}"] * g[f"ckpt_noise_detrended_{s}"] / g[f"ckpt_noise_raw_{s}"]}))
    d = pd.concat(rows, ignore_index=True)
    d["scoring"] = np.where(d["task"].str.startswith(BBPB), "bBPB", "accuracy")
    d["benchmark"] = d["task"].map(lambda t: G.base(benchmark_family(t)))
    d["cluster"] = d["task"].map(G.base)
    return d


def boot_rho(x, y, cluster, n_boot, within=None) -> tuple[float, float, float, int, int]:
    """Spearman rho and its 95 % percentile cluster-bootstrap interval. `within`:
    a group label; ranks are then taken inside each group (the within-group rho).
    Returns rho, lo, hi, n points, n clusters."""
    rng = np.random.default_rng(0)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, cluster = np.asarray(x)[ok], np.asarray(y)[ok], np.asarray(cluster)[ok]
    w = None if within is None else np.asarray(within)[ok]

    def rho(i):
        if w is None:
            return spearmanr(x[i], y[i]).statistic
        rx, ry = np.empty(len(i)), np.empty(len(i))
        for gv in np.unique(w[i]):
            j = w[i] == gv
            rx[j], ry[j] = rankdata(x[i][j]) / j.sum(), rankdata(y[i][j]) / j.sum()
        return np.corrcoef(rx, ry)[0, 1]

    idx = pd.Series(np.arange(len(x))).groupby(cluster).apply(np.asarray).to_list()
    bs = [rho(np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])) for _ in range(n_boot)]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return rho(np.arange(len(x))), lo, hi, len(x), len(idx)


def per_benchmark(d: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """W4(f): per (benchmark, scoring), pooled (task mean over proxies) and per proxy."""
    rows = []
    m = d.groupby(["benchmark", "scoring", "cluster", "task"])[["da", EARLY, SNR]].mean().reset_index()
    for (b, sc), g in m.groupby(["benchmark", "scoring"]):
        if len(g) < 8:
            continue
        for stat in (EARLY, SNR):
            r, lo, hi, n, nc = boot_rho(g[stat], g["da"], g["cluster"], n_boot)
            rows.append({"benchmark": b, "scoring": sc, "proxy": "pooled", "statistic": stat, "rho": r, "lo": lo, "hi": hi,
                         "n": n, "n_clusters": nc})
        for s, gs in d[(d["benchmark"] == b) & (d["scoring"] == sc)].groupby("proxy"):
            for stat in (EARLY, SNR):
                if gs[stat].notna().sum() >= 8:
                    r, lo, hi, n, nc = boot_rho(gs[stat], gs["da"], gs["cluster"], n_boot)
                    rows.append({"benchmark": b, "scoring": sc, "proxy": s, "statistic": stat, "rho": r, "lo": lo, "hi": hi,
                                 "n": n, "n_clusters": nc})
    return pd.DataFrame(rows)


def by_scoring(d: pd.DataFrame, n_boot: int, stats=(EARLY, SNR)) -> pd.DataFrame:
    """W3 Simpson check and W7.3: per proxy, rho per scoring, pooled and within-scoring."""
    rows = []
    for s in SMALL_SIZES:
        g = d[d["proxy"] == s]
        for stat in stats:
            for sc, gg in [("pooled", g), ("within scoring", g)] + list(g.groupby("scoring")):
                r, lo, hi, n, nc = boot_rho(gg[stat], gg["da"], gg["cluster"], n_boot,
                                        within=gg["scoring"] if sc == "within scoring" else None)
                rows.append({"proxy": s, "statistic": stat, "scoring": sc, "rho": r, "lo": lo, "hi": hi, "n": n, "n_clusters": nc,
                             "mean_da": gg["da"].mean(), "median_stat": gg[stat].median()})
    return pd.DataFrame(rows)


def split_half(df: pd.DataFrame, n_splits: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """W3: select Figure 19's best definition (DA-size) on half the languages, read it on the rest."""
    t = P._table(df, "size").dropna(axis=1, how="all")          # variant x language Pearson r
    langs = t.columns.to_numpy()
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(n_splits):
        a = rng.permutation(langs)[:len(langs) // 2]
        ma, mb = t[a].mean(axis=1), t.drop(columns=a).mean(axis=1)
        sel = ma.idxmax()
        rows.append({"selected": sel, "r_selection_half": ma[sel], "r_heldout": mb[sel], "best_heldout": mb.idxmax(),
                     "r_best_heldout": mb.max(), "r_rel_std_heldout": mb["rel_std"],
                     "rank_heldout_of_selected": int((mb > mb[sel]).sum()) + 1})
    return pd.DataFrame(rows), t.mean(axis=1).sort_values(ascending=False).rename("mean_r_all_languages").to_frame()


def window_snr(d: pd.DataFrame, cache: Path | None) -> pd.Series:
    """The relative-std SNR with the raw SD over the 95 % and 100 % checkpoints only.
    `cache`: a pickled ladder frame of POOL, whole or its late rows, read if present; else the late rows are
    written there (loading the frame takes minutes)."""
    df = pd.read_pickle(cache) if cache and cache.is_file() else ladder_frame(POOL)
    df = df[df["size"].isin(SMALL_SIZES) & (df["frac"] >= 0.95 - FRAC_TOL)]
    if cache and not cache.is_file():
        df.to_pickle(cache)
    df = df[df["task"].isin(set(d["task"]))].assign(bucket=lambda x: x["size"])
    out, nmod = {}, {}
    for (task, s), g in df.groupby(["task", "size"]):
        inp = per_model_inputs(g, task, s, detrend=False)
        if inp is not None:
            out[(task, s)], nmod[(task, s)] = rel_std_snr(*inp)[2], len(inp[0])
    return pd.Series(out, name="SNR, raw SD at 95-100 %"), pd.Series(nmod, name="n_models_95_100")


def plot(bs: pd.DataFrame, sp: pd.DataFrame, out: Path) -> None:
    """auto_surrogates.png: the SNR's rho per proxy with its 95 % band, by scoring and by noise; the split-half r."""
    mpl.rcParams.update(S.RC)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    x = np.arange(len(SMALL_SIZES))
    panels = [(ax[0], bs[bs["statistic"] == SNR], "scoring", ["pooled", "within scoring", "accuracy", "bBPB"]),
              (ax[1], bs[bs["scoring"] == "pooled"], "statistic", [s for s in bs["statistic"].unique() if s != EARLY])]
    for a, g, col, levels in panels:
        for k, lv in enumerate(levels):
            gg = g[g[col] == lv].set_index("proxy").reindex(SMALL_SIZES)
            off = (k - (len(levels) - 1) / 2) * .12
            a.errorbar(x + off, gg["rho"], yerr=[gg["rho"] - gg["lo"], gg["hi"] - gg["rho"]], fmt="o", ms=4,
                       capsize=2, color=(S.SERIES + [S.MUTED])[k % 4], label=lv)
        a.set_xticks(x); a.set_xticklabels(SMALL_SIZES); a.set_xlabel("Proxy model size")
        a.set_ylabel("Spearman ρ with DA-size"); a.axhline(0, color=S.MUTED, lw=.6); a.legend(frameon=False, fontsize=7)
        S.clean(a)
    ax[0].set_title("Relative-std SNR by scoring", loc="left"); ax[1].set_title("Benchmarks pooled, by checkpoint noise", loc="left")
    ax[2].hist(sp["r_heldout"], bins=30, color=S.SERIES[0])
    ax[2].axvline(sp["r_selection_half"].mean(), color=S.SERIES[1], lw=1, label="selection half (mean)")
    ax[2].set_xlabel("Held-out mean per-language r of the selected SNR"); ax[2].set_ylabel("Splits")
    ax[2].set_title("Split-half selection of the SNR definition", loc="left"); ax[2].legend(frameon=False, fontsize=7); S.clean(ax[2])
    fig.tight_layout()
    bs.to_csv(out / "auto_surrogates.csv", index=False)
    S.save_figure(fig, out, "auto_surrogates")


def main(out: Path, n_boot: int, n_splits: int, window: bool, cache: Path | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(NOISE_AND_SNR / "pretraining" / POOL / "snr_variants_per_task.csv", index_col="task")
    v = languages_only(df.rename_axis("task").reset_index().assign(language=lambda x: x["task"].map(assign_language)))
    d = long_frame(v, load_mask(POOL))

    pb = per_benchmark(d, n_boot)
    pb.to_csv(out / "auto_per_benchmark.csv", index=False)
    print(pb[pb["proxy"] == "pooled"].sort_values(["statistic", "rho"], ascending=False).round(2).to_string(index=False))

    sp, ranking = split_half(df, n_splits)
    sp.to_csv(out / "auto_split_half.csv", index=False); ranking.to_csv(out / "auto_split_half_full_ranking.csv")
    print(sp["selected"].value_counts(normalize=True).round(3).to_string())
    print(sp[["r_selection_half", "r_heldout", "r_best_heldout", "r_rel_std_heldout"]].describe(percentiles=[.025, .5, .975]).round(3).to_string())

    stats = [EARLY, SNR, "SNR, raw-SD noise"]
    if window:
        w, nm = window_snr(d, cache)
        key = pd.MultiIndex.from_arrays([d["task"], d["proxy"]])
        d[w.name], d[nm.name] = w.reindex(key).to_numpy(), nm.reindex(key).to_numpy()
        stats.append(w.name)
        print(f"95-100 % noise: a value on {d[w.name].notna().mean():.1%} of rows; models per (task, proxy) "
              f"{d[nm.name].describe().round(1).to_dict()}")
    d.to_csv(out / "auto_per_task.csv", index=False)
    bs = by_scoring(d, n_boot, stats)
    bs.to_csv(out / "auto_by_scoring.csv", index=False)
    print(bs.round(3).to_string(index=False))
    plot(bs, sp, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=SURROGATES / "pretraining" / POOL / "auto")
    p.add_argument("--cache", type=Path, help="pickle of the ladder frame (or its late rows), read if present, else written")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--splits", type=int, default=1000)
    p.add_argument("--no-window", action="store_true", help="skip the 95-100 %% noise (loads the ladder frame)")
    a = p.parse_args()
    main(a.out, a.n_boot, a.splits, not a.no_window, a.cache)
