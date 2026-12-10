"""Statistics beyond SNR (paper RQ3) — can we know cheaply whether the decision will be reliable?

Statistics computable on the proxy alone — an SNR variant, its signal or noise
part, the proxy's own early-checkpoint agreement, the R² of the log-N fit over
the rungs up to the proxy (rule 11: never a fit that includes the reference;
it needs MIN_RUNGS rungs, so it exists from 350M) and the margin above chance —
against the proxy's decision accuracy versus the reference (DA-size, rq02's
truth). DA is read over the multi-axis pair set (every pair of seed-1904
variants, rq03's per-task table) by default; `--axes mono-axis` swaps in rq02's
mono-axis DA columns (rule 15) and writes every output to a `mono_axis/`
subfolder of the pool's. The bBPB twins have no chance level, so every twin enters, also the
twins of tasks at chance. The population at a proxy size is
the tasks above chance at the proxy and at the reference (rule 1); a
candidate is scored, as a Spearman ρ per proxy size and task kind, on the
tasks of that population where it has a value, so n differs per candidate
and is reported next to every ρ. Benchmarks and the per-language BPB are two
populations; `bpb_macro` and `train_loss` are in neither (rule 7).

    rq3_surrogates.csv        ρ, p and n per (proxy size, kind, metric)
    rq3_surrogates.png
    rq3_surrogates_paper.png/.csv   the same for the paper: bare (rule 18), no title or caption
    rq3_surrogates_by_scoring.csv/.png (+ _paper)   the same with the benchmarks split by scoring:
                              accuracy | bBPB twins | per-language BPB, on rq3_surrogates' rows and one x axis
    rq3_surrogates_heatmap_paper.png/.csv   the paper's rq3: rq3_surrogates' benchmark panel as a grid of
                              statistic x proxy size, each cell its ρ and n

    python analysis/rq04_surrogates/analyze.py --pool predictivity
    python analysis/rq04_surrogates/analyze.py --paper    # the _paper figure alone, from the CSV
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_SRC = Path(__file__).resolve().parents[3]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from evals.scripts.utils.configs import load_pools  # noqa: E402
from analysis import grids as G  # noqa: E402
from analysis import style as S  # noqa: E402
from analysis.autodoc import CANONICAL_POOL, fmt, md_table, replace_block  # noqa: E402
from analysis.paths import DECISION_ACCURACY, GATE_AND_CURVES, NOISE_AND_SNR, SURROGATES  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import load_mask, task_chance  # noqa: E402
from analysis.rq01_scaling_predictability.analyze import MIN_RUNGS, fit_table  # noqa: E402
from analysis.rq02_decision_accuracy.compute_da import _frac_label  # noqa: E402
from analysis.utils import (  # noqa: E402
    AXES_SUFFIX, BBPB, CKPT_DA_EARLY_FRACS, EVAL_SIZES, SMALL_SIZES, TARGET_SIZE, assign_language, finals,
    ladder_frame, languages_only, one_axes, passes_gate)

OUT_ROOT = SURROGATES
CANONICAL = CANONICAL_POOL                 # rq03's headline table
FITS_POOL = "predictivity_seeds"             # the pool rq01 fits on
MIN_TASKS = 8
KINDS = ("benchmark tasks", "per-language bits per byte")
# the benchmark population split by scoring: the accuracy tasks and their bBPB
# twins apart (rq3_surrogates_by_scoring), the per-language BPB as in KINDS
SCORING_KINDS = ("benchmark accuracy", "benchmark bBPB", KINDS[1])
R2_NAME = "scaling-fit R² (proxy rungs only)"
mpl.rcParams.update(S.RC)


def proxy_fit_r2(proxies: list[str], pool: str) -> pd.DataFrame:
    """task x proxy: the median over L of rq01's log-N fit R² (`fit_table`:
    the same fit, the same grid cells, the same gate on the rungs) refitted
    on the rungs up to and including the proxy, so the number is available
    at the proxy (rule 11). A proxy below MIN_RUNGS rungs has no column."""
    fin = finals(ladder_frame(FITS_POOL))
    out = {}
    for s in proxies:
        rungs = EVAL_SIZES[:EVAL_SIZES.index(s) + 1]
        if len(rungs) < MIN_RUNGS:
            continue
        fits, _ = fit_table(fin[fin["size"].isin(rungs)], pool)
        out[s] = fits.groupby("task")["r2"].median()
    return pd.DataFrame(out)


def candidates(v: pd.DataFrame, s: str, scores: pd.DataFrame, fits_r2: pd.DataFrame) -> dict:
    """Name -> per-task series of a statistic readable on the proxy alone
    (`fits_r2`: `proxy_fit_r2`'s frame)."""
    early = _frac_label(CKPT_DA_EARLY_FRACS[0])
    c = {
        "SNR, relative std": v.get(f"snr_rel_std_{s}"),
        "SNR, discrepancy": v.get(f"snr_discrepancy_{s}"),
        "SNR, dist_std": v.get(f"snr_dist_std_{s}"),
        "signal alone (relative std)": v.get(f"signal_rel_std_{s}"),
        "noise alone (relative std, inverted)": -v[f"noise_rel_std_{s}"] if f"noise_rel_std_{s}" in v else None,
        f"early-checkpoint agreement ({int(CKPT_DA_EARLY_FRACS[0] * 100)} %)": v.get(f"decision_acc_ckpt_{early}_{s}"),
        R2_NAME: v["task"].map(fits_r2[s]) if s in fits_r2.columns else None,
    }
    if s in scores.columns:
        margin = scores[s] - scores["task"].map(task_chance)
        margin.index = scores["task"]
        c["margin above chance"] = v["task"].map(margin)
    return c


def populations(tasks: pd.Series, by_scoring: bool = False) -> dict:
    """Kind -> task mask: KINDS (the benchmarks, bBPB twins included, and the
    per-language BPB), or with `by_scoring` SCORING_KINDS (the accuracy tasks,
    the `bbpb_` twins and the per-language BPB)."""
    is_bpb = tasks.str.startswith("bpb_")
    if not by_scoring:
        return {KINDS[0]: ~is_bpb, KINDS[1]: is_bpb}
    is_bbpb = tasks.str.startswith(BBPB)
    return {SCORING_KINDS[0]: ~is_bpb & ~is_bbpb, SCORING_KINDS[1]: is_bbpb, SCORING_KINDS[2]: is_bpb}


def surrogates(v: pd.DataFrame, scores: pd.DataFrame, fits_r2: pd.DataFrame,
               gate: pd.DataFrame | None = None, by_scoring: bool = False) -> pd.DataFrame:
    """One row per (proxy, kind, candidate): Spearman ρ with DA-size over the
    gated tasks (above chance at the proxy and at TARGET_SIZE, `gate` = rq00's
    mask) where the candidate has a value; `n` is that count. The kinds are
    `populations`' (`by_scoring`: the benchmarks split into accuracy and bBPB)."""
    rows = []
    proxies = [s for s in SMALL_SIZES if f"decision_acc_size_{s}" in v.columns and f"snr_rel_std_{s}" in v.columns]
    for s in proxies:
        da = v[f"decision_acc_size_{s}"]
        gated = (v[f"snr_rel_std_{s}"].notna()             # rq03's survivors at this size
                 & passes_gate(gate, v["task"], s, TARGET_SIZE).to_numpy())   # and above chance at the reference (rule 1)
        for kind, pop in populations(v["task"], by_scoring).items():
            mask = gated & pop
            for name, x in candidates(v, s, scores, fits_r2).items():
                if x is None:
                    continue
                x = pd.to_numeric(x, errors="coerce")
                ok = mask & x.notna() & da.notna() & np.isfinite(x)
                if ok.sum() < MIN_TASKS:
                    continue
                r = spearmanr(x[ok], da[ok])
                rows.append({"proxy": s, "kind": kind, "metric": name, "rho": r.statistic,
                             "p": r.pvalue, "n": int(ok.sum())})
    return pd.DataFrame(rows)


def metric_order(t: pd.DataFrame) -> list[str]:
    """The figure's rows: by mean ρ over the proxies on the benchmark panel, then the rest."""
    order = t[t["kind"] == KINDS[0]].groupby("metric")["rho"].mean().sort_values().index.tolist()
    return order + [m for m in t["metric"].unique() if m not in order]


def x_limits(*tables: pd.DataFrame) -> tuple[float, float]:
    """From the data, so no point is clipped; shared by the figures drawn on `tables`."""
    rho = pd.concat([t["rho"] for t in tables])
    return min(-0.6, rho.min() - 0.1), max(0.9, rho.max() + 0.1)


def plot(t: pd.DataFrame, out_dir: Path, paper: bool = False, kinds: tuple = KINDS, stem: str = "rq3_surrogates",
         order: list[str] | None = None, xlim: tuple[float, float] | None = None) -> None:
    """One panel per kind of `kinds`. `paper`: `stem`_paper, the bare rule-18
    version (style.save_paper). `order` (the rows) and `xlim` default to `t`'s
    own; the by-scoring figure takes rq3_surrogates' so the two read alike."""
    proxies = [s for s in SMALL_SIZES if s in set(t["proxy"])]
    order = order or metric_order(t)
    xlim = xlim or x_limits(t)
    fig, axes = plt.subplots(1, len(kinds), figsize=(4.6 * len(kinds), 3.6), sharey=True)
    for ax, kind in zip(axes, kinds):
        g = t[t["kind"] == kind]
        y = np.arange(len(order))
        for j, s in enumerate(proxies):
            gg = g[g["proxy"] == s].set_index("metric").reindex(order)
            off = (j - (len(proxies) - 1) / 2) * .22
            ax.scatter(gg["rho"], y + off, s=34, color=S.SIZE_COLOR[s], zorder=3, label=f"{s} proxy")
            for yi, (_m, r) in enumerate(gg.iterrows()):
                if np.isfinite(r["rho"]):
                    ax.annotate(f"n={int(r['n'])}", (r["rho"], yi + off), xytext=(5, -2),
                                textcoords="offset points", fontsize=5.5, color=S.MUTED)
        ax.axvline(0, color=S.MUTED, lw=.8)
        ax.set_yticks(y); ax.set_yticklabels(order, fontsize=7.5)
        ax.set_xlim(*xlim)
        ax.set_xlabel("Spearman ρ with decision accuracy (proxy vs reference)")
        ax.set_title(kind[0].upper() + kind[1:] if paper else kind, loc="left")
        ax.grid(axis="x", color=S.GRID, lw=.6); ax.set_axisbelow(True)
        S.clean(ax); ax.tick_params(length=0)
    axes[0].legend(frameon=False, loc="lower right")
    if paper:
        fig.tight_layout()
        t.to_csv(out_dir / f"{stem}_paper.csv", index=False)
        S.save_paper(fig, out_dir / f"{stem}_paper")
        return
    split = ", the benchmarks split into accuracy tasks and their bBPB twins" if kinds != KINDS else ""
    top = G._header(fig, f"Which statistic of the proxy alone predicts decision accuracy?{split}",
                    f"point = Spearman ρ, over the tasks above chance at the proxy and at {TARGET_SIZE} where the statistic has a "
                    f"value (n next to it; ≥ {MIN_TASKS}), between the statistic read on the proxy and the task's DA-size "
                    f"(proxy final → {TARGET_SIZE} final); the R² is fitted on the rungs up to the proxy only; `bpb_macro` and "
                    "`train_loss` are in neither population")
    fig.tight_layout(rect=(0, 0, 1, top))
    S.save_figure(fig, out_dir, stem)


def plot_by_scoring(t: pd.DataFrame, t3: pd.DataFrame, out_dir: Path, paper: bool = False) -> None:
    """rq3_surrogates_by_scoring: `t3` (`surrogates(..., by_scoring=True)`) on
    the rows of `t` (rq3_surrogates) and one x axis for both figures."""
    plot(t3, out_dir, paper, SCORING_KINDS, "rq3_surrogates_by_scoring", metric_order(t), x_limits(t, t3))


# the paper rq3's rows, in its order (the scaling-fit R² first), and their labels
HEATMAP_ROWS = {"scaling-fit R² (proxy rungs only)": "Scaling-fit R$^2$",
                "early-checkpoint agreement (10 %)": "Early-checkpoint\nagreement",
                "SNR, relative std": "SNR, relative std.", "noise alone (relative std, inverted)": "Noise alone",
                "SNR, dist_std": "SNR, dist$_\\mathrm{std}$", "SNR, discrepancy": "SNR, discrepancy",
                "margin above chance": "Margin above chance", "signal alone (relative std)": "Signal alone"}


def plot_heatmap(t: pd.DataFrame, out_dir: Path) -> None:
    """rq3_surrogates_heatmap_paper, the paper's rq3: the benchmark panel of
    rq3_surrogates (accuracy and the bBPB twins pooled) as a grid, one row per
    statistic (HEATMAP_ROWS, the paper's order; a statistic it does not list
    goes last under its own name) and one column per proxy size, each cell its
    ρ and n on viridis lightened towards white, symmetric about 0, the scale
    under the grid. Grey with a dash: no value (the scaling-fit R² below
    MIN_RUNGS rungs)."""
    g = t[t["kind"] == KINDS[0]]
    proxies = [s for s in SMALL_SIZES if s in set(g["proxy"])]
    order = [m for m in HEATMAP_ROWS if m in set(g["metric"])] + sorted(set(g["metric"]) - set(HEATMAP_ROWS))
    rho = g.pivot_table(index="metric", columns="proxy", values="rho").reindex(index=order, columns=proxies)
    n = g.pivot_table(index="metric", columns="proxy", values="n").reindex(index=order, columns=proxies)
    lim = np.nanmax(np.abs(rho.to_numpy()))
    norm = mpl.colors.Normalize(-lim, lim)
    cmap = mpl.colors.ListedColormap(.55 * plt.cm.viridis(np.linspace(0, 1, 256))[:, :3] + .45)   # legible under the numbers
    with plt.rc_context({"font.family": ["Arial", "DejaVu Sans"]}):
        fig, ax = plt.subplots(figsize=(1.0 * len(proxies) + 2.6, 0.78 * len(order) + 1.6))
        for i, m in enumerate(order):
            for j, s in enumerate(proxies):
                r = rho.loc[m, s]
                ax.add_patch(mpl.patches.FancyBboxPatch((j - .47, i - .45), .94, .9, boxstyle="round,pad=0,rounding_size=.05",
                                                        facecolor=cmap(norm(r)) if np.isfinite(r) else "#EFEFEF", lw=0))
                if np.isfinite(r):
                    ax.text(j, i - .14, f"{r:.2f}", ha="center", va="center", fontsize=11, fontweight="bold")
                    ax.text(j, i + .22, f"(n={int(n.loc[m, s])})", ha="center", va="center", fontsize=8.5, color="#333333")
                else:
                    ax.text(j, i, "–", ha="center", va="center", fontsize=11, color="#333333")
        ax.set_xlim(-.5, len(proxies) - .5); ax.set_ylim(len(order) - .5, -.5)
        ax.set_xticks(range(len(proxies))); ax.set_xticklabels(proxies, fontweight="bold", fontsize=12)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(order))); ax.set_yticklabels([HEATMAP_ROWS.get(m, m) for m in order], fontsize=11)
        ax.set_xlabel("Proxy model size", fontsize=12); ax.set_ylabel("Surrogate statistic", fontsize=12)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation="horizontal",
                          fraction=.035, pad=.09, aspect=30)
        cb.set_label("Spearman ρ with DA-size", fontsize=11); cb.ax.tick_params(labelsize=10)
        fig.tight_layout()
        g.to_csv(out_dir / "rq3_surrogates_heatmap_paper.csv", index=False)
        S.save_paper(fig, out_dir / "rq3_surrogates_heatmap_paper")


def generate_readme(pool: str, out_dir: Path, t: pd.DataFrame) -> None:
    if pool != CANONICAL:
        return
    stage = load_pools()[pool].get("stage", "pretraining")
    bullets, blocks = [], []
    for kind in KINDS:
        g = t[t["kind"] == kind]
        if g.empty:
            continue
        best = g.groupby("metric")["rho"].mean().sort_values(ascending=False)
        bullets.append(f"- **{kind}.** The strongest surrogate of DA-size (mean ρ over proxies) is "
                       f"`{best.index[0]}` at {fmt(best.iloc[0])}, and the weakest is `{best.index[-1]}` at {fmt(best.iloc[-1])}.")
        piv = g.pivot_table(index="metric", columns="proxy", values="rho").reindex(best.index)
        n = g.pivot_table(index="metric", columns="proxy", values="n").reindex(best.index)
        cols = [s for s in SMALL_SIZES if s in piv.columns]
        blocks += [f"**{kind}.** Spearman ρ of the statistic with DA-size per proxy size, with n the number of tasks behind the ρ:",
                   md_table(["metric"] + [f"{c} ρ (n)" for c in cols],
                            [[m] + [f"{fmt(piv.loc[m, c])} ({int(n.loc[m, c])})" if np.isfinite(piv.loc[m, c]) else ""
                                    for c in cols] for m in piv.index])]
    blocks.append(f"![Surrogates]({stage}/{pool}/rq3_surrogates.png)")
    readme = OUT_ROOT / "README.md"
    body = "\n\n".join([
        "## Statistics beyond SNR (paper RQ3)",
        f"Numbers from the `{pool}` pool's rq03 table. Regenerate with "
        f"`python analysis/rq04_surrogates/analyze.py --pool {pool}`. The population at a proxy size is the tasks "
        f"above chance at the proxy and at {TARGET_SIZE} (rule 1). Each candidate is scored on the tasks where it "
        f"has a value, so n differs per candidate and is given next to every ρ. The scaling-fit R² is "
        f"rq01's log-N fit refitted on the rungs up to the proxy only (rule 11). It needs {MIN_RUNGS} rungs, so it "
        f"starts at {EVAL_SIZES[MIN_RUNGS - 1]}. `bpb_macro` and `train_loss` are in neither population (rule 7).",
        "\n".join(bullets)] + blocks)
    replace_block(readme, "surrogates", body, f"analyze.py --pool {pool}")
    print(f"Wrote auto README block → {readme}")


def main(pool: str, out_dir: Path, axes: str = "multi-axis") -> None:
    stage = load_pools()[pool].get("stage", "pretraining")
    src = NOISE_AND_SNR / stage / pool / "snr_variants_per_task.csv"
    if not src.is_file():
        sys.exit(f"missing {src} — run rq02 compute_da.py and rq03 run_apertus_snr_variants.py --pool {pool} first")
    v = pd.read_csv(src, index_col=0).rename_axis("task").reset_index()
    if axes != "multi-axis":       # rq03 carries the multi-axis DA: swap in rq02's columns of the other pair set
        da = one_axes(pd.read_csv(DECISION_ACCURACY / stage / pool / "da_all_per_task_both_axes.csv"), axes).set_index("task")
        cols = [c for c in da.columns if c in v.columns]
        v[cols] = da[cols].reindex(v["task"]).to_numpy()
    v = languages_only(v.assign(language=v["task"].map(assign_language)))   # rule 7: no bpb_macro / train_loss
    scores = pd.read_csv(GATE_AND_CURVES / stage / pool / "above_random_scores.csv")
    fits_r2 = proxy_fit_r2(SMALL_SIZES, pool)
    print(f"proxy-only scaling-fit R² at {list(fits_r2.columns)} (≥ {MIN_RUNGS} rungs; NaN below)")
    out_dir.mkdir(parents=True, exist_ok=True)
    t = surrogates(v, scores, fits_r2, load_mask(pool))
    t.to_csv(out_dir / "rq3_surrogates.csv", index=False)
    print(f"Wrote → {out_dir / 'rq3_surrogates.csv'} ({len(t)} rows)")
    t3 = surrogates(v, scores, fits_r2, load_mask(pool), by_scoring=True)
    t3.to_csv(out_dir / "rq3_surrogates_by_scoring.csv", index=False)
    print(f"Wrote → {out_dir / 'rq3_surrogates_by_scoring.csv'} ({len(t3)} rows)")
    if not t.empty:
        plot(t, out_dir)
        plot(t, out_dir, paper=True)
        plot_by_scoring(t, t3, out_dir)
        plot_by_scoring(t, t3, out_dir, paper=True)
        plot_heatmap(t, out_dir)
    (out_dir / "facts.json").write_text(json.dumps({"rq3": t.round(3).to_dict("records")}, indent=1, default=str))
    if axes == "multi-axis":
        generate_readme(pool, out_dir, t)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool", default=CANONICAL,
                   help=f"Pool whose rq03 table to read (default: {CANONICAL})")
    p.add_argument("--axes", default="multi-axis", choices=("multi-axis", "mono-axis"),
                   help="the pair set DA-size and the early-checkpoint agreement are read over (rule 15)")
    p.add_argument("--paper", action="store_true",
                   help="only the bare _paper figures, from rq3_surrogates.csv and rq3_surrogates_by_scoring.csv on disk")
    args = p.parse_args()
    if args.pool not in load_pools():
        p.error(f"unknown pool {args.pool!r}; available: {sorted(load_pools())}")
    out = OUT_ROOT / load_pools()[args.pool].get("stage", "pretraining") / args.pool
    if args.axes != "multi-axis":                # the other pair set in a folder of its own, no README block
        out = out / AXES_SUFFIX[args.axes].lstrip("_")
    if args.paper:
        t = pd.read_csv(out / "rq3_surrogates.csv")
        plot(t, out, paper=True)
        plot_heatmap(t, out)
        if (out / "rq3_surrogates_by_scoring.csv").is_file():
            plot_by_scoring(t, pd.read_csv(out / "rq3_surrogates_by_scoring.csv"), out, paper=True)
    else:
        main(args.pool, out, args.axes)
