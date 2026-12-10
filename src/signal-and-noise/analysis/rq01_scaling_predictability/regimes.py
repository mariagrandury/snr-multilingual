"""Scaling regimes per benchmark-language pair: how predictable a task is
across model size and along a training run.

One point per task (a benchmark in one language, or one language's BPB; the
training loss is not one language's and is left out, rule 7), aggregated over
the deep, data-A, seed-1904 cells; the loader keeps parent
tasks and trained languages (rules 6 and 2) and the above-random gate (rule 1,
`grids.mark_gated`) keeps a (task, size) only where the task is above chance,
so a task at chance at a size contributes nothing at that size and a task at
chance at every size does not appear:

  (a) the median R² of the gated log-N fit of the final score (rq1_fits.csv,
      one fit per L) against the median Spearman ρ of the same fits, ρ
      oriented so that improving with size is positive (BPB and the loss
      decrease);
  (b) the median R² of the log-N fit against the median R² of the
      training-trajectory fit: per ungated (L, size) cell the run's evaluated
      checkpoints fitted as score ~ a + b log10(tokens), then the median
      over the cells. Shaded quadrants split each axis at R2_SPLIT — a
      heuristic reading, not a fitted boundary. A task whose median ρ is
      negative gets the fifth regime "declines with size" whatever its
      quadrant, and a black edge in panel (b).

    scaling_regimes.png / .csv             the figure and its per-task table (medians, counts, the regime)
    scaling_regimes_families.png / .csv    the same, one label per benchmark family at its median point (no legend)
    scaling_regimes_families_paper.png  the families figure for the paper: bare and square as the outliers one
    scaling_regimes_outliers.png / .csv    the family labels plus the tasks that break their family's regime
                                           (another quadrant than the family's majority and > OUTLIER_DIST from
                                           its median point), named family:language
    scaling_regimes_outliers_paper.png  the outliers figure for the paper: no header, panel titles or
                                           quadrant labels, square panels, the caption's axis labels, and the
                                           label text darkened towards the ink so it reads at 5 pt
    scaling_regimes_by_family.png / .csv   panel (b) per family: its tasks labelled with the language code, the
                                           other tasks in grey behind (the per-task table with the labels)
    scaling_regimes_by_family_paper.png/csv  the paper appendix's version as ONE panel: the tasks coloured
                                           by family, each family's points enclosed by an outline in its colour,
                                           no quadrant shading (the same table)
    scaling_regimes_by_family_spread_paper.png/csv  one panel per family of SPREAD_FAMILIES in square
                                           panels (3 × 2), from the most concentrated to the most spread, the tasks
                                           over their kernel density in 95/80/50/25 % bands (the table adds the
                                           spread and the panel order)
    scaling_regimes_size_paper.png / .csv  panel (a) of the outliers figure alone, in the spread grid's look
                                           (its colours, one square panel, original benchmarks only; the table is
                                           the outliers table without the twins)
    scaling_regimes_rq1_paper.png / .csv   the paper's rq1: the size panel and the spread grid side by side,
                                           original benchmarks only (the per-task table with labels and spread)
    scaling_regimes.html                   the two panels with hover names and a click-to-highlight legend
                                           (Vega-Lite from a CDN, for the project site; not for the paper)

    python analysis/rq01_scaling_predictability/regimes.py --pool predictivity_seeds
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
from adjustText import adjust_text
from scipy.ndimage import distance_transform_edt
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.stats import gaussian_kde

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_SRC = Path(__file__).resolve().parents[3]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from evals.scripts.utils.configs import load_pools  # noqa: E402
from analysis import grids as G  # noqa: E402
from analysis import style as S  # noqa: E402
from analysis.autodoc import replace_block  # noqa: E402
from analysis.paths import SCALING_PREDICTABILITY  # noqa: E402
from analysis.rq01_scaling_predictability.analyze import _grid  # noqa: E402
from analysis.utils import assign_language, benchmark_family, ladder_frame, languages_only, lower_is_better, on_shared_grid  # noqa: E402

OUT_ROOT = SCALING_PREDICTABILITY
CANONICAL = "predictivity_seeds"
R2_SPLIT = 0.5          # the heuristic boundary between "predictable" and "weak" on both R² axes
MIN_POINTS = 5          # checkpoints a trajectory fit needs
MIN_FITS = 2            # fits (L's, or cells) a task needs for a median
LABEL_DARK = 0.45       # how far the paper figure's label text is pulled from the family's colour towards the ink
OUTLINE_PAD = 0.035    # how far a family's outline in the paper's by-family figure stays from its points
CLEAN = ["#1A73E8", "#EA4335", "#F9AB00", "#34A853", "#A142F4", "#12B5CB",    # Google-style, bright on white: blue, red,
         "#E52592", "#FA7B17", "#3949AB", "#00897B", "#8D6E63"]              # amber, green, violet, cyan, pink, orange,
                                                                             # indigo, teal, brown; the outline figures' families
SPREAD_FAMILIES = {"bpb": "#1A73E8", "hellaswag": "#F9AB00", "multiblimp": "#4FC3F7",   # the spread grid's families and
                   "xnli": "#FA7B17", "xcopa": "#E52592", "xwinograd": "#34A853"}      # colours: blue, yellow, light blue,
                                                                                         # orange, pink, green
DENSITY_MASS = (.95, .8, .5, .25)       # the spread grid's density bands: the region holding this share of the density
DENSITY_ALPHA = (.10, .20, .32, .46)    # ... and each band's opacity, faint outside to dark at the core
OUTLINE_FILL = 0.10    # opacity of the fill inside a family's outline
OUTLINE_CLOSE = 0.12   # how much that outline is rounded (dilated, then eroded back to OUTLINE_PAD)
OUTLIER_DIST = 0.25     # a task in another quadrant than its family AND this far from its median point (either panel) gets named
DECLINES = "declines with size"   # the fifth regime: median ρ with size < 0, whatever the quadrant
REGIME_SHORT = {"predictable across both": "both", "predictable during training only": "training only",
                "predictable across size only": "size only", "weak / unpredictable in both": "weak", DECLINES: "declines"}
SHORT = {"global_piqa_parallel_cloze": "gpiqa", "global_mmlu_full": "gmmlu", "include_base_44": "include",
         "lambada_openai_mt": "lambada", "truthfulqa-multi_mc1": "truthfulqa"}
COLS = ["r2_size", "rho_size", "r2_trajectory"]
mpl.rcParams.update(S.RC)
QUADRANTS = {(True, True): ("predictable across both", "#b9cfe8"), (False, True): ("predictable during training only", "#cfe3c5"),
             (True, False): ("predictable across size only", "#b8ccd0"), (False, False): ("weak / unpredictable in both", "#f1d8bd")}


def size_medians(fits: pd.DataFrame, min_fits: int = MIN_FITS) -> pd.DataFrame:
    """Per task: median R² and oriented median ρ of the gated log-N fits of
    rq1_fits.csv (a (task, L) the gate left without a fit has NaN there)."""
    f = fits.dropna(subset=["r2"]).copy()
    f["rho"] = np.where(f["task"].map(lower_is_better), -f["rho"], f["rho"])
    g = f.groupby("task").agg(r2_size=("r2", "median"), rho_size=("rho", "median"), n_size_fits=("r2", "count"))
    return g[g["n_size_fits"] >= min_fits]


def trajectory_medians(df: pd.DataFrame, pool: str, cells=_grid, mask: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per task: median R² of score ~ a + b log10(tokens) over the run's
    checkpoints, one fit per (L, size) grid cell where the task is above
    chance (rule 1, `grids.mark_gated`, `mask` replacing the pool's); `cells`
    as in `fit_table`."""
    g0 = G.mark_gated(cells(df), pool, "size", "primary_score", mask=mask)
    g0 = g0[~g0["gated"] & (g0["tokens"] > 0) & on_shared_grid(g0)]     # rule 3: BPB's twentieths are not a benchmark's
    # rule 3: the ten tenths k = 1..10, one row each. on_shared_grid also passes a save at ~0 % of the run
    # (k = 0: every 90M BPB run, step 96) and a second save within FRAC_TOL of a tenth (203 BPB/loss runs).
    g0 = g0.assign(k=(g0["frac"] * 10).round()).reset_index(drop=True)      # idxmin below needs a unique index
    g0 = g0[g0["k"] >= 1]
    g0 = g0.loc[(g0["frac"] - g0["k"] / 10).abs().groupby([g0["model"], g0["task"], g0["k"]]).idxmin()]
    rows = []
    for (task, L, size), g in g0.groupby(["task", "L", "size"]):
        if len(g) < MIN_POINTS:
            continue
        x, y = np.log10(g["tokens"].to_numpy(float)), g["primary_score"].to_numpy(float)
        b, a = np.polyfit(x, y, 1)
        ss_res, ss_tot = ((y - (b * x + a)) ** 2).sum(), ((y - y.mean()) ** 2).sum()
        rows.append({"task": task, "L": int(L), "size": size, "n_points": len(g), "r2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan})
    t = pd.DataFrame(rows).dropna(subset=["r2"])
    g = t.groupby("task").agg(r2_trajectory=("r2", "median"), n_trajectory_fits=("r2", "size"))
    return g[g["n_trajectory_fits"] >= MIN_FITS]


def regime_table(fits: pd.DataFrame, df: pd.DataFrame, pool: str, cells=_grid, min_fits: int = MIN_FITS,
                 mask: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per task: the size and trajectory medians and the regime, over
    `cells` (the deep data-A seed-1904 grid by default); `min_fits` is the
    size fits a task needs (one per L); `mask` replaces the pool's gate (the
    majority-chance sensitivity, rq00's majority_chance.py)."""
    t = size_medians(fits, min_fits).join(trajectory_medians(df, pool, cells, mask), how="inner").reset_index()
    t["family"] = t["task"].map(benchmark_family)
    t["language"] = t["task"].map(assign_language)
    t = languages_only(t)     # rule 7: the loss is not a benchmark-language pair
    t["regime"] = [DECLINES if rho < 0 else QUADRANTS[(x >= R2_SPLIT, y >= R2_SPLIT)][0]
                   for x, y, rho in zip(t["r2_size"], t["r2_trajectory"], t["rho_size"])]
    return t[["task", "family", "language", "n_size_fits", "r2_size", "rho_size", "n_trajectory_fits", "r2_trajectory", "regime"]]


def short(family: str) -> str:
    return SHORT.get(family, family)


def point_label(t: pd.DataFrame) -> pd.Series:
    """The language code, or the task's suffix where a family has several
    tasks in one language (arc_challenge / arc_easy)."""
    dup = t.groupby(["family", "language"])["task"].transform("size") > 1
    return pd.Series(np.where(dup, [k.removeprefix(f + "_") for k, f in zip(t["task"], t["family"])], t["language"]), index=t.index)


def family_table(t: pd.DataFrame) -> pd.DataFrame:
    """Per family: task count, the median point of each panel and the
    majority regime (with its share)."""
    g = t.groupby("family")
    out = g[COLS].median().join(g.size().rename("n_tasks"))
    out["regime_majority"] = g["regime"].agg(lambda s: s.value_counts().index[0])
    out["share_majority"] = g["regime"].agg(lambda s: s.value_counts().iloc[0] / len(s))
    return out.reset_index()[["family", "n_tasks"] + COLS + ["regime_majority", "share_majority"]]


def outliers(t: pd.DataFrame, fam: pd.DataFrame) -> pd.DataFrame:
    """The tasks that break their family's pattern: another quadrant than the
    family's majority and farther than OUTLIER_DIST from the family's median
    point in either panel (the distance keeps out the tasks just across the
    split line)."""
    m = t.merge(fam, on="family", suffixes=("", "_family"))
    m["dist_a"] = np.hypot(m["r2_size"] - m["r2_size_family"], m["rho_size"] - m["rho_size_family"])
    m["dist_b"] = np.hypot(m["r2_size"] - m["r2_size_family"], m["r2_trajectory"] - m["r2_trajectory_family"])
    m["other_regime"] = m["regime"] != m["regime_majority"]
    m = m[m["other_regime"] & (m[["dist_a", "dist_b"]].max(axis=1) > OUTLIER_DIST)]
    m["label"] = [f"{short(f)}:{l}" for f, l in zip(m["family"], point_label(m))]
    return m[["task", "family", "language", "label"] + COLS + ["regime", "regime_majority", "other_regime", "dist_a", "dist_b"]]


def _colours(t: pd.DataFrame, palette: list | None = None) -> dict:
    """A colour per family in panel order: tab20 (bpb in the ramp's blue), or
    `palette` cycled (the outline figures use CLEAN)."""
    fams = G.panel_order(t["family"].unique())
    if palette:
        return {f: palette[i % len(palette)] for i, f in enumerate(fams)}
    return {f: (S.RAMP[3] if f == "bpb" else S.MUTED if f == "loss" else plt.cm.tab20(i % 20)) for i, f in enumerate(fams)}


def _quadrants(ax, labels: bool = True, alpha: float = .55) -> None:
    for (px, py), (label, col) in QUADRANTS.items():
        x0, x1 = (R2_SPLIT, 1.02) if px else (-0.02, R2_SPLIT)
        y0, y1 = (R2_SPLIT, 1.02) if py else (-0.02, R2_SPLIT)
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, color=col, alpha=alpha, lw=0, zorder=0))
        if labels:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, label, ha="center", va="center", fontsize=7.5, color=S.INK, alpha=.8, zorder=1)


def _panels(t: pd.DataFrame, a, b, colours: dict, legend: bool, paper: bool = False) -> None:
    """The two panels: (a) R² vs oriented ρ, (b) R² vs trajectory R² over the
    quadrants; `paper` = no panel titles or quadrant labels, square panels,
    the paper caption's axis labels."""
    _quadrants(b, labels=not paper)
    for f in colours:
        g = t[t["family"] == f]
        kw = dict(s=11, color=colours[f], alpha=.8, lw=.3, edgecolor="white", label=f"{f} ({len(g)})", zorder=2)
        a.scatter(g["r2_size"], g["rho_size"], **kw)
        b.scatter(g["r2_size"], g["r2_trajectory"], **_edged(kw, g))
    xlabel = "Median R² across model-size scaling fits" if paper else "median R² across model-size fits"
    a.set_xlabel(xlabel); a.set_ylabel("Median Spearman ρ with model size" if paper else "median Spearman ρ with model size (improving = +)")
    a.set_xlim(-0.02, 1.02); a.set_ylim(-1.05, 1.05); a.axhline(0, color=S.GRID, lw=.6)
    b.set_xlabel(xlabel); b.set_ylabel("Median R² across training-trajectory fits" if paper else "median R² across training-trajectory fits")
    b.set_xlim(-0.02, 1.02); b.set_ylim(-0.02, 1.02)
    if not paper:
        a.set_title("(a) fit quality and direction across size", loc="left", fontsize=9)
        b.set_title("(b) predictability across size and along training", loc="left", fontsize=9)
    for ax in (a, b):
        ax.grid(color=S.GRID, lw=.5); S.clean(ax)
        if paper:
            ax.set_box_aspect(1)
    if legend:
        b.scatter([], [], s=11, color="white", lw=.6, edgecolor=S.INK, label=f"{DECLINES} (ρ < 0)")
        b.legend(fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), title="benchmark (tasks)", title_fontsize=6.5)


def _edged(kw: dict, g: pd.DataFrame) -> dict:
    """The scatter kwargs with a black edge on the tasks whose score declines
    with size (regime DECLINES), a white one on the rest."""
    neg = (g["regime"] == DECLINES).to_numpy()
    return {**kw, "edgecolor": np.where(neg, S.INK, "white"), "lw": np.where(neg, .6, .3)}


def darken(colour, f: float):
    """The colour pulled a fraction `f` of the way to the ink, for label text
    that has to stay readable at 5 pt in a family's own hue."""
    return tuple((1 - f) * c + f * i for c, i in zip(mpl.colors.to_rgb(colour), mpl.colors.to_rgb(S.INK)))


def _texts(ax, xs, ys, names, colours, *, fontsize, weight="normal") -> list:
    return [ax.text(x, y, n, fontsize=fontsize, color=c, weight=weight, zorder=4, ha="center", va="center")
            for x, y, n, c in zip(xs, ys, names, colours)]


def _adjust(ax, texts, avoid) -> None:
    """Push `texts` off each other and off `avoid` = (x, y) of the points, a
    thin leader back to where each one belongs."""
    adjust_text(texts, x=np.asarray(avoid[0], float), y=np.asarray(avoid[1], float), ax=ax, expand=(1.3, 1.6),
                arrowprops=dict(arrowstyle="-", color=S.MUTED, lw=.4, alpha=.7), min_arrow_len=3)


def _labels(ax, xs, ys, names, colours, *, fontsize, weight="normal", avoid=None) -> None:
    texts = _texts(ax, xs, ys, names, colours, fontsize=fontsize, weight=weight)
    _adjust(ax, texts, avoid if avoid is not None else (xs, ys))


NOTE = ("point = one task, medians over the deep data-A seed-1904 cells (parent tasks, trained languages) at the sizes where the "
        "task is above chance (rule 1 gate; a task at chance at every size is left out): (a) R² and Spearman ρ of the final score ~ "
        "log N fit, one fit per L (ρ of BPB and the loss negated so improving is positive); (b) the same R² against the R² of "
        f"score ~ log tokens over each run's checkpoints, one fit per (L, size); shaded quadrants split at R² = {R2_SPLIT}, a "
        f"heuristic reading; black edge in (b) = median ρ < 0, the score declines with size (regime '{DECLINES}')")


def figure(t: pd.DataFrame, out_dir: Path, fam: pd.DataFrame | None = None, out: pd.DataFrame | None = None, name: str = "scaling_regimes",
           paper: bool = False, dark: float = 0.0) -> None:
    """The two panels; with `fam` one label per family at its median point
    instead of the legend, with `out` also the named outliers; `paper` = the
    bare version for the paper, see _panels. `dark` pulls
    the label text that far towards the ink (the dots keep the family's colour)."""
    colours = _colours(t)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.6) if paper else (10.4, 4.3))
    _panels(t, a, b, colours, legend=fam is None, paper=paper)
    panels = ((a, "rho_size"), (b, "r2_trajectory"))
    note = NOTE
    if fam is not None:
        names = [f"{short(f)} ({n})" for f, n in zip(fam["family"], fam["n_tasks"])]
        cols = [colours[f] for f in fam["family"]]
        a.set_ylim(-1.05, 1.5); a.set_yticks(np.arange(-1, 1.01, .5))    # headroom for the labels of the families at ρ = 1
        for ax, y in panels:
            ax.scatter(fam["r2_size"], fam[y], s=26, color=cols, lw=.8, edgecolor=S.INK, zorder=3)
            _adjust(ax, _texts(ax, fam["r2_size"], fam[y], names, [darken(c, dark) for c in cols], fontsize=6.5, weight="bold"),
                    (t["r2_size"], t[y]))
        note += "; label = the family at its median point (tasks)"
    if out is not None:
        cols = [colours[f] for f in out["family"]]
        for ax, y in panels:
            _adjust(ax, _texts(ax, out["r2_size"], out[y], out["label"], [darken(c, dark) for c in cols], fontsize=5),
                    (t["r2_size"], t[y]))
        note += (f"; small labels = tasks in another quadrant than their family's majority and > {OUTLIER_DIST} from its "
                 f"median point in either panel")
    if paper:
        fig.tight_layout()
        S.save_figure(fig, out_dir, name)
        return
    top = G._header(fig, "Benchmark scaling predictability per benchmark-language pair", note)
    fig.tight_layout(rect=(0, 0, 1, top))
    S.save(fig, out_dir / f"{name}.png"); plt.close(fig)


def figure_by_family(t: pd.DataFrame, fam: pd.DataFrame, out_dir: Path) -> None:
    """Panel (b) once per family, its tasks labelled with the language code,
    every other task in grey behind (the paper's version is
    figure_by_family_paper)."""
    colours = _colours(t)
    labels = point_label(t)
    n = len(colours); ncol = 4; nrow = -(-n // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.9 * ncol, 2.8 * nrow + 0.6), sharex=True, sharey=True)
    for ax, f in zip(axes.flat, colours):
        g = t["family"] == f
        _quadrants(ax, labels=False, alpha=.35)
        ax.scatter(t.loc[~g, "r2_size"], t.loc[~g, "r2_trajectory"], s=5, color=S.NODATA, lw=0, zorder=1)
        ax.scatter(t.loc[g, "r2_size"], t.loc[g, "r2_trajectory"], **_edged(dict(s=14, color=colours[f], zorder=2), t[g]))
        _labels(ax, t.loc[g, "r2_size"], t.loc[g, "r2_trajectory"], labels[g],
                [colours[f]] * int(g.sum()), fontsize=5.5)
        row = fam[fam["family"] == f].iloc[0]
        ax.set_title(f"{short(f)} ({int(row['n_tasks'])}, {row['share_majority']:.0%} {REGIME_SHORT[row['regime_majority']]})", loc="left", fontsize=7)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.grid(color=S.GRID, lw=.5); S.clean(ax)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("median R² across size", fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("median R² along training", fontsize=7)
    name = "scaling_regimes_by_family"
    t.assign(label=labels).to_csv(out_dir / f"{name}.csv", index=False)
    top = G._header(fig, "Panel (b) per benchmark family, tasks named by language",
                    "the family's tasks coloured and labelled (language code; arc: the task suffix), the other tasks in grey; "
                    "title = tasks, share of them in the family's majority regime and that regime (both = predictable across size and "
                    "training, weak = neither, declines = median ρ with size < 0, black edge); quadrants and the gate as in scaling_regimes.png")
    fig.tight_layout(rect=(0, 0, 1, top))
    S.save(fig, out_dir / f"{name}.png"); plt.close(fig)


def _outline(ax, xs, ys, colour, r: float = OUTLINE_PAD, close: float = OUTLINE_CLOSE) -> None:
    """A smooth line around a family's points, drawn `r` away from them and
    filled with the same colour at OUTLINE_FILL opacity: the
    points and the edges of their minimum spanning tree (so the shape stays
    one piece) dilated by `close` and eroded back, which rounds the shape
    into a blob that is still concave where the points leave a gap."""
    p = np.c_[xs, ys]
    d = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1))
    tree = minimum_spanning_tree(d + 1e-9 * (1 - np.eye(len(p)))).tocoo()     # 1e-9: tied points still get an edge
    s, e = p[np.r_[np.arange(len(p)), tree.row]], p[np.r_[np.arange(len(p)), tree.col]]
    axis = np.linspace(-.15, 1.15, 500)
    gx, gy = np.meshgrid(axis, axis)
    q, v = np.c_[gx.ravel(), gy.ravel()][:, None], e - s                        # grid × segments
    u = np.clip(((q - s) * v).sum(-1) / np.maximum((v * v).sum(-1), 1e-12), 0, 1)
    dist = np.hypot(*(q - s - u[..., None] * v).transpose(2, 0, 1)).min(1).reshape(gx.shape)
    depth = distance_transform_edt(dist <= close) * (axis[1] - axis[0])
    ax.contourf(gx, gy, depth, levels=[close - r, np.inf], colors=[colour], alpha=OUTLINE_FILL, zorder=1)
    ax.contour(gx, gy, depth, levels=[close - r], colors=[darken(colour, .15)], linewidths=1, zorder=1)


def figure_by_family_paper(t: pd.DataFrame, out_dir: Path) -> None:
    """The paper appendix's panel (b) per family, as one panel: every task a
    dot in its family's colour, each family's points enclosed by an outline in
    that colour; no quadrant shading, the R2_SPLIT lines only. PNG and the
    per-task table with its labels."""
    colours = _colours(t, CLEAN)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.axvline(R2_SPLIT, color=S.MUTED, lw=.6, ls="--", zorder=0); ax.axhline(R2_SPLIT, color=S.MUTED, lw=.6, ls="--", zorder=0)
    for f, c in colours.items():
        g = t[t["family"] == f]
        _outline(ax, g["r2_size"], g["r2_trajectory"], c)
        ax.scatter(g["r2_size"], g["r2_trajectory"], label=f"{short(f)} ({len(g)})", **_edged(dict(s=14, color=c, zorder=2), g))
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05); ax.set_box_aspect(1)
    ax.set_xlabel("Median R² across model-size scaling fits"); ax.set_ylabel("Median R² across training-trajectory fits")
    ax.grid(color=S.GRID, lw=.5); S.clean(ax)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), title="benchmark (tasks)", title_fontsize=7)
    name = "scaling_regimes_by_family_paper"
    t.assign(label=point_label(t)).to_csv(out_dir / f"{name}.csv", index=False)
    fig.tight_layout()
    S.save_paper(fig, out_dir / name)


def _density(ax, xs, ys, colour) -> None:
    """A family's points as a Gaussian kernel density (Scott's bandwidth),
    filled in DENSITY_MASS bands: the region holding 95 % of the density,
    80 %, 50 %, 25 %, each darker than the last, so the faint outer band
    shows how far the outliers reach."""
    axis = np.linspace(-.3, 1.3, 320)
    gx, gy = np.meshgrid(axis, axis)
    z = gaussian_kde(np.vstack([xs, ys]))(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    zs = np.sort(z.ravel())[::-1]
    mass = np.cumsum(zs) / zs.sum()
    levels = [zs[np.searchsorted(mass, m)] for m in DENSITY_MASS] + [z.max()]
    keep = np.r_[np.diff(levels) > 0, True]        # a band that collapses (tasks piled on one point) is dropped
    if not keep[:-1].any():                          # every band collapsed (tasks piled within a grid cell, bpb): the points alone
        return
    ax.contourf(gx, gy, z, levels=np.array(levels)[keep],
                colors=[mpl.colors.to_rgba(colour, a) for a, k in zip(DENSITY_ALPHA, keep) if k], zorder=1)


def _originals(*tables: pd.DataFrame) -> tuple:
    """The tables without the reformulation and bBPB twins' families (`grids.base`):
    the paper's rq1 shows the original benchmarks."""
    return tuple(d[d["family"].map(G.base) == d["family"]] for d in tables)


def _spread(t: pd.DataFrame) -> tuple[pd.Series, pd.Index]:
    """Per family, the mean distance of its tasks from the family's median
    point, and SPREAD_FAMILIES ordered from the most concentrated to the most spread."""
    med = t.groupby("family")[["r2_size", "r2_trajectory"]].transform("median")
    spread = np.hypot(t["r2_size"] - med["r2_size"], t["r2_trajectory"] - med["r2_trajectory"]).groupby(t["family"]).mean()
    return spread, spread[list(SPREAD_FAMILIES)].sort_values(kind="stable").index


def _draw_spread(axes, t: pd.DataFrame, wrap: bool = False) -> None:
    """The spread grid on `axes` (2 × 3, shared axes): a panel per family of
    SPREAD_FAMILIES in its colour, from the most concentrated to the most
    spread, its tasks labelled with the language over their kernel density
    (_density), every other task in grey behind. `wrap`: the panel title on
    two lines (the narrower panels of the rq1 figure)."""
    labels, (spread, order) = point_label(t), _spread(t)
    for ax, f in zip(axes.flat, order):
        g = t["family"] == f
        ax.axvline(R2_SPLIT, color=S.MUTED, lw=.5, ls="--", zorder=0); ax.axhline(R2_SPLIT, color=S.MUTED, lw=.5, ls="--", zorder=0)
        ax.scatter(t.loc[~g, "r2_size"], t.loc[~g, "r2_trajectory"], s=8, color=S.NODATA, lw=0, zorder=1)
        _density(ax, t.loc[g, "r2_size"], t.loc[g, "r2_trajectory"], SPREAD_FAMILIES[f])
        ax.scatter(t.loc[g, "r2_size"], t.loc[g, "r2_trajectory"], **_edged(dict(s=26, color=SPREAD_FAMILIES[f], zorder=2), t[g]))
        _labels(ax, t.loc[g, "r2_size"], t.loc[g, "r2_trajectory"], labels[g],
                [darken(SPREAD_FAMILIES[f], LABEL_DARK)] * int(g.sum()), fontsize=7.5)
        ax.set_title(f"{short(f)}{chr(10) if wrap else ' '}({int(g.sum())} tasks, spread {spread[f]:.2f})", loc="left", fontsize=11)
        ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05); ax.grid(color=S.GRID, lw=.5); S.clean(ax)
        ax.set_xticks(np.arange(0, 1.01, .2)); ax.set_yticks(np.arange(0, 1.01, .2))
        ax.tick_params(labelsize=9); ax.set_box_aspect(1)


def figure_by_family_spread_paper(t: pd.DataFrame, out_dir: Path) -> None:
    """The one-panel figure split into a panel per family (_draw_spread),
    square panels on a 3 × 2 grid, original benchmarks only; spread = mean distance of a family's tasks
    from its median point. PNG and the shown families' per-task table with
    the spread and the panel order."""
    t, = _originals(t)
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.6), sharex=True, sharey=True)
    _draw_spread(axes, t)
    for ax in axes[-1]:
        ax.set_xlabel("Median R² across model-size scaling fits", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("Median R² across\ntraining-trajectory fits", fontsize=10)
    name = "scaling_regimes_by_family_spread_paper"
    spread, order = _spread(t)
    t.assign(label=point_label(t), spread=t["family"].map(spread), panel=t["family"].map({f: i + 1 for i, f in enumerate(order)})) \
        .dropna(subset=["panel"]).sort_values(["panel", "task"]).to_csv(out_dir / f"{name}.csv", index=False)
    fig.tight_layout()
    S.save_paper(fig, out_dir / name)


def _draw_size(ax, t: pd.DataFrame, fam: pd.DataFrame, out: pd.DataFrame) -> None:
    """Panel (a) of the outliers figure in the spread grid's look on `ax`: the
    SPREAD_FAMILIES colours (the other families take the rest of CLEAN),
    dashed lines at ρ = 0 and R2_SPLIT, each family named at its median point
    and the outliers by family:language."""
    rest = [c for c in CLEAN if c not in SPREAD_FAMILIES.values()]
    colours = {**_colours(t[~t["family"].isin(SPREAD_FAMILIES)], rest), **SPREAD_FAMILIES}
    ax.axvline(R2_SPLIT, color=S.MUTED, lw=.5, ls="--", zorder=0); ax.axhline(0, color=S.MUTED, lw=.5, ls="--", zorder=0)
    ax.scatter(t["r2_size"], t["rho_size"], s=26, color=t["family"].map(colours), lw=.3, edgecolor="white", zorder=2)
    ax.scatter(fam["r2_size"], fam["rho_size"], s=60, color=fam["family"].map(colours), lw=.8, edgecolor=S.INK, zorder=3)
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-1.05, 2.05); ax.set_yticks(np.arange(-1, 1.01, .5))   # headroom for the labels at ρ = 1, before the labels are placed
    ax.grid(color=S.GRID, lw=.5); S.clean(ax); ax.tick_params(labelsize=9); ax.set_box_aspect(1)
    fam = fam.assign(name=[f"{short(f)} ({n})" for f, n in zip(fam["family"], fam["n_tasks"])]).sort_values(["rho_size", "r2_size"])
    top = fam["rho_size"] > .5      # the families piled near ρ = 1: their labels stacked in the headroom, lowest then leftmost point first
    for i, r in enumerate(fam[top].itertuples()):
        ax.annotate(r.name, (r.r2_size, r.rho_size), xytext=(.78, 1.12 + .085 * i), ha="right", va="center", fontsize=9, weight="bold",
                    color=darken(colours[r.family], LABEL_DARK), arrowprops=dict(arrowstyle="-", color=S.MUTED, lw=.4, alpha=.7), zorder=4)
    for d, names, kw in ((fam[~top], fam.loc[~top, "name"], dict(fontsize=9, weight="bold")), (out, out["label"], dict(fontsize=7.5))):
        _adjust(ax, _texts(ax, d["r2_size"], d["rho_size"], names, [darken(colours[f], LABEL_DARK) for f in d["family"]], **kw),
                (t["r2_size"], t["rho_size"]))
    ax.set_xlabel("Median R² across model-size scaling fits", fontsize=10); ax.set_ylabel("Median Spearman ρ with model size", fontsize=10)


def figure_size_paper(t: pd.DataFrame, fam: pd.DataFrame, out: pd.DataFrame, out_dir: Path) -> None:
    """Panel (a) alone (_draw_size), one square panel, original benchmarks only. PNG and the
    named outliers it draws (the outliers figure's table, without the twins)."""
    t, fam, out = _originals(t, fam, out)
    out.to_csv(out_dir / "scaling_regimes_size_paper.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    _draw_size(ax, t, fam, out)
    fig.tight_layout()
    S.save_paper(fig, out_dir / "scaling_regimes_size_paper")


def figure_rq1_paper(t: pd.DataFrame, fam: pd.DataFrame, out: pd.DataFrame, out_dir: Path) -> None:
    """The paper's rq1: (a) the size panel (_draw_size) and (b) the spread
    grid (_draw_spread, titles on two lines) side by side, original benchmarks only, one x label under
    (b), the panel letters under each. PNG and the per-task table both panels
    draw, with each task's label and its family's spread."""
    t, fam, out = _originals(t, fam, out)
    fig = plt.figure(figsize=(15.5, 6.6))
    left, right = fig.subfigures(1, 2, width_ratios=[1, 1.75])
    _draw_size(left.subplots(), t, fam, out)
    axes = right.subplots(2, 3, sharex=True, sharey=True)
    _draw_spread(axes, t, wrap=True)
    right.supxlabel("Median R² across model-size scaling fits", fontsize=10)
    right.supylabel("Median R² across training-trajectory fits", fontsize=10)
    for sub, letter in ((left, "(a)"), (right, "(b)")):
        sub.text(.5, -.03, letter, ha="center", va="top", fontsize=10, weight="bold")
    t.assign(label=point_label(t), spread=t["family"].map(_spread(t)[0])).to_csv(out_dir / "scaling_regimes_rq1_paper.csv", index=False)
    S.save_paper(fig, out_dir / "scaling_regimes_rq1_paper")


def html(t: pd.DataFrame, out_dir: Path) -> None:
    """The two panels as a Vega-Lite page: hover shows the task and its
    numbers, clicking a legend entry highlights the family."""
    colours = _colours(t)
    fams = list(colours)
    rng = [mpl.colors.to_hex(colours[f]) for f in fams]
    rows = t.round(3).to_dict("records")
    quads = [{"x": R2_SPLIT if px else 0, "x2": 1 if px else R2_SPLIT, "y": R2_SPLIT if py else 0, "y2": 1 if py else R2_SPLIT,
              "regime": lab, "colour": col} for (px, py), (lab, col) in QUADRANTS.items()]
    tooltip = [{"field": "task"}, {"field": "family"}, {"field": "language"}, {"field": "regime"},
               {"field": "r2_size", "title": "R² size"}, {"field": "rho_size", "title": "ρ size"},
               {"field": "r2_trajectory", "title": "R² trajectory"}, {"field": "n_size_fits"}, {"field": "n_trajectory_fits"}]
    def points(y, ytitle, legend):
        return {"mark": {"type": "circle", "size": 55, "stroke": "white", "strokeWidth": .5},
                "encoding": {"x": {"field": "r2_size", "type": "quantitative", "title": "median R² across model-size fits",
                                   "scale": {"domain": [0, 1]}},
                             "y": {"field": y, "type": "quantitative", "title": ytitle, "scale": {"domain": [-1, 1] if y == "rho_size" else [0, 1]}},
                             "color": {"field": "family", "type": "nominal", "scale": {"domain": fams, "range": rng},
                                       "legend": {"title": "benchmark (click to highlight)"} if legend else None},
                             "opacity": {"condition": {"param": "fam", "value": .9}, "value": .12},
                             "tooltip": tooltip},
                **({"params": [{"name": "fam", "select": {"type": "point", "fields": ["family"]}, "bind": "legend"}]} if legend else {})}
    panel_a = {"width": 360, "height": 320, "title": {"text": "(a) fit quality and direction across size", "anchor": "start"},
               "data": {"values": rows}, "layer": [{"mark": {"type": "rule", "color": "#e3e2de"}, "encoding": {"y": {"datum": 0}}},
                                                   points("rho_size", "median Spearman ρ with model size (improving = +)", False)]}
    panel_b = {"width": 360, "height": 320, "title": {"text": "(b) predictability across size and along training", "anchor": "start"},
               "layer": [{"data": {"values": quads}, "mark": {"type": "rect", "opacity": .55},
                          "encoding": {"x": {"field": "x", "type": "quantitative"}, "x2": {"field": "x2"},
                                       "y": {"field": "y", "type": "quantitative"}, "y2": {"field": "y2"},
                                       "color": {"field": "colour", "type": "nominal", "scale": None, "legend": None}}},
                         {"data": {"values": quads}, "mark": {"type": "text", "fontSize": 10, "opacity": .7},
                          "encoding": {"x": {"field": "x", "type": "quantitative"}, "y": {"field": "y", "type": "quantitative"},
                                       "text": {"field": "regime"}},
                          "transform": [{"calculate": "(datum.x + datum.x2) / 2", "as": "x"}, {"calculate": "(datum.y + datum.y2) / 2", "as": "y"}]},
                         {"data": {"values": rows}, **points("r2_trajectory", "median R² across training-trajectory fits", True)}]}
    spec = {"$schema": "https://vega.github.io/schema/vega-lite/v5.json", "hconcat": [panel_a, panel_b],
            "resolve": {"scale": {"color": "shared"}}, "config": {"font": "Helvetica, Arial, sans-serif", "axis": {"grid": True, "gridColor": "#e3e2de"}}}
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Benchmark scaling predictability</title>
<script src="https://cdn.jsdelivr.net/npm/vega@5"></script><script src="https://cdn.jsdelivr.net/npm/vega-lite@5"></script>
<script src="https://cdn.jsdelivr.net/npm/vega-embed@6"></script>
<style>body{{font-family:Helvetica,Arial,sans-serif;color:#1b1b19;margin:24px}} p{{max-width:900px;font-size:13px;color:#5c5c57}}</style></head>
<body><h3>Benchmark scaling predictability per benchmark–language pair</h3><p>{NOTE}. Hover a point for the task; click a legend entry to highlight a family (shift-click adds, click the background to reset).</p>
<div id="vis"></div><script>vegaEmbed("#vis", {json.dumps(spec)}, {{actions: false}});</script></body></html>
"""
    (out_dir / "scaling_regimes.html").write_text(page)
    print(f"wrote {out_dir / 'scaling_regimes.html'}")


def main(pool: str) -> None:
    stage = load_pools()[pool].get("stage", "pretraining")
    out_dir = OUT_ROOT / stage / pool
    fits = pd.read_csv(out_dir / "rq1_fits.csv")
    gated_out = sorted(set(fits.loc[fits["gated"], "task"]) - set(fits.dropna(subset=["r2"])["task"]))   # at chance wherever a fit was possible
    gated_note = ", ".join(f"{f} {n}" for f, n in pd.Series(map(benchmark_family, gated_out)).value_counts().sort_index().items()) or "none"
    t = regime_table(fits, ladder_frame(pool), pool)
    t.to_csv(out_dir / "scaling_regimes.csv", index=False)
    fam, out = family_table(t), outliers(t, family_table(t))
    fam.to_csv(out_dir / "scaling_regimes_families.csv", index=False)
    fam.to_csv(out_dir / "scaling_regimes_families_paper.csv", index=False)
    out.to_csv(out_dir / "scaling_regimes_outliers.csv", index=False)
    out.to_csv(out_dir / "scaling_regimes_outliers_paper.csv", index=False)
    figure(t, out_dir)
    figure(t, out_dir, fam=fam, name="scaling_regimes_families")
    figure(t, out_dir, fam=fam, name="scaling_regimes_families_paper", paper=True, dark=LABEL_DARK)
    figure(t, out_dir, fam=fam, out=out, name="scaling_regimes_outliers")
    figure(t, out_dir, fam=fam, out=out, name="scaling_regimes_outliers_paper", paper=True, dark=LABEL_DARK)
    figure_by_family(t, fam, out_dir)
    figure_by_family_paper(t, out_dir)
    figure_by_family_spread_paper(t, out_dir)
    figure_size_paper(t, fam, out, out_dir)
    figure_rq1_paper(t, fam, out, out_dir)
    html(t, out_dir)
    print(f"Wrote scaling_regimes*.png/.csv/.html ({len(t)} tasks, {len(out)} named outliers; the gate left {len(gated_out)} tasks "
          f"without any size fit: {gated_note})")
    print(t.groupby("regime").size().rename("tasks").to_string())
    print(t.groupby("family")[["r2_size", "rho_size", "r2_trajectory"]].median().round(2).to_string())
    if pool == CANONICAL:
        body = "\n\n".join([
            "## Scaling regimes per benchmark-language pair",
            f"`regimes.py` draws one point per task, the median over the deep data-A seed-1904 cells (parent tasks, trained languages). "
            f"A point has the R² and the (oriented) Spearman ρ of the gated log-N fits of `rq1_fits.csv`, one per L, and the R² of the "
            f"training-trajectory fit (score ~ log tokens over a run's checkpoints, ≥ {MIN_POINTS} points), one per (L, size). Both fits "
            f"use only the sizes where the task is above chance (rule 1, rq00's mask). In all, {len(t)} tasks have a point. The gate "
            f"removed {len(gated_out)} tasks that are at chance at every size where a fit was possible (per family: {gated_note}). The "
            f"training loss is left out (rule 7). The quadrants of (b) split at R² = {R2_SPLIT}, a heuristic. A task with median ρ < 0 "
            f"falls in the fifth regime, `{DECLINES}`, whatever its quadrant ({int((t['regime'] == DECLINES).sum())} tasks, black edge "
            f"in panel (b)). Table: `scaling_regimes.csv`. "
            f"Regenerate with `python analysis/rq01_scaling_predictability/regimes.py --pool {pool}`.",
            f"![Scaling regimes]({stage}/{pool}/scaling_regimes.png)",
            f"Named variants of the same points: `scaling_regimes_families.png` (one label per family at its median point, "
            f"`scaling_regimes_families.csv`, with `scaling_regimes_families_paper.png` its bare, square version for the paper), "
            f"`scaling_regimes_outliers.png` (which adds the tasks that sit in another quadrant than their family's majority and > "
            f"{OUTLIER_DIST} from its median point, `scaling_regimes_outliers.csv`, with `scaling_regimes_outliers_paper.png` its bare, "
            f"square-panel version for the paper, the label text pulled {LABEL_DARK:.0%} towards the ink, and "
            f"`scaling_regimes_size_paper.png` its panel (a) alone in the spread grid's colours), "
            f"`scaling_regimes_by_family.png` (panel (b) per family, tasks named by language, with its per-task table and labels next to "
            f"it; `_paper.png/.csv` is the appendix's one-panel version, each family's tasks enclosed by an outline in its colour, and "
            f"`scaling_regimes_by_family_spread_paper.png/.csv` six families in a panel each, from the most concentrated to the most "
            f"spread, over their kernel density in 95/80/50/25 % bands), `scaling_regimes_rq1_paper.png` (the paper's rq1: the "
            f"size panel and the spread grid side by side) and `scaling_regimes.html` (hover names and a click-to-highlight legend, "
            f"for the project site).",
            f"![Scaling regimes, outliers named]({stage}/{pool}/scaling_regimes_outliers.png)",
            f"![Scaling regimes per family]({stage}/{pool}/scaling_regimes_by_family.png)"])
        replace_block(OUT_ROOT / "README.md", "regimes", body, f"regimes.py --pool {pool}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool", default=CANONICAL)
    main(p.parse_args().pool)
