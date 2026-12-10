"""ARR W1/W3: DA-size per scoring rule x task population x pair set, with
cluster-bootstrap intervals and counts (one table), plus the per-axis pair
counts and the individual temperature / optimizer / activation pairs.

Reuses scale_convergence's decision rows (`decisions`, `reliability`,
`keep_cells`: same pool, finals, pair sets, gate and pair minimum), so the
point estimates reproduce the committed tables. Populations per line:
  all       every task kept at the proxy and at 1.7B (gate + >= MIN_PAIRS), the paper's rule
  fixed     `utils.fixed_population`: the tasks kept at EVERY proxy 90M-1B
  fixed175  the same from 175M (90M left out)
  sel66     the paper figure's `above_66_either` selection (benchmarks only)
DA is the mean over tasks (`da`, Figure 3's reading); `pooled` is the
pair-weighted ratio. The bootstrap draws Poisson(1) weights for every
configuration (family) and every task cluster (an original with its RF,
LLM-RF and bBPB twins; a BPB language) per replicate; a pair is weighted by
the product of its two families' weights, so a pair never forms with itself
and pairs sharing a family move together.

    python analysis/rq02_decision_accuracy/auto_da_size_table.py --out <dir> --cache <dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from analysis import grids as G  # noqa: E402
from analysis import style as S  # noqa: E402
from analysis.rq02_decision_accuracy.reliable_tasks import load_reliable  # noqa: E402
from analysis.rq02_decision_accuracy.scale_convergence import (  # noqa: E402
    OUT_ROOT, OVERALL, POOL, decisions, keep_cells, pairs_by_group, reliability)
from analysis.utils import SMALL_SIZES, benchmark_family, design_axes, finals, fixed_population, ladder_frame, variant  # noqa: E402

GATE_POOL = "predictivity"
OUT_DIR = OUT_ROOT / "pretraining" / GATE_POOL
SMALL_AXES = ("temperature (T=1 vs T=3)", "optimizer", "activation (XIELU vs SwiGLU)")
STEM = "da_size_table"


def scoring_of(kept: pd.DataFrame) -> np.ndarray:
    return np.where(kept["population"] == "bpb", "BPB",
                    kept["task"].map(lambda t: {"acc": "accuracy", "bbpb": "bBPB"}.get(variant(t)[1], "")))


def populations(k: pd.DataFrame) -> pd.DataFrame:
    k = pd.concat([k, k[k["scoring"] != "BPB"].assign(scoring="acc+bBPB")], ignore_index=True)
    line = ["axes", "scoring", "group"]
    sel = {a: set(load_reliable(OUT_DIR, "above_66_either", a)["task"]) for a in ("multi-axis", "mono-axis")}
    in_sel = [t in sel[a if g == OVERALL else "mono-axis"] for t, a, g in zip(k["task"], k["axes"], k["group"])]
    # paired: an accuracy task and its bBPB twin, both kept at the same (axes, group, size)
    ab = k[k["scoring"].isin(["accuracy", "bBPB"])]
    orig = ab["task"].str.removeprefix("bbpb_")
    both = ab.assign(orig=orig).groupby(["axes", "group", "size", "orig"])["scoring"].transform("nunique") == 2
    paired = ab[both.to_numpy()]
    return pd.concat([k.assign(pop="all"),
                      fixed_population(k, line, "size", "da").assign(pop="fixed"),
                      fixed_population(k[k["size"] != SMALL_SIZES[0]], line, "size", "da").assign(pop="fixed175"),
                      k[np.array(in_sel) & (k["scoring"] != "BPB")].assign(pop="sel66"),
                      paired.assign(pop="paired"),
                      fixed_population(paired, line, "size", "da").assign(pop="paired_fixed")], ignore_index=True)


def load_decisions(cache: Path) -> pd.DataFrame:
    f = cache / "decisions.pkl"            # the pool load takes minutes; the decision rows are all that is reused
    if f.is_file():
        return pd.read_pickle(f)
    df = ladder_frame(POOL)
    fin = finals(df)
    attrs = design_axes(df)
    groups = {"multi-axis": {OVERALL: pairs_by_group(attrs, "overall", "multi-axis")[OVERALL]},
              "mono-axis": {g: p for g, p in pairs_by_group(attrs, "transformation", "mono-axis").items() if g != "seed"}}
    ids = {c: str for c in ("task", "group", "size", "family_a", "family_b")}
    dec = pd.concat([decisions(fin.assign(frac=1.0), g, SMALL_SIZES, fin).astype(ids).assign(axes=a)
                     for a, g in groups.items()], ignore_index=True)
    cache.mkdir(parents=True, exist_ok=True)
    dec.to_pickle(f)
    return dec


def figure(table: pd.DataFrame, out: Path) -> None:
    mpl_rows = ["multi-axis", "mono-axis"]
    cols = ["accuracy", "bBPB", "BPB"]
    pops = {"all": ("All above chance", S.INK, "-"), "fixed": ("Fixed set 90M to 1B", S.SERIES[0], "--"),
            "sel66": ("Median DA at least 0.66", S.SERIES[1], ":")}
    d = table[table["group"] == OVERALL]
    fig, grid = plt.subplots(2, 3, figsize=(11, 6.2), sharey=True, sharex=True)
    x = np.arange(len(SMALL_SIZES))
    for i, ax_ in enumerate(mpl_rows):
        for j, sc in enumerate(cols):
            ax = grid[i, j]
            for p, (lab, c, ls) in pops.items():
                g = d[(d["axes"] == ax_) & (d["scoring"] == sc) & (d["pop"] == p)].set_index("size").reindex(SMALL_SIZES)
                if g["da"].notna().any():
                    ax.plot(x, g["da"], color=c, ls=ls, marker="o", ms=3.5, label=lab)
                    ax.fill_between(x, g["lo"], g["hi"], color=c, alpha=.12, lw=0)
            ax.axhline(.5, color=S.MUTED, lw=.6, ls=":")
            ax.set_xticks(x); ax.set_xticklabels(SMALL_SIZES); ax.grid(color=S.GRID, lw=.5); S.clean(ax)
            if i == 0:
                ax.set_title(sc, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"DA-size, {ax_} pairs")
            if i == 1:
                ax.set_xlabel("Proxy size")
    grid[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("DA-size against the 1.7B final per scoring rule; band = 95% cluster bootstrap "
                 "(configurations x task clusters, 1000 reps)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"{STEM}_figure.png", dpi=200)
    d[d["scoring"].isin(cols) & d["pop"].isin(list(pops))].to_csv(out / f"{STEM}_figure.csv", index=False)


def main(out: Path, cache: Path, n_boot: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    dec = load_decisions(cache)
    keys = ["axes", "task", "group", "size"]
    cells = pd.concat([reliability(d.drop(columns="axes")).assign(axes=a) for a, d in dec.groupby("axes")],
                      ignore_index=True)
    kept = pd.concat([keep_cells(c.drop(columns="axes"), GATE_POOL).assign(axes=a) for a, c in cells.groupby("axes")],
                     ignore_index=True)
    kept["scoring"] = scoring_of(kept)
    kept["cell"] = np.arange(len(kept))
    dec = dec.merge(kept[keys + ["cell", "scoring"]], on=keys)          # decisions behind the kept cells only

    rows = populations(kept)
    rkeys = ["scoring", "pop", "axes", "group", "size"]
    rows["row"] = rows.groupby(rkeys, sort=False).ngroup()
    R, C = rows["row"].max() + 1, len(kept)
    M = sparse.csr_matrix((np.ones(len(rows)), (rows["row"], rows["cell"])), shape=(R, C))

    fam = pd.Index(sorted(set(dec["family_a"]) | set(dec["family_b"])))
    fa, fb = fam.get_indexer(dec["family_a"]), fam.get_indexer(dec["family_b"])
    # task clusters: the (benchmark, language) twin cluster, or (sensitivity) the whole benchmark; a BPB language stays its own
    units = {"twin": kept["task"].map(G.base),
             "benchmark": kept["task"].map(lambda t: t if t.startswith("bpb_") else benchmark_family(G.base(t)))}
    cell, match = dec["cell"].to_numpy(), dec["match"].to_numpy(float)

    def stats(wf, wc, cc):
        pw = wf[fa] * wf[fb]
        num, den = np.bincount(cell, pw * match, C), np.bincount(cell, pw, C)
        da = np.divide(num, den, out=np.zeros(C), where=den > 0)
        cw = wc[cc] * (den > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return M @ (cw * da) / (M @ cw), M @ (wc[cc] * num) / (M @ (wc[cc] * den))

    codes = {u: pd.Index(sorted(set(v))).get_indexer(v) for u, v in units.items()}
    macro, pooled = stats(np.ones(len(fam)), np.ones(len(kept)), codes["twin"])
    boots = {}
    for u, cc in codes.items():
        rng = np.random.default_rng(0)
        boots[u] = np.array([stats(rng.poisson(1.0, len(fam)).astype(float),
                                   rng.poisson(1.0, cc.max() + 1).astype(float), cc)[0]
                             for _ in range(n_boot)])                # n_boot x R, task-mean DA
    boot = boots["twin"]
    rd = dec[["cell", "family_a", "family_b"]].merge(rows[["cell", "row"]], on="cell")
    pair_n = rd.drop_duplicates(["row", "family_a", "family_b"]).groupby("row").size()
    info = rows.groupby("row").agg(**{k: (k, "first") for k in rkeys}, n_tasks=("task", "nunique"),
                                   n_decisions=("n_comparable", "sum"), median_pairs_per_task=("n_comparable", "median"))
    table = info.assign(da=macro[info.index], pooled=pooled[info.index],
                        lo=np.nanpercentile(boot, 2.5, axis=0)[info.index],
                        hi=np.nanpercentile(boot, 97.5, axis=0)[info.index],
                        lo_benchmark=np.nanpercentile(boots["benchmark"], 2.5, axis=0)[info.index],
                        hi_benchmark=np.nanpercentile(boots["benchmark"], 97.5, axis=0)[info.index],
                        n_pairs_union=pair_n.reindex(info.index).to_numpy())
    table.to_csv(out / f"{STEM}_all.csv", index=False)

    chk = table[(table["group"] == OVERALL) & (table["scoring"] == "acc+bBPB")
                & (((table["axes"] == "mono-axis") & (table["pop"] == "sel66"))
                   | ((table["axes"] == "multi-axis") & (table["pop"] == "all")))]
    print("SELF-CHECK (expect mono sel66 da 0.642/0.609/0.633/0.602/0.640; multi all da 0.616.., pooled 0.584..)")
    print(chk[["axes", "pop", "size", "da", "pooled", "n_tasks"]].round(4).to_string())

    # (c) differences on one replicate's weights
    idx = {tuple(r[k] for k in rkeys): i for i, r in table.iterrows()}

    def ci(pm, _, **kw):         # pm: [(sign, row key), ...], one contrast read on both bootstrap units
        i, s = [idx[k] for _s, k in pm], np.array([_s for _s, _k in pm], float)
        d, e = boot[:, i] @ s, boots["benchmark"][:, i] @ s
        return dict(**kw, estimate=float(macro[i] @ s), lo=np.nanpercentile(d, 2.5),
                    hi=np.nanpercentile(d, 97.5), share_le_0=float(np.nanmean(d <= 0)),
                    lo_benchmark=np.nanpercentile(e, 2.5), hi_benchmark=np.nanpercentile(e, 97.5))

    def w(*pm):
        return pm
    diffs = []
    for pop, first in (("all", "90M"), ("fixed", "90M"), ("fixed175", "175M"), ("sel66", "90M"),
                       ("paired", "90M"), ("paired_fixed", "90M")):
        for ax_ in ("multi-axis", "mono-axis"):
            for sc in ("accuracy", "bBPB", "BPB", "acc+bBPB"):
                a, b = (sc, pop, ax_, OVERALL, "1B"), (sc, pop, ax_, OVERALL, first)
                if a in idx and b in idx:
                    diffs.append(ci(w((1, a), (-1, b)), None, contrast=f"1B - {first}", scoring=sc, pop=pop, axes=ax_))
            for s in SMALL_SIZES:
                a, b = ("accuracy", pop, ax_, OVERALL, s), ("bBPB", pop, ax_, OVERALL, s)
                if a in idx and b in idx:
                    diffs.append(ci(w((1, a), (-1, b)), None, contrast=f"accuracy - bBPB at {s}", scoring="",
                                    pop=pop, axes=ax_))
            k = [(sc, pop, ax_, OVERALL, s) for sc in ("accuracy", "bBPB") for s in ("1B", first)]
            if all(x in idx for x in k):
                diffs.append(ci(w((1, k[0]), (-1, k[1]), (-1, k[2]), (1, k[3])), None,
                                contrast=f"(1B - {first}) accuracy minus bBPB", scoring="", pop=pop, axes=ax_))
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(out / f"{STEM}_differences.csv", index=False)

    # (d) single-axis pairs per design axis and size, and the individual pairs of the three small axes
    mono = dec[dec["axes"] == "mono-axis"]
    counts = mono.drop_duplicates(["group", "size", "family_a", "family_b"]).groupby(["group", "size"]).size() \
        .unstack("size")[SMALL_SIZES]
    counts.to_csv(out / f"{STEM}_pairs_per_axis_mono.csv")
    per_pair = (mono[mono["group"].isin(SMALL_AXES)].groupby(["group", "family_a", "family_b", "scoring", "size"])
                .agg(share_tasks_agree=("match", "mean"), n_tasks=("task", "nunique")).reset_index())
    per_pair.to_csv(out / f"{STEM}_small_axes_individual_pairs.csv", index=False)

    fmt = lambda r: f"{r.da:.2f} [{r.lo:.2f}, {r.hi:.2f}] {int(r.n_tasks)}/{int(r.n_pairs_union)}/{r.median_pairs_per_task:g}"
    main_rows = table[(table["group"] == OVERALL) & (table["pop"] != "fixed175")].assign(entry=lambda t: t.apply(fmt, axis=1))
    wide = main_rows.pivot_table(index=["scoring", "pop", "axes"], columns="size", values="entry", aggfunc="first")[SMALL_SIZES]
    (out / f"{STEM}.md").write_text(wide.to_markdown())
    figure(table, out)
    pd.set_option("display.width", 250)
    print(wide.to_string())
    print(diffs.round(3).to_string())
    print(counts.to_string())
    ax_rows = table[table["group"].isin(SMALL_AXES) & table["pop"].isin(["all", "sel66"])]
    print(ax_rows[["scoring", "pop", "group", "size", "da", "pooled", "lo", "hi", "n_tasks", "n_pairs_union", "median_pairs_per_task"]].round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT_DIR / "arr")
    p.add_argument("--cache", type=Path, required=True, help="where decisions.pkl is kept")
    p.add_argument("--n-boot", type=int, default=1000)
    a = p.parse_args()
    main(a.out, a.cache, a.n_boot)
