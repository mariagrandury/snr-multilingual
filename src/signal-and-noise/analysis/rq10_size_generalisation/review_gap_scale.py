"""ARR review (Uas1 W2, z9kP W1/Q1; paper App. G `tab:generalisation`): do the gaps between configurations grow
with scale, so that a larger reference faces clearer decisions?

Accuracy only (rule == accuracy), seed-1904 design pairs (`utils.pair_sets`), finals. Gap = |score_a - score_b| of
one design pair on one task, in accuracy points.

  3B block   the six 3B configurations (`above_reference.DESIGNS["3B"]`); tasks above chance at EVERY rung 90M-3B
             (rule 1, `gate_mask`'s 3B column from the 3B runs), the (task, pair) decisions read at every rung, so one
             set of decisions runs along the line. Median gap per rung and the ratio 3B / 1.7B of the two medians,
             with the two bootstraps of `boot` (N_BOOT draws).
  ladder     the seed-1904 families with a final at every rung 90M-1.7B (`review_scale_trend.setup`), tasks above
             chance at every rung, decisions read at every rung; growth per doubling of non-embedding size =
             2^b - 1, b the OLS slope of log2(median gap) on log2(size), both bootstraps.
  seed SD    the replicate-seed SD at 175M, 600M and 1B (`seed_table`'s per-size SD), median over the ladder tasks
             above chance at all three sizes with an SD at all three; beside it the median gap over that SD
             (ladder decisions on the same tasks).
  predicted  the DA a gap distribution implies: the DA-by-z curve of the ladder decisions to 1.7B (proxies 90M-1B,
             z = |gap at 1.7B| / (sqrt 2 s), s the family-pooled seed SD, bins Z_BINS) read at the 3B block's z at
             1.7B and at 3B on its fixed decisions; the predicted change is the difference of the two means (task
             and two-way bootstraps of the 3B decisions, curve held fixed).

    review/gap_scale.csv   block, axes, quantity, size, value, lo, hi (tasks resampled), lo_two_way, hi_two_way
                           (tasks x configurations), n_tasks, n_decisions

    cd src/signal-and-noise && python analysis/rq10_size_generalisation/review_gap_scale.py --finals <finals.pkl>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO), str(_REPO.parent)]

from analysis.rq10_size_generalisation import review_scale_trend as T  # noqa: E402
from analysis.utils import ANALYSIS_SIZES, GRID_SEED, NON_EMB, TARGET_SIZE, design_axes, pair_sets, passes_gate  # noqa: E402

N_BOOT, SEED = 1000, 1904
Z_BINS = [0, 1, 2, 3, np.inf]
SD_SIZES = ("175M", "600M", "1B")


def gaps(grid: pd.DataFrame, fams: list, tasks, sizes: list) -> dict[str, pd.DataFrame]:
    """Per pair set: (task, pair) x size table of |delta| in points, the decisions read at every size."""
    g = grid[grid["family"].isin(fams) & grid["task"].isin(tasks)]
    sets = pair_sets(design_axes(g))
    W = g.pivot_table(index="task", columns=["size", "family"], values="primary_score")
    out = {}
    for axes in ("multi-axis", "mono-axis"):
        pairs = sets[axes]
        cols = {s: pd.DataFrame({f"{a}|{b}": (W[s][a] - W[s][b]).abs() * 100 for a, b in pairs}).stack()
                for s in sizes}
        out[axes] = pd.DataFrame(cols).dropna().rename_axis(["task", "pair"])
    return out


def wmedian(v: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return v[o][np.searchsorted(c, c[-1] / 2)]


def boot(D: pd.DataFrame, stat, rng, fams: list) -> dict[str, np.ndarray]:
    """`stat(V, w)` under N_BOOT weight draws: tasks only (multinomial task counts), and two-way (task counts times
    the counts of the decision's two configurations, `review_scale_trend`'s cluster convention, families resampled)."""
    t = pd.factorize(D.index.get_level_values("task"))[0]
    fi = {f: i for i, f in enumerate(fams)}
    ab = D.index.get_level_values("pair").str.split("|")
    a, b = np.array([fi[x[0]] for x in ab]), np.array([fi[x[1]] for x in ab])
    V, out = D.to_numpy(), {"tasks": [], "two_way": []}
    for _ in range(N_BOOT):
        wt = np.bincount(rng.integers(0, t.max() + 1, t.max() + 1), minlength=t.max() + 1)[t].astype(float)
        wf = np.bincount(rng.integers(0, len(fams), len(fams)), minlength=len(fams))
        out["tasks"].append(stat(V, wt))
        if (w := wt * wf[a] * wf[b]).sum():
            out["two_way"].append(stat(V, w))
    return {k: np.array(v) for k, v in out.items()}


def band(b: dict) -> dict:
    return {"lo": np.percentile(b["tasks"], 2.5), "hi": np.percentile(b["tasks"], 97.5),
            "lo_two_way": np.percentile(b["two_way"], 2.5), "hi_two_way": np.percentile(b["two_way"], 97.5)}


def main(finals_pkl: Path | None) -> None:
    fin, rule, mask, per_size, _, fsd, grid, _, _, ladder, three = T.setup(finals_pkl)
    acc = rule.index[rule == "accuracy"]
    rng, rows = np.random.default_rng(SEED), []
    row = lambda **k: rows.append(k)  # noqa: E731

    # 3B block: median gap per rung and the 3B / 1.7B ratio
    sizes3 = [*ANALYSIS_SIZES, T.REFERENCE]
    t3 = acc[passes_gate(mask, acc, *sizes3).to_numpy()]
    G3 = gaps(grid, three, t3, sizes3)
    for axes, D in G3.items():
        n_t, n_d = D.index.get_level_values("task").nunique(), len(D)
        for s in sizes3:
            b = boot(D[[s]], lambda v, w: wmedian(v[:, 0], w), rng, three)
            row(block="3B", axes=axes, quantity="median gap (points)", size=s, value=D[s].median(), **band(b),
                n_tasks=n_t, n_decisions=n_d)
        b = boot(D[[TARGET_SIZE, T.REFERENCE]], lambda v, w: wmedian(v[:, 1], w) / wmedian(v[:, 0], w), rng, three)
        row(block="3B", axes=axes, quantity="median gap ratio 3B / 1.7B", size="3B / 1.7B",
            value=D[T.REFERENCE].median() / D[TARGET_SIZE].median(), **band(b), n_tasks=n_t, n_decisions=n_d)

    # ladder: growth of the median gap per doubling of size
    tl = acc[passes_gate(mask, acc, *ANALYSIS_SIZES).to_numpy()]
    GL = gaps(grid, ladder, tl, list(ANALYSIS_SIZES))
    x = np.log2([NON_EMB[s] for s in ANALYSIS_SIZES])
    growth = lambda v, w: 2 ** np.polyfit(x, np.log2([wmedian(c, w) for c in v.T]), 1)[0] - 1  # noqa: E731
    for axes, D in GL.items():
        n_t, n_d = D.index.get_level_values("task").nunique(), len(D)
        for s in ANALYSIS_SIZES:
            row(block="ladder", axes=axes, quantity="median gap (points)", size=s, value=D[s].median(),
                lo=np.nan, hi=np.nan, n_tasks=n_t, n_decisions=n_d)
        row(block="ladder", axes=axes, quantity="median gap growth per doubling of size", size="90M-1.7B",
            value=growth(D.to_numpy(), np.ones(len(D))), **band(boot(D, growth, rng, ladder)), n_tasks=n_t, n_decisions=n_d)

    # seed SD at 175M / 600M / 1B and the gap in units of it
    sd = per_size.unstack("size")[list(SD_SIZES)].reindex(acc[passes_gate(mask, acc, *SD_SIZES).to_numpy()]).dropna()
    Gs = gaps(grid, ladder, sd.index, list(SD_SIZES))
    for s in SD_SIZES:
        row(block="ladder", axes="", quantity="median seed SD (points)", size=s, value=100 * sd[s].median(),
            lo=np.nan, hi=np.nan, n_tasks=len(sd), n_decisions=np.nan)
        for axes, D in Gs.items():
            z = D[s] / (100 * sd[s].reindex(D.index.get_level_values("task")).to_numpy())
            row(block="ladder", axes=axes, quantity="median gap / seed SD", size=s, value=z.median(),
                lo=np.nan, hi=np.nan, n_tasks=D.index.get_level_values("task").nunique(), n_decisions=len(D))

    # the DA the 3B block's gaps predict at 1.7B and at 3B
    d = T.decisions(fin, rule, fsd, mask, ladder, [TARGET_SIZE])
    d = d[(d["rule"] == "accuracy")].dropna(subset=["z"])
    for axes, D in G3.items():
        c = d[d["axes"] == axes]
        curve = c.groupby(pd.cut(c["z"], Z_BINS, right=False), observed=True)["agree"].mean().to_numpy()
        s = 100 * np.sqrt(2) * fsd.reindex(D.index.get_level_values("task")).to_numpy()
        Z = pd.DataFrame({k: D[k].to_numpy() / s for k in (TARGET_SIZE, T.REFERENCE)}, index=D.index).dropna()
        pred = lambda v, w: w @ curve[np.digitize(v, Z_BINS[1:-1])] / w.sum()  # noqa: E731
        p = pred(Z.to_numpy(), np.ones(len(Z)))
        b = boot(Z, lambda v, w: np.diff(pred(v, w))[0], rng, three)
        for k, val in zip((TARGET_SIZE, T.REFERENCE), p):
            row(block="3B", axes=axes, quantity="DA predicted by the gaps", size=k, value=val, lo=np.nan, hi=np.nan,
                n_tasks=Z.index.get_level_values("task").nunique(), n_decisions=len(Z))
        row(block="3B", axes=axes, quantity="DA predicted by the gaps, 3B - 1.7B", size="3B - 1.7B", value=p[1] - p[0],
            **band(b), n_tasks=Z.index.get_level_values("task").nunique(), n_decisions=len(Z))

    t = pd.DataFrame(rows)
    t.to_csv(T.OUT / "gap_scale.csv", index=False)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--finals", type=Path, help="a pickle of finals(ladder_frame('predictivity_seeds', above_reference=True))")
    main(ap.parse_args().finals)
