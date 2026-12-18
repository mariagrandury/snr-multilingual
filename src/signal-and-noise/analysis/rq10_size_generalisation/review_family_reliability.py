"""ARR review (Uas1 W2, z9kP Q1): which benchmark families stay reliable at every scale we test?

Per benchmark family, accuracy DA-size (decisions pooled over the family's tasks) minus the DA of every
benchmark, per (proxy p, reference r) cell, then averaged over cells:
  ladder block  r = 1.7B, p in 90M-1B: 5 cells (the paper's reference);
  3B block      r = 3B, p in 90M-1.7B: 6 cells.
The decisions are `review_scale_trend.decisions` (same gate, rule 5, pair sets and families as
`scale_trend_da_size_both_axes.csv`, whose all-benchmark DA this table's baseline reproduces). The
interval resamples the family's tasks (N_BOOT draws), the baseline held fixed. Families with fewer
than MIN_TASKS tasks are left out.

Public models: the same family's DA on the J2 rung (ii) decisions of `review_external_scale` (4-8B
against 27-70B, release checkpoints, accuracy), against that rung's DA over every task. Point
estimates: a family has 4-13 public tasks.

    family_reliability_da_size_both_axes.csv   block, axes, family, n_tasks, n_cells, cells_above,
                                               mean_diff, lo, hi, da_min, da_max
    family_reliability_public.csv              family, n_tasks, da, da_all

    cd src/signal-and-noise && python analysis/rq10_size_generalisation/review_family_reliability.py --finals <finals.pkl>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO), str(_REPO.parent)]

from analysis import grids as G  # noqa: E402
from analysis.rq10_size_generalisation import review_external_scale as X  # noqa: E402
from analysis.rq10_size_generalisation import review_scale_trend as T  # noqa: E402
from analysis.utils import TARGET_SIZE, benchmark_family  # noqa: E402

N_BOOT, MIN_TASKS, SEED = 1000, 5, 1904


def family(task: str) -> str:
    return G.base(benchmark_family(task))


def family_rows(d: pd.DataFrame, rng) -> list[dict]:
    """Per family: DA minus the all-benchmark DA per (p, r) cell, averaged over cells, with a task bootstrap."""
    base = d.groupby(["size", "ref"], observed=True)["agree"].mean()
    cnt = d.groupby(["family", "task", "size", "ref"], observed=True)["agree"].agg(["sum", "count"])
    rows = []
    for fam, g in cnt.groupby(level="family"):
        g = g.droplevel("family")
        tasks = g.index.get_level_values("task").unique()
        if len(tasks) < MIN_TASKS:
            continue
        da = g.groupby(level=["size", "ref"], observed=True).sum().pipe(lambda s: s["sum"] / s["count"])
        diff = da - base.reindex(da.index)
        boot = []
        for _ in range(N_BOOT):
            s = g.loc[rng.choice(tasks, len(tasks))].groupby(level=["size", "ref"], observed=True).sum()
            boot.append((s["sum"] / s["count"] - base.reindex(s.index)).mean())
        rows.append({"family": fam, "n_tasks": len(tasks), "n_cells": len(diff), "cells_above": int((diff > 0).sum()),
                     "mean_diff": diff.mean(), "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5),
                     "da_min": da.min(), "da_max": da.max()})
    return rows


def main(finals_pkl: Path | None) -> None:
    T.OUT.mkdir(parents=True, exist_ok=True)
    fin, rule, mask, _, _, fsd, *_, ladder, three = T.setup(finals_pkl)
    rng = np.random.default_rng(SEED)
    rows = []
    for block, fams, refs in (("ladder", ladder, [TARGET_SIZE]), ("3B", three, [T.REFERENCE])):
        d = T.decisions(fin, rule, fsd, mask, fams, refs)
        d = d[d["rule"] == "accuracy"].astype({"task": str})
        d["family"] = d["task"].map(family)
        for axes, x in d.groupby("axes", observed=True):
            rows += [r | {"block": block, "axes": axes} for r in family_rows(x, rng)]
    t = pd.DataFrame(rows).sort_values(["block", "axes", "mean_diff"], ascending=[True, True, False])
    t = t[["block", "axes", "family", "n_tasks", "n_cells", "cells_above", "mean_diff", "lo", "hi", "da_min", "da_max"]]
    t.to_csv(T.OUT / "family_reliability_da_size_both_axes.csv", index=False)
    print(t.round(3).to_string(index=False))

    p = X.decisions(X.released("release"))
    p = p[p["rung"] == list(X.RUNGS)[1]].assign(family=lambda z: z["task"].map(family))
    pub = (p.groupby("family").agg(n_tasks=("task", "nunique"), da=("agree", "mean")).reset_index()
           .assign(da_all=p["agree"].mean()).sort_values("da", ascending=False))
    pub.to_csv(T.OUT / "family_reliability_public.csv", index=False)
    print(pub.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--finals", type=Path, help="a pickle of finals(ladder_frame('predictivity_seeds', above_reference=True))")
    main(ap.parse_args().finals)
