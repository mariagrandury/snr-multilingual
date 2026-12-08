"""Camera-ready intervals for the DA-ckpt and DA-goal lines the paper quotes (04_analysis.tex: within-model
training agreement and target agreement, Figure 2b-c; the 600M per-language BPB example of the anticipation
section).

Nothing recomputed: `by_L._summary` (the reduction behind every early-small figure, which carries `lo`/`hi`, the
95 % bootstrap over the tasks of a point) applied to the pooled per-task tables `by_L.py` writes, on the
populations the figures draw:

  paper figure   DA-ckpt and DA-goal, accuracy (`all benchmarks`), mono-axis pairs, the tasks reliable on either
                 axis at 0.66 (`above_66_either`): rq2_da_all_above_66_either_transformation_mono_axis
  BPB            DA-goal of per-language BPB (`bpb`), multi-axis pairs, every task (the `_with_bpb` figure)

    pretraining/predictivity/review/early_small_da_all_ci_both_axes.csv
        population, reading, axes, group, proxy_size, frac, chinchilla, da, lo, hi, tasks, median_pairs

    cd src/signal-and-noise && python analysis/rq02_decision_accuracy/review_early_small_ci.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE.parents[1]), str(_HERE.parents[2])]

from analysis.rq02_decision_accuracy.by_L import READINGS, _summary  # noqa: E402
from analysis.rq02_decision_accuracy.reliable_tasks import load_reliable  # noqa: E402
from analysis.utils import AXES_SUFFIX  # noqa: E402

POOL = "predictivity"
DIR = _HERE / "pretraining" / POOL
RUNS = (("paper figure", "mono-axis", "above_66_either", "all benchmarks", ("ckpt", "goal")),
        ("BPB", "multi-axis", None, "bpb", ("goal",)))


def main() -> None:
    rows = []
    for pop, axes, filt, group, readings in RUNS:
        t = pd.read_csv(DIR / f"da_all_pooled_per_task{AXES_SUFFIX[axes]}.csv")
        if filt:
            t = t[t["task"].isin(load_reliable(DIR, filt, axes)["task"])]
        for name in readings:
            s = _summary(POOL, t, [], READINGS[name])
            rows.append(s[s["group"] == group].assign(population=pop, reading=f"DA-{name}", axes=axes))
    out = pd.concat(rows, ignore_index=True)[["population", "reading", "axes", "group", "proxy_size", "frac", "chinchilla",
                                              "da", "lo", "hi", "tasks", "median_pairs"]]
    (DIR / "review").mkdir(exist_ok=True)
    out.to_csv(DIR / "review" / "early_small_da_all_ci_both_axes.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
