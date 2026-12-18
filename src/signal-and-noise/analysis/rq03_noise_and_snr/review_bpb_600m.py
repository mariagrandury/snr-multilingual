"""Camera-ready intervals for the 600M per-language BPB example of the paper's anticipation section
(04_analysis.tex): the median checkpoint noise relative to the mean score (`noise_rel_std`) and the median
relative-standard-deviation SNR (`snr_rel_std`) at 600M, per-language BPB (the 50 `bpb_<language>` tasks,
`bpb_macro` left out, rule 7) against the accuracy-scored benchmark tasks (neither BPB, nor a bBPB twin, nor a
cross-language aggregate such as the training loss).

Read from `run_apertus_snr_variants.py`'s per-task table (`snr_variants_per_task.csv`, pool `predictivity`, gated:
a task at chance at 600M has no value). Interval: 95 % percentile bootstrap of the median over tasks
(`utils.bootstrap_band`, `stat=np.median`).

    pretraining/predictivity/review/bpb_600m_snr_ci.csv   scoring, column, median, lo, hi, n_tasks

    cd src/signal-and-noise && python analysis/rq03_noise_and_snr/review_bpb_600m.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE.parents[1]), str(_HERE.parents[2])]

from analysis.utils import LANGUAGE_AGGREGATES, assign_language, bootstrap_band  # noqa: E402

DIR = _HERE / "pretraining" / "predictivity"
COLS = ["noise_rel_std_600M", "snr_rel_std_600M"]


def main() -> None:
    d = pd.read_csv(DIR / "snr_variants_per_task.csv").set_index("task")[COLS]
    d = d[~d.index.map(assign_language).isin(LANGUAGE_AGGREGATES)]          # rule 7: bpb_macro, train_loss
    bpb = d.index.str.startswith("bpb_")
    acc = ~d.index.str.startswith(("bpb_", "bbpb_"))
    rows = []
    for scoring, m in (("per-language BPB", bpb), ("accuracy", acc)):
        for c in COLS:
            v = d.loc[m, c].dropna()
            rows.append({"scoring": scoring, "column": c, "median": v.median(),
                         **dict(zip(("lo", "hi"), bootstrap_band(v, stat=np.median))), "n_tasks": len(v)})
    out = pd.DataFrame(rows)
    (DIR / "review").mkdir(exist_ok=True)
    out.to_csv(DIR / "review" / "bpb_600m_snr_ci.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
