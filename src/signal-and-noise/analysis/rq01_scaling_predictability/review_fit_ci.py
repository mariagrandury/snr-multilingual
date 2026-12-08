"""Camera-ready intervals for the scaling-predictability sentences of the paper (04_analysis.tex, the R² paragraph
of the measurability section; also the 600M per-language BPB example of the anticipation section).

Read from the tables on disk, nothing refitted: `regimes.py`'s per-task table (`scaling_regimes.csv`: one row per
task, its median size-fit R² over its language settings, its regime; the bBPB twins left out, as the paper's
419 accuracy and BPB tasks) and `analyze.py`'s fits (`rq1_fits.csv`). Rows:

  median R², tasks             median over the 419 tasks of the per-task size-fit R²
  median R², per-language BPB  median over the 50 per-language BPB tasks of the median R² of their size fits
                               (every fit in rq1_fits.csv, 106 over 50 languages)
  median R², <family>          the same over the tasks of each reformulated letter-format family
  share predictable across both  share of the 419 tasks in that regime (R² >= 0.5 on both fits)

Interval: 95 % percentile bootstrap over tasks (`utils.bootstrap_band`, `stat=np.median` for the medians).

    pretraining/predictivity_seeds/review/fit_ci.csv   row, value, lo, hi, n_tasks

    cd src/signal-and-noise && python analysis/rq01_scaling_predictability/review_fit_ci.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE.parents[1]), str(_HERE.parents[2])]

from analysis.utils import bootstrap_band  # noqa: E402

DIR = _HERE / "pretraining" / "predictivity_seeds"
RF = ["rf_belebele", "rf_global_mmlu_full", "rf_include_base_44", "rfgm_include_base_44"]


def row(name: str, v: pd.Series, stat=np.median) -> dict:
    v = v.dropna()
    return {"row": name, "value": stat(v.to_numpy()), **dict(zip(("lo", "hi"), bootstrap_band(v, stat=stat))), "n_tasks": len(v)}


def main() -> None:
    t = pd.read_csv(DIR / "scaling_regimes.csv")
    t = t[~t["family"].str.startswith("bbpb_")]
    fits = pd.read_csv(DIR / "rq1_fits.csv")
    bpb = fits[fits["family"] == "bpb"].groupby("task")["r2"].median()
    rows = [row("median R², tasks", t["r2_size"]), row("median R², per-language BPB", bpb)]
    rows += [row(f"median R², {f}", t.loc[t["family"] == f, "r2_size"]) for f in RF]
    rows.append(row("share predictable across both", (t["regime"] == "predictable across both").astype(float), np.mean))
    out = pd.DataFrame(rows)
    (DIR / "review").mkdir(exist_ok=True)
    out.to_csv(DIR / "review" / "fit_ci.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
