"""Camera-ready intervals for the two token sentences of the paper's measurability section (04_analysis.tex, the
target-language tokens paragraph): the share of non-English cells above chance below 1e8 tokens of the task's
language (its row keeps the label "<= 1e8 tokens") against 1e10-1e11, and at 1e8-1e9 tokens the share at 90M against 1.7B, with the differences.

Cells: the `1904_ckpts` cell table `tokens_seen.py` writes (one (task, size, L, tenth), seed-1904 runs of every
build and ladder, 90M-1.7B, the gate's verdict at that tenth), non-English, with a token count. Interval: 95 %
cluster bootstrap over tasks (`review2_common.Boot`, one cluster, 1000 draws): a task's cells move together, and
the two shares of a difference share the draws.

    pretraining/predictivity_seeds/review/token_share_ci.csv   row, share, lo, hi, n_cells, n_tasks

    cd src/signal-and-noise && python analysis/rq00_chance_vs_train_tokens/review_token_share.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE.parents[1]), str(_HERE.parents[2])]

from analysis.rq02_decision_accuracy.review2_common import Boot, ci  # noqa: E402

DIR = _HERE / "pretraining" / "predictivity_seeds"


def main() -> None:
    c = pd.read_csv(DIR / "pass_prob_vs_train_tokens_by_benchmark_1904_ckpts.csv")
    c = c[(c["language"] != "en") & c["train_tokens"].notna()].reset_index(drop=True)
    c["above"] = c["above_chance"].astype(float)
    b = Boot(c, clusters=("task",))
    t = c["train_tokens"]
    mid = (t >= 1e8) & (t < 1e9)
    sel = {"<= 1e8 tokens": t < 1e8, "1e10-1e11 tokens": (t >= 1e10) & (t < 1e11),
           "1e8-1e9 tokens, 90M": mid & (c["model_size"] == "90M"), "1e8-1e9 tokens, 1.7B": mid & (c["model_size"] == "1.7B")}
    est = {k: b.ratio(m.to_numpy(), "above") for k, m in sel.items()}
    rows = [{"row": k, **ci(*est[k]), "n_cells": int(m.sum()), "n_tasks": c.loc[m, "task"].nunique()} for k, m in sel.items()]
    for hi, lo in (("1e10-1e11 tokens", "<= 1e8 tokens"), ("1e8-1e9 tokens, 1.7B", "1e8-1e9 tokens, 90M")):
        rows.append({"row": f"{hi} - {lo}", **ci(est[hi][0] - est[lo][0], est[hi][1] - est[lo][1])})
    out = pd.DataFrame(rows).rename(columns={"est": "share"})
    (DIR / "review").mkdir(exist_ok=True)
    out.to_csv(DIR / "review" / "token_share_ci.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
