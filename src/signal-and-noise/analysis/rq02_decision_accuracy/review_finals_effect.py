"""ARR review (ledger I3, camera-ready "utils.finals returns non-final bBPB rows"): how much does it move the paper's
DA-size table that `utils.finals` keeps a run's last scored checkpoint even where the bBPB store stopped before the
end of the run (frac <= 0.99)?

Runs `auto_da_size_table.main` twice on the same finals, as they are and with `frac > 0.99`, and compares the
point estimates of every row of the overall group (`da` = task mean, `pooled`, `n_tasks`). The finals are the
review pickle (predictivity_seeds with the 3B rung), the 3B rung dropped, which is `finals(ladder_frame(POOL))`.
Bootstrap intervals are not compared (2 draws, point estimates only).

    review/finals_effect.csv                 scoring, pop, axes, size, da_as_is, da_final_only, da_diff,
                                             pooled_as_is, pooled_final_only, pooled_diff, n_tasks_as_is, n_tasks_final_only
    review/finals_effect_nonfinal_rows.csv   model, size, n_rows, last_frac: the rows `finals` returns before the end

    cd src/signal-and-noise && python analysis/rq02_decision_accuracy/review_finals_effect.py --finals <finals.pkl>
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[3])]

from analysis.rq02_decision_accuracy import auto_da_size_table as A  # noqa: E402
from analysis.rq02_decision_accuracy.scale_convergence import OVERALL  # noqa: E402
from analysis.utils import ladder_frame  # noqa: E402

OUT = A.OUT_DIR / "review"
KEYS = ["scoring", "pop", "axes", "size"]


def table(fin: pd.DataFrame, tmp: Path) -> pd.DataFrame:
    """auto_da_size_table's overall rows on these finals (its loader reads them instead of the pool)."""
    A.ladder_frame, A.finals = (lambda pool: fin), (lambda df: df)
    A.main(tmp / "out", tmp / "cache", n_boot=2)
    t = pd.read_csv(tmp / "out" / f"{A.STEM}_all.csv")
    return t[t["group"] == OVERALL].set_index(KEYS)[["da", "pooled", "n_tasks"]]


def main(finals_pkl: Path | None) -> None:
    fin = pd.read_pickle(finals_pkl) if finals_pkl else A.finals(ladder_frame(A.POOL, above_reference=True))
    fin = fin[fin["size"] != "3B"]
    late = fin[fin["frac"] <= .99]
    (late.groupby(["model", "size"]).agg(n_rows=("task", "size"), last_frac=("frac", "min")).reset_index()
     .to_csv(OUT / "finals_effect_nonfinal_rows.csv", index=False))
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        t0, t1 = table(fin, Path(a)), table(fin[fin["frac"] > .99], Path(b))
    t = t0.join(t1, lsuffix="_as_is", rsuffix="_final_only", how="outer")
    for c in ("da", "pooled"):
        t[f"{c}_diff"] = t[f"{c}_final_only"] - t[f"{c}_as_is"]
    t = t[[f"{c}_{s}" for c in ("da", "pooled") for s in ("as_is", "final_only", "diff")]
          + ["n_tasks_as_is", "n_tasks_final_only"]].reset_index()
    t.to_csv(OUT / "finals_effect.csv", index=False)
    print(f"{len(late)} non-final rows in {late['model'].nunique()} runs")
    print(t.assign(abs_diff=t["da_diff"].abs(), dn=t["n_tasks_final_only"] - t["n_tasks_as_is"]).groupby(["scoring", "pop"])
          .agg(max_abs_da_diff=("abs_diff", "max"), max_task_change=("dn", lambda s: s.abs().max())).to_string())
    print(t.loc[t["da_diff"].abs().idxmax()].to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--finals", type=Path, help="a pickle of finals(ladder_frame('predictivity_seeds', above_reference=True))")
    main(ap.parse_args().finals)
