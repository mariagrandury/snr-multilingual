"""ARR review (z9kP W1/Q1, Uas1 W2): what changes with scale on the six 3B configurations, under every reading of
decision accuracy the paper uses, not DA-size alone.

Families: the six seed-1904 3B configurations (`above_reference.DESIGNS["3B"]`), at every rung 90M-3B. Scoring:
benchmark accuracy (`rule == accuracy`) and per-language BPB. A decision is a design pair on one task (both pair
sets, `utils.pair_sets`); it agrees when the two orders have the same sign (a tie is a miss).

  gate          per rung, the accuracy tasks above chance (rule 1, `gate_mask`, the 3B column from the Wilson rule
                on the 3B runs)
  DA-ckpt       a rung's checkpoint at fraction f against the same rung's final
  DA-goal       a smaller rung's checkpoint at fraction f against a reference final, 1.7B and 3B on IDENTICAL
                decisions (f = 1 is DA-size), with the paired difference 3B - 1.7B

Accuracy is read on two populations fixed across rungs: `above chance at 1.7B and 3B` and `above chance at 3B only`
(the tasks scale makes measurable), and per-language BPB, which has no chance level. Checkpoints: the ten tenths (rule 3; `utils.CKPT_DA_EARLY_FRACS` and the final), each read with `utils.at_fraction` (nearest within 0.06 of f). Intervals: 95 %
bootstrap over tasks (N_BOOT draws, the same draws for the paired difference).

    review/scale_definitions_gate.csv      size, n_tasks, above, share, lo, hi (benchmark families resampled)
    review/scale_definitions_da.csv        definition, population, axes, size, reference, frac, da, lo, hi,
                                           n_decisions, n_tasks (+ diff_3B_minus_1.7B, lo, hi for DA-goal)

    cd src/signal-and-noise && python analysis/rq10_size_generalisation/review_scale_definitions.py \\
        --finals <finals.pkl> --frame <frame.pkl>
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
from analysis.rq10_size_generalisation.review_external_scale import family_weights  # noqa: E402
from analysis.utils import (ANALYSIS_SIZES, CKPT_DA_EARLY_FRACS, GRID_SEED, TARGET_SIZE, at_fraction, benchmark_family,  # noqa: E402
                            design_axes, pair_sets, passes_gate)

N_BOOT, SEED = 1000, 1904
SIZES = [*ANALYSIS_SIZES, T.REFERENCE]


def scores(df: pd.DataFrame) -> pd.DataFrame:
    """(task, family) x score, one size and checkpoint."""
    return df.pivot_table(index="task", columns="family", values="primary_score", aggfunc="first")


def agree(P: pd.DataFrame, R: pd.DataFrame, pairs: list) -> pd.DataFrame:
    """Per task: decisions where both sides have scores, and how many agree."""
    tasks = P.index.intersection(R.index)
    n, a = np.zeros(len(tasks)), np.zeros(len(tasks))
    for x, y in pairs:
        if not {x, y} <= set(P.columns) & set(R.columns):
            continue
        p = np.sign(P.loc[tasks, x] - P.loc[tasks, y]).to_numpy()
        r = np.sign(R.loc[tasks, x] - R.loc[tasks, y]).to_numpy()
        ok = ~(np.isnan(p) | np.isnan(r))
        n += ok
        a += ok & (p * r > 0)
    return pd.DataFrame({"n": n, "a": a}, index=tasks).query("n > 0")


def boot(c: pd.DataFrame, rng, others: list[pd.DataFrame] = ()) -> tuple:
    """DA and its task bootstrap, plus the same draws applied to `others` (indexed like c)."""
    idx = rng.integers(0, len(c), size=(N_BOOT, len(c)))
    da = lambda t, i: t["a"].to_numpy()[i].sum(1) / t["n"].to_numpy()[i].sum(1)  # noqa: E731
    return c["a"].sum() / c["n"].sum(), da(c, idx), [da(o, idx) for o in others]


def main(finals_pkl: Path, frame_pkl: Path) -> None:
    fin, rule, mask, *_, three = T.setup(finals_pkl)
    fr = pd.read_pickle(frame_pkl)
    fr = fr[(fr["seed"] == GRID_SEED) & fr["family"].isin(three)]
    fr = fr.assign(rule=fr["task"].map(rule))[lambda x: x["rule"].isin(["accuracy", "bpb"])]
    sets = pair_sets(design_axes(fin[(fin["seed"] == GRID_SEED) & fin["family"].isin(three)]))
    sets = {"all pairs": sets["multi-axis"], "single-axis": sets["mono-axis"]}
    acc = sorted(fr.loc[fr["rule"] == "accuracy", "task"].unique())
    at17, at3 = passes_gate(mask, acc, TARGET_SIZE), passes_gate(mask, acc, T.REFERENCE)
    pops = {"above chance at 1.7B and 3B": set(at17.index[at17 & at3]),
            "above chance at 3B only": set(at3.index[at3 & ~at17]),
            "per-language BPB": set(fr.loc[fr["rule"] == "bpb", "task"])}
    W = family_weights(pd.Series([benchmark_family(t) for t in acc]))
    gate = pd.DataFrame([{"size": s, "n_tasks": len(acc), "above": int((a := passes_gate(mask, acc, s).reindex(acc).to_numpy(bool)).sum()),
                          **dict(zip(("lo", "hi"), np.percentile(W @ a / W.sum(1), [2.5, 97.5])))} for s in SIZES])
    gate.insert(3, "share", gate["above"] / gate["n_tasks"])
    gate.to_csv(T.OUT / "scale_definitions_gate.csv", index=False)
    print(gate.to_string(index=False))

    rng = np.random.default_rng(SEED)
    final = {s: fr[(fr["size"] == s) & (fr["frac"] > .99)] for s in SIZES}
    rows = []
    for pop, tasks in pops.items():
        for axes, pairs in sets.items():
            for s in SIZES:
                g = fr[(fr["size"] == s) & fr["task"].isin(tasks)]
                F = scores(final[s][final[s]["task"].isin(tasks)])
                for f in CKPT_DA_EARLY_FRACS:                       # DA-ckpt
                    c = agree(scores(at_fraction(g, f)), F, pairs)
                    if len(c):
                        da, b, _ = boot(c, rng)
                        rows.append({"definition": "DA-ckpt", "population": pop, "axes": axes, "size": s, "reference": s,
                                     "frac": f, "da": da, "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5),
                                     "n_decisions": int(c["n"].sum()), "n_tasks": len(c)})
                if s in (TARGET_SIZE, T.REFERENCE):
                    continue
                R17 = scores(final[TARGET_SIZE][final[TARGET_SIZE]["task"].isin(tasks)])
                R3 = scores(final[T.REFERENCE][final[T.REFERENCE]["task"].isin(tasks)])
                for f in (*CKPT_DA_EARLY_FRACS, 1.0):               # DA-goal, f = 1 is DA-size
                    P = scores(at_fraction(g, f)) if f < 1 else F
                    c17, c3 = agree(P, R17, pairs), agree(P, R3, pairs)
                    common = c17.index.intersection(c3.index)
                    if not len(common):
                        continue
                    c17, c3 = c17.loc[common], c3.loc[common]
                    d3, b3, (b17,) = boot(c3, rng, [c17])
                    d17 = c17["a"].sum() / c17["n"].sum()
                    for ref, da, b in ((TARGET_SIZE, d17, b17), (T.REFERENCE, d3, b3)):
                        rows.append({"definition": "DA-size" if f == 1 else "DA-goal", "population": pop, "axes": axes,
                                     "size": s, "reference": ref, "frac": f, "da": da, "lo": np.percentile(b, 2.5),
                                     "hi": np.percentile(b, 97.5), "n_decisions": int(c3["n"].sum()), "n_tasks": len(common),
                                     "diff_3B_minus_1.7B": d3 - d17, "diff_lo": np.percentile(b3 - b17, 2.5),
                                     "diff_hi": np.percentile(b3 - b17, 97.5)})
    t = pd.DataFrame(rows)
    t.to_csv(T.OUT / "scale_definitions_da.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--finals", type=Path, required=True, help="finals(ladder_frame('predictivity_seeds', above_reference=True))")
    ap.add_argument("--frame", type=Path, required=True, help="ladder_frame('predictivity_seeds', above_reference=True), every checkpoint")
    a = ap.parse_args()
    main(a.finals, a.frame)
