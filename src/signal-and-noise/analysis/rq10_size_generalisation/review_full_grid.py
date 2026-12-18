"""ARR review (Uas1 W2, z9kP W1/Q1; ledger L22 and L24): the 1.7B and 3B references compared under every DA
reading, on identical decisions, at a fixed proxy and at a fixed proxy-to-reference size ratio.

Families: the six seed-1904 3B configurations (`above_reference.DESIGNS["3B"]`). Scorings: benchmark accuracy,
the bBPB twins and per-language BPB (`auto_reference_noise.rule_of`), never pooled. A decision is a design pair on
one task (both pair sets, `utils.pair_sets`); it agrees when the proxy and reference orders have the same sign (a
tie on either side is a miss, as in `review_scale_definitions.agree`). Accuracy is gated (rule 1, `gate_mask`, the
3B column from the Wilson rule on the 3B runs) at the proxy and at the reference; bBPB and BPB have no chance level.
A decision counts only where all the scores it compares exist, so both columns of a row read the same decisions
(A-L30 has no bBPB at 3B, so the bBPB rows are the five other families).

  full_grid     proxies 90M-1B pooled, against the 1.7B and the 3B final.
                DA-size   the proxy final;
                DA-target the proxy checkpoint at each evaluated tenth, 10-90 % of its run (rule 3, `utils.CKPT_DA_EARLY_FRACS`,
                          `utils.at_fraction`), pooled;
                DA-ckpt   the reference rung's own 90 % checkpoint against its final (no proxy).
                tasks `shared`: accuracy above chance at 1.7B and at 3B (identical decisions, paired difference);
                `each reference`: above chance at that reference only (two task sets, no difference); `shared,
                gate at reference only`: the proxy gate dropped (the population of `scale_definitions_da.csv`).
                `full ladder`: every seed-1904 family with a final at every rung 90M-1.7B, against 1.7B, DA-size.
  matched_ratio (1B, 600M, 350M, 175M, 90M) -> 1.7B against (1.7B, 1B, 600M, 350M, 175M) -> 3B, size ratios
                1.7/2.8/4.9/9.7/18.9 against 1.8/3.0/5.0/8.6/17.1; per rung the accuracy tasks above chance at both
                proxies and both references, the same pairs on both sides; pooled over the five rungs and per rung.

Intervals: 95 % bootstrap over tasks (N_BOOT draws, the same draws for both columns and their difference). The six
configurations are not resampled, so these intervals leave out the design-pair variation.

    review/full_grid_3b_vs_1.7B.csv        definition, scoring, tasks, axes, da_1.7B, lo_1.7B, hi_1.7B, da_3B,
                                           lo_3B, hi_3B, diff, diff_lo, diff_hi, n_decisions, n_tasks
    review/matched_ratio_3b_vs_1.7B.csv    definition, scoring, rung, axes, the same columns

    cd src/signal-and-noise && python analysis/rq10_size_generalisation/review_full_grid.py \\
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
from analysis.rq10_size_generalisation.review_scale_definitions import scores  # noqa: E402
from analysis.utils import ANALYSIS_SIZES, CKPT_DA_EARLY_FRACS, GRID_SEED, TARGET_SIZE, at_fraction, design_axes, pair_sets, passes_gate  # noqa: E402

N_BOOT, SEED = 1000, 1904
R3 = T.REFERENCE
PROXIES = [s for s in ANALYSIS_SIZES if s != TARGET_SIZE]
RUNGS = list(zip(PROXIES[::-1], [TARGET_SIZE, *PROXIES[::-1][:-1]]))   # (proxy -> 1.7B, proxy -> 3B), 1B first


def agree2(P1, R1, P2, R2, pairs) -> pd.DataFrame:
    """Per task: decisions where all four score tables have both families, and how many agree on each side."""
    tasks = P1.index.intersection(R1.index).intersection(P2.index).intersection(R2.index)
    cols = set(P1.columns) & set(R1.columns) & set(P2.columns) & set(R2.columns)
    n, a1, a2 = (np.zeros(len(tasks)) for _ in range(3))
    sign = lambda M, x, y: np.sign(M.loc[tasks, x] - M.loc[tasks, y]).to_numpy()  # noqa: E731
    for x, y in pairs:
        if {x, y} <= cols:
            p1, r1, p2, r2 = (sign(M, x, y) for M in (P1, R1, P2, R2))
            ok = ~(np.isnan(p1) | np.isnan(r1) | np.isnan(p2) | np.isnan(r2))
            n += ok
            a1 += ok & (p1 * r1 > 0)
            a2 += ok & (p2 * r2 > 0)
    return pd.DataFrame({"n": n, "a1": a1, "a2": a2}, index=tasks).query("n > 0")


def summarise(c: pd.DataFrame, rng, labels=("1.7B", "3B")) -> dict:
    """Pooled DA of both sides, task bootstrap with shared draws, and the paired difference (side 2 - side 1)."""
    c = c.groupby(level=0).sum()
    idx = rng.integers(0, len(c), size=(N_BOOT, len(c)))
    n = c["n"].to_numpy()
    out, draws = {}, []
    for col, lab in zip(("a1", "a2"), labels):
        a = c[col].to_numpy()
        b = a[idx].sum(1) / n[idx].sum(1)
        draws.append(b)
        out |= {f"da_{lab}": a.sum() / n.sum(), f"lo_{lab}": np.percentile(b, 2.5), f"hi_{lab}": np.percentile(b, 97.5)}
    d = draws[1] - draws[0]
    return out | {"diff": out[f"da_{labels[1]}"] - out[f"da_{labels[0]}"], "diff_lo": np.percentile(d, 2.5),
                  "diff_hi": np.percentile(d, 97.5), "n_decisions": int(n.sum()), "n_tasks": len(c)}


def main(finals_pkl: Path, frame_pkl: Path) -> None:
    fin, rule, mask, *_, ladder, three = T.setup(finals_pkl)
    fr = pd.read_pickle(frame_pkl)
    fr = fr[(fr["seed"] == GRID_SEED) & fr["family"].isin(three)]
    fr = fr.assign(rule=fr["task"].map(rule))[lambda x: x["rule"].notna()]
    sets = pair_sets(design_axes(fin[(fin["seed"] == GRID_SEED) & fin["family"].isin(three)]))
    sets = {"all pairs": sets["multi-axis"], "single-axis": sets["mono-axis"]}
    final = {s: fr[(fr["size"] == s) & (fr["frac"] > .99)] for s in [*ANALYSIS_SIZES, R3]}
    gate = lambda tasks, *s: set(tasks[passes_gate(mask, tasks, *s).to_numpy()])  # noqa: E731
    rng = np.random.default_rng(SEED)

    def S(df, tasks):
        return scores(df[df["task"].isin(tasks)])

    rows = []
    for scoring in ("accuracy", "bbpb", "bpb"):
        tasks_all = pd.Index(sorted(fr.loc[fr["rule"] == scoring, "task"].unique()))
        acc = scoring == "accuracy"
        pops = {"shared": (True, True)} | ({"each reference": (False, True), "shared, gate at reference only": (True, False)}
                                            if acc else {})
        for pop, (shared, proxy_gate) in pops.items():
            for axes, pairs in sets.items():
                for definition in ("DA-size", "DA-target", "DA-ckpt"):
                    if definition == "DA-ckpt" and (pop != "shared"):
                        continue
                    cs = []
                    if definition == "DA-ckpt":
                        t = gate(tasks_all, TARGET_SIZE, R3)
                        P = {r: S(at_fraction(fr[fr["size"] == r], .9), t) for r in (TARGET_SIZE, R3)}
                        cs.append(agree2(P[TARGET_SIZE], S(final[TARGET_SIZE], t), P[R3], S(final[R3], t), pairs))
                    else:
                        for p in PROXIES:
                            g = fr[fr["size"] == p]
                            for f in ((1.0,) if definition == "DA-size" else CKPT_DA_EARLY_FRACS):
                                Pdf = final[p] if f == 1 else at_fraction(g, f)
                                if shared:
                                    t = gate(tasks_all, TARGET_SIZE, R3, *([p] if proxy_gate else []))
                                    P = S(Pdf, t)
                                    c = agree2(P, S(final[TARGET_SIZE], t), P, S(final[R3], t), pairs)
                                else:          # each reference on its own tasks: two populations, no difference
                                    t17, t3 = gate(tasks_all, TARGET_SIZE, p), gate(tasks_all, R3, p)
                                    c17 = agree2(S(Pdf, t17), S(final[TARGET_SIZE], t17), S(Pdf, t17), S(final[TARGET_SIZE], t17), pairs)
                                    c3 = agree2(S(Pdf, t3), S(final[R3], t3), S(Pdf, t3), S(final[R3], t3), pairs)
                                    c = pd.concat([c17.assign(a2=np.nan), c3.assign(a1=np.nan)])
                                cs.append(c.set_index(c.index + f"|{p}|{f}"))
                    c = pd.concat(cs)
                    if pop == "each reference":
                        r = {}
                        for col, lab in (("a1", "1.7B"), ("a2", "3B")):
                            x = c[c[col].notna()].assign(a1=lambda z, col=col: z[col], a2=lambda z, col=col: z[col])
                            x.index = x.index.str.split("|").str[0]
                            s = summarise(x, rng)
                            r |= {f"da_{lab}": s["da_1.7B"], f"lo_{lab}": s["lo_1.7B"], f"hi_{lab}": s["hi_1.7B"],
                                  f"n_decisions_{lab}": s["n_decisions"], f"n_tasks_{lab}": s["n_tasks"]}
                    else:
                        c.index = c.index.str.split("|").str[0]
                        r = summarise(c, rng)
                    rows.append({"definition": definition, "scoring": scoring, "tasks": pop, "axes": axes} | r)

    # the full seed-1904 ladder against 1.7B (DA-size, finals): the population the paper's headline reads
    grid = fin[(fin["seed"] == GRID_SEED) & fin["family"].isin(ladder)]
    lsets = pair_sets(design_axes(grid))
    for scoring in ("accuracy", "bbpb", "bpb"):
        g = grid[grid["task"].map(rule) == scoring]
        tasks_all = pd.Index(sorted(g["task"].unique()))
        for axes, pairs in (("all pairs", lsets["multi-axis"]), ("single-axis", lsets["mono-axis"])):
            cs = []
            for p in PROXIES:
                t = gate(tasks_all, TARGET_SIZE, p)
                P, R = S(g[g["size"] == p], t), S(g[g["size"] == TARGET_SIZE], t)
                cs.append(agree2(P, R, P, R, pairs))
            s = summarise(pd.concat(cs), rng)
            rows.append({"definition": "DA-size", "scoring": scoring, "tasks": "full ladder (1.7B only)", "axes": axes,
                         "da_1.7B": s["da_1.7B"], "lo_1.7B": s["lo_1.7B"], "hi_1.7B": s["hi_1.7B"],
                         "n_decisions": s["n_decisions"], "n_tasks": s["n_tasks"]})
    t = pd.DataFrame(rows)
    t.to_csv(T.OUT / "full_grid_3b_vs_1.7B.csv", index=False)
    print(t.round(3).to_string(index=False))

    rows = []
    for scoring in ("accuracy", "bbpb"):
        tasks_all = pd.Index(sorted(fr.loc[fr["rule"] == scoring, "task"].unique()))
        for axes, pairs in sets.items():
            for definition in ("DA-size", "DA-target"):
                per = {}
                for p17, p3 in RUNGS:
                    t = gate(tasks_all, TARGET_SIZE, R3, p17, p3)
                    R17, R3s = S(final[TARGET_SIZE], t), S(final[R3], t)
                    cs = []
                    for f in ((1.0,) if definition == "DA-size" else CKPT_DA_EARLY_FRACS):
                        P17 = S(final[p17] if f == 1 else at_fraction(fr[fr["size"] == p17], f), t)
                        P3 = S(final[p3] if f == 1 else at_fraction(fr[fr["size"] == p3], f), t)
                        c = agree2(P17, R17, P3, R3s, pairs)
                        cs.append(c.set_index(c.index + f"|{f}"))
                    per[f"{p17} -> 1.7B vs {p3} -> 3B"] = pd.concat(cs)
                for rung, c in [*per.items(), ("pooled", pd.concat(per.values()))]:
                    c = c.copy()
                    c.index = c.index.str.split("|").str[0]
                    rows.append({"definition": definition, "scoring": scoring, "rung": rung, "axes": axes} | summarise(c, rng))
    t = pd.DataFrame(rows)
    t.to_csv(T.OUT / "matched_ratio_3b_vs_1.7B.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--finals", type=Path, required=True, help="finals(ladder_frame('predictivity_seeds', above_reference=True))")
    ap.add_argument("--frame", type=Path, required=True,
                    help="ladder_frame('predictivity_seeds', above_reference=True) of the six 3B families, every checkpoint")
    a = ap.parse_args()
    main(a.finals, a.frame)
