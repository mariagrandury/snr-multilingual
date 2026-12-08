"""ARR review (Uas1 W2, z9kP Q1; ledger L20, L23, L25, L26): do the benchmark families that are reliable against
1.7B stay reliable against 3B, at a fixed proxy-to-reference ratio and on public models?

Decisions: `review_scale_trend.decisions` (rule-1 gate at proxy and reference, rule 5 per (task, p, r) cell, both
pair sets), seed 1904, accuracy and bBPB read separately. A family is `review_family_reliability.family`; the
median is taken over the families with >= MIN_TASKS tasks in the population.

  per_cell     (L20) per (proxy, reference) cell, a family's DA minus the median family's DA, averaged over cells;
               task bootstrap of the family, median held fixed. The six 3B configurations, proxies 90M-1B against
               1.7B and against 3B, each cell gated on its own; and every ladder family against 1.7B.
  selection    (L23) the families whose DA against 1.7B, pooled over 90M-1B, is above the median family with a
               95 % stratified task-bootstrap interval above 0 (median recomputed per draw), chosen on the ladder
               WITHOUT the six 3B configurations, per scoring; the table lists both pair sets, and the all-pairs
               selection is the one applied below to both pair sets (accuracy: ARC, Global-MMLU, HellaSwag,
               LAMBADA, M-MMLU, MMMLU, XStoryCloze).
  out_of_sample (L23) on the six 3B configurations, the decisions present against both 1.7B and 3B (proxies
               90M-1B): DA of the selected families minus the rest, and each family minus the median family,
               against each reference and the paired change (same stratified draws).
  matched      (L25) the same at a fixed size ratio: (1B, 600M, 350M, 175M, 90M) -> 1.7B against
               (1.7B, 1B, 600M, 350M, 175M) -> 3B, the (task, pair) decisions present on both sides of a rung,
               pooled over the five rungs.
  public       (L26) the accuracy selection scored on the public J2 rungs (`review_external_scale`,
               release checkpoints): selected minus other, with a stratified task bootstrap and a family
               bootstrap (families resampled within selected / other). The public fixed-ratio slope (L25) is
               `external_complement_da_size_by_size_gap_multi_axes.csv`, the public DA-ckpt (L26)
               `external_complement_da_ckpt_multi_axes.csv`.

    review/reliable_families_per_cell.csv       block, reference, rule, axes, family, n_tasks, n_cells, mean_diff, lo, hi
    review/reliable_families_selection.csv      rule, axes, family, n_tasks, da, diff_vs_median, lo, hi, selected
    review/reliable_families_out_of_sample.csv  design, rule, axes, family, n_tasks, est_1.7B, lo_1.7B, hi_1.7B,
                                                est_3B, lo_3B, hi_3B, change, change_lo, change_hi
                                                (family = "selected minus other" | "selected" | "other" | a family
                                                minus the median)
    review/reliable_families_public.csv         rung, n_tasks, n_selected_tasks, da_selected, da_other, diff,
                                                task_lo, task_hi, family_lo, family_hi

    cd src/signal-and-noise && python analysis/rq10_size_generalisation/review_reliable_families.py --finals <finals.pkl>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO), str(_REPO.parent)]

from analysis.rq10_size_generalisation import review_external_scale as X  # noqa: E402
from analysis.rq10_size_generalisation import review_scale_trend as T  # noqa: E402
from analysis.rq10_size_generalisation.review_family_reliability import family  # noqa: E402
from analysis.utils import TARGET_SIZE  # noqa: E402

N_BOOT, MIN_TASKS, SEED = 1000, 5, 1904
RULES = ("accuracy", "bbpb")
PROXIES = ["90M", "175M", "350M", "600M", "1B"]
RATIO = dict(zip(["1B", "600M", "350M", "175M", "90M"], [TARGET_SIZE, "1B", "600M", "350M", "175M"]))
DEC = ["task", "size", "a", "b"]


def tables(d: pd.DataFrame) -> pd.DataFrame:
    """(family, task) -> agreeing decisions and decisions."""
    return d.groupby(["family", "task"], observed=True)["agree"].agg(["sum", "count"])


def stratified(tab: pd.DataFrame, rng) -> np.ndarray:
    """(N_BOOT, n tasks) multiplicities: each family's tasks resampled with replacement inside the family."""
    W = np.zeros((N_BOOT, len(tab)))
    for idx in pd.Series(range(len(tab))).groupby(tab.index.get_level_values("family")).indices.values():
        W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=N_BOOT)
    return W


def family_da(tab: pd.DataFrame, W: np.ndarray) -> tuple[pd.Series, pd.DataFrame]:
    """Each family's pooled DA and its (N_BOOT, family) draws under W."""
    fam = tab.index.get_level_values("family")
    s, c = tab["sum"].to_numpy(float), tab["count"].to_numpy(float)
    pt, dr = {}, {}
    for f, idx in pd.Series(range(len(tab))).groupby(fam).indices.items():
        pt[f], dr[f] = s[idx].sum() / c[idx].sum(), (W[:, idx] @ s[idx]) / (W[:, idx] @ c[idx])
    return pd.Series(pt), pd.DataFrame(dr)


def minus_median(tab: pd.DataFrame, W: np.ndarray) -> tuple[pd.Series, pd.DataFrame]:
    """Each family's DA minus the median over the families with >= MIN_TASKS tasks, per draw."""
    pt, dr = family_da(tab, W)
    big = tab.groupby(level="family").size().pipe(lambda n: n.index[n >= MIN_TASKS])
    return pt - pt[big].median(), dr.sub(dr[big].median(axis=1), axis=0)


def sel_minus_rest(tab: pd.DataFrame, W: np.ndarray, sel: set) -> dict[str, tuple[float, np.ndarray]]:
    """Pooled DA of the selected families' tasks, of the rest, and their difference, with draws."""
    s, c = tab["sum"].to_numpy(float), tab["count"].to_numpy(float)
    m = tab.index.get_level_values("family").isin(sel)
    out = {k: (s[x].sum() / c[x].sum(), (W[:, x] @ s[x]) / (W[:, x] @ c[x])) for k, x in (("selected", m), ("other", ~m))}
    out["selected minus other"] = (out["selected"][0] - out["other"][0], out["selected"][1] - out["other"][1])
    return out


def ci(x: np.ndarray) -> tuple[float, float]:
    return tuple(np.nanpercentile(x, [2.5, 97.5]))


def per_cell(d: pd.DataFrame, rng) -> list[dict]:
    """L20: per (p, r) cell, family DA minus the median family DA, averaged over cells; the family's tasks resampled."""
    cell = d.groupby(["family", "task", "size", "ref"], observed=True)["agree"].agg(["sum", "count"])
    fam_cell = cell.groupby(level=["family", "size", "ref"], observed=True).sum().pipe(lambda s: s["sum"] / s["count"])
    ntask = cell.index.to_frame(index=False).groupby("family")["task"].nunique()
    big = ntask.index[ntask >= MIN_TASKS]
    med = fam_cell[fam_cell.index.get_level_values("family").isin(big)].groupby(level=["size", "ref"], observed=True).median()
    rows = []
    for fam in big:
        g = cell.loc[fam]
        S, C = (g[k].unstack(["size", "ref"]).fillna(0) for k in ("sum", "count"))
        W = rng.multinomial(len(S), np.full(len(S), 1 / len(S)), size=N_BOOT)    # the family's tasks resampled
        m = med.reindex(S.columns).to_numpy()
        with np.errstate(invalid="ignore"):
            boot = np.nanmean((W @ S.to_numpy()) / (W @ C.to_numpy()) - m, axis=1)
        diff = fam_cell.loc[fam] - med.reindex(fam_cell.loc[fam].index)
        rows.append({"family": fam, "n_tasks": len(S), "n_cells": len(diff), "mean_diff": diff.mean(),
                     "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5)})
    return rows


def paired(t17: pd.DataFrame, t3: pd.DataFrame, sel: set, rng) -> list[dict]:
    """Selected minus other and family minus median against 1.7B and 3B on the same tasks and the same draws."""
    t17, t3 = t17.align(t3, join="inner")
    W = stratified(t17, rng)
    a, b = sel_minus_rest(t17, W, sel), sel_minus_rest(t3, W, sel)
    (p17, d17), (p3, d3) = minus_median(t17, W), minus_median(t3, W)
    a |= {f"{f} minus median": (p17[f], d17[f].to_numpy()) for f in p17.index}
    b |= {f"{f} minus median": (p3[f], d3[f].to_numpy()) for f in p3.index}
    n = t17.groupby(level="family").size()
    rows = []
    for k in a:
        f = k.removesuffix(" minus median")
        (e1, r1), (e3, r3) = a[k], b[k]
        rows.append({"family": k, "n_tasks": int(n.get(f, n[n.index.isin(sel)].sum() if k == "selected" else
                                                     len(t17) if k == "selected minus other" else n[~n.index.isin(sel)].sum())),
                     "est_1.7B": e1, "lo_1.7B": ci(r1)[0], "hi_1.7B": ci(r1)[1], "est_3B": e3, "lo_3B": ci(r3)[0],
                     "hi_3B": ci(r3)[1], "change": e3 - e1, "change_lo": ci(r3 - r1)[0], "change_hi": ci(r3 - r1)[1]})
    return rows


def main(finals_pkl: Path | None) -> None:
    fin, rule, mask, _, _, fsd, *_, ladder, three = T.setup(finals_pkl)
    rng = np.random.default_rng(SEED)
    lab = lambda d: d[d["rule"].isin(RULES)].astype({"task": str}).assign(family=lambda x: x["task"].map(family))  # noqa: E731
    d3 = lab(T.decisions(fin, rule, fsd, mask, three, [TARGET_SIZE, T.REFERENCE]))
    dl = lab(T.decisions(fin, rule, fsd, mask, ladder, [TARGET_SIZE]))
    dl = dl[dl["size"].astype(str).isin(PROXIES)]

    cells, sel_rows, oos, selected = [], [], [], {}
    for (r, axes), x in d3.groupby(["rule", "axes"], observed=True):
        for ref in (TARGET_SIZE, T.REFERENCE):
            y = x[(x["ref"] == ref) & x["size"].astype(str).isin(PROXIES)]
            cells += [c | {"block": "six 3B configurations", "reference": ref, "rule": r, "axes": axes} for c in per_cell(y, rng)]
    for (r, axes), x in dl.groupby(["rule", "axes"], observed=True):
        cells += [c | {"block": "every ladder family", "reference": TARGET_SIZE, "rule": r, "axes": axes} for c in per_cell(x, rng)]
        tab = tables(x[~x["a"].isin(three) & ~x["b"].isin(three)])        # selection without the 3B configurations
        da, _ = family_da(tab, np.ones((1, len(tab))))
        pt, dr = minus_median(tab, stratified(tab, rng))
        lo, hi = np.percentile(dr, 2.5, axis=0), np.percentile(dr, 97.5, axis=0)
        n = tab.groupby(level="family").size()
        s = pd.DataFrame({"rule": r, "axes": axes, "family": pt.index, "n_tasks": n[pt.index].to_numpy(), "da": da[pt.index].to_numpy(),
                          "diff_vs_median": pt.to_numpy(), "lo": lo, "hi": hi})
        s["selected"] = (s["lo"] > 0) & (s["n_tasks"] >= MIN_TASKS)
        if axes == "multi-axis":                                         # the quoted selection is on all pairs
            selected[r] = set(s.loc[s["selected"], "family"])
        sel_rows.append(s.sort_values("diff_vs_median", ascending=False))

    for (r, axes), x in d3.groupby(["rule", "axes"], observed=True):
        sel = selected[r]
        x17, x3 = x[x["ref"] == TARGET_SIZE], x[x["ref"] == T.REFERENCE]
        k17 = x17[x17["size"].astype(str).isin(PROXIES)].set_index(DEC)
        k3 = x3[x3["size"].astype(str).isin(PROXIES)].set_index(DEC)
        both = k17.index.intersection(k3.index)                              # identical decisions, fixed proxy
        oos += [o | {"design": "fixed proxy (90M-1B)", "rule": r, "axes": axes}
                for o in paired(tables(k17.loc[both].reset_index()), tables(k3.loc[both].reset_index()), sel, rng)]
        m17 = x17[x17["size"].astype(str).isin(list(RATIO))].assign(rung=lambda z: z["size"].astype(str))
        m3 = x3[x3["size"].astype(str).isin(list(RATIO.values()))].assign(
            rung=lambda z: z["size"].astype(str).map({v: k for k, v in RATIO.items()}))
        key = ["task", "rung", "a", "b"]
        m17, m3 = m17.set_index(key), m3.set_index(key)
        both = m17.index.intersection(m3.index)                              # identical decisions, fixed ratio
        oos += [o | {"design": "fixed ratio", "rule": r, "axes": axes}
                for o in paired(tables(m17.loc[both].reset_index()), tables(m3.loc[both].reset_index()), sel, rng)]

    T.OUT.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(cells)[["block", "reference", "rule", "axes", "family", "n_tasks", "n_cells", "mean_diff", "lo", "hi"]]
    t.sort_values(["block", "reference", "rule", "axes", "mean_diff"], ascending=[True, True, True, True, False]).to_csv(
        T.OUT / "reliable_families_per_cell.csv", index=False)
    s = pd.concat(sel_rows, ignore_index=True)
    s.to_csv(T.OUT / "reliable_families_selection.csv", index=False)
    o = pd.DataFrame(oos)
    o = o[["design", "rule", "axes", *[c for c in o.columns if c not in ("design", "rule", "axes")]]]
    o.to_csv(T.OUT / "reliable_families_out_of_sample.csv", index=False)
    print(s[s["selected"]].round(3).to_string(index=False))
    print(o[~o["family"].str.endswith("minus median") | o["family"].str.startswith(("hellaswag", "global_mmlu", "mmmlu",
                                                                                     "xstorycloze", "belebele"))].round(3).to_string(index=False))

    sel = selected["accuracy"]
    p = X.decisions(X.released("release")).astype({"task": str})
    rows = []
    for rung, x in p.groupby("rung"):
        tab = tables(x)
        pt = sel_minus_rest(tab, stratified(tab, rng), sel)
        is_sel = x["family"].isin(sel)
        W = X.family_weights(x["family"], strata=is_sel.groupby(x["family"]).first(), rng=rng)
        a = x["agree"].to_numpy()
        with np.errstate(invalid="ignore"):                               # a draw may miss one side: NaN, dropped
            fb = (W[:, is_sel.to_numpy()] @ a[is_sel.to_numpy()]) / W[:, is_sel.to_numpy()].sum(1) - \
                 (W[:, ~is_sel.to_numpy()] @ a[~is_sel.to_numpy()]) / W[:, ~is_sel.to_numpy()].sum(1)
        e, dr = pt["selected minus other"]
        rows.append({"rung": rung, "n_tasks": x["task"].nunique(), "n_selected_tasks": x.loc[is_sel, "task"].nunique(),
                     "selected_families_present": ", ".join(sorted(set(x.loc[is_sel, "family"]))),
                     "da_selected": pt["selected"][0], "da_other": pt["other"][0], "diff": e, "task_lo": ci(dr)[0],
                     "task_hi": ci(dr)[1], "family_lo": ci(fb)[0], "family_hi": ci(fb)[1]})
    pub = pd.DataFrame(rows)
    pub.to_csv(T.OUT / "reliable_families_public.csv", index=False)
    print(pub.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--finals", type=Path, help="a pickle of finals(ladder_frame('predictivity_seeds', above_reference=True))")
    main(ap.parse_args().finals)
