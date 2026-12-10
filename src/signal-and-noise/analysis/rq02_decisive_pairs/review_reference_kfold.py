"""ARR review W1 (R2): how much of the low proxy-reference agreement is noise in the 1.7B reference, with the
reference's noise read from its items (k-fold benchmark noise) instead of extrapolated from replicate seeds.

Population: review_reference_noise.py's (pool `predictivity_seeds` finals, proxies 90M-1B against the 1.7B
seed-1904 final, the seed-1904 design pairs, gated at proxy and reference, rule 5 re-applied after every cut),
restricted to the decisions whose two 1.7B runs are in the per-item store (`rq08 per_item_store/
predictivity_schemes`; it has no 1.7B swiglu, muon or fweb run, so pairs with those designs drop out) and to
the scorings with items: benchmark accuracy (the store's `acc` or `acc_norm`, whichever reproduces the report's 1.7B score; a task neither does is left out
and printed) and the bBPB twins
(item bits per byte on the gold answer). Per-language BPB has no items and is left out.

k-fold noise of a decision. Per (task, design pair) the paired item difference d_i = x_a,i - x_b,i at 1.7B (same
items for both runs, so their shared item difficulty cancels). rq04's benchmark noise (`catalogue.kfold_noise`)
is the closed-form spread of a fold mean, sqrt(v (K-1) / (n-1)) with v the item variance and K = K_FOLDS = 5. On
d_i that is the k-fold sd of the gap, `kfold_sd`; the gap is the mean over all n items, i.e. over K fold means, so
its standard error is the fold sd / sqrt(K) (ddof 1 across folds), which in closed form is sd(d) / sqrt(n)
(`se_kfold`, K drops out). z = |gap| / se_kfold is the reference gap in units of its own item-sampling noise,
the analogue of review_reference_noise's z = |gap| / (sqrt2 s) in seed units. Readings, all on the same rows:
- `kfold`: closed form (primary: uses every item, no 4-degree-of-freedom noise in the unit).
- `kfold5`: one random 5-fold partition (seed 0), sd of the 5 fold gaps (ddof 1) / sqrt(5); 1/s on 4 df is biased
  upwards by about 25 %, so z runs high and the ceiling with it.
- `seed`: review_reference_noise's family-pooled replicate-seed sd (rebuilt here on the restricted rows).
- `combined`: both sources, z = |gap| / sqrt(se_kfold^2 + 2 s^2) (independent sources: a new seed AND a new draw
  of items).
Ceiling: as review_reference_noise, the plug-in mean Phi(m), m^2 = max(z^2 - 1, 0) (biased upwards) and the
deconvolved one (`npmle`); share_explained = (1 - ceiling) / (1 - DA with a tie counted 1/2).

Writes into review/ (beside review_reference_noise's tables):
1. reference_kfold_da_size_by_z_both_axes.csv: DA per bin of z (< 1, 1-2, 2-3, > 3) per (axes, rule, proxy size,
   and `all` sizes pooled, noise reading), rule 5 within each bin, 95 % two-way cluster bootstrap (tasks, twins one
   cluster, and families; `auto_reference_noise.boot`).
2. reference_kfold_ceiling_da_size_both_axes.csv: per (axes, rule, size, noise) DA, DA ties 1/2, the shares of
   decisions with z < 1 and z < 2 (points), the plug-in ceiling (with intervals), the deconvolved ceiling (point) and the
   share of 1 - DA they explain; on the pooled `all` sizes rows, the deconvolved ceiling and its share also carry a 95 %
   interval from 50 task-and-family cluster resamples of these rows (review_reference_noise.resample_weights).
3. reference_kfold_vs_seed_noise.csv: per scoring and benchmark family, the ratio of the k-fold se of a gap to the
   seed sd of a gap (sqrt2 s), over the decisions' distinct (task, pair) rows: > 1 means item sampling moves a
   1.7B gap more than a new training seed would.

    cd src/signal-and-noise && OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/.. \\
      python analysis/rq02_decisive_pairs/review_reference_kfold.py --finals <finals.pkl>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import norm

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO), str(_REPO.parent)]

from analysis.rq00_gate_and_curves.above_random import load_mask  # noqa: E402
from analysis.rq02_decisive_pairs.auto_reference_noise import (  # noqa: E402
    EDGES, LABELS, POOL, pair_frame, pair_sets_of, rule_of, seed_table)
from analysis.rq02_decisive_pairs.review_reference_noise import (  # noqa: E402
    GRID, OUT, booted, family_sd, npmle, phi, resample_weights, rule5, stack)
from analysis.rq04_surrogates.catalogue import K_FOLDS  # noqa: E402
from analysis.rq08_subset_selection.build_per_item_store import STORE, readable_parts  # noqa: E402
from analysis.utils import GRID_SEED, SMALL_SIZES, TARGET_SIZE, benchmark_family, design_axes  # noqa: E402

STORE_DIR = STORE / "predictivity_schemes"
KEYS = ["axes", "rule", "size", "noise"]
NOISES = ("kfold", "kfold5", "seed", "combined")


def item_gaps(fin: pd.DataFrame, rule: pd.Series, pairs: pd.DataFrame) -> pd.DataFrame:
    """Per (task, pair) of `pairs` (columns pair, a, b: family indices as pair_frame's), the 1.7B gap's item count,
    mean, k-fold sd, closed-form se and one-partition 5-fold se, from the store's paired item differences."""
    ref = fin[(fin["size"] == TARGET_SIZE) & (fin["seed"] == GRID_SEED)]
    fams = list(design_axes(fin[fin["seed"] == GRID_SEED]).index)
    fam_of = ref.drop_duplicates("model").set_index("model")["family"]
    I, J, P = pairs["a"].to_numpy(), pairs["b"].to_numpy(), pairs["pair"].to_numpy()
    score = ref.pivot_table(index="model", columns="task", values="primary_score")
    rng = np.random.default_rng(0)
    out, off = [], []
    for path in sorted(STORE_DIR.glob("*.parquet")):
        d = pq.read_table(readable_parts(path), columns=["model", "task", "doc_id", "acc", "acc_norm", "ll_gold", "bytes_gold"],
                          filters=[("model", "in", list(fam_of.index))]).to_pandas()
        d["bbpb"] = -d["ll_gold"] / np.log(2) / d["bytes_gold"]
        for t, g in d.groupby("task"):
            for task, cols in ((t, ["acc", "acc_norm"]), ("bbpb_" + t, ["bbpb"])):
                if rule.get(task) not in ("accuracy", "bbpb") or task not in score:
                    continue
                err = (g.groupby("model")[cols].mean().sub(score[task], axis=0)).abs().max()   # the item column the score is
                col = err.idxmin()
                if not err[col] < 1e-4:
                    off.append(task); continue
                X = g.pivot_table(index="doc_id", columns=g["model"].map(fam_of), values=col).reindex(columns=fams).to_numpy(float)
                D = X[:, I] - X[:, J]
                n = np.isfinite(D).sum(0)
                ok = n > K_FOLDS
                if not ok.any():
                    continue
                D, n = D[:, ok], n[ok]
                with np.errstate(invalid="ignore", divide="ignore"):
                    v0 = np.nanvar(D, axis=0)                                       # ddof 0, catalogue's v
                    fold = rng.permutation(len(D)) % K_FOLDS
                    fm = np.stack([np.nanmean(D[fold == k], axis=0) for k in range(K_FOLDS)])
                out.append(pd.DataFrame({"task": task, "pair": P[ok], "n_items": n, "gap_items": np.nanmean(D, axis=0),
                                         "kfold_sd": np.sqrt(v0 * (K_FOLDS - 1) / (n - 1)),
                                         "se_kfold": np.nanstd(D, axis=0, ddof=1) / np.sqrt(n),
                                         "se_kfold5": fm.std(0, ddof=1) / np.sqrt(K_FOLDS)}))
    print(f"!!! {len(off)} tasks whose 1.7B score no item column reproduces, left out: {off}")
    return pd.concat(out, ignore_index=True)


def z_of(gap, se):
    """|gap| / se, 0 where the gap is 0 (two runs identical on every item: se 0 too), capped at 1e6 (a nonzero gap
    whose five fold gaps coincide has se 0: in the top bin, not dropped)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(gap == 0, 0.0, np.minimum(np.abs(gap) / se, 1e6))


def long_frame(d: pd.DataFrame) -> pd.DataFrame:
    """One row per (decision, noise reading), with `all` sizes pooled beside each proxy size, rule 5 re-applied."""
    s2 = np.sqrt(2) * d["sd_seed"]
    zs = {"kfold": z_of(d["gap"], d["se_kfold"]), "kfold5": z_of(d["gap"], d["se_kfold5"]), "seed": d["z"].to_numpy(),
          "combined": z_of(d["gap"], np.sqrt(d["se_kfold"] ** 2 + s2 ** 2))}
    x = pd.concat([d.assign(noise=k, z=v) for k, v in zs.items()], ignore_index=True)
    x = pd.concat([x, x.assign(size="all")], ignore_index=True)
    return x.dropna(subset=["z"]).assign(agree=lambda y: y["agree"].astype(float))


def ceilings(x: pd.DataFrame) -> pd.DataFrame:
    tie = (x["gap"] == 0) | (x["zp"] == 0)
    half = np.where(tie, .5, x["agree"])
    t = booted(x, {"da": x["agree"], "da_ties_half": half, "ceiling_plugin": phi(x["z"])}, KEYS)
    sh = x.assign(share_tie=tie, share_z_below_1=x["z"] < 1, share_z_below_2=x["z"] < 2).groupby(KEYS)[
        ["share_tie", "share_z_below_1", "share_z_below_2"]].mean()                     # shares: point values
    t = t.merge(sh.reset_index(), on=KEYS)
    deconv = {k: float(npmle(g["z"].clip(upper=GRID[-1]))[0] @ norm.cdf(GRID)) for k, g in x.groupby(KEYS)}   # z past the grid: Phi = 1 already
    t["ceiling_deconv"] = [deconv[tuple(r)] for r in t[KEYS].itertuples(index=False)]
    for c in ("plugin", "deconv"):
        t[f"share_explained_{c}"] = (1 - t[f"ceiling_{c}"]) / (1 - t["da_ties_half"])
    # the pooled (`all` sizes) cells: the deconvolved ceiling and its share on 50 cluster resamples of these rows
    # (resample_weights: tasks and families; warm-started from the full-data fit), DA ties 1/2 on the same resamples
    a, h = x[x["size"] == "all"], pd.Series(half, x.index)
    cells = list(a.groupby(KEYS).groups.items())
    fits = [npmle(a.loc[ix, "z"].clip(upper=GRID[-1]))[0] for _, ix in cells]
    reps = []                                                                           # (50, cells, 2)
    for w in (pd.Series(w, a.index) for w in resample_weights(a, 50)):
        ceil = [npmle(a.loc[ix, "z"].clip(upper=GRID[-1]), w[ix], w0=f)[0] @ norm.cdf(GRID) for (_, ix), f in zip(cells, fits)]
        half_w = [(w[ix] * h[ix]).sum() / w[ix].sum() for _, ix in cells]
        reps.append([(c, (1 - c) / (1 - v)) for c, v in zip(ceil, half_w)])
    reps = np.array(reps)
    t = t.set_index(KEYS)
    for i, (k, _) in enumerate(cells):
        for j, c in enumerate(("ceiling_deconv", "share_explained_deconv")):
            t.loc[k, [f"{c}_lo", f"{c}_hi"]] = np.percentile(reps[:, i, j], [2.5, 97.5])
    return t.reset_index()


def noise_ratio(d: pd.DataFrame) -> pd.DataFrame:
    u = d.drop_duplicates(["task", "pair"]).assign(family=lambda y: y["task"].map(benchmark_family),
                                                   ratio=lambda y: y["se_kfold"] / (np.sqrt(2) * y["sd_seed"]))
    u = u[np.isfinite(u["ratio"]) & (u["se_kfold"] > 0)]
    agg = dict(n_tasks=("task", "nunique"), n_task_pairs=("ratio", "size"), median_ratio=("ratio", "median"),
               q25=("ratio", lambda r: r.quantile(.25)), q75=("ratio", lambda r: r.quantile(.75)),
               median_n_items=("n_items", "median"), median_se_kfold=("se_kfold", "median"),
               median_seed_sd_gap=("sd_seed", lambda s: np.sqrt(2) * s.median()))
    return pd.concat([u.groupby("rule").agg(**agg).reset_index().assign(family="all"),
                      u.groupby(["rule", "family"]).agg(**agg).reset_index()], ignore_index=True)


def main(out: Path, cache: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fin = pd.read_pickle(cache)
    fin = fin[(fin["size"] != "3B") & (fin["frac"] > .99)]          # as review_reference_noise
    rule = rule_of(fin["task"].unique())
    per_size, sd_task, _ = seed_table(fin, rule)
    sd = family_sd(per_size, rule)
    d = stack(pair_sets_of(pair_frame(fin, rule, sd, sd_task, load_mask(POOL), None, SMALL_SIZES)))
    d = d[d["rule"].isin(["accuracy", "bbpb"])]
    n0 = d.groupby(["axes", "rule"]).agg(decisions=("agree", "size"), tasks=("task", "nunique"))
    g = item_gaps(fin, rule, d[["pair", "a", "b"]].drop_duplicates())
    d = rule5(d.merge(g, on=["task", "pair"]).assign(sd_seed=lambda y: y["task"].map(sd)))
    print("!!! store coverage: decisions and tasks kept of review_reference_noise's population (accuracy, bBPB):")
    print(d.groupby(["axes", "rule"]).agg(decisions=("agree", "size"), tasks=("task", "nunique")).join(n0, rsuffix="_all").to_string())
    print("max |gap(report) - gap(items)|:", float((d["gap"] - d["gap_items"]).abs().max()))

    x = long_frame(d)
    bz = x.assign(zbin=pd.cut(x["z"], EDGES, labels=LABELS, right=False).astype(str))
    bz = pd.concat([rule5(b) for _, b in bz.groupby(["noise", "zbin"])], ignore_index=True)   # rule 5 within each bin
    bz = booted(bz, {"da": bz["agree"]}, KEYS + ["zbin"])
    bz.to_csv(out / "reference_kfold_da_size_by_z_both_axes.csv", index=False); print(bz.round(3).to_string())
    ce = ceilings(x)
    ce.to_csv(out / "reference_kfold_ceiling_da_size_both_axes.csv", index=False); print(ce.round(3).to_string())
    nr = noise_ratio(d)
    nr.to_csv(out / "reference_kfold_vs_seed_noise.csv", index=False); print(nr.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--finals", type=Path, required=True, help="pickle of finals(ladder_frame('predictivity_seeds', above_reference=True))")
    a = ap.parse_args()
    main(a.out, a.finals)
