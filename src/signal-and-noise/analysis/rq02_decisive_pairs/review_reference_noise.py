"""ARR review LHi5 W1: how much of the low proxy-reference agreement is noise in
the single-seed 1.7B reference?

Population: pool `predictivity_seeds` finals, sizes 90M-1.7B (3B dropped), the
seed-1904 design pairs (multi-axis and mono-axis, rule 15), every trained
language, gated at the proxy and at the reference (rule 1), >= 3 pairs per
(task, size) cell (rule 5, re-applied after every cut and merge). Scorings as
in `auto_reference_noise.rule_of`: benchmark accuracy (points metrics only),
bBPB twins (their reference is the twin's bBPB at 1.7B), per-language BPB.

Seed sd. The per-task replicate variance (`auto_reference_noise.seed_table`,
replicate seeds only: seed 1904 sits off its replicates on BPB,
seed_offset.csv) has 2-10 degrees of freedom, and 1/s^2 is biased upwards by
df/(df - 2): a per-task sd inflates z, hence the oracle, hence understates the
noise share. The primary sd is therefore the FAMILY-pooled one: the mean
per-task variance over every task of the benchmark family (one scoring per
family: `bbpb_<f>` and `bpb` are families of their own) and over
175M/600M/1B. Three sensitivities: `task` (the per-task plug-in, a lower bound
on the noise share), `extrap` (the family-pooled 1B sd extrapolated to 1.7B
log-linearly in non-embedding parameters, with the per-scoring slope of the
median per-task sd from 175M to 1B, seed_table's "ratio 1B/175M") and `items`
(the family sd spread over its tasks as binomial noise, s_t^2 = s_fam^2 (1/n_t)
/ mean(1/n), tasks.json `n_items`; BPB keeps the family sd). Pooling a
heterogeneous family (noreval_extra, include_v2) overstates the sd of its
large tasks, which `items` corrects. Every z below (decisive cut, expected
gains) uses the primary sd.

Assumptions. The ceiling assumes the reference's seed noise is independent
between the two designs of a pair and independent of the proxy. All grid runs
share seed 1904, so shared-seed noise would cancel in a gap or be shared with
the proxy; the 1B test finds no sign of it on accuracy and bBPB
(seed1904_minus_reps, DA against 1B seed 1904 minus DA against the
replicates, -0.04 to +0.03, every interval including 0), and the round-2
review checked within-pair independence at 1B (Var(gap) / (Var A + Var B) =
1.03-1.14).

Conclusion (model-free readings first; all numbers from the CSVs below,
accuracy unless named, 90M-1B proxies, ranges over sizes).
- Ceiling. Reference noise alone caps the observable DA at the plug-in
  ceiling mean Phi(m): 0.62 on mono-axis and 0.64-0.65 on multi-axis pairs
  (bBPB 0.61 and 0.63; 0.60-0.68 over the four sd choices). DA is to be read
  against this ceiling, not 1. Proxies sit at 0.50-0.52 (mono) and 0.53-0.56
  (multi), 0.10-0.12 and 0.08-0.11 below it.
- DA by z bin (decisive_da_size_by_z_both_axes.csv, rule 5 within each bin;
  the one table quoted for "above n units"). Mono-axis: 0.48-0.49 at z < 1,
  0.50-0.54 at 1-1.5, 0.54-0.59 at 1.5-2, 0.59-0.64 at 2-3, 0.71-0.77 above 3.
  Multi-axis: 0.49-0.51, 0.53-0.58, 0.56-0.62, 0.58-0.68, 0.74-0.84. bBPB
  mono 0.52-0.55 at z < 1 to 0.68-0.76 above 3, multi 0.54-0.56 to 0.81-0.85.
  Mono-axis accuracy DA below 1/2 on z < 1 pairs (0.48, intervals reaching
  0.51-0.52) cannot be produced by any model with q >= 1/2 (a proxy at least
  as good as chance on the true sign): it points to shared structure or
  anti-correlated noise on small-gap pairs, not to a proxy worse than chance.
- Decisive pairs (decisive_da_size_both_axes.csv, |gap| > k sqrt2 s, rule 5
  after the cut). k = 2 keeps 9-10 % of mono and 14-15 % of multi pairs; DA
  0.63-0.69 (mono) and 0.65-0.75 (multi); bBPB 0.65-0.72 and 0.75-0.79.
- Proxy size on decisive pairs (decisive_da_size_trend_both_axes.csv): DA(1B)
  - DA(90M) on multi-axis accuracy +0.05 [0.02, 0.08] at k = 0, +0.13 [0.05,
  0.22] at k = 2, +0.15 [0.05, 0.26] at k = 3; on mono-axis accuracy +0.03 to
  +0.10 with intervals including 0 at k <= 2 (+0.16 [0.005, 0.33] at k = 3 on
  309 pairs); bBPB does not rise with size. Holm over the 24 rows (2 pair
  sets x 3 scorings x 4 k): multi-axis accuracy p_holm 0.06 (k = 0), 0.02
  (k = 1, 2), 0.06 (k = 3); every mono-axis row >= 0.96. The size trend is a
  multi-axis accuracy effect, significant after Holm on the k = 1-2 strata only.
- Ties. A tie on either side (7 % of accuracy decisions) is a miss for DA and
  1/2 for the ceiling; counted 1/2, accuracy DA is 0.536-0.554 (mono) and
  0.560-0.593 (multi), level with the deconvolved ceiling.
- bBPB against accuracy on the same benchmark task, size and pair
  (decisive_da_size_bbpb_vs_acc_both_axes.csv): multi-axis +0.07 to +0.12 at
  k = 0 (every interval excludes 0), +0.03 to +0.14 at k = 2 (lower bounds
  -0.01 to 0.06); mono-axis intervals include 0 from k = 2.
- Three-seed 1B reference (seed_reference_da_size_both_axes.csv): the mean of
  three seeds gains 0.00-0.06 over one seed (expected under the noise model
  0.01-0.03), consistent with the noise model and with no gain (every interval
  includes 0).

Sensitivity analysis (model-based; read after the above).
- The plug-in mean Phi(m), m^2 = max(z^2 - 1, 0), is biased upwards (the
  review's simulation: 0.655 against a true 0.619), so 1 - oracle is a lower
  bound on what reference noise costs and the plug-in q and share_recovered
  are understated. Deconvolved ceiling (`npmle`: the distribution of the true
  m from z, z | m folded normal, nonparametric MLE by SQUAREM-accelerated EM
  to a relative log-likelihood change < 1e-8; npmle_converged is True in every
  cell; 95 % interval from 50 cluster resamples): accuracy 0.540-0.546 mono
  (intervals 0.527-0.576) and 0.568-0.573 multi (0.553-0.606); bBPB 0.531
  [0.520, 0.547] mono and 0.549 [0.535, 0.557] multi; 0.52-0.69 over the four
  sd choices (task sd highest, extrap lowest). Accuracy DA sits 0.01-0.04
  below the deconvolved family ceiling. Ties: DA counts a tie on one side only
  (accuracy is quantised by the item count) as a miss and a tie on both sides
  as agreement (0.4-0.5 % of accuracy decisions), the ceiling scores any tie
  1/2; `da_ties_half` counts a tie on either side 1/2 and is the like-for-like comparator
  (`share_tie`, `da_ties_half_minus_ceiling_deconv`).
- q, the DA against a noiseless reference, depends on how the proxy's
  agreement with the true sign varies with the true gap: q(m) constant
  (q_const), Phi(k m) (q_phi_km, k fitted to the DA) or Phi(a + k m)
  (q_phi_akm, a and k fitted to the DA per z bin with r(m, z) = 1 / (1 +
  exp(-2 z m)) the probability that the reference sign is right), bounds k <=
  20, |a| <= 3, `at_bound` flagging a fit on one. Accuracy (no fit on a
  bound): q 0.50-0.81 (mono) and 0.53-0.94 (multi), share of the shortfall a
  noiseless reference recovers 0.00-0.61 (mono) and 0.00-0.87 (multi); at 1B
  0.00-0.61 and 0.10-0.87. Phi(k m) recovers 0.00-0.10 (q close to DA), the
  other two models up to about half or more. The plug-in constant-q
  reading (q_family, with intervals) gives on mono-axis accuracy q 0.52-0.59
  with lower bounds 0.39-0.44 (below chance) and share_recovered intervals
  from -0.16 to +0.43, i.e. including 0.
- Flags. BPB rows (here and in every decisive table) and bBPB rows are
  `interpretable` False, BPB left out of the figure. BPB DA exceeds the plug-in
  ceiling at 90M, 175M, 350M (mono) and 1B (share_noise 1.06-4.0); bBPB DA
  (0.55-0.61) exceeds its deconvolved family ceiling (0.53-0.55) at every
  size, its q_const exceeds 1 and every bBPB q-model fit lands on a bound, so
  the independent-noise model with the family sd is misspecified for bBPB;
  the items sd restores consistency for bBPB at 175M, 600M and 1B (mono)
  only (da_below_ceiling_deconv_<sd>).

1. reference_noise_decomposition_da_size_both_axes.csv: per (axes, rule,
   proxy size), on the rows every sd choice scores (so n differs slightly
   from the decisive tables' k = 0 rows, family sd only), 1 - DA =
   (1 - oracle) + (oracle - DA), oracle = mean Phi(m), z = |gap_ref| /
   (sqrt2 s) (`auto_reference_noise.expectation`), per sd choice; q = 1/2 +
   (DA - 1/2) / (2 oracle - 1), share_recovered = (q - DA) / (1 - DA),
   da_normalised = (DA - 1/2) / (oracle - 1/2), share_noise = (1 - oracle) /
   (1 - DA) beside share_coin_flip = 2 (1 - oracle) (what a DA = 1/2 proxy
   scores: share_noise does not tell a useful proxy from a coin flip); ranges
   over sd choices in _min/_max, 95 % intervals for the family sd from the
   same resamples; the deconvolved ceilings and q models above. share_z_below_1 /
   share_z_above_2: the share of decisions the reference separates by less than one /
   more than two noise units (family sd). ceiling_deconv_minus_da and
   da_ties_half_minus_ceiling_deconv carry intervals paired on the ceiling's 50 resamples, as do
   share_explained_deconv_<family|task> = (1 - deconvolved ceiling) / (1 - DA ties 1/2) and ceiling_deconv_task.
2. seed_reference_da_size_both_axes.csv: the four 1B designs trained at three
   seeds (deep L1, L2, L30-A, L30-B; seeds 1904, 28, 1797; L1 trains English
   only, so 40-52 accuracy and 116 bBPB tasks). Proxies 90M-600M (seed 1904)
   against each 1B seed, the mean of the three, the mean of the two replicates
   (seed 1904 out: its offset cannot enter) and the 1.7B, on one common (task,
   size, pair) population. BPB (two tasks common to the four designs) is left
   out. Expected DA of the 3-seed mean under pure reference noise: with q the
   proxy's agreement with the true sign, DA = 1/2 + (q - 1/2)(2 Phi(m) - 1);
   taking q constant within a cell (a ratio-of-means approximation), averaging
   n seeds gives DA_n = 1/2 + (DA_1 - 1/2) mean(2 Phi(sqrt(n) m) - 1) /
   mean(2 Phi(m) - 1), m from the 3-seed mean's gap (noise sd_1B sqrt(2/3),
   sd_1B the family-pooled 1B sd), DA_1 the mean over the three single seeds.
   proxy_seeds_da_size_mono_axis.csv: the proxy averaged instead (175M, 600M
   at seeds 1904, 64, 313; deep A L1/L2/L50: three pairs, all on the L axis),
   against the 1.7B and the 1B seed 1904, accuracy and bBPB. A three-seed proxy
   against a three-seed reference shares one pair (L1 vs L2), below rule 5.
3. decisive_da_size_both_axes.csv: DA and pairs kept on |gap_1.7B| > k sqrt2 s,
   k = 0 (all), 1, 2, 3. decisive_da_size_trend_both_axes.csv: DA(1B proxy) -
   DA(90M proxy) on the same (task, pair) rows; decisive_da_size_bbpb_vs_acc_
   both_axes.csv: DA(bBPB twin vs bBPB at 1.7B) - DA(accuracy) on the same
   (benchmark task, size, pair), each decisive under its own sd, rule 5 after
   every merge; both carry the two-sided bootstrap p of 0 and its Holm adjustment over
   every row of the table (`p_holm`, the column a "on X only" claim reads).
   decisive_da_size_by_z_both_axes.csv: DA per bin of z (family
   sd; < 1, 1-1.5, 1.5-2, 2-3, > 3), rule 5 within each bin, with pairs, tasks
   and intervals (finer bins than arr/da_by_z.csv).
4. Intervals: 95 % two-way cluster bootstrap over tasks (twins one cluster)
   and families, `auto_reference_noise.boot`; every boot call on one frame
   draws the same resamples (fixed seed), so the parts of one decomposition
   share replicates.
Figure: reference_noise_da_size_both_axes.png (+ .csv): row 1 the
decomposition (mono-axis), row 2 the 1B seed test (multi-axis).

    cd src/signal-and-noise && OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/.. \\
      python analysis/rq02_decisive_pairs/review_reference_noise.py --finals <finals.pkl>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO), str(_REPO.parent)]

from analysis import grids as G  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import load_mask, task_n_items  # noqa: E402
from analysis.rq02_decisive_pairs.auto_reference_noise import (  # noqa: E402
    POOL, boot, min_pairs, pair_frame, pair_sets_of, rule_of, seed_table)
from analysis.utils import (  # noqa: E402
    GRID_SEED, NON_EMB, SMALL_SIZES, TARGET_SIZE, benchmark_family, finals, ladder_frame)

OUT = Path(__file__).parent / "pretraining" / "predictivity" / "review"
RULES = (("accuracy", "Accuracy"), ("bbpb", "bBPB"))
KEYS = ["axes", "rule", "size"]
SD_CHOICES = ("family", "task", "extrap", "items")
ZBINS = [0, 1, 1.5, 2, 3, np.inf]


def phi(z, n=1):
    """Phi(sqrt(n) m) with the plug-in m^2 = max(z^2 - 1, 0) of `expectation`."""
    return norm.cdf(np.sqrt(n * np.clip(np.square(z) - 1, 0, None)))


def family_sd(per_size: pd.Series, rule: pd.Series, size: str | None = None) -> pd.Series:
    """Per task, the replicate-seed sd pooled over its benchmark family (over 175M-1B, or at `size`)."""
    v = (per_size ** 2).rename("v").reset_index()
    v = v[v["size"] == size] if size else v
    fam = pd.Series(rule.index.map(benchmark_family), rule.index)
    return np.sqrt(fam.map(v.groupby(v["task"].map(fam))["v"].mean())).dropna()


def extrapolated_sd(per_size, rule, st: pd.DataFrame) -> pd.Series:
    """The family-pooled 1B sd carried to the reference along the per-scoring 175M -> 1B trend."""
    ratio = st[st["size"] == "ratio 1B/175M"].set_index("rule")["median_sd"]
    b = np.log(ratio) / np.log(NON_EMB["1B"] / NON_EMB["175M"])
    s = family_sd(per_size, rule, "1B")
    return s * (NON_EMB[TARGET_SIZE] / NON_EMB["1B"]) ** rule.reindex(s.index).map(b)


def item_scaled_sd(sd: pd.Series) -> pd.Series:
    """The family-pooled sd spread over the family's tasks as binomial noise, s_t^2 = s_fam^2 (1/n_t) / mean(1/n)
    (tasks.json `n_items`; a bBPB twin reads its original's); the family sd where the count is unknown (BPB)."""
    inv = 1 / pd.Series({t: task_n_items(t.removeprefix("bbpb_")) for t in sd.index})
    w = inv / inv.groupby(sd.index.map(benchmark_family)).transform("mean")
    return (sd * np.sqrt(w)).fillna(sd)


def stack(sets: dict) -> pd.DataFrame:
    return pd.concat([x.dropna(subset=["z"]).assign(axes=k) for k, x in sets.items()], ignore_index=True)


def rule5(d: pd.DataFrame) -> pd.DataFrame:
    """Rule 5 per pair set."""
    return pd.concat([min_pairs(g) for _, g in d.groupby("axes")], ignore_index=True)


def booted(d: pd.DataFrame, cols: dict, keys=KEYS) -> pd.DataFrame:
    """One boot per column on the same frame (same resamples): <name>, <name>_lo, <name>_hi."""
    n_fams = d[["a", "b"]].max().max() + 1
    out = None
    for name, v in cols.items():
        b = boot(d.assign(agree=np.asarray(v, float)), keys, n_fams)
        b = b.rename(columns={"da": name, "lo": f"{name}_lo", "hi": f"{name}_hi"})
        out = b if out is None else out.merge(b.drop(columns=["n_pairs", "n_tasks"]), on=keys)
    return out


def resample_weights(d: pd.DataFrame, B: int = 1000):
    """Per resample, the row weights of `auto_reference_noise.boot` (same seed, task and family clusters)."""
    rng = np.random.default_rng(0)
    t = pd.factorize(d["task"].map(G.base))[0]; nt = t.max() + 1
    a, b, n_fams = d["a"].to_numpy(), d["b"].to_numpy(), d[["a", "b"]].max().max() + 1
    for _ in range(B):
        wt = np.bincount(rng.integers(0, nt, nt), minlength=nt)
        wf = np.bincount(rng.integers(0, n_fams, n_fams), minlength=n_fams)
        yield wt[t] * wf[a] * wf[b]


def resampled_means(d: pd.DataFrame, keys: list, cols: dict, B: int = 1000) -> dict:
    """Per column, the (B, cells) weighted means under `boot`'s resamples (so `boot` on one of these columns gives
    the same percentiles), for statistics that are not a mean of one row value."""
    g = d.groupby(keys, sort=False).ngroup().to_numpy(); ng = g.max() + 1
    out = {c: np.empty((B, ng)) for c in cols}
    for i, w in enumerate(resample_weights(d, B)):
        n = np.bincount(g, w, ng)
        for c, v in cols.items():
            with np.errstate(invalid="ignore"):
                out[c][i] = np.bincount(g, w * np.asarray(v, float), ng) / n
    return out


def with_p(t: pd.DataFrame, d: pd.DataFrame, v, keys=KEYS) -> pd.DataFrame:
    """`booted`'s table `t` of the mean of `v` with its two-sided p of 0 on the normal approximation of `boot`'s
    resamples (estimate / bootstrap SE: a percentile p cannot go below 1/1000, too coarse for Holm)."""
    r = resampled_means(d, keys, {"v": v})["v"]
    est = pd.Series(np.asarray(v, float)).groupby(d.groupby(keys, sort=False).ngroup().to_numpy()).mean().to_numpy()
    return t.assign(p_boot=2 * norm.sf(np.abs(est) / np.nanstd(r, axis=0)))


def holm(t: pd.DataFrame) -> pd.DataFrame:
    """Holm over every row of a table: a claim that an effect holds on one pair set, scoring or k and not on the
    others is a pick among the rows, so only `p_holm` supports it."""
    from statsmodels.stats.multitest import multipletests
    ok = t["p_boot"].notna().to_numpy()
    t = t.reset_index(drop=True)
    t.loc[ok, "p_holm"] = multipletests(t.loc[ok, "p_boot"], method="holm")[1]
    return t


def readings_of(da, oracle) -> dict:
    """What a DA means against an oracle bound F (all from the script's model):
    q = 1/2 + (DA - 1/2) / (2F - 1), the DA against a noiseless reference; share_recovered = (q - DA) / (1 - DA),
    the part of the shortfall a noiseless reference removes; da_normalised = (DA - 1/2) / (F - 1/2), the share of
    the attainable above-chance agreement reached; share_noise = (1 - F) / (1 - DA), which a coin flip
    (DA = 1/2) already scores at share_coin_flip = 2 (1 - F)."""
    q = .5 + (da - .5) / (2 * oracle - 1)
    return {"q": q, "share_recovered": (q - da) / (1 - da), "da_normalised": (da - .5) / (oracle - .5),
            "share_noise": (1 - oracle) / (1 - da), "share_coin_flip": 2 * (1 - oracle)}


GRID = np.concatenate([np.linspace(0, 8, 241), np.linspace(8.25, 60, 160)])


def npmle(z, weight=None, w0=None, tol=1e-8, cap=20000):
    """The distribution w of the true m behind z (z | m folded normal) on GRID: nonparametric MLE by EM with
    SQUAREM acceleration, z binned to 0.02 (optionally weighted), iterated until the relative change of the
    log-likelihood is below `tol` (or `cap` iterations). Returns w, the binned z, their counts, the likelihood
    matrix and whether it converged. `w0` warm-starts the EM (the bootstrap starts from the full-data fit)."""
    h = pd.Series(np.ones(len(z)) if weight is None else weight).groupby(np.round(np.asarray(z, float), 2)).sum()
    h = h[h > 0]
    zz, c = h.index.to_numpy(), h.to_numpy(float)
    L = norm.pdf(zz[:, None] - GRID) + norm.pdf(zz[:, None] + GRID)
    em = lambda w: c @ (L * w / (L @ w)[:, None]) / c.sum()
    ll = lambda w: c @ np.log(L @ w)
    w, old = (np.full(len(GRID), 1 / len(GRID)) if w0 is None else w0), -np.inf
    for i in range(cap):
        w1 = em(w); w2 = em(w1); r, v = w1 - w, w2 - 2 * w1 + w
        al = min(-np.sqrt(r @ r / max(v @ v, 1e-300)), -1.0)
        wn = np.clip(w - 2 * al * r + al ** 2 * v, 0, None); wn = em(wn / wn.sum())
        w = wn if ll(wn) >= ll(w2) else w2
        new = ll(w)
        if abs(new - old) < tol * abs(new):
            return w, zz, c, L, True
        old = new
    return w, zz, c, L, False


def q_models(z, y, w0=None) -> dict:
    """The deconvolved ceiling sum w Phi(m) and the DA a proxy would reach against a noiseless reference under
    three models of its agreement q(m) with the true sign: constant, Phi(k m) (k fitted to the DA:
    sum w [1 - Phi + q (2 Phi - 1)] = DA) and Phi(a + k m) (a, k fitted by least squares to the DA per z bin,
    predicted as E_post[q r + (1 - q)(1 - r) | z], r = 1 / (1 + exp(-2 z m)) the probability that the
    reference's sign is right given m and the observed z). `at_bound` flags a fit on a bound (k 20, a +-3)."""
    from scipy.optimize import minimize
    w, zz, c, L, conv = npmle(z, w0=w0)
    F, da = norm.cdf(GRID), float(np.mean(y))
    lo, hi = 0.0, 20.0
    for _ in range(50):                                                 # q = Phi(k m): DA rises with k
        k = (lo + hi) / 2
        lo, hi = (k, hi) if w @ (1 - F + norm.cdf(k * GRID) * (2 * F - 1)) < da else (lo, k)
    post = L * w; post /= post.sum(1, keepdims=True)
    R = 1 / (1 + np.exp(-2 * np.clip(zz[:, None] * GRID, 0, 50)))
    b = pd.cut(zz, ZBINS, right=False).codes
    cb = np.bincount(b, c, len(ZBINS) - 1)
    obs = (pd.Series(np.asarray(y, float)).groupby(pd.cut(np.asarray(z, float), ZBINS, right=False).codes).mean()
           .reindex(range(len(ZBINS) - 1)).to_numpy())
    def err(p):
        qm = norm.cdf(p[0] + p[1] * GRID)
        pred = (post * (qm * R + (1 - qm) * (1 - R))).sum(1)
        return np.nansum(cb * (np.bincount(b, c * pred, len(ZBINS) - 1) / np.where(cb > 0, cb, np.nan) - obs) ** 2)
    bounds = [(-3, 3), (0, 20)]
    a, k2 = min((minimize(err, x0, bounds=bounds, method="L-BFGS-B") for x0 in ((0, .5), (.5, .1), (-1, 2))),
                key=lambda r: r.fun).x
    ceil = float(w @ F)
    q = {"const": .5 + (da - .5) / (2 * ceil - 1), "phi_km": float(w @ norm.cdf(k * GRID)),
         "phi_akm": float(w @ norm.cdf(a + k2 * GRID))}
    return {"ceiling_deconv": ceil, "npmle_converged": conv, "k": k, "a": a, "k_akm": k2,
            "at_bound": bool(k > 19.99 or k < 1e-6 or abs(a) > 2.999 or k2 > 19.99)} | {
        f"q_{m}": v for m, v in q.items()} | {f"share_recovered_{m}": (v - da) / (1 - da) for m, v in q.items()}


def decomposition(d: pd.DataFrame) -> pd.DataFrame:
    d = rule5(d.dropna(subset=[f"z_{c}" for c in SD_CHOICES]))
    p = {c: phi(d[f"z_{c}"]) for c in SD_CHOICES}
    tie = (d["gap"] == 0) | (d["zp"] == 0)              # a tie on either side: DA a miss (both tied: agree), the ceiling 1/2
    t = booted(d, {"da": d["agree"], "da_ties_half": np.where(tie, .5, d["agree"]), "share_tie": tie,
                   "rest": p["family"] - d["agree"], "share_z_below_1": d["z"] < 1, "share_z_above_2": d["z"] > 2}
               | {f"oracle_{c}": p[c] for c in SD_CHOICES})
    for c in SD_CHOICES:
        t = t.assign(**{f"{k}_{c}": v for k, v in readings_of(t["da"], t[f"oracle_{c}"]).items()})
    r = resampled_means(d, KEYS, {"da": d["agree"], "oracle": p["family"]})
    for k, v in readings_of(r["da"], r["oracle"]).items():
        t[f"{k}_family_lo"], t[f"{k}_family_hi"] = np.nanpercentile(v, [2.5, 97.5], axis=0)
    for k in ("q", "share_recovered", "da_normalised", "share_noise"):
        v = t[[f"{k}_{c}" for c in SD_CHOICES]]
        t[f"{k}_min"], t[f"{k}_max"] = v.min(axis=1), v.max(axis=1)
    rows, x = [], d[d["rule"] != "bpb"]
    cells = list(x.groupby(KEYS).groups.items())
    fits = [npmle(x.loc[ix, "z"])[0] for _, ix in cells]
    fits_task = [npmle(x.loc[ix, "z_task"])[0] for _, ix in cells]
    half = pd.Series(np.where(tie, .5, d["agree"]), d.index)
    wmean = lambda v, w: (w * v).sum() / w.sum()
    reps, task_reps, da_reps, half_reps = [], [], [], []     # the ceilings resampled, and both DAs on the same 50 resamples
    for wb in (pd.Series(w, d.index) for w in resample_weights(d, 50)):
        reps.append([npmle(x.loc[ix, "z"], wb[ix], w0=f)[0] @ norm.cdf(GRID) for (_, ix), f in zip(cells, fits)])
        task_reps.append([npmle(x.loc[ix, "z_task"], wb[ix], w0=f)[0] @ norm.cdf(GRID) for (_, ix), f in zip(cells, fits_task)])
        da_reps.append([wmean(x.loc[ix, "agree"].astype(float), wb[ix]) for _, ix in cells])
        half_reps.append([wmean(half[ix], wb[ix]) for _, ix in cells])
    reps, task_reps, da_reps, half_reps = np.array(reps), np.array(task_reps), np.array(da_reps), np.array(half_reps)
    for (key, ix), f, rep_, task_, da_, half_ in zip(cells, fits, reps.T, task_reps.T, da_reps.T, half_reps.T):
        g = x.loc[ix]
        r = q_models(g["z"], g["agree"], w0=f)
        r |= {f"ceiling_deconv_{c}": float(npmle(g[f"z_{c}"])[0] @ norm.cdf(GRID)) for c in SD_CHOICES[1:]}
        r["ceiling_deconv_family_lo"], r["ceiling_deconv_family_hi"] = np.percentile(rep_, [2.5, 97.5])
        r["ceiling_deconv_minus_da_lo"], r["ceiling_deconv_minus_da_hi"] = np.percentile(rep_ - da_, [2.5, 97.5])
        r["da_ties_half_minus_ceiling_deconv_lo"], r["da_ties_half_minus_ceiling_deconv_hi"] = np.percentile(half_ - rep_, [2.5, 97.5])
        r["ceiling_deconv_task_lo"], r["ceiling_deconv_task_hi"] = np.percentile(task_, [2.5, 97.5])
        for c, v in (("family", rep_), ("task", task_)):     # the share of 1 - DA (ties 1/2) the ceiling explains
            r[f"share_explained_deconv_{c}_lo"], r[f"share_explained_deconv_{c}_hi"] = np.percentile((1 - v) / (1 - half_), [2.5, 97.5])
        rows.append(dict(zip(KEYS, key)) | r)
    t = t.merge(pd.DataFrame(rows).rename(columns={"ceiling_deconv": "ceiling_deconv_family"}), on=KEYS, how="left")
    qm = t[[f"q_{m}" for m in ("const", "phi_km", "phi_akm")]]
    t["q_model_min"], t["q_model_max"] = qm.min(axis=1), qm.max(axis=1)
    t["share_recovered_model_min"], t["share_recovered_model_max"] = [(t[c] - t["da"]) / (1 - t["da"])
                                                                      for c in ("q_model_min", "q_model_max")]
    for c in SD_CHOICES:
        t[f"da_below_ceiling_deconv_{c}"] = t["da"] <= t[f"ceiling_deconv_{c}"]
    t["da_ties_half_minus_ceiling_deconv"] = t["da_ties_half"] - t["ceiling_deconv_family"]
    t["ceiling_deconv_minus_da"] = t["ceiling_deconv_family"] - t["da"]
    for c in ("family", "task"):
        t[f"share_explained_deconv_{c}"] = (1 - t[f"ceiling_deconv_{c}"]) / (1 - t["da_ties_half"])
    return t.assign(interpretable=(t["rule"] != "bpb") & t["da_below_ceiling_deconv_family"])


def relabel(fin: pd.DataFrame, sizes, designs, seeds) -> pd.DataFrame:
    """`fin` with the runs of `designs` at `sizes` replaced by those of `seeds`, named as the seed-1904
    family: pair_frame's pivot then averages them. A (size, design, task) needs every seed."""
    f = fin.assign(design=fin["family"].str.replace(r"-seed\d+$", "", regex=True))
    hit = f["size"].isin(sizes) & f["design"].isin(designs)
    r = f[hit & f["seed"].isin(seeds)]
    r = r[r.groupby(["size", "design", "task"])["seed"].transform("nunique") == len(seeds)]
    r = r.assign(family=r["design"] + f"-seed{GRID_SEED}", seed=GRID_SEED)
    return pd.concat([f[~hit], r]).drop(columns="design")


def designs_with_seeds(fin: pd.DataFrame, size: str) -> tuple[list, list]:
    f = fin[fin["size"] == size].assign(design=lambda x: x["family"].str.replace(r"-seed\d+$", "", regex=True))
    n = f.groupby("design")["seed"].nunique()
    designs = sorted(n[n >= 3].index)
    return designs, sorted(f[f["design"].isin(designs)]["seed"].unique())


def readings(fin, rule, mask, frames: dict, sizes, fams) -> pd.DataFrame:
    """(task, size, pair) rows every reading scores (rule 13), one agree_<reading> and z_<reading> column each;
    accuracy and bBPB only."""
    wide = None
    for name, (f, sd, ref) in frames.items():
        d = pair_frame(f, rule, sd, sd, mask, None, sizes, ref=ref, fams=fams)
        d = d.rename(columns={"agree": f"agree_{name}", "z": f"z_{name}"}).drop(columns=["z05", "zp", "agree_avg", "gap"])
        wide = d if wide is None else wide.merge(d[["task", "size", "pair", f"agree_{name}", f"z_{name}"]],
                                                on=["task", "size", "pair"])
    wide = wide[wide["rule"] != "bpb"]
    return wide.assign(z=1.0, **{c: wide[c].astype(float) for c in wide if c.startswith("agree_")})


def expected(d: pd.DataFrame, da1: pd.Series, zmean: str, n: int) -> pd.Series:
    """DA of an n-seed mean predicted from the single-seed DA under pure noise (ratio of means), m from the
    mean's own z."""
    m1, mn = phi(d[zmean], 1 / n), phi(d[zmean])
    g = d.assign(g1=2 * m1 - 1, gn=2 * mn - 1, o1=m1, on=mn).groupby(KEYS)[["g1", "gn", "o1", "on"]].mean()
    return g.assign(da_expected=.5 + (da1.reindex(g.index) - .5) * g["gn"] / g["g1"])


def seed_reference(fin, rule, mask, sd1B, sd) -> pd.DataFrame:
    designs, seeds = designs_with_seeds(fin, "1B")
    reps = [s for s in seeds if s != GRID_SEED]
    print("1B three-seed designs:", designs, seeds)
    frames = {f"1B_seed{s}": (relabel(fin, ["1B"], designs, [s]), sd1B, "1B") for s in seeds}
    frames |= {"1B_mean3": (relabel(fin, ["1B"], designs, seeds), sd1B / np.sqrt(3), "1B"),
               "1B_mean_reps": (relabel(fin, ["1B"], designs, reps), sd1B / np.sqrt(2), "1B"),
               "17B": (fin, sd, TARGET_SIZE)}
    w = stack(pair_sets_of(readings(fin, rule, mask, frames, [s for s in SMALL_SIZES if s != "1B"],
                                    [f"{d}-seed{GRID_SEED}" for d in designs])))
    single = w[[f"agree_1B_seed{s}" for s in seeds]].mean(axis=1)
    cols = {f"da_{k}": w[f"agree_{k}"] for k in frames} | {
        "da_single_avg": single, "gain_mean3": w["agree_1B_mean3"] - single,
        "gain_mean_reps": w["agree_1B_mean_reps"] - single,
        "seed1904_minus_reps": w[f"agree_1B_seed{GRID_SEED}"] - w[[f"agree_1B_seed{s}" for s in reps]].mean(axis=1)}
    t = booted(w, cols).set_index(KEYS)
    e3 = expected(w, t["da_single_avg"], "z_1B_mean3", 3)
    t = t.assign(oracle_single=e3["o1"], oracle_mean3=e3["on"], da_mean3_expected=e3["da_expected"],
                 gain_mean3_expected=e3["da_expected"] - t["da_single_avg"])
    return t.reset_index()


def proxy_seeds(fin, rule, mask, per_size, sd) -> pd.DataFrame:
    designs, seeds = designs_with_seeds(fin, "600M")
    print("proxy three-seed designs:", designs, seeds)
    fams = [f"{d}-seed{GRID_SEED}" for d in designs]
    rows = []
    for ref, rsd in ((TARGET_SIZE, sd), ("1B", family_sd(per_size, rule, "1B"))):
        for size in ("175M", "600M"):
            psd = family_sd(per_size, rule, size) / np.sqrt(3)       # the proxy mean's own noise unit
            P = relabel(fin, [size], designs, seeds)
            w = readings(fin, rule, mask, {"proxy_seed1904": (fin, rsd, ref), "proxy_mean3": (P, rsd, ref)}, [size], fams)
            dp = pair_frame(P, rule, psd, psd, mask, None, [size], ref=ref, fams=fams)
            w = w.merge(dp[["task", "size", "pair", "zp"]], on=["task", "size", "pair"])
            w = pair_sets_of(w)["mono-axis"].assign(axes="mono-axis")
            t = booted(w, {"da_proxy_seed1904": w["agree_proxy_seed1904"], "da_proxy_mean3": w["agree_proxy_mean3"],
                           "gain": w["agree_proxy_mean3"] - w["agree_proxy_seed1904"]}).set_index(KEYS)
            e = expected(w, t["da_proxy_seed1904"], "zp", 3)
            rows.append(t.assign(reference=ref, da_mean3_expected=e["da_expected"],
                                 gain_expected=e["da_expected"] - t["da_proxy_seed1904"]).reset_index())
    return pd.concat(rows, ignore_index=True)


def decisive(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tabs, trend, twin = [], [], []
    n_all = d.groupby(KEYS).size()
    on = ["axes", "task", "pair"]
    for k in (0, 1, 2, 3):
        x = rule5(d[d["z"] > k] if k else d)
        x = x.assign(agree=x["agree"].astype(float))
        t = booted(x, {"da": x["agree"]})
        tabs.append(t.assign(k=k, share_pairs_kept=t["n_pairs"].to_numpy() / n_all.reindex(
            pd.MultiIndex.from_frame(t[KEYS])).to_numpy()))
        m = x[x["size"] == "90M"].merge(x[x["size"] == "1B"][on + ["rule", "agree"]], on=on + ["rule"], suffixes=("", "_1b"))
        m = rule5(m)
        m = m.assign(size="1B-90M", da_diff=m["agree_1b"] - m["agree"])
        trend.append(with_p(booted(m, {"da_diff": m["da_diff"]}), m, m["da_diff"]).assign(k=k))
        acc, bb = x[x["rule"] == "accuracy"], x[x["rule"] == "bbpb"]
        m = acc.merge(bb.assign(task=bb["task"].str.replace(r"^bbpb_", "", regex=True))[on + ["size", "agree"]],
                      on=on + ["size"], suffixes=("", "_bb"))
        m = rule5(m)
        m = m.assign(rule="bbpb-accuracy")
        twin.append(with_p(booted(m, {"da_diff": m["agree_bb"] - m["agree"], "da_acc": m["agree"], "da_bbpb": m["agree_bb"]}),
                           m, m["agree_bb"] - m["agree"]).assign(k=k))
    flag = lambda x: x.assign(interpretable=x["rule"] != "bpb")      # BPB: the seed sd unit does not fit (decomposition)
    return flag(pd.concat(tabs)), holm(flag(pd.concat(trend))), holm(pd.concat(twin))


def figure(dec: pd.DataFrame, sr: pd.DataFrame, path: Path) -> None:
    """Row 1 (mono-axis): observed DA, the rest up to the ceiling reference noise sets (the oracle bound), the
    ceiling itself, and q, the DA against a noiseless reference. Row 2 (multi-axis): DA against single 1B seeds,
    their 3-seed mean and its expected value. Populations are read from the tables."""
    import matplotlib.pyplot as plt
    from analysis import style as S
    plt.rcParams.update(S.RC)
    fig, axs = plt.subplots(2, 2, figsize=(8.5, 7.2))
    x = np.arange(len(SMALL_SIZES))
    drawn = []
    for ax, (r, lab) in zip(axs[0], RULES):
        g = dec[(dec["axes"] == "mono-axis") & (dec["rule"] == r)].set_index("size").reindex(SMALL_SIZES)
        top = np.maximum(g["da"], g["oracle_family"])
        ax.bar(x, g["da"], color=S.RAMP[2], label="DA observed")
        ax.bar(x, top - g["da"], bottom=g["da"], color=S.RAMP[0], label="Below the ceiling: scale change, proxy noise")
        ax.bar(x, 1 - top, bottom=top, color=S.GRID, label="Above the ceiling set by reference noise")
        ax.errorbar(x, g["da"], yerr=[g["da"] - g["da_lo"], g["da_hi"] - g["da"]], fmt="none", color=S.INK, lw=1, capsize=2)
        ax.errorbar(x + .22, g["q_family"], yerr=[g["q_family"] - g["q_family_lo"], g["q_family_hi"] - g["q_family"]],
                    fmt="o", ms=3.5, color=S.SERIES[1], capsize=2, label="DA against a noiseless reference (constant q, plug-in)")
        for c, m in (("task", "v"), ("extrap", "^"), ("items", "x")):
            ax.plot(x, g[f"oracle_{c}"], m, ms=4, color=S.INK, mfc="none", label=f"Ceiling, {c} sd")
        ax.plot(x - .22, g["ceiling_deconv_family"], "_", ms=9, mew=1.5, color=S.SERIES[0], label="Ceiling, deconvolved")
        ax.set_xticks(x); ax.set_xticklabels(SMALL_SIZES); ax.axhline(.5, color=S.MUTED, lw=.7, ls=":")
        ax.set_ylim(0, max(1, dec.loc[dec["rule"] != "bpb", "q_family_hi"].max()) + .03)
        ax.set_title(lab, loc="left", fontsize=9); S.clean(ax); drawn.append(g.reset_index().assign(panel="decomposition"))
    axs[0, 0].set_ylabel("Share of decisions")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), fontsize=6.3, frameon=False, ncol=3, loc="upper left",
               bbox_to_anchor=(.01, .965))
    px = [s for s in SMALL_SIZES if s != "1B"]
    x = np.arange(len(px))
    for ax, (r, lab) in zip(axs[1], RULES):
        g = sr[(sr["axes"] == "multi-axis") & (sr["rule"] == r)].set_index("size").reindex(px)
        for c in [c for c in g if c.startswith("da_1B_seed") and not c.endswith(("_lo", "_hi"))]:
            ax.plot(x - .1, g[c], "o", ms=3, color=S.MUTED, mfc="none")
        ax.plot([], [], "o", ms=3, color=S.MUTED, mfc="none", label="One 1B seed")
        ax.errorbar(x, g["da_1B_mean3"], yerr=[g["da_1B_mean3"] - g["da_1B_mean3_lo"], g["da_1B_mean3_hi"] - g["da_1B_mean3"]],
                    fmt="s", ms=4, color=S.RAMP[3], capsize=2, label="Mean of three 1B seeds")
        ax.plot(x + .1, g["da_mean3_expected"], "D", ms=4, color=S.SERIES[1], mfc="none", label="Expected under pure noise")
        ax.plot(x + .2, g["da_17B"], "^", ms=4, color=S.INK, mfc="none", label=f"{TARGET_SIZE} seed {GRID_SEED}")
        ax.set_xticks(x); ax.set_xticklabels(px); ax.set_ylim(.3, 1.02); ax.axhline(.5, color=S.MUTED, lw=.7, ls=":")
        ax.set_xlabel("Proxy size"); ax.set_title(lab, loc="left", fontsize=9)
        ax.grid(color=S.GRID, lw=.6); S.clean(ax); drawn.append(g.reset_index().assign(panel="seed_reference"))
    axs[1, 0].set_ylabel("Decision accuracy"); axs[1, 0].legend(fontsize=6.3, frameon=False, loc="lower left")
    fig.tight_layout(rect=(0, 0, 1, .9), h_pad=3.2)
    rng = lambda t, r: "-".join(dict.fromkeys(str(v) for v in t.loc[t["rule"] == r, "n_tasks"].agg(["min", "max"])))
    m, s = dec[dec["axes"] == "mono-axis"], sr[sr["axes"] == "multi-axis"]
    fig.text(.01, .985, f"DA-size against {TARGET_SIZE}, mono-axis pairs, gated, >= 3 pairs per task ({rng(m, 'accuracy')} "
             f"accuracy, {rng(m, 'bbpb')} bBPB tasks); ceiling = mean Phi(m), family-pooled seed sd", fontsize=7.5, color=S.MUTED)
    fig.text(.01, .445, f"DA-size of 90M-600M against 1B, multi-axis pairs over the 4 designs at 3 seeds "
             f"({rng(s, 'accuracy')} accuracy, {rng(s, 'bbpb')} bBPB tasks), 95 % bootstrap", fontsize=7.5, color=S.MUTED)
    fig.savefig(path, dpi=200)
    pd.concat(drawn, ignore_index=True).to_csv(path.with_suffix(".csv"), index=False)


def main(out: Path, cache: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fin = pd.read_pickle(cache) if cache.exists() else finals(ladder_frame("predictivity_seeds", above_reference=True))
    fin = fin[(fin["size"] != "3B") & (fin["frac"] > .99)]          # the bBPB store stops early on 11 cells: no final
    rule = rule_of(fin["task"].unique())
    mask = load_mask(POOL)
    per_size, sd_task, st = seed_table(fin, rule)
    sd = family_sd(per_size, rule)
    ext = extrapolated_sd(per_size, rule, st)
    items = item_scaled_sd(sd)
    print(pd.DataFrame({"family": sd, "task": sd_task, "extrap": ext, "items": items}).groupby(rule).median().to_string())

    d = stack(pair_sets_of(pair_frame(fin, rule, sd, sd_task, mask, None, SMALL_SIZES)))
    d = d.rename(columns={"z05": "z_task"}).assign(z_family=d["z"], **{
        f"z_{c}": d["z"] * (sd / s).reindex(d["task"]).to_numpy() for c, s in (("extrap", ext), ("items", items))})
    dec = decomposition(d)
    dec.to_csv(out / "reference_noise_decomposition_da_size_both_axes.csv", index=False); print(dec.round(3).to_string())
    tabs, trend, twin = decisive(d)
    tabs.to_csv(out / "decisive_da_size_both_axes.csv", index=False); print(tabs.round(3).to_string())
    bz = d.assign(zbin=pd.cut(d["z"], ZBINS, right=False).astype(str), agree=d["agree"].astype(float))
    bz = pd.concat([rule5(g) for _, g in bz.groupby("zbin")], ignore_index=True)          # rule 5 within each bin
    bz = booted(bz, {"da": bz["agree"]}, KEYS + ["zbin"]).assign(interpretable=lambda x: x["rule"] != "bpb")
    bz.to_csv(out / "decisive_da_size_by_z_both_axes.csv", index=False); print(bz.round(3).to_string())
    trend.to_csv(out / "decisive_da_size_trend_both_axes.csv", index=False); print(trend.round(3).to_string())
    twin.to_csv(out / "decisive_da_size_bbpb_vs_acc_both_axes.csv", index=False); print(twin.round(3).to_string())
    del d

    sr = seed_reference(fin, rule, mask, family_sd(per_size, rule, "1B"), sd)
    sr.to_csv(out / "seed_reference_da_size_both_axes.csv", index=False); print(sr.round(3).to_string())
    ps = proxy_seeds(fin, rule, mask, per_size, sd)
    ps.to_csv(out / "proxy_seeds_da_size_mono_axis.csv", index=False); print(ps.round(3).to_string())
    figure(dec, sr, out / "reference_noise_da_size_both_axes.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--finals", type=Path, required=True, help="pickle of finals(ladder_frame('predictivity_seeds', above_reference=True))")
    a = ap.parse_args()
    main(a.out, a.finals)
