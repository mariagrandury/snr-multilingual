"""RQ15 — Do our ladder's loss trends match ATLAS (Longpre et al., arXiv 2510.22037)?

Per-language bits per byte at the final checkpoint of every ladder cell, read
against the ATLAS findings that this design can test. Outputs (pretraining/<pool>/):

    token_shares.csv                       (L, data, language) -> share of training tokens, and its source
    token_share_validation.csv/.png        the reconstruction against rq02's exact scheme-A L50 shares
    seed_noise_bpb.csv / seed_noise_yardstick.csv   BPB seed SD per replicated cell; English SD per size
    seed_noise_run_level.csv               a run's common log-BPB seed shift and the per-language rest (the 3B noise in (ii) draws)
    populations_coverage.csv               sizes, L and builds per ladder (the populations are not design-matched)
    a1_english_penalty.csv/.png            model-free curse: English BPB at L vs L2 (and vs L8, for 3B), per size
    a1_english_penalty_trend.csv           slope of the penalty over log10 N, 90M-1.7B, 90M-3B and their paired difference
    a1_english_fit.csv, a1_english_fit_ci.csv   E + A K^phi N^-alpha (+ C N^-gamma) on English, L >= 2, per population
    a1_english_fit_3b_extrapolation.csv    the 90M-1.7B fit scored on the held-out 3B cells
    a2_reduced_form.csv, a2_reduced_form_eval.csv, a2_design_collinearity.csv   log BPB = c_lang + kappa log K - a log N - b log D
    a2_eq7_fit.csv/.png                    ATLAS Eq. 7, language-scale form (E, A, B per language) and the shared-A,B form
    a2_eq7_bootstrap.csv, a2_eq7_cell_bootstrap.csv, a2_eq7_size_jackknife.csv, a2_eq7_profile.csv, a2_eq7_eval.csv, a2_iso_loss.csv, a2_eq7_per_language.csv
    a2_repetition.csv                      the L2 cells over one epoch, and the fits without them
    a3_exponents.csv                       per (language, L, data, ladder): log-log slope and the offset fit
    a3_exponents_summary.csv/.png          English vs median non-English exponent per (data, L), deep
    a3_english_exponent_vs_L1.csv, a3_non_english_exponent_vs_L8.csv(_per_language), a3_exponents_3b_diff.csv
    a3_exponents_3b_extrapolation.csv      each deep series' 90M-1.7B log-log fit scored on its held-out 3B cell
    a4_transfer.csv                        untrained targets in three contrasts (vs L1, B vs A, vs L8), share differences
    a4_transfer_fit.csv/.png               pair fixed effects, OLS and Huber, cluster bootstraps over target languages and over scripts
    a4_per_target_tests.csv                one test per target language, Holm-adjusted
    populations_summary.csv/.png           population x estimate (architecture robustness, addendum 3)
    a5_synthesis.csv                       one row per ATLAS claim, verdict by a stated rule

Rule exceptions, stated where they apply (`!!! RULE n:` lines, the README blocks, the captions):
  - rule 2: A4 reads untrained languages (the transfer question, as rq06 does), so the
    frame is loaded with `untrained=True`; every other analysis keeps trained languages only.
  - rule 10: every fit is run twice, (i) 90M-1.7B (primary) and (ii) 90M-3B with the 3B cells
    loaded through `above_reference=True` (user decision 2026-12-07; rq10 is otherwise the
    only reader of the 3B rung). The 3B rows carry `version = "ii"` / a `with_3b` flag.

    python analysis/rq15_atlas_comparison/atlas.py [--pool predictivity_seeds] [--out-dir DIR] [--cache PKL]
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import textwrap
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import chi2, linregress, t as t_dist

_SND = Path(__file__).resolve().parents[2]
_SRC = Path(__file__).resolve().parents[3]
for p in (_SND, _SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from evals.scripts.utils.configs import DEFAULT_LANGUAGES_JSON, fineweb_language, load_models, load_pools  # noqa: E402
from analysis import style as S  # noqa: E402
from analysis.autodoc import md_table, replace_block  # noqa: E402
from analysis.paths import DECISION_ACCURACY  # noqa: E402
from analysis.utils import (  # noqa: E402
    ANALYSIS_SIZES, GRID_SEED, NON_EMB, UNMATCHED_PAIRS, finals, ladder_frame, language_token_share, size_order,
    train_tokens, trained_bpb_tasks)
from pretrain.launch_trainings import DATA_SCHEMES, EN_SHARE, cell_fineweb_subsets  # noqa: E402
from snr.download.ladder import ladder_dir  # noqa: E402

HERE = Path(__file__).resolve().parent
CANONICAL = "predictivity_seeds"
GEN = "atlas.py --pool predictivity_seeds"
SHARE_L50_CSV = DECISION_ACCURACY / "pretraining" / "predictivity" / "reliability_da_size_vs_language_share_multi_axes.csv"
FW2_CSV = _SRC / "pretrain" / "data" / "fineweb2-language-distribution.csv"
EN = "bpb_dclm"
N_BOOT = 1000
N_BOOT_SLOW = 200      # Eq. 7 on the robustness populations (~0.1 s a fit)
N_BOOT_LANG = 100      # Eq. 7 per language (one language, ~0.07 s a fit)
RNG = 20261207
# architecture populations (addendum 3): deep is primary; a multi-ladder population gets a per-ladder offset
POPULATIONS = {"deep": ("deep",), "deep+shallow": ("deep", "shallow"), "deep+swiglu": ("deep", "swiglu"),
               "deep+muon": ("deep", "muon"), "deep+swiglu+muon": ("deep", "swiglu", "muon"),
               "all ladders": ("deep", "shallow", "swiglu", "muon")}
# the L2 builds' realised second-language tokens. No module exposes them: RULES.md ("Second-language
# repetition") and the DATA_SCHEMES comment in launch_trainings.py quote them; keep the three in step.
L2_BUILD_TOKENS = {"A": 72.8e9, "ZH": 52.0e9, "ES": 23.9e9}
# ATLAS (App. B.7.1): phi, psi printed; phi/alpha and psi/beta implied by the r = 4 rule
# (model x1.4, total data x2.74), so alpha ~ 0.45 and beta ~ 0.15 are derived, not printed
ATLAS_PHI, ATLAS_PSI = 0.11, -0.04
ATLAS_PHI_ALPHA, ATLAS_PSI_BETA = np.log(1.4) / np.log(4), np.log(2.74) / np.log(4) - 1
mpl.rcParams.update(S.RC)


# --------------------------------------------------------------------------- data

def load_finals(pool: str, cache: Path | None) -> pd.DataFrame:
    """BPB finals of every cell, 90M-3B. One load with `above_reference=True`
    (rule 10 exception, flagged by `with_3b`) and `untrained=True` (rule 2
    exception, A4 only); the 90M-1.7B rows are exactly what the default loader
    returns, since `above_reference` only widens the size filter."""
    if cache is not None and cache.exists():
        fin = pd.read_pickle(cache)
    else:
        df = ladder_frame(pool, untrained=True, above_reference=True)
        fin = finals(df[df["kind"] == "bpb"])
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            fin.to_pickle(cache)
    fin = fin[fin["task"] != "bpb_macro"].copy()
    fin["with_3b"] = ~fin["size"].isin(ANALYSIS_SIZES)
    # N = the cell's own non-embedding count (models.json, the source of the budget D = 100 N
    # too), not the size label: shallow differs from deep at a size, and labels are rounded
    models = load_models()
    fin["N"] = fin["model"].map(lambda m: float(models[m]["n_non_emb"]))
    return fin


def language_meta(tasks) -> pd.DataFrame:
    """task -> subset, iso2, script (the subset's ISO 15924 suffix), top-level family
    (languages.json, else the FineWeb-2 table) and genus (languages.json's second
    family level; NaN where it has none)."""
    langs = json.loads(Path(DEFAULT_LANGUAGES_JSON).read_text())["languages"]
    fw = pd.read_csv(FW2_CSV)
    fw = fw[fw["split"] == "train"].set_index("subset")
    rows = []
    for t in tasks:
        sub = t[len("bpb_"):]
        iso = fineweb_language(sub)
        fam = langs.get(iso, {}).get("family") or (fw.at[sub, "family"] if sub in fw.index else "?")
        parts = [x.strip() for x in str(fam).split(",")]
        rows.append({"task": t, "subset": sub, "iso2": iso, "script": "Latn" if sub == "dclm" else sub.split("_")[1],
                     "family": parts[0], "genus": parts[1] if len(parts) > 1 else np.nan})
    return pd.DataFrame(rows).set_index("task")


# --------------------------------------------------------------------------- token shares

def estimated_tokens() -> tuple[dict[str, float], pd.DataFrame]:
    """Each FineWeb-2 subset's estimated-token weight (the builder's allocation
    base). Scheme A-L50 at T = 1 allocates proportionally to it, so rq02's exact
    `share_L50` IS that weight for the 48 languages it lists; the one it leaves out
    (fewer than three tasks) gets the remainder of the 50 % half. Subsets outside
    A-L50 fall back to train-split bytes x the median tokens-per-byte of A-L50
    (no ladder list needs it today: every scheme-B L8-L30 language is in A-L50)."""
    s50 = pd.read_csv(SHARE_L50_CSV).drop_duplicates("language").set_index("language")["share_L50"]
    fw = pd.read_csv(FW2_CSV)
    fw_bytes = fw[fw["split"] == "train"].set_index("subset")["utf8_bytes"].astype(float)
    a50 = cell_fineweb_subsets(50, "A")
    est = {s: float(s50[fineweb_language(s)]) for s in a50 if fineweb_language(s) in s50.index}
    missing = [s for s in a50 if s not in est]
    rem = EN_SHARE / 100 - sum(est.values())
    for s in missing:
        est[s] = rem / len(missing)
    ratio = float(np.median([est[s] / fw_bytes[s] for s in a50]))
    bytes_share = {s: fw_bytes[s] / sum(fw_bytes[a] for a in a50) * EN_SHARE / 100 for s in a50}
    val = pd.DataFrame([{"subset": s, "language": fineweb_language(s),
                         "share_L50_rq02": float(s50.get(fineweb_language(s), np.nan)),
                         "share_reconstructed": est[s], "from_remainder": s in missing,
                         "share_bytes_proportional": bytes_share[s]} for s in a50])
    val["rel_err_bytes"] = val["share_bytes_proportional"] / val["share_reconstructed"] - 1
    for s, b in fw_bytes.items():
        est.setdefault(s, b * ratio)
    return est, val


def token_shares(L: int, data: str, est: dict) -> tuple[dict[str, float], str]:
    """subset -> share of a cell's training tokens ('dclm' = English) and the source."""
    en = EN_SHARE / 100
    if L == 1:
        return {"dclm": 1.0}, "L1 (all English)"
    subs = cell_fineweb_subsets(L, data)
    if len(subs) == 1:
        return {"dclm": en, subs[0]: 1 - en}, "single second language"
    plan = language_token_share(L, data)
    if plan is not None:      # on the cluster: the builder's own plan, folded per language (subsets re-split by estimate)
        by_lang = {}
        for s in subs:
            by_lang.setdefault(fineweb_language(s), []).append(s)
        out = {"dclm": en}
        for lang, ss in by_lang.items():
            w = np.array([est[s] for s in ss])
            out.update({s: plan.get(lang, 0) * wi / w.sum() for s, wi in zip(ss, w)})
        split = any(len(ss) > 1 for ss in by_lang.values())
        return out, "plan (per language; subsets split by estimate)" if split else "plan"
    T = DATA_SCHEMES[data]["temp"]
    w = np.array([est[s] for s in subs]) ** (1 / T)
    return {"dclm": en, **{s: (1 - en) * wi / w.sum() for s, wi in zip(subs, w)}}, f"reconstructed (T={T:g})"


def all_shares(fin: pd.DataFrame, est: dict) -> pd.DataFrame:
    rows = []
    for (L, data) in fin[["L", "data"]].drop_duplicates().itertuples(index=False):
        sh, src = token_shares(int(L), data, est)
        rows += [{"L": int(L), "data": data, "task": f"bpb_{s}", "share": v, "source": src} for s, v in sh.items()]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- statistics

def seed_noise(fin: pd.DataFrame, shares: pd.DataFrame) -> pd.DataFrame:
    """BPB seed SD per replicated (size, L, data, task), deep, trained languages only."""
    f = fin[fin["ladder"] == "deep"].merge(shares[["L", "data", "task"]], on=["L", "data", "task"])
    f["lp"] = np.log(f["primary_score"])
    g = f.groupby(["size", "L", "data", "task"])
    sd = g["primary_score"].agg(sd="std", n_seeds="size").join(g["lp"].std().rename("sd_log")).reset_index()
    return sd[sd["n_seeds"] > 1]


def run_level_noise(fin: pd.DataFrame, shares: pd.DataFrame) -> pd.DataFrame:
    """Seed noise of a whole run in log BPB, from the deep replicated cells with two or
    more trained languages: a seed's deviation from the cell's seed mean, split into
    the part every language of the run shares (its mean over languages: `sd_run`) and
    the rest (`sd_idio`). The 3B cells are single runs, so a (ii) draw adds this noise
    to them; resampling languages alone would hold the run's common shift fixed."""
    f = fin[fin["ladder"] == "deep"].merge(shares[["L", "data", "task"]], on=["L", "data", "task"])
    f = f.assign(lp=np.log(f["primary_score"]))
    keys = ["size", "L", "data"]
    f = f[f.groupby(keys)["seed"].transform("nunique") > 1]
    f = f[f.groupby(keys)["task"].transform("nunique") > 1]
    f["dev"] = f["lp"] - f.groupby(keys + ["task"])["lp"].transform("mean")
    common = f.groupby(keys + ["seed"])["dev"].mean().rename("common").reset_index()
    f = f.merge(common, on=keys + ["seed"])
    n_seeds = f.groupby(keys)["seed"].nunique()
    n_tasks = f.groupby(keys)["task"].nunique()
    ss_c = common.groupby(keys)["common"].apply(lambda v: (v ** 2).sum())
    ss_i = (f["dev"] - f["common"]).pow(2).groupby([f[k] for k in keys]).sum()
    rows = [{"cell": f"{s}|{d}-L{L}", "n_seeds": int(n_seeds[(s, L, d)]), "n_languages": int(n_tasks[(s, L, d)]),
             "sd_run": float(np.sqrt(ss_c[(s, L, d)] / (n_seeds[(s, L, d)] - 1))),
             "sd_idio": float(np.sqrt(ss_i[(s, L, d)] / ((n_seeds[(s, L, d)] - 1) * (n_tasks[(s, L, d)] - 1))))}
            for (s, L, d) in ss_c.index]
    out = pd.DataFrame(rows)
    pooled = {"cell": "pooled (RMS)", "n_seeds": int(out["n_seeds"].max()), "n_languages": int(out["n_languages"].sum()),
              "sd_run": float(np.sqrt((out["sd_run"] ** 2).mean())), "sd_idio": float(np.sqrt((out["sd_idio"] ** 2).mean()))}
    return pd.concat([out, pd.DataFrame([pooled])], ignore_index=True)


def shock3b(df: pd.DataFrame, rng, sd_run: float, sd_idio: float = 0.0) -> np.ndarray:
    """A seed-noise draw in log BPB for the 3B rows of `df` (zero elsewhere): one common
    shift per 3B run plus an independent one per row."""
    s = np.zeros(len(df))
    m = df["with_3b"].to_numpy(bool)
    if m.any():
        codes, uniq = pd.factorize(df["model"].to_numpy()[m])
        s[m] = rng.normal(0, sd_run, len(uniq))[codes] + rng.normal(0, sd_idio, int(m.sum()))
    return s


def jk_ci(est, thetas):
    """Jackknife interval: est +- t(0.975, n - 1) x the jackknife SE of the n leave-one-out fits
    (n = 6 sizes gives t = 2.57, not 1.96)."""
    t = np.asarray(thetas, float)
    se = np.sqrt((len(t) - 1) / len(t) * ((t - t.mean()) ** 2).sum())
    q = t_dist.ppf(0.975, len(t) - 1)
    return est - q * se, est + q * se


def en_seed_sd(noise: pd.DataFrame) -> tuple[dict, float, pd.DataFrame]:
    """English seed SD pooled per size (RMS over the replicated cells), the pooled
    value across sizes (the stand-in at sizes without replicates), and the table."""
    e = noise[noise["task"] == EN]
    by_size = e.groupby("size")["sd"].apply(lambda v: float(np.sqrt((v ** 2).mean()))).to_dict()
    pooled = float(np.sqrt((e["sd"] ** 2).mean()))
    sizes = size_order(list(ANALYSIS_SIZES) + ["3B"])
    yard = pd.DataFrame([{"size": s, "replicated_cells": ", ".join(
        f"{r.data}-L{r.L}" for r in e[e["size"] == s].itertuples()) or "none",
        "n_seeds": int(e[e["size"] == s]["n_seeds"].max()) if s in by_size else 1,
        "en_seed_sd": by_size.get(s, pooled), "source": "this size" if s in by_size else "pooled over 175M, 600M, 1B",
        "with_3b": s not in ANALYSIS_SIZES}
        for s in sizes])
    return by_size, pooled, yard


def boot_ci(v, lo=2.5, hi=97.5):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, lo)), float(np.percentile(v, hi))) if len(v) else (np.nan, np.nan)


def p_boot(d) -> float:
    """Two-sided bootstrap p of a difference: twice the smaller tail mass at 0
    (0 means below 1 / n_draws; `fmt_p` prints it so)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if len(d) else np.nan


def fmt_p(p, n=N_BOOT) -> str:
    return "" if pd.isna(p) else (f"< {1 / n:.3f}" if p < 1 / n else f"{p:.3f}")


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.minimum(np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]), 1)
    out = np.empty(len(p))
    out[o] = adj
    return out


def slope(x, y):
    return float(np.polyfit(x, y, 1)[0])


def boot_slope(x, y, rng, n=N_BOOT):
    """Case bootstrap of a slope over its sizes (six or seven units: approximate, read
    beside the seed-noise SD of the slope, `seed_sd_slope`)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if len(np.unique(x[i])) >= 3:
            out.append(slope(x[i], y[i]))
    return boot_ci(out)


def seed_sd_slope(x, sd, pair=False) -> float:
    """SD of an OLS slope over the sizes `x` when each point carries independent seed
    noise `sd` (x 2 for the difference of two series): the yardstick of a slope."""
    x = np.asarray(x, float)
    return float(sd * np.sqrt(2 if pair else 1) / np.sqrt(((x - x.mean()) ** 2).sum()))


def paired_slope_diff(x, y, is3b, rng, sd3b):
    """slope(all sizes) - slope(without 3B), paired bootstrap over sizes. A draw
    resamples the 90M-1.7B sizes and always adds the 3B point, so (ii) differs from (i)
    in every draw (a draw without 3B would be an exact 0 and pin p near 1); the 3B point
    is one run, so each draw adds its seed noise `sd3b` (in y's units) to it."""
    x, y, is3b = np.asarray(x, float), np.asarray(y, float), np.asarray(is3b, bool)
    lo_idx, hi_idx = np.where(~is3b)[0], np.where(is3b)[0]
    sd3b = np.broadcast_to(np.asarray(sd3b, float), (len(hi_idx),))
    ds = []
    for _ in range(N_BOOT):
        i = rng.choice(lo_idx, len(lo_idx))
        j = np.r_[i, hi_idx]
        yj = np.r_[y[i], y[hi_idx] + rng.normal(0, sd3b)]
        if len(np.unique(x[i])) >= 3:
            ds.append(slope(x[j], yj) - slope(x[i], y[i]))
    return (slope(x, y) - slope(x[~is3b], y[~is3b]), *boot_ci(ds), p_boot(ds))


def fe_fit(X, y, g, huber=False):
    """Least squares with one intercept per group (`g`, integer codes), by
    (weighted) within-group demeaning; Huber (k = 1.345, MAD scale) by IRLS."""
    X = np.asarray(X, float).reshape(len(y), -1)
    y = np.asarray(y, float)
    w = np.ones(len(y))
    for _ in range(50 if huber else 1):
        sw = np.bincount(g, w)
        Xd = X - (np.stack([np.bincount(g, w * X[:, j]) for j in range(X.shape[1])], 1) / sw[:, None])[g]
        yd = y - (np.bincount(g, w * y) / sw)[g]
        sq = np.sqrt(w)
        b = np.linalg.lstsq(Xd * sq[:, None], yd * sq, rcond=None)[0]
        if not huber:
            return b
        r = np.abs(yd - Xd @ b)
        c = 1.345 * 1.4826 * np.median(r)
        w_new = np.where(r <= c, 1.0, c / np.maximum(r, 1e-12))
        if np.max(np.abs(w_new - w)) < 1e-5:
            break
        w = w_new
    return b


def cluster_draw(by: list[np.ndarray], rng):
    """One cluster-bootstrap draw: row indices and a fresh group code per drawn cluster."""
    pick = rng.integers(0, len(by), len(by))
    return np.concatenate([by[k] for k in pick]), np.repeat(np.arange(len(pick)), [len(by[k]) for k in pick])


def ladder_dummies(lad: pd.Series, ladders) -> np.ndarray:
    return np.stack([(lad == l).to_numpy(float) for l in ladders[1:]], 1) if len(ladders) > 1 else np.zeros((len(lad), 0))


# --------------------------------------------------------------------------- power-law fits on log BPB (A1, A3)

def _m_nok(p, X):
    return p[0] + np.exp(p[1]) * X["n"] ** -p[2]


def _m_a1(p, X):
    return p[0] + np.exp(p[1]) * X["K"] ** p[2] * X["n"] ** -p[3]


def _m_a1_6(p, X):
    return _m_a1(p[:4], X) + np.exp(p[4]) * X["n"] ** -p[5]


MODELS = {  # name -> (fn, param names, lower, upper)
    "no_K": (_m_nok, ["E", "logA", "alpha"], [0, -10, 0], [None, 10, 3]),
    "K_phi": (_m_a1, ["E", "logA", "phi", "alpha"], [0, -10, -2, 0], [None, 10, 2, 3]),
    "K_phi_plus_N": (_m_a1_6, ["E", "logA", "phi", "alpha", "logC", "gamma"],
                     [0, -10, -2, 0, -10, 0], [None, 10, 2, 3, 10, 3]),
}


def _starts(name, ymin):
    grid = []
    for e in (0.3, 0.7, 0.9):
        for al in (0.1, 0.3, 0.7):
            base = [e * ymin, 0.0]
            if name == "no_K":
                grid.append(base + [al])
            else:
                for phi in (0.0, 0.1, 0.4):
                    grid.append(base + [phi, al] + ([-1.0, 0.4] if name == "K_phi_plus_N" else []))
    return grid


def _log_model(name, p, X, n_off):
    k = len(MODELS[name][1])
    off = np.r_[0.0, p[k:]][X["lad"]] if n_off else 0.0
    return np.log(MODELS[name][0](p[:k], X)) + off


def fit(name, X, y, starts=None, n_off=0):
    """Multi-start bounded least squares on log BPB. A multi-ladder population adds
    one log-BPB offset per extra ladder (E pins at 0 on this ladder, so an offset in
    E could not absorb an architecture difference; the offset goes on the level).
    Returns the best result and whether an exponent sits on a bound."""
    _, names, lo, hi = MODELS[name]
    k = len(names)
    lo = np.array(lo + [-1.0] * n_off, float)
    hi = np.array([0.999 * y.min() if h is None else h for h in hi] + [1.0] * n_off, float)
    best = None
    for p0 in starts or _starts(name, y.min()):
        p0 = np.r_[p0, np.zeros(k + n_off - len(p0))]
        p0 = np.clip(p0, lo + 1e-9, hi - 1e-9)
        r = least_squares(lambda p: _log_model(name, p, X, n_off) - np.log(y), p0, bounds=(lo, hi), method="trf")
        if best is None or r.cost < best.cost:
            best = r
    # exponents only (phi, alpha, gamma): E pins at 0 almost everywhere and is reported on its own
    ex = [j for j, nm in enumerate(names) if nm in ("phi", "alpha", "gamma")]
    at_bound = bool(np.any(np.isclose(best.x[ex], lo[ex], atol=1e-4) | np.isclose(best.x[ex], hi[ex], atol=1e-4)))
    return best, at_bound


def info_criteria(cost, n, k):
    rss = 2 * cost
    return n * np.log(rss / n) + 2 * k, n * np.log(rss / n) + k * np.log(n)


def design(g: pd.DataFrame, ladders=("deep",)) -> dict:
    return {"K": g["L"].to_numpy(float), "n": g["N"].to_numpy(float) / 1e9,
            "lad": g["ladder"].map({l: i for i, l in enumerate(ladders)}).to_numpy()}


# --------------------------------------------------------------------------- A1

def a1_model_free(fin, sd_by_size, sd_pool, rng):
    e = fin[(fin["task"] == EN) & (fin["ladder"] == "deep") & (fin["seed"] == GRID_SEED)]
    n_of = e.drop_duplicates("size").set_index("size")["N"]
    e = e[e["data"].isin(["A", "AT3", "B"])].set_index(["size", "L", "data"])["primary_score"]
    rows = []
    for (size, L, data), v in e.items():
        for base_L in (1, 2, 8):
            if (size, base_L, "A") not in e.index or (L, data) == (base_L, "A") or L < base_L:
                continue
            b = e[(size, base_L, "A")]
            sd = sd_by_size.get(size, sd_pool)
            rows.append({"size": size, "N": n_of[size], "L": L, "data": data, "baseline_L": base_L,
                         "bpb_en": v, "bpb_en_baseline": b, "delta": v - b, "delta_pct": 100 * (v / b - 1),
                         "seed_sd": sd, "seed_sd_source": "this size" if size in sd_by_size else "pooled",
                         "seed_sd_delta_pct": 100 * np.sqrt(2) * sd / b,
                         "delta_over_noise": (v - b) / (np.sqrt(2) * sd),
                         # the per-size SDs rest on 3 seeds x 3 cells (~6 df): the pooled SD as the second yardstick
                         "delta_over_noise_pooled": (v - b) / (np.sqrt(2) * sd_pool), "with_3b": size not in ANALYSIS_SIZES})
    d = pd.DataFrame(rows)
    # the mean over m cells against one shared baseline: SD sd * sqrt(1 + 1/m), not sqrt(2) sd
    pooled = (d[d["L"] > d["baseline_L"]].groupby(["data", "baseline_L", "size", "N", "with_3b"])
              .agg(delta=("delta", "mean"), delta_pct=("delta_pct", "mean"), seed_sd=("seed_sd", "first"),
                   b=("bpb_en_baseline", "first"), m=("L", "size"), Ls=("L", lambda v: tuple(sorted(v))))
              .reset_index().assign(L="mean over L > baseline"))
    pooled["seed_sd_delta_pct"] = 100 * pooled["seed_sd"] * np.sqrt(1 + 1 / pooled["m"]) / pooled["b"]
    pooled = pooled.drop(columns=["seed_sd", "b", "m"])
    trend = []
    for (data, L, base), g in pd.concat([d, pooled]).groupby(["data", "L", "baseline_L"]):
        x = np.log10(g["N"].to_numpy())
        # a pooled mean whose L set differs across sizes (B vs A-L8: 3B has no B-L30) would mix a change of
        # composition into the size trend, so it gets no (ii) row
        with3b = g["with_3b"].any() and g["Ls"].nunique() <= 1
        for version, m in (("i", ~g["with_3b"].to_numpy()), ("ii", np.ones(len(g), bool))):
            if version == "ii" and not with3b:
                continue
            sd_pct = float(np.sqrt((g["seed_sd_delta_pct"].to_numpy()[m] ** 2).mean()))
            for col in ("delta", "delta_pct"):
                lo, hi = boot_slope(x[m], g[col].to_numpy()[m], rng)
                trend.append({"data": data, "L": L, "baseline_L": base, "version": version, "quantity": col,
                              "n_sizes": int(m.sum()), "slope_per_decade": slope(x[m], g[col].to_numpy()[m]),
                              "lo": lo, "hi": hi,
                              "seed_sd_slope": seed_sd_slope(x[m], sd_pct) if col == "delta_pct" else np.nan})
        if with3b:
            est, lo, hi, p = paired_slope_diff(x, g["delta_pct"], g["with_3b"], rng,
                                               g["seed_sd_delta_pct"].to_numpy()[g["with_3b"].to_numpy()])
            trend.append({"data": data, "L": L, "baseline_L": base, "version": "ii-i", "quantity": "delta_pct",
                          "n_sizes": len(g), "slope_per_decade": est, "lo": lo, "hi": hi, "p_two_sided": p})
    return d, pd.DataFrame(trend)


def a1_fit(fin, rng, sd3b, pop="deep", builds=("A",)):
    """E + A K^phi N^-alpha on English (L >= 2; scheme A, or A+AT3+B as the robustness
    row) for one population; (ii) adds the deep 3B cells of those builds (four for A:
    A-L8/L15/L30/L50; six with B-L8/L15), paired on the same 90M-1.7B draw, each 3B run
    with a fresh English seed-noise draw (`sd3b`, log BPB). Case bootstrap over cells,
    warm-started at the point fit."""
    ladders = POPULATIONS[pop]
    label = pop if builds == ("A",) else f"{pop} ({'+'.join(builds)})"
    n_off = len(ladders) - 1
    e = fin[(fin["task"] == EN) & fin["ladder"].isin(ladders) & (fin["seed"] == GRID_SEED)
            & fin["data"].isin(builds) & (fin["L"] >= 2)].reset_index(drop=True)
    g1, g3 = e[~e["with_3b"]].reset_index(drop=True), e[e["with_3b"]].reset_index(drop=True)
    sets = {"i": g1, **({"ii": e} if len(g3) else {})}
    rows, best = [], {}
    for version, g in sets.items():
        y = g["primary_score"].to_numpy()
        for name in MODELS:
            res, bound = fit(name, design(g, ladders), y, n_off=n_off)
            aic, bic = info_criteria(res.cost, len(y), len(res.x))
            best[(version, name)] = res.x
            row = {"population": label, "version": version, "model": name, "n_cells": len(y),
                   "rmse_log": float(np.sqrt(2 * res.cost / len(y))), "aic": aic, "bic": bic,
                   "at_bound": bound, "E_at_lower_bound": bool(res.x[0] < 1e-4), "converged": bool(res.success)}
            row.update(dict(zip(MODELS[name][1], res.x)))
            rows.append(row)
    fits = pd.DataFrame(rows)
    names = MODELS["K_phi"][1]
    draws = []
    for _ in range(N_BOOT):
        a = g1.iloc[rng.integers(0, len(g1), len(g1))]
        r = [fit("K_phi", design(a, ladders), a["primary_score"].to_numpy(), [best[("i", "K_phi")]], n_off)]
        if len(g3):
            b = pd.concat([a, g3.iloc[rng.integers(0, len(g3), len(g3))]])
            yb = b["primary_score"].to_numpy() * np.exp(shock3b(b, rng, sd3b))
            r.append(fit("K_phi", design(b, ladders), yb, [best[("ii", "K_phi")]], n_off))
        draws.append([v for res, bd in r for v in (*res.x[:len(names)], bd)])
    cols = [f"{p}_{v}" for v in sets for p in names + ["bound"]]
    dr = pd.DataFrame(draws, columns=cols)
    ci = []
    for p in ("phi", "alpha", "E"):
        for v in sets:
            lo, hi = boot_ci(dr[f"{p}_{v}"])
            ci.append({"population": label, "version": v, "param": p,
                       "estimate": float(fits[(fits.version == v) & (fits.model == "K_phi")][p].iloc[0]),
                       "lo": lo, "hi": hi, "share_draws_at_bound": float(dr[f"bound_{v}"].mean()),
                       "share_draws_E_at_0": float((dr[f"E_{v}"] < 1e-4).mean())})
        if len(g3):
            d = dr[f"{p}_ii"] - dr[f"{p}_i"]
            ci.append({"population": label, "version": "ii-i", "param": p, "estimate": ci[-1]["estimate"] - ci[-2]["estimate"],
                       "lo": boot_ci(d)[0], "hi": boot_ci(d)[1], "p_two_sided": p_boot(d)})
    ci = pd.DataFrame(ci)
    ex = []
    for name in MODELS if len(g3) else ():
        pred = MODELS[name][0](best[("i", name)][:len(MODELS[name][1])], design(g3))
        for r, pr in zip(g3.itertuples(), pred):
            ex.append({"model": name, "cell": r.model, "L": r.L, "with_3b": True, "observed": r.primary_score, "predicted": pr,
                       "rel_err_pct": 100 * (pr / r.primary_score - 1)})
    return e, fits, ci, pd.DataFrame(ex)


# --------------------------------------------------------------------------- A3

def a3_exponents(fin, meta):
    """Per (language, L, data, ladder), seed 1904, trained languages only: the log-log
    slope -d log BPB / d log N and the offset fit E + A N^-gamma, (i) and (ii)."""
    f = fin[fin["seed"] == GRID_SEED]
    rows = []
    for (task, L, data, ladder), g in f.groupby(["task", "L", "data", "ladder"]):
        if task not in trained_bpb_tasks(int(L), data) or (task == EN and data in ("DCLMP", "FWEB")):
            continue      # trained languages only (rule 2); DCLMP / FWEB train other English than bpb_dclm's DCLM
        for version, gg in (("i", g[~g["with_3b"]]), ("ii", g)):
            if (version == "ii" and not g["with_3b"].any()) or len(gg) < 5:
                continue
            x, y = np.log(gg["N"].to_numpy() / 1e9), gg["primary_score"].to_numpy()
            res, bound = fit("no_K", {"n": np.exp(x)}, y)
            rows.append({"task": task, "language": meta.at[task, "iso2"], "L": int(L), "data": data, "ladder": ladder,
                         "version": version, "n_sizes": len(gg), "loglog_slope": -slope(x, np.log(y)),
                         "gamma_offset": res.x[2], "E_offset": res.x[0], "E_at_lower_bound": bool(res.x[0] < 1e-4),
                         "gamma_at_bound": bound})
    return pd.DataFrame(rows)


def a3_summary(t, rng):
    summ = []
    for (data, L, version), g in t[t["ladder"] == "deep"].groupby(["data", "L", "version"]):
        en, ne = g[g["task"] == EN], g[g["task"] != EN]
        r = {"data": data, "L": L, "version": version,
             "en_loglog_slope": en["loglog_slope"].iloc[0] if len(en) else np.nan, "n_non_en": len(ne)}
        if len(ne):
            v = ne["loglog_slope"].to_numpy()
            r["non_en_median_loglog_slope"] = float(np.median(v))
            if len(v) > 1:
                r["non_en_median_loglog_slope_lo"], r["non_en_median_loglog_slope_hi"] = boot_ci(
                    [np.median(v[rng.integers(0, len(v), len(v))]) for _ in range(N_BOOT)])
        summ.append(r)
    return pd.DataFrame(summ)


def a3_english_vs_L1(fin, rng, sd_log):
    """English exponent at L vs L1 (deep, scheme A, 90M-1.7B), paired bootstrap over
    sizes (six units: approximate), with the seed-noise SD of the difference and a
    jackknife-over-sizes interval beside it."""
    f = fin[(fin["ladder"] == "deep") & (fin["seed"] == GRID_SEED)]
    e = f[(f["task"] == EN) & (f["data"] == "A") & ~f["with_3b"]].pivot_table(index="N", columns="L", values="primary_score")
    x = np.log(e.index.to_numpy() / 1e9)
    Ls = [L for L in e.columns if L > 1]
    draws = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(x), len(x))
        if len(np.unique(x[i])) >= 3:
            s1 = slope(x[i], np.log(e[1].to_numpy()[i]))
            draws.append([s1 - slope(x[i], np.log(e[L].to_numpy()[i])) for L in Ls])
    draws = np.array(draws)
    draws = np.c_[draws, draws.mean(1)]
    diff = lambda i: [slope(x[i], np.log(e[1].to_numpy()[i])) - slope(x[i], np.log(e[L].to_numpy()[i])) for L in Ls]  # noqa: E731
    jk = np.array([diff(np.delete(np.arange(len(x)), k)) for k in range(len(x))])
    jk = np.c_[jk, jk.mean(1)]
    rows = []
    for j, L in enumerate(Ls + ["mean L>=2"]):
        sl = np.mean([-slope(x, np.log(e[l])) for l in Ls]) if L == "mean L>=2" else -slope(x, np.log(e[L]))
        rows.append({"L": L, "en_slope_L": sl, "en_slope_L1": -slope(x, np.log(e[1])),
                     "diff_L_minus_L1": sl + slope(x, np.log(e[1])), "lo": boot_ci(draws[:, j])[0],
                     "hi": boot_ci(draws[:, j])[1], "p_two_sided": p_boot(draws[:, j]),
                     "seed_sd_slope_diff": seed_sd_slope(x, sd_log, pair=True)})
        rows[-1]["jk_lo"], rows[-1]["jk_hi"] = jk_ci(rows[-1]["diff_L_minus_L1"], jk[:, j])
    return pd.DataFrame(rows)


def a3_vs_L8(fin, t, rng, sd_run, sd_idio):
    """Non-English: the same language's exponent at L vs at L8 (scheme A lists are
    nested, so the language set does not move the comparison). The seven paired
    differences are not independent: all come from the same two runs per size, so a
    seed's common shift moves every slope together. Median over the L8 languages:
    bootstrap over languages plus, in every draw, the slope noise of the two runs'
    seed shifts (one common shift per run and size, `sd_run`, plus one per language,
    `sd_idio`, through the OLS slope weights); `seed_sd_median` is the SD of the median
    under seed noise alone, the yardstick (n = 7: the interval is descriptive). One
    test per (language, L) (paired bootstrap over sizes), Holm across all of them."""
    a = t[(t["data"] == "A") & (t["version"] == "i") & (t["ladder"] == "deep") & (t["task"] != EN)].pivot_table(
        index="task", columns="L", values="loglog_slope").dropna(subset=[8])
    x = np.log(np.sort(fin[(fin["ladder"] == "deep") & ~fin["with_3b"]].drop_duplicates("size")["N"].to_numpy()) / 1e9)
    sd_c, sd_i = (np.sqrt(2) * s_ / np.sqrt(((x - x.mean()) ** 2).sum()) for s_ in (sd_run, sd_idio))
    med = []
    for L in (15, 30, 50):
        v = (a[L] - a[8]).dropna().to_numpy()
        noise = lambda: rng.normal(0, sd_c) + rng.normal(0, sd_i, len(v))  # noqa: E731
        ds = [np.median(v[rng.integers(0, len(v), len(v))] + noise()) for _ in range(N_BOOT)]
        sd0 = float(np.std([np.median(noise()) for _ in range(N_BOOT)]))
        m = float(np.median(v))
        med.append({"L": L, "paired_non_en_median_diff_L_minus_L8": m, "lo": boot_ci(ds)[0], "hi": boot_ci(ds)[1],
                    "p_two_sided": p_boot(ds), "seed_sd_median": sd0, "median_over_seed_sd": m / sd0,
                    "n_languages": len(v), "n_same_sign": int(max((v > 0).sum(), (v < 0).sum()))})
    f = fin[(fin["ladder"] == "deep") & (fin["seed"] == GRID_SEED) & (fin["data"] == "A") & ~fin["with_3b"]]
    per = []
    for task in a.index:
        p = f[f["task"] == task].pivot_table(index="N", columns="L", values="primary_score")
        x = np.log(p.index.to_numpy() / 1e9)
        for L in (15, 30, 50):
            ok = p[[8, L]].notna().all(1).to_numpy()
            xs, y8, yL = x[ok], np.log(p[8].to_numpy()[ok]), np.log(p[L].to_numpy()[ok])
            ds = []
            for _ in range(N_BOOT):
                i = rng.integers(0, len(xs), len(xs))
                if len(np.unique(xs[i])) >= 3:
                    ds.append(slope(xs[i], y8[i]) - slope(xs[i], yL[i]))
            per.append({"task": task, "L": L, "diff_L_minus_L8": slope(xs, y8) - slope(xs, yL),
                        "lo": boot_ci(ds)[0], "hi": boot_ci(ds)[1], "p_two_sided": p_boot(ds), "n_sizes": int(ok.sum())})
    per = pd.DataFrame(per)
    per["p_holm"] = holm(per["p_two_sided"].clip(lower=1 / N_BOOT))
    return pd.DataFrame(med), per


def a3_3b_diff(fin, t, rng, sd_log_en, sd_run, sd_idio):
    """(ii) - (i) for every exponent that has a 3B point: English per (data, L) by a
    paired bootstrap over sizes; non-English, the median over languages of the
    per-series difference, bootstrap over languages. Each draw adds the 3B run's seed
    noise (English: its log-BPB seed SD; non-English: one common shift for the run plus
    one per language), which moves a slope by its leverage. With n = 7 languages the p
    is floored at the smallest an exact sign test allows (2 / 2^7), and the interval of
    the median is descriptive."""
    f = fin[(fin["ladder"] == "deep") & (fin["seed"] == GRID_SEED)]
    rows = []
    for (data, L), g in f[f["task"] == EN].groupby(["data", "L"]):
        if not g["with_3b"].any():
            continue
        est, lo, hi, p = paired_slope_diff(np.log(g["N"] / 1e9), -np.log(g["primary_score"]), g["with_3b"], rng,
                                           sd_log_en)
        rows.append({"who": "English", "data": data, "L": L, "version": "ii-i", "diff_ii_minus_i": est, "lo": lo, "hi": hi,
                     "p_two_sided": p, "n": len(g)})
    w = t[(t["ladder"] == "deep") & (t["task"] != EN)].pivot_table(index=["data", "L", "task"], columns="version",
                                                                    values="loglog_slope").dropna()
    x = np.log(np.sort(f.drop_duplicates("size")["N"].to_numpy()) / 1e9)
    lev = (x[-1] - x.mean()) / ((x - x.mean()) ** 2).sum()     # d slope / d (log BPB at 3B)
    for (data, L), g in w.groupby(level=["data", "L"]):
        v = (g["ii"] - g["i"]).to_numpy()
        ds = [np.median(v[i] - lev * (rng.normal(0, sd_run) + rng.normal(0, sd_idio, len(v))))
              for i in (rng.integers(0, len(v), len(v)) for _ in range(N_BOOT))]
        rows.append({"who": "median non-English", "data": data, "L": L, "version": "ii-i", "diff_ii_minus_i": float(np.median(v)),
                     "lo": boot_ci(ds)[0], "hi": boot_ci(ds)[1], "p_two_sided": max(p_boot(ds), 2 * 0.5 ** len(v)),
                     "n": len(v), "interval": "descriptive" if len(v) < 10 else "95 %"})
    return pd.DataFrame(rows)


def a3_3b_extrapolation(fin, shares):
    """The (i) log-log fit of each deep series that has a 3B cell (A-L8-L50, B-L8/L15;
    trained languages) scored on that 3B cell: predicted BPB and its relative error
    (positive = over-predicts). E = 0 in every deep offset fit, so the log-log line IS
    the (i) fit."""
    f = fin[(fin["ladder"] == "deep") & (fin["seed"] == GRID_SEED)].merge(shares[["L", "data", "task"]],
                                                                          on=["L", "data", "task"])
    rows = []
    for (task, data, L), g in f.groupby(["task", "data", "L"]):
        g3, g1 = g[g["with_3b"]], g[~g["with_3b"]]
        if g3.empty or len(g1) < 5:
            continue
        b = np.polyfit(np.log(g1["N"]), np.log(g1["primary_score"]), 1)
        pr = float(np.exp(np.polyval(b, np.log(g3["N"].iloc[0]))))
        rows.append({"task": task, "data": data, "L": int(L), "with_3b": True, "observed_3b": g3["primary_score"].iloc[0],
                     "predicted_3b": pr, "rel_err_pct": 100 * (pr / g3["primary_score"].iloc[0] - 1), "n_sizes_fit": len(g1)})
    return pd.DataFrame(rows)


def a3_population(t, rng, pop, x_sizes, sd_en, sd_run, sd_idio):
    """Population estimate of 'does multilinguality lower the exponent': the change
    of the exponent per doubling of L, scheme A, L >= 2, ladder offsets. English:
    bootstrap over series (five per ladder, L2-L50: descriptive). Non-English: within
    language (language intercepts), cluster bootstrap over languages. (ii) swaps in the
    deep 3B-extended series (every population holds deep). One draw serves both
    versions (paired). Every draw adds seed noise to each slope through its OLS weights
    (`x_sizes`: the deep log N, 3B last; the 90M-1.7B weights stand in for every ladder):
    one log-BPB shift per run and size, shared by the series of one (ladder, L) run
    (non-English `sd_run`, English `sd_en`, one series per run) plus, non-English, one
    per series and size (`sd_idio`). A (ii) slope reads the same 90M-1.7B shifts plus
    the 3B run's."""
    ladders = POPULATIONS[pop]
    base = t[t["ladder"].isin(ladders) & (t["data"] == "A") & (t["L"] >= 2)]
    keys = ["task", "L", "data", "ladder"]
    g = base[base["version"] == "i"].merge(base[base["version"] == "ii"][keys + ["loglog_slope"]], on=keys,
                                           how="left", suffixes=("", "_ii"))
    ext = g["loglog_slope_ii"].notna().to_numpy()
    g["loglog_slope_ii"] = g["loglog_slope_ii"].fillna(g["loglog_slope"])
    w = lambda x: (x - x.mean()) / ((x - x.mean()) ** 2).sum()  # noqa: E731
    w6, w7 = np.r_[w(x_sizes[:-1]), 0.0], w(x_sizes)
    rows = []
    for who, gg in (("English", g[g["task"] == EN]), ("non-English", g[g["task"] != EN])):
        m = ext[gg.index.to_numpy()]
        gg = gg.reset_index(drop=True)
        X = np.c_[np.log2(gg["L"]), ladder_dummies(gg["ladder"], ladders)]
        y = {"i": gg["loglog_slope"].to_numpy(), "ii": gg["loglog_slope_ii"].to_numpy()}
        eng = who == "English"
        codes = np.zeros(len(gg), int) if eng else pd.factorize(gg["task"])[0]
        by = [np.array([i]) for i in range(len(gg))] if eng else [np.where(codes == k)[0] for k in range(codes.max() + 1)]
        run_code = pd.factorize(gg["ladder"] + "|" + gg["L"].astype(str))[0]
        est = {v: fe_fit(X, y[v], codes)[0] for v in y}
        ds = {v: [] for v in y}
        for _ in range(N_BOOT):
            idx, gc = cluster_draw(by, rng)
            gc = np.zeros(len(idx), int) if eng else gc
            z = (rng.normal(0, sd_en if eng else sd_run, (run_code.max() + 1, len(w7)))[run_code]
                 + (0 if eng else rng.normal(0, sd_idio, (len(gg), len(w7)))))
            ni = z @ w6
            yi, yii = y["i"] - ni, y["ii"] - np.where(m, z @ w7, ni)
            ds["i"].append(fe_fit(X[idx], yi[idx], gc)[0])
            ds["ii"].append(fe_fit(X[idx], yii[idx], gc)[0])
        dd = np.array(ds["ii"]) - np.array(ds["i"])
        for v, e, (lo, hi), p in (("i", est["i"], boot_ci(ds["i"]), np.nan), ("ii", est["ii"], boot_ci(ds["ii"]), np.nan),
                                  ("ii-i", est["ii"] - est["i"], boot_ci(dd), p_boot(dd))):
            rows.append({"population": pop, "version": v, "who": who, "estimate": e, "lo": lo, "hi": hi,
                         "p_two_sided": p, "n_series": len(gg), "n_series_with_3b": int(m.sum()),
                         "unit": "series + seed noise" if eng else "language + seed noise"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- A2

def a2_frame(fin, shares):
    """Trained non-English (language, cell) pairs, seed 1904, L >= 2, every build and
    ladder. D = the language's training tokens (share x the cell's budget); the L2
    cells carry their epoch count over the build (RULES.md, Second-language repetition)."""
    f = fin[(fin["seed"] == GRID_SEED) & (fin["L"] >= 2) & (fin["task"] != EN)]
    d = f.merge(shares, on=["L", "data", "task"])                  # inner join = trained languages only
    budget = {(s, l): train_tokens(s, l) for s, l in d[["size", "ladder"]].drop_duplicates().itertuples(index=False)}
    d["D"] = d["share"] * [budget[k] for k in zip(d["size"], d["ladder"])]
    d["epochs"] = np.where(d["L"] == 2, d["D"] / d["data"].map(L2_BUILD_TOKENS).astype(float), np.nan)
    d["logK"], d["logN"], d["logD"] = np.log(d["L"]), np.log(d["N"]), np.log(d["D"])
    d["y"] = np.log(d["primary_score"])
    return d.reset_index(drop=True)


def _ols_lang(tr, cs, ladders):
    X = np.c_[tr[cs].to_numpy(float), ladder_dummies(tr["ladder"], ladders)]
    b = fe_fit(X, tr["y"].to_numpy(), pd.factorize(tr["task"])[0])
    c = (tr["y"] - X @ b).groupby(tr["task"]).mean()
    return b, c


def _pred_lang(b, c, te, cs, ladders):
    te = te[te["task"].isin(c.index)]
    X = np.c_[te[cs].to_numpy(float), ladder_dummies(te["ladder"], ladders)]
    return te, te["task"].map(c).to_numpy() + X @ b


def rmse_diff_ci(te, err_a, err_b, rng):
    """RMSE(a) - RMSE(b) in % log BPB with a test-set bootstrap over languages (the
    fits held fixed: the uncertainty of the held-out sample, not of the fit)."""
    by = [np.where(te["task"].to_numpy() == k)[0] for k in te["task"].unique()]
    rm = lambda e, i: 100 * np.sqrt(np.mean(e[i] ** 2))  # noqa: E731
    ds = [rm(err_a, i) - rm(err_b, i) for i, _ in (cluster_draw(by, rng) for _ in range(N_BOOT))]
    return rm(err_a, slice(None)) - rm(err_b, slice(None)), *boot_ci(ds)


def wide(row, lo, hi, jlo, jhi, clo=np.nan, chi=np.nan):
    """Attach the size-jackknife and cell-bootstrap intervals and the widest of them and the language interval."""
    row.update({"lo_size_jk": jlo, "hi_size_jk": jhi, "lo_cell": clo, "hi_cell": chi,
                "lo_wide": np.nanmin([lo, jlo, clo]), "hi_wide": np.nanmax([hi, jhi, chi])})
    return row


def cell_units(g):
    """The 90M-1.7B cells of `g` as bootstrap clusters (row indices per model) and the 3B rows,
    which a cell draw always keeps (one run each; their seed noise goes in as `shock3b`)."""
    m = g["with_3b"].to_numpy(bool)
    return [np.where((g["model"] == k).to_numpy())[0] for k in g.loc[~m, "model"].unique()], np.where(m)[0]


def cell_draw(units, rng):
    """One cell-cluster draw: the rows of the drawn 90M-1.7B cells plus every 3B row."""
    return np.r_[cluster_draw(units[0], rng)[0], units[1]]


def a2_reduced(d, rng, noise, pop="deep"):
    """log BPB = c_language + kappa log K - a log N - b log D (+ ladder offsets): the
    E -> 0 log-linear reduced form of Eq. 7, which folds phi and psi into kappa.
    Bootstrap over languages, paired across (i), (ii) and (i) without the L2 cells
    over one epoch, in every population ((ii) adds the deep 3B cells each one holds,
    with a fresh run-level seed-noise draw, `noise`, in every draw). Beside it a
    jackknife over the six 90M-1.7B sizes (3B always kept in (ii)): the residuals share
    a component per rung that a language bootstrap cannot see, so `lo_wide`/`hi_wide`
    take the widest of the two and of a cell-cluster bootstrap (the 90M-1.7B cells resampled,
    3B kept with a seed-noise draw): nearly all of the residual is shared by the languages of
    a cell, and the cells' K, T and lists are what identify kappa."""
    ladders = POPULATIONS[pop]
    g = d[d["ladder"].isin(ladders)].reset_index(drop=True)
    cols = ["logK", "logN", "logD"]
    variants = {"i": ~g["with_3b"], "ii": pd.Series(True, index=g.index),
                "i (L2 <= 1 epoch)": ~g["with_3b"] & ~(g["epochs"] > 1)}
    by = [np.where(g["task"].to_numpy() == k)[0] for k in g["task"].unique()]

    def coefs(sub):
        b, _ = _ols_lang(sub, cols, ladders)
        return np.r_[b[:3] * [1, -1, -1], -b[1] + b[2]]          # kappa, a, b, a - b

    terms = ["kappa (log K)", "a (log N)", "b (log D)", "a - b"]
    point = {v: coefs(g[m]) for v, m in variants.items()}
    draws = {v: [] for v in variants}
    for _ in range(N_BOOT):
        idx, codes = cluster_draw(by, rng)
        sub = _relabel(g, idx, codes)
        sub["y"] = sub["y"] + shock3b(sub, rng, *noise)
        for v, m in variants.items():
            draws[v].append(coefs(sub[m.to_numpy()[idx]]))
    units, cdraws = cell_units(g), {v: [] for v in variants}
    for _ in range(N_BOOT):
        idx = cell_draw(units, rng)
        sub = g.iloc[idx].copy()
        sub["y"] = sub["y"] + shock3b(sub, rng, *noise)
        for v, m in variants.items():
            cdraws[v].append(coefs(sub[m.to_numpy()[idx]]))
    cdraws = {v: np.array(x) for v, x in cdraws.items()}
    sizes = g.loc[~g["with_3b"], "size"].unique()
    jk = {v: np.array([coefs(g[m & (g["size"] != s)]) for s in sizes]) for v, m in variants.items()}
    rows = []
    for v in variants:
        dr = np.array(draws[v])
        for j, term in enumerate(terms):
            lo, hi = boot_ci(dr[:, j])
            rows.append(wide({"population": pop, "version": v, "term": term, "coef": point[v][j], "lo": lo, "hi": hi,
                              "p_two_sided": p_boot(dr[:, j]), "p_cell": p_boot(cdraws[v][:, j]),
                              "n_rows": int(variants[v].sum()), "n_languages": g[variants[v]]["task"].nunique()},
                             lo, hi, *jk_ci(point[v][j], jk[v][:, j]), *boot_ci(cdraws[v][:, j])))
        if v != "i":
            dd, dc = np.array(draws[v]) - np.array(draws["i"]), cdraws[v] - cdraws["i"]
            for j, term in enumerate(terms):
                est, (lo, hi) = point[v][j] - point["i"][j], boot_ci(dd[:, j])
                rows.append(wide({"population": pop, "version": f"({v}) - (i)", "term": term, "coef": est, "lo": lo,
                                  "hi": hi, "p_two_sided": p_boot(dd[:, j]), "p_cell": p_boot(dc[:, j])}, lo, hi,
                                 *jk_ci(est, jk[v][:, j] - jk["i"][:, j]), *boot_ci(dc[:, j])))
    # held-out prediction, with and without K (no leakage: the fit never sees the test rows)
    gi = g[~g["with_3b"]]
    tests = {"R2 in-sample": (gi, gi), "R2(N): hold out 1.7B": (gi[gi["size"] != "1.7B"], gi[gi["size"] == "1.7B"])}
    if gi["data"].nunique() > 1:
        tests["R2(M): fit A, predict the other builds"] = (gi[gi["data"] == "A"], gi[gi["data"] != "A"])
    if g["with_3b"].any():
        tests["3B from the 90M-1.7B fit"] = (gi, g[g["with_3b"]])
    ev = []
    for test, (tr, te) in tests.items():
        errs = {}
        for name, cs in (("K_N_D", cols), ("N_D (no K)", ["logN", "logD"])):
            b, c = _ols_lang(tr, cs, ladders)
            tt, pr = _pred_lang(b, c, te, cs, ladders)
            errs[name] = tt["y"].to_numpy() - pr
            ev.append({"population": pop, "model": name, "evaluation": test,
                       "r2_log_bpb": float(1 - (errs[name] ** 2).sum() / ((tt["y"] - tt["y"].mean()) ** 2).sum()),
                       "rmse_log_bpb_pct": float(100 * np.sqrt((errs[name] ** 2).mean())), "n_test": len(tt)})
        est, lo, hi = rmse_diff_ci(tt, errs["K_N_D"], errs["N_D (no K)"], rng)
        ev.append({"population": pop, "model": "K_N_D minus no K", "evaluation": test, "rmse_log_bpb_pct": est,
                   "lo": lo, "hi": hi, "n_test": len(tt)})
    return pd.DataFrame(rows), pd.DataFrame(ev)


def a2_collinearity(d):
    """Correlations of log K, log N, log D in the deep design, pooled and within language, (i) and (ii)."""
    cols, out = ["logK", "logN", "logD"], []
    for version, g in (("i", d[(d["ladder"] == "deep") & ~d["with_3b"]]), ("ii", d[d["ladder"] == "deep"])):
        corr = g[cols].corr().stack().reset_index().rename(columns={"level_0": "a", "level_1": "b", 0: "r_pooled"})
        within = (g[cols] - g.groupby("task")[cols].transform("mean")).corr().stack().reset_index()
        corr["r_within_language"] = within[0].to_numpy()
        out.append(corr[corr["a"] < corr["b"]].assign(version=version))
    return pd.concat(out, ignore_index=True)


# ---- ATLAS Eq. 7: BPB = E + A K^phi / N^alpha + B K^psi / D^beta (+ ladder offsets in log BPB)
#
# Two forms. The preferred one, "language scale", makes E, A and B language-specific with a shared A:B
# ratio: log BPB = c_lang + log(e_lang + K^phi / N^alpha + B K^psi / D^beta) (A pinned to 1: the scale
# exp(c_lang) carries each language's level, which differs 2-3x across languages). ATLAS's printed form
# ("shared A, B": one E per language, A and B shared) cannot scale its N and D terms per language and fits
# about three times worse here; it is kept as a sensitivity variant.

EQ7 = ["logA", "phi", "alpha", "logB", "psi", "beta"]
EQ7_LO, EQ7_HI = [-10, -1, 0, -10, -1, 0], [10, 1, 2, 10, 1, 2]
EXPONENTS = ("phi", "alpha", "psi", "beta")
SCALE_FIX = {"logA": 0.0}        # the language scale absorbs A's level in the preferred form
FORM = {True: "language scale", False: "shared A, B"}


def eq7_arrays(d, ladders, langs=None, scale=True):
    """Design arrays; `langs` maps test rows onto a training fit's languages (unknown
    languages dropped); `scale` picks the form (above)."""
    if langs is None:
        codes, langs = pd.factorize(d["task"])
    else:
        d = d[d["task"].isin(langs)]
        codes = pd.Index(langs).get_indexer(d["task"])
    y = d["y"].to_numpy()
    ymin = pd.Series(np.exp(y)).groupby(codes).min().reindex(range(len(langs))).to_numpy()
    return {"code": codes, "langs": np.asarray(langs), "K": d["L"].to_numpy(float), "n": d["N"].to_numpy(float) / 1e9,
            "D": d["D"].to_numpy(float) / 1e9, "y": y, "ymin": ymin, "n_off": len(ladders) - 1, "nlp": 2 if scale else 1,
            "lad": d["ladder"].map({l: i for i, l in enumerate(ladders)}).to_numpy(), "task": d["task"].to_numpy()}


def eq7_pred(p, A):
    nl, k = len(A["langs"]), A["nlp"]
    la, phi, al, lb, psi, be = p[k * nl:k * nl + 6]
    off = np.r_[0.0, p[k * nl + 6:]][A["lad"]]
    core = np.exp(la) * A["K"] ** phi * A["n"] ** -al + np.exp(lb) * A["K"] ** psi * A["D"] ** -be
    if k == 1:
        return np.log(p[:nl][A["code"]] + core) + off
    return p[:nl][A["code"]] + np.log(p[nl:2 * nl][A["code"]] + core) + off


def eq7_jac(p, A):
    """Analytic Jacobian of eq7_pred (dense: ~100 columns, so the exact trust-region
    solver is far faster than finite differences)."""
    nl, k, n = len(A["langs"]), A["nlp"], len(A["y"])
    la, phi, al, lb, psi, be = p[k * nl:k * nl + 6]
    lK, ln_, lD = np.log(A["K"]), np.log(A["n"]), np.log(A["D"])
    t1 = np.exp(la + phi * lK - al * ln_)
    t2 = np.exp(lb + psi * lK - be * lD)
    inv = 1 / (p[(k - 1) * nl:k * nl][A["code"]] + t1 + t2)
    J = np.zeros((n, len(p)))
    rows = np.arange(n)
    if k == 2:
        J[rows, A["code"]] = 1.0
    J[rows, (k - 1) * nl + A["code"]] = inv
    J[:, k * nl:k * nl + 6] = np.c_[t1, t1 * lK, -t1 * ln_, t2, t2 * lK, -t2 * lD] * inv[:, None]
    for i in range(A["n_off"]):
        J[A["lad"] == i + 1, k * nl + 6 + i] = 1.0
    return J


def eq7_E(p, A):
    """Each language's E / its scale (the E-at-0 diagnostic of either form)."""
    nl = len(A["langs"])
    return p[(A["nlp"] - 1) * nl:A["nlp"] * nl]


def _lang_block(A):
    """Bounds and start of the per-language parameters: E in [0, 0.999 x the language's
    smallest BPB] (shared form), or the log scale in [-5, 5] and e >= 0 (scale form)."""
    ymin = np.nan_to_num(A["ymin"], nan=1.0)
    if A["nlp"] == 1:
        return np.zeros(len(ymin)), 0.999 * ymin, 0.3 * ymin
    z = np.zeros(len(ymin))
    return np.r_[z - 5, z], np.r_[z + 5, z + 50], np.r_[np.log(0.5 * ymin), z + 0.5]


def eq7_starts(A, fixed):
    """Hoffmann-style grid over the shared parameters (12 starts; 6 for the scale form,
    whose starts all reach one minimum on this design, a2_eq7_fits.csv `share_starts_at_min`)."""
    nl, k = len(A["langs"]), A["nlp"]
    out = []
    for al in (0.1, 0.3, 0.6):
        for be in ((0.1, 0.3) if k == 1 else (0.2,)):
            for phi, psi in ((0.0, 0.0), (0.1, -0.05)):
                p = np.r_[_lang_block(A)[2], [0.0, phi, al, 0.0, psi, be], np.zeros(A["n_off"])]
                for j, v in (fixed or {}).items():
                    p[k * nl + EQ7.index(j)] = v
                out.append(p)
    return out


def eq7_fit(A, starts=None, fixed=None):
    """Bounded least squares on log BPB; `fixed` pins shared parameters (phi = psi = 0
    is the Chinchilla baseline; one pinned value is a profile point; the scale form
    always pins logA = 0). In the scale form the language log-scale is an intercept in
    log BPB, so it is profiled out exactly (variable projection: the residual and its
    Jacobian demeaned within language). Returns (full params, cost, an exponent on a
    bound, the share of starts that reach the best cost, and a dict: `converged` =
    least_squares' success at the best start, its `status`, and `failed_starts`, the
    starts whose exact trust-region step raised)."""
    fixed = {**(SCALE_FIX if A["nlp"] == 2 else {}), **(fixed or {})}
    nl, k, m = len(A["langs"]), A["nlp"], A["n_off"]
    llo, lhi, _ = _lang_block(A)
    lo, hi = np.r_[llo, EQ7_LO, -np.ones(m)], np.r_[lhi, EQ7_HI, np.ones(m)]
    free = np.ones(k * nl + 6 + m, bool)
    for j in fixed:
        free[k * nl + EQ7.index(j)] = False
    free[:nl * (k - 1)] = False                                  # the profiled log-scale
    cnt = np.bincount(A["code"], minlength=nl)
    demean = ((lambda v: v - (np.bincount(A["code"], v, nl) / cnt)[A["code"]]) if k == 2 else (lambda v: v))
    demean_cols = ((lambda G: G - (np.stack([np.bincount(A["code"], G[:, j], nl) for j in range(G.shape[1])], 1)
                                   / cnt[:, None])[A["code"]]) if k == 2 else (lambda G: G))
    best, best_p, costs, failed = None, None, [], 0
    for p0 in starts or eq7_starts(A, fixed):
        p0 = np.clip(np.asarray(p0, float), lo + 1e-9, hi - 1e-9)
        for j, v in fixed.items():
            p0[k * nl + EQ7.index(j)] = v
        base = p0.copy()

        def resid(pf):
            base[free] = pf
            base[:nl * (k - 1)] = 0.0
            return demean(eq7_pred(base, A) - A["y"])

        def jac(pf):
            base[free] = pf
            return demean_cols(eq7_jac(base, A)[:, free])
        try:
            res = least_squares(resid, p0[free], jac=jac, bounds=(lo[free], hi[free]), method="trf", tr_solver="exact",
                                x_scale="jac")
        except np.linalg.LinAlgError:      # the exact TR step's SVD can fail on a degenerate draw: skip and count
            failed += 1
            continue
        costs.append(res.cost)
        if best is None or res.cost < best.cost:
            best, best_p = res, base.copy()
            best_p[free] = res.x
            if k == 2:                                           # recover the profiled log-scale
                best_p[:nl] = 0.0
                best_p[:nl] = -np.bincount(A["code"], eq7_pred(best_p, A) - A["y"], nl) / cnt
    if best is None and starts is not None:      # every given start failed: the grid
        *res, info = eq7_fit(A, None, {q: v for q, v in fixed.items() if q not in SCALE_FIX})
        return (*res, {**info, "failed_starts": info["failed_starts"] + failed})
    sh = best_p[k * nl:k * nl + 6]
    ex = np.array([q in EXPONENTS for q in EQ7]) & free[k * nl:k * nl + 6]
    at_bound = bool(np.any((np.isclose(sh, EQ7_LO, atol=1e-4) | np.isclose(sh, EQ7_HI, atol=1e-4))[ex]))
    return (best_p, best.cost, at_bound, float(np.mean(np.array(costs) <= best.cost * (1 + 1e-4))),
            {"converged": bool(best.success), "status": int(best.status), "failed_starts": failed})


def _relabel(g, idx, codes):
    """A cluster draw as a frame: every drawn copy of a language is its own language."""
    sub = g.iloc[idx].copy()
    sub["task"] = sub["task"] + "#" + codes.astype(str)
    return sub


def _warm(p, A_fit, A_draw):
    """Warm start for a draw: each drawn language starts at its own parameters from the fit."""
    nl, k = len(A_fit["langs"]), A_fit["nlp"]
    src = pd.Index(A_fit["langs"]).get_indexer([t.split("#")[0] for t in A_draw["langs"]])
    return np.r_[p[:k * nl].reshape(k, nl)[:, src].ravel(), p[k * nl:]]


def eq7_population(d, rng, pop, n_boot, noise, n_boot_cell=0):
    """Eq. 7 and its Chinchilla baseline on one population: point fits (multi-start),
    bootstrap over languages (warm-started at the point fit) paired across (i) and (ii)
    in every population, plus, on deep, (i) without the L2 cells over one epoch and (i)
    in the shared-A,B form. A (ii) draw adds the run-level seed noise (`noise`) to the
    3B cells. Every tenth draw of (i) is refitted from one alternative (grid) start too,
    to check that the warm start does not stay in a worse basin (`grid_start_lower|i`).
    On deep, a jackknife over the six 90M-1.7B sizes (3B kept in (ii)) beside the
    language bootstrap: the residuals carry a shared component per rung; and a
    cell-cluster bootstrap (`n_boot_cell` draws: the 90M-1.7B cells resampled, the 3B
    cells kept with a seed-noise draw), since nearly all of the residual is shared by
    the languages of a cell and the cells' K, T and lists identify phi and psi."""
    ladders = POPULATIONS[pop]
    g = d[d["ladder"].isin(ladders)].reset_index(drop=True)
    variants = {"i": (~g["with_3b"], True), "ii": (pd.Series(True, index=g.index), True)}
    if pop == "deep":
        variants.update({"i (L2 <= 1 epoch)": (~g["with_3b"] & ~(g["epochs"] > 1), True),
                         "i (shared A, B)": (~g["with_3b"], False)})
    fits, point = [], {}
    for v, (m, scale) in variants.items():
        A = eq7_arrays(g[m], ladders, scale=scale)
        for model, fixed in (("Eq7", None), ("Chinchilla (phi = psi = 0)", {"phi": 0.0, "psi": 0.0})):
            p, cost, bound, at_min, info = eq7_fit(A, fixed=fixed)
            nl, n = len(A["langs"]), len(A["y"])
            k = A["nlp"] * nl + 6 + A["n_off"] - len({**(SCALE_FIX if scale else {}), **(fixed or {})})
            aic, bic = info_criteria(cost, n, k)
            if model == "Eq7":
                point[v] = (p, A)
            res = A["y"] - eq7_pred(p, A)
            by_size = pd.Series(res).groupby(g[m]["size"].to_numpy()).mean()
            fits.append({"population": pop, "version": v, "form": FORM[scale], "model": model, "n_rows": n,
                         "n_languages": nl, "n_params": k, **dict(zip(EQ7, p[A["nlp"] * nl:A["nlp"] * nl + 6])),
                         "rmse_log_pct": 100 * np.sqrt(2 * cost / n), "aic": aic, "bic": bic, "at_bound": bound,
                         "share_starts_at_min": at_min, "converged": info["converged"], "ls_status": info["status"],
                         "failed_starts": info["failed_starts"], "n_E_at_0": int((eq7_E(p, A) < 1e-4).sum()),
                         **{f"mean_resid_pct_{s}": 100 * by_size.get(s, np.nan) for s in size_order(by_size.index)}})
    by = [np.where(g["task"].to_numpy() == k)[0] for k in g["task"].unique()]
    draws = []
    for b in range(n_boot):
        idx, codes = cluster_draw(by, rng)
        sub = _relabel(g, idx, codes)
        sub["y"] = sub["y"] + shock3b(sub, rng, *noise)
        row = {"population": pop, "draw": b}
        for v, (m, scale) in variants.items():
            s = sub[m.to_numpy()[idx]]
            A = eq7_arrays(s, ladders, scale=scale)
            p, cost, bound, _, info = eq7_fit(A, starts=[_warm(point[v][0], point[v][1], A)])
            if v == "i" and b % 10 == 0:
                row["grid_start_lower|i"] = bool(eq7_fit(A, starts=eq7_starts(A, None)[:1])[1] < cost * (1 - 1e-4))
            k = A["nlp"] * len(A["langs"])
            row.update({f"{q}|{v}": x for q, x in zip(EQ7, p[k:k + 6])})
            row[f"at_bound|{v}"] = bound
            row[f"converged|{v}"], row[f"failed_starts|{v}"] = info["converged"], info["failed_starts"]
        draws.append(row)
    cdraws = []      # deep: cell-cluster bootstrap (the residual is nearly all shared by a cell's languages)
    units = cell_units(g)
    for b in range(n_boot_cell):
        idx = cell_draw(units, rng)
        sub = g.iloc[idx].copy()
        sub["y"] = sub["y"] + shock3b(sub, rng, *noise)
        row = {"population": pop, "draw": b}
        for v, (m, scale) in variants.items():
            A = eq7_arrays(sub[m.to_numpy()[idx]], ladders, scale=scale)
            p, cost, bound, _, info = eq7_fit(A, starts=[_warm(point[v][0], point[v][1], A)])
            k = A["nlp"] * len(A["langs"])
            row.update({f"{q}|{v}": x for q, x in zip(EQ7, p[k:k + 6])})
            row[f"at_bound|{v}"], row[f"converged|{v}"] = bound, info["converged"]
        cdraws.append(row)
    jk = []
    for v, (m, scale) in (variants.items() if pop == "deep" else ()):
        for sz in g.loc[~g["with_3b"], "size"].unique():
            A = eq7_arrays(g[m & (g["size"] != sz)], ladders, scale=scale)
            p = eq7_fit(A, starts=[_warm(point[v][0], point[v][1], A)] + eq7_starts(A, None)[:1])[0]
            k = A["nlp"] * len(A["langs"])
            jk.append({"population": pop, "version": v, "dropped_size": sz, **dict(zip(EQ7, p[k:k + 6]))})
    return pd.DataFrame(fits), pd.DataFrame(draws), pd.DataFrame(jk), pd.DataFrame(cdraws)


def _ratio(df, q, v=None):
    """A parameter (or a ratio "phi/alpha") from a frame of fits, draws (`q|v` columns) or jackknife rows."""
    col = (lambda c: f"{c}|{v}") if v else (lambda c: c)
    return df[col(q.split("/")[0])] / df[col(q.split("/")[1])] if "/" in q else df[col(q)]


def eq7_intervals(fits, draws, jk, pop, cdraws=None):
    """Point estimate, bootstrap interval and (variant) - (i) difference of every Eq. 7
    parameter (the scale form's pinned logA left out), with the size-jackknife and wide
    intervals where a jackknife ran (deep)."""
    rows = []
    vs = [c.split("|")[1] for c in draws.columns if c.startswith("phi|")]
    pt = lambda v: fits[(fits["population"] == pop) & (fits["version"] == v) & (fits["model"] == "Eq7")].iloc[0]  # noqa: E731
    jv = lambda v: jk[jk["version"] == v].sort_values("dropped_size") if len(jk) else jk  # noqa: E731
    for v in vs:
        f, f0 = pt(v), pt("i")
        for q in EQ7 + ["phi/alpha", "psi/beta"]:
            if q in SCALE_FIX and f["form"] == FORM[True]:
                continue
            dv, est = _ratio(draws, q, v), _ratio(f, q)
            lo, hi = boot_ci(dv)
            row = {"population": pop, "version": v, "form": f["form"], "param": q, "estimate": est, "lo": lo, "hi": hi,
                   "share_draws_at_bound": float(draws[f"at_bound|{v}"].mean()), "n_draws": len(draws),
                   "share_draws_not_converged": float(1 - draws[f"converged|{v}"].mean()),
                   "draws_with_failed_starts": int((draws[f"failed_starts|{v}"] > 0).sum())}
            cv = _ratio(cdraws, q, v) if cdraws is not None and len(cdraws) else None
            if len(jv(v)):
                wide(row, lo, hi, *jk_ci(est, _ratio(jv(v), q)), *(boot_ci(cv) if cv is not None else (np.nan, np.nan)))
            if cv is not None:
                row["p_cell"] = p_boot(cv)
            if q == "psi":
                row["share_draws_above_atlas"] = float((dv > ATLAS_PSI).mean())
            rows.append(row)
            if v != "i" and not (f["form"] != f0["form"] and q in ("logA", "logB")):   # levels differ in meaning across forms
                dd, e0 = dv - _ratio(draws, q, "i"), _ratio(f0, q)
                lo, hi = boot_ci(dd)
                row = {"population": pop, "version": f"({v}) - (i)", "form": f["form"], "param": q,
                       "estimate": est - e0, "lo": lo, "hi": hi, "p_two_sided": p_boot(dd), "n_draws": len(draws)}
                cd = cv - _ratio(cdraws, q, "i") if cv is not None else None
                if len(jv(v)):
                    wide(row, lo, hi, *jk_ci(est - e0, _ratio(jv(v), q).to_numpy() - _ratio(jv("i"), q).to_numpy()),
                         *(boot_ci(cd) if cd is not None else (np.nan, np.nan)))
                if cd is not None:
                    row["p_cell"] = p_boot(cd)
                rows.append(row)
    # joint check of ATLAS's pair: bootstrap Mahalanobis^2 from our estimate (chi2_2 95 % cut 5.99), on the language
    # draws and, where it ran, the cell draws (the widest covariance, the one the verdict reads)
    f0 = pt("i")
    for kind, D in (("draws", draws), ("cell draws", cdraws)):
        if D is None or "phi|i" not in D:
            continue
        rows.append({"population": pop, "version": "i", "param": f"corr(phi, psi) over {kind}",
                     "estimate": float(np.corrcoef(D["phi|i"], D["psi|i"])[0, 1]), "n_draws": len(D)})
        for a, b, at in (("phi", "psi", (ATLAS_PHI, ATLAS_PSI)), ("phi/alpha", "psi/beta", (ATLAS_PHI_ALPHA, ATLAS_PSI_BETA))):
            X = np.c_[_ratio(D, a, "i"), _ratio(D, b, "i")]
            dlt = np.array(at) - np.array([_ratio(f0, a), _ratio(f0, b)])
            rows.append({"population": pop, "version": "i", "param": f"Mahalanobis^2 of ATLAS ({a}, {b}) over {kind}",
                         "estimate": float(dlt @ np.linalg.solve(np.cov(X.T), dlt)), "hi": float(chi2.ppf(0.95, 2)),
                         "n_draws": len(D)})
    if "grid_start_lower|i" in draws:
        rows.append({"population": pop, "version": "i", "param": "share of checked draws one alternative start improves",
                     "estimate": float(draws["grid_start_lower|i"].dropna().astype(bool).mean()),
                     "n_draws": int(draws["grid_start_lower|i"].notna().sum())})
    return pd.DataFrame(rows)


def eq7_profile(d):
    """Profile of the preferred Eq. 7 fit (deep, (i)) over phi and over psi on a 0.025
    grid (beta on a 0.02 grid, to show the phi-beta ridge through `refit_phi`) plus a 0.005
    grid within 0.05 of the estimate: each grid value pinned, the rest refitted; LR = n log(RSS / RSS_min). Residuals
    are correlated within a language, so the LR < 3.84 set is narrower than a valid
    interval; it serves to tell a flat (unidentified) direction from a curved one."""
    g = d[(d["ladder"] == "deep") & ~d["with_3b"]]
    A = eq7_arrays(g, ("deep",))
    p0, c0, *_ = eq7_fit(A)
    n, k = len(A["y"]), A["nlp"] * len(A["langs"])
    rows = []
    for q, grid in (("phi", np.arange(-0.2, 0.5001, 0.025)), ("psi", np.arange(-0.45, 0.2001, 0.025)),
                    ("beta", np.arange(0.06, 0.2601, 0.02))):
        e = p0[k + EQ7.index(q)]
        for v in np.unique(np.round(np.r_[grid, e + np.arange(-0.05, 0.0501, 0.005)], 4)):
            s = p0.copy()
            s[k + EQ7.index(q)] = v
            p, c, *_ = eq7_fit(A, starts=[s] + eq7_starts(A, {q: v})[:1], fixed={q: v})
            c = max(min(c, c0) if np.isclose(v, p0[k + EQ7.index(q)]) else c, c0)
            rows.append({"param": q, "value": v, "rss": 2 * c, "lr": n * np.log(c / c0), "df": 1,
                         **{f"refit_{o}": p[k + EQ7.index(o)] for o in EQ7 if o != q}})
    # ATLAS's pair, both pinned (2 df): psi alone holds -0.04 only far from phi = 0.11 along the phi-psi ridge
    pin = {"phi": ATLAS_PHI, "psi": ATLAS_PSI}
    s = p0.copy()
    for q, v in pin.items():
        s[k + EQ7.index(q)] = v
    p, c, *_ = eq7_fit(A, starts=[s] + eq7_starts(A, pin)[:1], fixed=pin)
    rows.append({"param": "phi, psi = ATLAS", "value": np.nan, "rss": 2 * c, "lr": n * np.log(max(c, c0) / c0), "df": 2,
                 **{f"refit_{o}": p[k + EQ7.index(o)] for o in EQ7 if o not in pin}})
    prof = pd.DataFrame(rows)
    prof["inside_lr_3.84"] = prof["lr"] < 3.84
    prof["inside_lr_set"] = prof["lr"] < chi2.ppf(0.95, prof["df"])
    return prof


def eq7_eval(d, rng, pop="deep", forms=(True, False)):
    """ATLAS-style evaluation of Eq. 7 against the Chinchilla baseline on one population
    (both forms on deep, the preferred one elsewhere): in sample, held-out 1.7B (R2(N)),
    held-out builds (R2(M): fit A, predict AT3, B, ZH, ES) and the 3B cells from the
    90M-1.7B fit. Every held-out fit is multi-start from the grid only (no warm start
    from a fit that saw the test rows); the training fit's shared parameters are kept."""
    ladders = POPULATIONS[pop]
    g = d[d["ladder"].isin(ladders)]
    gi = g[~g["with_3b"]]
    tests = {"R2 in-sample": (gi, gi), "R2(N): hold out 1.7B": (gi[gi["size"] != "1.7B"], gi[gi["size"] == "1.7B"]),
             "R2(M): fit A, predict AT3+B+ZH+ES": (gi[gi["data"] == "A"], gi[gi["data"] != "A"]),
             "3B from the 90M-1.7B fit": (gi, g[g["with_3b"]])}
    rows = []
    for test, (tr, te) in tests.items():
        for scale in forms:
            sfx = "" if scale else " (shared A, B)"
            errs = {}
            for model, fixed in (("Eq7", None), ("Chinchilla (phi = psi = 0)", {"phi": 0.0, "psi": 0.0})):
                A = eq7_arrays(tr, ladders, scale=scale)
                p = eq7_fit(A, fixed=fixed)[0]
                T = eq7_arrays(te, ladders, langs=A["langs"], scale=scale)
                errs[model] = T["y"] - eq7_pred(p, T)
                k = A["nlp"] * len(A["langs"])
                rows.append({"population": pop, "model": model + sfx, "form": FORM[scale], "evaluation": test,
                             "r2_log_bpb": float(1 - (errs[model] ** 2).sum() / ((T["y"] - T["y"].mean()) ** 2).sum()),
                             "rmse_log_bpb_pct": float(100 * np.sqrt((errs[model] ** 2).mean())), "n_test": len(T["y"]),
                             **{f"train_{q}": x for q, x in zip(EQ7, p[k:k + 6])}})
            est, lo, hi = rmse_diff_ci(pd.DataFrame({"task": T["task"]}), errs["Eq7"], errs["Chinchilla (phi = psi = 0)"], rng)
            rows.append({"population": pop, "model": "Eq7 minus Chinchilla" + sfx, "form": FORM[scale], "evaluation": test,
                         "rmse_log_bpb_pct": est, "lo": lo, "hi": hi, "n_test": len(T["y"]),
                         "r2_gain": rows[-2]["r2_log_bpb"] - rows[-1]["r2_log_bpb"]})
    return pd.DataFrame(rows)


def iso_loss(draws, fits, jk, cdraws):
    """ATLAS's iso-loss rule from K to rK languages: N'/N = r^(phi/alpha), D_t'/D_t =
    r^(psi/beta), D_tot'/D_tot = r^(1 + psi/beta), C'/C = r^(1 + phi/alpha + psi/beta).
    The last two assume ATLAS's even sampling (D_tot = K D_t); our English half is fixed,
    so they are ATLAS's formula applied to our exponents, not our mixture's budget.
    Language-bootstrap, size-jackknife and cell-bootstrap intervals and the widest of the three."""
    rows = []
    for v in [c.split("|")[1] for c in draws.columns if c.startswith("phi|")]:
        f = fits[(fits["version"] == v) & (fits["model"] == "Eq7")].iloc[0]
        j = jk[jk["version"] == v]
        pa, pb = _ratio(draws, "phi/alpha", v), _ratio(draws, "psi/beta", v)
        fa, fb = _ratio(f, "phi/alpha"), _ratio(f, "psi/beta")
        ja, jb = _ratio(j, "phi/alpha").to_numpy(), _ratio(j, "psi/beta").to_numpy()
        ca, cb = _ratio(cdraws, "phi/alpha", v), _ratio(cdraws, "psi/beta", v)
        for r in (2, 4):
            mult = {"model size N'/N": lambda a, b: r ** a, "per-language data D_t'/D_t": lambda a, b: r ** b,
                    "total data D_tot'/D_tot": lambda a, b: r ** (1 + b), "compute C'/C": lambda a, b: r ** (1 + a + b)}
            for q, fn in mult.items():
                est, (lo, hi) = fn(fa, fb), boot_ci(fn(pa, pb))
                rows.append(wide({"version": v, "r": r, "quantity": q, "estimate": est, "lo": lo, "hi": hi,
                                  "atlas": fn(ATLAS_PHI_ALPHA, ATLAS_PSI_BETA),
                                  "assumes": "ATLAS even sampling (D_tot = K D_t)" if q.startswith(("total", "compute")) else ""},
                                 lo, hi, *jk_ci(est, fn(ja, jb)), *boot_ci(fn(ca, cb))))
    return pd.DataFrame(rows)


def eq7_per_language(d, rng, min_L=3):
    """Eq. 7 per language (one E, A, B; shared nothing, so the two forms coincide), deep,
    (i), languages trained at `min_L` or more values of L (with two, K takes two values and
    phi, psi run to their bounds); case bootstrap over cells, N_BOOT_LANG draws (intervals
    and a bootstrap p floored at 1 / N_BOOT_LANG, too coarse for Holm). The test of
    phi = 0 and of psi = 0 is a profile likelihood ratio instead (pinned at 0, the rest
    refitted; chi2_1 p on n log(RSS_0 / RSS)), Holm-adjusted across languages. The rows
    are cells of one language, but they share a rung residual, so the LR p is approximate."""
    g = d[(d["ladder"] == "deep") & ~d["with_3b"]]
    rows = []
    for task, gl in g.groupby("task"):
        if gl["L"].nunique() < min_L:
            continue
        gl = gl.reset_index(drop=True)
        A = eq7_arrays(gl, ("deep",), scale=False)
        p, c, bound, _, info = eq7_fit(A)
        dr = []
        for _ in range(N_BOOT_LANG):
            s = gl.iloc[rng.integers(0, len(gl), len(gl))]
            B = eq7_arrays(s, ("deep",), scale=False)
            q, _, bd, _, inf = eq7_fit(B, starts=[np.r_[min(p[0], 0.99 * B["ymin"][0]), p[1:]]])
            dr.append(np.r_[q[1:7], bd, inf["converged"]])
        dr = np.array(dr)
        row = {"task": task, "n_rows": len(gl), "n_L": gl["L"].nunique(), "n_builds": gl["data"].nunique(),
               "E": p[0], "E_at_0": bool(p[0] < 1e-4), "at_bound": bound, "converged": info["converged"],
               "share_draws_at_bound": float(dr[:, 6].mean()), "share_draws_not_converged": float(1 - dr[:, 7].mean())}
        for j, q in enumerate(EQ7):
            row.update({q: p[1 + j], f"{q}_lo": boot_ci(dr[:, j])[0], f"{q}_hi": boot_ci(dr[:, j])[1]})
            if q in ("phi", "psi"):
                row[f"{q}_p"] = max(p_boot(dr[:, j]), 1 / N_BOOT_LANG)
                s0 = p.copy()
                s0[1 + j] = 0.0
                c0 = eq7_fit(A, starts=[s0] + eq7_starts(A, {q: 0.0})[:1], fixed={q: 0.0})[1]
                row[f"{q}_lr"] = len(gl) * np.log(max(c0, c) / c)
                row[f"{q}_p_lr"] = float(chi2.sf(row[f"{q}_lr"], 1))
        rows.append(row)
    out = pd.DataFrame(rows)
    for q in ("phi", "psi"):
        out[f"{q}_p_holm"] = holm(out[f"{q}_p_lr"])
    return out


# --------------------------------------------------------------------------- A4

CONTRASTS = {  # name -> [(cell (data, L), baseline (data, L))]
    "L vs L1 (A)": [(("A", L), ("A", 1)) for L in (2, 8, 15, 30, 50)],
    "B vs A": [(("B", L), ("A", L)) for L in (8, 15, 30)],
    "L vs L8 (A)": [(("A", L), ("A", 8)) for L in (15, 30, 50)],
}


def a4_rows(fin, meta, shares):
    """Untrained targets in pairs of deep / seed-1904 cells of one size: y = 100 x
    the change of log BPB from the baseline cell to the cell; x = the change of the
    share of the FineWeb-2 half in the target's script / family / genus (0 at L1).
    A target is kept when its language (iso2) is trained in neither cell. Rule 2
    exception: this is the transfer question."""
    f = fin[(fin["ladder"] == "deep") & (fin["seed"] == GRID_SEED)].set_index(["size", "data", "L", "task"])["primary_score"]
    sh = shares[shares["task"] != EN].merge(meta[["script", "family", "genus", "iso2"]], left_on="task", right_index=True)
    prof = {}
    for (L, data), cs in sh.groupby(["L", "data"]):
        tot = cs["share"].sum()
        prof[(data, L)] = ({k: cs.groupby(k)["share"].sum().div(tot).to_dict() for k in ("script", "family", "genus")},
                           set(cs["iso2"]) | {"en"})
    prof[("A", 1)] = ({"script": {}, "family": {}, "genus": {}}, {"en"})
    cells = fin[(fin["ladder"] == "deep") & (fin["seed"] == GRID_SEED)].drop_duplicates(["size", "data", "L"])
    have = set(zip(cells["size"], cells["data"], cells["L"]))
    n_of = cells.drop_duplicates("size").set_index("size")["N"]
    rows = []
    for contrast, pairs in CONTRASTS.items():
        for (dc, Lc), (db, Lb) in pairs:
            (pc, trc), (pb, trb) = prof[(dc, Lc)], prof[(db, Lb)]
            for size in size_order(cells["size"].unique()):
                if (size, dc, Lc) not in have or (size, db, Lb) not in have:
                    continue
                for task, m in meta.iterrows():
                    if task == EN or m.iso2 in trc | trb or (size, dc, Lc, task) not in f.index \
                            or (size, db, Lb, task) not in f.index:
                        continue
                    v, b = f[(size, dc, Lc, task)], f[(size, db, Lb, task)]
                    r = {"contrast": contrast, "pair": f"{size}|{dc}-L{Lc}|{db}-L{Lb}", "size": size, "N": n_of[size],
                         "with_3b": size not in ANALYSIS_SIZES, "L": Lc, "data": dc, "baseline": f"{db}-L{Lb}",
                         "task": task, "iso2": m.iso2, "script": m.script, "family": m.family, "genus": m.genus,
                         "latin_target": float(m.script == "Latn"), "ie_target": float(m.family == "Indo-European"),
                         "bpb": v, "bpb_baseline": b, "dlog_pct": 100 * np.log(v / b)}
                    for k in ("script", "family", "genus"):
                        key = m[k]
                        r[f"x_{k}"] = (np.nan if k == "genus" and pd.isna(key)
                                       else pc[k].get(key, 0.0) - pb[k].get(key, 0.0))
                    rows.append(r)
    t = pd.DataFrame(rows)
    t["c_logN"] = np.log10(t["N"]) - np.log10(t.loc[~t["with_3b"], "N"]).mean()
    t["x_script_x_logN"] = t["x_script"] * t["c_logN"]
    return t      # untrained targets by design: rule 2's exception, declared in check_rules.EXEMPT[2]


A4_SPECS = {"script": ["x_script"], "family": ["x_family"], "genus": ["x_genus"],
            "script+genus": ["x_script", "x_genus"], "script x size": ["x_script", "x_script_x_logN"]}
A4_HUBER = ("script", "script+genus")
A4_CONTROLS = ["latin_target", "ie_target"]


def jk_p(est, lo, hi, n) -> float:
    """Two-sided t p (n - 1 df) of a jackknife interval from `jk_ci` over n units (A4: the scripts
    in which the term varies)."""
    q = t_dist.ppf(0.975, n - 1)
    se = (hi - lo) / (2 * q)
    return float(2 * t_dist.sf(abs(est) / se, n - 1)) if se > 0 else np.nan


def a4_fit(t, rng, noise):
    """Pair fixed effects (one intercept per cell pair) + Latin / Indo-European target
    controls; OLS for every spec, Huber for script and script+genus. Inference, paired
    across (i) and (ii):
      - a cluster bootstrap over target languages (iso2, so the FineWeb-2 dialect and
        script variants of one language are one cluster);
      - over scripts. The script share is constant within a script in a pair and varies
        in only ~5 scripts, so a percentile script-cluster bootstrap is unreliable: a draw
        holding no varying non-Latin script leaves the share absorbed by the pair effects
        and the Latin control (near-singular fits). Those draws are dropped and counted
        (`n_draws_degenerate`, specs with the script share); beside it a leave-one-script-
        out jackknife over the scripts in which the term varies (`lo_script_jk`/`hi_script_jk`,
        `p_script_jk`, t with `n_scripts_jk` - 1 df) and the LOSO range over every script
        with the most influential script. The verdicts need this jackknife and the language interval (synthesis).
    A (ii) draw adds the seed noise of both 3B runs of a pair (`noise`, log BPB)."""
    sd_run, sd_idio = noise
    out = []
    for contrast, tc in t.groupby("contrast", sort=False):
        tc = tc.reset_index(drop=True)
        versions = {"i": ~tc["with_3b"].to_numpy(), **({"ii": np.ones(len(tc), bool)} if tc["with_3b"].any() else {})}
        units = {u: [np.where(tc[u].to_numpy() == k)[0] for k in tc[u].unique()] for u in ("iso2", "script")}
        scripts = tc["script"].unique()
        varying = {k for k in tc.loc[tc["x_script"] != 0, "script"].unique() if k != "Latn"}
        pair_code = pd.factorize(tc["pair"])[0]
        is3b = tc["with_3b"].to_numpy()
        cell_c, cells = pd.factorize(pd.concat([tc["size"] + "|" + tc["data"] + "-L" + tc["L"].astype(str),
                                                tc["size"] + "|" + tc["baseline"]]))
        cc, bc = cell_c[:len(tc)], cell_c[len(tc):]
        jobs = [(s, est) for s in A4_SPECS for est in (("OLS", "Huber") if s in A4_HUBER else ("OLS",))]
        arr = {c: tc[c].to_numpy(float) for c in {c for s in A4_SPECS.values() for c in s} | set(A4_CONTROLS)}
        ok = {s: np.all([np.isfinite(arr[c]) for c in A4_SPECS[s]], 0) for s in A4_SPECS}
        yv = tc["dlog_pct"].to_numpy()
        carriers = {c: set(tc.loc[tc[c].fillna(0) != 0, "script"]) for c in arr}

        def run(idx, v, y):
            res = {}
            for s, est in jobs:
                sub = idx[versions[v][idx] & ok[s][idx]]
                X = np.stack([arr[c][sub] for c in A4_SPECS[s] + A4_CONTROLS], 1)
                res[(s, est)] = fe_fit(X, y[sub], np.unique(pair_code[sub], return_inverse=True)[1],
                                       huber=est == "Huber")[:len(A4_SPECS[s])]
            return res

        def shocked():
            c = rng.normal(0, sd_run, len(cells))
            return yv + is3b * 100 * (c[cc] - c[bc] + rng.normal(0, np.sqrt(2) * sd_idio, len(tc)))

        point = {v: run(np.arange(len(tc)), v, yv) for v in versions}
        draws = {(u, v): [] for u in units for v in versions}
        degenerate = []
        for u, by in units.items():
            for _ in range(N_BOOT):
                idx, _ = cluster_draw(by, rng)
                if u == "script":
                    degenerate.append(not varying & set(tc["script"].to_numpy()[idx]))
                y = shocked()
                for v in versions:
                    draws[(u, v)].append(run(idx, v, y))
        degenerate = np.array(degenerate)
        loso = {v: {k: run(np.where(tc["script"].to_numpy() != k)[0], v, yv) for k in scripts} for v in versions}

        def coef(u, v, s, est, j):
            c = np.array([dr[(s, est)][j] for dr in draws[(u, v)]])
            return c[~degenerate] if u == "script" and "x_script" in A4_SPECS[s] else c

        def script_jk(est_, th, term):
            """Jackknife interval and p over the scripts in which `term` varies (the effective
            clusters: leaving out any other script barely moves the estimate, yet it would add to
            n, to the (n - 1) / n factor and to the t df), the LOSO range over every script and the
            most influential script."""
            th = pd.Series(th)
            var = [k for k in th.index if k in carriers[term]]
            lo, hi = jk_ci(est_, th[var].to_numpy())
            k = (th - est_).abs().idxmax()
            return {"lo_script_jk": lo, "hi_script_jk": hi, "p_script_jk": jk_p(est_, lo, hi, len(var)),
                    "n_scripts_jk": len(var), "loso_min": th.min(), "loso_max": th.max(), "loso_most_influential": k,
                    "coef_without_it": th[k]}

        for (s, est) in jobs:
            nd = int(degenerate.sum()) if "x_script" in A4_SPECS[s] else 0
            for j, term in enumerate(A4_SPECS[s]):
                for v in versions:
                    dv, ds = coef("iso2", v, s, est, j), coef("script", v, s, est, j)
                    m = versions[v] & ok[s]
                    e = point[v][(s, est)][j]
                    out.append({"contrast": contrast, "version": v, "spec": s, "estimator": est, "term": term,
                                "coef_pct_per_unit_share": e, "lo": boot_ci(dv)[0],
                                "hi": boot_ci(dv)[1], "p_two_sided": p_boot(dv), "lo_script": boot_ci(ds)[0],
                                "hi_script": boot_ci(ds)[1], "p_script": p_boot(ds), "n_draws_degenerate": nd,
                                **script_jk(e, {k: loso[v][k][(s, est)][j] for k in scripts}, term),
                                "n_rows": int(m.sum()),
                                "n_targets": tc.loc[m, "iso2"].nunique(), "n_subsets": tc.loc[m, "task"].nunique(),
                                "n_scripts": tc.loc[m, "script"].nunique(),
                                "n_scripts_x_nonzero": tc.loc[m & (tc["x_script"] != 0), "script"].nunique(),
                                "n_pairs": tc.loc[m, "pair"].nunique()})
                if "ii" in versions:
                    dd = coef("iso2", "ii", s, est, j) - coef("iso2", "i", s, est, j)
                    dsc = coef("script", "ii", s, est, j) - coef("script", "i", s, est, j)
                    e = point["ii"][(s, est)][j] - point["i"][(s, est)][j]
                    out.append({"contrast": contrast, "version": "ii-i", "spec": s, "estimator": est, "term": term,
                                "coef_pct_per_unit_share": e,
                                "lo": boot_ci(dd)[0], "hi": boot_ci(dd)[1], "p_two_sided": p_boot(dd),
                                "lo_script": boot_ci(dsc)[0], "hi_script": boot_ci(dsc)[1], "p_script": p_boot(dsc),
                                "n_draws_degenerate": nd,
                                **script_jk(e, {k: loso["ii"][k][(s, est)][j] - loso["i"][k][(s, est)][j]
                                                for k in scripts}, term)})
    return pd.DataFrame(out)


def a4_per_target(t):
    """One test per target language (vs-L1 contrast, (i)). The share change depends on
    L only, so each target is first averaged over sizes to one row per L (the sizes are
    repeated measures of one x, not independent points); y and x are residualised on the
    L means across targets (the pair fixed effects at this level), then the target's own
    OLS slope over its L values; Holm across targets whose script share varies."""
    tc = (t[(t["contrast"] == "L vs L1 (A)") & ~t["with_3b"]].groupby(["task", "L"])
          .agg(dlog_pct=("dlog_pct", "mean"), x_script=("x_script", "first"), script=("script", "first"),
               n_sizes=("size", "nunique")).reset_index())
    g = pd.factorize(tc["L"])[0]
    res = lambda v: v - (np.bincount(g, v) / np.bincount(g))[g]  # noqa: E731
    tc["ry"], tc["rx"] = res(tc["dlog_pct"].to_numpy()), res(tc["x_script"].to_numpy())
    rows = []
    for task, gg in tc.groupby("task"):
        if gg["x_script"].nunique() < 3:
            continue
        lr = linregress(gg["rx"], gg["ry"])
        rows.append({"task": task, "script": gg["script"].iloc[0], "n_L": len(gg), "n_sizes_max": int(gg["n_sizes"].max()),
                     "slope": lr.slope, "p_two_sided": lr.pvalue})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_two_sided"])
    return out


# --------------------------------------------------------------------------- figures

def _fig_note(fig, text):
    """The how-computed line, at the top of the figure above the panel titles (rule 12); wrapped by
    hand to the figure width (matplotlib's wrap=True misplaces text outside the axes area)."""
    fig.text(0.01, 0.99, textwrap.fill(text, int(fig.get_figwidth() * 17)), fontsize=7, color=S.MUTED, va="bottom")


def fig_share_validation(val, out_dir):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ex, rem = val[~val["from_remainder"]], val[val["from_remainder"]]
    ax.scatter(ex["share_reconstructed"], ex["share_bytes_proportional"], s=14, color=S.RAMP[2], lw=0, label="rq02 share")
    ax.scatter(rem["share_reconstructed"], rem["share_bytes_proportional"], s=22, facecolor="white", edgecolor=S.ALERT,
               label="not in rq02 (remainder of the 50 % half)")
    lab = val[(val["rel_err_bytes"].abs() > 0.4) | val["from_remainder"]].sort_values("share_reconstructed")
    for j, r in enumerate(lab.itertuples()):      # the languages more than 40 % off and the remainder, offsets alternating
        ax.annotate(r.language + (" (remainder)" if r.from_remainder else ""), (r.share_reconstructed, r.share_bytes_proportional),
                    fontsize=5.5, color=S.ALERT if r.from_remainder else S.MUTED, textcoords="offset points",
                    xytext=(-5, 5) if r.from_remainder else (3, 4 if j % 2 else -7), ha="right" if r.from_remainder else "left")
    lim = [val[["share_reconstructed", "share_bytes_proportional"]].min().min() * .8, .2]
    ax.plot(lim, lim, ls="--", color=S.MUTED, lw=.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("scheme-A L50 share (rq02; hollow: remainder)"); ax.set_ylabel("share proportional to train-split bytes")
    ax.set_title("Token shares: the bytes approximation\nagainst the exact A-L50 shares", loc="left")
    ax.legend(frameon=False, fontsize=6, loc="upper left"); S.clean(ax); ax.grid(color=S.GRID, lw=.6)
    _fig_note(fig, "49 A-L50 FineWeb-2 subsets. The reconstruction equals rq02's share_L50 by construction; the AT3 (T = 3) and "
              "scheme-B shares built from it are not validated off the cluster. Labelled: the languages more than 40 % off, and the remainder-filled one.")
    val.to_csv(out_dir / "token_share_validation.csv", index=False)
    S.save_figure(fig, out_dir, "token_share_validation")


def fig_a1(d, sd_by_size, sd_pool, fits, ex, e, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    cols = dict(zip([8, 15, 30, 50], S.RAMP))
    for ax, base in ((axes[0], 2), (axes[1], 8)):
        g = d[(d["baseline_L"] == base) & (d["data"] == "A")]
        for L, gl in g.groupby("L"):
            gl = gl.sort_values("N")
            ax.plot(gl["N"], gl["delta_pct"], marker="o", ms=4, color=cols.get(L, S.SERIES[1]), label=f"L{L}")
            g3 = gl[gl["with_3b"]]
            ax.scatter(g3["N"], g3["delta_pct"], s=40, facecolor="white", edgecolor=cols.get(L, S.SERIES[1]), zorder=3)
        sizes = size_order(g["size"].unique())
        band = [100 * 2 * np.sqrt(2) * sd_by_size.get(s, sd_pool) / g[g["size"] == s]["bpb_en_baseline"].iloc[0] for s in sizes]
        ax.fill_between([g[g["size"] == s]["N"].iloc[0] for s in sizes], [-b for b in band], band, color=S.NODATA, alpha=.7, lw=0,
                        label="±2·√2·seed SD")
        ax.axhline(0, color=S.MUTED, lw=.6)
        if base == 8:
            ax.axvline(NON_EMB["1.7B"] * 1.3, color=S.MUTED, lw=.6, ls=":")
            ax.text(NON_EMB["1.7B"] * 1.35, ax.get_ylim()[1], "3B: above the\nreference (rule 10\nexception)",
                    fontsize=6, color=S.MUTED, va="top")
        ax.set_xscale("log"); ax.set_xlabel("non-embedding parameters")
        ax.set_ylabel(f"English BPB change vs L{base} (%)")
        ax.set_title(f"({'ab'[base == 8]}) English BPB at L vs L{base}\nfixed English tokens, scheme A", loc="left")
        ax.legend(frameon=False, fontsize=6.5); S.clean(ax); ax.grid(color=S.GRID, lw=.6)
    ax = axes[2]
    p = fits[(fits.version == "i") & (fits.model == "K_phi")][MODELS["K_phi"][1]].to_numpy()[0]
    nn = np.geomspace(0.08, 3.2, 50)
    for L, gl in e.groupby("L"):
        c = cols.get(L, S.SERIES[1])
        g1, g3 = gl[~gl["with_3b"]], gl[gl["with_3b"]]
        ax.scatter(g1["N"], g1["primary_score"], s=14, color=c, marker="o", label=f"L{L}")
        ax.scatter(g3["N"], g3["primary_score"], s=22, facecolor="white", edgecolor=c, zorder=3)
        ax.plot(nn * 1e9, _m_a1(p, {"K": np.full_like(nn, L), "n": nn}), color=c, lw=1)
    k = ex[ex.model == "K_phi"]
    ax.scatter(np.full(len(k), e.loc[e["with_3b"], "N"].iloc[0]), k["predicted"], marker="x", color=S.ALERT, s=20,
               label="3B predicted from 90M–1.7B")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("non-embedding parameters"); ax.set_ylabel("English BPB")
    ax.set_title("(c) English BPB and the fit E + A·K^φ·N^−α\non 90M–1.7B (E pins at 0: a log-log slope); 3B held out", loc="left")
    ax.legend(frameon=False, fontsize=6.5); S.clean(ax); ax.grid(color=S.GRID, lw=.6)
    _fig_note(fig, "Final checkpoint, deep ladder, seed 1904, English = bpb_dclm; English tokens are 50·N at every L ≥ 2. "
              "Grey band: ±2·√2 × the English BPB seed SD at that size (pooled where the size has no replicates). "
              "Hollow markers (b, c): 3B, loaded above the reference (rule 10 exception); in (c) held out of the fit.")
    fig.subplots_adjust(wspace=.35)
    d.to_csv(out_dir / "a1_english_penalty.csv", index=False)
    S.save_figure(fig, out_dir, "a1_english_penalty")


def fig_a2(ci, draws, prof, ev, rev, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    ax = axes[0]
    ax.scatter(draws["phi|i"], draws["psi|i"], s=4, alpha=.35, color=S.RAMP[1], lw=0, label="bootstrap draws (languages)")
    pt = ci[(ci["population"] == "deep") & (ci["version"] == "i")].set_index("param")["estimate"]
    ax.scatter([pt["phi"]], [pt["psi"]], s=40, color=S.RAMP[3], label="our fit (language scale, deep, 90M–1.7B)")
    sh = ci[(ci["population"] == "deep") & (ci["version"] == "i (shared A, B)")].set_index("param")["estimate"]
    ax.scatter([sh["phi"]], [sh["psi"]], s=40, marker="D", facecolor="white", edgecolor=S.RAMP[3],
               label="ATLAS's form (shared A, B)")
    ax.scatter([ATLAS_PHI], [ATLAS_PSI], s=70, marker="*", color=S.ALERT, label="ATLAS (φ 0.11, ψ −0.04)")
    ax.axhline(0, color=S.MUTED, lw=.6); ax.axvline(0, color=S.MUTED, lw=.6)
    ax.set_xlabel("φ (capacity term, K^φ / N^α)"); ax.set_ylabel("ψ (data term, K^ψ / D^β)")
    ax.set_title("(a) Eq. 7: φ and ψ estimated jointly", loc="left")
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2); S.clean(ax); ax.grid(color=S.GRID, lw=.6)
    ax = axes[1]
    for q, c in (("phi", S.SERIES[0]), ("psi", S.SERIES[1])):
        g = prof[prof["param"] == q]      # the beta rows (the phi-beta ridge) are in the CSV
        ax.plot(g["value"], g["lr"], marker="o", ms=3, color=c, label=f"{'φ' if q == 'phi' else 'ψ'} pinned")
    ax.axhline(3.84, color=S.MUTED, lw=.6, ls="--")
    near = prof[(prof["lr"] <= 40) & prof["param"].isin(["phi", "psi"])]["value"]
    ax.set_xlim(near.min() - 0.02, near.max() + 0.02)
    ax.text(0.01, 3.84, " LR 3.84", fontsize=6, color=S.MUTED, va="bottom", transform=ax.get_yaxis_transform())
    ax.set_ylim(-1, 40); ax.set_xlabel("pinned value"); ax.set_ylabel("n·log(RSS / RSS_min), clipped at 40")
    ax.set_title("(b) profile: is each exponent identified?", loc="left")
    ax.legend(frameon=False, fontsize=6.5); S.clean(ax); ax.grid(color=S.GRID, lw=.6)
    ax = axes[2]
    short = {"R2(N): hold out 1.7B": "hold out 1.7B", "R2(M): fit A, predict AT3+B+ZH+ES": "hold out\nAT3, B, ZH, ES",
             "3B from the 90M-1.7B fit": "3B from\n90M–1.7B"}
    tests = list(short)
    rv = rev[(rev["population"] == "deep") & (rev["model"] == "K_N_D minus no K")].set_index("evaluation")
    rv = rv.rename(index={"R2(M): fit A, predict the other builds": "R2(M): fit A, predict AT3+B+ZH+ES"})
    for j, (src, lab, c, mk) in enumerate((
            (ev[ev["model"] == "Eq7 minus Chinchilla"].set_index("evaluation"), "Eq. 7 − Chinchilla (language scale)", S.RAMP[3], "o"),
            (ev[ev["model"] == "Eq7 minus Chinchilla (shared A, B)"].set_index("evaluation"), "Eq. 7 − Chinchilla (shared A, B)",
             S.SERIES[1], "D"),
            (rv, "reduced form, with K − without", S.SERIES[2], "s"))):
        v = src.reindex(tests)
        y = np.arange(len(tests)) + (j - 1) * 0.22
        ax.errorbar(v["rmse_log_bpb_pct"], y, xerr=[v["rmse_log_bpb_pct"] - v["lo"], v["hi"] - v["rmse_log_bpb_pct"]],
                    fmt=mk, ms=4, color=c, capsize=2, label=lab)
    ax.axvline(0, color=S.MUTED, lw=.6)
    ax.set_yticks(range(len(tests))); ax.set_yticklabels([short[t] for t in tests], fontsize=7)
    ax.invert_yaxis(); ax.set_xlabel("held-out RMSE of log BPB, with K minus without (pp)")
    ax.set_title("(c) what K buys out of sample (< 0: K helps)", loc="left")
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2)); S.clean(ax)
    ax.grid(axis="x", color=S.GRID, lw=.6)
    _fig_note(fig, "BPB = s_lang·(e_lang + K^φ/N^α + B·K^ψ/D^β) (E, A, B per language, shared A:B ratio) on the trained non-English "
              "(language, cell) pairs, deep, seed 1904, L ≥ 2, every build, D = the language's training tokens. Least squares on "
              "log BPB; draws: bootstrap over languages. (b) residuals are correlated within a language, so the LR line is a "
              "guide, not a test. (c) intervals: test-sample bootstrap over languages, fits held fixed.")
    fig.subplots_adjust(wspace=.38, bottom=.2)
    ci.to_csv(out_dir / "a2_eq7_fit.csv", index=False)
    S.save_figure(fig, out_dir, "a2_eq7_fit")


def fig_a3(s, per, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    for data, mk, col in (("A", "o", S.RAMP[2]), ("AT3", "s", S.SERIES[2]), ("B", "D", S.SERIES[1])):
        g = s[(s["data"] == data) & (s["version"] == "i")].sort_values("L")
        if g.empty:
            continue
        ax.plot(g["L"], g["en_loglog_slope"], marker=mk, ls="-", color=col, label=f"English, {data}")
        gn = g.dropna(subset=["non_en_median_loglog_slope_lo"])
        ax.errorbar(gn["L"], gn["non_en_median_loglog_slope"],
                    yerr=[gn["non_en_median_loglog_slope"] - gn["non_en_median_loglog_slope_lo"],
                          gn["non_en_median_loglog_slope_hi"] - gn["non_en_median_loglog_slope"]],
                    marker=mk, ls="--", color=col, mfc="white", capsize=2, label=f"median non-English, {data}")
    ax.set_xscale("log"); ax.set_xticks([1, 2, 8, 15, 30, 50]); ax.set_xticklabels(["1", "2", "8", "15", "30", "50"])
    ax.set_xlabel("languages in the mixture (L)"); ax.set_ylabel("−d log BPB / d log N (90M–1.7B)")
    ax.set_title("(a) per-language exponent vs multilinguality", loc="left")
    ax.legend(frameon=False, fontsize=6.5); S.clean(ax); ax.grid(color=S.GRID, lw=.6)
    ax = axes[1]
    for j, L in enumerate((15, 30, 50)):
        g = per[per["L"] == L].sort_values("task")
        y = np.arange(len(g)) + (j - 1) * 0.25
        ax.errorbar(g["diff_L_minus_L8"], y, xerr=[g["diff_L_minus_L8"] - g["lo"], g["hi"] - g["diff_L_minus_L8"]],
                    fmt="o", ms=3, color=S.RAMP[j + 1], capsize=1.5, label=f"L{L} − L8")
        sig = g[g["p_holm"] < 0.05]
        ax.scatter(sig["diff_L_minus_L8"], y[(g["p_holm"] < 0.05).to_numpy()], s=40, facecolor="none",
                   edgecolor=S.ALERT, lw=.8)
    g = per[per["L"] == 15].sort_values("task")
    ax.set_yticks(range(len(g))); ax.set_yticklabels([t[4:] for t in g["task"]], fontsize=7)
    ax.axvline(0, color=S.MUTED, lw=.6); ax.set_xlabel("exponent change vs L8 (same language)")
    ax.set_title("(b) the L8 languages, one test each\n(red ring: Holm p < 0.05)", loc="left")
    ax.legend(frameon=False, fontsize=6.5); S.clean(ax); ax.grid(axis="x", color=S.GRID, lw=.6)
    _fig_note(fig, "Deep, seed 1904, final checkpoint, trained languages only; D ∝ N, so this is a joint exponent. "
              "(a) bars on the median non-English exponent: bootstrap over languages (English is one series, no bar). "
              "(b) bars: paired bootstrap over six sizes (approximate).")
    fig.subplots_adjust(wspace=.3)
    s.to_csv(out_dir / "a3_exponents_summary.csv", index=False)
    S.save_figure(fig, out_dir, "a3_exponents_summary")


def fig_a4(t, coefs, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    # SIZE_COLOR's light end vanishes on white at this marker size: a wider ramp (sizes in order, 3B dark green as in style)
    sz = size_order(t["size"].unique())
    size_col = {s_: (S.SIZE_COLOR["3B"] if s_ == "3B" else mpl.colormaps["plasma"](0.85 - 0.8 * j / 5))
                for j, s_ in enumerate(sz)}
    for ax, contrast, lab in ((axes[0], "L vs L1 (A)", "(a) vs the English-only L1 cell"),
                              (axes[1], "B vs A", "(b) scheme B vs scheme A, same L and size")):
        g0 = t[t["contrast"] == contrast]
        for size in size_order(g0["size"].unique()):
            g = g0[g0["size"] == size]
            ax.scatter(g["x_script"], g["dlog_pct"].clip(-30, 30), s=6, alpha=.6, color=size_col[size], lw=0, label=size)
        n_out = int((g0["dlog_pct"].abs() > 30).sum())
        ax.set_ylim(-32, 32)
        c = coefs[(coefs.contrast == contrast) & (coefs.spec == "script") & (coefs.version == "i")].set_index("estimator")
        ax.set_xlabel("change of the same-script share of the FineWeb-2 half")
        ax.set_ylabel(f"log BPB change (%); {n_out} of {len(g0)} beyond ±30 % at the edge", fontsize=7)
        ax.set_title(f"{lab}\nOLS {c.at['OLS', 'coef_pct_per_unit_share']:+.1f}, script jackknife "
                     f"[{c.at['OLS', 'lo_script_jk']:+.1f}, {c.at['OLS', 'hi_script_jk']:+.1f}]; "
                     f"Huber {c.at['Huber', 'coef_pct_per_unit_share']:+.1f} % per unit", loc="left", fontsize=8)
        ax.legend(frameon=False, fontsize=6, markerscale=2, ncol=2, loc="upper right"); S.clean(ax); ax.grid(color=S.GRID, lw=.6)
    ax = axes[2]
    # the genus term given script (script+genus) is the one the synthesis reads; the genus-only spec beside it
    c = coefs[(coefs["version"].isin(["i", "ii"])) & (((coefs["term"].isin(["x_script", "x_genus", "x_family"]))
              & coefs["spec"].isin(["script", "genus", "family"])) | ((coefs["spec"] == "script+genus") & (coefs["term"] == "x_genus")))
              ].reset_index(drop=True)
    lab = [f"{r.contrast} · {'genus | script' if r.spec == 'script+genus' else r.term[2:]} · {r.estimator}"
           f"{' · +3B' if r.version == 'ii' else ''}" for r in c.itertuples()]
    y = np.arange(len(c))
    col = c["term"].map({"x_script": S.SERIES[0], "x_genus": S.SERIES[2], "x_family": S.SERIES[1]})
    lo_x, hi_x = -70, 50
    est = c["coef_pct_per_unit_share"]
    for (lo, hi, lw) in ((c["lo_script_jk"], c["hi_script_jk"], .7), (c["lo"], c["hi"], 2.2)):
        ax.hlines(y, lo.clip(lo_x, hi_x), hi.clip(lo_x, hi_x), color=S.MUTED, lw=lw)
    for side, m, edge in ((c["lo_script_jk"] < lo_x, "<", lo_x), (c["hi_script_jk"] > hi_x, ">", hi_x)):
        ax.scatter(np.full(int(side.sum()), edge), y[side.to_numpy()], marker=m, s=10, color=S.MUTED)
    xc = est.clip(lo_x, hi_x)
    off = xc != est
    ax.scatter(xc[~off], y[~off], c=col[~off], s=14, zorder=3)
    ax.scatter(xc[off], y[off], c=col[off], s=22, marker=">", zorder=3)        # estimate past the clip edge
    for yy, xx, v in zip(y[off], xc[off], est[off]):
        ax.annotate(f"{v:+.0f}", (xx, yy), xytext=(-4, 3), textcoords="offset points", ha="right", fontsize=5.5, color=S.MUTED)
    ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=5.5); ax.invert_yaxis()
    ax.axvline(0, color=S.MUTED, lw=.6); ax.set_xlabel("% log BPB per unit share")
    ax.set_xlim(lo_x - 3, hi_x + 3)
    ax.set_title("(c) every contrast, script / genus / genus | script / family\nthick: 95 % over target languages; thin: leave-one-script-out "
                 "jackknife over the scripts whose share varies\n(the verdicts'); clipped at −70 / +50 (◂ ▸)", loc="left", fontsize=8)
    for lab_, c_ in (("script", S.SERIES[0]), ("genus, genus | script", S.SERIES[2]), ("family", S.SERIES[1])):
        ax.scatter([], [], s=14, color=c_, label=lab_)
    ax.legend(frameon=False, fontsize=6, loc="lower left", title="term", title_fontsize=6)
    S.clean(ax); ax.grid(axis="x", color=S.GRID, lw=.6)
    _fig_note(fig, "Rule 2 exception: untrained target languages (trained in neither cell; dialects of a trained language "
              "left out). Deep, seed 1904; pair fixed effects + Latin / Indo-European target controls. (a), (b): y clipped at "
              "±30 %. +3B: with the 3B pairs (rule 10 exception).")
    fig.subplots_adjust(wspace=.75, left=.05, right=.99)
    coefs.to_csv(out_dir / "a4_transfer_fit.csv", index=False)
    S.save_figure(fig, out_dir, "a4_transfer_fit")


def fig_populations(summ, out_dir):
    keys = [("A1", "phi"), ("A2 Eq7", "phi"), ("A2 Eq7", "psi"), ("A2 reduced", "kappa (log K)"),
            ("A3", "non-English exponent per doubling of L"), ("A3", "English exponent per doubling of L")]
    fig, axes = plt.subplots(1, len(keys), figsize=(17, 3.4), sharey=True)
    pops = list(POPULATIONS)
    for ax, (an, est) in zip(axes, keys):
        g = summ[(summ["analysis"] == an) & (summ["estimate"] == est) & (summ["version"] == "i")].set_index("population")
        g = g.reindex(pops)
        y = np.arange(len(pops))
        ax.errorbar(g["value"], y, xerr=[(g["value"] - g["lo"]).clip(lower=0), (g["hi"] - g["value"]).clip(lower=0)],
                    fmt="o", ms=4, color=S.RAMP[2],
                    ecolor=S.MUTED, capsize=2)
        if g["lo_wide"].notna().any():      # deep's wide interval, the one the A2 verdicts read
            ax.plot([g["lo_wide"].iloc[0], g["hi_wide"].iloc[0]], [-0.3, -0.3], color=S.ALERT, lw=1)
        ax.axvline(0, color=S.MUTED, lw=.6)
        if est in ("phi", "psi") and an == "A2 Eq7":
            ax.axvline(ATLAS_PHI if est == "phi" else ATLAS_PSI, color=S.ALERT, lw=.8, ls="--")
        ax.set_title(f"{an}: {est.replace(' exponent per doubling of L', ' exp. / doubling L')}", loc="left", fontsize=8)
        S.clean(ax); ax.grid(axis="x", color=S.GRID, lw=.6)
    axes[0].set_yticks(range(len(pops))); axes[0].set_yticklabels(pops); axes[0].invert_yaxis()
    _fig_note(fig, "Version (i), 90M–1.7B, seed 1904 ((ii) and (ii) − (i) rows are in populations_summary.csv); a multi-ladder "
              "population carries one log-BPB offset per extra ladder. Intervals: 95 % bootstrap, unit and draws in "
              "populations_summary.csv (bootstrap_unit, n_boot): A1 over cells; A2 over languages only "
              f"({N_BOOT} draws on deep, {N_BOOT_SLOW} on the other Eq. 7 populations), narrower than the wide interval the A2 "
              "verdicts read (red bar above deep: language bootstrap, size jackknife and cell bootstrap, deep only); "
              "A3 non-English over languages with seed noise added, A3 English over series (descriptive). Red dashed: ATLAS.")
    summ.to_csv(out_dir / "populations_summary.csv", index=False)
    S.save_figure(fig, out_dir, "populations_summary")


# --------------------------------------------------------------------------- synthesis and README

def verdict(est, lo, hi, atlas=None, sign=None):
    """A value claim (`atlas`): consistent if the interval holds the ATLAS value and
    excludes 0, inconclusive if it holds both (it cannot tell ATLAS's value from no
    effect), 'same sign, other magnitude' if it excludes ATLAS's value on the same side
    of 0, inconsistent otherwise. A sign claim (`sign` = -1 / +1): consistent if the
    interval excludes 0 on that side, inconsistent if on the other, else inconclusive."""
    if atlas is not None:
        if lo <= atlas <= hi:
            return "inconclusive (holds 0 and ATLAS's value)" if lo <= 0 <= hi else "consistent"
        if np.sign(lo) == np.sign(hi) == np.sign(atlas):
            return "same sign, other magnitude"
        return "inconsistent"
    if sign * lo > 0 and sign * hi > 0:
        return "consistent"
    if sign * lo < 0 and sign * hi < 0:
        return "inconsistent"
    return "inconclusive"


def weaker(*vs):
    """The weaker of two verdicts on one claim (two estimators): agreement keeps it,
    any disagreement is inconclusive."""
    return vs[0] if len(set(vs)) == 1 else "inconclusive"


def synthesis(out_dir) -> pd.DataFrame:
    rd = lambda n: pd.read_csv(out_dir / f"{n}.csv")  # noqa: E731
    a1, tr, en3 = rd("a1_english_fit_ci"), rd("a1_english_penalty_trend"), rd("a3_english_exponent_vs_L1")
    pen = rd("a1_english_penalty")
    q7, red, ev7, a4 = rd("a2_eq7_fit"), rd("a2_reduced_form"), rd("a2_eq7_eval"), rd("a4_transfer_fit")
    pop3, rep, f7, prof = rd("populations_summary"), rd("a2_repetition"), rd("a2_eq7_fits"), rd("a2_eq7_profile")
    pick = lambda df, **kw: df.loc[np.logical_and.reduce([df[k] == v for k, v in kw.items()])].iloc[0]  # noqa: E731
    # A2 verdicts read the wide interval (the widest of the language bootstrap, size jackknife and cell bootstrap),
    # A4 verdicts need the language-clustered interval AND the leave-one-script-out jackknife (Holm across A4)
    rows = []

    def as_ci(r, lo, hi):
        r = r.copy()
        r["lo"], r["hi"] = r[lo], r[hi]
        return r

    def add(claim, atlas_txt, test, r, est_col, atlas=None, sign=None, caveat="", verdict_txt=None):
        e, lo, hi = r[est_col], r["lo"], r["hi"]
        rows.append({"atlas_claim": claim, "atlas": atlas_txt, "our_test": test, "estimate": e, "lo": lo, "hi": hi,
                     "verdict": verdict_txt or verdict(e, lo, hi, atlas, sign), "caveat": caveat})

    rmse = {v: pick(f7, population="deep", version=v, model="Eq7")["rmse_log_pct"] for v in ("i", "i (shared A, B)")}
    lang = lambda r: (f"language bootstrap [{r['lo']:.3f}, {r['hi']:.3f}], size jackknife [{r['lo_size_jk']:.3f}, "  # noqa: E731
                      f"{r['hi_size_jk']:.3f}], cell bootstrap [{r['lo_cell']:.3f}, {r['hi_cell']:.3f}]")

    a1phi = pick(a1, population="deep", version="i", param="phi")
    add("curse: more languages raise the loss at fixed own data", "Eq. 7 with phi = 0.11 > 0",
        "A1: d log BPB / d log K of English at fixed English tokens (deep, A); sign only", a1phi, "estimate", sign=+1,
        caveat=f"E pins at 0 in {100 * a1phi['share_draws_E_at_0']:.0f} % of the draws, so this is the elasticity of the total English loss in K (comparable with "
                "the reduced form's kappa), not ATLAS's phi on the capacity term; our English share is fixed at 50 %")
    phi = pick(q7, population="deep", version="i", param="phi")
    phi_sh = pick(q7, population="deep", version="i (shared A, B)", param="phi")
    v_sh = verdict(phi_sh["estimate"], phi_sh["lo_wide"], phi_sh["hi_wide"], ATLAS_PHI)
    # ATLAS's pair, jointly: the bootstrap Mahalanobis^2 and the profile LR with both pinned (2 df, cut 5.99)
    mah = pick(q7, population="deep", version="i", param="Mahalanobis^2 of ATLAS (phi, psi) over cell draws")
    jlr = pick(prof, param="phi, psi = ATLAS")
    joint_ok = mah["estimate"] < mah["hi"]
    joint = (f"jointly, ATLAS's (phi, psi) = (0.11, -0.04) is {'inside' if joint_ok else 'outside'} our uncertainty "
             f"(Mahalanobis^2 {mah['estimate']:.0f} with the cell-bootstrap covariance, the widest; 95 % cut 5.99; the "
             f"language bootstrap and the profile LR with both pinned, {jlr['lr']:.0f}, ignore the within-language "
             f"correlation and overstate it): phi and psi correlate at "
             f"{pick(q7, population='deep', version='i', param='corr(phi, psi) over cell draws')['estimate']:.2f} over cell "
             "draws, so psi holds -0.04 only where phi is far below 0.11")
    sign_txt = ("phi > 0 holds on the wide interval" if phi["lo_wide"] > 0 else
                f"phi > 0 holds on the language bootstrap [{phi['lo']:.3f}, {phi['hi']:.3f}] but not on the wide interval")
    add("curse: capacity term grows with K", "phi = 0.11", "A2: phi in Eq. 7 with language scale (AIC-preferred), non-English (deep); wide interval",
        as_ci(phi, "lo_wide", "hi_wide"), "estimate", atlas=ATLAS_PHI,
        caveat=f"{lang(phi)}; ATLAS's printed form (shared A, B), which the data reject (in-sample RMSE "
               f"{rmse['i (shared A, B)']:.2f} % against {rmse['i']:.2f} %), gives {phi_sh['estimate']:.3f} [{phi_sh['lo_wide']:.3f}, "
               f"{phi_sh['hi_wide']:.3f}] ({v_sh}); {sign_txt}. phi trades off against beta along a ridge "
               f"(a2_eq7_profile.csv, beta pinned); {joint}; the net K effect at fixed N and D is the reduced form's kappa")
    psi = pick(q7, population="deep", version="i", param="psi")
    alt = {v: as_ci(pick(q7, population="deep", version=v, param="psi"), "lo_wide", "hi_wide")
           for v in ("ii", "i (L2 <= 1 epoch)", "i (shared A, B)")}
    v_psi = verdict(psi["estimate"], psi["lo_wide"], psi["hi_wide"], sign=-1)
    add("extra languages help the data term", "psi = -0.04", "A2: psi in Eq. 7 with language scale, non-English (deep); wide interval",
        as_ci(psi, "lo_wide", "hi_wide"), "estimate",
        verdict_txt=(f"sign {v_psi} (ATLAS: psi < 0); the value is not separately identified, and the joint (phi, psi) is "
                     f"{'consistent' if joint_ok else 'inconsistent'}"),
        caveat=f"{lang(psi)}; the interval alone holds -0.04 ({100 * psi['share_draws_above_atlas']:.1f} % of language draws lie "
               f"above it), but {joint}; " + "; ".join(
            f"{v}: {verdict(r['estimate'], r['lo'], r['hi'], sign=-1)} sign ({r['estimate']:.3f}, wide [{r['lo']:.3f}, {r['hi']:.3f}])"
            for v, r in alt.items()) + "; per-language D falls as K grows by design, so psi is read off the T and list variation")
    t = pick(tr, data="A", L="mean over L > baseline", baseline_L=2, version="i", quantity="delta_pct")
    add("the K penalty declines for larger models", "Fig. 4", "A1: English penalty vs L2, % per decade of N",
        t, "slope_per_decade", sign=-1,
        caveat=f"six sizes (case bootstrap, approximate); seed-noise SD of this slope {t['seed_sd_slope']:.2f}")
    ab = pick(red, population="deep", version="i", term="a - b")
    add("model size beats data at the margin", "|dS/dlog N| > |dS/dlog D|", "A2 reduced form: a - b (deep); wide interval",
        as_ci(ab, "lo_wide", "hi_wide"), "coef", sign=+1,
        caveat=f"{lang(ab)}; our a - b compares loss elasticities in N and in the language's own D, not ATLAS's derivative of "
               "the multilinguality penalty in total data; log N and log D correlate strongly within a language")
    l12 = pen[(pen["data"] == "A") & (pen["baseline_L"] == 1) & (pen["L"].astype(str) == "2") & ~pen["with_3b"]]
    tl = pick(tr, data="A", L="2", baseline_L=1, version="i", quantity="delta_pct")
    add("multilingual training taxes English at equal compute (level)", "Unimax frontier above monolingual (Sec. 3, Fig. 1); its 'most pronounced for English' is not tested (English only here)",
        "A1: English BPB at L2 vs L1, same size and budget (mean; min to max over the six sizes, not an interval)",
        {"m": l12["delta_pct"].mean(), "lo": l12["delta_pct"].min(), "hi": l12["delta_pct"].max()}, "m", sign=+1,
        caveat=f"{l12['delta_over_noise'].min():.0f}-{l12['delta_over_noise'].max():.0f} sqrt2 seed SDs at every size; like ATLAS's "
               f"contrast it halves English's tokens; the gap shrinks with size ({tl['slope_per_decade']:+.2f} "
               f"[{tl['lo']:+.2f}, {tl['hi']:+.2f}] pp per decade)")
    e3 = pick(en3, L="mean L>=2")
    add("multilingual training lowers the exponent (English)",
        "0.41 mono vs 0.16 Unimax for English (Table C.1; 0.41 is the monolingual-vocab run, the same-vocab contrast is 0.63, E 0.83, to 0.16)",
        "A3: English local log-log slope, mean over L >= 2 minus L1 (descriptive)", e3, "diff_L_minus_L1",
        verdict_txt="not the same comparison",
        caveat=f"ATLAS's exponents are reducible-loss exponents of offset fits (E 0.67 mono, 0.83 mono on the multilingual vocab, 0.00 Unimax); ours are local "
               f"total-loss slopes (E = 0), and the sign of a total-slope contrast does not follow from a reducible-exponent "
               f"contrast. Observed: our English slope rises slightly from L1 to L >= 2 "
               f"({e3['diff_L_minus_L1'] / e3['seed_sd_slope_diff']:.1f} seed-noise SDs of the difference; size jackknife "
               f"[{e3['jk_lo']:.4f}, {e3['jk_hi']:.4f}]), so our English gap shrinks with size; L1 also doubles English tokens; "
               "six sizes")
    add("multilingual training lowers the exponent", "Table C.1", "A3: non-English exponent per doubling of L (deep)",
        pick(pop3, analysis="A3", estimate="non-English exponent per doubling of L", population="deep", version="i"),
        "value", verdict_txt="not testable (different contrast)",
        caveat="ATLAS contrasts monolingual with multilingual runs and we have no monolingual non-English runs; ours is "
               "within multilingual runs, within language, and a language's own share falls as L grows")
    def a4_sign(r):
        """Sign claim (-1) that needs the language-clustered interval AND the script jackknife to agree; a
        leave-one-script-out range across 0 makes it inconclusive."""
        v = [verdict(r["coef_pct_per_unit_share"], r[lo], r[hi], sign=-1) for lo, hi in (("lo", "hi"), ("lo_script_jk", "hi_script_jk"))]
        v = weaker(*v)
        return "inconclusive" if v != "inconclusive" and np.sign(r["loso_min"]) != np.sign(r["loso_max"]) else v

    def a4_p(r):
        return max(r["p_two_sided"], r["p_script_jk"], 1 / N_BOOT)

    a4_claims = [
        ("same-script data transfers more", "-0.23 vs -0.39 (shared vs not)", "A4: same-script share, vs L1",
         dict(contrast="L vs L1 (A)", spec="script", term="x_script"), "cell fixed effects; Latin targets also share English's script"),
        ("same-script data transfers more", "-0.23 vs -0.39", "A4: same-script share, scheme B vs A (paired)",
         dict(contrast="B vs A", spec="script", term="x_script"), "only the list changes between the two cells"),
        ("same-family data transfers more", "Sec. 4", "A4: same top-level-family share, vs L1",
         dict(contrast="L vs L1 (A)", spec="family", term="x_family"),
         "top-level family is coarse (Indo-European holds most rows) and collinear with Latin script"),
        ("same-family data transfers more", "Sec. 4", "A4: same top-level-family share, scheme B vs A (paired)",
         dict(contrast="B vs A", spec="family", term="x_family"),
         "top-level family is coarse (Indo-European holds most rows) and collinear with Latin script"),
        ("same-family data transfers more", "Sec. 4", "A4: same-genus share given script, vs L1",
         dict(contrast="L vs L1 (A)", spec="script+genus", term="x_genus"), "genus from languages.json; targets without one are left out"),
        ("same-family data transfers more", "Sec. 4", "A4: same-genus share given script, scheme B vs A (paired)",
         dict(contrast="B vs A", spec="script+genus", term="x_genus"), "genus from languages.json; targets without one are left out"),
        ("larger models transfer more", "App. C.2", "A4: same-script share x log10 N, vs L1",
         dict(contrast="L vs L1 (A)", spec="script x size", term="x_script_x_logN"), "six sizes, 18x span")]
    sel = lambda v, kw: a4[(a4["version"] == v) & np.logical_and.reduce([a4[k] == x for k, x in kw.items()])]  # noqa: E731
    # one p per claim: the largest over both intervals and both estimators; Holm across the A4 claims
    p_claim = holm([max(a4_p(r) for _, r in sel("i", kw).iterrows()) for *_, kw, _ in a4_claims])

    def a4_verdict(rs, ph):
        v = weaker(*(a4_sign(r) for r in rs))
        v = "inconclusive" if v != "inconclusive" and ph >= 0.05 else v
        o = rs[0]
        if v != "inconclusive" and abs(o["coef_without_it"]) < 0.5 * abs(o["coef_pct_per_unit_share"]):
            v += f" (driven by {o['loso_most_influential']})"
        return v

    for (claim, atlas_txt, test, kw, caveat), ph in zip(a4_claims, p_claim):
        rs = [r for _, r in sel("i", kw).sort_values("estimator", key=lambda e: e != "OLS").iterrows()]
        o, h = rs[0], (rs[1] if len(rs) > 1 else None)
        hub = (f"; Huber {h['coef_pct_per_unit_share']:.1f}, language-clustered [{h['lo']:.1f}, {h['hi']:.1f}], script "
               f"jackknife [{h['lo_script_jk']:.1f}, {h['hi_script_jk']:.1f}]") if h is not None else ""
        r2 = [r for _, r in sel("ii", kw).sort_values("estimator", key=lambda e: e != "OLS").iterrows()]
        ii = ""
        if r2:      # the (ii) verdict on the same rule, Bonferroni over the A4 claims (conditional on the realised 3B rung)
            p2 = min(1.0, len(a4_claims) * max(a4_p(r) for r in r2))
            ii = (f"; (ii) with 3B: {r2[0]['coef_pct_per_unit_share']:.1f}, language-clustered [{r2[0]['lo']:.1f}, "
                  f"{r2[0]['hi']:.1f}], script jackknife [{r2[0]['lo_script_jk']:.1f}, {r2[0]['hi_script_jk']:.1f}], "
                  f"Bonferroni p {p2:.3f}: {a4_verdict(r2, p2)}")
        add(claim, atlas_txt, test + ", OLS; language-clustered interval shown" + (" (Huber beside it)" if h is not None else ""),
            o, "coef_pct_per_unit_share", verdict_txt=a4_verdict(rs, ph),
            caveat=f"needs the language-clustered interval and the leave-one-script-out jackknife "
                   f"[{o['lo_script_jk']:.1f}, {o['hi_script_jk']:.1f}] to agree, and Holm over the {len(a4_claims)} A4 claims "
                   f"(p {ph:.3f}); leaving one script out gives {o['loso_min']:.1f} to {o['loso_max']:.1f} "
                   f"({o['loso_most_influential']} out: {o['coef_without_it']:.1f}){hub}; the script share varies in "
                   f"{int(o['n_scripts_x_nonzero'])} scripts{ii}; {caveat}")
    rows.append({"atlas_claim": "English is the most frequent top-5 transfer source (19 of 30 targets, Sec. 4)", "verdict": "not testable",
                 "caveat": "English is half of every cell's data, so it is never absent to measure its transfer"})
    rows.append({"atlas_claim": "monolingual scaling curves are nearly parallel across languages (Fig. 1)",
                 "verdict": "not testable", "caveat": "no monolingual non-English runs"})
    for evaluation, what, atlas_txt in (
            ("R2(N): hold out 1.7B", "held-out sizes", "R2(N) -0.99 (Chinchilla), -0.65 (MSL) vs 0.89: gain +1.88 / +1.54 (the > 0.3 of the text is in-sample R2, 0.98 vs 0.64 / 0.67)"),
            ("R2(M): fit A, predict AT3+B+ZH+ES", "held-out mixtures", "R2(M) 0.61 (Chinchilla), 0.70 (MSL) vs 0.82: gain +0.21 / +0.12")):
        r = pick(ev7, population="deep", model="Eq7 minus Chinchilla", evaluation=evaluation)
        add(f"the ATLAS law predicts {what} better than baselines (Table 1)", atlas_txt,
            f"A2: Eq. 7 minus Chinchilla (phi = psi = 0), {what}, RMSE of log BPB (pp)", r, "rmse_log_bpb_pct",
            verdict_txt="not the same comparison",
            caveat=f"R2 gain {r['r2_gain']:+.4f}; ATLAS's gain is its full law (Eq. 1-3, with D_eff and transfer) against "
                   "Chinchilla and MSL baselines, not Eq. 7 against phi = psi = 0; interval: test-sample bootstrap over languages "
                   "with both fits held fixed (no fit uncertainty, one realisation of the held-out rung)")
    for claim in ("pretrain-vs-finetune crossover (Sec. 6)", "fitted tau-weighted D_eff (Eq. 1-3)",
                  "repetition saturation after many epochs (Eq. 3; Fig. 1, Hindi and Swahili)", "transfer asymmetry (r = -0.11)"):
        top = rep.loc[rep["epochs"].idxmax()]
        rows.append({"atlas_claim": claim, "verdict": "not testable",
                     "caveat": {"pretrain-vs-finetune crossover (Sec. 6)": "no finetuning runs",
                                "fitted tau-weighted D_eff (Eq. 1-3)": "no bilingual co-training grid to fit tau on",
                                "repetition saturation after many epochs (Eq. 3; Fig. 1, Hindi and Swahili)": f"our maximum is {top['data']} at {top['size']}, "
                                                                 f"{top['epochs']:.2f} epochs",
                                "transfer asymmetry (r = -0.11)": "needs A->B and B->A runs; no language pair is "
                                                                  "trained alone in both directions"}[claim]})
    return pd.DataFrame(rows)


def _ci(r, est="estimate", p=3):
    return f"{r[est]:.{p}f} [{r['lo']:.{p}f}, {r['hi']:.{p}f}]"


def generate_readme(out_dir, n_cells, n_3b):
    """The README's numbers, read back from the CSVs just written (README rule 7)."""
    readme = HERE / "README.md"
    rd = lambda n: pd.read_csv(out_dir / f"{n}.csv")  # noqa: E731
    pick = lambda df, **kw: df.loc[np.logical_and.reduce([df[k] == v for k, v in kw.items()])].iloc[0]  # noqa: E731
    # the report's files carry no date in their contents; the fetch (git archive | tar) stamps each file
    # with the commit time of the report, so the file time IS the report's date unless the cache was copied
    snap = datetime.date.fromtimestamp((ladder_dir() / "ladder_report.md").stat().st_mtime)
    yard, cov, rnd = rd("seed_noise_yardstick"), rd("populations_coverage"), rd("seed_noise_run_level")
    rp = rnd.iloc[-1]
    replace_block(readme, "atlas-setup", "\n".join([
        f"Snapshot: ladder report of {snap} (local cache; the date the fetch stamped on `ladder_report.md`), "
        f"{n_cells} cells read, {n_3b} of them at 3B.", "",
        "**Seed yardstick** (`seed_noise_yardstick.csv`, pooled from the per-cell SDs in `seed_noise_bpb.csv`; English BPB "
        "seed SD; deep cells with replicate seeds):", "",
        md_table(["size", "replicated cells", "seeds", "English seed SD", "source"],
                 [[r.size, r.replicated_cells, r.n_seeds, f"{r.en_seed_sd:.5f}", r.source] for r in yard.itertuples()]),
        "", f"**Run-level seed noise** (`seed_noise_run_level.csv`; log BPB, trained languages, {len(rnd) - 1} replicated deep "
        f"cells with two or more languages): the shift a seed gives every language of a run has SD {rp.sd_run:.4f} "
        f"(per cell {rnd.sd_run[:-1].min():.4f} to {rnd.sd_run[:-1].max():.4f}), the rest {rp.sd_idio:.4f} per language. "
        "Every (ii) draw adds this noise to the single 3B runs.",
        "", "**Population coverage** (`populations_coverage.csv`; seed 1904; non-embedding parameters per size from `configs/models.json`, the N "
        "every fit uses; 3B is deep only):", "",
        md_table(["ladder", "sizes", "N (M)", "L", "builds", "cells"],
                 [[r.ladder, r.sizes, r.n_non_emb_M, r.L, r.builds, r.n_cells] for r in cov.itertuples()]), "",
        "Not parameter-matched: " + "; ".join(UNMATCHED_PAIRS.values()) + " (`utils.UNMATCHED_PAIRS`)."]), GEN)

    tr, a1, ex = rd("a1_english_penalty_trend"), rd("a1_english_fit_ci"), rd("a1_english_fit_3b_extrapolation")
    pen, fits = rd("a1_english_penalty"), rd("a1_english_fit")
    pa = pen[(pen.data == "A") & (pen.baseline_L == 2) & ~pen.with_3b]
    mx = pa.loc[pa.delta_pct.idxmax()]
    l12 = pen[(pen.data == "A") & (pen.baseline_L == 1) & (pen.L == 2)]
    t2 = lambda **kw: pick(tr, quantity="delta_pct", baseline_L=2, L="mean over L > baseline", **kw)  # noqa: E731
    fd = fits[(fits.population == "deep")].set_index(["version", "model"])
    ph = pick(a1, population="deep", version="i", param="phi")
    phr = pick(a1, population="deep (A+AT3+B)", version="i", param="phi")
    replace_block(readme, "atlas-a1", "\n".join([
        f"- Penalty vs L2 (scheme A, 90M-1.7B, L8-L50): {pa.delta_pct.min():+.2f} % to {pa.delta_pct.max():+.2f} % "
        f"(largest at {mx['size']} L{int(mx.L)}); {int((pa.delta_over_noise.abs() > 2).sum())} of {len(pa)} cells beyond "
        f"2 √2-SDs of seed noise with each size's own SD, {int((pa.delta_over_noise_pooled.abs() > 2).sum())} with the pooled "
        f"SD (the per-size SDs rest on about six degrees of freedom; 175M's is the smallest). At 1.7B: "
        + ", ".join(f"L{r.L} {r.delta_pct:+.2f} %" for r in pa[pa["size"] == "1.7B"].sort_values("L").itertuples()) + ".",
        "- Trend of the mean penalty, % per decade of N, (i), case bootstrap over six sizes (approximate), seed-noise SD of "
        "the slope in brackets: " + "; ".join(
            f"{dd} {_ci(t2(data=dd, version='i'), 'slope_per_decade', 2)} (SD {t2(data=dd, version='i')['seed_sd_slope']:.2f})"
            for dd in ("A", "AT3", "B")) + ".",
        f"- L1 → L2 (half the English tokens, K 1 → 2): {l12.delta_pct.min():+.2f} % to {l12.delta_pct.max():+.2f} % "
        f"({l12.delta_over_noise.min():.0f}-{l12.delta_over_noise.max():.0f} √2-SDs); trend "
        f"{_ci(pick(tr, quantity='delta_pct', baseline_L=1, L='2', data='A', version='i'), 'slope_per_decade', 2)} "
        "pp per decade.",
        f"- Fit E + A·K^φ·N^−α (deep, L ≥ 2, scheme A, {int(fd.loc[('i', 'K_phi'), 'n_cells'])} cells): φ = {_ci(ph, p=4)}, "
        f"α = {_ci(pick(a1, population='deep', version='i', param='alpha'), p=4)}; with AT3 and B "
        f"({int(pick(fits, population='deep (A+AT3+B)', version='i', model='K_phi')['n_cells'])} cells) φ = {_ci(phr, p=4)}. "
        f"E is at its lower bound 0 in the point fit and in {100 * ph['share_draws_E_at_0']:.0f} % of the draws, so φ is "
        "d log BPB / d log K of the total English loss and α a local log-log slope; an exponent sits on its bound in "
        f"{100 * ph['share_draws_at_bound']:.0f} % of the draws.",
        f"- AIC / BIC: with K {fd.loc[('i', 'K_phi'), 'aic']:.1f} / {fd.loc[('i', 'K_phi'), 'bic']:.1f}, without K "
        f"{fd.loc[('i', 'no_K'), 'aic']:.1f} / {fd.loc[('i', 'no_K'), 'bic']:.1f}, six-parameter form "
        f"{fd.loc[('i', 'K_phi_plus_N'), 'aic']:.1f} / {fd.loc[('i', 'K_phi_plus_N'), 'bic']:.1f}.",
        f"- 3B: the 90M-1.7B fit's error on the {len(ex[ex.model == 'K_phi'])} scheme-A 3B cells is "
        f"{ex[ex.model == 'K_phi'].rel_err_pct.min():+.2f} % to {ex[ex.model == 'K_phi'].rel_err_pct.max():+.2f} % "
        f"(positive = over-predicts BPB). (ii) φ = {_ci(pick(a1, population='deep', version='ii', param='phi'), p=4)}."]), GEN)

    q7, ev7, iso, prof = rd("a2_eq7_fit"), rd("a2_eq7_eval"), rd("a2_iso_loss"), rd("a2_eq7_profile")
    red, rev, col, rep = rd("a2_reduced_form"), rd("a2_reduced_form_eval"), rd("a2_design_collinearity"), rd("a2_repetition")
    pl, f7, jk7 = rd("a2_eq7_per_language"), rd("a2_eq7_fits"), rd("a2_eq7_size_jackknife")
    jk7 = jk7[jk7.version == "i"]
    qd = q7[q7.population == "deep"]
    ev7 = ev7[ev7.population == "deep"]

    def q7ci(v, q, wide_ci=False):
        m = qd[(qd.version == v) & (qd.param == q)]
        if m.empty:
            return "0 (pinned)"
        r = m.iloc[0]
        return f"{r.estimate:.3f} [{r.lo_wide:.3f}, {r.hi_wide:.3f}]" if wide_ci else _ci(r)
    corr = pick(qd, version="i", param="corr(phi, psi) over draws")["estimate"]
    grid_chk = pick(qd, version="i", param="share of checked draws one alternative start improves")
    prof_rows = []
    for q in ("phi", "psi"):
        g = prof[prof.param == q]
        ins = g[g["inside_lr_3.84"]]
        prof_rows.append([q, f"{ins.value.min():.3f} to {ins.value.max():.3f}" if len(ins) else "none",
                          "yes" if len(ins) and not (g["inside_lr_3.84"].iloc[0] or g["inside_lr_3.84"].iloc[-1]) else "no"])
    f7d = f7[(f7.population == "deep") & (f7.model == "Eq7")].set_index("version")
    f7c = f7[(f7.population == "deep") & (f7.model != "Eq7")].set_index("version")
    within = pick(col, a="logD", b="logN", version="i")["r_within_language"]
    vcols = ["i", "ii", "i (L2 <= 1 epoch)", "i (shared A, B)"]
    sizes = [c[len("mean_resid_pct_"):] for c in f7.columns if c.startswith("mean_resid_pct_")]
    psi_i = pick(qd, version="i", param="psi")
    rv = lambda ev: pick(rev, population="deep", model="K_N_D", evaluation=ev)  # noqa: E731
    red_name = {"R2 in-sample": "R2 in-sample", "R2(N): hold out 1.7B": "R2(N): hold out 1.7B",
                "R2(M): fit A, predict AT3+B+ZH+ES": "R2(M): fit A, predict the other builds",
                "3B from the 90M-1.7B fit": "3B from the 90M-1.7B fit"}
    dq = lambda v, q: qd[(qd.version == f"({v}) - (i)") & (qd.param == q)]  # noqa: E731
    replace_block(readme, "atlas-a2", "\n".join([
        "**Eq. 7, deep: (i) 90M-1.7B with language scale (preferred), (ii) with 3B, (i) without the L2 cells over one epoch, "
        "and (i) in ATLAS's printed form with shared A, B** (`a2_eq7_fit.csv`; bootstrap over languages, and for (i) the "
        "wide interval: the widest of that, a jackknife over the six sizes (`a2_eq7_size_jackknife.csv`) and a cell-cluster "
        f"bootstrap ({N_BOOT_SLOW} draws, `a2_eq7_cell_bootstrap.csv`); the (ii) − (i) column's second interval is the wide "
        "one; the scale form pins logA = 0):", "",
        md_table(["param", "i", "i, wide"] + vcols[1:] + ["(ii) − (i)", "wide", "p (larger of languages, cells)", "(L2 ≤ 1 ep.) − (i)", "p"],
                 [[q, q7ci("i", q), q7ci("i", q, True)] + [q7ci(v, q) for v in vcols[1:]]
                  + ([_ci(dq("ii", q).iloc[0]), f"[{dq('ii', q).iloc[0].lo_wide:.3f}, {dq('ii', q).iloc[0].hi_wide:.3f}]",
                      fmt_p(max(dq("ii", q).iloc[0].p_two_sided, dq("ii", q).iloc[0].p_cell))] if len(dq("ii", q)) else ["", "", ""])
                  + ([_ci(dq("i (L2 <= 1 epoch)", q).iloc[0]), fmt_p(dq("i (L2 <= 1 epoch)", q).iloc[0].p_two_sided)]
                     if len(dq("i (L2 <= 1 epoch)", q)) else ["", ""])
                  for q in EQ7 + ["phi/alpha", "psi/beta"]]), "",
        "**Which form fits** (deep, in sample, log BPB; mean residual by size in % — positive = the fit under-predicts):", "",
        md_table(["version", "form", "params", "RMSE %", "AIC", "BIC", "Chinchilla AIC", "E at 0", "starts at min"]
                 + [f"resid {s}" for s in sizes],
                 [[v, f7d.loc[v, "form"], int(f7d.loc[v, "n_params"]), f"{f7d.loc[v, 'rmse_log_pct']:.2f}",
                   f"{f7d.loc[v, 'aic']:.0f}", f"{f7d.loc[v, 'bic']:.0f}", f"{f7c.loc[v, 'aic']:.0f}",
                   f"{int(f7d.loc[v, 'n_E_at_0'])} / {int(f7d.loc[v, 'n_languages'])}", f"{f7d.loc[v, 'share_starts_at_min']:.2f}"]
                  + [f"{f7d.loc[v, f'mean_resid_pct_{s}']:+.2f}" if pd.notna(f7d.loc[v, f"mean_resid_pct_{s}"]) else ""
                     for s in sizes] for v in vcols]), "",
        f"- Identifiability (preferred form): corr(φ̂, ψ̂) over the bootstrap draws = {corr:.2f}; within a language log N "
        f"and log D correlate at r = {within:.2f}; {100 * psi_i['share_draws_above_atlas']:.1f} % of the ψ draws lie above "
        f"ATLAS's −0.04; one alternative (grid) start improved {100 * grid_chk['estimate']:.0f} % of "
        f"{int(grid_chk['n_draws'])} checked draws over the warm start. Jackknife over sizes, (i): " + ", ".join(
            f"{q} {jk7[q].min():.3f} to {jk7[q].max():.3f}" for q in ("phi", "alpha", "psi", "beta")) + " across the six "
        "leave-one-size-out fits. Profile (LR < 3.84 set; 0.025 grid, 0.005 near the estimate; `a2_eq7_profile.csv`): " + "; ".join(
            f"{q} {s} (bounded inside the grid: {b})" for q, s, b in prof_rows) + ".", "",
        "**Iso-loss multipliers from K to rK languages** (`a2_iso_loss.csv`, (i), preferred form; ATLAS from φ/α and ψ/β "
        "implied by its r = 4 rule; the total-data and compute rows apply ATLAS's even-sampling rule D_tot = K·D_t to our "
        "exponents, not our mixture's budget):", "",
        md_table(["r", "quantity", "ours [languages]", "ours, wide", "ATLAS"],
                 [[int(r.r), r.quantity, f"{r.estimate:.2f} [{r.lo:.2f}, {r.hi:.2f}]", f"[{r.lo_wide:.2f}, {r.hi_wide:.2f}]",
                   f"{r.atlas:.2f}"] for r in iso[iso.version == "i"].itertuples()]), "",
        "**Held-out evaluation** (`a2_eq7_eval.csv`, `a2_reduced_form_eval.csv`; deep; RMSE of log BPB in %; differences "
        "with a test-sample bootstrap over languages, both fits held fixed):", "",
        md_table(["evaluation", "Eq. 7", "Chinchilla", "Eq. 7 − Chinchilla", "R² Eq. 7", "training-fit φ, ψ", "Eq. 7 shared A, B",
                  "shared − its Chinchilla", "reduced form", "reduced, K − no K", "R² reduced", "n"],
                 [[t, f"{pick(ev7, model='Eq7', evaluation=t)['rmse_log_bpb_pct']:.2f}",
                   f"{pick(ev7, model='Chinchilla (phi = psi = 0)', evaluation=t)['rmse_log_bpb_pct']:.2f}",
                   _ci(pick(ev7, model='Eq7 minus Chinchilla', evaluation=t), 'rmse_log_bpb_pct', 2),
                   f"{pick(ev7, model='Eq7', evaluation=t)['r2_log_bpb']:.4f}",
                   f"{pick(ev7, model='Eq7', evaluation=t)['train_phi']:.3f}, {pick(ev7, model='Eq7', evaluation=t)['train_psi']:.3f}",
                   f"{pick(ev7, model='Eq7 (shared A, B)', evaluation=t)['rmse_log_bpb_pct']:.2f}",
                   _ci(pick(ev7, model='Eq7 minus Chinchilla (shared A, B)', evaluation=t), 'rmse_log_bpb_pct', 2),
                   f"{rv(red_name[t])['rmse_log_bpb_pct']:.2f}",
                   _ci(pick(rev, population="deep", model="K_N_D minus no K", evaluation=red_name[t]), "rmse_log_bpb_pct", 3),
                   f"{rv(red_name[t])['r2_log_bpb']:.4f}", int(pick(ev7, model='Eq7', evaluation=t)['n_test'])]
                  for t in dict.fromkeys(ev7.evaluation)]), "",
        "**Reduced form** log BPB = c_lang + κ log K − a log N − b log D (deep, (i); `a2_reduced_form.csv`; language "
        "bootstrap, then size jackknife, then cell bootstrap): " + "; ".join(
            f"{r.term} {r.coef:.4f} [{r.lo:.4f}, {r.hi:.4f}], jackknife [{r.lo_size_jk:.4f}, {r.hi_size_jk:.4f}], cells "
            f"[{r.lo_cell:.4f}, {r.hi_cell:.4f}]"
            for r in red[(red.population == "deep") & (red.version == "i")].itertuples()) + ". (ii), with 3B: " + "; ".join(
            f"{r.term} {r.coef:.4f}, wide [{r.lo_wide:.4f}, {r.hi_wide:.4f}]"
            for r in red[(red.population == "deep") & (red.version == "ii")].itertuples()) + ".",
        "- φ along the β ridge (deep, (i), β pinned, the rest refitted; `a2_eq7_profile.csv`): " + "; ".join(
            f"β {r.value:.2f} → φ {r.refit_phi:.3f} (LR {r.lr:.1f})"
            for r in prof[(prof.param == "beta") & prof.value.round(4).isin([0.08, 0.12, 0.14, 0.16, 0.2])].itertuples())
        + f"; the free fit has β {pick(qd, version='i', param='beta')['estimate']:.3f}.",
        f"- Repetition: {len(rep)} deep L2 cells exceed one epoch (" + ", ".join(
            f"{r.model.replace('lm-', '').replace('-seed1904', '').replace('-deep', '')} {r.epochs:.2f}" for r in rep.itertuples())
        + "); the `i (L2 <= 1 epoch)` column drops them.",
        f"- Per-language Eq. 7 ({len(pl)} languages trained at three or more L, {N_BOOT_LANG} draws each over cells): φ median "
        f"{pl.phi.median():.3f} (IQR {pl.phi.quantile(.25):.3f} to {pl.phi.quantile(.75):.3f}), bootstrap interval excludes 0 in "
        f"{int(((pl.phi_lo > 0) | (pl.phi_hi < 0)).sum())}; ψ median {pl.psi.median():.3f}, interval excludes 0 in "
        f"{int(((pl.psi_lo > 0) | (pl.psi_hi < 0)).sum())}. Profile-LR test of 0 per language (approximate), Holm over "
        f"{len(pl)}: φ nominal p < 0.05 in {int((pl.phi_p_lr < .05).sum())}, after Holm {int((pl.phi_p_holm < .05).sum())} "
        f"({int(((pl.phi_p_holm < .05) & (pl.phi > 0)).sum())} positive); ψ nominal {int((pl.psi_p_lr < .05).sum())}, after "
        f"Holm {int((pl.psi_p_holm < .05).sum())} ({int(((pl.psi_p_holm < .05) & (pl.psi < 0)).sum())} negative). E at 0 in "
        f"{int(pl.E_at_0.sum())} of {len(pl)}; an exponent on a bound in {int(pl.at_bound.sum())} point fits; "
        f"{int((~pl.converged.astype(bool)).sum())} point fits not converged.",
        f"- ATLAS's pair jointly (deep, (i)): bootstrap Mahalanobis² of (φ, ψ) = (0.11, −0.04) from our estimate, with the "
        f"cell-bootstrap covariance (the widest; the one the synthesis reads) "
        f"{pick(qd, version='i', param='Mahalanobis^2 of ATLAS (phi, psi) over cell draws')['estimate']:.1f} (corr(φ̂, ψ̂) "
        f"{pick(qd, version='i', param='corr(phi, psi) over cell draws')['estimate']:.2f}), with the language-bootstrap "
        f"covariance {pick(qd, version='i', param='Mahalanobis^2 of ATLAS (phi, psi) over draws')['estimate']:.0f}; of "
        f"(φ/α, ψ/β) = ({ATLAS_PHI_ALPHA:.3f}, {ATLAS_PSI_BETA:.3f}) "
        f"{pick(qd, version='i', param='Mahalanobis^2 of ATLAS (phi/alpha, psi/beta) over cell draws')['estimate']:.1f} (cells), "
        f"{pick(qd, version='i', param='Mahalanobis^2 of ATLAS (phi/alpha, psi/beta) over draws')['estimate']:.1f} (languages); "
        f"profile LR with φ and ψ both pinned at ATLAS's values {pick(prof, param='phi, psi = ATLAS')['lr']:.1f} (refitted β "
        f"{pick(prof, param='phi, psi = ATLAS')['refit_beta']:.3f}; residuals correlate within a language, so it overstates "
        "the distance); 95 % cut for two parameters 5.99.",
        f"- Convergence (least_squares success at the best start): point fits " + ", ".join(
            f"{v} {'yes' if f7d.loc[v, 'converged'] else 'NO'}" for v in vcols) + "; deep draws not converged " + ", ".join(
            f"{v} {100 * pick(qd, version=v, param='phi')['share_draws_not_converged']:.1f} %" for v in vcols)
        + f"; draws with a failed start (exact trust-region SVD error, skipped) " + ", ".join(
            f"{v} {int(pick(qd, version=v, param='phi')['draws_with_failed_starts'])}" for v in vcols) + "."]), GEN)

    en3, l8, l8p, d3 = rd("a3_english_exponent_vs_L1"), rd("a3_non_english_exponent_vs_L8"), \
        rd("a3_non_english_exponent_vs_L8_per_language"), rd("a3_exponents_3b_diff")
    s3, t3, x3 = rd("a3_exponents_summary"), rd("a3_exponents"), rd("a3_exponents_3b_extrapolation")
    td = t3[(t3.ladder == "deep") & (t3.version == "i")]
    replace_block(readme, "atlas-a3", "\n".join([
        f"- Offset fits E + A·N^−γ: E at its lower bound 0 in {int(t3.E_at_lower_bound.sum())} of {len(t3)} series "
        f"(every language × L × build × ladder, versions (i) and (ii); {len(td)} are deep (i)); by ladder " + ", ".join(
            f"{lad} {int(g.E_at_lower_bound.sum())} of {len(g)}" for lad, g in t3.groupby("ladder")) + f"; γ on its bound in "
        f"{int(t3.gamma_at_bound.sum())}. So every exponent below is the local log-log slope.",
        "- English, scheme A (i): " + ", ".join(f"L{int(r.L)} {r.en_loglog_slope:.4f}" for r in
                                                 s3[(s3.data == 'A') & (s3.version == 'i')].itertuples()) + ".",
        "- English exponent at L minus L1 (paired bootstrap over six sizes, approximate; seed-noise SD of a difference "
        f"{en3.seed_sd_slope_diff.iloc[0]:.4f}): " + "; ".join(
            f"{'L' if str(r.L).isdigit() else ''}{r.L} {r.diff_L_minus_L1:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]"
            for r in en3.itertuples()) + f"; jackknife over sizes for the mean: [{en3.jk_lo.iloc[-1]:+.4f}, {en3.jk_hi.iloc[-1]:+.4f}].",
        "- Median non-English exponent, scheme A (i): " + ", ".join(
            f"L{int(r.L)} {r.non_en_median_loglog_slope:.3f} [{r.non_en_median_loglog_slope_lo:.3f}, {r.non_en_median_loglog_slope_hi:.3f}]"
            for r in s3[(s3.data == 'A') & (s3.version == 'i')].dropna(subset=['non_en_median_loglog_slope_lo']).itertuples()) + ".",
        "- Same L8 languages, exponent at L minus L8 (median; bootstrap over languages plus the two runs' seed noise in "
        "every draw, descriptive at n = 7; the seed-noise SD of the median is the yardstick, since every difference comes "
        "from the same two runs per size): " + "; ".join(
            f"L{r.L} {r.paired_non_en_median_diff_L_minus_L8:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}] (n = {r.n_languages}, "
            f"{r.n_same_sign} of one sign, p {fmt_p(r.p_two_sided)}, {r.median_over_seed_sd:.1f} seed SDs of the median "
            f"{r.seed_sd_median:.4f})" for r in l8.itertuples())
        + f". Per language, Holm over {len(l8p)} tests: {int((l8p.p_holm < .05).sum())} "
        f"significant ({int(((l8p.p_holm < .05) & (l8p.diff_L_minus_L8 > 0)).sum())} steeper, "
        f"{int(((l8p.p_holm < .05) & (l8p.diff_L_minus_L8 < 0)).sum())} shallower).",
        "- (ii) − (i), English (paired bootstrap: the 90M-1.7B sizes resampled, the 3B point always kept with a seed-noise "
        "draw): " + "; ".join(
            f"{r.data}-L{r.L} {r.diff_ii_minus_i:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]" for r in d3[d3.who == 'English'].itertuples())
        + ". Median non-English (bootstrap over languages plus the 3B run's seed noise; the interval is descriptive below "
        "ten languages): " + "; ".join(f"{r.data}-L{r.L} {r.diff_ii_minus_i:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}] (n = {int(r.n)}, "
                                       f"{r.interval}, p {fmt_p(r.p_two_sided)})"
                                       for r in d3[d3.who != 'English'].itertuples()) + ".",
        "- 3B extrapolation of the (i) log-log fits (`a3_exponents_3b_extrapolation.csv`; positive = over-predicts BPB): "
        "English " + ", ".join(f"{r.data}-L{r.L} {r.rel_err_pct:+.2f} %" for r in x3[x3.task == EN].itertuples())
        + "; non-English, median (range) per series: " + ", ".join(
            f"{k[0]}-L{k[1]} {g.rel_err_pct.median():+.2f} % ({g.rel_err_pct.min():+.2f} to {g.rel_err_pct.max():+.2f})"
            for k, g in x3[x3.task != EN].groupby(["data", "L"])) + "."]), GEN)

    a4, pt, t4 = rd("a4_transfer_fit"), rd("a4_per_target_tests"), rd("a4_transfer")
    rows = []
    for r in a4[a4.version.isin(["i", "ii", "ii-i"])].itertuples():
        rows.append([r.contrast, r.version, r.spec, r.estimator, r.term[2:], f"{r.coef_pct_per_unit_share:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]",
                     fmt_p(r.p_two_sided), f"[{r.lo_script_jk:+.1f}, {r.hi_script_jk:+.1f}]", fmt_p(r.p_script_jk),
                     f"{r.loso_min:+.1f} to {r.loso_max:+.1f} ({r.loso_most_influential} out: {r.coef_without_it:+.1f})",
                     "" if pd.isna(r.n_targets) else int(r.n_targets)])
    ext = t4.loc[[t4.dlog_pct.idxmin(), t4.dlog_pct.idxmax()]]
    sc = t4[(t4.contrast == "L vs L1 (A)") & (t4.x_script != 0)].groupby("script")["iso2"].nunique()
    replace_block(readme, "atlas-a4", "\n".join([
        "Rows per contrast (`a4_transfer.csv`): " + ", ".join(
            f"{c} {len(g)} ({g.iso2.nunique()} target languages in {g.task.nunique()} FineWeb-2 subsets, {g.pair.nunique()} "
            f"pairs, {int(g.with_3b.sum())} at 3B)" for c, g in t4.groupby("contrast", sort=False)) + ". y ranges from "
        + " to ".join(f"{r.dlog_pct:+.1f} ({r.task[4:]}, {r.size} {r.data}-L{r.L} vs {r.baseline}; BPB ×{np.exp(r.dlog_pct / 100):.2f})"
                      for r in ext.itertuples()) + ". Against L1 the script share varies only in " + ", ".join(
            f"{k} ({v})" for k, v in sc.items()) + " (target languages per script).", "",
        md_table(["contrast", "version", "spec", "estimator", "term", "% per unit share [95 %, languages]", "p",
                  "script jackknife [95 %]", "p (script jk)", "leave one script out", "target languages"], rows), "",
        f"- Script-cluster percentile bootstrap (`lo_script`/`hi_script` in the CSV, not used for verdicts): "
        f"{int(a4[a4.spec == 'script'].n_draws_degenerate.max())} of {N_BOOT} draws per contrast at most held no non-Latin "
        "script whose share varies and are dropped; the remaining draws still give intervals hundreds of percent wide, "
        "because one or two varying scripts carry the slope.",
        f"- Per target (vs L1, (i), averaged over sizes to one row per L; {len(pt)} targets whose same-script share takes "
        f"three or more values, {int(pt.n_L.min())}-{int(pt.n_L.max())} L values each): {int((pt.p_holm < .05).sum())} "
        f"significant after Holm ({int(((pt.p_holm < .05) & (pt.slope < 0)).sum())} negative = transfer, "
        f"{int(((pt.p_holm < .05) & (pt.slope > 0)).sum())} positive); {int((pt.slope < 0).sum())} of {len(pt)} slopes "
        "are negative."]), GEN)

    d3all = []
    for r in a1[(a1.version == "ii-i") & (a1.population == "deep") & (a1.param != "E")].itertuples():
        d3all.append(["A1 fit (deep)", r.param, f"{r.estimate:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]", r.p_two_sided])
    for r in tr[tr.version == "ii-i"].itertuples():
        d3all.append([f"A1 penalty trend vs L{r.baseline_L}", f"{r.data}-L{r.L}" if str(r.L).isdigit() else f"{r.data}, mean over L",
                      f"{r.slope_per_decade:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]", r.p_two_sided])
    for r in qd[qd.version == "(ii) - (i)"].itertuples():
        d3all.append(["A2 Eq. 7", r.param, f"{r.estimate:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]", max(r.p_two_sided, r.p_cell),
                      f"[{r.lo_wide:+.4f}, {r.hi_wide:+.4f}]", np.sign(r.lo_wide) == np.sign(r.hi_wide)])
    for r in red[(red.population == "deep") & (red.version == "(ii) - (i)")].itertuples():
        d3all.append(["A2 reduced form", r.term, f"{r.coef:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]", max(r.p_two_sided, r.p_cell),
                      f"[{r.lo_wide:+.4f}, {r.hi_wide:+.4f}]", np.sign(r.lo_wide) == np.sign(r.hi_wide)])
    for r in d3.itertuples():
        d3all.append([f"A3 exponent ({r.who})", f"{r.data}-L{r.L}", f"{r.diff_ii_minus_i:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]",
                      r.p_two_sided])
    p3 = rd("populations_summary")
    for r in p3[(p3.analysis == "A3") & (p3.population == "deep") & (p3.version == "ii-i")].itertuples():
        d3all.append(["A3 population (deep)", r.estimate, f"{r.value:+.5f} [{r.lo:+.5f}, {r.hi:+.5f}]", r.p_two_sided])
    for r in a4[a4.version == "ii-i"].itertuples():      # A4: both of the verdicts' intervals, p the larger of the two
        d3all.append([f"A4 {r.contrast}", f"{r.spec} · {r.estimator} · {r.term[2:]}",
                      f"{r.coef_pct_per_unit_share:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]", max(r.p_two_sided, r.p_script_jk),
                      f"[{r.lo_script_jk:+.2f}, {r.hi_script_jk:+.2f}]",
                      np.sign(r.lo_script_jk) == np.sign(r.hi_script_jk) and np.sign(r.lo) == np.sign(r.hi)])
    d3all = [r + [""] * (6 - len(r)) for r in d3all]
    d3t = pd.DataFrame(d3all, columns=["estimate", "term", "diff", "p", "jk", "jk_excludes_0"]).fillna({"jk": ""})
    # Holm within each analysis family (the rows of one estimate label), on p floored at 1 / N_BOOT
    d3t["p_holm"] = d3t.groupby("estimate")["p"].transform(lambda v: holm(v.clip(lower=1 / N_BOOT)))
    a2r, a4r = d3t["estimate"].str.startswith("A2"), d3t["estimate"].str.startswith("A4")
    bind = (d3t.p_holm < .05) & (~(a2r | a4r) | d3t.jk_excludes_0.eq(True))
    replace_block(readme, "atlas-3b", "\n".join([
        "Every (ii) − (i) difference. The interval in the third column is a bootstrap with the 3B runs' seed noise in "
        "every draw: A1-A3 a paired bootstrap, A2 and A4 the cluster bootstrap over languages. The last column holds the "
        "second interval the verdicts read, which carries no 3B seed noise as a separate draw: for A2 the widest of the "
        "language bootstrap, a jackknife over the six 90M-1.7B sizes and a cell-cluster bootstrap (that one does add the "
        "3B seed noise); for A4 the jackknife over the scripts whose share varies. The p of an A2 row is the larger of the "
        "language- and cell-bootstrap p, of an A4 row the larger of the language-bootstrap and script-jackknife p. "
        f"{int((d3t.p < .05).sum())} of {len(d3t)} have a nominal p < 0.05 and {int((d3t.p_holm < .05).sum())} survive Holm "
        "within each estimate family (the rows sharing a label in the first column). Counting an A2 or A4 row only when its "
        f"second interval (and, for A4, the language interval) also excludes 0 leaves {int((bind & a2r).sum())} A2 rows, "
        f"{int((bind & a4r).sum())} A4 rows and {int(bind.sum())} row(s) in all "
        f"({', '.join(f'{r.estimate} {r.term}' for r in d3t[bind].itertuples()) or 'none'}). "
        "The robustness populations' (ii) − (i) rows are in the population table below.", "",
        md_table(["estimate", "term", "(ii) − (i) [95 %]", "p", "p Holm (family)",
                  "second interval (A2 wide; A4 script jackknife)"],
                 [[r.estimate, r.term, r.diff, fmt_p(r.p), f"{r.p_holm:.3f}", r.jk] for r in d3t.itertuples()])]), GEN)

    summ = rd("populations_summary")
    rows = [[r.analysis, r.estimate, r.population, r.version,
             f"{r.value:.4f}" + ("" if pd.isna(r.lo) else f" [{r.lo:.4f}, {r.hi:.4f}]"), r.bootstrap_unit,
             "" if pd.isna(r.lo_wide) else f"[{r.lo_wide:.4f}, {r.hi_wide:.4f}]", r.same_conclusion_as_deep]
            for r in summ.itertuples()]
    a2d = summ[summ.analysis.str.startswith("A2") & summ.lo_wide.notna() & (summ.population == "deep")]
    lost = a2d[(a2d.excludes_0 != 0) & (a2d.excludes_0_wide == 0)]
    held = summ.bootstrap_unit.eq("test languages (fits fixed)")
    arch = ~summ.population.isin(["deep", "deep (A+AT3+B)"])       # the other-ladder populations, compared with deep
    diff = ~summ.same_conclusion_as_deep.astype(bool)
    changed, moved_held = summ[diff & ~held & arch], summ[diff & held & arch]
    build = summ[(summ.population == "deep (A+AT3+B)") & ~held]
    descr = summ.bootstrap_unit.str.contains("descriptive", na=False)
    replace_block(readme, "atlas-populations", "\n".join([
        f"{len(changed)} of {int((~held & arch).sum())} rows of the five other-ladder populations with a fit-level interval "
        "change the conclusion of the deep row (whether the interval excludes 0, and on which side)" + (": " + "; ".join(
            f"{r.analysis} {r.estimate} in {r.population} ({r.version})" for r in changed.itertuples()) if len(changed) else "")
        + f"; {int(changed.index.isin(summ[descr].index).sum())} of them are descriptive English A3 rows (five series "
        f"per ladder). The deep rows are the reference and are not counted. The data-build check deep (A+AT3+B), A1 only: "
        f"{int((~build.same_conclusion_as_deep.astype(bool)).sum())} of {len(build)} rows change the conclusion"
        + f". Not counted: the {int((held & arch).sum())} held-out RMSE differences, whose intervals resample test languages with both "
        f"fits held fixed (no fit uncertainty, one realisation of the held-out rung); {len(moved_held)} of them move across 0 "
        "relative to deep" + (f", the nearer end at most {np.minimum(moved_held.lo.abs(), moved_held.hi.abs()).max():.3f} pp "
                              "from 0" if len(moved_held) else "") + ".", "",
        "The A2 rows compare every population on the language bootstrap, the one interval they all have (narrow; Eq. 7 has "
        "no size jackknife or cell bootstrap off deep, the reduced form has both in every population and shows its wide "
        "interval), so the conclusion column cannot change a verdict that reads the wide interval. On "
        f"deep, {len(lost)} of {int((a2d.excludes_0 != 0).sum())} A2 rows whose language interval excludes 0 include it on "
        "the wide interval (last column but one)" + (": " + "; ".join(f"{r.analysis} {r.estimate} ({r.version})"
                                                                     for r in lost.itertuples()) if len(lost) else "") + ".", "",
        md_table(["analysis", "estimate", "population", "version", "value [95 %]", "bootstrap unit", "wide [95 %] (A2)",
                  "same conclusion as deep"], rows)]), GEN)

    syn = rd("a5_synthesis")
    replace_block(readme, "atlas-synthesis", md_table(
        ["ATLAS claim", "ATLAS", "our test", "ours [95 %] (range in parentheses)", "verdict", "caveat"],
        [[r.atlas_claim, "" if pd.isna(r.atlas) else r.atlas, "" if pd.isna(r.our_test) else r.our_test,
          "" if pd.isna(r.estimate) else (f"{r.estimate:.4g} ({r.lo:.4g} to {r.hi:.4g})" if "not an interval" in str(r.our_test)
                                          else f"{r.estimate:.4g} [{r.lo:.4g}, {r.hi:.4g}]"), r.verdict, r.caveat]
         for r in syn.itertuples()]), GEN)


# --------------------------------------------------------------------------- main

def main(pool: str, out_dir: Path, cache: Path | None, readme: bool) -> None:
    t0 = time.time()
    rng = np.random.default_rng(RNG)
    out_dir.mkdir(parents=True, exist_ok=True)
    fin = load_finals(pool, cache)
    n_cells, n_3b = fin["model"].nunique(), fin[fin["with_3b"]]["model"].nunique()
    print(f"loaded {n_cells} cells ({n_3b} at 3B) in {time.time() - t0:.0f}s")
    print("!!! RULE 10: fits are also run on 90M-3B (`version = ii`, `with_3b`), the 3B cells loaded with "
          "above_reference=True (user decision 2026-12-07); version i (90M-1.7B) is primary.")
    print("!!! RULE 2: A4 reads untrained languages (the transfer question); every other table is trained languages only.")
    meta = language_meta(fin["task"].unique())
    tic = lambda what: print(f"{what} done ({time.time() - t0:.0f}s)")  # noqa: E731

    est, val = estimated_tokens()
    shares = all_shares(fin, est)
    shares.to_csv(out_dir / "token_shares.csv", index=False)
    fig_share_validation(val, out_dir)
    print(f"token shares: the A-L50 weights ARE rq02's share_L50 (an input, so no check; remainder-filled: "
          f"{', '.join(val[val.from_remainder].language)}). Unvalidated off the cluster: the T = 3 shares, the "
          f"remainder-filled language and the scheme-B lists (the plan files, source = 'plan', are the check). "
          f"Bytes approximation against the weights: median |rel err| "
          f"{val['rel_err_bytes'].abs().median():.1%}, max {val['rel_err_bytes'].abs().max():.1%}; "
          f"sources: {shares.drop_duplicates(['L', 'data'])['source'].value_counts().to_dict()}")

    noise = seed_noise(fin, shares)
    noise.to_csv(out_dir / "seed_noise_bpb.csv", index=False)
    sd_by_size, sd_pool, yard = en_seed_sd(noise)
    yard.to_csv(out_dir / "seed_noise_yardstick.csv", index=False)
    sd_log_en = float(np.sqrt((noise[noise["task"] == EN]["sd_log"] ** 2).mean()))
    run_sd = run_level_noise(fin, shares)
    run_sd.to_csv(out_dir / "seed_noise_run_level.csv", index=False)
    rn = tuple(run_sd.iloc[-1][["sd_run", "sd_idio"]].astype(float))      # the pooled row
    print(f"run-level seed noise (log BPB): common {rn[0]:.4f}, per language {rn[1]:.4f}; English {sd_log_en:.4f}")
    g = fin[fin["seed"] == GRID_SEED].drop_duplicates("model")
    pd.DataFrame([{"ladder": lad, "sizes": " ".join(size_order(x["size"].unique())),
                   "n_non_emb_M": " ".join(f"{x[x['size'] == s]['N'].iloc[0] / 1e6:.1f}" for s in size_order(x["size"].unique())),
                   "L": " ".join(map(str, sorted(x["L"].unique()))), "builds": " ".join(sorted(x["data"].unique())),
                   "n_cells": len(x)} for lad, x in g.groupby("ladder")]).to_csv(out_dir / "populations_coverage.csv", index=False)
    print(f"English BPB seed SD by size {sd_by_size}, pooled {sd_pool:.4f}")

    d, trend = a1_model_free(fin, sd_by_size, sd_pool, rng)
    trend.to_csv(out_dir / "a1_english_penalty_trend.csv", index=False)
    a1 = {pop: a1_fit(fin, rng, sd_log_en, pop) for pop in POPULATIONS}
    a1["deep (A+AT3+B)"] = a1_fit(fin, rng, sd_log_en, "deep", ("A", "AT3", "B"))
    pd.concat([a1[p][1] for p in a1]).to_csv(out_dir / "a1_english_fit.csv", index=False)
    a1ci = pd.concat([a1[p][2] for p in a1])
    a1ci.to_csv(out_dir / "a1_english_fit_ci.csv", index=False)
    e, fits, _, ex = a1["deep"]
    ex.to_csv(out_dir / "a1_english_fit_3b_extrapolation.csv", index=False)
    fig_a1(d, sd_by_size, sd_pool, fits, ex, e, out_dir)
    tic("A1")

    t3 = a3_exponents(fin, meta)
    t3.to_csv(out_dir / "a3_exponents.csv", index=False)
    a3_english_vs_L1(fin, rng, sd_log_en).to_csv(out_dir / "a3_english_exponent_vs_L1.csv", index=False)
    med8, per8 = a3_vs_L8(fin, t3, rng, *rn)
    med8.to_csv(out_dir / "a3_non_english_exponent_vs_L8.csv", index=False)
    per8.to_csv(out_dir / "a3_non_english_exponent_vs_L8_per_language.csv", index=False)
    a3_3b_diff(fin, t3, rng, sd_log_en, *rn).to_csv(out_dir / "a3_exponents_3b_diff.csv", index=False)
    a3_3b_extrapolation(fin, shares).to_csv(out_dir / "a3_exponents_3b_extrapolation.csv", index=False)
    fig_a3(a3_summary(t3, rng), per8, out_dir)
    x_deep = np.log(np.sort(fin[fin["ladder"] == "deep"].drop_duplicates("size")["N"].to_numpy()) / 1e9)
    a3p = pd.concat([a3_population(t3, rng, pop, x_deep, sd_log_en, *rn) for pop in POPULATIONS])
    tic("A3")

    t4 = a4_rows(fin, meta, shares)
    t4.to_csv(out_dir / "a4_transfer.csv", index=False)
    c4 = a4_fit(t4, rng, rn)
    a4_per_target(t4).to_csv(out_dir / "a4_per_target_tests.csv", index=False)
    fig_a4(t4, c4, out_dir)
    tic("A4")

    d2 = a2_frame(fin, shares)
    a2_collinearity(d2).to_csv(out_dir / "a2_design_collinearity.csv", index=False)
    d2[(d2["epochs"] > 1) & (d2["ladder"] == "deep")].drop_duplicates("model")[["model", "size", "data", "D", "epochs"]].to_csv(
        out_dir / "a2_repetition.csv", index=False)      # deep: the population of the repetition sensitivity
    red = [a2_reduced(d2, rng, rn, pop) for pop in POPULATIONS]
    pd.concat([r[0] for r in red]).to_csv(out_dir / "a2_reduced_form.csv", index=False)
    pd.concat([r[1] for r in red]).to_csv(out_dir / "a2_reduced_form_eval.csv", index=False)
    tic("A2 reduced form")
    q7 = {pop: eq7_population(d2, rng, pop, N_BOOT if pop == "deep" else N_BOOT_SLOW, rn,
                              N_BOOT_SLOW if pop == "deep" else 0) for pop in POPULATIONS}
    f7 = pd.concat([q7[p][0] for p in POPULATIONS])
    f7.to_csv(out_dir / "a2_eq7_fits.csv", index=False)
    pd.concat([q7[p][1] for p in POPULATIONS]).to_csv(out_dir / "a2_eq7_bootstrap.csv", index=False)
    q7["deep"][2].to_csv(out_dir / "a2_eq7_size_jackknife.csv", index=False)
    q7["deep"][3].to_csv(out_dir / "a2_eq7_cell_bootstrap.csv", index=False)
    ci7 = pd.concat([eq7_intervals(f7, q7[p][1], q7[p][2], p, q7[p][3]) for p in POPULATIONS])
    tic("A2 Eq. 7 fits")
    prof = eq7_profile(d2)
    prof.to_csv(out_dir / "a2_eq7_profile.csv", index=False)
    ev7 = pd.concat([eq7_eval(d2, rng, pop, (True, False) if pop == "deep" else (True,)) for pop in POPULATIONS])
    ev7.to_csv(out_dir / "a2_eq7_eval.csv", index=False)
    iso_loss(q7["deep"][1], f7[f7["population"] == "deep"], q7["deep"][2], q7["deep"][3]).to_csv(out_dir / "a2_iso_loss.csv", index=False)
    eq7_per_language(d2, rng).to_csv(out_dir / "a2_eq7_per_language.csv", index=False)
    fig_a2(ci7, q7["deep"][1], prof, ev7[ev7["population"] == "deep"], pd.concat([r[1] for r in red]), out_dir)
    tic("A2 Eq. 7 profile, evaluation, per language")

    # population x estimate (addendum 3)
    rows = []
    vname = {"i": "i", "ii": "ii", "ii-i": "ii-i", "(ii) - (i)": "ii-i"}
    for r in a1ci[a1ci["param"].isin(["phi", "alpha"]) & a1ci["version"].isin(vname)].itertuples():
        rows.append(("A1", r.param, r.population, vname[r.version], r.estimate, r.lo, r.hi, r.p_two_sided))
    for r in ci7[ci7["param"].isin(["phi", "psi", "alpha", "beta"]) & ci7["version"].isin(vname)].itertuples():
        rows.append(("A2 Eq7", r.param, r.population, vname[r.version], r.estimate, r.lo, r.hi, r.p_two_sided,
                     r.lo_wide, r.hi_wide))
    for r in ev7[ev7["form"] == FORM[True]].itertuples():
        if r.evaluation == "R2 in-sample":
            continue
        if r.model == "Eq7":
            rows.append(("A2 Eq7", f"{r.evaluation}: held-out R2", r.population, "i", r.r2_log_bpb, np.nan, np.nan, np.nan))
        elif r.model == "Eq7 minus Chinchilla":
            rows.append(("A2 Eq7", f"{r.evaluation}: RMSE Eq. 7 minus Chinchilla (pp)", r.population, "i",
                         r.rmse_log_bpb_pct, r.lo, r.hi, np.nan))
    rf = pd.concat([r[0] for r in red])
    for r in rf[rf["version"].isin(vname)].itertuples():
        rows.append(("A2 reduced", r.term, r.population, vname[r.version], r.coef, r.lo, r.hi, r.p_two_sided,
                     r.lo_wide, r.hi_wide))
    rfe = pd.concat([r[1] for r in red])
    for r in rfe[rfe["model"] == "K_N_D minus no K"].itertuples():
        if r.evaluation != "R2 in-sample":
            rows.append(("A2 reduced", f"{r.evaluation}: RMSE with K minus without (pp)", r.population, "i",
                         r.rmse_log_bpb_pct, r.lo, r.hi, np.nan))
    for r in a3p.itertuples():
        rows.append(("A3", f"{r.who} exponent per doubling of L", r.population, r.version, r.estimate, r.lo, r.hi, r.p_two_sided))
    # lo/hi: the like-for-like interval every population has (A2: the language bootstrap, narrow); lo_wide/hi_wide:
    # the wide interval the A2 verdicts read (Eq. 7: deep only; the reduced form: every population)
    summ = pd.DataFrame(rows, columns=["analysis", "estimate", "population", "version", "value", "lo", "hi", "p_two_sided",
                                       "lo_wide", "hi_wide"])
    sgn = lambda lo, hi: int(np.sign(lo)) if np.isfinite(lo) and np.sign(lo) == np.sign(hi) else 0  # noqa: E731
    summ["excludes_0"] = [sgn(r.lo, r.hi) for r in summ.itertuples()]
    summ["excludes_0_wide"] = [sgn(r.lo_wide, r.hi_wide) if np.isfinite(r.lo_wide) else np.nan for r in summ.itertuples()]
    ref = summ[summ["population"] == "deep"].set_index(["analysis", "estimate", "version"])["excludes_0"]
    summ["same_conclusion_as_deep"] = [ref.get((r.analysis, r.estimate, r.version), ref.get((r.analysis, r.estimate, "i")))
                                       == r.excludes_0 for r in summ.itertuples()]
    summ["ladders"] = summ["population"].map(lambda p: " ".join(POPULATIONS[p.split(" (")[0]]))
    summ["n_boot"] = np.where(summ["analysis"].eq("A2 Eq7") & summ["population"].ne("deep"), N_BOOT_SLOW, N_BOOT)
    summ.loc[summ["lo"].isna(), "n_boot"] = 0
    summ["bootstrap_unit"] = summ["analysis"].map({"A1": "cells", "A2 Eq7": "languages (narrow)", "A2 reduced": "languages (narrow)"})
    summ.loc[summ["analysis"] == "A3", "bootstrap_unit"] = np.where(
        summ.loc[summ["analysis"] == "A3", "estimate"].str.startswith("English"), "series + seed noise (descriptive)",
        "languages + seed noise")
    summ.loc[summ["estimate"].str.contains("RMSE"), "bootstrap_unit"] = "test languages (fits fixed)"
    summ.loc[summ["lo"].isna(), "bootstrap_unit"] = "point estimate"
    fig_populations(summ, out_dir)

    synthesis(out_dir).to_csv(out_dir / "a5_synthesis.csv", index=False)
    if readme and pool == CANONICAL:      # the canonical run only: a scratch --out-dir leaves the README alone
        generate_readme(out_dir, n_cells, n_3b)
    tic("all")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool", default=CANONICAL)
    p.add_argument("--out-dir", type=Path, default=None, help="default: pretraining/<pool>/ next to this script")
    p.add_argument("--cache", type=Path, default=None,
                   help="pickle of the BPB finals: read if it exists, written otherwise (iteration only)")
    a = p.parse_args()
    main(a.pool, a.out_dir or HERE / load_pools()[a.pool].get("stage", "pretraining") / a.pool, a.cache, a.out_dir is None)
