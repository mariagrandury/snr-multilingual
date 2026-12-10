"""Which languages help which, and which hurt? Score effects of the language mix on the ladder.

The rest of rq06 reads RANKINGS (decision accuracy) across languages. This script reads the
SCORES themselves: how a language's accuracy and BPB move when the mixture adds languages, or
swaps one partner language for another, at a fixed size. Every effect is a difference between
two cells of the same size, architecture and seed (1904), so it is a replicate per size; a
size is an independently trained pair of models.

Scores, oriented so that positive is better: accuracy in points (x100) on accuracy-scored
parent tasks of `auto` benchmarks, gated at the size (rule 1: a (task, size) the gate rejects
is dropped from both sides); per-language BPB as -100 ln BPB, so a difference is the % BPB
gain (no chance level, never gated). The bBPB twins are left out (they repeat the items).

1. Adding languages (scheme A, T = 1, deep and shallow): the steps L1->2->8->15->30->50 and
   each language's cumulative change from its first L (its tier; English: L2, where its share
   is fixed, L1->L2 halving its data is a step of its own) to L50, on the languages
   both cells train (rule 2 holds here). The token-share confound: a language's share falls
   as L grows, so the step is split into the part its own share predicts and the rest. The
   own-share elasticity is read from A vs AT3 at L15/30/50 (same languages and partners,
   only the shares move; slope of the effect on ln(share ratio), across languages).
   English keeps 50 % at every L >= 2, so its L2->50 change is the count effect at fixed data.
2+3. Partner swaps (rq06's rule-2 exception: untrained targets): the cells that differ only in
   their non-English list at one L: L2 ES vs A (Spanish vs Russian), ZH vs A, ES vs ZH, and
   scheme B vs A at L8/15/30. A target language is related to a side when a language only
   that side trains shares its subfamily (`configs/languages.json` `family`), else its
   top-level family, else its script. The effect is oriented toward the related side and
   taken relative to the swap's unrelated targets (which absorbs a generic difference between
   the two cells, e.g. ES repeating Spanish 3.5x at 1.7B, RULES.md). Targets trained by one
   side only are the inclusion effect and are left out; targets trained by both (B vs A
   only) are a separate population, adjusted for their own share change.
4. Per benchmark, and a ranked list of single (benchmark, language, contrast) examples.
5. Small vs large: does the sign at 90M-1B match the sign at 1.7B?

A language's value at a size is the MEDIAN over its tasks (a few tiny benchmarks, CulturalBench
countries with a handful of items, move by tens of points between two cells and would carry a mean).
Resampling units (all intervals 95 %): a single (benchmark, language, contrast) or a single
language: t interval over the sizes (each size an independent pair of runs); a mean over
languages (a group, the count-vs-share regression): percentile bootstrap over languages (targets),
N_BOOT draws; the A vs AT3 elasticity: bootstrap over its (language, L) rows; sign agreement:
bootstrap over benchmark families (twins and per-language tasks of one benchmark resample
together, `grids.base`). Seed noise, the yardstick: the SD over the
replicate seeds (deep A L1/L2/L50 at 175M/600M, L1/L2/L30 and B L30 at 1B), pooled as an RMS
per benchmark family (accuracy) or per language (BPB); a mean over n sizes is "beyond seed noise" when it clears
2 sqrt(2) sigma / sqrt(n).

Inputs: the finals of `predictivity_seeds` WITH untrained languages (`--finals`, built by the
driver), the gate mask of `predictivity`, and the token shares rq15 reconstructs
(`rq15_atlas_comparison/.../token_shares.csv`; off the cluster the plan files are not
reachable). Outputs (`pretraining/predictivity_seeds/review3/`):

    review3_add_languages.csv                one row per (metric, ladder, step, language, size, task)
    review3_add_languages_by_language.csv/.png   cumulative entry->L50 change per language (+ share-adjusted)
    review3_add_languages_by_step.csv        per step: mean over languages, observed and share-adjusted
    review3_add_languages_by_group.csv       entry->L50 by tier, script and family (bootstrap over languages)
    review3_own_share_elasticity.csv         A vs AT3: the effect per unit ln(share ratio)
    review3_partner_effects.csv/.png (+ _paper)  oriented, baseline-adjusted effect by relation and swap
    review3_partner_by_target.csv            per (swap, target language): effect over sizes
    review3_by_benchmark.csv                 per benchmark family: entry->L50 change, and the same-subfamily
                                             partner effect on untrained targets
    review3_examples.csv                     every (benchmark, language, contrast) with its size interval
    review3_small_vs_large.csv/.png          sign agreement of each proxy size with 1.7B (+ by target script)
    review3_count_vs_share.csv               score on ln L, on ln share and on both, (language, size) fixed effect
    review3_count_vs_share_by_language.csv   the same per language (languages with AT3 and three L), bootstrap over sizes
    review3_task_level_summary.csv           distribution of the task-level (benchmark x language) effects
    review3_*_heatmap(.png/.csv, + _paper)   partner effects, clearest examples (three scorings), count vs share,
                                             per benchmark (no _paper twin)

Scorings: accuracy, bBPB (the gold answer's bits per byte, `bbpb_` twins; trained tasks only, so partner
effects on untrained targets have no bBPB) and per-language BPB, side by side. Script: every relation,
group and sign-agreement table is also written for Latin and non-Latin targets separately (Latin groups
many unrelated languages); a row on fewer than MIN_READ languages is flagged `readable = False`.

    python analysis/rq06_language_transfer/review3_language_effects.py --finals FINALS.pkl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_SRC = Path(__file__).resolve().parents[3]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from analysis import grids as G  # noqa: E402
from analysis import style as S  # noqa: E402
from analysis.autodoc import fmt, md_table, replace_block  # noqa: E402
from analysis.paths import LANGUAGE_TRANSFER  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import load_mask  # noqa: E402
from analysis.rq02_decision_accuracy.language_tier import tier_of_language  # noqa: E402
from analysis.rq06_language_transfer.family_transfer import LANGS, family  # noqa: E402
from analysis.utils import (  # noqa: E402
    ANALYSIS_SIZES, BBPB, GRID_SEED, TARGET_SIZE, assign_language, auto_tasks, benchmark_family, is_trained,
    languages_only, size_order)
from pretrain.launch_trainings import cell_languages  # noqa: E402

OUT = LANGUAGE_TRANSFER / "pretraining" / "predictivity_seeds" / "review3"
SHARES = (LANGUAGE_TRANSFER.parent / "rq15_atlas_comparison" / "pretraining" / "predictivity_seeds"
          / "token_shares.csv")
README = LANGUAGE_TRANSFER / "README.md"
GENERATOR = "review3_language_effects.py --finals FINALS"
STEPS = [(1, 2), (2, 8), (8, 15), (15, 30), (30, 50)]
SWAPS = [("L2 ES vs A", 2, "ES", "A"), ("L2 ZH vs A", 2, "ZH", "A"), ("L2 ES vs ZH", 2, "ES", "ZH"),
         ("L8 B vs A", 8, "B", "A"), ("L15 B vs A", 15, "B", "A"), ("L30 B vs A", 30, "B", "A")]
RELATIONS = ["same subfamily", "same family", "same script only", "unrelated"]
# This review's own, wider list of commonly used benchmarks, as benchmark families: the 7 families of the
# paper's English control (rq04 review_english_surrogates_common.FAMILIES) plus LAMBADA, XNLI, XStoryCloze
# and XWinograd. Its "common benchmarks" scope is therefore not that control's population.
COMMON = ("arc", "hellaswag", "openbookqa", "lambada_openai_mt", "lambada_openai", "belebele", "commonsense_qa",
          "global_mmlu_full", "mmlu", "xnli", "xstorycloze", "xwinograd")
METRICS = {"acc": "accuracy (points)", "bbpb": "bBPB gain (%)", "bpb": "BPB gain (%)"}
TASK_METRICS = ("acc", "bbpb")          # scored per benchmark task; per-language BPB is one task per language
N_BOOT = 2000
MIN_SIZES = 4
MIN_READ = 5                        # fewer languages (targets) than this: the row is written but flagged too small to read
SCRIPT_SCOPES = ("all", "Latin", "non-Latin")
RNG = np.random.default_rng(1904)
mpl.rcParams.update(S.RC)


# --------------------------------------------------------------------------- data
def load(path: Path) -> pd.DataFrame:
    """Final checkpoints, one oriented score per (model, task): accuracy tasks of `auto` (gated)
    and the per-language BPB, sizes 90M-1.7B, languages only (rule 7)."""
    f = pd.read_pickle(path)
    f = f[f["size"].isin(ANALYSIS_SIZES)]                                    # rule 10 (the pickle may hold 3B)
    acc = f[(f["kind"] == "benchmark") & (f["scoring"] == "acc") & f["task"].isin(auto_tasks())]
    bb = f[(f["kind"] == "benchmark") & (f["scoring"] == "bbpb") & f["task"].str.removeprefix(BBPB).isin(auto_tasks())]
    bpb = f[(f["kind"] == "bpb") & (f["task"] != "bpb_macro")]
    acc = acc.assign(metric="acc", score=100 * acc["primary_score"])
    bpb = bpb.assign(metric="bpb", score=-100 * np.log(bpb["primary_score"]))
    bb = bb.assign(metric="bbpb", score=-100 * np.log(bb["primary_score"]))
    d = pd.concat([acc, bb, bpb], ignore_index=True)
    d["language"] = d["task"].map(assign_language)
    d = languages_only(d)
    mask = load_mask("predictivity").stack().rename("gate")                 # rule 1, per (task, size)
    gate = pd.MultiIndex.from_arrays([d["task"], d["size"]]).map(mask.to_dict().get)
    d = d[pd.Series(gate, index=d.index).ne(0).fillna(True).astype(bool) | (d["metric"] != "acc")]   # BPB, bBPB: no gate
    # the resampling and seed-noise unit: a benchmark family (its twins and languages together); a BPB task is its own
    d["cluster"] = d["task"].map(lambda t: t if t.startswith("bpb_") else benchmark_family(G.base(t)))
    return d[["model", "size", "L", "ladder", "data", "seed", "task", "metric", "score", "language", "cluster"]]


def shares() -> dict[tuple[int, str, str], float]:
    """(L, data, language) -> share of the cell's training tokens (rq15's reconstruction)."""
    t = pd.read_csv(SHARES)
    t["language"] = t["task"].map(assign_language)
    return t.groupby(["L", "data", "language"])["share"].sum().to_dict()


def seed_sigma(d: pd.DataFrame) -> dict:
    """(metric, cluster) -> seed SD, RMS over the replicated cells' tasks; (metric, None) the metric's RMS."""
    g = d.groupby(["size", "L", "ladder", "data", "task", "metric", "cluster"])["score"]
    v = g.var(ddof=1)[g.count() >= 2].rename("var").reset_index()
    out = {(m, c): float(np.sqrt(x)) for (m, c), x in v.groupby(["metric", "cluster"])["var"].mean().items()}
    out.update({(m, None): float(np.sqrt(x)) for m, x in v.groupby("metric")["var"].mean().items()})
    return out


def script_group(lang: str) -> str:
    """Latin or non-Latin, by the language's script in languages.json (Latin groups many unrelated languages)."""
    return "Latin" if LANGS.get(lang, {}).get("script") == "Latin" else "non-Latin"


def in_scope(langs: pd.Series, scope: str) -> pd.Series:
    return pd.Series(True, index=langs.index) if scope == "all" else langs.map(script_group).eq(scope)


def sigma_of(sig: dict, metric: str, cluster: str) -> float:
    return sig.get((metric, cluster), sig[(metric, None)])


def cells(d: pd.DataFrame, L: int, data: str, ladder: str = "deep") -> pd.DataFrame:
    return d[(d["L"] == L) & (d["data"] == data) & (d["ladder"] == ladder) & (d["seed"] == GRID_SEED)]


def contrast(d: pd.DataFrame, b: tuple, a: tuple, ladder: str = "deep") -> pd.DataFrame:
    """b minus a, matched on (size, task): b, a = (L, data)."""
    keys = ["size", "task", "metric", "language", "cluster"]
    m = cells(d, *b, ladder)[keys + ["score"]].merge(cells(d, *a, ladder)[keys + ["score"]], on=keys,
                                                      suffixes=("_b", "_a"))
    return m.assign(delta=m["score_b"] - m["score_a"], ladder=ladder)


# --------------------------------------------------------------------------- statistics
def over_sizes(v: pd.Series) -> dict:
    """Mean over sizes with its t interval and the sign count."""
    v = v.dropna()
    n, m = len(v), float(v.mean()) if len(v) else np.nan
    h = float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)) if n >= 2 else np.nan
    return dict(effect=m, lo=m - h, hi=m + h, n_sizes=n, same_sign=int((np.sign(v) == np.sign(m)).sum()))


def boot_mean(v, n_boot: int = N_BOOT) -> tuple[float, float, float]:
    """Mean and percentile bootstrap interval over the units of `v`."""
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (float(v.mean()) if len(v) else np.nan, np.nan, np.nan)
    b = v[RNG.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(v.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def boot_slope(x, y, n_boot: int = N_BOOT) -> tuple[float, float, float, float]:
    """OLS slope and intercept of y on x, slope interval by bootstrap over the units (rows)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    b1, b0 = np.polyfit(x, y, 1)
    idx = RNG.integers(0, len(x), (n_boot, len(x)))
    bs = [np.polyfit(x[i], y[i], 1)[0] for i in idx if np.ptp(x[i]) > 0]
    return float(b1), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), float(b0)


# --------------------------------------------------------------------------- 1. adding languages
def elasticity(d: pd.DataFrame, sh: dict) -> pd.DataFrame:
    """A vs AT3 at L15/30/50 (deep): per-language effect (mean over tasks and sizes) on ln(share AT3/A)."""
    rows = []
    for L in (15, 30, 50):
        c = contrast(d, (L, "AT3"), (L, "A"))
        c = c[[is_trained(t, L, "A") for t in c["task"]]]
        per = c.groupby(["metric", "language", "size"])["delta"].median().groupby(["metric", "language"]).mean()
        for (m, lang), v in per.items():
            rows.append(dict(metric=m, L=L, language=lang, delta=v,
                             dlog_share=np.log(sh.get((L, "AT3", lang), np.nan) / sh.get((L, "A", lang), np.nan))))
    per = pd.DataFrame(rows)
    out = []
    for m, g in per[per["language"] != "en"].groupby("metric"):
        b1, lo, hi, b0 = boot_slope(g["dlog_share"], g["delta"])
        out.append(dict(metric=m, slope_per_ln_share=b1, lo=lo, hi=hi, intercept=b0, n=len(g),
                        n_languages=g["language"].nunique(),
                        english_delta=float(per[(per["metric"] == m) & (per["language"] == "en")]["delta"].mean())))
    return pd.DataFrame(out)


def add_languages(d: pd.DataFrame, sh: dict, el: pd.DataFrame) -> pd.DataFrame:
    """Every step and every language's entry->L50 change, on the languages both cells train."""
    # English's entry is L2, where its share is fixed at 50 %: L1->L2 (half the English data) is its own step
    tier = {k: int(v[1:]) for k, v in tier_of_language().items()} | {"en": 2, "ru": 2}
    slope = el.set_index("metric")["slope_per_ln_share"].to_dict()
    pairs = [(f"L{a}->L{b}", a, b) for a, b in STEPS] + [(f"L{L}->L50 (entry)", L, 50) for L in sorted(set(tier.values()))
                                                         if L < 50]
    rows = []
    for ladder in ("deep", "shallow"):
        for step, a, b in pairs:
            c = contrast(d, (b, "A"), (a, "A"), ladder)
            c = c[[is_trained(t, a, "A") and is_trained(t, b, "A") for t in c["task"]]]
            if "entry" in step:
                c = c[c["language"].map(tier) == a]
            c = c.assign(step=step, L_a=a, L_b=b)
            rows.append(c)
    out = pd.concat(rows, ignore_index=True)
    out["dlog_share"] = [np.log(sh.get((b, "A", l), np.nan) / sh.get((a, "A", l), np.nan))
                         for a, b, l in zip(out["L_a"], out["L_b"], out["language"])]
    out["delta_share_adjusted"] = out["delta"] - out["metric"].map(slope) * out["dlog_share"]
    out["tier"] = out["language"].map(tier)
    return out


def by_language(add: pd.DataFrame, sig: dict) -> pd.DataFrame:
    rows = []
    entry = add[add["step"].str.contains("entry")]
    for (m, ladder, lang), g in entry.groupby(["metric", "ladder", "language"]):
        per = g.groupby("size")[["delta", "delta_share_adjusted"]].median()
        r = over_sizes(per["delta"])
        adj = over_sizes(per["delta_share_adjusted"])
        s = np.sqrt(np.mean([sigma_of(sig, m, c) ** 2 for c in g["cluster"].unique()]))
        rows.append(dict(metric=m, ladder=ladder, language=lang, tier=int(g["tier"].iloc[0]),
                         script=LANGS.get(lang, {}).get("script"), family=LANGS.get(lang, {}).get("family"),
                         dlog_share=float(g["dlog_share"].mean()), n_tasks=g["task"].nunique(), **r,
                         adjusted=adj["effect"], adjusted_lo=adj["lo"], adjusted_hi=adj["hi"],
                         seed_sd=s, beyond_seed_noise=abs(r["effect"]) > 2 * np.sqrt(2) * s / np.sqrt(r["n_sizes"])))
    return pd.DataFrame(rows)


def by_step(add: pd.DataFrame) -> pd.DataFrame:
    rows = []
    steps = add[~add["step"].str.contains("entry")]
    for (m, ladder, step), g in steps.groupby(["metric", "ladder", "step"], sort=False):
        per = g.groupby(["language", "size"])[["delta", "delta_share_adjusted"]].median().groupby("language").mean()
        sizes = g.groupby(["language", "size"])[["delta", "delta_share_adjusted"]].median()
        for who, sub in (("English", per.loc[per.index == "en"]), ("non-English", per.loc[per.index != "en"])):
            if sub.empty:
                continue
            if len(sub) == 1:            # one language: its t interval over sizes
                one = sizes.loc[sub.index[0]]
                r, ra = over_sizes(one["delta"]), over_sizes(one["delta_share_adjusted"])
                e, lo, hi, a, alo, ahi = r["effect"], r["lo"], r["hi"], ra["effect"], ra["lo"], ra["hi"]
            else:
                e, lo, hi = boot_mean(sub["delta"])
                a, alo, ahi = boot_mean(sub["delta_share_adjusted"])
            rows.append(dict(metric=m, ladder=ladder, step=step, languages=who, n_languages=len(sub),
                             interval="t over sizes" if len(sub) == 1 else "bootstrap over languages",
                             effect=e, lo=lo, hi=hi, adjusted=a, adjusted_lo=alo, adjusted_hi=ahi))
    return pd.DataFrame(rows)


def by_group(bl: pd.DataFrame) -> pd.DataFrame:
    """entry->L50 per language (deep), grouped by tier, script and family; bootstrap over languages."""
    bl = bl[(bl["ladder"] == "deep") & (bl["language"] != "en")].copy()
    bl["script group"] = np.where(bl["script"] == "Latin", "Latin", np.where(bl["script"] == "Cyrillic", "Cyrillic", "other"))
    bl["family group"] = np.where(bl["family"].str.startswith("Indo-European"), "Indo-European", "other")
    bl["tier group"] = "L" + bl["tier"].astype(str)
    rows = []
    for m, g in bl.groupby("metric"):
        for col in ("tier group", "script group", "family group"):
            for lvl, s in g.groupby(col):
                for what in ("effect", "adjusted"):
                    e, lo, hi = boot_mean(s[what])
                    rows.append(dict(metric=m, grouping=col, group=lvl, value=what, n_languages=len(s),
                                     mean=e, lo=lo, hi=hi))
        s = g[g["script group"] != "Latin"]                      # Cyrillic and the other scripts pooled
        for what in ("effect", "adjusted"):
            e, lo, hi = boot_mean(s[what])
            rows.append(dict(metric=m, grouping="script group", group="non-Latin", value=what, n_languages=len(s),
                             mean=e, lo=lo, hi=hi))
    out = pd.DataFrame(rows)
    out["readable"] = out["n_languages"] >= MIN_READ
    return out


# --------------------------------------------------------------------------- 1b. language count vs token share
CVS_MODELS = {"count only": ["ln_L"], "share only": ["ln_share"], "joint": ["ln_L", "ln_share"]}


def cvs_frame(d: pd.DataFrame, sh: dict) -> pd.DataFrame:
    """Trained (task, language) scores of the deep seed-1904 scheme-A cells (every L) and the AT3 cells (L15/30/50):
    the L-steps move the count, A vs AT3 the share at a fixed count. Only the tasks a (language, size) has in every
    cell that trains the language, so a cell-to-cell change is never a change of task set."""
    c = d[(d["ladder"] == "deep") & (d["seed"] == GRID_SEED) & d["data"].isin(["A", "AT3"])]
    c = c[[is_trained(t, L, x) for t, L, x in zip(c["task"], c["L"], c["data"])]].copy()
    c["cell"] = c["data"] + c["L"].astype(str)
    n_cells = c.groupby(["metric", "language", "size"])["cell"].transform("nunique")
    c = c[c.groupby(["metric", "language", "size", "task"])["cell"].transform("nunique") == n_cells]
    c["ln_L"] = np.log(c["L"])
    c["ln_share"] = np.log([sh.get((L, x, l), np.nan) for L, x, l in zip(c["L"], c["data"], c["language"])])
    return c.dropna(subset=["ln_share"])


def fe_fit(y: pd.DataFrame, by: list, terms: list, unit: str, n_boot: int = N_BOOT) -> list[dict]:
    """OLS of score on `terms` with a fixed effect per `by` group (within transformation); percentile
    bootstrap over `unit` (languages, or sizes for a single language)."""
    cols = ["score"] + terms
    w = y[cols] - y.groupby(by)[cols].transform("mean")
    units = y[unit].to_numpy()
    uniq = np.unique(units)
    if len(uniq) < 2 or (w[terms].std() < 1e-9).any():
        return []
    X, Y = w[terms].to_numpy(), w["score"].to_numpy()
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    pos = {u: np.flatnonzero(units == u) for u in uniq}
    draws = []
    for _ in range(n_boot):
        i = np.concatenate([pos[u] for u in RNG.choice(uniq, len(uniq))])
        if np.linalg.matrix_rank(X[i]) == len(terms):
            draws.append(np.linalg.lstsq(X[i], Y[i], rcond=None)[0])
    draws = np.array(draws)
    r2 = 1 - ((Y - X @ beta) ** 2).sum() / (Y ** 2).sum()
    return [dict(term=t, coef=float(beta[k]), lo=float(np.quantile(draws[:, k], 0.025)),
                 hi=float(np.quantile(draws[:, k], 0.975)), within_r2=float(r2)) for k, t in enumerate(terms)]


def count_vs_share(c: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score (median over the scope's tasks per (language, size, cell)) on ln L, on ln share, and on both, with
    a (language, size) fixed effect; overall, common benchmarks, per benchmark, by tier; and per language."""
    tier = {k: v for k, v in tier_of_language().items()}
    scopes = [("every benchmark", c["metric"].isin(TASK_METRICS)), ("common benchmarks", c["cluster"].str.removeprefix("rf_").isin(COMMON)),
              ("BPB", c["metric"] == "bpb")]
    scopes += [(f"benchmark: {G.paper_name(f)}", c["cluster"] == f) for f in sorted(c.loc[c["metric"] == "acc", "cluster"].unique())
               if c.loc[(c["cluster"] == f) & (c["metric"] == "acc"), "language"].nunique() >= MIN_READ]
    rows = []
    for scope, mask in scopes:
        y = c[mask].groupby(["metric", "language", "size", "cell", "L", "data", "ln_L", "ln_share"],
                            as_index=False)["score"].median()
        pops = [("all languages", y), ("non-English", y[y["language"] != "en"])]
        if not scope.startswith("benchmark"):
            pops += [(f"tier {t}", y[y["language"].map(tier).eq(t)]) for t in ("L8", "L15", "L30", "L50")]
        for pop, sub in pops:
            for m, g in sub.groupby("metric"):
                g = g[g.groupby(["language", "size"])["cell"].transform("nunique") >= 2]
                if g["language"].nunique() < 2:
                    continue
                w = g[["ln_L", "ln_share"]] - g.groupby(["language", "size"])[["ln_L", "ln_share"]].transform("mean")
                base = dict(scope=scope, population=pop, metric=m, n_languages=g["language"].nunique(), n_obs=len(g),
                            corr_raw=float(np.corrcoef(g["ln_L"], g["ln_share"])[0, 1]),
                            corr_within=float(np.corrcoef(w["ln_L"], w["ln_share"])[0, 1]))
                for model, terms in CVS_MODELS.items():
                    rows += [base | dict(model=model) | r for r in fe_fit(g, ["language", "size"], terms, "language")]
    out = pd.DataFrame(rows)
    out["readable"] = out["n_languages"] >= MIN_READ
    per = []
    y = c.groupby(["metric", "language", "size", "cell", "L", "data", "ln_L", "ln_share"], as_index=False)["score"].median()
    for (m, lang), g in y.groupby(["metric", "language"]):
        if g["data"].eq("AT3").any() and g["L"].nunique() >= 3:      # both regressors move for this language
            w = g[["ln_L", "ln_share"]] - g.groupby("size")[["ln_L", "ln_share"]].transform("mean")
            base = dict(metric=m, language=lang, tier=tier.get(lang), n_cells=g["cell"].nunique(),
                        corr_within=float(np.corrcoef(w["ln_L"], w["ln_share"])[0, 1]))
            for model, terms in CVS_MODELS.items():
                per += [base | dict(model=model) | r for r in fe_fit(g, ["size"], terms, "size")]
    return out, pd.DataFrame(per)


def curse_parts(bl: pd.DataFrame, cvs: pd.DataFrame) -> pd.DataFrame:
    """Each language's entry->L50 change split by the pooled joint fit (all languages; every benchmark / BPB):
    count part = b_L ln(50 / entry L), share part = b_share x its ln share change."""
    j = cvs[(cvs["model"] == "joint") & (cvs["population"] == "all languages")
            & cvs["scope"].isin(["every benchmark", "BPB"])].pivot_table(index="metric", columns="term", values="coef")
    return bl.assign(count_part=bl["metric"].map(j["ln_L"]) * np.log(50 / bl["tier"]),
                     share_part=bl["metric"].map(j["ln_share"]) * bl["dlog_share"])


# --------------------------------------------------------------------------- 2+3. partner swaps
def relation(t: str, side: set, other: set) -> tuple[str, int]:
    """The finest level at which target `t` is related to exactly one side's own languages, and the side."""
    for name, key in (("same subfamily", lambda l: family(l, "sub")), ("same family", lambda l: family(l, "top")),
                      ("same script only", lambda l: LANGS.get(l, {}).get("script"))):
        kt = key(t)
        rx = kt is not None and any(key(u) == kt for u in side - {t})
        ry = kt is not None and any(key(u) == kt for u in other - {t})
        if rx != ry:
            return name, (1 if rx else -1)
        if rx and ry:
            return "related to both", 0
    return "unrelated", 0


def partners(d: pd.DataFrame, sh: dict, el: pd.DataFrame) -> pd.DataFrame:
    slope = el.set_index("metric")["slope_per_ln_share"].to_dict()
    rows = []
    for name, L, x, y in SWAPS:
        tx, ty = cell_languages(L, x), cell_languages(L, y)
        ux, uy = tx - ty - {"en"}, ty - tx - {"en"}
        for ladder in ("deep", "shallow") if x == "B" else ("deep",):
            c = contrast(d, (L, x), (L, y), ladder)
            c = c[c["language"] != "en"]
            both = c["language"].isin(tx & ty)
            neither = ~c["language"].isin(tx | ty)
            c = c[both | neither].assign(population=np.where(both[both | neither], "trained by both", "untrained"))
            rel = {t: relation(t, ux, uy) for t in c["language"].unique()}
            c["relation"] = c["language"].map(lambda t: rel[t][0])
            c["side"] = c["language"].map(lambda t: rel[t][1])
            dls = c["language"].map(lambda t: np.log(sh.get((L, x, t), np.nan) / sh.get((L, y, t), np.nan)))
            c["delta"] = np.where(c["population"] == "trained by both", c["delta"] - c["metric"].map(slope) * dls, c["delta"])
            rows.append(c.assign(swap=name, L=L))
    return pd.concat(rows, ignore_index=True)


def partner_targets(p: pd.DataFrame, sig: dict) -> pd.DataFrame:
    """Per (swap, ladder, population, metric, target): the raw X - Y effect over sizes (mean over its tasks)."""
    rows = []
    for k, g in p.groupby(["swap", "ladder", "population", "metric", "language", "relation", "side"]):
        per = g.groupby("size")["delta"].median()
        r = over_sizes(per)
        s = np.sqrt(np.mean([sigma_of(sig, k[3], c) ** 2 for c in g["cluster"].unique()]))
        rows.append(dict(zip(["swap", "ladder", "population", "metric", "language", "relation", "side"], k),
                         family=LANGS.get(k[4], {}).get("family"), script=LANGS.get(k[4], {}).get("script"),
                         n_tasks=g["task"].nunique(), **r, seed_sd=s,
                         beyond_seed_noise=abs(r["effect"]) > 2 * np.sqrt(2) * s / np.sqrt(max(r["n_sizes"], 1))))
    return pd.DataFrame(rows)


def partner_summary(pt: pd.DataFrame) -> pd.DataFrame:
    """Oriented effect toward the related side, minus the swap's unrelated targets, by relation;
    one value per target language, bootstrap over target languages (the baseline re-drawn too)."""
    rows = []
    pt = pt[pt["n_sizes"] >= MIN_SIZES]
    pooled = {}
    for scope in SCRIPT_SCOPES:                 # targets (and so the script-only partners) Latin / non-Latin / all
      for (swap, ladder, pop, m), g in pt[in_scope(pt["language"], scope)].groupby(["swap", "ladder", "population", "metric"]):
        base = g[g["relation"] == "unrelated"]["effect"].to_numpy()
        b0 = base.mean() if len(base) else 0.0
        for rel in RELATIONS[:3]:
            s = g[g["relation"] == rel]
            if s.empty:
                continue
            v = (s["side"] * (s["effect"] - b0)).to_numpy()
            draws = []
            for _ in range(N_BOOT):
                bb = base[RNG.integers(0, len(base), len(base))].mean() if len(base) else 0.0
                i = RNG.integers(0, len(s), len(s))
                draws.append((s["side"].to_numpy()[i] * (s["effect"].to_numpy()[i] - bb)).mean())
            rows.append(dict(swap=swap, ladder=ladder, population=pop, metric=m, relation=rel, targets_script=scope,
                             n_targets=len(s), n_unrelated=len(base), unrelated_mean=b0, effect=float(v.mean()),
                             lo=float(np.quantile(draws, 0.025)), hi=float(np.quantile(draws, 0.975)),
                             raw_oriented=float((s["side"] * s["effect"]).mean()),
                             share_positive=float((v > 0).mean()), targets=" ".join(sorted(s["language"]))))
            pooled.setdefault((scope, ladder, pop, m, rel), []).append(pd.DataFrame({"language": s["language"], "v": v}))
    for (scope, ladder, pop, m, rel), parts in pooled.items():      # every swap, one value per (swap, target), clustered by target
        allv = pd.concat(parts)
        per = allv.groupby("language")["v"].mean()
        e, lo, hi = boot_mean(per)
        rows.append(dict(swap="all swaps", ladder=ladder, population=pop, metric=m, relation=rel, targets_script=scope,
                         n_targets=len(per), effect=e, lo=lo, hi=hi, share_positive=float((per > 0).mean())))
    out = pd.DataFrame(rows)
    out["readable"] = out["n_targets"] >= MIN_READ
    return out


# --------------------------------------------------------------------------- 4. benchmarks and examples
def examples(add: pd.DataFrame, p: pd.DataFrame, sig: dict) -> pd.DataFrame:
    """Every single accuracy task (one benchmark in one language) per contrast: effect over sizes."""
    a = add[(add["ladder"] == "deep") & (add["metric"] != "bpb")].assign(contrast=lambda x: "add: " + x["step"],
                                                                          relation="trained (own)", side=0)
    q = p[(p["ladder"] == "deep") & (p["metric"] != "bpb")].assign(contrast=lambda x: "swap: " + x["swap"])
    cols = ["metric", "contrast", "task", "language", "cluster", "relation", "side"]
    rows = []
    for k, g in pd.concat([a[cols + ["size", "delta"]], q[cols + ["size", "delta"]]]).groupby(cols):
        per = g.groupby("size")["delta"].mean()
        r = over_sizes(per)
        if r["n_sizes"] < MIN_SIZES:
            continue
        r |= {f"at_{sz}": per.get(sz, np.nan) for sz in ANALYSIS_SIZES}
        s = sigma_of(sig, k[0], k[4])
        rows.append(dict(zip(cols, k), benchmark=G.paper_name(k[4]), common=k[4].removeprefix("rf_") in COMMON,
                         target_script=script_group(k[3]), **r,
                         seed_sd=s, z_seed=r["effect"] / (np.sqrt(2) * s / np.sqrt(r["n_sizes"])),
                         at_reference=per.get(TARGET_SIZE, np.nan)))
    ex = pd.DataFrame(rows)
    ex["ci_excludes_0"] = (ex["lo"] > 0) | (ex["hi"] < 0)
    ex["t"] = ex["effect"] / ((ex["hi"] - ex["lo"]) / 2 / stats.t.ppf(0.975, ex["n_sizes"] - 1))
    return ex.sort_values("t", key=np.abs, ascending=False)


def by_benchmark(bl_tasks: pd.DataFrame, pt_tasks: pd.DataFrame) -> pd.DataFrame:
    """Per accuracy benchmark family: the entry->L50 change of its trained languages and the oriented
    partner effect on related untrained targets; one value per language, bootstrap over languages."""
    rows = []
    e = bl_tasks[(bl_tasks["ladder"] == "deep") & (bl_tasks["metric"] != "bpb") & bl_tasks["step"].str.contains("entry")]
    for (met, fam), g in e.groupby(["metric", "cluster"]):
        per = g.groupby(["language", "size"])["delta"].mean().groupby("language").mean()
        m, lo, hi = boot_mean(per)
        rows.append(dict(metric=met, benchmark=G.paper_name(fam), cluster=fam, effect_kind="adding languages, entry to L50",
                         n_languages=len(per), mean=m, lo=lo, hi=hi))
    # bBPB twins exist for trained tasks only (the per-item store), so the untrained-target partner rows are accuracy
    q = pt_tasks[(pt_tasks["ladder"] == "deep") & (pt_tasks["metric"] == "acc") & (pt_tasks["population"] == "untrained")]
    for scope in SCRIPT_SCOPES:
        qs = q[in_scope(q["language"], scope)]
        base = qs[qs["relation"] == "unrelated"].groupby(["swap", "cluster", "size"])["delta"].mean().rename("b0")
        for rel in ("same subfamily", "same script only"):
            r = qs[qs["relation"] == rel].join(base, on=["swap", "cluster", "size"])
            r = r.assign(v=r["side"] * (r["delta"] - r["b0"].fillna(0)))
            for fam, g in r.groupby("cluster"):
                per = g.groupby(["swap", "language", "size"])["v"].mean().groupby("language").mean()
                m, lo, hi = boot_mean(per)
                rows.append(dict(metric="acc", benchmark=G.paper_name(fam), cluster=fam, targets_script=scope,
                                 effect_kind=f"{rel.replace('same ', 'same-')} partner, untrained targets",
                                 n_languages=len(per), mean=m, lo=lo, hi=hi))
    out = pd.DataFrame(rows)
    out["targets_script"] = out["targets_script"].fillna("all")
    out["readable"] = out["n_languages"] >= MIN_READ
    out["common"] = out["cluster"].str.removeprefix("rf_").isin(COMMON)
    return out


# --------------------------------------------------------------------------- 5. small vs large
def small_vs_large(add: pd.DataFrame, p: pd.DataFrame, sig: dict) -> pd.DataFrame:
    a = add[~add["step"].str.contains("entry")].assign(kind="adding languages", unit=lambda x: x["step"])
    q = p.assign(kind="partner swap", unit=lambda x: x["swap"])
    d = pd.concat([a, q], ignore_index=True)
    d = d[d["ladder"] == "deep"]
    ref = d[d["size"] == TARGET_SIZE][["kind", "unit", "metric", "task", "delta"]].rename(columns={"delta": "ref"})
    rows = []
    for size in [s for s in size_order(d["size"].unique()) if s != TARGET_SIZE]:
        m = d[d["size"] == size].merge(ref, on=["kind", "unit", "metric", "task"])
        m["noise"] = 2 * np.sqrt(2) * m.apply(lambda r: sigma_of(sig, r["metric"], r["cluster"]), axis=1)
        for scope in SCRIPT_SCOPES:
          for (kind, metric), g in m[in_scope(m["language"], scope)].groupby(["kind", "metric"]):
            for filt, s in (("every effect", g), ("reference effect beyond seed noise", g[g["ref"].abs() > g["noise"]])):
                if len(s) < 10:
                    continue
                agree = np.sign(s["delta"]) == np.sign(s["ref"])
                fams = s["cluster"] if metric != "bpb" else s["language"]       # BPB: one task per language
                per = agree.groupby(fams.to_numpy()).agg(["sum", "count"])
                idx = RNG.integers(0, len(per), (N_BOOT, len(per)))
                draws = per["sum"].to_numpy()[idx].sum(1) / per["count"].to_numpy()[idx].sum(1)
                rows.append(dict(size=size, kind=kind, metric=metric, filter=filt, languages_script=scope,
                                 n=len(s), n_clusters=len(per), n_languages=s["language"].nunique(),
                                 sign_agreement=float(agree.mean()), lo=float(np.quantile(draws, 0.025)),
                                 hi=float(np.quantile(draws, 0.975)),
                                 spearman=float(stats.spearmanr(s["delta"], s["ref"]).statistic)))
    return pd.DataFrame(rows)


def task_level(ex: pd.DataFrame) -> pd.DataFrame:
    """The distribution of the task-level effects (one benchmark in one language per row of `ex`), per scoring,
    contrast kind, relation and target script: quartiles and the shares whose size interval excludes 0."""
    e = ex.assign(kind=np.where(ex["contrast"].str.contains("entry"), "adding languages, entry to L50",
                                np.where(ex["contrast"].str.startswith("add"), "adding languages, one step", "partner swap")))
    e = e.assign(oriented=np.where(e["side"] != 0, e["side"] * e["effect"], e["effect"]))
    rows = []
    for scope in SCRIPT_SCOPES:
        for k, g in e[in_scope(e["language"], scope)].groupby(["metric", "kind", "relation"]):
            v = g["oriented"]
            rows.append(dict(zip(["metric", "kind", "relation"], k), targets_script=scope, n_tasks=len(g),
                             n_languages=g["language"].nunique(), median=v.median(), q25=v.quantile(0.25),
                             q75=v.quantile(0.75),       # interval of the oriented effect (a side -1 flips it)
                             share_ci_above_0=float((np.where(g["side"] < 0, -g["hi"], g["lo"]) > 0).mean()),
                             share_ci_below_0=float((np.where(g["side"] < 0, -g["lo"], g["hi"]) < 0).mean())))
    out = pd.DataFrame(rows)
    out["readable"] = out["n_languages"] >= MIN_READ
    return out


def heat(ax, V: pd.DataFrame, sig: pd.DataFrame, scale, fmt_v="{:+.1f}") -> None:
    """A diverging heatmap: colour = value / scale (scale broadcast over V), white = no value; each value
    annotated, bold with a star where its 95 % interval excludes 0."""
    M = (V / scale).clip(-1, 1).to_numpy(dtype=float)
    cmap = S.DIV.copy()
    cmap.set_bad("white")                                      # rule 12: white = no value
    ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            v = V.iat[i, j]
            if pd.notna(v):
                star = bool(sig.iat[i, j])
                ax.text(j, i, fmt_v.format(v) + ("*" if star else ""), ha="center", va="center", fontsize=6.5,
                        fontweight="bold" if star else "normal", color="white" if abs(M[i, j]) > 0.6 else "black")
    ax.set_xticks(range(V.shape[1]), V.columns, fontsize=7, rotation=30, ha="right")
    ax.set_yticks(range(V.shape[0]), V.index, fontsize=7)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)


def _save_heat(fig, name: str, csv: pd.DataFrame, paper: bool, title: str, note: str) -> None:
    csv.to_csv(OUT / f"{name}{'_paper' if paper else ''}.csv", index=False)
    if paper:
        S.save_paper(fig, OUT / f"{name}_paper")
        return
    S.title(fig, title, y=0.995)
    fig.text(0.5, 0.95, note, ha="center", va="top", fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    S.save_figure(fig, OUT, name)


PARTNER_ROWS = [("same subfamily", "all", "Same subfamily"), ("same family", "all", "Same family"),
                ("same script only", "Latin", "Same script, Latin"), ("same script only", "non-Latin", "Same script, non-Latin")]


def fig_partner_heat(ps: pd.DataFrame, paper: bool) -> None:
    g0 = ps[(ps["ladder"] == "deep") & (ps["population"] == "untrained")]
    swaps = [s for s in REL_MARK if s in set(g0["swap"])]
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
    long = []
    for ax, m in zip(axes, ("acc", "bpb")):
        V = pd.DataFrame(np.nan, index=[r[2] for r in PARTNER_ROWS], columns=swaps)
        sig, n = V.copy().astype(object), V.copy()
        for rel, scope, lab in PARTNER_ROWS:
            for sw in swaps:
                r = g0[(g0["metric"] == m) & (g0["relation"] == rel) & (g0["targets_script"] == scope) & (g0["swap"] == sw)]
                if len(r):
                    r = r.iloc[0]
                    V.loc[lab, sw], sig.loc[lab, sw], n.loc[lab, sw] = r["effect"], (r["lo"] > 0) or (r["hi"] < 0), r["n_targets"]
                    long.append(dict(metric=m, row=lab, swap=sw, effect=r["effect"], lo=r["lo"], hi=r["hi"], n_targets=r["n_targets"]))
        heat(ax, V, sig.fillna(False), np.nanmax(np.abs(V.to_numpy())))
        ax.set_title("Accuracy (points)" if m == "acc" else "BPB gain (%)", fontsize=8.5)
    axes[1].set_yticks([])
    fig.tight_layout()
    _save_heat(fig, "review3_partner_effects_heatmap", pd.DataFrame(long), paper,
               "Partner effect on untrained targets, by relation and swap",
               "Oriented effect toward the related side minus the swap's unrelated targets (same script group), mean over "
               "target languages; * = 95 % bootstrap interval over targets excludes 0. Deep, seed 1904, 90M-1.7B. bBPB has "
               "no untrained-target twins. Colour scaled per panel.")


def fig_examples_heat(ex: pd.DataFrame, add: pd.DataFrame, p: pd.DataFrame, paper: bool, n: int = 22) -> None:
    """The clearest accuracy examples (every size the same sign, interval excludes 0, by |z|), per size, with the
    same contrast's bBPB (the task's twin) and per-language BPB beside them."""
    acc = ex[(ex["metric"] == "acc") & ex["ci_excludes_0"] & (ex["same_sign"] == ex["n_sizes"])
             & (ex["n_sizes"] == len(ANALYSIS_SIZES)) & ~((ex["contrast"].str.startswith("swap")) & (ex["side"] == 0))]
    acc = acc.assign(az=acc["z_seed"].abs()).sort_values("az", ascending=False).drop_duplicates("task").head(n)
    bb = ex[ex["metric"] == "bbpb"].set_index(["contrast", "task"])
    bpb = pd.concat([add[add["metric"] == "bpb"].assign(contrast="add: " + add["step"]),
                     p[p["metric"] == "bpb"].assign(contrast="swap: " + p["swap"])])
    bpb = bpb[bpb["ladder"] == "deep"].groupby(["contrast", "language", "size"])["delta"].mean().groupby(["contrast", "language"]).apply(over_sizes)
    labels = [f"{r.benchmark} {r.language}, {r.contrast.split(': ')[1]}" for r in acc.itertuples()]
    cols = list(ANALYSIS_SIZES) + ["Mean", "bBPB", "BPB"]
    V = pd.DataFrame(np.nan, index=labels, columns=cols)
    sig = pd.DataFrame(False, index=labels, columns=cols)
    for lab, r in zip(labels, acc.itertuples()):
        for sz in ANALYSIS_SIZES:
            V.loc[lab, sz] = acc.loc[r.Index, f"at_{sz}"]
        V.loc[lab, "Mean"], sig.loc[lab, "Mean"] = r.effect, True
        k = (r.contrast, BBPB + r.task)
        if k in bb.index:
            b = bb.loc[k]
            V.loc[lab, "bBPB"], sig.loc[lab, "bBPB"] = b["effect"], bool(b["ci_excludes_0"])
        k = (r.contrast, r.language)
        if k in bpb.index:
            b = bpb.loc[k]
            V.loc[lab, "BPB"], sig.loc[lab, "BPB"] = b["effect"], (b["lo"] > 0) or (b["hi"] < 0)
    scale = np.ones(V.shape)
    acc_max = np.nanmax(np.abs(V[list(ANALYSIS_SIZES) + ["Mean"]].to_numpy()))
    scale[:, :len(ANALYSIS_SIZES) + 1] = acc_max
    for j, c in enumerate(["bBPB", "BPB"], start=len(ANALYSIS_SIZES) + 1):
        scale[:, j] = np.nanmax(np.abs(V[c].to_numpy())) if V[c].notna().any() else 1
    fig, ax = plt.subplots(figsize=(7.4, 0.26 * len(V) + 1.2))
    heat(ax, V, sig, scale)
    ax.set_xlabel("Proxy size, mean over sizes, and the other two scorings")
    fig.tight_layout()
    csv = V.reset_index(names="example").merge(acc[["contrast", "task", "language", "lo", "hi", "z_seed"]].assign(
        example=labels), on="example")
    _save_heat(fig, "review3_examples_heatmap", csv, paper, "The clearest single-task effects, at every size and in three scorings",
               "Accuracy points X minus Y (swaps) or after minus before (adding languages) per size; Mean = mean over sizes "
               "(all shown have a 95 % t interval over sizes excluding 0 and the same sign at every size); bBPB = the task's "
               "twin, BPB = the language's BPB, both % gain, * where their interval excludes 0. Colour scaled per scoring.")


def fig_benchmark_heat(bb: pd.DataFrame) -> None:
    cols = [("acc", "adding languages, entry to L50", "all", "Adding, accuracy"),
            ("bbpb", "adding languages, entry to L50", "all", "Adding, bBPB"),
            ("acc", "same-subfamily partner, untrained targets", "all", "Subfamily partner"),
            ("acc", "same-script only partner, untrained targets", "Latin", "Script partner, Latin"),
            ("acc", "same-script only partner, untrained targets", "non-Latin", "Script partner, non-Latin")]
    b = bb.copy()
    keep = b[b["readable"]].groupby("benchmark").size().index
    rows = sorted(keep)
    V = pd.DataFrame(np.nan, index=rows, columns=[c[3] for c in cols])
    sig, long = V.astype(object).copy(), []
    for m, kind, scope, lab in cols:
        r = b[(b["metric"] == m) & (b["effect_kind"] == kind) & (b["targets_script"] == scope) & b["benchmark"].isin(rows)]
        for x in r.itertuples():
            V.loc[x.benchmark, lab], sig.loc[x.benchmark, lab] = x.mean, (x.lo > 0) or (x.hi < 0)
            long.append(dict(benchmark=x.benchmark, column=lab, mean=x.mean, lo=x.lo, hi=x.hi, n_languages=x.n_languages))
    scale = np.nanmax(np.abs(V.to_numpy()), axis=0)[None, :]
    fig, ax = plt.subplots(figsize=(7, 0.24 * len(V) + 1.6))
    heat(ax, V, sig.fillna(False), scale)
    fig.tight_layout()
    _save_heat(fig, "review3_by_benchmark_heatmap", pd.DataFrame(long), False, "Per benchmark: adding languages and partner effects",
               "Mean over the benchmark's languages (one value per language, 95 % bootstrap over languages, * excludes 0); "
               "adding = entry L to L50 change of trained languages; partner = oriented effect on untrained targets. "
               "Benchmarks with at least five languages in some column. Colour scaled per column.")


def fig_count_share_heat(cvs: pd.DataFrame, paper: bool) -> None:
    pops = ["all languages", "non-English", "tier L8", "tier L15", "tier L30", "tier L50"]
    keys = [(m, sc, pop) for m, sc in (("acc", "every benchmark"), ("acc", "common benchmarks"), ("bbpb", "every benchmark"),
                                       ("bpb", "BPB")) for pop in pops]
    cols = [("count only", "ln_L", "Count only"), ("share only", "ln_share", "Share only"),
            ("joint", "ln_L", "Joint, count"), ("joint", "ln_share", "Joint, share")]
    idx = [f"{ {'acc': 'Accuracy', 'bbpb': 'bBPB', 'bpb': 'BPB'}[m]}{', common' if 'common' in sc else ''}, {pop}"
           for m, sc, pop in keys]
    V = pd.DataFrame(np.nan, index=idx, columns=[c[2] for c in cols])
    sig, long = V.astype(object).copy(), []
    for lab, (m, sc, pop) in zip(idx, keys):
        for model, term, cl in cols:
            r = cvs[(cvs["metric"] == m) & (cvs["scope"] == sc) & (cvs["population"] == pop) & (cvs["model"] == model)
                    & (cvs["term"] == term)]
            if len(r):
                r = r.iloc[0]
                V.loc[lab, cl], sig.loc[lab, cl] = r["coef"], (r["lo"] > 0) or (r["hi"] < 0)
                long.append(dict(row=lab, column=cl, coef=r["coef"], lo=r["lo"], hi=r["hi"], n_languages=r["n_languages"],
                                 corr_within=r["corr_within"]))
    V = V.dropna(how="all")
    sig = sig.loc[V.index].fillna(False)
    scale = np.nanmax(np.abs(V.to_numpy()), axis=1)[:, None]
    fig, ax = plt.subplots(figsize=(5.4, 0.24 * len(V) + 1.4))
    heat(ax, V, sig, scale, "{:+.2f}")
    ax.set_xlabel("Model and term, coefficient per unit ln")
    fig.tight_layout()
    _save_heat(fig, "review3_count_vs_share_heatmap", pd.DataFrame(long), paper, "Language count against own token share",
               "Coefficient of ln L and of ln share (alone and jointly) with a (language, size) fixed effect, deep scheme A "
               "at every L plus AT3 at L15/30/50; accuracy points or % gain per unit ln; * = 95 % bootstrap over languages "
               "excludes 0. Colour scaled per row.")


# --------------------------------------------------------------------------- figures
SCRIPT_COLOUR = {"Latin": S.OKABE_ITO["blue"], "Cyrillic": S.OKABE_ITO["vermillion"], "other": S.OKABE_ITO["green"]}
REL_MARK = {"L2 ES vs A": "o", "L2 ZH vs A": "s", "L2 ES vs ZH": "D", "L8 B vs A": "^", "L15 B vs A": "v",
            "L30 B vs A": "P", "all swaps": "*"}


def fig_by_language(bl: pd.DataFrame) -> None:
    g0 = bl[bl["ladder"] == "deep"].copy()
    g0["sg"] = np.where(g0["script"] == "Latin", "Latin", np.where(g0["script"] == "Cyrillic", "Cyrillic", "other"))
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.6), sharex=True)
    order = (g0[g0["metric"] == "bpb"].sort_values(["tier", "dlog_share"])["language"].tolist())
    order += [l for l in g0["language"].unique() if l not in order]
    for ax, m in zip(axes, METRICS):
        g = g0[g0["metric"] == m].set_index("language").reindex(order)
        x = np.arange(len(order))
        for sg, col in SCRIPT_COLOUR.items():
            k = (g["sg"] == sg).to_numpy()
            ax.errorbar(x[k], g["effect"][k], yerr=[g["effect"][k] - g["lo"][k], g["hi"][k] - g["effect"][k]],
                        fmt="o", ms=4, color=col, lw=0.8, label=f"{sg} script")
            ax.scatter(x[k] + 0.25, g["adjusted"][k], marker="x", s=14, color=col, lw=0.8)
        ax.axhline(0, color="k", lw=0.6)
        for L in sorted(g["tier"].dropna().unique())[1:]:
            ax.axvline(np.argmax(g["tier"].to_numpy() == L) - 0.5, color="0.7", lw=0.6, ls=":")
        ax.set_ylabel(f"Entry L to L50, {METRICS[m]}")
        S.clean(ax)
    axes[0].legend(frameon=False, fontsize=7, ncol=3, loc="lower left")
    axes[-1].set_xticks(np.arange(len(order)), order, fontsize=6.5)
    axes[-1].set_xlabel("Language, by the first L that trains it (dotted lines), then by its share loss")
    S.title(fig, "What adding languages does to each trained language, from its first L to L50", y=0.995)
    fig.text(0.5, 0.94, "Deep, scheme A, seed 1904. Mean over 90M-1.7B of the change at fixed size (dot, 95 % t interval "
             "over sizes) and the same after removing the part the language's own share loss predicts (cross, A vs AT3 "
             "elasticity). Accuracy: gated accuracy tasks of the language; BPB: -100 ln BPB.",
             ha="center", va="top", fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    S.save_figure(fig, OUT, "review3_add_languages_by_language")


def fig_partners(ps: pd.DataFrame, paper: bool) -> None:
    g0 = ps[(ps["ladder"] == "deep") & (ps["population"] == "untrained") & (ps["targets_script"] == "all")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8) if paper else (9, 3.6))
    for ax, m in zip(axes, ("acc", "bpb")):
        g = g0[g0["metric"] == m]
        swaps = [s for s in REL_MARK if s in set(g["swap"])]
        for j, sw in enumerate(swaps):
            s = g[g["swap"] == sw].set_index("relation").reindex(RELATIONS[:3])
            x = np.arange(3) + (j - (len(swaps) - 1) / 2) * 0.1
            col = "k" if sw == "all swaps" else S.SERIES[j % 3] if j < 3 else S.RAMP[j - 2]
            ax.errorbar(x, s["effect"], yerr=[s["effect"] - s["lo"], s["hi"] - s["effect"]], fmt=REL_MARK[sw],
                        ms=6 if sw == "all swaps" else 4, color=col, lw=0.8, label=sw)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(3), ["Same subfamily", "Same family", "Same script only"])
        ax.set_ylabel(("Accuracy gain (points)" if m == "acc" else "BPB gain (%)"))
        S.clean(ax)
    axes[1].legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    if paper:
        fig.tight_layout()
        S.save_paper(fig, OUT / "review3_partner_effects_paper")
        return
    S.title(fig, "Does a partner language help the untrained languages related to it?", y=0.995)
    fig.text(0.5, 0.94, "Effect of the side whose own languages the target is related to, minus the swap's unrelated "
             "targets, mean over target languages (95 % bootstrap over targets). Deep, seed 1904, 90M-1.7B averaged; "
             "accuracy tasks gated per size. Rule 2 exception: untrained targets.", ha="center", va="top", fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    S.save_figure(fig, OUT, "review3_partner_effects")


def fig_small_vs_large(sl: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    sizes = [s for s in ANALYSIS_SIZES if s != TARGET_SIZE]
    for ax, filt in zip(axes, ("every effect", "reference effect beyond seed noise")):
        g = sl[(sl["filter"] == filt) & (sl["languages_script"] == "all")]
        for j, ((kind, m), s) in enumerate(g.groupby(["kind", "metric"])):
            s = s.set_index("size").reindex(sizes)
            ax.errorbar(np.arange(len(sizes)) + 0.06 * j, s["sign_agreement"], yerr=[s["sign_agreement"] - s["lo"],
                        s["hi"] - s["sign_agreement"]], marker="o", ms=4, lw=1, color=[S.OKABE_ITO[k] for k in ("blue", "sky", "vermillion", "green", "black", "orange")][j],
                        ls={"acc": "-", "bbpb": ":", "bpb": "--"}[m], label=f"{kind}, {METRICS[m].split(' ')[0]}")
        ax.axhline(0.5, color="0.5", ls=":", lw=0.8)
        ax.set_xticks(range(len(sizes)), sizes)
        ax.set_title(filt, fontsize=8.5)
        ax.set_xlabel("Proxy size")
        S.clean(ax)
    axes[0].set_ylabel("Sign agreement with 1.7B")
    axes[1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    S.title(fig, "Does the direction of a language effect at a small size hold at 1.7B?", y=0.995)
    fig.text(0.5, 0.94, "Share of (contrast, task) effects whose sign at the proxy size matches the 1.7B sign; 95 % "
             "bootstrap over benchmark families (accuracy) or languages (BPB). Deep, seed 1904, both sizes gated. "
             "Right: effects whose 1.7B size clears 2 sqrt(2) seed SDs.", ha="center", va="top", fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    S.save_figure(fig, OUT, "review3_small_vs_large")


# --------------------------------------------------------------------------- README block
def readme(el, step, grp, ps, ex, sl, bb, cvs, cvs_lang, bl) -> None:
    def ci(r, k="effect"):
        return f"{r[k]:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"
    lines = ["Pool `predictivity_seeds` finals with untrained languages (rq06's rule-2 exception for the swap targets "
             "only), seed 1904, sizes 90M-1.7B, accuracy-scored `auto` parent tasks gated per size, per-language BPB as "
             "-100 ln BPB. Regenerate with `python analysis/rq06_language_transfer/review3_language_effects.py --finals "
             "FINALS` (FINALS: `finals(ladder_frame('predictivity_seeds', untrained=True))`, built by the driver).", ""]
    lines.append("**Own-share elasticity (A vs AT3, L15/30/50, deep; bootstrap over (language, L) rows).** " + "; ".join(
        f"{METRICS[r.metric]}: {r.slope_per_ln_share:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}] per unit ln share "
        f"({r.n_languages} languages), English at a fixed share {r.english_delta:+.2f}" for r in el.itertuples()) + ".")
    lines.append("")
    rows = [[r.metric, r.ladder, r.step, r.languages, r.n_languages, ci(r._asdict()),
             f"{r.adjusted:+.2f} [{r.adjusted_lo:+.2f}, {r.adjusted_hi:+.2f}]"] for r in step.itertuples()]
    lines += ["**Adding languages, per step** (mean over languages of the per-language mean over sizes of the median over its tasks; 95 % bootstrap "
              "over languages; adjusted = minus the own-share part):", "",
              md_table(["metric", "ladder", "step", "languages", "n", "change", "share-adjusted"], rows), ""]
    g = grp[grp["value"] == "effect"]
    lines.append("**Entry to L50 by group (deep, non-English, bootstrap over languages).** " + "; ".join(
        f"{r.metric} {r.group} {r.mean:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}] (n={r.n_languages}"
        + (", too few to read)" if not r.readable else ")") for r in g.itertuples()) + ".")
    lines.append("")
    s = ps[(ps["ladder"] == "deep") & (ps["swap"] == "all swaps")].sort_values(["population", "metric", "relation", "targets_script"])
    rows = [[r.population, r.metric, r.relation, r.targets_script, r.n_targets, ci(r._asdict()), fmt(r.share_positive),
             "" if r.readable else "too few to read"] for r in s.itertuples()]
    lines += ["**Partner swaps, every swap pooled** (oriented toward the related side, minus the swap's unrelated "
              "targets of the same script group; one value per target language; 95 % bootstrap over targets; "
              f"targets Latin, non-Latin or all; fewer than {MIN_READ} targets is flagged):", "",
              md_table(["population", "metric", "relation", "targets", "n", "effect", "share > 0", "note"], rows), ""]
    s = cvs[cvs["scope"].isin(["every benchmark", "common benchmarks", "BPB"])]
    rows = [[r.scope, r.population, r.model, r.term, f"{r.coef:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]", r.n_languages,
             fmt(r.corr_raw), fmt(r.corr_within), fmt(r.within_r2)] for r in s.itertuples()]
    lines += ["**Language count vs own token share** (deep, scheme A at every L plus AT3 at L15/30/50, trained languages; "
              "score per (language, size, cell) = median over the scope's tasks present in every cell; fixed effect per "
              "(language, size); coefficient per unit ln L or ln share, accuracy points or % BPB gain; 95 % bootstrap over "
              "languages; corr = correlation of ln L and ln share, raw and within (language, size)):", "",
              md_table(["scope", "population", "model", "term", "coefficient", "languages", "corr raw", "corr within",
                        "within R2"], rows), ""]
    j = bl[(bl["ladder"] == "deep") & (bl["language"] != "en")]
    lines.append("**How much of the entry to L50 change each term explains** (joint fit, every benchmark / BPB, applied to "
                 "each non-English language's ln L and ln share change; mean over languages): " + "; ".join(
                     f"{m}: observed {g['effect'].mean():+.2f}, count part {g['count_part'].mean():+.2f}, share part "
                     f"{g['share_part'].mean():+.2f} ({g['language'].nunique()} languages)" for m, g in j.groupby("metric")) + ".")
    lines.append("")
    clear = ex[ex["ci_excludes_0"] & (ex["same_sign"] == ex["n_sizes"]) & (ex["n_sizes"] == len(ANALYSIS_SIZES))]
    clear = clear.assign(az=clear["z_seed"].abs()).sort_values("az", ascending=False)
    top = clear[clear["contrast"].str.startswith("swap") & (clear["side"] != 0)].drop_duplicates(["task"]).head(10)
    rows = [[r.contrast.removeprefix("swap: "), r.benchmark, r.language, r.relation, ci(r._asdict()),
             fmt(r.at_reference), fmt(r.z_seed, 1)] for r in top.itertuples()]
    lines += ["**Clearest single partner examples** (accuracy points, X minus Y, mean over the six sizes with its 95 % t "
              "interval, every size the same sign, ranked by z against seed noise; one row per task):", "",
              md_table(["swap", "benchmark", "target", "relation to X or Y", "X - Y", "at 1.7B", "z"], rows), ""]
    top = clear[clear["contrast"].str.startswith("add") & (clear["language"] != "en")].drop_duplicates(["task"]).head(8)
    rows = [[r.contrast.removeprefix("add: "), r.benchmark, r.language, ci(r._asdict()), fmt(r.at_reference),
             fmt(r.z_seed, 1)] for r in top.itertuples()]
    lines += ["**Clearest single adding-languages examples, non-English** (same reading):", "",
              md_table(["step", "benchmark", "language", "change", "at 1.7B", "z"], rows), ""]
    s = sl[(sl["filter"] == "every effect") & (sl["languages_script"] == "all")]
    lines.append("**Small vs large (sign agreement with 1.7B, every effect).** " + "; ".join(
        f"{r.kind} {r.metric} {r.size} {r.sign_agreement:.2f} [{r.lo:.2f}, {r.hi:.2f}]" for r in s.itertuples()) + ".")
    s = sl[(sl["filter"] != "every effect") & (sl["languages_script"] == "all")]
    lines.append("")
    lines.append("**Small vs large, 1.7B effect beyond seed noise.** " + "; ".join(
        f"{r.kind} {r.metric} {r.size} {r.sign_agreement:.2f} [{r.lo:.2f}, {r.hi:.2f}] (n={r.n})" for r in s.itertuples()) + ".")
    s = sl[(sl["filter"] != "every effect") & (sl["languages_script"] != "all") & (sl["kind"] == "partner swap")]
    lines.append("")
    lines.append("**Small vs large by target script (partner swaps, beyond seed noise).** " + "; ".join(
        f"{r.languages_script} {r.metric} {r.size} {r.sign_agreement:.2f} [{r.lo:.2f}, {r.hi:.2f}] "
        f"(n={r.n}, {r.n_languages} languages)" for r in s.itertuples()) + ".")
    lines += ["", "Figures: [by language](pretraining/predictivity_seeds/review3/review3_add_languages_by_language.png) · "
              "[partner effects](pretraining/predictivity_seeds/review3/review3_partner_effects.png) · "
              "[small vs large](pretraining/predictivity_seeds/review3/review3_small_vs_large.png); per benchmark: "
              "`review3_by_benchmark.csv` ({} rows), every example: `review3_examples.csv`.".format(len(bb))]
    replace_block(README, "review3-language-effects", "\n".join(lines), GENERATOR)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--finals", type=Path, required=True,
                    help="pickle of finals(ladder_frame('predictivity_seeds', untrained=True))")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print("!!! RULE 2: the partner-swap targets are untrained languages (rq06's exception); the adding-languages "
          "reading keeps trained languages only.")
    d = load(args.finals)
    sh, sig = shares(), seed_sigma(d)
    el = elasticity(d, sh)
    el.to_csv(OUT / "review3_own_share_elasticity.csv", index=False)
    add = add_languages(d, sh, el)
    add.to_csv(OUT / "review3_add_languages.csv", index=False)
    cvs, cvs_lang = count_vs_share(cvs_frame(d, sh))
    cvs.to_csv(OUT / "review3_count_vs_share.csv", index=False)
    cvs_lang.to_csv(OUT / "review3_count_vs_share_by_language.csv", index=False)
    bl = curse_parts(by_language(add, sig), cvs)
    bl.to_csv(OUT / "review3_add_languages_by_language.csv", index=False)
    step = by_step(add)
    step.to_csv(OUT / "review3_add_languages_by_step.csv", index=False)
    grp = by_group(bl)
    grp.to_csv(OUT / "review3_add_languages_by_group.csv", index=False)
    p = partners(d, sh, el)
    pt = partner_targets(p, sig)
    pt.to_csv(OUT / "review3_partner_by_target.csv", index=False)
    ps = partner_summary(pt)
    ps.to_csv(OUT / "review3_partner_effects.csv", index=False)
    ps[(ps["ladder"] == "deep") & (ps["population"] == "untrained") & (ps["targets_script"] == "all")].to_csv(
        OUT / "review3_partner_effects_paper.csv", index=False)
    ex = examples(add, p, sig)
    ex.to_csv(OUT / "review3_examples.csv", index=False)
    bb = by_benchmark(add, p)
    bb.to_csv(OUT / "review3_by_benchmark.csv", index=False)
    sl = small_vs_large(add, p, sig)
    sl.to_csv(OUT / "review3_small_vs_large.csv", index=False)
    tl = task_level(ex)
    tl.to_csv(OUT / "review3_task_level_summary.csv", index=False)
    for paper in (False, True):
        fig_partner_heat(ps, paper)
        fig_examples_heat(ex, add, p, paper)
        fig_count_share_heat(cvs, paper)
    fig_benchmark_heat(bb)
    fig_by_language(bl)
    fig_partners(ps, paper=False)
    fig_partners(ps, paper=True)
    fig_small_vs_large(sl)
    readme(el, step, grp, ps, ex, sl, bb, cvs, cvs_lang, bl)


if __name__ == "__main__":
    main()
