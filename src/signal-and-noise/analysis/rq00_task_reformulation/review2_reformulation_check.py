"""ARR rebuttal (Uas1 comment): a systematic check, in every language, that the reformulations keep the items' meaning.

The two benchmarks with a model-based (LLM-RF, `rfgm_`) rewrite, Belebele and
INCLUDE, are read in all their languages, not the six inspected by hand.

1. No answer leakage. A rewrite that gave the answer away would be solved
   without knowing the language. From the gate's run table (rule 1's Wilson
   test per run, `above_random_runs.csv`, which also scores languages outside a
   run's mixture), the share of runs above chance on languages the run was
   never trained on (English-only runs included), per format. Rule 2
   exception, on purpose: this is a no-exposure baseline, read from the gate's
   own table and never pooled into a ladder number.
2. Same construct. Per (language, size), the Spearman rho across the
   seed-1904 families between the programmatic (RF) and the model-based
   (LLM-RF) version of a benchmark, against the rho between two DIFFERENT
   benchmarks of the same language (RF Belebele vs RF INCLUDE): a rewrite that
   changed what is measured would correlate no better than another benchmark.
3. Uniform across languages. The LLM-RF minus RF accuracy gap per language
   resource tier (`language_tier.tier_of_language`); a rewrite that degraded
   in low-resource languages would shrink or flip the gap there.

4. No-exposure floor of the cloze gate. For every cloze task (the `rf_` /
   `rfgm_` twins and the originals without a letter-format twin), the mean
   score of the English-only (L1) runs on that non-English language, against
   1/n (`task_chance`), and the share of those runs the gate's Wilson test
   puts above chance. A cloze task the English-only runs pass has a floor
   above 1/n that does not need the language. Rule 2 exception, as in (1).

Rule 1 in (2) and (3): both readings are written, labelled in a `gate` column
("both above chance" at the cell's size, the one to quote, and "ungated").

95 % CIs: bootstrap over languages (1,000 draws).

Writes review2/reformulation_leakage.csv, reformulation_consistency.csv, reformulation_gap_by_tier.csv,
reformulation_no_exposure_floor.csv, reformulation_no_exposure_summary.csv (Belebele and INCLUDE rows of (4), with CIs).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.rq02_decision_accuracy.review2_common import PROXIES, Boot, ci, load_finals, out_dir  # noqa: E402
from analysis.rq02_decision_accuracy.language_tier import TIERS, tier_of_language  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import GATE_DIR  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import load_mask, task_chance  # noqa: E402
from analysis.utils import (  # noqa: E402
    GRID_SEED, MIN_PAIRS, TARGET_SIZE, assign_language, auto_tasks, benchmark_family, languages_only, parents_only,
    passes_gate, variant)

BENCH = {"belebele": "Belebele", "include_base_44": "INCLUDE"}
FORMATS = {"": "original", "rf_": "RF", "rfgm_": "LLM-RF"}


def split(task: str):
    for pre in ("rfgm_", "rf_", ""):
        for b in BENCH:
            if task.startswith(pre + b + "_"):
                return b, FORMATS[pre]
    return None, None


def boot_lang(d: pd.DataFrame, num: str, den: str | None = None) -> dict:
    d = d.reset_index(drop=True)
    return ci(*Boot(d, clusters=("language",)).ratio(np.ones(len(d), bool), num, den))


def leakage() -> pd.DataFrame:
    r = pd.read_csv(GATE_DIR / "pretraining" / "predictivity" / "above_random_runs.csv")
    r[["bench", "format"]] = r["task"].map(split).tolist()
    r = r.dropna(subset=["bench"])
    r["language"] = r["task"].map(assign_language)
    r = r[r["language"] != "en"]
    # one population: the languages that have all three formats
    full = r.groupby(["bench", "language"])["format"].transform("nunique") == len(FORMATS)
    r = r[full]
    rows = []
    for (b, f, tr, size), g in r.groupby(["bench", "format", "trained", "bucket"]):
        rows.append({"benchmark": BENCH[b], "format": f, "exposure": "trained" if tr else "never trained", "size": size,
                     "n_languages": g["language"].nunique(), "n_runs": len(g)} | boot_lang(g, "above"))
    # LLM-RF minus RF on the same (run, language): does the model rewrite leak more than the programmatic one?
    w = r.pivot_table(index=["bench", "trained", "bucket", "model", "language"], columns="format", values="above",
                      aggfunc="first")
    w = (w["LLM-RF"] - w["RF"]).dropna().rename("diff").reset_index()
    for (b, tr, size), g in w.groupby(["bench", "trained", "bucket"]):
        rows.append({"benchmark": BENCH[b], "format": "LLM-RF minus RF (same runs)",
                     "exposure": "trained" if tr else "never trained", "size": size,
                     "n_languages": g["language"].nunique(), "n_runs": len(g)} | boot_lang(g, "diff"))
    return pd.DataFrame(rows)


def gated(f: pd.DataFrame, mask) -> pd.DataFrame:
    """The rows of `f` whose task is above chance at the row's size (rule 1)."""
    ok = pd.Series(True, index=f.index)
    for size, g in f.groupby("size"):
        ok[g.index] = passes_gate(mask, g["task"], size).to_numpy()
    return f[ok]


def consistency(fin: pd.DataFrame, mask) -> pd.DataFrame:
    """Both readings, labelled in `gate`: "both above chance" keeps a (language, size) cell only
    where both tasks of the comparison pass rule 1 at that size (a rho between two at-chance
    scores is a rho between noises, which biases the same-construct rho toward 0); "ungated"
    keeps every cell, as round 2 reported it."""
    f = fin[(fin["seed"] == GRID_SEED) & fin["size"].isin(PROXIES + [TARGET_SIZE]) & (fin["scoring"] == "acc")]
    f = f.assign(**dict(zip(["bench", "format"], zip(*f["task"].map(split)))))
    f = f.dropna(subset=["bench"]).assign(language=lambda d: d["task"].map(assign_language))
    return pd.concat([_consistency(f).assign(gate="ungated"), _consistency(gated(f, mask)).assign(gate="both above chance")],
                     ignore_index=True)


def _consistency(f: pd.DataFrame) -> pd.DataFrame:
    w = f.pivot_table(index=["language", "size", "family"], columns=["bench", "format"], values="primary_score",
                      aggfunc="first")
    comps = {"Belebele RF vs LLM-RF": (("belebele", "RF"), ("belebele", "LLM-RF")),
             "INCLUDE RF vs LLM-RF": (("include_base_44", "RF"), ("include_base_44", "LLM-RF")),
             "Belebele RF vs INCLUDE RF (different benchmarks)": (("belebele", "RF"), ("include_base_44", "RF"))}
    rows = []
    for name, (a, b) in comps.items():
        if a not in w.columns or b not in w.columns:
            continue
        for (lang, size), g in w[[a, b]].dropna().groupby(level=["language", "size"]):
            if len(g) >= MIN_PAIRS + 1 and g[a].nunique() > 1 and g[b].nunique() > 1:
                rows.append({"comparison": name, "language": lang, "size": size, "n_families": len(g),
                             "rho": spearmanr(g[a], g[b]).statistic})
    per = pd.DataFrame(rows)
    out = []
    for name, g in per.groupby("comparison"):
        lang = g.groupby("language")["rho"].mean().rename("rho").reset_index()       # one value per language
        out.append({"comparison": name, "n_languages": len(lang), "n_cells": len(g)} | boot_lang(lang, "rho"))
    # the paired difference on the languages that have both
    pv = per.groupby(["comparison", "language"])["rho"].mean().unstack(0)
    for same in ["Belebele RF vs LLM-RF", "INCLUDE RF vs LLM-RF"]:
        other = "Belebele RF vs INCLUDE RF (different benchmarks)"
        if same in pv and other in pv:
            d = (pv[same] - pv[other]).dropna().rename("diff").reset_index()
            out.append({"comparison": f"[{same}] minus [different benchmarks]", "n_languages": len(d)} | boot_lang(d, "diff"))
    return pd.DataFrame(out)


def gap_by_tier(fin: pd.DataFrame, mask) -> pd.DataFrame:
    """`gate` as in `consistency`: "both above chance" keeps a language only where RF and LLM-RF
    both pass rule 1 at 1.7B."""
    f = fin[(fin["seed"] == GRID_SEED) & (fin["size"] == TARGET_SIZE) & (fin["scoring"] == "acc")]
    f = f.assign(**dict(zip(["bench", "format"], zip(*f["task"].map(split)))))
    f = f.dropna(subset=["bench"]).assign(language=lambda d: d["task"].map(assign_language))
    return pd.concat([_gap_by_tier(f).assign(gate="ungated"), _gap_by_tier(gated(f, mask)).assign(gate="both above chance")],
                     ignore_index=True)


def _gap_by_tier(f: pd.DataFrame) -> pd.DataFrame:
    w = f.pivot_table(index=["bench", "language", "family"], columns="format", values="primary_score", aggfunc="first")
    w = (w["LLM-RF"] - w["RF"]).dropna().groupby(level=["bench", "language"]).mean().rename("gap").reset_index()
    w["gap"] *= 100
    w["tier"] = w["language"].map(tier_of_language())
    rows = []
    for (b, t), g in w.dropna(subset=["tier"]).groupby(["bench", "tier"]):
        rows.append({"benchmark": BENCH[b], "tier": t, "n_languages": len(g), "share_positive": (g["gap"] > 0).mean()}
                    | boot_lang(g, "gap"))
    out = pd.DataFrame(rows)
    out["tier"] = pd.Categorical(out["tier"], TIERS, ordered=True)
    return out.sort_values(["benchmark", "tier"])


def no_exposure_floor() -> pd.DataFrame:
    """Per cloze task and size: what the English-only (L1) runs score on a language
    they never saw, against uniform chance (rule 1's `task_chance`). A cloze task
    scores the options' likelihood: every `rf_` / `rfgm_` twin and every original
    without an `rf_` twin (an original with one asks for a letter and is left out).
    Rule 2 exception, as in `leakage`: read from the gate's run table only."""
    r = pd.read_csv(GATE_DIR / "pretraining" / "predictivity" / "above_random_runs.csv")
    r = parents_only(r[r["task"].isin(auto_tasks()) & r["model"].str.contains("-L1-") & ~r["trained"]])
    r = languages_only(r.assign(language=r["task"].map(assign_language)))
    r = r[(r["language"] != "en") & ~r["task"].str.startswith("bbpb_")]
    tasks = set(r["task"])
    fmt = r["task"].map(lambda t: variant(t)[0])
    r = r[(fmt != "original") | ~r["task"].map(lambda t: "rf_" + t in tasks)]
    r = r.assign(chance=r["task"].map(task_chance)).dropna(subset=["chance"])
    g = r.groupby(["task", "bucket"]).agg(benchmark=("task", lambda t: benchmark_family(t.iloc[0])),
                                         language=("language", "first"), n_runs=("model", "size"),
                                         chance=("chance", "first"), mean_score=("score", "mean"),
                                         min_score=("score", "min"), share_runs_above=("above", "mean")).reset_index()
    g["margin"] = g["mean_score"] - g["chance"]
    g["size"] = pd.Categorical(g.pop("bucket"), PROXIES + [TARGET_SIZE], ordered=True)
    return g.sort_values(["benchmark", "task", "size"])


def floor_summary(fl: pd.DataFrame) -> pd.DataFrame:
    """Belebele and INCLUDE rows of the floor, per (benchmark, format, size): the English-only
    run's margin over chance (points) and the share of languages it passes, and the LLM-RF
    minus RF score on the same language. The floor's run table scores one English-only run per
    size on non-English tasks (the deep L1 cell, `n_runs` = 1), so the CI resamples languages
    and says nothing about run-to-run variation."""
    f = fl.assign(**dict(zip(["bench", "format"], zip(*fl["task"].map(split))))).dropna(subset=["bench"])
    f = f.assign(margin=f["margin"] * 100, score=f["mean_score"] * 100).reset_index(drop=True)
    rows = []
    for (b, fm, size), g in f.groupby(["bench", "format", "size"], observed=True):
        rows.append({"benchmark": BENCH[b], "format": fm, "size": size, "n_languages": g["language"].nunique(),
                     "share_above": g["share_runs_above"].mean()} | boot_lang(g, "margin"))
    w = f.pivot_table(index=["bench", "size", "language"], columns="format", values="score", aggfunc="first", observed=True)
    w = (w["LLM-RF"] - w["RF"]).dropna().rename("diff").reset_index()
    for (b, size), g in w.groupby(["bench", "size"], observed=True):
        rows.append({"benchmark": BENCH[b], "format": "LLM-RF minus RF (score, points)", "size": size,
                     "n_languages": g["language"].nunique()} | boot_lang(g, "diff"))
    return pd.DataFrame(rows)


def main():
    out = out_dir(__file__)
    fin = load_finals("predictivity")
    mask = load_mask("predictivity")
    lk, co, gp, fl = leakage(), consistency(fin, mask), gap_by_tier(fin, mask), no_exposure_floor()
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("== no-exposure floor at 1.7B, per benchmark (mean over its tasks)")
    print(fl[fl["size"] == TARGET_SIZE].groupby("benchmark")[["chance", "mean_score", "margin", "share_runs_above"]]
          .mean().join(fl[fl["size"] == TARGET_SIZE].groupby("benchmark")["task"].nunique()).round(3).to_string())
    for name, d in [("leakage", lk), ("consistency", co), ("gap_by_tier", gp), ("no_exposure_floor", fl),
                    ("no_exposure_summary", floor_summary(fl))]:
        d.to_csv(out / f"reformulation_{name}.csv", index=False)
        print(f"== {name}\n{d.round(3).to_string()}")


if __name__ == "__main__":
    main()
