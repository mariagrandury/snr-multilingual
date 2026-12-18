"""Shared pieces of the review3 checks: why do English-only runs pass LLM-RF Belebele?

The items are the 1,770 Belebele rewrites the LLM judge read (`../llm_judge/prod_results.json`, 30 per
language-script variant, 59 variants): each carries the original passage, question and options (what RF scores)
and the Gemini rewrite's stem and options (what LLM-RF scores). The full production JSONLs live on capstor only
(`rf-data/rfgm/`, never published: they hold the gold labels), so every check here reads this sample.

Rule 2 exception, on purpose (as in rq06 and `../review2_reformulation_check.py`): the question is what a run
scores on languages it was NEVER trained on, so these are no-exposure readings, never pooled into a ladder number.

The unit of every bootstrap is the Belebele task (language-script variant, e.g. `arb_Arab` and `arb_Latn` are two),
1,000 draws, through `review2_common.Boot`; English (`eng_Latn`) is reported apart and kept out of the
non-English means.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from analysis.rq02_decision_accuracy.review2_common import Boot, ci  # noqa: E402

JUDGED = HERE.parent / "llm_judge" / "prod_results.json"
# Latin-script Belebele variants whose language is natively written in Latin (`../llm_judge/build_batches.py`);
# the other `_Latn` variants are romanisations (Arabic, Bengali, Hindi, Nepali, Urdu).
NATIVE_LATN = {"als", "cat", "ces", "dan", "deu", "eng", "est", "fin", "fra", "hrv", "hun", "ind", "ita", "lit", "lvs",
               "nld", "nob", "pol", "por", "ron", "slk", "slv", "spa", "swe", "tur", "vie", "zsm", "eus", "azj"}


def script_group(variant: str) -> str:
    """`arb_Arab` -> 'non-Latin', `spa_Latn` -> 'Latin (native)', `hin_Latn` -> 'Latin (romanised)'."""
    iso, script = variant.split("_")[:2]
    if script != "Latn":
        return "non-Latin"
    return "Latin (native)" if iso in NATIVE_LATN else "Latin (romanised)"


def items() -> pd.DataFrame:
    """One row per judged Belebele rewrite: variant, id, gold, judge score and the RF / LLM-RF prompts."""
    rows = [x for x in json.load(open(JUDGED)) if x["kind"] == "rewrite" and x["task"].startswith("belebele_")]
    d = pd.DataFrame(rows)
    d["variant"] = d["task"].str.removeprefix("belebele_")
    d["script"] = d["variant"].map(script_group)
    return d


def boot_mean(d: pd.DataFrame, col: str, cluster: str = "variant") -> dict:
    """Mean of `col` with a 95 % CI, resampling `cluster` (rows when only one variant is left)."""
    d = d.dropna(subset=[col]).reset_index(drop=True)
    if d[cluster].nunique() == 1:  # one variant (English alone): resample its rows instead
        d, cluster = d.assign(row=d.index), "row"
    return {"n_variants": d["variant"].nunique(), "n_rows": len(d)} | ci(
        *Boot(d, clusters=(cluster,)).ratio(np.ones(len(d), bool), col))


def by_script(d: pd.DataFrame, cols: list[str], keys: list[str] | None = None) -> pd.DataFrame:
    """`boot_mean` of every column, over non-English variants and per script group (plus English alone)."""
    out = []
    groups = [("non-English", d[d["variant"] != "eng_Latn"]), ("English", d[d["variant"] == "eng_Latn"])]
    groups += [(s, g[g["variant"] != "eng_Latn"]) for s, g in d.groupby("script")]
    for name, g in groups:
        for k, gg in (g.groupby(keys) if keys else [((), g)]):
            k = k if isinstance(k, tuple) else (k,)
            for c in cols:
                out.append(dict(zip(keys or [], k)) | {"group": name, "quantity": c} | boot_mean(gg, c))
    return pd.DataFrame(out)
