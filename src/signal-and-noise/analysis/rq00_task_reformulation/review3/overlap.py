"""Check (a): can LLM-RF Belebele be solved by matching options against the passage?

For each judged item (common.items) and each formulation, the overlap of every option with the passage, on
text normalised by NFKC, casefold and punctuation removal:

- `c3`: share of the option's character 3-grams found in the passage (works for every script; an option shorter
  than three characters scores 1 if it is a substring of the passage),
- `tok`: share of the option's whitespace tokens found in the passage (NaN for zho/jpn/tha, no spaces),
- `lcs`: longest common substring with the passage, as a share of the option's length,
- `num`: share of the option's digit tokens found in the passage (NaN when the option has none).

Formulations: RF = the original Belebele options (what `rf_belebele` scores), LLM-RF = the Gemini rewrite's
options (`rfgm_belebele`). Per item: the gold-minus-distractor gap of each feature (gold minus the mean of the
three distractors) and the accuracy of the heuristic "pick the option with the highest `c3`" (`lcs` too),
ties split evenly. Chance is 0.25.

Writes review3/overlap_items.csv (one row per item x formulation x option), overlap_summary.csv (per-item means
with 95 % CIs, bootstrap over the 58 non-English language-script variants, by script group) and
overlap_by_variant.csv (per variant, for check (d)).

    python analysis/rq00_task_reformulation/review3/overlap.py
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

from common import HERE, by_script, items

FEATURES = ["c3", "tok", "lcs", "num"]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    s = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in s)
    return re.sub(r"\s+", " ", s).strip()


def grams(s: str, n: int = 3) -> set:
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def features(passage: str, option: str) -> dict:
    p, o = norm(passage), norm(option)
    pg, og = grams(p), grams(o)
    pt, ot = set(p.split()), o.split()
    nums = [t for t in ot if any(c.isdigit() for c in t)]
    m = SequenceMatcher(None, p, o, autojunk=False).find_longest_match(0, len(p), 0, len(o))
    return {"c3": len(og & pg) / len(og) if og else float(bool(o) and o in p),  # < 3 chars: is it a substring
            "tok": np.mean([t in pt for t in ot]) if len(ot) > 1 else np.nan,
            "lcs": m.size / len(o) if o else np.nan,
            "num": np.mean([t in pt for t in nums]) if nums else np.nan,
            "len": len(o)}


def pick_acc(v: np.ndarray, gold: int) -> float:
    """Accuracy of argmax(v), ties split evenly."""
    best = np.flatnonzero(v == np.nanmax(v))
    return float(gold in best) / len(best)


def main():
    d = items()
    rows, per_item = [], []
    for _, x in d.iterrows():
        for fmt, opts in (("RF", x["a_options"]), ("LLM-RF", x["b_options"])):
            f = pd.DataFrame([features(x["a_passage"], o) for o in opts])
            f = f.assign(variant=x["variant"], script=x["script"], id=x["id"], format=fmt, option=range(len(opts)),
                         gold=f.index == x["gold"])
            rows.append(f)
            g, rest = f[f["gold"]], f[~f["gold"]]
            rec = {"variant": x["variant"], "script": x["script"], "id": x["id"], "format": fmt,
                   "judge_score": x["score"], "pick_c3": pick_acc(f["c3"].to_numpy(), x["gold"]),
                   "pick_lcs": pick_acc(f["lcs"].to_numpy(), x["gold"]),
                   "gold_c3_max": float(f["c3"].iloc[x["gold"]] == f["c3"].max()),
                   "pick_longest": pick_acc(f["len"].to_numpy(), x["gold"])}
            for c in FEATURES + ["len"]:
                rec[f"gap_{c}"] = g[c].iloc[0] - rest[c].mean() if rest[c].notna().any() and g[c].notna().all() else np.nan
                rec[f"gold_{c}"], rec[f"dist_{c}"] = g[c].iloc[0], rest[c].mean()
            per_item.append(rec)
    opt = pd.concat(rows, ignore_index=True)
    it = pd.DataFrame(per_item)
    # paired: LLM-RF minus RF on the same item
    w = it.pivot_table(index=["variant", "script", "id"], columns="format",
                       values=["pick_c3", "pick_lcs", "gap_c3", "gap_lcs", "gold_c3", "dist_c3"])
    diff = (w.xs("LLM-RF", axis=1, level=1) - w.xs("RF", axis=1, level=1)).reset_index()
    diff["format"] = "LLM-RF minus RF"
    cols = ["pick_c3", "pick_lcs", "pick_longest", "gold_c3_max"] + [f"{p}_{c}" for c in FEATURES + ["len"] for p in ("gap", "gold", "dist")]
    summ = pd.concat([by_script(it, cols, ["format"]),
                      by_script(diff, ["pick_c3", "pick_lcs", "gap_c3", "gap_lcs", "gold_c3", "dist_c3"], ["format"])])
    out = HERE
    opt.to_csv(out / "overlap_items.csv", index=False)
    summ.to_csv(out / "overlap_summary.csv", index=False)
    it.groupby(["variant", "script", "format"])[["pick_c3", "pick_lcs", "gap_c3", "gap_lcs"]].mean().reset_index() \
        .to_csv(out / "overlap_by_variant.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 400)
    show = summ[summ["quantity"].isin(["pick_c3", "pick_lcs", "pick_longest", "gap_c3", "gap_lcs", "gap_tok", "gap_num",
                                       "gold_c3", "dist_c3", "gap_len"])]
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
