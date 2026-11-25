"""ARR rebuttal (z9kP Q3): how sensitive are the findings to benchmark coverage and to low-resource languages?

On the mono-axis DA-size table against 1.7B (proxies 90M-1B, rule 1 at the
proxy and the reference, rule 5 per task and size):

1. By language resource tier (`language_tier.tier_of_language`: the smallest
   scheme-A list that trains the language; L8 = the eight highest-resource
   languages incl. English, L50 = the twenty the L50 mixture alone trains), with
   each tier's benchmark coverage: languages, gated benchmark families per
   language, tasks.
2. Per-language BPB by tier: BPB exists for every trained language, so it
   reads the low-resource languages without any benchmark-coverage gap.
3. Coverage: languages with at least five gated benchmark families against
   the rest (twins count with their original, `grids.base`); the macro mean over languages (each language weighs the same)
   against the pooled mean (each decision weighs the same).
4. Leave-one-benchmark-family-out: the pooled accuracy DA with each family
   dropped in turn, and its CI from a bootstrap over benchmark families (which
   benchmarks exist is the resampled unit).

95 % CIs: two-way cluster bootstrap over tasks and design pairs (1, 2, 3), over
languages (the macro mean), over benchmark families (4).

Writes review2/coverage_by_tier.csv, coverage_subsets.csv, coverage_lofo.csv, coverage.png (+ .csv).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.rq02_decision_accuracy.review2_common import (  # noqa: E402
    SCORINGS, Boot, ci, load_finals, out_dir, pair_table)
from analysis.rq02_decision_accuracy.language_tier import TIERS, tier_of_language  # noqa: E402
from analysis import grids as G  # noqa: E402
from analysis.utils import TARGET_SIZE  # noqa: E402


def main():
    out = out_dir(__file__)
    t = pair_table(load_finals("predictivity"))
    tier = tier_of_language()
    t["tier"] = t["language"].map(tier)
    t = t.dropna(subset=["tier"]).reset_index(drop=True)
    t["benchmark"] = t["benchmark"].map(G.base)            # a twin (rf_, rfgm_) counts with its original
    # coverage: gated accuracy benchmark families per language at the reference
    acc = t[t["scoring"] == "acc"].drop_duplicates("task")
    fams = acc.groupby("language")["benchmark"].nunique()
    t["n_families"] = t["language"].map(fams).fillna(0)

    rows = []
    for sc in SCORINGS:
        s = t[t["scoring"] == sc].reset_index(drop=True)
        b = Boot(s)
        for tr in TIERS:
            sel = (s["tier"] == tr).to_numpy()
            if sel.sum() == 0:
                continue
            langs = s.loc[sel, "language"].unique()
            rows.append({"scoring": sc, "tier": tr, "n_languages": len(langs), "n_tasks": s.loc[sel, "task"].nunique(),
                         "families_per_language": fams.reindex(langs).fillna(0).mean(),
                         "n_decisions": int(sel.sum())} | ci(*b.ratio(sel, "agree")))
        p8, d8 = b.ratio((s["tier"] == "L8").to_numpy(), "agree")
        p50, d50 = b.ratio((s["tier"] == "L50").to_numpy(), "agree")
        if (s["tier"] == "L50").any():
            rows.append({"scoring": sc, "tier": "L50 minus L8"} | ci(p50 - p8, d50 - d8))
    by_tier = pd.DataFrame(rows)
    by_tier.to_csv(out / "coverage_by_tier.csv", index=False)

    srows = []
    for sc in ["acc", "bbpb"]:
        s = t[t["scoring"] == sc].reset_index(drop=True)
        b = Boot(s)
        allp = b.ratio(np.ones(len(s), bool), "agree")
        srows.append({"scoring": sc, "subset": "all (pooled over decisions)", "n_languages": s["language"].nunique(),
                      "n_tasks": s["task"].nunique()} | ci(*allp))
        for name, sel in [(">= 5 benchmark families", s["n_families"] >= 5), ("< 5 benchmark families", s["n_families"] < 5),
                          ("English only", s["language"] == "en"), ("without English", s["language"] != "en")]:
            sel = sel.to_numpy()
            srows.append({"scoring": sc, "subset": name, "n_languages": s.loc[sel, "language"].nunique(),
                          "n_tasks": s.loc[sel, "task"].nunique()} | ci(*b.ratio(sel, "agree")))
        n_l = s.groupby("language")["agree"].transform("size")
        bl = Boot(s.assign(w=1 / n_l, aw=s["agree"] / n_l), clusters=("language",))
        srows.append({"scoring": sc, "subset": "macro over languages", "n_languages": s["language"].nunique(),
                      "n_tasks": s["task"].nunique()} | ci(*bl.ratio(np.ones(len(s), bool), "aw", "w")))
    subsets = pd.DataFrame(srows)
    subsets.to_csv(out / "coverage_subsets.csv", index=False)

    s = t[t["scoring"] == "acc"].reset_index(drop=True)
    lofo = [{"dropped": fam, "n_tasks": s.loc[s["benchmark"] != fam, "task"].nunique(),
             "da": s.loc[s["benchmark"] != fam, "agree"].mean()} for fam in sorted(s["benchmark"].unique())]
    lofo = pd.DataFrame(lofo)
    bf = Boot(s, clusters=("benchmark",))
    full = ci(*bf.ratio(np.ones(len(s), bool), "agree"))
    lofo = pd.concat([lofo, pd.DataFrame([{"dropped": "(none, family-cluster CI)", "da": full["est"],
                                           "lo": full["lo"], "hi": full["hi"]}])], ignore_index=True)
    lofo.to_csv(out / "coverage_lofo.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 30)
    for name, d in [("by tier", by_tier), ("subsets", subsets), ("leave one family out", lofo)]:
        print(f"== {name}\n{d.round(3).to_string()}")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for i, sc in enumerate(SCORINGS):
        g = by_tier[by_tier["scoring"] == sc].set_index("tier").reindex(TIERS)
        ax.errorbar(np.arange(len(TIERS)) + (i - 1) * 0.1, g["est"], yerr=[g["est"] - g["lo"], g["hi"] - g["est"]],
                    marker="o", ms=4, capsize=2, label=SCORINGS[sc])
    ax.axhline(0.5, color="grey", lw=0.8, ls=":")
    ax.set_xticks(range(len(TIERS)), ["L8 (high)", "L15", "L30", "L50 (low)"])
    ax.set_xlabel("Language resource tier")
    ax.set_ylabel(f"DA-size against {TARGET_SIZE}")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "coverage.png", dpi=150)
    by_tier.to_csv(out / "coverage.csv", index=False)                                  # rule 12
    plt.close(fig)


if __name__ == "__main__":
    main()
