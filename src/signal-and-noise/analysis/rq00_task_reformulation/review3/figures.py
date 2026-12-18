"""Figures and the language-task table of the review3 checks (run after overlap.py, floor_by_script.py,
explain_floor.py and score_proxy.py; each figure has its CSV beside it, rule 12).

- floor_by_variant.csv / .png: one row per non-English Belebele task (language-script variant): the English-only
  (L1 deep, seed 1904) run's margin over chance at 1.7B on LLM-RF and RF and their difference, whether the gate's
  Wilson test passes it, the max-overlap heuristic's margin (30 judged items), and the bBPB (gold bits per byte)
  of a run TRAINED on the variant (1.7B L50 deep, final checkpoint, `rq08_subset_selection/bench_bpb.csv`).
  The L1 runs have no bBPB on a non-English task: the per-item store keeps trained tasks only (rule 2).
- floor_by_script.png: the floor by script group and size (CIs over variants).
- overlap_summary.png: the heuristic and the gold-minus-distractor overlap gap, by script group.
- proxy_summary_<model>.png: the stand-in model's margin by context and formulation.
- english_only_floor_belebele_paper.png: the proposed paper figure (bare, rule 18).

    python analysis/rq00_task_reformulation/review3/figures.py [--model SmolLM2-135M]
"""
from __future__ import annotations

import argparse
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import HERE, script_group
from floor_by_script import FAMILY, FLOOR

sys.path.insert(0, str(HERE.parents[2]))
from analysis import style  # noqa: E402

BBPB = HERE.parents[1] / "rq08_subset_selection" / "bench_bpb.csv"
SUMMARY2 = HERE.parent / "pretraining" / "predictivity" / "review2" / "reformulation_no_exposure_summary.csv"
GROUPS = ["non-English", "Latin (native)", "Latin (romanised)", "non-Latin"]
TRAINED = "lm-1.7B-L50-deep-seed1904"


def cell(r) -> str:
    return f"{r['est']:.1f}\n[{r['lo']:.1f}, {r['hi']:.1f}]"


def heat(ax, est: pd.DataFrame, txt: pd.DataFrame, cmap=style.DIV, center=0.0):
    v = np.nanmax(np.abs(est.to_numpy() - center))
    ax.imshow(est.to_numpy(float), cmap=cmap, vmin=center - v, vmax=center + v, aspect="auto")
    for i in range(est.shape[0]):
        for j in range(est.shape[1]):
            ax.text(j, i, txt.iat[i, j], ha="center", va="center", fontsize=6.5)
    ax.set_xticks(range(est.shape[1]), est.columns, fontsize=7)
    ax.set_yticks(range(est.shape[0]), est.index, fontsize=7)


def floor_by_variant() -> pd.DataFrame:
    f = pd.read_csv(FLOOR)
    f = f[f["task"].str.match(r"^(rf|rfgm)_belebele_") & (f["size"] == "1.7B")]
    f = f.assign(format=f["task"].str.extract(r"^(rfgm|rf)_")[0].map({"rf": "RF", "rfgm": "LLM-RF"}),
                 variant=f["task"].str.replace(r"^(rfgm|rf)_belebele_", "", regex=True))
    w = f.pivot_table(index="variant", columns="format", values=["mean_score", "share_runs_above"])
    t = pd.DataFrame({"floor_llm_rf": (w["mean_score"]["LLM-RF"] - .25) * 100,
                      "floor_rf": (w["mean_score"]["RF"] - .25) * 100})
    t["floor_gain"] = t["floor_llm_rf"] - t["floor_rf"]
    t["gate_pass_llm_rf"], t["gate_pass_rf"] = w["share_runs_above"]["LLM-RF"], w["share_runs_above"]["RF"]
    h = pd.read_csv(HERE / "overlap_by_variant.csv").pivot_table(index="variant", columns="format", values=["pick_lcs", "gap_lcs"])
    t["heur_llm_rf"], t["heur_rf"] = (h["pick_lcs"]["LLM-RF"] - .25) * 100, (h["pick_lcs"]["RF"] - .25) * 100
    t["heur_gain"] = t["heur_llm_rf"] - t["heur_rf"]
    t["gap_lcs_llm_rf"], t["gap_lcs_rf"] = h["gap_lcs"]["LLM-RF"] * 100, h["gap_lcs"]["RF"] * 100
    b = pd.read_csv(BBPB)
    b = b[(b["model"] == TRAINED) & b["task"].str.match(r"^(rf|rfgm)_belebele_")]
    b = b[b["step"] == b["step"].max()]
    b = b.assign(fmt=b["task"].str.extract(r"^(rfgm|rf)_")[0], variant=b["task"].str.replace(r"^(rfgm|rf)_belebele_", "", regex=True))
    bb = b.pivot_table(index="variant", columns="fmt", values="bbpb")
    t["trained_bbpb_llm_rf"], t["trained_bbpb_rf"] = bb.get("rfgm"), bb.get("rf")
    t = t.drop(index="eng_Latn", errors="ignore").dropna(subset=["floor_llm_rf", "floor_rf"]).reset_index()
    t.insert(1, "script", t["variant"].map(script_group))
    t.insert(2, "family", t["variant"].str[:3].map(FAMILY))
    return t.sort_values(["script", "floor_llm_rf"], ascending=[True, False])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="SmolLM2-135M")
    a = ap.parse_args()
    plt.rcParams.update(style.RC)

    # 1. language-task level
    t = floor_by_variant()
    t.to_csv(HERE / "floor_by_variant.csv", index=False)
    cols = {"floor_llm_rf": "L1 floor\nLLM-RF", "floor_rf": "L1 floor\nRF", "floor_gain": "L1 gain",
            "heur_llm_rf": "Overlap pick\nLLM-RF", "heur_rf": "Overlap pick\nRF", "heur_gain": "Overlap\ngain",
            "trained_bbpb_llm_rf": "Trained bBPB\nLLM-RF", "trained_bbpb_rf": "Trained bBPB\nRF"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 13), gridspec_kw={"width_ratios": [6, 2]})
    lab = t["variant"] + "  (" + t["script"] + ")"
    e = t[list(cols)[:6]].set_axis(lab).rename(columns=cols)
    heat(axes[0], e, e.round(1).astype(str))
    bp = t[list(cols)[6:]].set_axis(lab).rename(columns=cols)
    heat(axes[1], bp, bp.round(2).astype(str), cmap=style.SEQ, center=float(np.nanmin(bp.to_numpy())))
    axes[1].set_yticks([])
    fig.suptitle("English-only floor of Belebele per language task (points over chance, 1.7B L1 deep)", fontsize=10)
    fig.text(0.5, 0.005, "L1 floor: one run, full task. Overlap pick: max-LCS heuristic on the 30 judged items "
             "(SE about 8 points). bBPB: 1.7B L50 deep, trained on the variant (the L1 runs have none off English).",
             ha="center", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.015, 1, 0.985))
    style.save(fig, HERE / "floor_by_variant.png")

    # 2. floor by script and size
    s = pd.read_csv(HERE / "floor_by_script.csv")
    s = s[s["split"].isin(["all", "script"])]
    s["group"] = s["group"].replace({"all non-English": "non-English"})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for ax, (q, name) in zip(axes, [("margin_llm", "LLM-RF floor"), ("margin_rf", "RF floor"), ("gain", "LLM-RF minus RF")]):
        g = s[s["quantity"] == q].assign(txt=lambda x: x.apply(cell, axis=1))
        est = g.pivot(index="group", columns="size", values="est").reindex(index=GROUPS, columns=style.SIZES)
        txt = g.pivot(index="group", columns="size", values="txt").reindex(index=GROUPS, columns=style.SIZES)
        heat(ax, est, txt)
        ax.set_title(name)
    fig.suptitle("English-only (L1 deep) margin over chance on non-English Belebele, points, 95 % CI over variants", fontsize=10)
    fig.tight_layout()
    style.save(fig, HERE / "floor_by_script.png")

    # 3. overlap summary
    o = pd.read_csv(HERE / "overlap_summary.csv")
    o = o[o["group"].isin(GROUPS) & o["quantity"].isin(["pick_lcs", "pick_c3", "gap_lcs", "gap_c3"])].copy()
    pick = o["quantity"].str.startswith("pick")
    o.loc[pick & (o["format"] != "LLM-RF minus RF"), ["est", "lo", "hi"]] -= 0.25
    o[["est", "lo", "hi"]] *= 100
    o["col"] = o["quantity"].map({"pick_lcs": "Pick max LCS", "pick_c3": "Pick max 3-gram",
                                  "gap_lcs": "Gold gap LCS", "gap_c3": "Gold gap 3-gram"}) + "\n" + o["format"]
    o["txt"] = o.apply(cell, axis=1)
    order = [f"{q}\n{f}" for q in ["Pick max LCS", "Pick max 3-gram", "Gold gap LCS", "Gold gap 3-gram"]
             for f in ["RF", "LLM-RF", "LLM-RF minus RF"]]
    est = o.pivot(index="group", columns="col", values="est").reindex(index=GROUPS, columns=order)
    txt = o.pivot(index="group", columns="col", values="txt").reindex(index=GROUPS, columns=order)
    fig, ax = plt.subplots(figsize=(14, 2.8))
    heat(ax, est, txt)
    ax.set_xticklabels(order, fontsize=6)
    fig.suptitle("Passage overlap of the options, 1,770 judged items. Pick: heuristic accuracy minus chance (points). "
                 "Gap: gold minus mean distractor overlap (points of option length). 95 % CI over variants", fontsize=9)
    fig.tight_layout()
    o.to_csv(HERE / "overlap_summary_figure.csv", index=False)
    style.save(fig, HERE / "overlap_summary.png")

    # 4. proxy
    p = HERE / f"proxy_summary_{a.model}.csv"
    if p.exists():
        q = pd.read_csv(p)
        q = q[(q["group"] == "non-English") & (q["quantity"].isin(["margin", "diff"]))].copy()
        q["txt"] = q.apply(cell, axis=1)
        est = q.pivot_table(index="context", columns="format", values="est", aggfunc="first")
        txt = q.pivot_table(index="context", columns="format", values="txt", aggfunc="first")
        fig, ax = plt.subplots(figsize=(6.5, 4))
        heat(ax, est, txt.reindex_like(est))
        n = q["n_variants"].max()
        fig.suptitle(f"{a.model} on Belebele, non-English ({n} variants): accuracy minus chance (points) and paired "
                     "differences, 95 % CI over variants", fontsize=8)
        fig.tight_layout()
        style.save(fig, HERE / f"proxy_summary_{a.model}.png")

    # 5. proposed paper figure
    r = pd.read_csv(SUMMARY2)
    r = r[r["format"].isin(["LLM-RF", "RF"])]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), gridspec_kw={"width_ratios": [3, 2]})
    x = np.arange(len(style.SIZES))
    for (b, fm), c, ls in [(("Belebele", "LLM-RF"), style.SERIES[0], "-"), (("Belebele", "RF"), style.SERIES[0], "--"),
                           (("INCLUDE", "LLM-RF"), style.SERIES[1], "-"), (("INCLUDE", "RF"), style.SERIES[1], "--")]:
        g = r[(r["benchmark"] == b) & (r["format"] == fm)].set_index("size").reindex(style.SIZES)
        axes[0].plot(x, g["est"], color=c, ls=ls, marker="o", ms=3, label=f"{b} {fm}")
        axes[0].fill_between(x, g["lo"], g["hi"], color=c, alpha=0.15, lw=0)
    axes[0].axhline(0, color="grey", lw=0.6)
    axes[0].set_xticks(x, style.SIZES)
    axes[0].set_xlabel("Model size")
    axes[0].set_ylabel("Points above chance")
    axes[0].legend(ncol=2, frameon=False, fontsize=6.5)
    g = s[(s["size"] == "1.7B") & (s["quantity"].isin(["margin_llm", "margin_rf"]))]
    grp = ["Latin (native)", "Latin (romanised)", "non-Latin"]
    for k, (q, c, lab) in enumerate([("margin_llm", style.SERIES[0], "LLM-RF"), ("margin_rf", style.RAMP[0], "RF")]):
        gg = g[g["quantity"] == q].set_index("group").reindex(grp)
        axes[1].bar(np.arange(3) + (k - .5) * .38, gg["est"], .38, color=c, label=lab,
                    yerr=[gg["est"] - gg["lo"], gg["hi"] - gg["est"]], error_kw={"lw": 0.7})
    axes[1].set_xticks(range(3), ["Latin", "Romanised", "Other scripts"])
    axes[1].set_ylabel("Points above chance at 1.7B")
    axes[1].legend(frameon=False, fontsize=6.5)
    for ax in axes:
        style.clean(ax)
    fig.tight_layout()
    pd.concat([r.assign(panel="by size"), g.assign(panel="by script at 1.7B")]).to_csv(
        HERE / "english_only_floor_belebele_paper.csv", index=False)
    style.save_paper(fig, HERE / "english_only_floor_belebele_paper")


if __name__ == "__main__":
    main()
