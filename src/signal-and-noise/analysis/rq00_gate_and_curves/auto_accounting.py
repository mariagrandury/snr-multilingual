"""ARR W6 / W4(d): one accounting of the task populations, from the 1,488
considered tasks to the population of every main figure, and the 90M-vs-1.7B
token ratio at the 50 % threshold of Table 7. Reads only committed tables and
configs (no ladder frame), writes nothing outside --out.

    accounting_flow.csv     the funnel: considered -> discarded / screened -> analysed -> gated -> figures
    accounting_sizes.csv    analysed tasks passing the gate per size (90M-3B), with the 3B evaluation count
    accounting_table6.csv   Table 6 reconciliation: rows, tasks counted per format and per item set, per group
    threshold_ratio.csv     per Table 7 benchmark format: 50 % thresholds at 90M and 1.7B, the ratio or its bound

    cd src/signal-and-noise && PYTHONPATH=$PWD:$PWD/../../src SNR_LADDER_DIR=$PWD/data/ladder-report \
        python analysis/rq00_gate_and_curves/arr_accounting.py --out <dir>
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

SND = Path(__file__).resolve().parents[2]
REPO = SND.parents[1]
sys.path.insert(0, str(REPO / "documents" / "paper" / "figures"))
import make_appendix_tables as mat  # noqa: E402
from analysis.grids import base  # noqa: E402
from analysis.utils import FAMILY_MERGE, considered_tasks  # noqa: E402

PRED = SND / "analysis"
CELLS = SND / "data" / "considered" / "considered_cells.csv"
VERDICTS = PRED / "rq00_gate_and_curves" / "pretraining" / "predictivity" / "gate_screened_verdicts_all_considered.csv"
THRESHOLDS = PRED / "rq00_chance_vs_train_tokens" / "pretraining" / "predictivity_seeds" / "pass_threshold_tokens_by_benchmark_1904_ckpts.csv"
REGIMES = PRED / "rq01_scaling_predictability" / "pretraining" / "predictivity_seeds" / "scaling_regimes.csv"
DA_FIG3 = PRED / "rq02_decision_accuracy" / "pretraining" / "predictivity" / "rq2_da_all_above_66_either_transformation_mono_axis.csv"
SURR_FIG4 = PRED / "rq04_surrogates" / "pretraining" / "predictivity" / "rq3_surrogates_heatmap_paper.csv"
SIZES = ["90M", "175M", "350M", "600M", "1B", "1.7B", "3B"]
TWIN = re.compile(r"^rf(gm)?_")


def considered() -> pd.DataFrame:
    """The 1,488 considered tasks on the trained languages (the population of
    make_benchmarks_considered_table.py), with group, row and item set."""
    tasks = json.loads((REPO / "configs" / "tasks.json").read_text())["tasks"]
    trained = mat.trained_languages()
    rows = [(t, g, tasks[t]["benchmark"]) for t, g in considered_tasks().items()
            if mat.canon(tasks[t].get("language")) in trained and "pretraining" in tasks[t].get("stages", [])]
    df = pd.DataFrame(rows, columns=["task", "group", "benchmark"])
    df["row"] = df["benchmark"].map(lambda b: FAMILY_MERGE.get(base(b), base(b)))
    df["item_set"] = df["task"].map(lambda t: TWIN.sub("", t))
    return df


def flow(c: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    _, a = mat.benchmark_table()          # analysed: registry entries and tasks (\nbenchanalysed, \ntasksanalysed)
    _, s = mat.screened_table()           # screened: candidates and discarded (\nbenchscreened, \ntasksdiscarded)
    v = pd.read_csv(VERDICTS)
    cells = pd.read_csv(CELLS)
    gated = cells[cells["group"] == "auto"].pivot_table(index="task", columns="size", values="above", aggfunc="first")
    early = gated[SIZES[:-1]]
    n_gated = len(gated)
    lines = [
        ("considered", "registry entries / tasks on trained languages (RF/LLM-RF variants counted separately)",
         a["multilingual"] + a["single"] + a["twins"] + s["not_analysed"], len(c)),
        ("discarded", "at chance at 1B AND at 1.7B (<50% of trained seed-1904 runs Wilson-above chance); 600M/3B not used",
         np.nan, int((c["group"] == "discarded").sum())),
        ("  of which pass at 600M", "the 600M verdict was evaluated but did not enter the rule",
         np.nan, int((v[v["group"] == "discarded"]["above_600M"] == 1).sum())),
        ("screened, not adopted", "probe candidates not promoted (benchmark-level decision); pass at 1B or 1.7B",
         s["not_analysed"], int((c["group"] == "probe").sum())),
        ("  of which with a gate verdict", "pass at 1B or 1.7B (every one of them)",
         np.nan, int(((v["group"] == "probe") & ((v["above_1B"] == 1) | (v["above_1.7B"] == 1))).sum())),
        ("  of which without a gate verdict", "no probe gate row on this report (pending or never probed)",
         np.nan, int((c["group"] == "probe").sum() - (v["group"] == "probe").sum())),
        ("analysed (auto)", "evaluated at all 12 checkpoints of every run; registry entries: "
         f"{a['multilingual']} multilingual + {a['single']} single-language + {a['twins']} RF/LLM-RF",
         a["multilingual"] + a["single"] + a["twins"], int((c["group"] == "auto").sum())),
        ("  distinct item sets", "RF/LLM-RF folded into their original", np.nan,
         c.loc[c["group"] == "auto", "item_set"].nunique()),
        ("gated (has a chance level)", "analysed less the 5 LAMBADA tasks (generative, no chance level)", np.nan, n_gated),
        ("  pass at every size 90M-1.7B", "", np.nan, int((early == 1).all(axis=1).sum())),
        ("  pass at no size 90M-1.7B", "", np.nan, int((early == 0).all(axis=1).sum())),
    ]
    reg = pd.read_csv(REGIMES)
    acc = reg[~reg["task"].str.startswith("bbpb_")]
    both = (acc["r2_size"] >= .5) & (acc["r2_trajectory"] >= .5)
    lines += [
        ("Fig. 2 (regimes)", "pool predictivity_seeds cut to deep scheme-A seed-1904 (analyze._grid), >=2 size fits (>=3 rungs each) and >=2 trajectory fits; accuracy+BPB",
         acc["family"].nunique(), len(acc)),
        ("  of which per-language BPB", "languages trained at >=2 language settings (K<=30)", np.nan, int((acc["family"] == "bpb").sum())),
        ("  R2>=0.5 on both", "", np.nan, int(both.sum())),
        ("Fig. 2 incl. bBPB twins", "", reg["family"].nunique(), len(reg))]
    da = pd.read_csv(DA_FIG3)
    da = da[(da["group"] == "all pairs") & (da["panel"] == "DA-size")].set_index("size")["n_tasks"]
    sur = pd.read_csv(SURR_FIG4)
    sur = sur[sur["metric"] == "SNR, relative std"].set_index("proxy")["n"]
    lines += [(f"Fig. 3a at {k}", "accuracy+bBPB, median DA-size or DA-ckpt >= 0.66, single-axis pairs", np.nan, int(n))
              for k, n in da.items() if k != "1.7B"]     # 1.7B is the reference, not a proxy
    lines += [(f"Fig. 4 at {k}", "accuracy above chance at proxy and 1.7B + bBPB", np.nan, int(n)) for k, n in sur.items()]
    out = pd.DataFrame(lines, columns=["step", "rule", "benchmarks", "tasks"])
    sizes = pd.DataFrame({"size": SIZES, "evaluated": [int(gated[s].notna().sum()) for s in SIZES],
                          "pass": [int((gated[s] == 1).sum()) for s in SIZES],
                          "note": [""] * 6 + ["above the 1.7B reference (rule 10): the size-generalisation check only"]})
    return out, sizes


def table6(c: pd.DataFrame) -> pd.DataFrame:
    """Table 6's two blocks: a row is analysed when any of its tasks is."""
    analysed_rows = set(c.loc[c["group"] == "auto", "row"])
    c = c.assign(block=np.where(c["row"].isin(analysed_rows), "analysed rows", "screened rows"))
    g = c.groupby(["block", "group"]).agg(rows=("row", "nunique"), tasks=("task", "size"), item_sets=("item_set", "nunique"))
    tot = c.groupby("block").agg(rows=("row", "nunique"), tasks=("task", "size"), item_sets=("item_set", "nunique"))
    return pd.concat([g.reset_index(), tot.reset_index().assign(group="all")])


def thresholds() -> pd.DataFrame:
    """Per benchmark format, the 50 % token threshold at 90M and 1.7B as a point
    ('bin'), an upper bound ('<= lowest bin') or a lower bound ('never': above
    the most tokens the size saw); ratio = 90M / 1.7B, with its bound type."""
    t = pd.read_csv(THRESHOLDS)
    t = t[t["level"] == 0.5]

    def val(r):
        return {"bin": (r["bin_lo"], "="), "<= lowest bin": (r["bin_lo"], "<="),
                "never": (r["highest_tokens"], ">")}.get(r["status"], (np.nan, "no bin"))
    rows = []
    for fam, g in t.groupby("benchmark", sort=False):
        g = g.set_index("sizes")
        pooled_never = g.loc["all", "status"] == "never"     # the text's "ten of the 30": the fit pooled over sizes
        g = g.drop(index="all")
        (a, sa), (b, sb) = val(g.loc["90M"]), val(g.loc["1.7B"])
        kind = {("=", "="): "=", ("=", "<="): ">=", (">", "="): ">", (">", "<="): ">", ("<=", "="): "<=",
                ("<=", ">"): "<", ("=", ">"): "<"}.get((sa, sb), "undetermined")
        ratio = a / b if kind != "undetermined" else np.nan
        verdict = ("holds (~10x)" if kind == "=" and ratio >= 5 else "reverses" if (kind in ("=", "<=", "<") and ratio < 1)
                   else "weak (1-5x)" if kind == "=" and ratio >= 1
                   else "holds (lower bound)" if kind in (">", ">=") and ratio >= 5
                   else "weak (bound 1-5x)" if kind in (">", ">=") and ratio >= 1 else "undetermined")
        never_all = (g["status"] == "never").all()
        rows.append({"benchmark": fam, "name": g["name"].iloc[0], "format": g["format"].iloc[0],
                     "in_table7": (g["status"] != "no bin").any(), "never_50_pooled": pooled_never, "never_50_at_any_size": never_all,
                     "never_50_at_1.7B": g.loc["1.7B", "status"] == "never",
                     "t90M": a, "s90M": sa, "t1.7B": b, "s1.7B": sb, "ratio_90M_over_1.7B": ratio,
                     "ratio_kind": kind, "verdict": verdict})
    return pd.DataFrame(rows)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    c = considered()
    f, sizes = flow(c)
    f.to_csv(out / "accounting_flow.csv", index=False)
    sizes.to_csv(out / "accounting_sizes.csv", index=False)
    t6 = table6(c)
    t6.to_csv(out / "accounting_table6.csv", index=False)
    th = thresholds()
    th.to_csv(out / "threshold_ratio.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 90):
        print(f.to_string(index=False)); print(sizes.to_string(index=False)); print(t6.to_string(index=False))
        print(th.drop(columns=["name"]).to_string(index=False))
    print("families in the threshold CSV:", len(th), "| in Table 7:", int(th["in_table7"].sum()),
          "| never 50% pooled over sizes:", int(th["never_50_pooled"].sum()), "| never 50% at any size:", int(th["never_50_at_any_size"].sum()),
          "| never 50% at 1.7B:", int(th["never_50_at_1.7B"].sum()))
    print("verdicts:", Counter(th["verdict"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
