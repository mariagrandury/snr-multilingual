"""ARR z9kP Q3 (rebuttal, App. G coverage paragraph and table row): languages with few benchmarks against
languages with many, on the same decisions; and the resource tiers regrouped by scheme B (ledger L28).

Population and intervals are `review_coverage`'s (its `load` and `two_way`: decision rows of the paper's DA-size
table, trained languages, gate `predictivity` at proxy and 1.7B, >= MIN_PAIRS pairs, task-mean DA, two-way
Poisson bootstrap over configuration families x languages, 1000 draws). Coverage = a language's number of
benchmarks with an accuracy task (`auto_decision_guide.per_task`, as `coverage_by_language.csv`).

  split     low (<= lo benchmarks) against high (>= hi) languages, on the `L50 pairs` reading: every task read on
            the pairs among the four K = 50 configurations, which train every language. Splits 6/13 (the
            headline, 11 + 11 languages), 8/10, 3/15. Per task: the task mean of each group, high - low. Per
            benchmark: restricted to the benchmarks both groups have, the mean over those benchmarks of each
            group's DA (equal weight per benchmark); `shared benchmarks, per task` is the task mean on the same
            restriction.
  tiers B   the tier table with tier = the smallest scheme-B L in {8, 15, 30} that trains the language, the other
            trained languages in "L50" (B's lists are inside A-L50); all-pairs reading, gap L8 - L50, and the same
            rows under the scheme-A tier (they reproduce `coverage_da_size_by_tier_and_coverage_both_axes.csv`).
            Per tier: the mean number of accuracy tasks of its languages.
  pairs     per scheme-A tier, the pairs a task is read on (all pairs, accuracy, mono-axis, 1B): median, min, max.

    review/coverage_split_da_size_mono_axis.csv          split, scoring, size, reading, group, da, lo, hi, n_languages, n_tasks
    review/coverage_split_languages.csv                  language, n_acc_benchmarks, tier_A, tier_B
    review/coverage_split_tiers_B_da_size_mono_axis.csv  grouping, scoring, size, tier, da, lo, hi, n_languages, n_tasks,
                                                         mean_acc_tasks (gap rows: tier "L8 - L50")
    review/pairs_per_task_quantiles_1B.csv               tier, n_tasks, median, min, max

    cd src/signal-and-noise && python analysis/rq02_decision_accuracy/review_coverage_split.py --finals <finals.pkl> --cache <dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from analysis.rq02_decision_accuracy import review_coverage as C  # noqa: E402
from analysis.rq02_decision_accuracy.auto_decision_guide import dropouts, per_task  # noqa: E402
from pretrain.launch_trainings import cell_languages  # noqa: E402

SPLITS = ((6, 13), (8, 10), (3, 15))
B_LS = (8, 15, 30)


def ci(est, draws) -> dict:
    with np.errstate(invalid="ignore"):
        return {"da": est, "lo": np.nanpercentile(draws, 2.5), "hi": np.nanpercentile(draws, 97.5)}


def main(fin_path: Path, cache: Path) -> None:
    t = per_task()
    n_bench = t[t["scoring"] == "acc"].groupby("language")["benchmark"].nunique()
    kept, dec, _, _ = C.load(fin_path, cache)
    n_bench = n_bench.reindex(sorted(kept["language"].unique()))
    tier_b = {}
    for L in B_LS:
        for lang in cell_languages(L, "B"):
            tier_b.setdefault(lang, f"L{L}")
    langs = pd.DataFrame({"n_acc_benchmarks": n_bench, "tier_A": n_bench.index.map(C.TIER),
                          "tier_B": [tier_b.get(x, "L50") for x in n_bench.index]}).rename_axis("language")
    langs.reset_index().to_csv(C.OUT / "coverage_split_languages.csv", index=False)
    mono = kept[kept["axes"] == "mono-axis"].assign(nb=lambda x: x["language"].map(n_bench),
                                                    tier_B=lambda x: x["language"].map(langs["tier_B"]))

    # every row the bootstrap reads (two_way indexes cells over all of `kept`)
    l50 = mono[mono["reading"] == "L50 pairs"]
    mem = []
    for lo, hi in SPLITS:
        s = f"<= {lo} vs >= {hi}"
        g = l50[(l50["nb"] <= lo) | (l50["nb"] >= hi)].assign(group=lambda x: np.where(x["nb"] <= lo, "low", "high"))
        shared = g.groupby(["scoring", "size", "bench"])["group"].transform("nunique") == 2
        mem += [g.assign(split=s, reading="per task", level=g["group"]),
                g[shared].assign(split=s, reading="shared benchmarks, per task", level=g["group"]),
                g[shared].assign(split=s, reading="shared benchmarks, per benchmark", level=g["group"] + "|" + g["bench"])]
    allp = mono[mono["reading"] == "all pairs"]
    mem += [allp.assign(split="tier", reading="scheme A", level=allp["tier"]),
            allp.assign(split="tier", reading="scheme B", level=allp["tier_B"])]
    mem = pd.concat(mem, ignore_index=True)
    labels = ["split", "reading", "scoring", "size", "level"]
    mem["row"] = mem.groupby(labels, sort=False).ngroup()
    point, boot = C.two_way(kept, dec, mem)
    info = mem.groupby("row").agg(**{c: (c, "first") for c in labels}, n_tasks=("task", "nunique"),
                                   n_languages=("language", "nunique"))
    idx = {tuple(r): i for i, r in zip(info.index, info[labels].itertuples(index=False))}

    rows = []
    for (s, rd, sc, sz), g in info[info["split"] != "tier"].groupby(["split", "reading", "scoring", "size"], sort=False):
        if rd.endswith("per benchmark"):
            lev = g["level"].str.split("|", expand=True)
            benches = sorted(set(lev.loc[lev[0] == "low", 1]) & set(lev.loc[lev[0] == "high", 1]))
            if not benches:
                continue
            est, draws = {}, {}
            for grp in ("low", "high"):
                i = [idx[(s, rd, sc, sz, f"{grp}|{b}")] for b in benches]
                est[grp], draws[grp] = point[i].mean(), np.nanmean(boot[:, i], axis=1)
            n = {grp: g.loc[lev[0] == grp, ["n_languages", "n_tasks"]].sum() for grp in est}
            n = {grp: {"n_languages": np.nan, "n_tasks": int(n[grp]["n_tasks"])} for grp in n}
            n_bench_ = len(benches)
        else:
            if {(s, rd, sc, sz, "low"), (s, rd, sc, sz, "high")} - idx.keys():
                continue
            i = {grp: idx[(s, rd, sc, sz, grp)] for grp in ("low", "high")}
            est, draws = {k: point[v] for k, v in i.items()}, {k: boot[:, v] for k, v in i.items()}
            n = {k: info.loc[v, ["n_languages", "n_tasks"]].to_dict() for k, v in i.items()}
            n_bench_ = np.nan
        key = {"split": s, "scoring": sc, "size": sz, "reading": rd, "n_benchmarks": n_bench_}
        rows += [key | {"group": grp} | ci(est[grp], draws[grp]) | n[grp] for grp in ("low", "high")]
        rows.append(key | {"group": "high - low"} | ci(est["high"] - est["low"], draws["high"] - draws["low"]))
    pd.DataFrame(rows).to_csv(C.OUT / "coverage_split_da_size_mono_axis.csv", index=False)

    # tiers by scheme B (and A): DA, the L8 - L50 gap, the tier's mean number of accuracy tasks
    cov = dropouts(t)
    n_tasks = cov.drop_duplicates("language").set_index("language")["n_acc_tasks"]
    rows = []
    for (rd, sc, sz), g in info[info["split"] == "tier"].groupby(["reading", "scoring", "size"], sort=False):
        col = "tier_A" if rd == "scheme A" else "tier_B"
        for _, r in g.iterrows():
            rows.append({"grouping": rd, "scoring": sc, "size": sz, "tier": r["level"], **ci(point[r.name], boot[:, r.name]),
                         "n_languages": r["n_languages"], "n_tasks": r["n_tasks"],
                         "mean_acc_tasks": n_tasks.reindex(langs.index[langs[col] == r["level"]]).mean()})
        a, b = idx.get(("tier", rd, sc, sz, "L8")), idx.get(("tier", rd, sc, sz, "L50"))
        if a is not None and b is not None:
            rows.append({"grouping": rd, "scoring": sc, "size": sz, "tier": "L8 - L50",
                         **ci(point[a] - point[b], boot[:, a] - boot[:, b])})
    pd.DataFrame(rows).to_csv(C.OUT / "coverage_split_tiers_B_da_size_mono_axis.csv", index=False)

    q = allp[(allp["scoring"] == "accuracy") & (allp["size"] == "1B")].groupby("tier")["n_comparable"]
    q.agg(n_tasks="size", median="median", min="min", max="max").reset_index().to_csv(
        C.OUT / "pairs_per_task_quantiles_1B.csv", index=False)

    pd.set_option("display.width", 250)
    print(langs["n_acc_benchmarks"].describe().round(1).to_string(), "changed tier:", int((langs["tier_A"] != langs["tier_B"]).sum()))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--finals", type=Path, required=True, help="pickled finals(ladder_frame('predictivity_seeds', above_reference=True))")
    p.add_argument("--cache", type=Path, required=True, help="review_coverage's decision cache")
    a = p.parse_args()
    main(a.finals, a.cache)
