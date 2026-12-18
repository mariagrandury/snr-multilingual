"""ARR review W5 / W4(b) / Q6 / Q7: is a reformulated twin above chance without exposure, does it
decide like its original, and what is DA's no-signal null on accuracy?

  no_exposure_runs.csv       (a) per (benchmark, format, size, exposure): the gate's run-level verdicts
                                 (`above_random_runs.csv`: final checkpoint, Wilson bound over chance) of the
                                 deep seed-1904 build-A runs on the non-English tasks of `auto` benchmarks;
                                 exposure = K1 (English only), untrained (language outside the mixture,
                                 K = 1 included), trained
  no_exposure_gate.csv       (a) per (benchmark, format, size): the gate rule (>= MIN_SHARE of the runs above
                                 chance) read on the untrained runs alone vs the trained runs alone, on the
                                 tasks that have both
  no_exposure_k1_by_script.csv (a) the K=1 runs' Belebele pass rate, Latin vs other scripts
  no_exposure_pass_rate.png  (a) K=1 / untrained / trained run pass rate per benchmark, format and size
  gate_counts.csv            (e) tasks above the gate per letter-format family and twin, on every language the
                                 gate mask holds (the paper's 105 / 37 / 43) and on the trained ones alone
  overlap_pilot.csv          (b) passage-option word overlap on the local LLM-RF PILOT rewrites
                                 (`pilot_belebele_*.jsonl`, 8 languages x 10 items), which are not necessarily
                                 the deployed `rfgm_` items; per language, pooled without Chinese (its
                                 character "words" saturate the overlap)
  da_by_format.csv           (c) DA-size of original / RF / LLM-RF on the same tasks and the same pairs, where
                                 the original is above chance at the proxy and at 1.7B (+ _summary: pooled
                                 DA and each twin minus its original, 95 % two-way bootstrap over tasks with
                                 their twins and configuration families, shared resamples). On the 2026-11 report one
                                 task qualifies (include_base_44_urdu, 600M and 1B, 6 multi- / 4 mono-axis
                                 pairs): the letter-format originals are at chance below 1.7B, so (c) has no
                                 population to read and is not quoted
  acc_null.csv               (d) pooled DA-size of the accuracy tasks against the permutation null
                                 (rq02_permutation_null.cell_nulls, its SEED), per pair set and proxy size, with
                                 the null band of the pooled and of the task-mean DA

Rule 2 exception, on purpose: (a) reads languages OUTSIDE a run's mixture, a transfer measurement that
RULES.md otherwise reserves for rq06. It is the no-exposure baseline the review asks for, and it reads the
gate's own table (built with `untrained=True`) and its `trained` column, never a pool.

    python analysis/rq00_task_reformulation/auto_reformulation_validity.py --out <dir>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
_SRC = Path(__file__).resolve().parents[3]
for p in (_REPO, _SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import matplotlib.pyplot as plt  # noqa: E402

from analysis import grids as G  # noqa: E402
from analysis import style as S  # noqa: E402
from analysis.paths import GATE_AND_CURVES  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import MIN_SHARE, load_mask, task_chance  # noqa: E402
from analysis.rq02_decision_accuracy.compute_da import pair_agree, score_cube  # noqa: E402
from analysis.rq02_decisive_pairs.auto_reference_noise import boot  # noqa: E402
from analysis.rq02_decisive_pairs.review_reference_noise import resampled_means  # noqa: E402
from analysis.rq02_permutation_null.permutation_null import AXES, SEED, cell_nulls  # noqa: E402
from analysis.utils import (MIN_PAIRS, SMALL_SIZES, TARGET_SIZE, assign_language, auto_tasks, benchmark_family,  # noqa: E402
                            design_axes, is_trained, pair_sets, passes_gate, variant)
from pretrain.launch_trainings import cell_languages  # noqa: E402
from pretrain.pretrain_progress import NAME_RE, SCHEME_OF_LABEL  # noqa: E402

HERE = Path(__file__).resolve().parent
POOL = "predictivity"
SIZES = SMALL_SIZES + [TARGET_SIZE]


def runs_deep_a() -> pd.DataFrame:
    """The gate's run-level verdicts of the deep seed-1904 build-A runs on the non-English `auto` tasks."""
    r = pd.read_csv(GATE_AND_CURVES / "pretraining" / POOL / "above_random_runs.csv")
    r = r[r["above"].notna() & r["task"].isin(auto_tasks())]
    m = r["model"].str.extract(NAME_RE)
    r = r.assign(L=pd.to_numeric(m["L"]), data=m["scheme"].fillna("").map(SCHEME_OF_LABEL), ladder=m["ladder"],
                 size=r["bucket"], language=r["task"].map(assign_language))
    r = r[(r["ladder"] == "deep") & (r["data"] == "A") & ~r["language"].isin(["en", "multi", "??"])]
    r["exposed"] = r["trained"].astype(bool)          # the gate's own flag (`_trained_tasks(L, data)`)
    check = np.array([lang in cell_languages(int(L), "A") for lang, L in zip(r["language"], r["L"])])
    print(f"exposure: gate flag vs cell_languages disagree on {(check != r['exposed']).sum()} of {len(r)} rows")
    r["benchmark"] = r["task"].map(lambda t: G.base(benchmark_family(t)))
    r["format"] = r["task"].map(lambda t: variant(t)[0])
    r["margin"] = r["score"] - r["task"].map(task_chance)
    return r


def no_exposure(r: pd.DataFrame, out: Path) -> None:
    grp = ["benchmark", "format", "size"]
    rows = []
    for name, sel in (("K1", (r["L"] == 1)), ("untrained", ~r["exposed"]), ("trained", r["exposed"])):
        g = r[sel].groupby(grp).agg(runs=("above", "size"), tasks=("task", "nunique"), pass_rate=("above", "mean"),
                                    margin=("margin", "median"))
        rows.append(g.assign(exposure=name).reset_index())
    pd.concat(rows).to_csv(out / "no_exposure_runs.csv", index=False)
    # the gate's rule on each side, on the tasks evaluated both with and without the language
    v = r.groupby(grp + ["task", "exposed"])["above"].mean().ge(MIN_SHARE).unstack("exposed").dropna()
    v.columns = ["untrained", "trained"]
    g = v.astype(bool).groupby(grp).agg(tasks=("trained", "size"), pass_trained=("trained", "sum"),
                                        pass_untrained=("untrained", "sum"))
    g.reset_index().to_csv(out / "no_exposure_gate.csv", index=False)
    # Belebele by script: an unseen script rules out reading the language through shared vocabulary
    b = r[(r["L"] == 1) & (r["benchmark"] == "belebele")].assign(
        script=lambda x: np.where(x["task"].str.endswith("_Latn"), "Latin", "other"))
    b = b.groupby(["format", "script", "size"]).agg(tasks=("task", "nunique"), pass_rate=("above", "mean")).reset_index()
    b.to_csv(out / "no_exposure_k1_by_script.csv", index=False)
    print("K=1 Belebele by script (run pass rate):")
    print(b.pivot_table(index=["format", "script"], columns="size", values="pass_rate")[SIZES].round(2))
    figure(pd.concat(rows), out)


FIG_FAMILIES = [("belebele", "original"), ("belebele", "rf"), ("belebele", "rfgm"), ("global_mmlu_full", "rf"),
                ("include_base_44", "rf"), ("include_base_44", "rfgm"), ("include_v2_og", "original"),
                ("hellaswag", "original"), ("multiblimp", "original"), ("xnli", "original")]


def figure(d: pd.DataFrame, out: Path) -> None:
    """Run pass rate per size: the English-only run, every run without the language, every run with it."""
    fig, axs = plt.subplots(2, 5, figsize=(13, 5.2), sharey=True)
    for ax, (b, f) in zip(axs.flat, FIG_FAMILIES):
        for exp, c in (("K1", S.INK), ("untrained", S.MUTED), ("trained", S.SERIES[0])):
            g = d[(d["benchmark"] == b) & (d["format"] == f) & (d["exposure"] == exp)].set_index("size").reindex(SIZES)
            ax.plot(range(len(SIZES)), g["pass_rate"], "-o", ms=3, color=c, label=exp)
        ax.set_title(f"{G.paper_name(b)} {f}", fontsize=8)
        ax.set_xticks(range(len(SIZES))); ax.set_xticklabels(SIZES, fontsize=6)
        ax.set_ylim(0, 1.05); ax.grid(color=S.GRID, lw=.6); S.clean(ax)
    axs[0, 0].legend(fontsize=6, frameon=False)
    for ax in axs[:, 0]:
        ax.set_ylabel("share of runs above chance")
    fig.suptitle("Deep seed-1904 build-A runs, non-English tasks: English-only (K1), language outside the mixture "
                 "(untrained) and inside (trained); final checkpoint, Wilson bound over chance", fontsize=8)
    fig.tight_layout()
    d.to_csv(out / "no_exposure_pass_rate.csv", index=False)
    S.save(fig, out / "no_exposure_pass_rate.png", dpi=150)


def gate_counts(out: Path) -> None:
    """(e) Tasks above the gate at every size for the letter-format families and their twins, on the
    mask's every-language population (the paper's denominators) and on the languages L50 A trains."""
    m = load_mask(POOL).reset_index()
    rows = []
    for fam in ("belebele", "global_mmlu_full", "include_base_44"):
        for pre in ("", "rf_", "rfgm_"):
            x = m[m["task"].str.startswith(f"{pre}{fam}_")]
            x = x.assign(trained=[is_trained(t.removeprefix(pre), 50, "A") for t in x["task"]])
            for pop, g in (("all languages", x), ("trained", x[x["trained"]])):
                if len(g):
                    rows.append({"family": fam, "format": variant(f"{pre}x")[0], "population": pop, "tasks": len(g),
                                 "languages": g["task"].map(assign_language).nunique(),
                                 **{s: int((g[s] == 1).sum()) for s in SIZES}})
    d = pd.DataFrame(rows)
    d.to_csv(out / "gate_counts.csv", index=False)
    print("\n(e) tasks above the gate:")
    print(d.to_string(index=False))


def _words(s: str, lang: str) -> list[str]:
    s = s.lower()
    return list(re.sub(r"\s+", "", s)) if lang.startswith(("zho", "jpn")) else re.findall(r"\w+", s)


def overlap_pilot(out: Path) -> None:
    """Share of an option's words found in the passage; how often the max-overlap option is gold."""
    rows = []
    for f in sorted(HERE.glob("pilot_belebele_*.jsonl")):
        for line in f.read_text().splitlines():
            it = json.loads(line)
            ctx = set(_words(it["context"], it["lang"]))
            for kind, opts in (("original", it["orig_choices"]), ("llm_rf", it["choices"])):
                ov = np.array([np.mean([w in ctx for w in _words(o, it["lang"])] or [0]) for o in opts])
                top = np.flatnonzero(ov == ov.max())
                rows.append({"lang": it["lang"], "id": it["id"], "kind": kind, "gold_overlap": ov[it["gold"]],
                             "distractor_overlap": np.delete(ov, it["gold"]).mean(),
                             "max_rule_correct": (it["gold"] in top) / len(top)})
    d = pd.DataFrame(rows)
    cols = ["gold_overlap", "distractor_overlap", "max_rule_correct"]
    s = pd.concat([d.groupby(["lang", "kind"])[cols].mean(),
                   d[d["lang"] != "zho_Hans"].groupby("kind")[cols].mean().assign(lang="pooled without zho")
                   .set_index("lang", append=True).swaplevel()])
    s.to_csv(out / "overlap_pilot.csv")
    print("\npilot overlap (Belebele, local LLM-RF pilot rewrites, 10 items per language):")
    print(s.round(3).to_string())


def da_by_format(cube, out: Path) -> None:
    """(c) Per (pair set, proxy, format), pooled DA-size of original / RF / LLM-RF on the same (task, pair)
    decisions, and each twin's difference from its original, with the two-way cluster bootstrap of
    `auto_reference_noise.boot` (tasks, a task with its twins one cluster, and configuration families, a pair
    weighted by the product of its two families' multiplicities): a format difference shares the resamples
    (`review_reference_noise.resampled_means`)."""
    df, tasks, fams, col, S_, P = cube
    mask, ti = load_mask(POOL), {t: i for i, t in enumerate(tasks)}
    psets, fi = pair_sets(design_axes(df)), {f: i for i, f in enumerate(fams)}
    origs = [t for t in tasks if variant(t) == ("original", "acc") and (f"rf_{t}" in ti or f"rfgm_{t}" in ti)]
    rows, long = [], []
    for axes in AXES:
        I, J = (np.array([fi[p[k]] for p in psets[axes]]) for k in (0, 1))
        for size in SMALL_SIZES:
            pc, rc = col[(size, 1.0)], col[(TARGET_SIZE, 1.0)]
            A, V = pair_agree(S_, P, I, J, pc, rc)
            ok = passes_gate(mask, origs, size, TARGET_SIZE)
            for t in [t for t in origs if ok[t]]:
                twins = [x for x in (t, f"rf_{t}", f"rfgm_{t}") if x in ti]
                common = np.logical_and.reduce([V[ti[x]] for x in twins])        # the same pairs for every format
                if common.sum() < MIN_PAIRS or len(twins) < 2:                    # rule 5; an original needs a twin
                    continue
                k = np.flatnonzero(common)
                for x in twins:
                    f = variant(x)[0]
                    rows.append({"axes": axes, "size": size, "task": t, "format": f,
                                 "twin_gated": not passes_gate(mask, [x], size, TARGET_SIZE)[x],
                                 "n_pairs": len(k), "n_matching": int(A[ti[x]][k].sum())})
                    long.append(pd.DataFrame({"axes": axes, "size": size, "task": t, "format": f, "a": I[k], "b": J[k],
                                              "agree": A[ti[x]][k].astype(float)}))
    d = pd.DataFrame(rows)
    d.to_csv(out / "da_by_format.csv", index=False)
    L = pd.concat(long, ignore_index=True)
    keys = ["axes", "size", "format"]
    s = boot(L, keys, len(fams)).set_index(keys).sort_index()
    s["n_twin_gated"] = d.groupby(keys)["twin_gated"].sum()
    for (ax, size, f) in s.index:
        if f != "original":
            # the difference on the tasks with both formats: pooled DAs on one task set
            both = L[(L["axes"] == ax) & (L["size"] == size)]
            both = both[both["task"].isin(set(both.loc[both["format"] == f, "task"]))]
            both = both[both["format"].isin(["original", f])]
            r2 = resampled_means(both, ["format"], {"agree": both["agree"]})["agree"]
            pt = both.groupby("format", sort=False)["agree"].mean()
            g = dict(zip(both["format"], both.groupby("format", sort=False).ngroup()))      # resampled_means' columns
            diff = r2[:, g[f]] - r2[:, g["original"]]
            s.loc[(ax, size, f), ["diff_vs_original", "diff_lo", "diff_hi"]] = [
                pt[f] - pt["original"], *np.nanpercentile(diff, [2.5, 97.5])]
            s.loc[(ax, size, f), "diff_sign_share"] = float(np.mean(diff <= 0) if pt[f] > pt["original"] else np.mean(diff >= 0))
    s.reset_index().to_csv(out / "da_by_format_summary.csv", index=False)
    print("\nDA-size by format, original above chance at proxy and 1.7B, same (task, pair) decisions; 95 % two-way "
          "bootstrap (tasks with their twins x configuration families):")
    print(s.round(3).to_string())
    print("tasks:", sorted(d["task"].unique()))


def acc_null(cube, out: Path) -> None:
    df, tasks, fams, col, S_, P = cube
    mask = load_mask(POOL)
    keep = [i for i, t in enumerate(tasks) if variant(t)[1] == "acc" and not t.startswith(("bpb_", "train_loss"))
            and np.isfinite(task_chance(t))]
    names = np.array(tasks)[keep]
    S_, P = S_[keep], P[keep]
    psets, fi = pair_sets(design_axes(df)), {f: i for i, f in enumerate(fams)}
    rng, rows = np.random.default_rng(SEED), []
    for axes in AXES:
        I, J = (np.array([fi[p[k]] for p in psets[axes]]) for k in (0, 1))
        for size in SMALL_SIZES:
            m, n, null = cell_nulls(S_, P, I, J, col[(size, 1.0)], col[(TARGET_SIZE, 1.0)], rng)
            ok = (n >= MIN_PAIRS) & passes_gate(mask, names, size, TARGET_SIZE).to_numpy()
            for pop, sel in (("accuracy, all formats", ok),
                             ("accuracy, originals", ok & np.array([variant(t)[0] == "original" for t in names]))):
                draws = null[sel].sum(0) / n[sel].sum()
                task_draws = (null[sel] / n[sel][:, None]).mean(0)
                da_cell, null_cell = m[sel] / n[sel], null[sel].mean(1) / n[sel]
                rows.append({"axes": axes, "population": pop, "size": size, "tasks": int(sel.sum()),
                             "pairs": int(n[sel].sum()), "da_pooled": m[sel].sum() / n[sel].sum(),
                             "null_mean": draws.mean(), "null_lo": np.percentile(draws, 2.5),
                             "null_hi": np.percentile(draws, 97.5), "da_task_mean": da_cell.mean(),
                             "null_task_mean": null_cell.mean(), "null_task_lo": np.percentile(task_draws, 2.5),
                             "null_task_hi": np.percentile(task_draws, 97.5)})
    d = pd.DataFrame(rows)
    d.to_csv(out / "acc_null.csv", index=False)
    print("\naccuracy DA-size against the permutation null:")
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    no_exposure(runs_deep_a(), args.out)
    gate_counts(args.out)
    overlap_pilot(args.out)
    cube = score_cube(POOL)
    da_by_format(cube, args.out)
    acc_null(cube, args.out)
