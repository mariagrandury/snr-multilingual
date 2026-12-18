"""ARR review J5 (Uas1 W2c, LHi5 W1): does decision accuracy replicate when the decision is the ENGLISH SHARE,
under another recipe, another harness snapshot and a three-seed reference?

Source: the finished 36-model sweep (`pretraining_custom` parquet, `apertus-*`), never pooled with the ladder:
other harness snapshot, accuracy only (no BPB, no rf_ twins), 103B tokens at every size, reference 1B
(CLAUDE.md, "two periods of one project"). Mixture: `fwEdu<E>-fw2<100-E>` is E % FineWeb-Edu (English) and
100 - E % FineWeb2-HQ (non-English), E in {30, 60, 90} (`pretrain/README.md` and `submit-apertus-data-mix.sh`
at 0e00c453: `FW_EDU_RATIO` / `FW2_RATIO`, data dir `mix_100B_<E>_<100-E>`). Three mixes, so one task carries
3 English-share decisions per seed (rule 5's minimum), each moving the English share alone (mono-axis).

Backends. Every seed-28 and seed-1797 final was scored with vLLM. Seed 1904's finals mix vLLM and
megatron_lm (175M 30 v / 60 M / 90 M, 350M all M, 600M M / M / v, 1B M / v / v), so most seed-1904
decisions are also a backend comparison and 1B has one backend-clean pair. The headline uses seeds 28 and
1797 only; seed 1904 is a labelled sensitivity (`matched_1904`). `--seeds 28 1797 1904` puts seed 1904 in the
headline as scored (`_seeds28-1797-1904` outputs): the backend gap is below the binomial SE on a same-checkpoint
recheck (`src/evals/scripts/compare_backends.py`), and `english_share_backend_check.csv` sets seed 1904's
deviation from the other two seeds on its megatron_lm mixes against its vLLM mixes beside the same contrast
between two vLLM seeds (a placebo: one run per cell, so run offsets are in both). With k seeds,
cross/retest/null take every seed pair; with 1904 in, its backend flips between proxy and 1B for some mixes,
which can pull the seed null below 0.5.

Population. Final checkpoints (step 50000, every run). Parent tasks scored on all 36 finals (rule 6: the
C-Eval subject facets and the `arabic_leaderboard_complete` aggregate are dropped, and so is AGIEval: its
parents `agieval_en`/`agieval_cn` carry no item count, so the gate cannot read them, and the rest are facets). Gate (rule 1): a task
counts at a size when at least MIN_SHARE of the size's nine runs clear the one-sided 95 % Wilson bound over
chance (`above_random.above_chance`, item counts from the parquet's `num_instances`, else tasks.json); DA-size needs it at the
proxy and at 1B. Language groups: English; non-English in a FineWeb2-HQ language (ar de es fr ja ru tr vi zh,
the trained non-English); non-English outside it (eu hi sw te th: never trained, rule 2, a transfer reading,
reported apart and never pooled into the non-English headline).

Variants (one DA per task, size and seed key, on the 3 English-share pairs, `utils.pair_agreement`):
  matched        proxy seed s vs 1B seed s, s in {28, 1797}
  cross          proxy seed s vs 1B seed s' != s (the same seed shares its data order across sizes)
  ref_mean       proxy seed s vs the 1B mean over seeds 28 and 1797
  mean_both      proxy mean vs 1B mean over seeds 28 and 1797
  matched_1904   seed 1904 at both ends (backend-confounded, sensitivity)
  proxy_retest   seed 28 vs seed 1797 at the SAME size, on the 3 decisions (the seed test-retest)
  seed_null      rule 15's null: the pair is two seeds (28, 1797) of one mix, 3 mixes; proxy order vs 1B order
Interval: 95 % percentile bootstrap, 1000 reps, two-way: benchmark families (`grids.base`) resampled with
replacement and the two vLLM seeds resampled with replacement (a crude two-point resample; the family-only
band is written beside it). Differences (English - non-English, variant - variant) use the same replicates.

Gate pattern: share of tasks above chance per size by answer format (letter: a family with an rf_ twin in
tasks.json, as `rq10_size_generalisation/review_external_scale.py`; answer string: the rest) and by language
group, family bootstrap. There is no BPB here, so the accuracy-vs-BPB result cannot be tested.

Outputs (rq02_decision_accuracy/pretraining/predictivity/review/):
    english_share_da_size_both_axes.csv / .png     one row per (variant, size, group), and the differences
    english_share_da_size_per_task_both_axes.csv   per (task, size, variant, seed key)
    english_share_gate.csv                          gate shares by size, format and language group
    english_share_backend_check.csv                 seed 1904's backend contrast and its two-vLLM-seed placebo

    cd src/signal-and-noise && PYTHONPATH=$PWD:$PWD/.. OPENBLAS_NUM_THREADS=2 \\
      ../../.venv/bin/python analysis/rq02_decision_accuracy/review_english_share.py
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[3])]

from analysis import grids as G  # noqa: E402
from analysis import style as S  # noqa: E402
from analysis.paths import DECISION_ACCURACY  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import MIN_SHARE, above_chance, task_n_items  # noqa: E402
from analysis.utils import MIN_PAIRS, assign_language, benchmark_family, pair_agreement, parents_only  # noqa: E402
from snr.constants import DATA_DIR  # noqa: E402

OUT = DECISION_ACCURACY / "pretraining" / "predictivity" / "review"
PARQUET = Path(DATA_DIR) / "multilingual_snr" / "data" / "pretraining_custom-00000-of-00001.parquet"
TASKS_JSON = Path(__file__).resolve().parents[4] / "configs" / "tasks.json"
REF, PROXIES, MIXES = "1B", ["175M", "350M", "600M"], [30, 60, 90]
VLLM_SEEDS, SEED_1904 = [28, 1797], 1904
FW2HQ = {"ar", "de", "es", "fr", "ja", "ru", "tr", "vi", "zh"}     # the task languages FineWeb2-HQ trains
GROUPS = {"en": "English", "fw2hq": "non-English, FineWeb2-HQ", "untrained": "non-English, untrained"}
N_BOOT = 1000


def finals() -> pd.DataFrame:
    d = pd.read_parquet(PARQUET, columns=["task", "model", "size", "mix", "seed", "step", "primary_score",
                                          "num_instances", "model_source"])
    d = parents_only(d[d["step"] == d.groupby("model")["step"].transform("max")]).dropna(subset=["primary_score"])
    d = d[~d["task"].str.startswith(("ceval-valid_", "agieval")) & (d["task"] != "arabic_leaderboard_complete")]
    d = d[d.groupby("task")["model"].transform("nunique") == 36].reset_index(drop=True)
    d["mix"] = d["mix"].str.extract(r"fwEdu(\d+)")[0].astype(int)
    n = d["num_instances"].fillna(d["task"].map(task_n_items))     # aggregates (mmlu, global_mmlu_full) carry no count
    d["above"] = above_chance(d["primary_score"].to_numpy(), d["task"].to_numpy(), n.to_numpy()).to_numpy()
    lang = d["task"].map(assign_language)
    d["group"] = np.where(lang == "en", "en", np.where(lang.isin(FW2HQ), "fw2hq", "untrained"))
    d["family"] = d["task"].map(lambda t: G.base(benchmark_family(t)))
    assert (lang != "??").all(), sorted(d.loc[lang == "??", "task"].unique())
    return d


def gate(d: pd.DataFrame) -> pd.Series:
    """(task, size) -> passes: at least MIN_SHARE of the size's runs above chance; no chance level passes."""
    share = d.groupby(["task", "size"])["above"].mean()
    return share.ge(MIN_SHARE) | share.isna()


def da_rows(d: pd.DataFrame, ok: pd.Series) -> pd.DataFrame:
    Y = d.pivot_table(index=["task", "size", "seed"], columns="mix", values="primary_score")
    mean = Y[Y.index.get_level_values("seed").isin(VLLM_SEEDS)].groupby(level=["task", "size"]).mean()
    mono = list(combinations(MIXES, 2))
    null = [(f"{m}/{a}", f"{m}/{b}") for m in MIXES for a, b in combinations(VLLM_SEEDS, 2)]
    rows = []

    def add(task, size, variant, key, proxy, ref, pairs, axes="mono-axis"):
        da, n = pair_agreement(proxy, ref, pairs)
        rows.append({"task": task, "size": size, "variant": variant, "seed_key": key, "axes": axes, "da": da, "n_pairs": n})

    for task in d["task"].unique():
        if not ok.get((task, REF), False):
            continue
        r = {s: Y.loc[(task, REF, s)].to_dict() for s in VLLM_SEEDS + [SEED_1904]}
        for size in PROXIES:
            if not ok.get((task, size), False):
                continue
            p = {s: Y.loc[(task, size, s)].to_dict() for s in VLLM_SEEDS + [SEED_1904]}
            for s in VLLM_SEEDS:
                add(task, size, "matched", s, p[s], r[s], mono)
                for o in [x for x in VLLM_SEEDS if x != s]:
                    add(task, size, "cross", s, p[s], r[o], mono)
                add(task, size, "ref_mean", s, p[s], mean.loc[(task, REF)].to_dict(), mono)
            add(task, size, "mean_both", 0, mean.loc[(task, size)].to_dict(), mean.loc[(task, REF)].to_dict(), mono)
            add(task, size, "matched_1904", SEED_1904, p[SEED_1904], r[SEED_1904], mono)
            flat = lambda q: {f"{m}/{s}": q[s][m] for s in VLLM_SEEDS for m in MIXES}
            add(task, size, "seed_null", 0, flat(p), flat(r), null, axes="seed")
        for size in PROXIES + [REF]:                              # same-size seed test-retest, gated at that size
            if ok.get((task, size), False):
                q = {s: Y.loc[(task, size, s)].to_dict() for s in VLLM_SEEDS}
                for a, b in combinations(VLLM_SEEDS, 2):
                    add(task, size, "proxy_retest" if size != REF else "ref_retest", 0, q[a], q[b], mono)
    x = pd.DataFrame(rows)
    meta = d.drop_duplicates("task").set_index("task")[["family", "group"]]
    return x.join(meta, on="task")


def weights(x: pd.DataFrame, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(N_BOOT, rows) family multiplicities, seed multiplicities (1 for rows without a seed key), and their product."""
    fam_codes, fams = pd.factorize(x["family"])
    Wf = np.stack([np.bincount(rng.integers(0, len(fams), len(fams)), minlength=len(fams)) for _ in range(N_BOOT)])[:, fam_codes]
    k = len(VLLM_SEEDS)
    ws = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(N_BOOT)])     # the headline seeds
    key = x["seed_key"].to_numpy()
    Ws = np.ones((N_BOOT, len(x)))
    for j, s in enumerate(VLLM_SEEDS):
        Ws[:, key == s] = ws[:, [j]]
    return Wf, Ws, Wf * Ws


def stat(x: pd.DataFrame, wf: np.ndarray, ws: np.ndarray) -> np.ndarray:
    """Mean over tasks of each task's seed-weighted DA; a task weighs by its family's multiplicity.
    wf, ws: (B, rows). Returns (B,)."""
    t_codes, _ = pd.factorize(x["task"])
    v = x["da"].to_numpy()
    out = np.empty(len(wf))
    for b in range(len(wf)):
        num = np.bincount(t_codes, ws[b] * v)
        den = np.bincount(t_codes, ws[b])
        tw = np.bincount(t_codes, wf[b]) / np.maximum(np.bincount(t_codes), 1)      # the family weight of the task
        has = den > 0
        out[b] = np.sum(tw[has] * num[has] / den[has]) / tw[has].sum() if tw[has].sum() else np.nan
    return out


def summary(x: pd.DataFrame) -> pd.DataFrame:
    x = x.dropna(subset=["da"]).reset_index(drop=True)
    Wf, Ws, _ = weights(x, np.random.default_rng(0))
    one = np.ones((1, len(x)))
    sel = {}
    rows = []
    for (variant, size), g in x.groupby(["variant", "size"], sort=False):
        for grp in ["all"] + list(GROUPS):
            m = (g["group"] != "untrained") if grp == "all" else (g["group"] == grp)   # rule 2: `all` = trained tasks
            idx = g.index[m]
            if not len(idx):
                continue
            h = x.loc[idx]
            pt = stat(h, one[:, idx], one[:, idx])[0]
            two, fam = stat(h, Wf[:, idx], Ws[:, idx]), stat(h, Wf[:, idx], np.ones((N_BOOT, len(idx))))
            sel[(variant, size, grp)] = (idx, two, pt)
            rows.append({"variant": variant, "axes": g["axes"].iloc[0], "size": size, "group": grp, "value": pt,
                         "lo": np.nanpercentile(two, 2.5), "hi": np.nanpercentile(two, 97.5),
                         "lo_family": np.nanpercentile(fam, 2.5), "hi_family": np.nanpercentile(fam, 97.5),
                         "n_tasks": h["task"].nunique(), "n_families": h["family"].nunique(),
                         "n_decisions": int(h["n_pairs"].sum())})
    diffs = [(("matched", "en"), ("matched", "fw2hq")), (("mean_both", "en"), ("mean_both", "fw2hq")),
             (("matched", "all"), ("cross", "all")), (("ref_mean", "all"), ("matched", "all")),
             (("mean_both", "all"), ("matched", "all")), (("ref_retest", "all"), ("matched", "all")),
             (("matched", "all"), ("seed_null", "all"))]
    for size in PROXIES:
        for (va, ga), (vb, gb) in diffs:
            a = sel.get((va, REF if va == "ref_retest" else size, ga))
            b = sel.get((vb, size, gb))
            if a is None or b is None:
                continue
            rows.append({"variant": f"{va}[{ga}] - {vb}[{gb}]", "axes": "difference", "size": size, "group": "diff",
                         "value": a[2] - b[2], "lo": np.nanpercentile(a[1] - b[1], 2.5),
                         "hi": np.nanpercentile(a[1] - b[1], 97.5)})
    return pd.DataFrame(rows)


def backend_check(d: pd.DataFrame, ok: pd.Series) -> pd.DataFrame:
    """Does seed 1904's deviation change with its backend? Per size where its finals mix backends, on the tasks
    gated at that size (trained languages): mean over tasks of [(1904 - mean of 28, 1797) on its megatron_lm
    mixes - the same on its vLLM mixes], in points. Each final is one run, so a run's offset (shared by every
    task) is in this contrast; the yardstick is the placebo, the same contrast for 28 - 1797 (both vLLM). Family
    bootstrap (it ignores the run level, so the placebo is the reference, not the interval)."""
    Y = d.pivot_table(index=["task", "size", "mix"], columns="seed", values="primary_score") * 100
    src = d[d["seed"] == SEED_1904].drop_duplicates(["size", "mix"]).set_index(["size", "mix"])["model_source"]
    meta = d.drop_duplicates("task").set_index("task")[["family", "group"]]
    rng, rows = np.random.default_rng(0), []
    for size in PROXIES + [REF]:
        if src.xs(size).nunique() < 2:
            continue
        y = Y.xs(size, level="size")
        y = y[[ok.get((t, size), False) and meta.at[t, "group"] != "untrained" for t in y.index.get_level_values("task")]]
        meg = y.index.get_level_values("mix").map(src.xs(size)) == "megatron_lm"
        fam = meta["family"].reindex(y.index.get_level_values("task").unique())
        codes, uniq = pd.factorize(fam)
        W = np.stack([np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)) for _ in range(N_BOOT)])[:, codes]
        for name, dev in (("1904 - mean(28, 1797)", y[SEED_1904] - y[[28, 1797]].mean(axis=1)), ("placebo 28 - 1797", y[28] - y[1797])):
            c = dev[meg].groupby(level="task").mean() - dev[~meg].groupby(level="task").mean()
            c = c.reindex(fam.index)
            reps = (W * c.to_numpy()).sum(1) / W.sum(1)
            rows.append({"size": size, "contrast": name, "megatron_mixes": " ".join(map(str, sorted(y.index.get_level_values("mix")[meg].unique()))),
                         "value_points": c.mean(), "lo": np.percentile(reps, 2.5), "hi": np.percentile(reps, 97.5),
                         "n_tasks": len(c), "n_families": len(uniq)})
    return pd.DataFrame(rows)


def gate_table(d: pd.DataFrame) -> pd.DataFrame:
    letter = {G.base(v["benchmark"]) for k, v in json.loads(TASKS_JSON.read_text())["tasks"].items() if k.startswith("rf_")}
    ok = gate(d).rename("pass").reset_index().join(d.drop_duplicates("task").set_index("task")[["family", "group"]], on="task")
    ok["format"] = np.where(ok["family"].isin(letter), "letter", "answer string")
    ok["pass"] = ok["pass"].astype(float)
    rng = np.random.default_rng(0)
    rows = []
    for size in PROXIES + [REF]:
        g = ok[ok["size"] == size].reset_index(drop=True)
        codes, fams = pd.factorize(g["family"])
        W = np.stack([np.bincount(rng.integers(0, len(fams), len(fams)), minlength=len(fams)) for _ in range(N_BOOT)])[:, codes]
        for split, col in (("all", None), ("format", "format"), ("group", "group")):
            for lev in ["all"] if col is None else sorted(g[col].unique()):
                m = np.ones(len(g), bool) if col is None else (g[col] == lev).to_numpy()
                reps = (W[:, m] * g["pass"].to_numpy()[m]).sum(1) / W[:, m].sum(1)
                rows.append({"size": size, "split": split, "level": lev, "share_above_chance": g["pass"][m].mean(),
                             "lo": np.nanpercentile(reps, 2.5), "hi": np.nanpercentile(reps, 97.5),
                             "n_tasks": int(m.sum()), "n_families": g["family"][m].nunique()})
    return pd.DataFrame(rows)


def figure(s: pd.DataFrame, path: Path) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    show = [("matched", "seed-matched"), ("ref_mean", "1B seed mean"), ("mean_both", "seed means"),
            ("cross", "cross-seed"), ("seed_null", "seed null (rule 15)")]
    for ax, grp in zip(axs, ["all", "en", "fw2hq"]):
        for k, (v, lab) in enumerate(show):
            g = s[(s["variant"] == v) & (s["group"] == grp)].set_index("size").reindex(PROXIES)
            xs = np.arange(len(PROXIES)) + (k - 2) * .12
            ax.errorbar(xs, g["value"], yerr=[g["value"] - g["lo"], g["hi"] - g["value"]], fmt="o-", ms=3, lw=.9,
                        capsize=1.5, color=(S.SERIES + [S.MUTED, S.INK])[k], label=lab)
        rt = s[(s["variant"] == "ref_retest") & (s["group"] == grp)]
        if len(rt):
            r = rt.iloc[0]
            ax.axhspan(r["lo"], r["hi"], color=S.GRID, alpha=.6, lw=0)
            ax.axhline(r["value"], color=S.MUTED, lw=.8, ls="--", label="1B seed vs seed (ceiling)")
        n = s[(s["variant"] == "matched") & (s["group"] == grp)].set_index("size").reindex(PROXIES)["n_tasks"]
        ax.set_xticks(range(len(PROXIES)))
        ax.set_xticklabels([f"{p}\n({int(v) if v == v else 0} tasks)" for p, v in zip(PROXIES, n)])
        ax.axhline(.5, color=S.MUTED, lw=.5)
        ax.set_title(GROUPS.get(grp, "trained tasks (English + FineWeb2-HQ)"), loc="left", fontsize=8.5)
        ax.set_ylim(0, 1.05); ax.grid(color=S.GRID, lw=.6, axis="y"); S.clean(ax)
    axs[0].set_ylabel("DA-size against 1B")
    axs[0].legend(fontsize=6, frameon=False, loc="lower left")
    fig.suptitle("36-model sweep, English-share decisions (FineWeb-Edu 30 / 60 / 90 %, 3 pairs per seed, mono-axis), "
                 f"finals, seeds {', '.join(map(str, VLLM_SEEDS))}. Gated at the proxy and at 1B.\nBars: 95 % two-way bootstrap "
                 "(benchmark families x seeds). Band: 1B test-retest between seeds. Not pooled with the ladder.", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    s.to_csv(path.with_suffix(".csv"), index=False)


def main() -> None:
    global VLLM_SEEDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=VLLM_SEEDS, help="headline seeds; 28 1797 1904 adds seed 1904 as scored")
    VLLM_SEEDS = ap.parse_args().seeds
    tag = "" if VLLM_SEEDS == [28, 1797] else "_seeds" + "-".join(map(str, VLLM_SEEDS))
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(S.RC)
    d = finals()
    print(f"{d['task'].nunique()} parent tasks on all 36 finals, {d['family'].nunique()} families;",
          d.drop_duplicates("task")["group"].value_counts().to_dict())
    back = d.drop_duplicates("model").groupby(["seed", "model_source"]).size()
    print(d.drop_duplicates("task").groupby("group")["task"].apply(lambda t: " ".join(sorted(t))).to_string())
    print("finals by seed and backend:", back.to_dict())
    ok = gate(d)
    x = da_rows(d, ok)
    below = x["da"].isna().sum()
    print(f"rule 5: {below} DA cells below MIN_PAIRS = {MIN_PAIRS} (NaN, kept with their pair count)")
    x.to_csv(OUT / f"english_share_da_size_per_task_both_axes{tag}.csv", index=False)
    s = summary(x)
    figure(s, OUT / f"english_share_da_size_both_axes{tag}.png")
    g = gate_table(d)
    g.to_csv(OUT / "english_share_gate.csv", index=False)
    bk = backend_check(d, ok)
    bk.to_csv(OUT / "english_share_backend_check.csv", index=False)
    print(bk.round(3).to_string(index=False))
    pd.set_option("display.width", 250)
    print(s.round(3).to_string(index=False))
    print(g.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
