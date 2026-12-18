"""ARR review J (z9kP main weakness + Q1, Uas1 W2): do the paper's two stages, measurability and then
decision reliability, behave the same on public base models of 7-70B?

Nothing we trained exceeds 3B. The public base releases were evaluated on the same benchmarks
(`reference_hf` parquet, an older task list: no rf_ twins, no bBPB, accuracy only). Their token counts
are unknown or far larger than 5x Chinchilla and the data may be contaminated, so every number below is
a statement about a model size, never about parameters at a fixed budget, and none is pooled with the ladder.

Models. Base releases only, at the checkpoint `CHECKPOINTS` names (below): gemma-3 (270m, 1b,
4b, 12b, 27b `-pt`), Qwen3 (0.6B, 1.7B, 4B, 8B, 14B `-Base`), OLMo-2 (0425-1B, 1124-7B, 1124-13B,
0325-32B), Olmo-3 (1025-7B, 1125-32B), Apertus (8B, 70B `-2509`), tiny-aya-base (3B). No `-it`/`-Instruct`/
`-SFT`/`-DPO`/`-Think`, no aya-expanse, no plain Qwen3, no SmolLM3-3B-Base (47 tasks).

Checkpoint choice (`CHECKPOINTS`), stated because the step-series models carry more than one "final":
  release       `model_revision == "main"` for every model: the BASE model as published. For Olmo-3-1025-7B
                that is after mid-training (Dolmino) and long-context extension; for Apertus-8B-2509 after
                its long-context extension. Not post-trained (that is -Instruct/-Think, excluded).
  pretrain_end  the last checkpoint before any mid-training, where one exists: Olmo-3-1025-7B
                `stage1-step1413814` (6T tokens), Apertus-8B-2509 `step2627139-tokens15T` (its cooldown is
                part of the 15T pretraining), SmolLM3 `stage3-step4720000` (stages 1-3 are all pretraining;
                mid-training is `it-mid-training`; SmolLM3 is not in BASE, listed for the record). This is
                what rq00's `scores_and_mask` reads (`step.idxmax()`) and the closer match to the ladder,
                which never mid-trains. Every other model has `main` only, so the two choices differ on
                Olmo-3-7B and Apertus-8B alone, and in J2 (ii) the Olmo-3 line then reads its 7B at the end
                of pretraining and its 32B as released (stage mismatch inside one line, flagged).
`release` is the headline (each line's two members at the same stage); `pretrain_end` writes the same
tables with a `_pretrain_end` suffix. Olmo-3-1025-7B's release covers 40 of the 74 shared tasks, so its rows
carry their own task count; it was scored with the HF backend, every other release with vLLM (one
harness snapshot, same few-shot and metric per task), so the Olmo-3 line also crosses backends.
Gate inputs: item counts from the parquet's `num_instances` (else tasks.json); a task with a chance level
and no count is dropped (`!!! RULE 1`), never passed; AGIEval and `arabic_leaderboard_complete` are
dropped (rule 6: aggregates whose facets are rows too).

J1 Measurability. Population: the 74 parent tasks the ladder and the external tier share and some ladder
cell trains at every size (`above_random_external.floors`, its CSV). Per model, a task is read when its
own run clears the one-sided 95 % Wilson bound over chance (`above_random.above_chance`, the committed
rule); the ladder's rows are its committed mask (half of a size's trained runs clear the bound). Shares
overall, by answer format (letter: the families that ask for an option letter, the ones with an rf_ twin
in tasks.json; answer string: every other family) and by language tier (`language_tier.tier_of_language`:
English and the L8 languages against the L15/L30-only ones), with the differences letter - string and
L8 - L15/L30. Interval: cluster bootstrap over benchmark families (1000 reps), stratified by format
(4 letter, 11 answer-string families), a family's tasks kept together.

J2 Line agreement. A line is a lab's design (data, tokenizer, schedule and tokens at once), a rung a size
range. Decision = a line pair; it agrees when the small members order the pair like the large members.
  (i)  1B -> 12-14B : gemma-3 1b -> 12b, Qwen3 1.7B -> 14B, OLMo-2 1B -> 13B (3 lines, 3 pairs)
  (ii) 4-8B -> 27-70B: gemma-3 4b -> 27b, OLMo-2 7B -> 32B, Olmo-3 7B -> 32B, Apertus 8B -> 70B (4 lines, 6 pairs)
Every parent task of the external tier both rungs score; above chance (the same Wilson rule) for at least
`MIN_SHARE` of a rung's models at both rungs (rule 1, a task without a chance level passes); >= MIN_PAIRS
pairs per task (rule 5). Majority baseline: per pair, the share of tasks on which the reference order is
that pair's common one (a proxy that always names the usual winner scores this without reading anything);
informative DA = DA - majority, pair-weighted by tasks. That majority reads the reference
outcomes (an oracle constant), so informative DA is a strict lower bound; `proxy_majority` is the leakage-free
constant (on every task, the order the small members give most often), the null a practitioner can actually use, and
`informative_proxy` = DA - proxy_majority the DA gained over it. The inference unit is the line: (ii) reports the
leave-one-line-out range (3 lines, 3 pairs each); (i) cannot drop a line and keep 3 pairs, so it reports
the per-pair range. The family-cluster bootstrap is a secondary band (it treats the lines as fixed). The
(ii) - (i) difference is read on the tasks both rungs keep, family-bootstrapped. These are between-lab
decisions with large effects: an upper bound for the ladder's controlled one-axis decisions, not the same
quantity.

Outputs (pretraining/predictivity/review/; each also as `<name>_pretrain_end` for the other checkpoint choice):
    external_scale_gate_share.csv / .png        J1, one row per (model, split, level), and the differences
    external_scale_lines_da_size_multi_axes.csv / .png   J2, one row per (rung, population, statistic)
    external_scale_lines_da_size_pairs_multi_axes.csv    J2 per line pair

    cd src/signal-and-noise && PYTHONPATH=$PWD:$PWD/.. OPENBLAS_NUM_THREADS=2 \\
      ../../.venv/bin/python analysis/rq10_size_generalisation/review_external_scale.py
"""
from __future__ import annotations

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
from analysis.paths import GATE_AND_CURVES, SIZE_GENERALISATION  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import MIN_SHARE, above_chance, task_chance, task_n_items  # noqa: E402
from analysis.rq02_decision_accuracy.language_tier import tier_of_language  # noqa: E402
from analysis.utils import MIN_PAIRS, benchmark_family, parents_only  # noqa: E402
from snr.constants import DATA_DIR  # noqa: E402

POOL = "predictivity"
OUT = SIZE_GENERALISATION / "pretraining" / POOL / "review"
REF_HF = Path(DATA_DIR) / "multilingual_snr" / "data" / "reference_hf-00000-of-00001.parquet"
SHARED = GATE_AND_CURVES / "pretraining" / POOL / "above_random_external.csv"
LADDER_MASK = GATE_AND_CURVES / "pretraining" / POOL / "above_random_mask.csv"
TASKS_JSON = Path(__file__).resolve().parents[4] / "configs" / "tasks.json"
BASE = {"gemma-3": ["gemma-3-270m", "gemma-3-1b-pt", "gemma-3-4b-pt", "gemma-3-12b-pt", "gemma-3-27b-pt"],
        "Qwen3": ["Qwen3-0.6B-Base", "Qwen3-1.7B-Base", "Qwen3-4B-Base", "Qwen3-8B-Base", "Qwen3-14B-Base"],
        "OLMo-2": ["OLMo-2-0425-1B", "OLMo-2-1124-7B", "OLMo-2-1124-13B", "OLMo-2-0325-32B"],
        "Olmo-3": ["Olmo-3-1025-7B", "Olmo-3-1125-32B"], "Apertus": ["Apertus-8B-2509", "Apertus-70B-2509"],
        "tiny-aya": ["tiny-aya-base"]}
BINS = {"<= 1.7B": (0, 1.8e9), "3-4B": (2.5e9, 4.5e9), "7-14B": (6e9, 1.5e10), ">= 27B": (2e10, 1e12)}
RUNGS = {"(i) 1B-1.7B -> 12-14B": {"gemma-3": ("gemma-3-1b-pt", "gemma-3-12b-pt"),
                                   "Qwen3": ("Qwen3-1.7B-Base", "Qwen3-14B-Base"),
                                   "OLMo-2": ("OLMo-2-0425-1B", "OLMo-2-1124-13B")},
         "(ii) 4-8B -> 27-70B": {"gemma-3": ("gemma-3-4b-pt", "gemma-3-27b-pt"),
                                 "OLMo-2": ("OLMo-2-1124-7B", "OLMo-2-0325-32B"),
                                 "Olmo-3": ("Olmo-3-1025-7B", "Olmo-3-1125-32B"),
                                 "Apertus": ("Apertus-8B-2509", "Apertus-70B-2509")}}
CHECKPOINTS = {"release": {},
               "pretrain_end": {"Olmo-3-1025-7B": "stage1-step1413814", "Apertus-8B-2509": "step2627139-tokens15T",
                                "SmolLM3-3B-checkpoints": "stage3-step4720000"}}
N_BOOT = 1000
PARAMS: dict = {}                  # model -> declared parameters, filled by `released`


def params(m: str) -> float:
    return PARAMS[m]


def released(checkpoint: str = "release") -> pd.DataFrame:
    """The base models' scores on the parent tasks at the `checkpoint` choice (`CHECKPOINTS`), with each
    run's Wilson verdict. A revision evaluated in two batches keeps its larger-step row, as rq00 does."""
    d = pd.read_parquet(REF_HF, columns=["task", "model", "model_revision", "step", "model_params", "primary_score",
                                         "num_instances"])
    PARAMS.update(d.groupby("model")["model_params"].first())
    rev = d["model"].map(CHECKPOINTS[checkpoint]).fillna("main")
    d = parents_only(d[(d["model_revision"] == rev) & d["model"].isin(sum(BASE.values(), []))]).dropna(subset=["primary_score"])
    # rule 6, as review_english_share: AGIEval's parents carry no item count and the rest are its facets;
    # arabic_leaderboard_complete aggregates tasks that are rows of their own
    d = d[~d["task"].str.startswith("agieval") & (d["task"] != "arabic_leaderboard_complete")]
    d = d.sort_values("step").drop_duplicates(["model", "task"], keep="last")
    d = d.reset_index(drop=True)
    n = d["num_instances"].fillna(d["task"].map(task_n_items))      # tasks.json lacks some counts the parquet has
    d = d.assign(above=above_chance(d["primary_score"].to_numpy(), d["task"].to_numpy(), n.to_numpy()).to_numpy(),
                 family=d["task"].map(lambda t: G.base(benchmark_family(t))))
    blind = d["above"].isna() & d["task"].map(task_chance).notna()   # a chance level but no item count: rule 1 unreadable
    print(f"!!! RULE 1: {d.loc[blind, 'task'].nunique()} tasks with a chance level but no item count dropped:",
          sorted(d.loc[blind, "task"].unique()))
    return d[~blind].reset_index(drop=True)


def family_weights(fam: pd.Series, strata: pd.Series | None = None, rng=None) -> np.ndarray:
    """(N_BOOT, n rows) cluster-bootstrap multiplicities: families resampled with replacement, within each
    stratum when `strata` (a family property) is given; a row weighs by its family's multiplicity."""
    rng = rng or np.random.default_rng(0)
    codes, uniq = pd.factorize(fam)
    st = np.zeros(len(uniq), int) if strata is None else pd.factorize(strata.groupby(fam).first().reindex(uniq))[0]
    W = np.zeros((N_BOOT, len(uniq)))
    for s in np.unique(st):
        idx = np.flatnonzero(st == s)
        draws = rng.choice(idx, (N_BOOT, len(idx)))
        for k in range(N_BOOT):
            W[k] += np.bincount(draws[k], minlength=len(uniq))
    return W[:, codes]


def band(point, reps) -> dict:
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    return {"value": point, "lo": lo, "hi": hi}


# ---------------------------------------------------------------- J1
def gate_share(d: pd.DataFrame) -> pd.DataFrame:
    shared = pd.read_csv(SHARED)[["task", "language"]]
    # the letter-format families are the ones with an rf_ (answer-string) rewrite: `rf_belebele` -> `belebele`
    letter = {G.base(v["benchmark"]) for k, v in json.loads(TASKS_JSON.read_text())["tasks"].items() if k.startswith("rf_")}
    tier = tier_of_language()
    A = d[d["task"].isin(shared["task"])].pivot_table(index="task", columns="model", values="above")
    lm = pd.read_csv(LADDER_MASK).set_index("task")
    ladder_sizes = ["90M", "175M", "350M", "600M", "1B", "1.7B"]
    A = A.join(lm[ladder_sizes].rename(columns=lambda s: f"ladder {s}"), how="outer").reindex(shared["task"])
    t = shared.set_index("task")
    fam = pd.Series(A.index.map(lambda x: G.base(benchmark_family(x))), index=A.index)
    fmt = fam.map(lambda f: "letter" if f in letter else "answer string")
    tr = t["language"].map(lambda l: "English + L8" if tier.get(l) == "L8" else "L15/L30 only")
    print(f"J1: {len(A)} shared tasks, {fam.nunique()} families; letter families {sorted(fam[fmt == 'letter'].unique())}")
    W = family_weights(fam, fmt)
    X, ok = A.fillna(0).to_numpy(), A.notna().to_numpy().astype(float)

    def share(rows: np.ndarray, w: np.ndarray) -> np.ndarray:          # w: (B, tasks) or (tasks,)
        return ((w * rows) @ X) / ((w * rows) @ ok)

    rows = []
    splits = {"all": pd.Series("all", index=A.index), "format": fmt, "tier": tr}
    with np.errstate(invalid="ignore", divide="ignore"):
        for split, lab in splits.items():
            for lev in sorted(lab.unique()):
                r = (lab == lev).to_numpy().astype(float)
                pt, reps = share(r, np.ones(len(r))), share(r, W)
                for j, m in enumerate(A.columns):
                    rows.append({"model": m, "split": split, "level": lev, "n_tasks": int((r * ok[:, j]).sum()),
                                 "n_families": fam[(lab == lev) & A[m].notna()].nunique(), **band(pt[j], reps[:, j])})
            if split != "all":
                a, b = sorted(lab.unique(), reverse=split == "format")    # letter - answer string; English+L8 - L15/L30
                ra, rb = (lab == a).to_numpy().astype(float), (lab == b).to_numpy().astype(float)
                pt = share(ra, np.ones(len(ra))) - share(rb, np.ones(len(rb)))
                reps = share(ra, W) - share(rb, W)
                for j, m in enumerate(A.columns):
                    rows.append({"model": m, "split": split, "level": f"{a} - {b}", "n_tasks": int(ok[:, j].sum()),
                                 "n_families": fam[A[m].notna()].nunique(), **band(pt[j], reps[:, j])})
        # the size bins: mean share over the base models of a bin, same replicates
        for split, lab in splits.items():
            levels = sorted(lab.unique()) + ([] if split == "all" else ["diff"])
            for lev in levels:
                if lev == "diff":
                    a, b = sorted(lab.unique(), reverse=split == "format")
                    f = lambda w: share((lab == a).to_numpy().astype(float), w) - share((lab == b).to_numpy().astype(float), w)
                    name = f"{a} - {b}"
                else:
                    f = lambda w, lev=lev: share((lab == lev).to_numpy().astype(float), w)
                    name = lev
                pt, reps = f(np.ones(len(A))), f(W)
                for bn, (lo, hi) in BINS.items():
                    cols = [j for j, m in enumerate(A.columns) if not m.startswith("ladder") and lo <= params(m) < hi]
                    rows.append({"model": f"bin {bn} ({len(cols)} base models)", "split": split, "level": name,
                                 "n_tasks": len(A), "n_families": fam.nunique(),
                                 **band(np.nanmean(pt[cols]), np.nanmean(reps[:, cols], axis=1))})
    out = pd.DataFrame(rows)
    lad = lambda m: float(m.split(" ")[1][:-1]) * (1e6 if m.endswith("M") else 1e9)
    out["params"] = out["model"].map(lambda m: np.nan if m.startswith("bin") else lad(m) if m.startswith("ladder") else params(m))
    out["line"] = out["model"].map(lambda m: next((k for k, v in BASE.items() if m in v), m.split(" ")[0]))
    return out


def figure_gate(g: pd.DataFrame, path: Path, checkpoint: str = "release") -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    m = g[~g["model"].str.startswith("bin")]
    for ax, (split, levels) in zip(axs, (("all", ["all"]), ("format", ["letter", "answer string"]))):
        for k, lev in enumerate(levels):
            x = m[(m["split"] == split) & (m["level"] == lev)].copy()
            x["p"] = x["params"]
            for lad, mk, c in ((True, "s", S.MUTED), (False, "o", S.SERIES[k])):
                y = x[x["model"].str.startswith("ladder") == lad].sort_values("p")
                ax.errorbar(y["p"] * (1.06 if k else 1), y["value"], yerr=[y["value"] - y["lo"], y["hi"] - y["value"]],
                            fmt=mk, ms=3.5, color=c if lad is False else (S.MUTED if k == 0 else S.INK), lw=.8, capsize=1.5,
                            label=f"{'ladder (committed mask)' if lad else 'public base model'}, {lev}")
        ax.set_xscale("log"); ax.set_ylim(-.02, 1.05); ax.grid(color=S.GRID, lw=.6); S.clean(ax)
        ax.set_xlabel("Parameters"); ax.legend(fontsize=6, frameon=False, loc="lower right")
    axs[0].set_ylabel("Share of the 74 shared tasks above chance")
    axs[0].set_title("(a) every shared task", loc="left", fontsize=8.5)
    axs[1].set_title("(b) by answer format", loc="left", fontsize=8.5)
    fig.suptitle("Measurability on public base models: share of the 74 tasks the ladder and the public tier share whose "
                 "run clears the one-sided 95 % Wilson bound over chance\n(per model; ladder = committed mask). Bars: 95 % "
                 "cluster bootstrap over benchmark families, stratified by format (4 letter, 11 answer-string).\nCheckpoint: "
                 f"{checkpoint} (Olmo-3-7B, Apertus-8B); public models' tokens differ, so x is a model size, not a size at 5x Chinchilla.", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    g.to_csv(path.with_suffix(".csv"), index=False)


# ---------------------------------------------------------------- J2
def decisions(d: pd.DataFrame, rungs: dict = RUNGS, score: str = "primary_score", above: str = "above") -> pd.DataFrame:
    """One row per (rung, task, line pair). `rungs`, `score` and `above` default to J2's; the complement
    (`review_external_complement.py`) passes its size tiers and the acc_norm columns."""
    rows = []
    for rung, lines in rungs.items():
        small, large = [p for p, _ in lines.values()], [r for _, r in lines.values()]
        A = d[d["model"].isin(small + large)].pivot_table(index="task", columns="model", values=above)
        Y = d[d["model"].isin(small + large)].pivot_table(index="task", columns="model", values=score)
        gate = lambda ms: (A.reindex(columns=ms).mean(axis=1) >= MIN_SHARE) | A.reindex(columns=ms).isna().all(axis=1)
        keep = (gate(small) & gate(large)).reindex(Y.index, fill_value=True)   # rule 1 at both rungs; no chance level passes
        Y = Y[keep]
        for (la, (pa, ra)), (lb, (pb, rb)) in combinations(lines.items(), 2):
            z = Y[[pa, ra, pb, rb]].dropna()
            rows.append(pd.DataFrame({"rung": rung, "task": z.index, "pair": f"{la} vs {lb}", "line_a": la, "line_b": lb,
                                      "ref_sign": np.sign(z[ra] - z[rb]).to_numpy(), "proxy_sign": np.sign(z[pa] - z[pb]).to_numpy(),
                                      "agree": (np.sign(z[pa] - z[pb]) == np.sign(z[ra] - z[rb])).to_numpy().astype(float)}))
    x = pd.concat(rows, ignore_index=True)
    n = x.groupby(["rung", "task"])["pair"].transform("size")
    print(f"J2: {(n < MIN_PAIRS).sum()} (task, pair) rows on tasks below MIN_PAIRS = {MIN_PAIRS} dropped (rule 5)")
    x = x[n >= MIN_PAIRS]
    return x.assign(family=x["task"].map(lambda t: G.base(benchmark_family(t))))


def line_stats(x: pd.DataFrame, w: np.ndarray | None = None) -> tuple[float, float, float, float, float]:
    """(DA, majority, informative, proxy majority, informative over the proxy majority) pooled over pairs, a pair weighed by its (weighted) task count.
    `majority` reads the reference's common order (an oracle constant, the strict null); `proxy majority` is the
    DA of naming, on every task, the order the small members give most often (a constant with no leakage)."""
    w = np.ones(len(x)) if w is None else w
    da = np.sum(w * x["agree"].to_numpy()) / w.sum()
    maj, pmaj, tot = 0.0, 0.0, 0.0
    for _, g in x.groupby("pair").indices.items():
        wp, s, ps = w[g], x["ref_sign"].to_numpy()[g], x["proxy_sign"].to_numpy()[g]
        if wp.sum() == 0:
            continue
        maj += max(wp[s == v].sum() for v in np.unique(s))
        pmaj += wp[s == (np.sign(np.sum(wp * ps)) or 1)].sum()
        tot += wp.sum()
    return da, maj / tot, da - maj / tot, pmaj / tot, da - pmaj / tot


STATS = ("da", "majority", "informative", "proxy_majority", "informative_proxy")


def line_table(x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, pairs = [], []
    common = set.intersection(*(set(g["task"]) for _, g in x.groupby("rung")))
    for pop in ("every gated task", "tasks both rungs keep"):
        for rung, g in x.groupby("rung", sort=False):
            g = (g if pop == "every gated task" else g[g["task"].isin(common)]).reset_index(drop=True)
            pt = line_stats(g)
            W = family_weights(g["family"])
            reps = np.array([line_stats(g, w) for w in W])
            lines = sorted(set(g["line_a"]) | set(g["line_b"]))
            if len(lines) >= 4:                                          # leave one line out, 3 lines left
                lolo = np.array([line_stats(h.reset_index(drop=True)) for drop in lines
                                 for h in [g[(g["line_a"] != drop) & (g["line_b"] != drop)]]])
                how = "leave-one-line-out"
            else:                                                        # 3 lines: one pair each, so per pair
                lolo = np.array([line_stats(h.reset_index(drop=True)) for _, h in g.groupby("pair")])
                how = "per pair (3 lines: dropping one leaves one pair)"
            for k, st in enumerate(STATS):
                lo, hi = np.nanpercentile(reps[:, k], [2.5, 97.5])
                rows.append({"rung": rung, "population": pop, "statistic": st, "value": pt[k],
                             "line_range_lo": lolo[:, k].min(), "line_range_hi": lolo[:, k].max(), "line_range": how,
                             "family_boot_lo": lo, "family_boot_hi": hi, "n_tasks": g["task"].nunique(),
                             "n_families": g["family"].nunique(), "n_pairs": g["pair"].nunique(), "n_decisions": len(g)})
            if pop == "every gated task":
                for p, h in g.groupby("pair"):
                    da, maj, inf, pmaj, _ = line_stats(h.reset_index(drop=True))
                    pairs.append({"rung": rung, "pair": p, "tasks": len(h), "da": da, "majority": maj, "informative": inf,
                                  "proxy_majority": pmaj,
                                  "minority_tasks": int((h["ref_sign"] != h["ref_sign"].mode()[0]).sum()),
                                  "da_minority": h.loc[h["ref_sign"] != h["ref_sign"].mode()[0], "agree"].mean()})
        # (ii) - (i), family bootstrap on the population's tasks, one weight per family across both rungs
        g = x if pop == "every gated task" else x[x["task"].isin(common)]
        g = g.reset_index(drop=True)
        W = family_weights(g["family"])
        r1, r2 = (g["rung"] == list(RUNGS)[0]).to_numpy(), (g["rung"] == list(RUNGS)[1]).to_numpy()
        f = lambda w: np.array(line_stats(g[r2].reset_index(drop=True), w[r2])) - np.array(line_stats(g[r1].reset_index(drop=True), w[r1]))
        pt, reps = f(np.ones(len(g))), np.array([f(w) for w in W])
        for k, st in enumerate(STATS):
            lo, hi = np.nanpercentile(reps[:, k], [2.5, 97.5])
            rows.append({"rung": "(ii) - (i)", "population": pop, "statistic": st, "value": pt[k], "family_boot_lo": lo,
                         "family_boot_hi": hi, "n_tasks": g["task"].nunique(), "n_families": g["family"].nunique()})
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def figure_lines(t: pd.DataFrame, p: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    a = t[(t["population"] == "every gated task") & (t["rung"] != "(ii) - (i)")]
    for k, (rung, g) in enumerate(a.groupby("rung", sort=False)):
        g = g.set_index("statistic")
        for j, st in enumerate(("da", "majority", "informative")):
            r = g.loc[st]
            x = j + (k - .5) * .3
            ax.bar(x, r["value"], .28, color=S.SERIES[k], alpha=.85 if st != "majority" else .35,
                   label=f"{rung} ({int(r['n_tasks'])} tasks, {int(r['n_pairs'])} pairs)" if j == 0 else None)
            ax.errorbar(x, r["value"], yerr=[[r["value"] - r["family_boot_lo"]], [r["family_boot_hi"] - r["value"]]],
                        color=S.INK, lw=.8, capsize=2)
            ax.plot([x, x], [r["line_range_lo"], r["line_range_hi"]], color=S.SERIES[k], lw=3, alpha=.5, solid_capstyle="butt")
            pp = p[p["rung"] == rung]
            ax.scatter(np.full(len(pp), x + .1), pp[st], s=8, color=S.INK, zorder=3, lw=0)
    ax.axhline(0, color=S.MUTED, lw=.6)
    ax.set_xticks(range(3)); ax.set_xticklabels(["DA", "Majority baseline (reference oracle)", "Informative DA (DA − majority)"])
    ax.set_ylabel("Share of gated tasks"); ax.grid(color=S.GRID, lw=.6, axis="y"); S.clean(ax)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.suptitle("Do the small members of public lines rank the lines like the large ones? Decision = a line pair, "
                 "task above chance at both rungs (Wilson rule).\nBlack bar: 95 % family-cluster bootstrap (lines fixed); "
                 "wide band: leave-one-line-out range for (ii), per-pair range for (i); dots: line pairs. "
                 "Between-lab decisions, not the ladder's one-axis ones.", fontsize=6.8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    t.to_csv(path.with_suffix(".csv"), index=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(S.RC)
    pd.set_option("display.width", 250)
    for checkpoint in CHECKPOINTS:
        sfx = "" if checkpoint == "release" else f"_{checkpoint}"
        d = released(checkpoint)
        cov = d.groupby("model")["task"].nunique()
        print(f"== checkpoint {checkpoint}; tasks per base model:", cov.to_dict())
        g = gate_share(d)
        figure_gate(g, OUT / f"external_scale_gate_share{sfx}.png", checkpoint)
        x = decisions(d)
        t, p = line_table(x)
        p.to_csv(OUT / f"external_scale_lines_da_size_pairs_multi_axes{sfx}.csv", index=False)
        figure_lines(t, p, OUT / f"external_scale_lines_da_size_multi_axes{sfx}.png")
        print(g[g["model"].str.startswith("bin") | g["model"].str.startswith("ladder")].round(3).to_string(index=False))
        print(t.round(3).to_string(index=False))
        print(p.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
