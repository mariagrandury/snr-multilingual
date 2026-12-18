"""ARR review J, complement (z9kP main + Q1, Uas1 W2): beyond the ladder's 3B, read the public base models from
four more angles, and settle which null J2's line agreement is read against.

Same data, models, checkpoint choice (`CHECKPOINTS`), exclusions and gate as `review_external_scale.py`, whose
`released`, `decisions` and `family_weights` this script reuses: base / pretrained releases only, parent tasks
only (rule 6), the one-sided 95 % Wilson rule over chance at both ends of every decision (rule 1), >= MIN_PAIRS
line pairs per decision cell (rule 5). Between-lab decisions with large effects, a different harness snapshot and
unknown token counts: every number is a model-size statement, never pooled with the ladder.

1. The null of a line decision. A decision is a line pair on one task; it agrees when the proxy members order
   the pair like the reference members. Per pair p with sign shares q^proxy_p(v), q^ref_p(v) over its tasks
   (v in {-1, 0, +1}), the candidates, each pooled over pairs weighed by tasks as J2 does:
     coin            0.5. Ignores that one lab beats another on most tasks, so DA - coin mixes the lab gap
                     (visible without any benchmark) with what the benchmark adds.
     oracle_majority max_v q^ref_p(v): the best constant prediction, chosen by READING THE REFERENCE. Not a null
                     (rule 11 leakage); it is the ceiling of any per-pair constant, so DA - oracle is a strict
                     lower bound (the old "informative DA").
     proxy_majority  q^ref_p(v*), v* the order the proxy members give on most tasks: a leakage-free COMPETITOR
                     (it reads the proxy, pooled over tasks), not a null. DA - proxy_majority asks whether
                     reading each task beats reading the proxy's pooled verdict.
     independence    sum_v q^proxy_p(v) q^ref_p(v): the expected DA when, within a pair, the reference outcomes
                     are permuted across tasks (proxy and reference marginals kept, their task-level link
                     broken). DA - independence is the numerator of Cohen's kappa. THIS is the null of "the proxy
                     reading of a task carries information about that task's reference order". The p-value is
                     the share of 2000 such permutations whose pooled DA reaches the observed one. A shuffle
                     WITHIN A TASK across pairs is not used: its expectation depends on how each pair is
                     oriented (a vs b), which is arbitrary.
     size_ref /      the line whose reference (proxy) member has more parameters wins: no score read at all.
     size_proxy      A parameter tie scores 0.5.
   Intervals: a cluster bootstrap over benchmark families (`fam_*`), the same with the line pairs resampled too
   (`two_way_*`), and the leave-one-line-out range (`lolo_*`, only where >= MIN_PAIRS pairs stay). 1000 reps.
2a. Size tiers, a ranking-of-models view. Each line's member nearest a tier, fixed before reading any score:
   ~1B (gemma-3 1b, Qwen3 1.7B, OLMo-2 1B), 4-8B (gemma-3 4b, Qwen3 8B, OLMo-2 7B, Olmo-3 7B, Apertus 8B),
   >= 14B (gemma-3 27b, Qwen3 14B, OLMo-2 32B, Olmo-3 32B, Apertus 70B). Per tier pair: the pair-decision table
   of 1, and per task the Spearman rho of the lines' order small vs large (tasks with every line scored), against
   its permutation null (the mean rho of a task's small order with ANOTHER task's large order, exact).
2b. Late checkpoints at 3-8B (the plan's J3). Step series, pretraining only (no mid-training, no post-training):
   Apertus-8B-2509 (step* revisions, to 15T), Olmo-3-1025-7B (stage1-*, to 6T), SmolLM3-3B-checkpoints (stage1-3,
   to 9.9T). A checkpoint's x is its share of its own pretraining tokens (no Chinchilla multiple exists for
   these, `!!! RULE 3`). DA-ckpt: the three runs' order at fraction f (nearest checkpoint within 0.06) against
   their order at the end of pretraining, 3 pairs, gated at both. SNR (relative std, `snr_variants.rel_std_snr`):
   noise = residual SD around a line (`utils.checkpoint_noise`) over each 7-8B run's checkpoints in its last
   20 % (+ 0.02 tolerance; these checkpoints are not on rule 4's k/20 grid, `!!! RULE 4`; two saves within 0.5 %
   of the run are one point), signal = the 4 public 7-9B base models' finals (Qwen3-8B, OLMo-2-7B, Olmo-3-7B and
   Apertus-8B at pretrain end). Compared with the ladder's 1.7B SNR (rq03 `snr_rel_std_1.7B`) on the shared tasks:
   Spearman rho of the task ranks and the median log10 ratio, family-bootstrapped. Between-lab signal is not the
   ladder's design signal, so the level is context and the rank agreement is the claim.
2c. Size gap. Every line pair and every choice of proxy members (a_s, b_s) and reference members (a_r > a_s,
   b_r > b_s) within a line, the two members of a side within 3x in parameters (size-matched): one decision
   cell ("quadruple"), gated on its own four models (half of each side above chance). Pooled by the proxy
   side's geometric-mean size (<0.8B, 0.8-2B, 2-5B, 5-15B), a bin needing >= MIN_PAIRS distinct line pairs.
   Plus a weighted least-squares slope of each quadruple's DA - independence on log10 proxy size and log10
   (reference / proxy), family-bootstrapped. Quadruples share models, so their count is not a sample size;
   the family bootstrap and the leave-one-line-out range are the intervals.
2d. acc vs acc_norm. The parquet carries no BPB or log-probability metric (`perplexity` is empty), only
   acc_norm (length-normalised log-likelihood choice) on 116 tasks, and on the letter-answer families
   (belebele, blend, cultural_bench_easy, oall_exams) it equals acc, so only the tasks where the two differ for
   some model are read. On the tasks every model of a decision scores with both, gated with both: DA under acc -> acc, acc_norm -> acc_norm and acc_norm -> acc, paired
   differences family-bootstrapped. acc_norm is still an accuracy of an argmax, not the paper's continuous
   bBPB, so this tests the normalisation, not the likelihood-score recommendation.

Outputs (pretraining/predictivity/review/; 1, 2a, 2c and 2d also as `_pretrain_end`):
    external_complement_da_size_baselines_multi_axes.csv / .png      1 + 2a (J2 rungs and the tier pairs)
    external_complement_da_size_tiers_rho_multi_axes.csv             2a per-task Spearman
    external_complement_da_ckpt_multi_axes.csv / .png                2b DA-ckpt, external and ladder 1.7B
    external_complement_snr_7_9B.csv / .png                          2b SNR per task, both sides; summary in _summary
    external_complement_da_size_by_size_gap_multi_axes.csv / .png    2c bins and slopes; quadruples in _quadruples
    external_complement_da_size_acc_vs_acc_norm_multi_axes.csv / .png  2d

    cd src/signal-and-noise && PYTHONPATH=$PWD:$PWD/.. OPENBLAS_NUM_THREADS=2 \\
      ../../.venv/bin/python analysis/rq10_size_generalisation/review_external_complement.py
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[3])]

from analysis import grids as G  # noqa: E402
from analysis import style as S  # noqa: E402
from analysis.paths import NOISE_AND_SNR  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import MIN_SHARE, above_chance, task_n_items  # noqa: E402
from analysis.rq10_size_generalisation import review_external_scale as X  # noqa: E402
from analysis.utils import MIN_PAIRS, NOISE_WINDOW, benchmark_family, checkpoint_noise, parents_only  # noqa: E402
from snr.snr_variants import rel_std_snr  # noqa: E402

OUT = X.OUT
N_BOOT, N_PERM = X.N_BOOT, 2000
SIGNS = (-1.0, 0.0, 1.0)
TIERS = {"~1B": {"gemma-3": "gemma-3-1b-pt", "Qwen3": "Qwen3-1.7B-Base", "OLMo-2": "OLMo-2-0425-1B"},
         "4-8B": {"gemma-3": "gemma-3-4b-pt", "Qwen3": "Qwen3-8B-Base", "OLMo-2": "OLMo-2-1124-7B",
                  "Olmo-3": "Olmo-3-1025-7B", "Apertus": "Apertus-8B-2509"},
         ">=14B": {"gemma-3": "gemma-3-27b-pt", "Qwen3": "Qwen3-14B-Base", "OLMo-2": "OLMo-2-0325-32B",
                   "Olmo-3": "Olmo-3-1125-32B", "Apertus": "Apertus-70B-2509"}}
TIER_RUNGS = {f"{a} -> {b}": {l: (TIERS[a][l], TIERS[b][l]) for l in TIERS[a] if l in TIERS[b]}
              for a, b in combinations(TIERS, 2)}
SERIES = {"Apertus-8B-2509": "step", "Olmo-3-1025-7B": "stage1-", "SmolLM3-3B-checkpoints": "stage"}
PRETRAIN_END_TOKENS = {"Apertus-8B-2509": 15e12, "Olmo-3-1025-7B": 6e12, "SmolLM3-3B-checkpoints": 9.9e12}
SIGNAL_7_9B = ["Qwen3-8B-Base", "OLMo-2-1124-7B", "Olmo-3-1025-7B", "Apertus-8B-2509"]
LADDER_SNR = NOISE_AND_SNR / "pretraining" / X.POOL / "snr_variants_per_task.csv"
GAP_BINS = {"<0.8B": (0, 8e8), "0.8-2B": (8e8, 2e9), "2-5B": (2e9, 5e9), "5-15B": (5e9, 1.5e10)}
FRACS = [k / 10 for k in range(1, 10)]


# ---------------------------------------------------------------- the decision engine
def tensor(x: pd.DataFrame, q: str, fams: pd.Index) -> tuple[np.ndarray, pd.Index]:
    """(Q, F, 8) counts per decision cell `q` and benchmark family: n, agreements, proxy signs -1/0/+1,
    reference signs -1/0/+1. Every statistic of `pooled` is a function of these, so a family bootstrap is a
    weighted sum over F."""
    qi, qs = pd.factorize(x[q])
    fi = fams.get_indexer(x["family"])
    cols = [np.ones(len(x)), x["agree"].to_numpy(float)] + [(x["proxy_sign"] == v).to_numpy(float) for v in SIGNS] \
        + [(x["ref_sign"] == v).to_numpy(float) for v in SIGNS]
    C = np.zeros((len(qs), len(fams), 8))
    for k, c in enumerate(cols):
        np.add.at(C[:, :, k], (qi, fi), c)
    return C, qs


def pooled(Cq: np.ndarray, size_dir: np.ndarray, wq: np.ndarray | None = None) -> dict:
    """Statistics of decision cells with counts Cq (..., Q, 8), pooled over Q weighed by tasks (x `wq`, the
    pair-bootstrap multiplicities). `size_dir` (2, Q): the sign the reference / proxy parameter counts predict."""
    n = Cq[..., 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        pp, pr = Cq[..., 2:5] / n[..., None], Cq[..., 5:8] / n[..., None]
        size = [np.where(s == 0, .5, np.where(s > 0, pr[..., 2], pr[..., 0])) for s in size_dir]
        st = {"da": Cq[..., 1] / n, "coin": np.full(n.shape, .5), "oracle_majority": pr.max(-1),
              "proxy_majority": np.where(Cq[..., 4] >= Cq[..., 2], pr[..., 2], pr[..., 0]),
              "independence": (pp * pr).sum(-1), "size_ref": size[0], "size_proxy": size[1]}
        w = n * (1 if wq is None else wq)
        out = {k: np.where(w > 0, np.nan_to_num(v), 0).__mul__(w).sum(-1) / w.sum(-1) for k, v in st.items()}
    out |= {f"da_minus_{k}": out["da"] - out[k] for k in st if k != "da"}
    return out


def multiplicities(n: int, rng) -> np.ndarray:
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(N_BOOT)]).astype(float)


def perm_p(x: pd.DataFrame, q: str, rng) -> float:
    """Share of within-cell permutations of the reference signs (across tasks) whose pooled DA reaches the
    observed one: the test of DA against `independence`."""
    groups = [(g["proxy_sign"].to_numpy(), g["ref_sign"].to_numpy()) for _, g in x.groupby(q)]
    obs = sum((p == r).sum() for p, r in groups)
    perm = np.zeros(N_PERM)
    for p, r in groups:
        perm += np.array([(p == rng.permutation(r)).sum() for _ in range(N_PERM)])
    return float((1 + (perm >= obs).sum()) / (1 + N_PERM))


def infer(x: pd.DataFrame, q: str, members: dict, label: dict, p_value: bool = True) -> list[dict]:
    """The table rows of one decision set `x` (rows: q, task, family, proxy_sign, ref_sign, agree).
    `members[q]` = (line_a, line_b, proxy_a, ref_a, proxy_b, ref_b)."""
    rng = np.random.default_rng(0)
    fams = pd.Index(sorted(x["family"].unique()))
    C, qs = tensor(x, q, fams)
    m = [members[k] for k in qs]
    P = X.params
    size_dir = np.array([[np.sign(P(ra) - P(rb)) for _, _, _, ra, _, rb in m],
                         [np.sign(P(pa) - P(pb)) for _, _, pa, _, pb, _ in m]])
    pt = pooled(C.sum(1), size_dir)
    Cb = np.einsum("bf,qfk->bqk", multiplicities(len(fams), rng), C)
    fam = pooled(Cb, size_dir)
    two = pooled(Cb, size_dir, multiplicities(len(qs), rng))
    lines = sorted({l for a, b, *_ in m for l in (a, b)})
    keeps = [np.array([drop not in (a, b) for a, b, *_ in m]) for drop in lines]
    lolo = [pooled(C[k].sum(1), size_dir[:, k]) for k in keeps if k.sum() >= MIN_PAIRS]
    p = perm_p(x, q, rng) if p_value else np.nan
    rows = []
    for st in pt:
        r = {**label, "statistic": st, "value": pt[st],
             "fam_lo": np.nanpercentile(fam[st], 2.5), "fam_hi": np.nanpercentile(fam[st], 97.5),
             "two_way_lo": np.nanpercentile(two[st], 2.5), "two_way_hi": np.nanpercentile(two[st], 97.5),
             "lolo_lo": min((l[st] for l in lolo), default=np.nan), "lolo_hi": max((l[st] for l in lolo), default=np.nan),
             "n_tasks": x["task"].nunique(), "n_families": len(fams), "n_pairs": len(qs), "n_lines": len(lines),
             "n_decisions": len(x), "p_perm": p if st == "da_minus_independence" else np.nan}
        rows.append(r)
    return rows


def rung_members(rungs: dict) -> dict:
    return {f"{a} vs {b}": (a, b, rungs[a][0], rungs[a][1], rungs[b][0], rungs[b][1]) for a, b in combinations(rungs, 2)}


# ---------------------------------------------------------------- 1 + 2a
def baselines(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, rungs in (("J2 rung", X.RUNGS), ("size tier", TIER_RUNGS)):
        x = X.decisions(d, rungs)
        for rung, g in x.groupby("rung", sort=False):
            rows += infer(g, "pair", rung_members(rungs[rung]), {"group": group, "rung": rung})
    return pd.DataFrame(rows)


def tier_rho(d: pd.DataFrame) -> pd.DataFrame:
    """2a: per task, Spearman rho of the lines' order small vs large (every line scored, tier-gated as
    `decisions`), against the exact permutation null (another task's large order)."""
    rows, rng = [], np.random.default_rng(0)
    x = X.decisions(d, TIER_RUNGS)
    Y = d.pivot_table(index="task", columns="model", values="primary_score")
    for rung, lines in TIER_RUNGS.items():
        small, large = [p for p, _ in lines.values()], [r for _, r in lines.values()]
        tasks = sorted(set(x.loc[x["rung"] == rung, "task"]))
        Ys, Yl = Y.reindex(index=tasks, columns=small).dropna(), Y.reindex(index=tasks, columns=large).dropna()
        tasks = Ys.index.intersection(Yl.index)
        z = lambda M: (lambda R: (R - R.mean(1, keepdims=True)) / R.std(1, keepdims=True))(rankdata(M, axis=1))
        tasks = tasks[(Ys.loc[tasks].nunique(axis=1) == len(small)) & (Yl.loc[tasks].nunique(axis=1) == len(small))]  # no tied order
        Zs, Zl = z(Ys.loc[tasks].to_numpy()), z(Yl.loc[tasks].to_numpy())
        R = Zs @ Zl.T / len(small)                                        # rho(small_t, large_t')
        fam = pd.Index([G.base(benchmark_family(t)) for t in tasks])
        fi, fu = pd.factorize(fam)

        def stats(wf):
            w = wf[fi]
            rho = (w * np.diag(R)).sum() / w.sum()
            null = (w @ R @ w - (w ** 2 * np.diag(R)).sum()) / (w.sum() ** 2 - (w ** 2).sum())
            return np.array([rho, null, rho - null])

        pt = stats(np.ones(len(fu)))
        reps = np.array([stats(m) for m in multiplicities(len(fu), rng)])
        for k, st in enumerate(("rho", "rho_null_permutation", "rho_minus_null")):
            rows.append({"rung": rung, "statistic": st, "value": pt[k], "fam_lo": np.nanpercentile(reps[:, k], 2.5),
                         "fam_hi": np.nanpercentile(reps[:, k], 97.5), "n_tasks": len(tasks), "n_families": len(fu),
                         "n_lines": len(small)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2c
def quadruples(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    A = d.pivot_table(index="task", columns="model", values="above")
    Y = d.pivot_table(index="task", columns="model", values="primary_score")
    fam = pd.Series({t: G.base(benchmark_family(t)) for t in Y.index})
    P, out, members = X.params, [], {}
    ladders = {l: sorted(ms, key=P) for l, ms in X.BASE.items() if len(ms) > 1}
    within = lambda a, b: max(P(a), P(b)) / min(P(a), P(b)) <= 3
    side_ok = lambda ms: (A.reindex(columns=ms).mean(axis=1) >= MIN_SHARE) | A.reindex(columns=ms).isna().all(axis=1)
    for la, lb in combinations(ladders, 2):
        for pa, ra in combinations(ladders[la], 2):
            for pb, rb in combinations(ladders[lb], 2):
                if not (within(pa, pb) and within(ra, rb)):
                    continue
                z = Y.reindex(columns=[pa, ra, pb, rb]).dropna()
                z = z[(side_ok([pa, pb]) & side_ok([ra, rb])).reindex(z.index, fill_value=True)]
                if z.empty:
                    continue
                k = f"{la}:{pa}->{ra} vs {lb}:{pb}->{rb}"
                members[k] = (la, lb, pa, ra, pb, rb)
                ps, rs = np.sign(z[pa] - z[pb]).to_numpy(), np.sign(z[ra] - z[rb]).to_numpy()
                out.append(pd.DataFrame({"q": k, "task": z.index, "family": fam[z.index].to_numpy(), "line_pair": f"{la} vs {lb}",
                                         "proxy_size": np.sqrt(P(pa) * P(pb)), "ref_size": np.sqrt(P(ra) * P(rb)),
                                         "proxy_sign": ps, "ref_sign": rs, "agree": (ps == rs).astype(float)}))
    return pd.concat(out, ignore_index=True), members


def size_gap(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    x, members = quadruples(d)
    rows = []
    for b, (lo, hi) in GAP_BINS.items():
        g = x[(x["proxy_size"] >= lo) & (x["proxy_size"] < hi)]
        lp = g["line_pair"].nunique()
        if lp < MIN_PAIRS:
            print(f"!!! RULE 5: size-gap bin {b}: {lp} line pairs < MIN_PAIRS, NaN")
            rows.append({"proxy_bin": b, "statistic": "da", "value": np.nan, "line_pairs": lp})
            continue
        rows += infer(g, "q", members, {"proxy_bin": b, "line_pairs": lp,
                                        "median_ratio": float(np.median(g.groupby("q")["ref_size"].first()
                                                                        / g.groupby("q")["proxy_size"].first()))},
                      p_value=False)
    # slope of each quadruple's DA - independence on log10 proxy and log10 ratio, family bootstrap
    rng = np.random.default_rng(1)
    fams = pd.Index(sorted(x["family"].unique()))
    C, qs = tensor(x, "q", fams)
    first = x.groupby("q")[["proxy_size", "ref_size"]].first().loc[qs]
    D = np.column_stack([np.ones(len(qs)), np.log10(first["proxy_size"]), np.log10(first["ref_size"] / first["proxy_size"])])

    def slope(Cq):
        n = Cq[:, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            pp, pr = Cq[:, 2:5] / n[:, None], Cq[:, 5:8] / n[:, None]
            yv = Cq[:, 1] / n - (pp * pr).sum(1)
        ok = n > 0
        W = np.sqrt(n[ok])
        return np.linalg.lstsq(D[ok] * W[:, None], yv[ok] * W, rcond=None)[0][1:]

    pt = slope(C.sum(1))
    reps = np.array([slope(np.einsum("f,qfk->qk", m, C)) for m in multiplicities(len(fams), rng)])
    lines = sorted({l for v in members.values() for l in v[:2]})
    lolo = np.array([slope(C.sum(1) * np.array([drop not in members[k][:2] for k in qs])[:, None]) for drop in lines])
    for k, st in enumerate(("slope_per_decade_proxy_size", "slope_per_decade_size_ratio")):
        rows.append({"proxy_bin": "all (WLS)", "statistic": st, "value": pt[k], "fam_lo": np.percentile(reps[:, k], 2.5),
                     "fam_hi": np.percentile(reps[:, k], 97.5), "lolo_lo": lolo[:, k].min(), "lolo_hi": lolo[:, k].max(),
                     "n_tasks": x["task"].nunique(), "n_families": len(fams), "n_pairs": len(qs),
                     "line_pairs": x["line_pair"].nunique()})
    q = x.groupby("q").agg(line_pair=("line_pair", "first"), proxy_size=("proxy_size", "first"),
                           ref_size=("ref_size", "first"), tasks=("task", "size"), da=("agree", "mean")).reset_index()
    return pd.DataFrame(rows), q


# ---------------------------------------------------------------- 2b
def step_series() -> pd.DataFrame:
    d = pd.read_parquet(X.REF_HF, columns=["task", "model", "model_revision", "model_tokens", "primary_score",
                                           "num_instances", "metrics"])
    d = d[d["model"].isin(SERIES) & (d["model_revision"] != "main")]
    d = d[[r.startswith(SERIES[m]) for m, r in zip(d["model"], d["model_revision"])]]   # pretraining only
    d = parents_only(d.dropna(subset=["primary_score"]))
    d = d[~d["task"].str.startswith("agieval") & (d["task"] != "arabic_leaderboard_complete")]
    d["frac"] = d["model_tokens"] / d["model"].map(PRETRAIN_END_TOKENS)
    d = d[d["frac"] <= 1 + 1e-6]
    # one point per save: two revisions within 0.5 % of the run (SmolLM3's two namings, Olmo-3 1272k/1273k) keep the later
    d = d.sort_values("frac")
    d["slot"] = (d["frac"] / 0.005).round()
    d = d.drop_duplicates(["model", "task", "slot"], keep="last")
    d["acc_norm"] = d["metrics"].map(lambda m: m.get("acc_norm") if m is not None else None).astype(float)
    n = d["num_instances"].fillna(d["task"].map(task_n_items))
    d["above"] = above_chance(d["primary_score"].to_numpy(), d["task"].to_numpy(), n.to_numpy()).to_numpy()
    d["above_n"] = above_chance(d["acc_norm"].to_numpy(), d["task"].to_numpy(), n.to_numpy()).to_numpy()
    d["family"] = d["task"].map(lambda t: G.base(benchmark_family(t)))
    return d.drop(columns="metrics").reset_index(drop=True)


def da_ckpt(s: pd.DataFrame) -> pd.DataFrame:
    print("!!! RULE 3: external checkpoints are read as a share of each run's pretraining tokens, not in Chinchilla multiples")
    fin = s[s["frac"] > 0.999]
    rows, members, used = [], {f"{a} vs {b}": (a, b, a, a, b, b) for a, b in combinations(SERIES, 2)}, {}
    for f in FRACS:
        e = s.assign(dist=(s["frac"] - f).abs())
        e = e[e["dist"] <= 0.06].sort_values("dist").drop_duplicates(["model", "task"])
        pieces = []
        for side, z in (("p", e), ("r", fin)):
            pieces.append(z.pivot_table(index="task", columns="model", values="primary_score").add_prefix(side))
            pieces.append(z.pivot_table(index="task", columns="model", values="above").add_prefix(side + "A"))
        W = pd.concat(pieces, axis=1)
        sc = [f"{sd}{m}" for sd in "pr" for m in SERIES]
        W = W.dropna(subset=sc)
        ok = lambda sd: (W.reindex(columns=[f"{sd}A{m}" for m in SERIES]).mean(1) >= MIN_SHARE) | \
            W.reindex(columns=[f"{sd}A{m}" for m in SERIES]).isna().all(1)
        W = W[ok("p") & ok("r")]
        x = pd.concat([pd.DataFrame({"pair": k, "task": W.index, "proxy_sign": np.sign(W[f"p{a}"] - W[f"p{b}"]).to_numpy(),
                                     "ref_sign": np.sign(W[f"r{a}"] - W[f"r{b}"]).to_numpy()}) for k, (a, b, *_) in members.items()])
        x["agree"] = (x["proxy_sign"] == x["ref_sign"]).astype(float)
        x["family"] = x["task"].map(lambda t: G.base(benchmark_family(t)))
        used[f] = set(x["task"])
        rows += [r for r in infer(x, "pair", members, {"source": "external 3-8B step series", "frac": f})
                 if r["statistic"] in ("da", "independence", "da_minus_independence", "proxy_majority", "da_minus_proxy_majority")]
    # the ladder's DA-ckpt at its 1.7B reference size on the same tasks (rq03's per-task table, multi-axis)
    lad = pd.read_csv(LADDER_SNR, usecols=lambda c: c == "task" or (c.startswith("decision_acc_ckpt_f") and c.endswith("_1.7B")))
    rng = np.random.default_rng(2)
    for f in FRACS:
        v = lad.loc[lad["task"].isin(used[f]), ["task", f"decision_acc_ckpt_f{int(f * 100)}_1.7B"]].dropna()   # ladder-gated, NaN
        fam = v["task"].map(lambda t: G.base(benchmark_family(t)))
        fi, fu = pd.factorize(fam)
        y = v.iloc[:, 1].to_numpy()
        reps = [np.bincount(fi, m[fi] * y, len(fu)).sum() / m[fi].sum() for m in multiplicities(len(fu), rng)]
        rows.append({"source": "ladder 1.7B (rq03, multi-axis design pairs)", "frac": f, "statistic": "da", "value": y.mean(),
                     "fam_lo": np.percentile(reps, 2.5), "fam_hi": np.percentile(reps, 97.5), "n_tasks": len(v),
                     "n_families": len(fu)})
    return pd.DataFrame(rows)


def snr_7_9b(s: pd.DataFrame, d_end: pd.DataFrame, score: str = "primary_score", above: str = "above") -> pd.DataFrame:
    """Per task: rel_std SNR from the 7-8B step series' last-20 % checkpoints and the 7-9B base models' finals."""
    print("!!! RULE 4: the external checkpoints are not on the k/20 grid; every save in the last 20 % (+0.02) is a point")
    win = s[(s["frac"] >= 1 - NOISE_WINDOW - 0.02) & s["model"].isin(["Apertus-8B-2509", "Olmo-3-1025-7B"])].dropna(subset=[score])
    fin = d_end[d_end["model"].isin(SIGNAL_7_9B)].dropna(subset=[score])
    gate = fin.groupby("task")[above].mean()
    rows = []
    for t, g in win.groupby("task"):
        f = fin[fin["task"] == t]
        if len(f) < len(SIGNAL_7_9B) or not (np.isnan(gate.get(t, np.nan)) or gate[t] >= MIN_SHARE):
            continue
        per = {m: (checkpoint_noise(h["frac"], h[score]), h[score].mean()) for m, h in g.groupby("model")}
        per = {m: v for m, v in per.items() if np.isfinite(v[0])}
        if len(per) < 2:
            continue
        scores = f[score].to_numpy(float)
        sig, noi, snr = rel_std_snr(np.array([v[0] for v in per.values()]), scores, np.full_like(scores, scores.std()),
                                    np.array([v[1] for v in per.values()]))
        rows.append({"task": t, "family": G.base(benchmark_family(t)), "signal_7_9B": sig, "noise_7_8B": noi, "snr_7_9B": snr,
                     "n_window_points": len(g)})
    return pd.DataFrame(rows)


def snr_compare(e: pd.DataFrame) -> pd.DataFrame:
    lad = pd.read_csv(LADDER_SNR, usecols=["task", "signal_rel_std_1.7B", "noise_rel_std_1.7B", "snr_rel_std_1.7B"])
    m = e.merge(lad, on="task").replace([np.inf, -np.inf], np.nan).dropna(subset=["snr_7_9B", "snr_rel_std_1.7B"])
    m = m[(m["snr_7_9B"] > 0) & (m["snr_rel_std_1.7B"] > 0)]
    fi, fu = pd.factorize(m["family"])
    rng = np.random.default_rng(3)
    lr = lambda a, b: np.log10(m[a].to_numpy() / m[b].to_numpy())

    def stats(idx):
        z = m.iloc[idx]
        rho = pd.Series(rankdata(z["snr_7_9B"])).corr(pd.Series(rankdata(z["snr_rel_std_1.7B"])))
        return [rho, np.median(lr("snr_7_9B", "snr_rel_std_1.7B")[idx]), np.median(lr("signal_7_9B", "signal_rel_std_1.7B")[idx]),
                np.median(lr("noise_7_8B", "noise_rel_std_1.7B")[idx])]

    groups = [np.flatnonzero(fi == k) for k in range(len(fu))]
    pt = stats(np.arange(len(m)))
    reps = np.array([stats(np.concatenate([groups[k] for k in rng.integers(0, len(fu), len(fu))])) for _ in range(N_BOOT)])
    names = ("spearman_rho_snr_7_9B_vs_ladder_1.7B", "median_log10_snr_ratio", "median_log10_signal_ratio", "median_log10_noise_ratio")
    return pd.DataFrame([{"statistic": n, "value": pt[k], "fam_lo": np.nanpercentile(reps[:, k], 2.5),
                          "fam_hi": np.nanpercentile(reps[:, k], 97.5), "n_tasks": len(m), "n_families": len(fu)}
                         for k, n in enumerate(names)]), m


# ---------------------------------------------------------------- 2d
def with_acc_norm(d: pd.DataFrame) -> pd.DataFrame:
    r = pd.read_parquet(X.REF_HF, columns=["task", "model", "model_revision", "step", "metrics"])
    r = r[r["model"].isin(d["model"].unique())]
    r["acc_norm"] = r["metrics"].map(lambda m: m.get("acc_norm") if m is not None else None).astype(float)
    d = d.merge(r.drop(columns="metrics").drop_duplicates(["task", "model", "model_revision", "step"]),
                on=["task", "model", "model_revision", "step"], how="left")
    n = d["num_instances"].fillna(d["task"].map(task_n_items))
    d["above_n"] = above_chance(d["acc_norm"].to_numpy(), d["task"].to_numpy(), n.to_numpy()).to_numpy()
    d["above_both"] = np.fmin(d["above"], d["above_n"]).where(d["above"].notna() & d["above_n"].notna())
    # a letter-answer task scores one token per option, so its acc_norm IS its acc (belebele, blend,
    # cultural_bench_easy, oall_exams): only tasks where the two differ for some model compare two scores
    differ = (d["acc_norm"] - d["primary_score"]).abs().gt(1e-9).groupby(d["task"]).any()
    return d[d["task"].isin(differ[differ].index)]


def acc_vs_norm(d: pd.DataFrame) -> pd.DataFrame:
    d = with_acc_norm(d)
    rows = []
    for group, rungs in (("J2 rung", X.RUNGS), ("size tier", TIER_RUNGS)):
        a = X.decisions(d.dropna(subset=["acc_norm"]), rungs, "primary_score", "above_both")
        n = X.decisions(d.dropna(subset=["acc_norm"]), rungs, "acc_norm", "above_both")
        k = ["rung", "task", "pair"]
        m = a.merge(n[k + ["proxy_sign", "ref_sign"]], on=k, suffixes=("", "_n"))
        variants = {"acc -> acc": m.assign(),
                    "acc_norm -> acc_norm": m.assign(proxy_sign=m["proxy_sign_n"], ref_sign=m["ref_sign_n"]),
                    "acc_norm -> acc": m.assign(proxy_sign=m["proxy_sign_n"])}
        for rung, _ in m.groupby("rung", sort=False):
            mem = rung_members(rungs[rung])
            fams = pd.Index(sorted(m.loc[m["rung"] == rung, "family"].unique()))
            Cs = {}
            for v, x in variants.items():
                x = x[x["rung"] == rung].assign(agree=lambda z: (z["proxy_sign"] == z["ref_sign"]).astype(float))
                Cs[v] = tensor(x, "pair", fams)
                for r in infer(x, "pair", mem, {"group": group, "rung": rung, "variant": v}, p_value=False):
                    if r["statistic"] in ("da", "independence", "da_minus_independence"):
                        rows.append(r)
            # paired differences against acc -> acc, the same family draws
            rng = np.random.default_rng(4)
            M = multiplicities(len(fams), rng)
            qs = Cs["acc -> acc"][1]
            z = np.zeros((2, len(qs)))
            base_pt, base_b = pooled(Cs["acc -> acc"][0].sum(1), z), pooled(np.einsum("bf,qfk->bqk", M, Cs["acc -> acc"][0]), z)
            for v in ("acc_norm -> acc_norm", "acc_norm -> acc"):
                C = Cs[v][0]
                pt, b = pooled(C.sum(1), z), pooled(np.einsum("bf,qfk->bqk", M, C), z)
                for st in ("da", "da_minus_independence"):
                    rows.append({"group": group, "rung": rung, "variant": f"{v} minus acc -> acc", "statistic": st,
                                 "value": pt[st] - base_pt[st], "fam_lo": np.nanpercentile(b[st] - base_b[st], 2.5),
                                 "fam_hi": np.nanpercentile(b[st] - base_b[st], 97.5), "n_tasks": m.loc[m["rung"] == rung, "task"].nunique(),
                                 "n_families": len(fams), "n_pairs": len(qs)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def _err(ax, x, r, c, mk="o", lab=None):
    ax.errorbar(x, r["value"], yerr=[[r["value"] - r["fam_lo"]], [r["fam_hi"] - r["value"]]], fmt=mk, color=c, ms=4,
                lw=.9, capsize=2, label=lab)


def figure_baselines(t: pd.DataFrame, path: Path, checkpoint: str) -> None:
    stats = ["da", "coin", "independence", "proxy_majority", "oracle_majority", "size_ref", "size_proxy"]
    rungs = list(dict.fromkeys(t["rung"]))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for k, rung in enumerate(rungs):
        g = t[t["rung"] == rung].set_index("statistic")
        n = g.loc["da"]
        lab = f"{rung} ({int(n['n_lines'])} lines, {int(n['n_tasks'])} tasks)"
        for j, st in enumerate(stats):
            _err(axs[0], j + (k - len(rungs) / 2) * .12, g.loc[st], S.CATEGORIES[k % 4] if k > 2 else S.SERIES[k], lab=lab if j == 0 else None)
        for j, st in enumerate(stats[1:]):
            r = g.loc[f"da_minus_{st}"]
            x = j + (k - len(rungs) / 2) * .12
            _err(axs[1], x, r, S.CATEGORIES[k % 4] if k > 2 else S.SERIES[k])
            if np.isfinite(r["lolo_lo"]):
                axs[1].plot([x, x], [r["lolo_lo"], r["lolo_hi"]], color=S.MUTED, lw=3, alpha=.5, solid_capstyle="butt")
    axs[0].set_xticks(range(len(stats))); axs[0].set_xticklabels(["DA"] + stats[1:], rotation=25, fontsize=7)
    axs[1].set_xticks(range(len(stats) - 1)); axs[1].set_xticklabels([f"DA − {s}" for s in stats[1:]], rotation=25, fontsize=7)
    axs[1].axhline(0, color=S.MUTED, lw=.6)
    axs[0].set_ylabel("Share of gated decisions"); axs[1].set_ylabel("Difference")
    for ax in axs:
        ax.grid(color=S.GRID, lw=.6, axis="y"); S.clean(ax)
    axs[0].legend(fontsize=6, frameon=False, loc="lower left")
    fig.suptitle("Line agreement on public base models against each null. Decision = a line pair on one task, above chance at both "
                 "ends (Wilson); pooled over pairs weighed by tasks.\nBars: 95 % family-cluster bootstrap; grey band: "
                 f"leave-one-line-out range (>= 4 lines). Independence = within-pair permutation null (kappa). Checkpoint: {checkpoint}.",
                 fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
    t.to_csv(path.with_suffix(".csv"), index=False)


def figure_gap(t: pd.DataFrame, q: pd.DataFrame, path: Path, checkpoint: str) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    b = t[t["proxy_bin"].isin(GAP_BINS)]
    for k, st in enumerate(("da", "independence", "da_minus_independence")):
        for j, bn in enumerate(GAP_BINS):
            r = b[(b["proxy_bin"] == bn) & (b["statistic"] == st)]
            if len(r) and np.isfinite(r["value"].iloc[0]):
                _err(axs[0], j + (k - 1) * .15, r.iloc[0], S.SERIES[k], lab=st if bn == "0.8-2B" else None)
    axs[0].set_xticks(range(len(GAP_BINS)))
    axs[0].set_xticklabels([f"{bn}\n({int(b[(b['proxy_bin'] == bn) & (b['statistic'] == 'da')]['line_pairs'].fillna(0).max())} line pairs)"
                            for bn in GAP_BINS], fontsize=7)
    axs[0].axhline(0, color=S.MUTED, lw=.6); axs[0].set_xlabel("Proxy size (geometric mean of the two proxy members)")
    axs[0].set_ylabel("Share of gated decisions"); axs[0].legend(fontsize=6.5, frameon=False)
    sc = axs[1].scatter(q["ref_size"] / q["proxy_size"], q["da_minus_independence"], c=np.log10(q["proxy_size"]), s=8 + q["tasks"] / 8,
                        cmap=S.SEQ, lw=0)
    axs[1].set_xscale("log"); axs[1].axhline(0, color=S.MUTED, lw=.6)
    axs[1].set_xlabel("Reference size / proxy size"); axs[1].set_ylabel("DA − independence, per quadruple")
    fig.colorbar(sc, ax=axs[1], label="log10 proxy size")
    for ax in axs:
        ax.grid(color=S.GRID, lw=.6); S.clean(ax)
    fig.suptitle("Agreement against the size gap: a decision cell is a line pair with one proxy and one reference member per line "
                 "(members within 3x per side), gated on its own four models.\nBars: 95 % family-cluster bootstrap. Quadruples share "
                 f"models (not independent). Checkpoint: {checkpoint}.", fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
    t.to_csv(path.with_suffix(".csv"), index=False)


def figure_ckpt(t: pd.DataFrame, m: pd.DataFrame, summ: pd.DataFrame, p1: Path, p2: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for k, (src, st) in enumerate((("external 3-8B step series", "da"), ("external 3-8B step series", "independence"),
                                   ("ladder 1.7B (rq03, multi-axis design pairs)", "da"))):
        g = t[(t["source"] == src) & (t["statistic"] == st)]
        ax.errorbar(g["frac"] + (k - 1) * .008, g["value"], yerr=[g["value"] - g["fam_lo"], g["fam_hi"] - g["value"]],
                    fmt="o-", ms=3, lw=.9, capsize=2, color=S.SERIES[k], label=f"{src}: {st} ({int(g['n_tasks'].median())} tasks)")
    ax.set_xlabel("Share of the run's pretraining tokens"); ax.set_ylabel("DA-ckpt (order at f vs at the end)")
    ax.grid(color=S.GRID, lw=.6); S.clean(ax); ax.legend(fontsize=6, frameon=False, loc="lower right")
    fig.suptitle("DA-ckpt beyond 3B: Apertus-8B, Olmo-3-7B and SmolLM3-3B (3 pairs) ranked at fraction f vs at pretrain end, gated "
                 "at both;\nladder 1.7B on the same tasks for context. Bars: 95 % family-cluster bootstrap.", fontsize=7)
    fig.tight_layout(); fig.savefig(p1, dpi=200); plt.close(fig)
    t.to_csv(p1.with_suffix(".csv"), index=False)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.scatter(m["snr_rel_std_1.7B"], m["snr_7_9B"], s=9, color=S.SERIES[0], lw=0)
    ax.set_xscale("log"); ax.set_yscale("log")
    lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lim, lim, color=S.MUTED, lw=.6)
    r = summ.set_index("statistic").loc["spearman_rho_snr_7_9B_vs_ladder_1.7B"]
    ax.set_xlabel("Ladder 1.7B SNR (relative std)"); ax.set_ylabel("Public 7-9B SNR (relative std)")
    ax.set_title(f"rho = {r['value']:.2f} [{r['fam_lo']:.2f}, {r['fam_hi']:.2f}], {int(r['n_tasks'])} tasks", fontsize=8)
    ax.grid(color=S.GRID, lw=.6); S.clean(ax)
    fig.suptitle("Per task SNR: noise = residual SD over the last 20 % of Apertus-8B and Olmo-3-7B pretraining; signal = std/mean "
                 "of 4 public 7-9B finals.\nInterval: 95 % family-cluster bootstrap. Between-lab signal: compare ranks, not levels.",
                 fontsize=6)
    fig.tight_layout(); fig.savefig(p2, dpi=200); plt.close(fig)
    m.to_csv(p2.with_suffix(".csv"), index=False)
    summ.to_csv(p2.with_name(p2.stem + "_summary.csv"), index=False)


def figure_norm(t: pd.DataFrame, path: Path, checkpoint: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.4))
    v = t[(t["statistic"] == "da") & ~t["variant"].str.contains("minus")]
    rungs = list(dict.fromkeys(v["rung"]))
    for k, var in enumerate(dict.fromkeys(v["variant"])):
        for j, rung in enumerate(rungs):
            r = v[(v["rung"] == rung) & (v["variant"] == var)]
            if len(r):
                _err(ax, j + (k - 1) * .15, r.iloc[0], S.SERIES[k], lab=var if j == 0 else None)
    ax.set_xticks(range(len(rungs)))
    ax.set_xticklabels([f"{r}\n({int(v[v['rung'] == r]['n_tasks'].iloc[0])} tasks)" for r in rungs], fontsize=6.5)
    ax.set_ylabel("DA"); ax.grid(color=S.GRID, lw=.6, axis="y"); S.clean(ax); ax.legend(fontsize=6.5, frameon=False)
    fig.suptitle("acc vs acc_norm (length-normalised log-likelihood choice) on the tasks every model scores with both, gated with both. "
                 f"\nBars: 95 % family-cluster bootstrap. No BPB / log-prob in the public parquet. Checkpoint: {checkpoint}.", fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
    t.to_csv(path.with_suffix(".csv"), index=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(S.RC)
    pd.set_option("display.width", 250)
    show = ["statistic", "value", "fam_lo", "fam_hi", "two_way_lo", "two_way_hi", "lolo_lo", "lolo_hi", "p_perm", "n_tasks", "n_pairs"]
    for checkpoint in X.CHECKPOINTS:
        sfx = "" if checkpoint == "release" else f"_{checkpoint}"
        d = X.released(checkpoint)
        b = baselines(d)
        figure_baselines(b, OUT / f"external_complement_da_size_baselines_multi_axes{sfx}.png", checkpoint)
        for rung, g in b.groupby("rung", sort=False):
            print(f"== {checkpoint} {rung}\n", g[[c for c in show if c in g]].round(3).to_string(index=False))
        r = tier_rho(d)
        r.to_csv(OUT / f"external_complement_da_size_tiers_rho_multi_axes{sfx}.csv", index=False)
        print(r.round(3).to_string(index=False))
        gt, q = size_gap(d)
        q.to_csv(OUT / f"external_complement_da_size_by_size_gap_multi_axes_quadruples{sfx}.csv", index=False)
        print(gt[[c for c in ["proxy_bin", "line_pairs", "median_ratio"] + show if c in gt]].round(3).to_string(index=False))
        figure_gap(gt, _quad_null(d, q), OUT / f"external_complement_da_size_by_size_gap_multi_axes{sfx}.png", checkpoint)
        n = acc_vs_norm(d)
        figure_norm(n, OUT / f"external_complement_da_size_acc_vs_acc_norm_multi_axes{sfx}.png", checkpoint)
        print(n[["group", "rung", "variant", "statistic", "value", "fam_lo", "fam_hi", "n_tasks"]].round(3).to_string(index=False))
    s = step_series()
    c = da_ckpt(s)
    print(c[["source", "frac", "statistic", "value", "fam_lo", "fam_hi", "p_perm", "n_tasks"]].round(3).to_string(index=False))
    d_end = X.released("pretrain_end")
    e = snr_7_9b(s, d_end)
    summ, m = snr_compare(e)
    en = snr_7_9b(s.assign(primary_score=s["acc_norm"]), with_acc_norm(d_end).assign(primary_score=lambda z: z["acc_norm"],
                                                                                         above=lambda z: z["above_n"]))
    both = e.merge(en, on=["task", "family"], suffixes=("", "_acc_norm")).replace([np.inf, -np.inf], np.nan).dropna(
        subset=["snr_7_9B", "snr_7_9B_acc_norm"])
    both = both[(both["snr_7_9B"] > 0) & (both["snr_7_9B_acc_norm"] > 0)]
    fi, fu = pd.factorize(both["family"])
    lr = np.log10(both["snr_7_9B_acc_norm"].to_numpy() / both["snr_7_9B"].to_numpy())
    groups, rng = [np.flatnonzero(fi == k) for k in range(len(fu))], np.random.default_rng(5)
    reps = [np.median(lr[np.concatenate([groups[k] for k in rng.integers(0, len(fu), len(fu))])]) for _ in range(N_BOOT)]
    summ = pd.concat([summ, pd.DataFrame([{"statistic": "median_log10_snr_acc_norm_over_acc_7_9B", "value": np.median(lr),
                                           "fam_lo": np.percentile(reps, 2.5), "fam_hi": np.percentile(reps, 97.5),
                                           "n_tasks": len(both), "n_families": len(fu)}])])
    figure_ckpt(c, m, summ, OUT / "external_complement_da_ckpt_multi_axes.png", OUT / "external_complement_snr_7_9B.png")
    print(summ.round(3).to_string(index=False))


def _quad_null(d: pd.DataFrame, q: pd.DataFrame) -> pd.DataFrame:
    """Per quadruple DA - independence, for the scatter."""
    x, _ = quadruples(d)
    g = x.groupby("q")
    pp = pd.concat([g["proxy_sign"].apply(lambda s, v=v: (s == v).mean()) for v in SIGNS], axis=1)
    pr = pd.concat([g["ref_sign"].apply(lambda s, v=v: (s == v).mean()) for v in SIGNS], axis=1)
    return q.set_index("q").assign(da_minus_independence=lambda z: z["da"] - (pp.to_numpy() * pr.to_numpy()).sum(1)).reset_index()


if __name__ == "__main__":
    main()
