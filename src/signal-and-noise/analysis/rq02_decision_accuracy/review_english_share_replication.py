"""ARR review (R1 W2: one recipe, a fixed 50 % English share): do the ladder's findings replicate on the
36-model English-share sweep? A companion to `review_english_share.py`, whose loader, gate, DA rows and
bootstrap it reuses; the two sweeps are set side by side as replications, never pooled (CLAUDE.md).

Four readings, each computed the same way on both sweeps (accuracy, parent tasks, trained languages, gated at
the proxy and the reference, family-cluster bootstrap with the same replicates for every size, so differences
between sizes are paired):

  trend    DA-size per proxy (175M, 350M, 600M) and the change 175M -> 600M. 36-sweep: `matched` DA against
           1B (3 English-share decisions per seed, seeds as `--seeds`). Ladder: mono- and multi-axis DA from
           `da_all_per_task_both_axes.csv` (seed 1904) against 1B (same proxies, same reference) and against
           1.7B (the paper's reference). `all gated` takes every gated task at each size; `fixed` only the
           tasks gated at all three proxies (rule 13).
  gate     share of benchmark tasks above chance per size (rq00's gate), by answer format (letter: a family
           with an rf_ twin, as `review_english_share.gate_table`), and the change from 175M to 1B, on the tasks with
           a verdict at every size. Ladder:
           the committed `predictivity` mask, original tasks in trained languages only (no rf_/bBPB twins: the
           sweep has none).
  family   per-family DA (mean over gated trained tasks of the task's DA, pooled over proxies 175M and 350M
           against 1B on the sweep; on the ladder the same, and 350M/600M against 1.7B, the same ratios), Spearman
           over the families both keep (interval: tasks resampled within family on each sweep; leave-one-family-
           out range; top-3 / bottom-3 overlap), and over the task names they share (task bootstrap).
  effect   median |difference| between the two models of a decision over the same-size seed SD, the
           ladder's D5 effect size, at each size of the sweep (seeds 28, 1797, 1904 for the SD).

Outputs (rq02_decision_accuracy/pretraining/predictivity/review/):
    english_share_replication_da_size_trend_both_axes.csv     per (sweep, axes, ref, population, size) + diffs
    english_share_replication_gate.csv                        per (sweep, format, size) + 175M -> 1B diff
    english_share_replication_da_size_by_family_both_axes.csv per family and sweep, with the Spearman rows
    english_share_replication_effect.csv                      effect over seed SD, per size

    cd src/signal-and-noise && PYTHONPATH=$PWD:$PWD/.. OPENBLAS_NUM_THREADS=2 \\
      ../../.venv/bin/python analysis/rq02_decision_accuracy/review_english_share_replication.py
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[3])]

from analysis import grids as G  # noqa: E402
from analysis.paths import DECISION_ACCURACY  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import load_mask  # noqa: E402
from analysis.rq02_decision_accuracy import review_english_share as rs  # noqa: E402
from analysis.utils import benchmark_family, passes_gate, trained_tasks  # noqa: E402

LADDER = DECISION_ACCURACY / "pretraining" / "predictivity" / "da_all_per_task_both_axes.csv"
LETTER = {G.base(v["benchmark"]) for k, v in json.loads(rs.TASKS_JSON.read_text())["tasks"].items() if k.startswith("rf_")}
FAMILY_PROXIES = ["175M", "350M"]


def band(reps) -> tuple[float, float]:
    return np.nanpercentile(reps, 2.5), np.nanpercentile(reps, 97.5)


def ladder_tasks() -> pd.DataFrame:
    """The ladder's per-task DA, long: task, family, axes, size, ref, da; original accuracy tasks only."""
    w = pd.read_csv(LADDER)
    w["family"] = w["task"].map(benchmark_family)
    w = w[(w["family"] == w["family"].map(G.base)) & ~w["family"].isin(["bpb", "loss"])]
    mask = load_mask("predictivity")
    rows = []
    for ref, col in (("1B", "decision_acc_size_{}_to_1B"), ("1.7B", "decision_acc_size_{}")):
        for size in rs.PROXIES:
            g = w[["task", "family", "axes"]].assign(size=size, ref=ref, da=w[col.format(size)])
            rows.append(g[passes_gate(mask, g["task"], size, ref).to_numpy()])
    return pd.concat(rows).dropna(subset=["da"]).reset_index(drop=True)


def sweep_tasks(seeds) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """The sweep's per-task `matched` DA (mean over the seeds), trained tasks only; also the finals and gate."""
    rs.VLLM_SEEDS = list(seeds)
    d = rs.finals()
    ok = rs.gate(d)
    x = rs.da_rows(d, ok)
    x = x[(x["variant"] == "matched") & (x["group"] != "untrained")].dropna(subset=["da"])
    t = x.groupby(["task", "family", "size"], as_index=False)["da"].mean()
    return t.assign(axes="mono-axis", ref=rs.REF), d, ok


def trend(t: pd.DataFrame, sweep: str, rng, draws: dict | None = None) -> list[dict]:
    """DA per proxy and the paired changes between proxies, family bootstrap, for one (sweep, axes, ref); `draws`,
    when given, collects each (population, size)'s replicates, for the differences between the sweeps."""
    out = []
    fams = t["family"].unique()
    W = pd.DataFrame(np.stack([np.bincount(rng.integers(0, len(fams), len(fams)), minlength=len(fams))
                               for _ in range(rs.N_BOOT)]), columns=fams)
    V = t.pivot_table(index=["task", "family"], columns="size", values="da").reindex(columns=rs.PROXIES)
    for pop, v in (("all gated", V), ("fixed", V.dropna())):
        w = W[v.index.get_level_values("family")].to_numpy()                      # (B, tasks)
        reps, pt = {}, {}
        for s in rs.PROXIES:
            m = v[s].notna().to_numpy()
            reps[s] = (w[:, m] * v[s].to_numpy()[m]).sum(1) / w[:, m].sum(1)
            pt[s] = v[s][m].mean()
            if draws is not None:
                draws[(pop, s)] = (pt[s], reps[s])
            out.append({"sweep": sweep, "population": pop, "size": s, "value": pt[s], **dict(zip(("lo", "hi"), band(reps[s]))),
                        "n_tasks": int(m.sum()), "n_families": v[s].dropna().index.get_level_values("family").nunique()})
        for a, b in (("175M", "350M"), ("350M", "600M"), ("175M", "600M")):
            out.append({"sweep": sweep, "population": pop, "size": f"{b} - {a}", "value": pt[b] - pt[a],
                        **dict(zip(("lo", "hi"), band(reps[b] - reps[a])))})
    return out


def gate_shares(p: pd.DataFrame, sweep: str, sizes: list, rng) -> list[dict]:
    """p: task, family, size, pass (0/1). Share above chance per size and format, and the first -> last change."""
    out = []
    p = p.assign(format=np.where(p["family"].isin(LETTER), "letter", "answer string"))
    for fmt in ["all", "letter", "answer string"]:
        q = p if fmt == "all" else p[p["format"] == fmt]
        V = q.pivot_table(index=["task", "family"], columns="size", values="pass").reindex(columns=sizes).dropna()   # a verdict at every size: paired
        fams = V.index.get_level_values("family")
        u = fams.unique()
        W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(rs.N_BOOT)])[:, u.get_indexer(fams)]
        reps = {}
        for s in sizes:
            m = V[s].notna().to_numpy()
            reps[s] = (W[:, m] * V[s].to_numpy()[m]).sum(1) / W[:, m].sum(1)
            out.append({"sweep": sweep, "format": fmt, "size": s, "share_above_chance": V[s][m].mean(),
                        **dict(zip(("lo", "hi"), band(reps[s]))), "n_tasks": int(m.sum()), "n_families": fams[m].nunique()})
        a, b = sizes[0], sizes[-1]
        out.append({"sweep": sweep, "format": fmt, "size": f"{b} - {a}", "share_above_chance": out[-1]["share_above_chance"] - out[-len(sizes)]["share_above_chance"],
                    **dict(zip(("lo", "hi"), band(reps[b] - reps[a])))})
    return out


def family_table(sweep_t: pd.DataFrame, ladder_t: pd.DataFrame, rng) -> pd.DataFrame:
    """Per-family DA on both sweeps, and the Spearman over common families and tasks. The sweep: 175M/350M -> 1B.
    The ladder, twice: the same proxies and reference, and 350M/600M -> 1.7B (the same proxy-to-reference ratios,
    ~5.7x and ~2.9x, against the paper's reference)."""
    lad = ladder_t[ladder_t["axes"] == "mono-axis"]
    sets = {"36-sweep": sweep_t[sweep_t["size"].isin(FAMILY_PROXIES)],
            "ladder 175M/350M -> 1B": lad[(lad["ref"] == "1B") & lad["size"].isin(FAMILY_PROXIES)],
            "ladder 350M/600M -> 1.7B": lad[(lad["ref"] == "1.7B") & lad["size"].isin(["350M", "600M"])]}
    per_task = {k: t.groupby(["task", "family"])["da"].mean() for k, t in sets.items()}
    fam = pd.DataFrame({k: v.groupby(level="family").mean() for k, v in per_task.items()})
    fam = fam.join(pd.DataFrame({f"n_tasks {k}": v.groupby(level="family").size() for k, v in per_task.items()}))
    fam = fam.rename_axis("family").reset_index()

    def resampled(s: pd.Series, keep) -> pd.Series:      # tasks resampled within family, then the family mean
        s = s[s.index.get_level_values("family").isin(keep)]
        return s.groupby(level="family").apply(lambda g: rng.choice(g.to_numpy(), len(g)).mean()).reindex(keep)

    rho = lambda a, b: spearmanr(a, b).statistic
    rows = []
    for k in list(sets)[1:]:
        common = fam.dropna(subset=["36-sweep", k])["family"].tolist()
        f = fam.set_index("family").loc[common]
        reps = [rho(resampled(per_task["36-sweep"], common), resampled(per_task[k], common)) for _ in range(rs.N_BOOT)]
        lofo = [rho(f["36-sweep"].drop(c), f[k].drop(c)) for c in common]
        top = lambda col, asc: set(f[col].sort_values(ascending=asc).index[:3])
        rows.append({"family": f"spearman, common families, 36-sweep vs {k}", "value": rho(f["36-sweep"], f[k]),
                     "lo": band(reps)[0], "hi": band(reps)[1], "lofo_min": min(lofo), "lofo_max": max(lofo), "n": len(common),
                     "top3_overlap": len(top("36-sweep", False) & top(k, False)),
                     "bottom3_overlap": len(top("36-sweep", True) & top(k, True))})
        pt = {j: per_task[j].droplevel("family") for j in ("36-sweep", k)}
        tasks = sorted(set(pt["36-sweep"].index) & set(pt[k].index))
        a, b = pt["36-sweep"].reindex(tasks).to_numpy(), pt[k].reindex(tasks).to_numpy()
        reps = [rho(a[i], b[i]) for i in (rng.integers(0, len(tasks), len(tasks)) for _ in range(rs.N_BOOT))]
        rows.append({"family": f"spearman, common tasks, 36-sweep vs {k}", "value": rho(a, b), "lo": band(reps)[0],
                     "hi": band(reps)[1], "n": len(tasks)})
    return pd.concat([fam.sort_values("36-sweep", ascending=False), pd.DataFrame(rows)], ignore_index=True)


def effect(d: pd.DataFrame, ok: pd.Series) -> pd.DataFrame:
    """Median |score(a) - score(b)| of a decision over the same-size seed SD (pooled over the mixes), per size;
    `_lo`/`_hi`: the weighted median under a benchmark-family bootstrap (as review_scale_trend's effect medians, the
    seed SD held fixed; the three configurations are not resampled)."""
    Y = d.pivot_table(index=["task", "size", "seed"], columns="mix", values="primary_score")
    trained = d.drop_duplicates("task").set_index("task")["group"] != "untrained"
    family = d.drop_duplicates("task").set_index("task")["family"]
    rng = np.random.default_rng(0)
    rows = []
    for size in rs.PROXIES + [rs.REF]:
        r = []
        for task in trained.index[trained]:
            if not ok.get((task, size), False):
                continue
            y = Y.loc[(task, size)]
            sd = np.sqrt((y.std(ddof=1) ** 2).mean())
            r += [(abs(y[a] - y[b]).to_numpy() / sd, family[task]) for a, b in combinations(rs.MIXES, 2)] if sd > 0 else []
        z = np.concatenate([v for v, _ in r])
        f = np.concatenate([[fam] * len(v) for v, fam in r])
        o = np.argsort(z)
        codes, fams = pd.factorize(f[o])
        med = []
        for _ in range(rs.N_BOOT):
            c = np.cumsum(np.bincount(rng.integers(0, len(fams), len(fams)), minlength=len(fams))[codes])
            med.append(z[o][np.searchsorted(c, c[-1] / 2)] if c[-1] > 0 else np.nan)
        rows.append({"size": size, "median_delta_over_seed_sd": np.median(z), **dict(zip(("median_delta_over_seed_sd_lo",
                     "median_delta_over_seed_sd_hi"), band(med))), "share_z_above_2": np.mean(z / np.sqrt(2) > 2),
                     "n_decisions": len(z), "n_families": len(fams)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[28, 1797, 1904], help="the sweep's seeds (C7's headline: all three)")
    seeds = ap.parse_args().seeds
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 250)
    st, d, ok = sweep_tasks(seeds)
    lt = ladder_tasks()

    sweep_draws, ladder_draws = {}, {}
    rows = trend(st, "36-sweep", rng, sweep_draws)
    for (axes, ref), g in lt.groupby(["axes", "ref"]):
        rows += [{**r, "axes": axes, "ref": ref} for r in trend(g, "ladder", rng, ladder_draws.setdefault((axes, ref), {}))]
    # the sweep minus the ladder, same proxy and reference (1B): two independent bootstraps (families of each sweep)
    for (axes, ref), dr in ladder_draws.items():
        if ref == rs.REF:
            rows += [{"sweep": "36-sweep - ladder", "population": pop, "size": s, "value": sweep_draws[pop, s][0] - v,
                      **dict(zip(("lo", "hi"), band(sweep_draws[pop, s][1] - r))), "axes": axes, "ref": ref}
                     for (pop, s), (v, r) in dr.items()]
    tr = pd.DataFrame(rows)
    tr[["axes", "ref"]] = tr[["axes", "ref"]].fillna({"axes": "mono-axis", "ref": rs.REF})
    tr.to_csv(rs.OUT / "english_share_replication_da_size_trend_both_axes.csv", index=False)
    print(tr.round(3).to_string(index=False))

    sw = rs.gate(d).astype(float).rename("pass").reset_index()
    sw = sw.join(d.drop_duplicates("task").set_index("task")[["family", "group"]], on="task")
    mask = load_mask("predictivity").stack().dropna().astype(float).rename("pass").reset_index().rename(columns={"level_1": "size"})
    mask["family"] = mask["task"].map(benchmark_family)
    mask = mask[(mask["family"] == mask["family"].map(G.base)) & ~mask["family"].isin(["bpb", "loss"])
                & mask["task"].isin(trained_tasks(50, "A"))]       # rule 2: L50-A trains every language any build trains
    common = set(sw["family"]) & set(mask["family"])
    gt = pd.DataFrame(gate_shares(sw[sw["group"] != "untrained"], "36-sweep", rs.PROXIES + [rs.REF], rng)
                      + gate_shares(mask, "ladder", rs.PROXIES + [rs.REF], rng)
                      + gate_shares(mask, "ladder, 90M -> 1.7B", ["90M", "175M", "350M", "600M", "1B", "1.7B"], rng)
                      + gate_shares(mask[mask["family"].isin(common)], "ladder, common families", rs.PROXIES + [rs.REF], rng)
                      + gate_shares(sw[(sw["group"] != "untrained") & sw["family"].isin(common)], "36-sweep, common families",
                                    rs.PROXIES + [rs.REF], rng))
    gt.to_csv(rs.OUT / "english_share_replication_gate.csv", index=False)
    print(gt.round(3).to_string(index=False))

    ft = family_table(st, lt, rng)
    ft.to_csv(rs.OUT / "english_share_replication_da_size_by_family_both_axes.csv", index=False)
    print(ft.round(3).to_string(index=False))

    ef = effect(d, ok)
    ef.to_csv(rs.OUT / "english_share_replication_effect.csv", index=False)
    print(ef.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
