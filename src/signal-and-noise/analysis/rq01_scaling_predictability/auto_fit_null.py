"""ARR W4(e): how many points the Figure 2 fits have, and what share of tasks
reaches R² >= 0.5 by chance. The fits and the task population are regimes.py's
(deep scheme-A seed-1904, accuracy and per-language BPB, the bBPB twins left
out): a size fit is one (task, L) over the gated rungs, a training fit one
(task, L, size) over the evaluated tenths, and a task's R² is the median over
its fits. Three readings, each against the observed shares:

  permutation   y shuffled within every fit (x fixed), refitted, --reps times
  equal points  every training fit cut to the point count of the size fit of the
                same (task, L) (the task's median count where the gate left that L
                without a size fit): evenly spaced, and random subsets (--reps),
                each with its own permutation null
  analytic      P(R² >= 0.5) of one n-point fit with no relation, R² ~ Beta(1/2, (n-2)/2)

    fit_null_points.csv    fits per point count, size and training, with the analytic chance rate
    fit_null_summary.csv   observed / null shares (both, size, training, training-only, size-only)
    fit_null.png / .csv    observed vs permutation null, share of tasks at R² >= 0.5

    cd src/signal-and-noise && PYTHONPATH=$PWD:$PWD/../../src SNR_LADDER_DIR=$PWD/data/ladder-report HF_HUB_OFFLINE=1 \
        python analysis/rq01_scaling_predictability/auto_fit_null.py --out <dir> [--cache frame.pkl]
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO), str(_REPO.parent)]
from analysis import grids as G  # noqa: E402
from analysis import style as S  # noqa: E402
from analysis.rq01_scaling_predictability.analyze import CANONICAL, MIN_RUNGS, _grid, fit_table  # noqa: E402
from analysis.rq01_scaling_predictability.regimes import MIN_POINTS, R2_SPLIT, regime_table  # noqa: E402
from analysis.utils import NON_EMB, finals, ladder_frame, on_shared_grid  # noqa: E402


def size_points(fin, pool):
    """fit_table's points: the gated rungs of each (task, L), >= MIN_RUNGS."""
    g = G.mark_gated(_grid(fin), pool, "size", "primary_score")
    g = g[~g["gated"]].assign(x=lambda d: np.log10(d["size"].map(NON_EMB)), y=lambda d: d["primary_score"].astype(float))
    g = g.dropna(subset=["x", "y"])
    return g[g.groupby(["task", "L"])["x"].transform("size") >= MIN_RUNGS]


def trajectory_points(df, pool):
    """trajectory_medians' points, one row per (task, L, size, tenth), >= MIN_POINTS per fit."""
    g0 = G.mark_gated(_grid(df), pool, "size", "primary_score")
    g0 = g0[~g0["gated"] & (g0["tokens"] > 0) & on_shared_grid(g0)]
    g0 = g0.assign(k=(g0["frac"] * 10).round()).reset_index(drop=True)
    g0 = g0[g0["k"] >= 1]
    g0 = g0.loc[(g0["frac"] - g0["k"] / 10).abs().groupby([g0["model"], g0["task"], g0["k"]]).idxmin()]
    g0 = g0.assign(x=np.log10(g0["tokens"].astype(float)), y=g0["primary_score"].astype(float))
    return g0[g0.groupby(["task", "L", "size"])["x"].transform("size") >= MIN_POINTS]


def stacks(pts, keys):
    """One (keys, X, Y) block per point count, rows = fits, for vectorised R²."""
    pts = pts.sort_values(keys + ["x"])
    out = []
    for n, g in pts.groupby(pts.groupby(keys)["x"].transform("size")):
        idx = g.groupby(keys, sort=True).size().index.to_frame(index=False)
        out.append((idx, g["x"].to_numpy().reshape(-1, n), g["y"].to_numpy().reshape(-1, n)))
    return out


def r2(X, Y):
    """R² of the straight-line fit of each row = squared Pearson r (NaN for a flat row)."""
    xc, yc = X - X.mean(1, keepdims=True), Y - Y.mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (xc * yc).sum(1) ** 2 / ((xc ** 2).sum(1) * (yc ** 2).sum(1))


def medians(blocks, perm=None):
    """Per task, the median R² over its fits; `perm` (a Generator) shuffles y within each fit first."""
    parts = [idx.assign(r2=r2(X, Y if perm is None else perm.permuted(Y, axis=1))) for idx, X, Y in blocks]
    return pd.concat(parts).dropna(subset=["r2"]).groupby("task")["r2"].median()


def cut(blocks, k_of, pick):
    """The training blocks with each fit cut to k_of(idx) of its points, columns chosen by pick(n, k, rows)."""
    out = []
    for idx, X, Y in blocks:
        k = k_of(idx)
        for kk in np.unique(k):
            m = k == kk
            cols = pick(X.shape[1], kk, m.sum())
            r = np.arange(m.sum())[:, None]
            out.append((idx[m].reset_index(drop=True), X[m][r, cols], Y[m][r, cols]))
    return out


def shares(size_m, traj_m, tasks):
    s, t = size_m.reindex(tasks) >= R2_SPLIT, traj_m.reindex(tasks) >= R2_SPLIT
    return {"size": s.mean(), "training": t.mean(), "both": (s & t).mean(),
            "training_only": int((t & ~s).sum()), "size_only": int((s & ~t).sum())}


def main(out: Path, pool: str, reps: int, seed: int, cache: Path | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    if cache and cache.is_file():
        df = pd.read_pickle(cache)
    else:
        df = ladder_frame(pool)
        if cache:
            df.to_pickle(cache)
    fin = finals(df)
    fits, _ = fit_table(fin, pool)
    reg = regime_table(fits, df, pool)
    tasks = reg.loc[~reg["task"].str.startswith("bbpb_"), "task"].to_numpy()   # Figure 2's accuracy and BPB tasks
    sp, tp = size_points(fin, pool), trajectory_points(df, pool)
    sp, tp = sp[sp["task"].isin(tasks)], tp[tp["task"].isin(tasks)]
    sb, tb = stacks(sp, ["task", "L"]), stacks(tp, ["task", "L", "size"])
    obs_s, obs_t = medians(sb), medians(tb)
    ref = reg.set_index("task").loc[tasks]
    assert np.allclose(obs_s.reindex(tasks), ref["r2_size"]) and np.allclose(obs_t.reindex(tasks), ref["r2_trajectory"]), \
        "points do not reproduce regimes.py"
    print(f"reproduces regimes.py on {len(tasks)} tasks (size and training medians)")

    counts = pd.concat([sp.groupby(["task", "L"]).size().value_counts().rename("size fits"),
                        tp.groupby(["task", "L", "size"]).size().value_counts().rename("training fits")], axis=1)
    counts.index.name = "points"
    counts = counts.fillna(0).astype(int).sort_index()
    counts["P(R2>=0.5) no relation"] = [beta.sf(R2_SPLIT, .5, (n - 2) / 2) for n in counts.index]
    counts.to_csv(out / "fit_null_points.csv")

    # equal points: each training fit cut to its (task, L) size-fit count
    n_size = sp.groupby(["task", "L"]).size()
    task_n = n_size.groupby("task").median().round().astype(int)
    k_of = lambda idx: np.array([n_size.get((t, L), task_n[t]) for t, L in zip(idx["task"], idx["L"])])
    even = lambda n, k, m: np.tile(np.linspace(0, n - 1, k).round().astype(int), (m, 1))
    rand = lambda n, k, m: np.sort(rng.random((m, n)).argsort(1)[:, :k], axis=1)
    tb_even = cut(tb, k_of, even)
    eq_even = medians(tb_even)

    rows = [{"reading": "observed", **shares(obs_s, obs_t, tasks)},
            {"reading": "observed, training cut to size-fit points (evenly spaced)", **shares(obs_s, eq_even, tasks)}]
    runs = {"permutation null (size and full training fits)":
                [shares(medians(sb, rng), medians(tb, rng), tasks) for _ in range(reps)],
            "permutation null (training cut to size-fit points, evenly spaced)":
                [shares(medians(sb, rng), medians(tb_even, rng), tasks) for _ in range(reps)],
            "observed, training cut to size-fit points (random subsets)":
                [shares(obs_s, medians(cut(tb, k_of, rand)), tasks) for _ in range(reps)]}
    for name, r in runs.items():
        r = pd.DataFrame(r)
        for stat, v in (("mean", r.mean()), ("2.5%", r.quantile(.025)), ("97.5%", r.quantile(.975))):
            rows.append({"reading": f"{name} [{stat}]", **v.to_dict()})
    summary = pd.DataFrame(rows).assign(n_tasks=len(tasks), reps=reps)
    summary.to_csv(out / "fit_null_summary.csv", index=False)
    per_task = pd.DataFrame({"size fits": sp.groupby("task")["L"].nunique(),
                             "training fits": tp.drop_duplicates(["task", "L", "size"]).groupby("task").size()})
    with pd.option_context("display.width", 220, "display.max_colwidth", 80):
        print(counts.to_string()); print(per_task.describe().round(2).to_string()); print(summary.round(3).to_string(index=False))

    # figure: observed share vs the permutation null (mean, 95 % range), three fit kinds
    s = summary.set_index("reading")
    bars = [("size fits", "observed", "permutation null (size and full training fits)", "size"),
            ("training fits", "observed", "permutation null (size and full training fits)", "training"),
            ("training fits,\nsize-fit points", "observed, training cut to size-fit points (evenly spaced)",
             "permutation null (training cut to size-fit points, evenly spaced)", "training")]
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    x = np.arange(len(bars))
    obs = [s.loc[o, c] for _, o, _, c in bars]
    nul = [s.loc[f"{n} [mean]", c] for _, _, n, c in bars]
    lo = [s.loc[f"{n} [2.5%]", c] for _, _, n, c in bars]
    hi = [s.loc[f"{n} [97.5%]", c] for _, _, n, c in bars]
    pd.DataFrame({"fits": [b[0].replace("\n", " ") for b in bars], "observed": obs, "null_mean": nul, "null_lo": lo,
                  "null_hi": hi}).to_csv(out / "fit_null.csv", index=False)     # the figure's data (rule 12)
    ax.bar(x - .2, obs, .38, color=S.SERIES[0], label="observed")
    ax.bar(x + .2, nul, .38, color=S.MUTED, label="permutation null",
           yerr=[np.subtract(nul, lo), np.subtract(hi, nul)], capsize=2)
    for xi, v in zip(x, obs):
        ax.text(xi - .2, v + .01, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    for xi, v in zip(x, nul):
        ax.text(xi + .2, v + .03, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, [b[0] for b in bars], fontsize=8)
    ax.set_ylabel(f"share of tasks, median R² ≥ {R2_SPLIT}")
    ax.set_ylim(0, 1.1)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    S.clean(ax)
    fig.tight_layout()
    fig.savefig(out / "fit_null.png", dpi=200)
    print(f"wrote {out}/fit_null_points.csv, fit_null_summary.csv, fit_null.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pool", default=CANONICAL)
    p.add_argument("--reps", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", type=Path, help="pickle of the loaded frame, read if present, written otherwise")
    a = p.parse_args()
    main(a.out, a.pool, a.reps, a.seed, a.cache)
