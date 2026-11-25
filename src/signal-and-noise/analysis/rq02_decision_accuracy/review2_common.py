"""Shared pieces of the `review2_*` scripts (ARR rebuttal, second pass).

- `load_finals`: the final checkpoints of a pool, read from the pickled cache
  in `$REVIEW_CACHE` when it is set (`finals_<name>.pkl`), else rebuilt with
  `utils.finals(utils.ladder_frame(...))`.
- `pair_table`: one row per (task, proxy size, design pair) with the oriented
  score gap at the proxy and at the reference, under rules 1 (gate at the
  proxy and at the reference), 2 (the pool is trained-only), 5 (>= MIN_PAIRS
  pairs per task and size), 6 and 7 (parent tasks of one language).
- `Boot`: a two-way cluster bootstrap. Benchmark-language tasks and design
  pairs are resampled independently (multinomial counts), and a statistic that
  is a ratio of sums is recomputed under the product weights. Both clusters
  together make a conservative band: pairs share tasks and tasks share pairs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO), str(_REPO.parent)]

from analysis.utils import (  # noqa: E402
    GRID_SEED, LANGUAGE_AGGREGATES, MIN_PAIRS, TARGET_SIZE, assign_language, benchmark_family, design_axes,
    finals, ladder_frame, lower_is_better, moved_axes, pair_sets, passes_gate, variant)
from analysis.rq00_gate_and_curves.above_random import load_mask  # noqa: E402

PROXIES = ["90M", "175M", "350M", "600M", "1B"]
SCORINGS = {"acc": "Accuracy", "bbpb": "bBPB", "bpb": "Per-language BPB"}
OUT = "pretraining/predictivity/review2"


def out_dir(script: str) -> Path:
    d = Path(script).resolve().parent / OUT
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_finals(name: str = "predictivity") -> pd.DataFrame:
    """name: `predictivity` (seed 1904, 90M-1.7B) or `seeds_aboveref` (every
    seed, 90M-3B: rule 10's opt-in for the size question). A task whose last
    score is not at the end of its run (bBPB twins whose store stops at
    10-70 % on eleven cells, 71 rows) is not a final and is dropped."""
    cache = os.environ.get("REVIEW_CACHE")
    if cache and (Path(cache) / f"finals_{name}.pkl").exists():
        fin = pd.read_pickle(Path(cache) / f"finals_{name}.pkl")
    elif name == "predictivity":
        fin = finals(ladder_frame("predictivity"))
    else:
        fin = finals(ladder_frame("predictivity_seeds", above_reference=True))
    return fin[fin["frac"] > 0.99]


def with_meta(fin: pd.DataFrame) -> pd.DataFrame:
    """Benchmark and per-language BPB rows of one language (rules 6, 7), with
    `scoring` (acc, bbpb, bpb), `benchmark`, `language` and `y`, the score
    oriented so that higher is better."""
    f = fin[fin["kind"].isin(["benchmark", "bpb"])]
    tasks = pd.Series(f["task"].unique())
    lang = dict(zip(tasks, tasks.map(assign_language)))
    f = f[~f["task"].map(lang).isin(LANGUAGE_AGGREGATES)]
    tasks = f["task"].unique()
    sc = {t: ("bpb" if t.startswith("bpb_") else variant(t)[1]) for t in tasks}
    bench = {t: ("bpb" if sc[t] == "bpb" else benchmark_family(t)) for t in tasks}
    sign = {t: -1.0 if lower_is_better(t) else 1.0 for t in tasks}
    return f.assign(scoring=f["task"].map(sc), benchmark=f["task"].map(bench), language=f["task"].map(lang),
                    y=f["primary_score"] * f["task"].map(sign))


def mono_pairs(fin: pd.DataFrame, which: str = "mono-axis") -> pd.DataFrame:
    """The design pairs of `fin`'s grid-seed families with the axis each moves."""
    a = design_axes(fin[fin["seed"] == GRID_SEED])
    rows = [(x, y, "+".join(moved_axes(a.loc[x], a.loc[y]))) for x, y in pair_sets(a)[which]]
    return pd.DataFrame(rows, columns=["family_a", "family_b", "axis"])


def pair_table(fin: pd.DataFrame, proxies=PROXIES, ref: str = TARGET_SIZE, which: str = "mono-axis",
               gate: bool = True, pairs: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (task, proxy, pair): `d_proxy`, `d_ref` (oriented a - b),
    `agree` (the sign rule of `decision_acc_fast`: a pair tied on both sides
    agrees, a proxy tie against an untied reference does not), `agree_half`
    (the same with that proxy tie counted half), `ref_mean` (the pair's mean reference score, raw). Rule 1 at the
    proxy and the reference, rule 5 per (task, proxy)."""
    f = with_meta(fin[fin["seed"] == GRID_SEED])
    pairs = mono_pairs(f, which) if pairs is None else pairs
    y = f.pivot_table(index=["task", "size"], columns="family", values="y", aggfunc="first")
    raw = f.pivot_table(index=["task", "size"], columns="family", values="primary_score", aggfunc="first")
    meta = f.drop_duplicates("task").set_index("task")[["scoring", "benchmark", "language"]]
    mask = load_mask("predictivity") if gate else None
    out = []
    for size in proxies:
        if (size not in y.index.get_level_values(1)) or (ref not in y.index.get_level_values(1)):
            continue
        p, r, rr = y.xs(size, level="size"), y.xs(ref, level="size"), raw.xs(ref, level="size")
        tasks = p.index.intersection(r.index)
        ok = passes_gate(mask, tasks, size, ref)
        tasks = tasks[ok.to_numpy()]
        for fa, fb, axis in pairs.itertuples(index=False):
            if not {fa, fb} <= set(p.columns) & set(r.columns):
                continue
            d = pd.DataFrame({"d_proxy": p.loc[tasks, fa] - p.loc[tasks, fb], "d_ref": r.loc[tasks, fa] - r.loc[tasks, fb],
                              "ref_mean": (rr.loc[tasks, fa] + rr.loc[tasks, fb]) / 2}).dropna()
            out.append(d.assign(size=size, family_a=fa, family_b=fb, axis=axis).rename_axis("task").reset_index())
    t = pd.concat(out, ignore_index=True)
    t["pair"] = t["family_a"] + "|" + t["family_b"]
    t["agree"] = (np.sign(t["d_proxy"]) == np.sign(t["d_ref"])).astype(float)
    # the regret's tie convention (a proxy tie against an untied reference is half right, as a coin
    # flip is): what the ceiling's noiseless proxy, which never ties, is compared with
    t["agree_half"] = t["agree"] + 0.5 * ((t["d_proxy"] == 0) & (t["d_ref"] != 0))
    t = t[t.groupby(["task", "size"])["pair"].transform("size") >= MIN_PAIRS]          # rule 5
    return t.join(meta, on="task")


class Boot:
    """Two-way (or one-way) cluster bootstrap over the levels of `clusters`
    in `df`. The weights are drawn once, so statistics of different subsets
    of `df` share them and their differences have a valid band."""

    def __init__(self, df: pd.DataFrame, clusters=("task", "pair"), n: int = 1000, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.df, self.clusters, self.n = df, list(clusters), n
        self.codes, self.W = {}, {}
        for c in self.clusters:
            codes, levels = pd.factorize(df[c])
            self.codes[c] = codes
            k = len(levels)
            self.W[c] = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(n)]).astype(float)

    def _sums(self, idx: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Bootstrap draws of the weighted sum of v over rows idx (positions)."""
        if len(self.clusters) == 1:
            c = self.clusters[0]
            s = np.bincount(self.codes[c][idx], weights=v, minlength=self.W[c].shape[1])
            return self.W[c] @ s
        c1, c2 = self.clusters
        a, b = self.codes[c1][idx], self.codes[c2][idx]
        ua, ia = np.unique(a, return_inverse=True)
        ub, ib = np.unique(b, return_inverse=True)
        M = np.zeros((len(ua), len(ub)))
        np.add.at(M, (ia, ib), v)
        return np.einsum("bt,tp,bp->b", self.W[c1][:, ua], M, self.W[c2][:, ub], optimize=True)

    def ratio(self, sel, num: str | np.ndarray, den: str | np.ndarray | None = None):
        """(point, draws) of sum(num) / sum(den) over the rows `sel` (a boolean
        mask or index of `df`); den None = the row count (a mean)."""
        idx = np.flatnonzero(np.asarray(sel)) if np.asarray(sel).dtype == bool else self.df.index.get_indexer(sel)
        sub = self.df.iloc[idx]
        nv = sub[num].to_numpy(float) if isinstance(num, str) else np.asarray(num, float)[idx]
        dv = np.ones(len(idx)) if den is None else (sub[den].to_numpy(float) if isinstance(den, str) else np.asarray(den, float)[idx])
        with np.errstate(invalid="ignore", divide="ignore"):
            return nv.sum() / dv.sum(), self._sums(idx, nv) / self._sums(idx, dv)


def ci(point: float, draws: np.ndarray, level: float = 0.95) -> dict:
    lo, hi = np.nanpercentile(draws, [50 * (1 - level), 50 * (1 + level)])
    return {"est": point, "lo": lo, "hi": hi}


def fmt(r, digits: int = 2) -> str:
    return f"{r['est']:.{digits}f} [{r['lo']:.{digits}f}, {r['hi']:.{digits}f}]"
