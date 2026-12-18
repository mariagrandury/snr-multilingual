"""ARR review K (LHi5 W2): the English comparison in one reading, four layers, every number with a 95 % interval.

Statistic throughout: Spearman rho between the rel_std SNR of a task at a proxy and its DA-size against the
reference (the surrogate of Figure 4), and DA itself. Resampling unit: the benchmark family (a task with its
rf_/bbpb_ twins, ARC-Easy and ARC-Challenge one family), 1000 reps, percentile intervals.

1. Our code reproduces the English result. (a) rq13's DataDecide rho (`english_only_allenai_snr_da.csv`, 9 OLMES
   tasks x 3 proxies 150M/300M/750M -> 1B, 25 recipes, ungated), the interval by family; (b) rq07's agreement of our
   1B ladder SNR (the matched rung) with DataDecide's 1B SNR over the 9 shared tasks (`snr_apertus_vs_snr_allenai_paper.csv`,
   rel_std), Pearson of log10 SNR and Spearman, by family.
2. Same benchmarks, English vs non-English tasks. Figure 4's population (rq03 `snr_variants_per_task.csv`, pool
   `predictivity`, benchmark tasks with their bBPB twins, gated at the proxy and 1.7B, rule 1; English-text
   cultural benchmarks in neither group, `review_english_surrogates.ENGLISH_TEXT`), ranks within each proxy,
   all proxies pooled. Primary stratum: the parallel families (both English and non-English tasks). The
   difference rho_English - rho_non-English is bootstrapped by family, a family carrying its tasks of both
   languages, so the two rhos share each replicate.
3. Same English tasks, English-only vs multilingual models. rq13's mirrored four-family groups (L1 = the only
   English-only models; L2/L15/L30 multilingual, 6 pairs each, gated), 9 OLMES tasks x proxies 90M-1B: rho per
   group and rho_L1 - rho_group, paired by family; mean English-task DA per group and its difference with L1
   (at L15/L30 the decisions move non-English data only).
4. Same design on DataDecide. DataDecide's 25 recipes (`core` split, final checkpoint, rq07's metric mapping,
   model_type `datadecide`), DA-size of every proxy 4M-750M against 1B on the 9 OLMES tasks, with all 25 recipes
   (300 pairs). Trend = OLS slope of DA on log2(proxy parameters), per doubling, by family bootstrap. At our pair
   count (4 recipes, 6 pairs) the expected DA equals the 25-recipe one, so what subsampling changes is the spread:
   the slope of each of 500 random 4-recipe subsets, median and 95 % range over subsets. The ladder's counterpart is the L1 group of layer 3 (90M-1B -> 1.7B, 6 pairs).
   Question: does DataDecide DA rise with proxy size at our pair count, and does the ladder's English-only L1?

Outputs (pretraining/predictivity/review/):
    english_reading_layers.csv           one row per (layer, quantity), value with lo/hi and the population
    english_reading_da_size_trend_multi_axes.csv / .png   layer 4, DA per proxy size, DataDecide and ladder L1

    cd src/signal-and-noise && PYTHONPATH=$PWD:$PWD/.. OPENBLAS_NUM_THREADS=2 \\
      ../../.venv/bin/python analysis/rq13_english_only/review_english_reading.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[3])]

from analysis import grids as G  # noqa: E402
from analysis import style as S  # noqa: E402
from analysis.paths import EXTERNAL_FRAMEWORKS, GATE_AND_CURVES, NOISE_AND_SNR  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import load_mask  # noqa: E402
from analysis.rq04_surrogates.analyze import populations  # noqa: E402
from analysis.rq04_surrogates.review_english_surrogates import ENGLISH_TEXT  # noqa: E402
from analysis.rq07_external_frameworks.build_allenai_variants import APERTUS_TASK, DATADECIDE_METRIC  # noqa: E402
from analysis.rq13_english_only.allenai_snr import TASKS as OLMES  # noqa: E402
from analysis.utils import (SMALL_SIZES, TARGET_SIZE, assign_language, benchmark_family, languages_only,  # noqa: E402
                            pair_agreement, passes_gate)
from evals.scripts.utils.configs import accuracy_metric  # noqa: E402
from snr.constants import DATA_DIR  # noqa: E402

POOL = "predictivity"
HERE = Path(__file__).resolve().parent / "pretraining" / POOL
OUT = HERE / "review"
DD_CORE = Path(DATA_DIR) / "data" / "core-00000-of-00001.parquet"
DD_REF, DD_PROXIES = "1B", ["4M", "20M", "60M", "90M", "150M", "300M", "530M", "750M"]
N_BOOT, N_SUB, K_SUB = 1000, 500, 4
OUR_RANGE = ["90M", "150M", "300M", "530M", "750M"]
FAMILY = {"arc_easy": "arc", "arc_challenge": "arc"}          # the DataDecide/OLMES names of one family


def fam_of(task: str) -> str:
    return FAMILY.get(task, G.base(benchmark_family(task)))


def boot_by_family(df: pd.DataFrame, stat, n_boot: int = N_BOOT) -> tuple[float, float, float]:
    """stat(frame) and its 95 % percentile interval, resampling the `family` column's values with replacement."""
    rng = np.random.default_rng(0)
    idx = df.groupby("family").indices
    keys = list(idx)
    reps = [stat(df.iloc[np.concatenate([idx[k] for k in rng.choice(keys, len(keys))])]) for _ in range(n_boot)]
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    return stat(df), lo, hi


def rho_within(x, y, by=None) -> float:
    """Spearman rho; with `by`, percentile ranks inside each group, then Pearson (`auto_surrogates.boot_rho`'s)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    if by is None:
        return spearmanr(x, y).statistic
    by = np.asarray(by)
    rx, ry = np.empty(len(x)), np.empty(len(x))
    for g in np.unique(by):
        j = by == g
        rx[j], ry[j] = rankdata(x[j]) / j.sum(), rankdata(y[j]) / j.sum()
    return np.corrcoef(rx, ry)[0, 1]


def row(layer, quantity, est, population, **kw) -> dict:
    return {"layer": layer, "quantity": quantity, "value": est[0], "lo": est[1], "hi": est[2], "population": population} | kw


# ---------------------------------------------------------------- layer 1
def layer1() -> list[dict]:
    p = pd.read_csv(HERE / "english_only_allenai_snr_da.csv")
    p["family"] = p["task"].map(fam_of)
    dd = p[p["group"] == "DataDecide"]
    r = lambda d: rho_within(d["log10_snr"], d["da"])
    lofo = [r(dd[dd["family"] != f]) for f in dd["family"].unique()]      # 8 clusters: the bootstrap's tail is unstable
    out = [row(1, "DataDecide rho(log10 SNR, DA-size)", boot_by_family(dd, r),
               "DataDecide 150M/300M/750M -> 1B, 25 recipes (300 pairs), 9 OLMES tasks, ungated; a reproduction "
               "check, effective n = 8 families", n=len(dd), n_families=dd["family"].nunique(),
               leave_one_family_out_lo=min(lofo), leave_one_family_out_hi=max(lofo))]
    a = pd.read_csv(EXTERNAL_FRAMEWORKS / "pretraining" / POOL / "snr_apertus_vs_snr_allenai_paper.csv")
    a = a.assign(family=a["task"].map(fam_of))
    pop = "ladder 1B SNR (matched rung) (rel_std, gated) vs DataDecide 1B SNR, 9 shared English tasks"
    for q, f in (("SNR agreement ladder vs DataDecide, Pearson log10", lambda d: pearsonr(d["apertus"], d["allenai"])[0]
                  if d["apertus"].nunique() > 2 else np.nan),
                 ("SNR agreement ladder vs DataDecide, Spearman", lambda d: rho_within(d["apertus"], d["allenai"]))):
        out.append(row(1, q, boot_by_family(a, f), pop, n=len(a), n_families=a["family"].nunique()))
    return out


# ---------------------------------------------------------------- layer 2
def layer2() -> list[dict]:
    v = pd.read_csv(NOISE_AND_SNR / "pretraining" / POOL / "snr_variants_per_task.csv", index_col=0)
    v = languages_only(v.rename_axis("task").reset_index().assign(language=lambda x: x["task"].map(assign_language)))
    mask = load_mask(POOL)
    rows = []
    for s in SMALL_SIZES:
        keep = (v[f"snr_rel_std_{s}"].notna() & v[f"decision_acc_size_{s}"].notna()
                & passes_gate(mask, v["task"], s, TARGET_SIZE).to_numpy() & populations(v["task"])["benchmark tasks"])
        rows.append(pd.DataFrame({"task": v["task"], "proxy": s, "snr": v[f"snr_rel_std_{s}"],
                                  "da": v[f"decision_acc_size_{s}"], "language": v["language"]})[keep])
    d = pd.concat(rows, ignore_index=True)
    d["family"] = d["task"].map(lambda t: G.base(benchmark_family(t)))
    d = d[~d["family"].isin(ENGLISH_TEXT)]
    d["en"] = d["language"] == "en"
    both = d.groupby("family")["en"].nunique()
    out = []
    for stratum, x in (("parallel benchmarks", d[d["family"].isin(both[both == 2].index)]), ("every benchmark", d)):
        x = x.reset_index(drop=True)
        r = lambda g: rho_within(g["snr"], g["da"], g["proxy"])
        pop = (f"Figure 4 population, {stratum}: rel_std SNR vs DA-size, ranks within proxy 90M-1B -> 1.7B, gated, "
               f"{x['family'].nunique()} families")
        for name, f in (("rho English", lambda g: r(g[g["en"]])), ("rho non-English", lambda g: r(g[~g["en"]])),
                        ("rho English - rho non-English", lambda g: r(g[g["en"]]) - r(g[~g["en"]])),
                        ("mean DA English - non-English", lambda g: g.loc[g["en"], "da"].mean() - g.loc[~g["en"], "da"].mean())):
            out.append(row(2, f"{name} [{stratum}]", boot_by_family(x, f), pop, n=len(x), n_english=int(x["en"].sum()),
                           n_families=x["family"].nunique()))
    return out


# ---------------------------------------------------------------- layer 3
def layer3() -> tuple[list[dict], pd.DataFrame]:
    p = pd.read_csv(HERE / "english_only_allenai_snr_da.csv")
    p = p[p["group"] != "DataDecide"].assign(family=lambda x: x["task"].map(fam_of))
    w = p.pivot_table(index=["family", "task", "size"], columns="group", values=["log10_snr", "da"]).reset_index()
    w.columns = ["_".join(c).strip("_") for c in w.columns]
    pop = ("rq13 four-family groups, 9 OLMES tasks x proxies 90M-1B -> 1.7B (6 pairs), gated; the groups decide "
           "different things (L1's pairs swap the English corpus, L15/L30's move non-English data only), so a group "
           "difference is a decision-content difference, not a model one")
    out = []
    for grp in ("L1", "L2", "L15", "L30"):
        r = lambda d, g=grp: rho_within(d[f"log10_snr_{g}"].dropna(), d.loc[d[f"log10_snr_{g}"].notna(), f"da_{g}"])
        out.append(row(3, f"rho(log10 SNR, DA) {grp}", boot_by_family(w, r), pop, n=int(w[f"da_{grp}"].notna().sum())))
        out.append(row(3, f"mean DA {grp}", boot_by_family(w, lambda d, g=grp: d[f"da_{g}"].mean()), pop))
        if grp != "L1":
            rl1 = lambda d: rho_within(d["log10_snr_L1"].dropna(), d.loc[d["log10_snr_L1"].notna(), "da_L1"])
            out.append(row(3, f"rho L1 - rho {grp}", boot_by_family(w, lambda d, r=r: rl1(d) - r(d)), pop + ", paired by family"))
            out.append(row(3, f"mean DA L1 - {grp}", boot_by_family(w, lambda d, g=grp: d["da_L1"].mean() - d[f"da_{g}"].mean()),
                           pop + ", paired by family"))
    return out, p


# ---------------------------------------------------------------- layer 4
def datadecide_finals() -> pd.DataFrame:
    df = pd.read_parquet(DD_CORE, columns=["task", "size", "mix", "step", "model_type", "metrics"])
    df = df[(df["model_type"] == "datadecide") & df["task"].isin(OLMES.values()) & df["size"].isin(DD_PROXIES + [DD_REF])]
    df = df[df["mix"].isin(df.loc[df["size"] == DD_PROXIES[-1], "mix"].unique())]
    metric = {t: DATADECIDE_METRIC[accuracy_metric(APERTUS_TASK[t]) or "acc"] for t in df["task"].unique()}
    df["score"] = [m[metric[t]] for m, t in zip(df["metrics"], df["task"])]
    fin = df.loc[df.groupby(["task", "size", "mix"])["step"].idxmax()]
    return fin.pivot_table(index=["task", "size"], columns="mix", values="score")


def dd_da(F: pd.DataFrame, recipes) -> pd.DataFrame:
    rows = []
    for task in F.index.get_level_values(0).unique():
        ref = F.loc[(task, DD_REF), recipes].to_dict()
        for s in DD_PROXIES:
            rows.append({"task": task, "size": s, "da": pair_agreement(F.loc[(task, s), recipes].to_dict(), ref)[0]})
    return pd.DataFrame(rows)


def params(s: str) -> float:
    return float(s[:-1]) * (1e6 if s.endswith("M") else 1e9)


def slope(d: pd.DataFrame) -> float:
    x = np.log2(d["size"].map(params).to_numpy())
    return np.polyfit(x, d["da"].to_numpy(), 1)[0] if d["size"].nunique() > 1 else np.nan


def layer4(p3: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    F = datadecide_finals()
    recipes = list(F.columns)
    print(f"layer 4: DataDecide {len(recipes)} recipes, {F.index.get_level_values(0).nunique()} tasks")
    full = dd_da(F, recipes).assign(family=lambda x: x["task"].map(fam_of))
    rng = np.random.default_rng(1)
    subs = [rng.choice(recipes, K_SUB, replace=False) for _ in range(N_SUB)]
    per_sub = pd.concat([dd_da(F, list(r)).assign(subset=i) for i, r in enumerate(subs)], ignore_index=True).dropna()
    l1 = p3[p3["group"] == "L1"][["task", "size", "da", "family"]].dropna()
    n_sizes = l1.groupby("task")["size"].transform("nunique")
    out, curves = [], []
    for name, d, pop in (("DataDecide, 25 recipes (300 pairs)", full, "DataDecide 4M-750M -> 1B, 9 OLMES tasks, ungated"),
                         ("DataDecide, 25 recipes, 90M-750M only", full[full["size"].isin(OUR_RANGE)],
                          "DataDecide 90M-750M -> 1B (our proxy range), 9 OLMES tasks"),
                         ("ladder L1 four families (6 pairs)", l1, "ladder L1, 90M-1B -> 1.7B, 9 OLMES tasks, gated (7 tasks below 600M)"),
                         ("ladder L1 four families (6 pairs), fixed tasks", l1[n_sizes == l1["size"].nunique()],
                          "ladder L1, 90M-1B -> 1.7B, the 7 OLMES tasks above chance at every proxy (rule 13)")):
        d = d.dropna(subset=["da"]).reset_index(drop=True)
        out.append(row(4, f"DA per doubling of proxy size: {name}", boot_by_family(d, slope), pop, n=len(d),
                       n_tasks=d["task"].nunique()))
        for sz, g in d.groupby("size"):
            est = boot_by_family(g.reset_index(drop=True), lambda x: x["da"].mean())
            curves.append({"series": name, "size": sz, "params": params(sz), "da": est[0], "lo": est[1], "hi": est[2],
                           "n_tasks": g["task"].nunique()})
    # what one study with our pair count sees: the slope of each 4-recipe subset, its spread over the subsets
    for name, rng_sizes in (("", DD_PROXIES), (", 90M-750M only", OUR_RANGE)):
        sl = per_sub[per_sub["size"].isin(rng_sizes)].groupby("subset").apply(slope)
        q = np.nanpercentile(sl, [2.5, 50, 97.5])
        out.append(row(4, f"DA per doubling of proxy size: DataDecide, {K_SUB} recipes (6 pairs){name}, one subset",
                       (q[1], q[0], q[2]), f"DataDecide -> 1B, 9 OLMES tasks; median and 95 % range over {N_SUB} "
                       f"random {K_SUB}-recipe subsets (share of subsets with a positive slope "
                       f"{np.mean(sl > 0):.2f})", n=len(sl)))
    return out, pd.DataFrame(curves)


def figure(c: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    show = ["DataDecide, 25 recipes (300 pairs)", "ladder L1 four families (6 pairs)",
            "ladder L1 four families (6 pairs), fixed tasks"]
    for k, s in enumerate(show):
        g = c[c["series"] == s].sort_values("params")
        ax.errorbar(g["params"], g["da"], yerr=[g["da"] - g["lo"], g["hi"] - g["da"]], fmt="o-", ms=3.5, lw=1, capsize=2,
                    color=S.SERIES[k], label=s)
    ax.axhline(.5, color=S.MUTED, lw=.8, ls=":")
    ax.set_xscale("log"); ax.set_xlabel("Proxy parameters"); ax.set_ylabel("DA-size (mean over the 9 OLMES tasks)")
    ax.grid(color=S.GRID, lw=.6); S.clean(ax); ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.suptitle("DA-size by proxy size on the nine OLMES tasks: DataDecide (-> 1B, ungated) at its full and at our pair count, "
                 "and our English-only L1 models (-> 1.7B, gated).\nBars: 95 % bootstrap over benchmark families.", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    c.to_csv(path.with_suffix(".csv"), index=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(S.RC)
    l3, p3 = layer3()
    l4, curves = layer4(p3)
    t = pd.DataFrame(layer1() + layer2() + l3 + l4)
    t.to_csv(OUT / "english_reading_layers.csv", index=False)
    figure(curves, OUT / "english_reading_da_size_trend_multi_axes.png")
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print(t.drop(columns="population").round(3).to_string(index=False))
    print(curves.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
