"""ARR rebuttal (LHi5 W1): how much of the low proxy-reference agreement is noise in the reference?

1. Test-retest. Where a size has replicate seeds (175M, 600M: deep A at L1,
   L2, L50, seeds 1904/64/313; 1B: deep A at L1, L2, L30 and deep B at L30,
   seeds 1904/28/1797), the design pairs among the replicated configurations
   are decided at one seed and again at another. The share decided the same
   way is the agreement a second, equally noisy reference reaches: the
   ceiling of a single-seed reference.
2. Averaged reference. On the four 1B configurations, the seed-1904 proxies
   (90M-600M) are read against each single 1B seed and against the mean of the
   three seeds. If reference noise drove the low DA, the seed-averaged
   reference would raise it. The proxies are seed 1904, so the 1904 reference
   shares their data order; `shared_seed_minus_replicates` measures what that
   adds over the 28 / 1797 references.
3. Model-based ceiling at 1.7B (no replicates there). Per task the seed sd of
   one run (`rq05 seed_sd`, replicates of 175M-1B); per mono-axis pair the
   plug-in true gap m = sqrt(max(d_ref^2 - 2 sd^2, 0)) / (sqrt(2) sd). A noiseless
   proxy agrees with one noisy reference with probability Phi(m) (the ceiling);
   two noisy references agree with Phi(m)^2 + Phi(-m)^2. Validated on 1B, where
   the observed test-retest of (1) is known. Ties follow DA's sign rule: a
   reference tie scores 0 for the ceiling and for chance, and the share of the
   attainable agreement is (DA - chance) / (ceiling - chance). A proxy tie
   against an untied reference is wrong under DA but half right for a coin flip
   and in the regret: `da_ties_half` / `attained_ties_half` count it half, the
   like-for-like reading against a ceiling whose proxy never ties.
4. DA-size by the reference gap in seed sds of a difference, z = |d_ref| / (sqrt(2) sd).

95 % CIs: two-way cluster bootstrap over benchmark-language tasks and design
pairs throughout. In (1) and (2) the design pairs are only 3 (175M, 600M) or
6 (1B), so resampling them is coarse; test_retest.csv also carries the
task-only band (`lo_tasks_only`, `hi_tasks_only`) and a `note` saying so. The
three seed pairs of one size share seeds, so they are not three independent
test-retest replications; the CI does not resample seeds.

Writes review2/test_retest.csv, averaged_reference.csv, ceiling.csv, da_by_z.csv, ceiling_check_1B.csv, reference_noise.png (+ .csv).
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.rq02_decision_accuracy.review2_common import (  # noqa: E402
    PROXIES, SCORINGS, Boot, ci, load_finals, out_dir, pair_table, with_meta)
from analysis.rq00_gate_and_curves.above_random import load_mask  # noqa: E402
from analysis.rq05_design_decisions.analyze import seed_sd  # noqa: E402
from analysis.utils import GRID_SEED, MIN_PAIRS, passes_gate  # noqa: E402

PAIR_NOTE = ("two-way CI over tasks and the 3-6 design pairs (pairs are few, so the band is coarse); "
             "the three seed pairs of a size share seeds and are not independent replications")
REPLICATED = {"175M": ("64", "313"), "600M": ("64", "313"), "1B": ("28", "1797")}
ZBINS = [0, 1, 2, 3, np.inf]
ZLAB = ["<1", "1-2", "2-3", ">3"]


def config(fin: pd.DataFrame) -> pd.Series:
    return fin["family"].str.replace(r"-seed\d+$", "", regex=True)


def replicated(f: pd.DataFrame, size: str) -> pd.DataFrame:
    """task x (config, seed) scores at `size` for the configurations with all three seeds."""
    s = f[f["size"] == size].assign(config=lambda d: config(d), seed=lambda d: d["seed"].astype(str))
    n = s.groupby("config")["seed"].nunique()
    s = s[s["config"].isin(n[n >= 3].index)]
    return s.pivot_table(index="task", columns=["config", "seed"], values="y", aggfunc="first")


def sign_rows(Y: pd.DataFrame, cfgs, side_a, side_b, tag: dict) -> pd.DataFrame:
    """Per (task, config pair): whether the pair is decided alike by side_a and side_b,
    each a function config -> Series over tasks."""
    out = []
    for ca, cb in combinations(cfgs, 2):
        da, db = side_a(ca) - side_a(cb), side_b(ca) - side_b(cb)
        ok = da.notna() & db.notna()
        out.append(pd.DataFrame({"task": Y.index[ok], "pair": f"{ca}|{cb}",
                                 "agree": (np.sign(da[ok]) == np.sign(db[ok])).astype(float),
                                 "tie_one_side": ((da[ok] == 0) ^ (db[ok] == 0)).astype(float)}))
    t = pd.concat(out, ignore_index=True)
    t = t[t.groupby("task")["pair"].transform("size") >= MIN_PAIRS]            # rule 5
    return t.assign(**tag)


def test_retest(f: pd.DataFrame, mask) -> pd.DataFrame:
    rows = []
    for size, reps in REPLICATED.items():
        Y = replicated(f, size)
        Y = Y[passes_gate(mask, Y.index, size).to_numpy()]
        cfgs = sorted(set(Y.columns.get_level_values(0)))
        for s1, s2 in combinations((str(GRID_SEED), *reps), 2):
            rows.append(sign_rows(Y, cfgs, lambda c, s=s1: Y[(c, s)], lambda c, s=s2: Y[(c, s)],
                                  {"size": size, "seeds": f"{s1}-{s2}"}))
    return pd.concat(rows, ignore_index=True)


def averaged_reference(f: pd.DataFrame, mask) -> pd.DataFrame:
    Y = replicated(f, "1B")
    cfgs = sorted(set(Y.columns.get_level_values(0)))
    rows = []
    for size in ["90M", "175M", "350M", "600M"]:
        p = f[(f["size"] == size) & (f["seed"] == GRID_SEED)].assign(config=lambda d: config(d))
        P = p[p["config"].isin(cfgs)].pivot_table(index="task", columns="config", values="y", aggfunc="first").reindex(Y.index)
        ok = passes_gate(mask, Y.index, size, "1B").to_numpy()
        refs = {s: (lambda c, s=s: Y[(c, s)]) for s in (str(GRID_SEED), "28", "1797")}
        refs["mean of 3 seeds"] = lambda c: Y[c].mean(axis=1, skipna=False)
        for name, ref in refs.items():
            r = sign_rows(Y[ok], cfgs, lambda c: P.loc[ok, c], lambda c: ref(c)[ok], {"size": size, "reference": name})
            rows.append(r)
    return pd.concat(rows, ignore_index=True)


def plug_in(t: pd.DataFrame, sd: pd.Series) -> pd.DataFrame:
    """Under DA's sign rule a pair the reference ties (accuracy over a fixed item
    count: ~4 % of decisions) agrees only with a tied proxy, so a noiseless proxy
    (which never ties) scores 0 there, and so does a coin flip: `ceiling` and
    `chance` are 0 on those rows, keeping the ceiling comparable with the DA."""
    t = t.assign(sd=t["task"].map(sd)).dropna(subset=["sd"])
    t = t[t["sd"] > 0]
    s2 = np.sqrt(2) * t["sd"]
    m = np.sqrt(np.maximum(t["d_ref"] ** 2 - s2 ** 2, 0)) / s2
    tied = (t["d_ref"] == 0).to_numpy()
    return t.assign(z=t["d_ref"].abs() / s2, ceiling=np.where(tied, 0.0, norm.cdf(m)), chance=np.where(tied, 0.0, 0.5),
                    retest=norm.cdf(m) ** 2 + norm.cdf(-m) ** 2)


def main():
    out = out_dir(__file__)
    mask = load_mask("predictivity")
    seeds = with_meta(load_finals("seeds_aboveref"))
    seeds = seeds[seeds["size"] != "3B"]
    sd = seed_sd(load_finals("seeds_aboveref"))

    # 1. test-retest, and 2. the averaged reference: tasks are the one cluster
    rr = test_retest(seeds, mask).join(seeds.drop_duplicates("task").set_index("task")[["scoring", "language"]], on="task")
    av = averaged_reference(seeds, mask).join(seeds.drop_duplicates("task").set_index("task")["scoring"], on="task")
    rows, arows = [], []
    for sc in SCORINGS:
        r = rr[rr["scoring"] == sc].reset_index(drop=True)
        if len(r):
            b, b1 = Boot(r), Boot(r, clusters=("task",))
            for size in REPLICATED:
                sel = (r["size"] == size).to_numpy()
                rows.append({"scoring": sc, "size": size, "n_tasks": r.loc[sel, "task"].nunique(),
                             "n_languages": r.loc[sel, "language"].nunique(),
                             "share_english_tasks": (r.loc[sel].drop_duplicates("task")["language"] == "en").mean(),
                             "n_pairs": r.loc[sel, "pair"].nunique(), "n_decisions": int(sel.sum())}
                            | ci(*b.ratio(sel, "agree"))
                            | {f"{k}_tasks_only": v for k, v in ci(*b1.ratio(sel, "agree")).items() if k != "est"}
                            | {"note": PAIR_NOTE})
        a = av[av["scoring"] == sc].reset_index(drop=True)
        if len(a):
            b = Boot(a)
            for size in a["size"].unique():
                single = {k: b.ratio(((a["size"] == size) & (a["reference"] == k)).to_numpy(), "agree")
                          for k in a["reference"].unique()}
                one = np.mean([single[k][1] for k in (str(GRID_SEED), "28", "1797")], axis=0)
                one_p = np.mean([single[k][0] for k in (str(GRID_SEED), "28", "1797")])
                mean_p, mean_d = single["mean of 3 seeds"]
                sel = (a["size"] == size) & (a["reference"] == "mean of 3 seeds")
                rep = np.mean([single[k][1] for k in ("28", "1797")], axis=0)
                rep_p = np.mean([single[k][0] for k in ("28", "1797")])
                arows.append({"scoring": sc, "size": size, "n_tasks": a.loc[sel, "task"].nunique(),
                              # the proxies are seed 1904: against the 1904 reference they share its data order
                              **{f"single_1904_{k}": v for k, v in ci(*single[str(GRID_SEED)]).items()},
                              **{f"single_replicates_{k}": v for k, v in ci(rep_p, rep).items()},
                              **{f"shared_seed_minus_replicates_{k}": v
                                 for k, v in ci(single[str(GRID_SEED)][0] - rep_p, single[str(GRID_SEED)][1] - rep).items()},
                              **{f"single_{k}": v for k, v in ci(one_p, one).items()},
                              **{f"mean3_{k}": v for k, v in ci(mean_p, mean_d).items()},
                              **{f"diff_{k}": v for k, v in ci(mean_p - one_p, mean_d - one).items()}})
    rr_t, av_t = pd.DataFrame(rows), pd.DataFrame(arows)
    rr_t.to_csv(out / "test_retest.csv", index=False)
    av_t.to_csv(out / "averaged_reference.csv", index=False)

    # 3. ceiling at 1.7B (and its check at 1B), 4. DA by z
    fin = load_finals("predictivity")
    t = plug_in(pair_table(fin), sd).reset_index(drop=True)
    crow, zrow = [], []
    for sc in SCORINGS:
        s = t[t["scoring"] == sc].reset_index(drop=True)
        b = Boot(s)
        for size in PROXIES:
            sel = (s["size"] == size).to_numpy()
            da, ce, ch = b.ratio(sel, "agree"), b.ratio(sel, "ceiling"), b.ratio(sel, "chance")
            dh = b.ratio(sel, "agree_half")
            att = ((da[0] - ch[0]) / (ce[0] - ch[0]), (da[1] - ch[1]) / (ce[1] - ch[1]))
            att_h = ((dh[0] - ch[0]) / (ce[0] - ch[0]), (dh[1] - ch[1]) / (ce[1] - ch[1]))
            crow.append({"scoring": sc, "size": size, "n_tasks": s.loc[sel, "task"].nunique(), "n_decisions": int(sel.sum()),
                         **{f"da_{k}": v for k, v in ci(*da).items()}, **{f"ceiling_{k}": v for k, v in ci(*ce).items()},
                         **{f"chance_{k}": v for k, v in ci(*ch).items()},
                         **{f"retest_{k}": v for k, v in ci(*b.ratio(sel, "retest")).items()},
                         **{f"attained_{k}": v for k, v in ci(*att).items()},
                         **{f"da_ties_half_{k}": v for k, v in ci(*dh).items()},
                         **{f"attained_ties_half_{k}": v for k, v in ci(*att_h).items()},
                         **{f"share_z_lt2_{k}": v for k, v in ci(*b.ratio(sel, (s["z"] < 2).astype(float).to_numpy())).items()}})
        zb = pd.cut(s["z"], ZBINS, labels=ZLAB, right=False)
        for size in PROXIES + ["pooled"]:
            for zl in ZLAB:
                sel = ((zb == zl) & ((s["size"] == size) | (size == "pooled"))).to_numpy()
                if sel.sum() >= MIN_PAIRS:
                    zrow.append({"scoring": sc, "size": size, "z": zl, "n_decisions": int(sel.sum()),
                                 "n_tasks": s.loc[sel, "task"].nunique()} | ci(*b.ratio(sel, "agree")))
            sel = ((s["z"] >= 2) & ((s["size"] == size) | (size == "pooled"))).to_numpy()
            zrow.append({"scoring": sc, "size": size, "z": ">=2", "n_decisions": int(sel.sum()),
                         "n_tasks": s.loc[sel, "task"].nunique()} | ci(*b.ratio(sel, "agree")))
    ce_t, z_t = pd.DataFrame(crow), pd.DataFrame(zrow)
    ce_t.to_csv(out / "ceiling.csv", index=False)
    z_t.to_csv(out / "da_by_z.csv", index=False)

    # check of the plug-in model at 1B: predicted test-retest from the seed-1904 gaps vs observed
    Y = replicated(seeds, "1B")
    Y = Y[passes_gate(mask, Y.index, "1B").to_numpy()]
    cfgs = sorted(set(Y.columns.get_level_values(0)))
    pr = []
    for ca, cb in combinations(cfgs, 2):
        d = (Y[(ca, str(GRID_SEED))] - Y[(cb, str(GRID_SEED))]).dropna()
        pr.append(pd.DataFrame({"task": d.index, "d_ref": d.to_numpy(), "pair": f"{ca}|{cb}"}))
    pr = pd.concat(pr)
    pr = pr[pr.groupby("task")["pair"].transform("size") >= MIN_PAIRS]
    pr = plug_in(pr, sd).join(seeds.drop_duplicates("task").set_index("task")["scoring"], on="task")
    check = pr.groupby("scoring")["retest"].mean().rename("predicted_retest_1B").to_frame().join(
        rr_t[rr_t["size"] == "1B"].set_index("scoring")["est"].rename("observed_retest_1B")).join(
        # the model has no ties; the observed rate counts a pair tied on one seed as a disagreement
        rr[rr["size"] == "1B"].assign(h=lambda d: d["agree"] + d["tie_one_side"] / 2)
        .groupby("scoring")["h"].mean().rename("observed_retest_1B_ties_half"))
    check.to_csv(out / "ceiling_check_1B.csv")

    pd.set_option("display.width", 250, "display.max_columns", 40)
    for name, d in [("test-retest", rr_t), ("averaged reference", av_t), ("ceiling 1.7B", ce_t),
                    ("DA by z (pooled)", z_t[z_t["size"] == "pooled"]), ("check", check)]:
        print(f"== {name}\n{d.round(3).to_string()}")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    x = np.arange(len(PROXIES))
    for ax, sc in zip(axes, SCORINGS):
        c = ce_t[ce_t["scoring"] == sc].set_index("size").reindex(PROXIES)
        for k, lab in [("da", "Observed DA-size"), ("ceiling", "Ceiling of a noiseless proxy"),
                       ("retest", "Second reference seed (expected)")]:
            ax.errorbar(x, c[f"{k}_est"], yerr=[c[f"{k}_est"] - c[f"{k}_lo"], c[f"{k}_hi"] - c[f"{k}_est"]],
                        marker="o", ms=4, capsize=2, label=lab)
        r = rr_t[rr_t["scoring"] == sc].set_index("size")
        xs = [PROXIES.index(s) for s in r.index]
        ax.errorbar(np.array(xs) + 0.1, r["est"], yerr=[r["est"] - r["lo"], r["hi"] - r["est"]], fmt="s", ms=4,
                    capsize=2, color="black", label="Two seeds of one size (observed)")
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
        ax.set_xticks(x, PROXIES)
        ax.set_title(SCORINGS[sc])
        ax.set_xlabel("Proxy size")
    axes[0].set_ylabel("Decision accuracy")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "reference_noise.png", dpi=150)
    pd.concat([ce_t.assign(panel="ceiling at 1.7B"), rr_t.assign(panel="test-retest")]).to_csv(
        out / "reference_noise.csv", index=False)                                    # rule 12
    plt.close(fig)


if __name__ == "__main__":
    main()
