"""ARR rebuttal (LHi5 W2): an English-only control on the same ladder.

Same seed (1904), same 1.7B reference, same proxies (90M-1B), same number of
variants per decision: the four-family groups of `english_only.mirror_groups`
(L1: deep, shallow, DCLM without the edu filter, FineWeb; L2, L15, L30: their
mirrors, deep and shallow of the baseline build plus every deep cell of another
build). Three settings:

    EN models, EN tasks   the L1 group on the English benchmarks (monolingual)
    ML models, EN tasks   the L2/L15/L30 groups on the same English benchmarks
    ML models, ML tasks   the L15/L30 groups on the non-English benchmarks (L2 adds
                          none: rule 2 leaves each of its second languages to one
                          build, so no task reaches three pairs); a language outside
                          scheme B's list has three families (deep, shallow, AT3),
                          not four

The settings are not like-for-like in their decisions: L1's two alternative
builds swap the English source (FineWeb pairs are the largest effects on
English tasks), the ML groups move T and the scheme-B language list. The one
decision every setting shares is deep vs shallow, so english_control_da.csv
gives DA over all of a group's pairs (`scoring` acc+bbpb, acc, bbpb; EN/EN
against ML/EN is task-matched) and over the deep-vs-shallow pair alone
(`scoring` "..., deep vs shallow": the like-for-like comparison, on the
(task, group, size) cells that rule 5 admits for the whole group).

Per (task, group, proxy): DA-size over the group's pairs against 1.7B (rule 1
at the proxy and the reference, rule 5 within the group), and the two proxy-only
surrogates the paper finds strongest: the relative-standard-deviation SNR
(rq03's `rel_std`, rule 4's noise window) and early-checkpoint agreement (the
pairs' order at 10 % of the proxy's run against its final checkpoint).
Benchmark tasks scored by accuracy and by bBPB.

95 % CIs: DA by a two-way cluster bootstrap over tasks and design pairs;
Spearman rho by a bootstrap over benchmark-language tasks (all of a task's
(group, size) points move together).

Writes review2/english_control_da.csv, english_control_rho.csv, english_control.png (+ .csv).
"""

from __future__ import annotations

import os
import sys
from itertools import combinations, product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.rq02_decision_accuracy.review2_common import (  # noqa: E402
    PROXIES, Boot, ci, load_finals, out_dir, pair_table, with_meta)
from analysis.rq13_english_only.english_only import SNR_FUNC, cell_table, mirror_groups  # noqa: E402
from analysis.rq03_noise_and_snr.run_apertus_snr_variants import per_model_inputs, variant_signal_noise_snr  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import load_mask  # noqa: E402
from analysis.utils import GRID_SEED, MIN_PAIRS, at_fraction, design_axes, ladder_frame, moved_axes, passes_gate  # noqa: E402

SETTINGS = ["EN models, EN tasks", "ML models, EN tasks", "ML models, ML tasks"]


def setting(L: int, lang: str) -> str:
    if L == 1:
        return SETTINGS[0] if lang == "en" else None
    return SETTINGS[1] if lang == "en" else SETTINGS[2]


def slim_frame() -> pd.DataFrame:
    """Checkpoints in the noise window and at 10 % of each run (built once from
    the cached frame, `$REVIEW_SLIM`, or from the pool)."""
    p = os.environ.get("REVIEW_SLIM")
    return pd.read_pickle(p) if p else ladder_frame("predictivity")


def surrogates(frame: pd.DataFrame, groups: dict, mask) -> pd.DataFrame:
    f = with_meta(frame[frame["kind"] == "benchmark"])
    f = f[f["size"].isin(PROXIES)].assign(bucket=lambda d: d["size"])
    early = at_fraction(f, 0.1).pivot_table(index=["task", "size"], columns="family", values="y", aggfunc="first")
    end = f[f["frac"] > 0.99]                     # a task whose store stops early has no final
    final = end.loc[end.groupby(["model", "task"])["step"].idxmax()].pivot_table(
        index=["task", "size"], columns="family", values="y", aggfunc="first")
    rows = []
    for L, fams in groups.items():
        sub = f[f["family"].isin(fams)]
        for (task, size), x in sub.groupby(["task", "size"]):
            if not passes_gate(mask, [task], size).iloc[0]:
                continue
            snr = variant_signal_noise_snr(per_model_inputs(x, task, size), SNR_FUNC)[2]
            have = [a for a in fams if (task, size) in early.index and a in early.columns
                    and np.isfinite(early.loc[(task, size), a]) and np.isfinite(final.loc[(task, size), a])]
            pairs = list(combinations(have, 2))
            e = np.nan
            if len(pairs) >= MIN_PAIRS:
                e = np.mean([np.sign(early.loc[(task, size), a] - early.loc[(task, size), b])
                             == np.sign(final.loc[(task, size), a] - final.loc[(task, size), b]) for a, b in pairs])
            rows.append({"task": task, "group": L, "size": size, "log10_snr": np.log10(snr) if snr > 0 else np.nan,
                         "early_agreement": e})
    return pd.DataFrame(rows)


def rho_boot(d: pd.DataFrame, x: str, n: int = 1000, seed: int = 0) -> dict:
    d = d.dropna(subset=[x, "da"])
    codes, tasks = pd.factorize(d["task"])
    rng = np.random.default_rng(seed)
    point = spearmanr(d[x], d["da"]).statistic
    rows = [np.flatnonzero(codes == k) for k in range(len(tasks))]
    draws = []
    for _ in range(n):
        idx = np.concatenate([rows[k] for k in rng.integers(0, len(tasks), len(tasks))])
        draws.append(spearmanr(d[x].to_numpy()[idx], d["da"].to_numpy()[idx]).statistic)
    return ci(point, np.array(draws)) | {"n_points": len(d), "n_tasks": len(tasks), "draws": np.array(draws)}


def main():
    out = out_dir(__file__)
    fin = load_finals("predictivity")
    groups = {L: f for L, f in mirror_groups(cell_table(fin)).items() if len(f) == 4}
    print("groups:", groups)
    pairs = pd.DataFrame([(a, b, f"L{L}") for L, f in groups.items() for a, b in combinations(f, 2)],
                         columns=["family_a", "family_b", "axis"])
    t = pair_table(fin, pairs=pairs).rename(columns={"axis": "group"})
    t = t[t["scoring"].isin(["acc", "bbpb"])]
    t = t[t.groupby(["task", "size", "group"])["pair"].transform("size") >= MIN_PAIRS]      # rule 5 per group
    t["L"] = t["group"].str[1:].astype(int)
    t["setting"] = [setting(L, lang) for L, lang in zip(t["L"], t["language"])]
    t = t.dropna(subset=["setting"]).reset_index(drop=True)
    ax = design_axes(fin[fin["seed"] == GRID_SEED])
    t["decisions"] = ["deep vs shallow" if moved_axes(ax.loc[a], ax.loc[b]) == ["arch"] else "all of the group"
                      for a, b in zip(t["family_a"], t["family_b"])]

    # 1. DA-size per setting: over all of a group's pairs (task-matched on the EN tasks), and over its
    # deep-vs-shallow pair alone, the one decision every setting shares (like for like; rule 5 is met
    # by the group, the DA reads one of its pairs)
    rows = []
    for (sc_name, sc), dec in product([("acc+bbpb", ["acc", "bbpb"]), ("acc", ["acc"]), ("bbpb", ["bbpb"])],
                                      ["all of the group", "deep vs shallow"]):
        s = t[t["scoring"].isin(sc) & ((t["decisions"] == dec) | (dec == "all of the group"))].reset_index(drop=True)
        b = Boot(s)
        sc_name = sc_name if dec == "all of the group" else f"{sc_name}, deep vs shallow"
        for st in SETTINGS:
            for size in PROXIES + ["pooled"]:
                sel = ((s["setting"] == st) & ((s["size"] == size) | (size == "pooled"))).to_numpy()
                if sel.sum():
                    rows.append({"scoring": sc_name, "setting": st, "size": size, "n_tasks": s.loc[sel, "task"].nunique(),
                                 "n_decisions": int(sel.sum())} | ci(*b.ratio(sel, "agree")))
            sel_en = ((s["setting"] == SETTINGS[0])).to_numpy()
            sel_ml = ((s["setting"] == st)).to_numpy()
            if st != SETTINGS[0]:
                p1, d1 = b.ratio(sel_en, "agree")
                p2, d2 = b.ratio(sel_ml, "agree")
                rows.append({"scoring": sc_name, "setting": f"EN-only minus [{st}]", "size": "pooled"} | ci(p1 - p2, d1 - d2))
    da = pd.DataFrame(rows)
    da.to_csv(out / "english_control_da.csv", index=False)

    # 2. surrogate -> DA correlations per setting
    cell = t.groupby(["task", "group", "size", "setting", "scoring"])["agree"].mean().rename("da").reset_index()
    sur = surrogates(slim_frame(), groups, load_mask("predictivity"))
    sur["group"] = "L" + sur["group"].astype(str)
    m = cell.merge(sur, on=["task", "group", "size"])
    rrows = []
    for sc_name, sc in [("acc+bbpb", ["acc", "bbpb"]), ("acc", ["acc"]), ("bbpb", ["bbpb"])]:
        for st in SETTINGS:
            for x in ["log10_snr", "early_agreement"]:
                d = m[(m["setting"] == st) & m["scoring"].isin(sc)]
                rrows.append({"scoring": sc_name, "setting": st, "surrogate": x} | rho_boot(d, x))
        # EN-only minus each multilingual setting, from independent draws (conservative where the tasks are shared)
        for st in SETTINGS[1:]:
            for x in ["log10_snr", "early_agreement"]:
                a, b = (next(r for r in rrows if (r["scoring"], r["setting"], r["surrogate"]) == (sc_name, k, x))
                        for k in (SETTINGS[0], st))
                rrows.append({"scoring": sc_name, "setting": f"EN-only minus [{st}]", "surrogate": x}
                             | ci(a["est"] - b["est"], a["draws"] - b["draws"]))
    rho = pd.DataFrame(rrows).drop(columns="draws")
    rho.to_csv(out / "english_control_rho.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(da.round(3).to_string())
    print(rho.round(3).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(PROXIES))
    d = da[(da["scoring"] == "acc+bbpb") & da["size"].isin(PROXIES)]
    for i, st in enumerate(SETTINGS):
        g = d[d["setting"] == st].set_index("size").reindex(PROXIES)
        axes[0].errorbar(x + (i - 1) * 0.08, g["est"], yerr=[g["est"] - g["lo"], g["hi"] - g["est"]], marker="o",
                         ms=4, capsize=2, label=st)
    axes[0].axhline(0.5, color="grey", lw=0.8, ls=":")
    axes[0].set_xticks(x, PROXIES)
    axes[0].set_xlabel("Proxy size")
    axes[0].set_ylabel("DA-size against 1.7B")
    axes[0].legend(fontsize=7)
    r = rho[rho["scoring"] == "acc+bbpb"]
    for i, st in enumerate(SETTINGS):
        g = r[r["setting"] == st].set_index("surrogate").reindex(["log10_snr", "early_agreement"])
        axes[1].errorbar(np.arange(2) + (i - 1) * 0.12, g["est"], yerr=[g["est"] - g["lo"], g["hi"] - g["est"]],
                         fmt="o", ms=5, capsize=2, label=st)
    axes[1].axhline(0, color="grey", lw=0.8, ls=":")
    axes[1].set_xticks([0, 1], ["Relative std SNR", "Early checkpoint agreement"])
    axes[1].set_ylabel("Spearman rho with DA-size")
    fig.tight_layout()
    fig.savefig(out / "english_control.png", dpi=150)
    pd.concat([d.assign(panel="DA-size"), r.assign(panel="Spearman rho")]).to_csv(out / "english_control.csv", index=False)  # rule 12
    plt.close(fig)


if __name__ == "__main__":
    main()
