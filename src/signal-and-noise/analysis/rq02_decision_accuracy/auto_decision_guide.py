"""ARR response, W7 / W4(c) / Q10 / Limitations: the per-benchmark decision
guide, the decay-phase split of DA-ckpt, English against non-English tasks,
decisions on language-averaged benchmark scores, and the languages the gate
leaves out.

Pool `predictivity` (seed 1904, every build), mono-axis pairs (the pair set
of the paper's Figure 3), reference 1.7B, proxies 90M-1B, rule 1 gate (accuracy
at the proxy and at 1.7B; bBPB and per-language BPB have no chance level),
rule 5 (>= MIN_PAIRS pairs). Accuracy is read against the 1.7B accuracy, bBPB
against the 1.7B bBPB, as in Figure 3. Intervals: `bootstrap_band` over tasks
(or benchmarks), 95 %.

Per-task DA-size is rq11's table (`recipe_da_all_per_task_mono_axis.csv`,
readings acc_acc and bbpb_bbpb), DA-ckpt is by_L's
(`da_all_pooled_per_task_mono_axis.csv`); only what no table holds is
recomputed from the pool (`pair_agreement` on the final checkpoints): the
English siblings on a non-English task's own pairs, the language-averaged
scores, and the four-pair L50 reading for the resource tiers.

Outputs, prefix `decision_guide_`, in pretraining/predictivity/arr/ (or --out):

    guide.csv/.tex/.png          (a) benchmark x format x scoring, DA-size per proxy
    decay.csv, decay_curves.csv/.png   (b) DA-ckpt (and DA-goal) at 10-70 / 80 / 90 %, proxies 90M-1B
    english.csv                  (c) English vs non-English, three readings
    lang_avg.csv, lang_avg_summary.csv   (d) language-averaged vs per-language decisions
    dropouts.csv, tiers.csv      (e) languages without a usable task; DA by resource tier

    python analysis/rq02_decision_accuracy/auto_decision_guide.py [--frame cached.pkl]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_SRC = Path(__file__).resolve().parents[3]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from analysis import grids as G  # noqa: E402
from analysis.paths import DECISION_ACCURACY, EVALUATION_RECIPE  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import load_mask  # noqa: E402
from analysis.rq02_decision_accuracy.language_tier import tier_of_language  # noqa: E402
from analysis.rq02_decision_accuracy.reliable_tasks import load_reliable  # noqa: E402
from analysis import style as St  # noqa: E402
from analysis.utils import (BBPB, MIN_PAIRS, RELIABLE_DA, SMALL_SIZES, TARGET_SIZE, assign_language,  # noqa: E402
                            bootstrap_band, design_axes, finals, ladder_frame, pair_agreement, pair_sets,
                            passes_gate)

POOL, AXES = "predictivity", "mono-axis"
DA_DIR = DECISION_ACCURACY / "pretraining" / POOL
READ = {"acc": "acc_acc", "bbpb": "bbpb_bbpb"}       # Figure 3's readings
LOWER = 0.5                                          # "better than a coin flip": the CI's lower bound clears it
MASK = load_mask(POOL)
# The English task a benchmark's non-English tasks are read against where it has several:
# the Okapi ARC translations are ARC-Challenge.
EN_SIBLING = {"arc": "arc_challenge"}


def ok(tasks, z: str) -> pd.Series:
    """Rule 1 for DA-size: above chance at the proxy and at the reference."""
    return passes_gate(MASK, list(tasks), z, TARGET_SIZE).to_numpy()


def band(v) -> tuple[float, float, float, int]:
    v = pd.Series(v).dropna().to_numpy()
    if not len(v):
        return np.nan, np.nan, np.nan, 0
    lo, hi = bootstrap_band(v) if len(v) > 1 else (np.nan, np.nan)
    return v.mean(), lo, hi, len(v)


def smallest(row: pd.Series, col: str, level: float) -> str:
    """The smallest proxy from which `col` >= level at it and every larger proxy with a value."""
    vals = [(s, row[f"{col}_{s}"]) for s in SMALL_SIZES if pd.notna(row[f"{col}_{s}"])]
    for i, (s, _) in enumerate(vals):
        if all(v >= level for _, v in vals[i:]):
            return s
    return "never"


def per_task() -> pd.DataFrame:
    t = pd.read_csv(EVALUATION_RECIPE / "pretraining" / POOL / "recipe_da_all_per_task_mono_axis.csv")
    t = t[t["reading"] == t["scoring"].map(READ)]
    return t.assign(tier=t["language"].map(tier_of_language()))


# (a) ------------------------------------------------------------------------
def guide(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (b, f, s), g in t.groupby(["benchmark", "format", "scoring"]):
        r = {"benchmark": b, "format": f, "scoring": s, "n_tasks": g[[f"da_size_{z}" for z in SMALL_SIZES]].notna().any(axis=1).sum()}
        for z in SMALL_SIZES:
            r[f"da_{z}"], r[f"lo_{z}"], r[f"hi_{z}"], r[f"n_{z}"] = band(g[f"da_size_{z}"])
            r[f"share_reliable_{z}"] = (g[f"da_size_{z}"].dropna() >= RELIABLE_DA).mean()
        rows.append(r)
    out = pd.DataFrame(rows)
    out = out[out["n_tasks"] > 0]
    out[f"first_mean_ge_{RELIABLE_DA:g}"] = out.apply(smallest, axis=1, col="da", level=RELIABLE_DA)
    lo = out.assign(**{f"lo_{z}": out[f"lo_{z}"].where(out[f"n_{z}"] >= 3, 0.0).where(out[f"n_{z}"] > 0) for z in SMALL_SIZES})
    out[f"first_lo_gt_{LOWER:g}"] = lo.apply(smallest, axis=1, col="lo", level=LOWER + 1e-9)   # a size with 1-2 tasks fails
    return out.sort_values(["benchmark", "format", "scoring"])


def guide_tex(g: pd.DataFrame, path: Path) -> None:
    fmt = {"original": "", "rf": " RF", "rfgm": " LLM-RF"}
    lines = []
    for _, r in g[g["n_tasks"] >= 3].iterrows():
        cells = []
        for z in SMALL_SIZES:
            cells.append("--" if pd.isna(r[f"da_{z}"]) else
                         f"{r[f'da_{z}']:.2f}" + ("" if pd.isna(r[f"lo_{z}"]) else f"{{\\tiny$\\pm${(r[f'hi_{z}'] - r[f'lo_{z}']) / 2:.2f}}}"))
        first = r[f"first_mean_ge_{RELIABLE_DA:g}"]
        lines.append(f"{r['benchmark'].replace('_', ' ')}{fmt[r['format']]} & {'acc' if r['scoring'] == 'acc' else 'bBPB'} & "
                     f"{r['n_tasks']} & " + " & ".join(cells) + f" & {first} & {r[f'first_lo_gt_{LOWER:g}']} \\\\")
    path.write_text("\n".join(lines) + "\n")


def guide_figure(g: pd.DataFrame, path: Path) -> None:
    """The guide as a heat map: one row per benchmark x format x scoring (>= 3 tasks), one
    column per proxy, the mean DA-size written in each cell; white = no task with a value."""
    import matplotlib.pyplot as plt
    g = g[g["n_tasks"] >= 3]
    fmt = {"original": "", "rf": " RF", "rfgm": " LLM-RF"}
    v = g[[f"da_{z}" for z in SMALL_SIZES]].to_numpy(float)
    fig, ax = plt.subplots(figsize=(4.6, 0.17 * len(g) + 1.2))
    im = ax.imshow(np.ma.masked_invalid(v), cmap="RdBu", vmin=0.25, vmax=0.75, aspect="auto")
    for (i, j), x in np.ndenumerate(v):
        if not np.isnan(x):
            ax.text(j, i, f"{x:.2f}", ha="center", va="center", fontsize=5.5, color="white" if abs(x - 0.5) > 0.2 else "black")
    ax.set_xticks(range(len(SMALL_SIZES)), SMALL_SIZES)
    ax.set_yticks(range(len(g)), [f"{b}{fmt[f]} ({'acc' if s == 'acc' else 'bBPB'}, {n})"
                                  for b, f, s, n in zip(g["benchmark"], g["format"], g["scoring"], g["n_tasks"])], fontsize=5.5)
    fig.colorbar(im, ax=ax, fraction=.04, label="mean DA-size vs 1.7B")
    ax.set_title("Per-benchmark DA-size (single-axis pairs, gated, no DA filter)", loc="left", fontsize=7)
    St.save(fig, path, 200)


# (b) ------------------------------------------------------------------------
def decay() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Figure 3b/3c's populations (above_66_either, mono-axis) and the unfiltered gated one,
    per proxy size: mean over 10-70 %, at 80 % (decay onset), at 90 %, the 80->90 step
    with its per-task band, and the largest step between consecutive tenths up to 80 %."""
    p = pd.read_csv(DA_DIR / "da_all_pooled_per_task_mono_axis.csv")
    keep = set(load_reliable(DA_DIR, "above_66_either", AXES)["task"])
    rows, curves = [], []
    for kind, value, n_col, ref in (("DA-ckpt", "da_own", "n_pairs_own", None), ("DA-goal", "da_ref", "n_pairs_ref", TARGET_SIZE)):
        c = p[p[n_col] >= MIN_PAIRS].dropna(subset=[value])
        c = G.mark_gated(G.add_meta(c), POOL, "proxy_size", value, ref).dropna(subset=[value])
        c["population"] = np.where(c["family"] == "bpb", "per-language BPB",
                                   np.where(c["task"].isin(keep), "benchmarks, Figure 3 (above_66_either)", "drop"))
        c = pd.concat([c, c[c["family"] != "bpb"].assign(population="benchmarks, all tasks passing the gate")])
        c = c[(c["population"] != "drop") & (c["family"] != "loss")]
        for (pop, size), g in c.groupby(["population", "proxy_size"]):
            w = g.pivot_table(index="task", columns="frac", values=value)
            m = w.mean()
            size = size if size != TARGET_SIZE else f"{TARGET_SIZE} (reference)"
            curves.append(pd.DataFrame({"kind": kind, "population": pop, "proxy_size": size, "frac": m.index,
                                        "da": m.values, "n_tasks": w.notna().sum().values}))
            steps = m.diff().loc[0.2:0.8]
            r = {"kind": kind, "population": pop, "proxy_size": size, "n_tasks": len(w),
                 "mean_10_70": w.loc[:, 0.1:0.7].mean(axis=1).mean(), "at_70": m.get(0.7), "at_80": m.get(0.8),
                 "at_90": m.get(0.9), "largest_step_to_80": steps.max(), "largest_step_at": steps.idxmax()}
            r["step_80_90"], r["step_lo"], r["step_hi"], r["step_n"] = band((w[0.9] - w[0.8]))
            rows.append(r)
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def decay_figure(curves: pd.DataFrame, path: Path) -> None:
    """DA-ckpt (solid) and DA-goal (dashed) of the Figure 3 population against the checkpoint,
    one colour per proxy, the WSD decay (last 20 % of every run) shaded."""
    import matplotlib.pyplot as plt
    c = curves[curves["population"].str.startswith("benchmarks, Figure 3")]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.axvspan(4.0, 5.0, color=St.GRID, alpha=.6, lw=0, label="WSD decay")
    cols = dict(zip(SMALL_SIZES, ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b", "#eb6834"]))
    for z in SMALL_SIZES:
        for kind, ls in (("DA-ckpt", "-"), ("DA-goal", "--")):
            g = c[(c["kind"] == kind) & (c["proxy_size"] == z)].sort_values("frac")
            ax.plot(g["frac"] * 5, g["da"], ls=ls, marker="o", ms=3, lw=1.2, color=cols[z], label=z if kind == "DA-ckpt" else None)
    ax.plot([], [], color="k", ls="-", label="DA-ckpt"); ax.plot([], [], color="k", ls="--", label="DA-goal")
    ax.set_xlabel("Chinchilla multiples (C)"); ax.set_ylabel("Decision accuracy")
    ax.set_title("DA-ckpt rises in the decay, DA-goal does not", loc="left")
    ax.text(0, -0.2, "Mean over the Figure 3 tasks (above_66_either, single-axis pairs, 90M-1B proxies); "
            "DA-ckpt vs the proxy's own final, DA-goal vs the 1.7B final.", transform=ax.transAxes, fontsize=6)
    ax.legend(fontsize=6, ncol=2, frameon=False, loc="upper left"); ax.set_ylim(0.5, 1.0)
    St.save(fig, path, 200)


# raw scores -------------------------------------------------------------------
def load_finals(frame: Path | None = None) -> tuple[pd.DataFrame, list]:
    df = pd.read_pickle(frame) if frame else ladder_frame(POOL)
    fin = finals(df[(df["kind"] == "benchmark") | df["task"].str.startswith("bpb_")])
    return fin, pair_sets(design_axes(df))[AXES]


def scores(fin: pd.DataFrame) -> dict:
    """(task, size) -> {family: final score}."""
    return {k: dict(zip(g["family"], g["primary_score"])) for k, g in fin.groupby(["task", "size"])}


# (c) ------------------------------------------------------------------------
def siblings(t: pd.DataFrame) -> dict:
    """(benchmark, format, scoring) -> its one English task (EN_SIBLING where it has several);
    the keys with non-English tasks and no unambiguous English task are printed."""
    en = t[t["language"] == "en"]
    out, dropped = {}, []
    for key, g in en.groupby(["benchmark", "format", "scoring"]):
        if len(g) > 1:
            g = g[g["task"].map(lambda x: x.removeprefix(BBPB).removeprefix("rfgm_").removeprefix("rf_")) == EN_SIBLING.get(key[0])]
        if len(g) == 1:
            out[key] = g["task"].iloc[0]
        elif ((t["benchmark"] == key[0]) & (t["language"] != "en")).any():
            dropped.append(key)
    print(f"  English siblings: {len(out)} keys; no unambiguous English task (left out): {dropped}")
    return out


def english(t: pd.DataFrame, S: dict, pairs: list) -> pd.DataFrame:
    """Per scoring and proxy: (1) every English vs every non-English task (rq11's per-task DA-size),
    (2) the same on the benchmarks that have both, (3) each non-English task and its English
    sibling (same benchmark, format, scoring) on the SAME pairs (the non-English task's own, kept
    only where the sibling has every one of them), both by `pair_agreement`; means and bands over
    benchmark keys (a sibling is shared by every language of its benchmark)."""
    sib = siblings(t)
    both = {k[0] for k in sib}
    rows = []
    for s in t["scoring"].unique():
        ts = t[t["scoring"] == s]
        for z in SMALL_SIZES:
            col = f"da_size_{z}"
            for reading, sub in (("all tasks", ts), ("benchmarks with both", ts[ts["benchmark"].isin(both)])):
                for lang, g in (("English", sub[sub["language"] == "en"]), ("non-English", sub[sub["language"] != "en"])):
                    m, lo, hi, n = band(g[col])
                    rows.append({"scoring": s, "proxy_size": z, "reading": reading, "group": lang, "da": m, "lo": lo, "hi": hi,
                                 "n_tasks": n, "n_benchmarks": g.loc[g[col].notna(), "benchmark"].nunique()})
            ne = ts[(ts["language"] != "en") & ok(ts["task"], z)]
            paired = []
            for _, r in ne.iterrows():
                key = (r["benchmark"], r["format"], r["scoring"])
                if key not in sib or not ok([sib[key]], z)[0]:
                    continue
                p, R = S.get((r["task"], z), {}), S.get((r["task"], TARGET_SIZE), {})
                pl = [(a, b) for a, b in pairs if a in p and b in p and a in R and b in R]
                d_own, n_own = pair_agreement(p, R, pl)
                d_en, n_en = pair_agreement(S.get((sib[key], z), {}), S.get((sib[key], TARGET_SIZE), {}), pl)
                if np.isnan(d_own) or np.isnan(d_en) or n_own != n_en:
                    continue
                paired.append((key, d_own, d_en))
            pr = pd.DataFrame(paired, columns=["key", "own", "en"]).assign(diff=lambda d: d["en"] - d["own"])
            per_key = pr.groupby("key")[["own", "en", "diff"]].mean()
            for lang, c in (("non-English (own pairs)", "own"), ("English sibling (same pairs)", "en"), ("English minus non-English", "diff")):
                m, lo, hi, n = band(per_key[c])
                rows.append({"scoring": s, "proxy_size": z, "reading": "same pairs, mean over benchmarks", "group": lang,
                             "da": m, "lo": lo, "hi": hi, "n_tasks": len(pr), "n_benchmarks": n})
    return pd.DataFrame(rows)


# (d) ------------------------------------------------------------------------
def lang_avg(t: pd.DataFrame, S: dict, pairs: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per benchmark x format x scoring and proxy, over the tasks passing the gate (at the proxy
    and at 1.7B), and per pair: the languages both members train (a language's score is the mean
    of its tasks, so an English-heavy benchmark weighs English once). Two readings on exactly
    these pairs and languages, both a mean over pairs:
      da_lang_avg      the pair's mean score over its languages orders it like the same mean at 1.7B
      da_per_language  the share of its languages whose own score orders it like their own 1.7B
                       score (the per-task decision, averaged over languages instead of scores)
    so they differ only in whether scores or verdicts are averaged. With and without English."""
    rows = []
    for (b, f, s), g in t.groupby(["benchmark", "format", "scoring"]):
        for z in SMALL_SIZES:
            g_ok = g[ok(g["task"], z)]
            for scope, sub in (("with English", g_ok), ("non-English only", g_ok[g_ok["language"] != "en"])):
                if sub["language"].nunique() < 2:          # an average over one language is that task
                    continue
                # language -> {family: mean score over its tasks}, at the proxy and at the reference
                P, R = ({lang: pd.DataFrame([S.get((x, size), {}) for x in gl["task"]]).mean().dropna().to_dict()
                         for lang, gl in sub.groupby("language")} for size in (z, TARGET_SIZE))
                avg, per_lang, n_lang = [], [], []
                for a, c in pairs:
                    langs = [l for l in P if all(k in P[l] and k in R[l] for k in (a, c))]
                    if not langs:
                        continue
                    avg.append(np.sign(np.mean([P[l][a] for l in langs]) - np.mean([P[l][c] for l in langs]))
                               == np.sign(np.mean([R[l][a] for l in langs]) - np.mean([R[l][c] for l in langs])))
                    per_lang.append(np.mean([np.sign(P[l][a] - P[l][c]) == np.sign(R[l][a] - R[l][c]) for l in langs]))
                    n_lang.append(len(langs))
                enough = len(avg) >= MIN_PAIRS
                rows.append({"benchmark": b, "format": f, "scoring": s, "proxy_size": z, "scope": scope,
                             "n_languages": sub["language"].nunique(), "n_pairs": len(avg),
                             "mean_languages_per_pair": np.mean(n_lang) if n_lang else np.nan,
                             "share_pairs_one_language": np.mean(np.array(n_lang) == 1) if n_lang else np.nan,
                             "da_lang_avg": np.mean(avg) if enough else np.nan,
                             "da_per_language": np.mean(per_lang) if enough else np.nan})
    d = pd.DataFrame(rows).dropna(subset=["da_lang_avg"])
    summ = []
    for (s, scope, z), g in d.groupby(["scoring", "scope", "proxy_size"]):
        r = {"scoring": s, "scope": scope, "proxy_size": z, "n_benchmarks": len(g),
             "mean_languages_per_pair": g["mean_languages_per_pair"].mean()}
        for c in ("da_lang_avg", "da_per_language"):
            r[c], r[c + "_lo"], r[c + "_hi"], _ = band(g[c])
        r["diff"], r["diff_lo"], r["diff_hi"], _ = band(g["da_lang_avg"] - g["da_per_language"])
        summ.append(r)
    return d, pd.DataFrame(summ)


# (e) ------------------------------------------------------------------------
def dropouts(t: pd.DataFrame) -> pd.DataFrame:
    """Per trained language and size: analysed accuracy tasks above chance (the gate, Figure 6)
    and accuracy tasks with a DA-size (above chance at the proxy and at 1.7B, >= MIN_PAIRS)."""
    mask = load_mask(POOL)
    acc = t[t["scoring"] == "acc"]
    tier = tier_of_language()
    rows = []
    for lang, g in acc.groupby("language"):
        if lang not in tier:
            continue
        for z in [*SMALL_SIZES, TARGET_SIZE]:
            r = {"language": lang, "tier": tier[lang], "size": z, "n_acc_tasks": len(g),
                 "above_chance": int((mask.reindex(g["task"])[z] == 1).sum()),
                 "above_chance_original": int((mask.reindex(g.loc[g["format"] == "original", "task"])[z] == 1).sum()),
                 "benchmarks_above": ", ".join(sorted(set(g.loc[(mask.reindex(g["task"])[z] == 1).fillna(False).to_numpy(bool), "benchmark"])))}
            r["with_da_size"] = int(g[f"da_size_{z}"].notna().sum()) if z != TARGET_SIZE else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def tiers(t: pd.DataFrame, S: dict, pairs: list) -> pd.DataFrame:
    """DA-size by resource tier (the smallest scheme-A L that trains the language), per scoring
    and per-language BPB: (1) each task on its own pairs, (2) every task on the mono-axis pairs
    of the four L50 families, which train all 50 languages, so every tier reads the same decisions."""
    da = pd.read_csv(DA_DIR / "da_all_per_task_both_axes.csv")
    bpb = da[(da["axes"] == AXES) & da["task"].str.startswith("bpb_")]
    bpb = bpb.assign(scoring="per-language BPB", language=bpb["task"].map(assign_language),
                     **{f"da_size_{z}": bpb[f"decision_acc_size_{z}"] for z in SMALL_SIZES})
    bpb = bpb.assign(tier=bpb["language"].map(tier_of_language()))
    allt = pd.concat([t, bpb[bpb["tier"].notna()]], ignore_index=True)
    allt = allt[allt["tier"].notna()]
    fams50 = {f for (task, z), d in S.items() if z == TARGET_SIZE for f in d if "-L50-" in f}
    p50 = [(a, b) for a, b in pairs if a in fams50 and b in fams50]
    rows = []
    for (s, tr), g in allt.groupby(["scoring", "tier"]):
        for z in SMALL_SIZES:
            m, lo, hi, n = band(g[f"da_size_{z}"])
            rows.append({"scoring": s, "tier": tr, "proxy_size": z, "reading": "own pairs", "da": m, "lo": lo, "hi": hi, "n_tasks": n})
            v = [pair_agreement(S.get((task, z), {}), S.get((task, TARGET_SIZE), {}), p50)[0]
                 for task in g.loc[ok(g["task"], z), "task"]]
            m, lo, hi, n = band(v)
            rows.append({"scoring": s, "tier": tr, "proxy_size": z, "reading": f"L50 pairs ({len(p50)})", "da": m, "lo": lo, "hi": hi, "n_tasks": n})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DA_DIR / "arr")
    ap.add_argument("--frame", type=Path, help="a pickled ladder_frame(POOL), to skip the 20-min load")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    P = "decision_guide_"
    t = per_task()
    g = guide(t)
    g.to_csv(out / f"{P}guide.csv", index=False)
    guide_tex(g, out / f"{P}guide.tex")
    guide_figure(g, out / f"{P}guide.png")
    dec, curves = decay()
    dec.to_csv(out / f"{P}decay.csv", index=False)
    curves.to_csv(out / f"{P}decay_curves.csv", index=False)
    decay_figure(curves, out / f"{P}decay_curves.png")
    dropouts(t).to_csv(out / f"{P}dropouts.csv", index=False)
    fin, pairs = load_finals(args.frame)
    S = scores(fin)
    english(t, S, pairs).to_csv(out / f"{P}english.csv", index=False)
    d, summ = lang_avg(t, S, pairs)
    d.to_csv(out / f"{P}lang_avg.csv", index=False)
    summ.to_csv(out / f"{P}lang_avg_summary.csv", index=False)
    tiers(t, S, pairs).to_csv(out / f"{P}tiers.csv", index=False)
    print(f"wrote {out}")
