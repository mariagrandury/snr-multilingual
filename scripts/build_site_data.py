"""Export the analysis outputs in the working tree as the compact JSON the
site's interactive views read (docs/interactive/data/).

The tables written here are rows of an rqNN_ output, filtered and renamed,
with four exceptions: the grid and the data mixtures, read from the training
registry (src/pretrain/launch_trainings.py) and the builder's mixture plans;
the ladder page's score curves, averaged over the cells of a size; and the
recommender's minimum-tokens table (lookup()), a threshold read off the
tokens-seen cell table. The per-page modules in scripts/site_data/ also
compute: counts, pooled ratios, means and per-pair agreement counts. Each
module's docstring says what it computes and from which table.

A missing input file skips its JSON with a warning (the previous file stays
on disk) instead of stopping the build.

    python3 scripts/build_site_data.py
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src/signal-and-noise"))
sys.path.insert(0, str(REPO))
from analysis import paths  # noqa: E402

OUT = REPO / "docs/interactive/data"
PRED = "pretraining/predictivity"
ALL = "pretraining/predictivity_seeds"   # every seed and data build
# The site shows these "extra" families (MultiBLiMP's missing trained languages,
# NorEval's MC extras) as part of their main benchmark.
EXTRA_FAMILIES = {"multiblimp-extra": "multiblimp", "noreval_extra": "noreval"}


def merge_extra(families: pd.Series) -> pd.Series:
    """EXTRA_FAMILIES applied to family names, prefixed ones too (bbpb_noreval_extra)."""
    return families.replace({rf"^(.*){re.escape(k)}$": rf"\g<1>{v}" for k, v in EXTRA_FAMILIES.items()}, regex=True)


def rows(df: pd.DataFrame) -> list[dict]:
    """Records with floats rounded to 4 digits and NaN dropped."""
    return [{k: (round(v, 4) if isinstance(v, float) else v)
             for k, v in r.items() if not (isinstance(v, float) and v != v)}
            for r in df.to_dict("records")]


def num(x, d: int = 4):
    """x rounded to d digits, None for NaN or None."""
    return None if pd.isna(x) else round(float(x), d)


def table(df: pd.DataFrame) -> dict:
    """Columnar form for the large tables (keys are most of a record's bytes)."""
    df = df.round(4).astype(object).where(df.notna(), None)
    return dict(columns=list(df.columns), data=df.values.tolist())


def no_byline(text: str) -> str:
    """Drop a citation byline ("(X et al.)", "(X & Y)", "(X 2023)"): no
    author names on the site during double-blind review."""
    return re.sub(r"\s*\([^)]*(?:et al|&|\d{4})[^)]*\)", "", text).strip()


def dump(name: str, obj) -> None:
    (OUT / f"{name}.json").parent.mkdir(parents=True, exist_ok=True)   # names may hold a subfolder
    (OUT / f"{name}.json").write_text(json.dumps(obj, separators=(",", ":")))
    print(f"{name}.json  {(OUT / f'{name}.json').stat().st_size // 1024} KB")


SKIPPED: list[str] = []


def guarded(label: str, fn, *args):
    """fn(*args), or None with a warning when one of its input files is
    missing: one absent table skips its JSON, not the whole build."""
    try:
        return fn(*args)
    except FileNotFoundError as e:
        print(f"WARNING {label}: skipped, input missing: {e.filename or e}")
        SKIPPED.append(label)
        return None


def _grid():
    """The current training grid, from the registry the launcher itself reads
    (src/pretrain/launch_trainings.py: DATA_SCHEMES x LADDERS x seeds)."""
    sys.path.insert(0, str(REPO / "src/pretrain"))
    import launch_trainings as lt
    return lt


def ladder() -> dict:
    lt = _grid()
    models = json.loads((REPO / "configs/models.json").read_text())["models"]
    sets = {}
    for f in sorted((REPO / "src/pretrain/data").glob("language_sets_scheme*.json")):
        d = json.loads(f.read_text())
        sets[d["scheme"]] = d["sets"]
    langs = json.loads((REPO / "configs/languages.json").read_text())
    iso2 = langs["fineweb_iso2"]
    english = {"A": "DCLM (edu-filtered)", "DCLMP": "DCLM (no edu filter)", "FWEB": "FineWeb"}
    cells = []
    for lad, levels in lt.LADDERS.items():
        for c in lt.predictivity_cells(ladder=lad):
            scheme, size, L = c["scheme"], c["size"], c["L"]
            if lad not in lt.ladders_for(scheme, size, L):
                continue
            name = lt.exp_name(size, L, lad, c["seed"], scheme)
            cfg, m = lt.DATA_SCHEMES[scheme], models.get(name, {})
            pre = m.get("stages", {}).get("pretraining", {})
            # One field per intervention axis; None where the axis does not
            # apply to the cell (the second language exists only at L = 2,
            # the language list and the temperature only with a FineWeb half).
            second = sets[cfg["sets"]]["FW_L2"][0] if L == 2 else None
            cells.append(dict(
                name=name, size=size, L=L, seed=c["seed"], scheme=scheme, sets=cfg["sets"],
                ladder=lad, arch=levels["arch"], activation=levels["activation"],
                optimizer=levels["optimizer"],
                list=("B" if cfg["sets"] == "B" else "A") if L > 2 else None,
                T=cfg["temp"] if L > 1 else None,
                lang2=iso2.get(second.split("_")[0], second) if second else None,
                english=english.get(scheme, english["A"]),
                params=m.get("params"), n_non_emb=m.get("n_non_emb"), d_model=m.get("d_model"),
                tokens=pre.get("tokens"), n_ckpts=len(pre.get("checkpoints", {}).get("all", []))))
    bpb = pd.read_csv(paths.LANGUAGE_TRANSFER / ALL / "bpb_curves.csv")
    final = bpb[bpb.frac == bpb.groupby("model").frac.transform("max")]
    final_bpb = {m: dict(zip(g.task.str.removeprefix("bpb_"), g.primary_score.round(4)))
                 for m, g in final.groupby("model")}
    return dict(cells=cells, final_bpb=final_bpb, language_sets=sets,
                languages=langs["languages"], fineweb_iso2=iso2)


def mixtures(cells: list[dict]) -> dict:
    """Per-language token shares of every (scheme, L) training mixture: the
    FineWeb-2 half split as the builder's own plan splits it (read through
    src/pretrain/data/data_progress.py, which prefers plan.json and never
    estimates silently), plus the fixed English share. Token counts are the
    share times the training budget of the mixture's 1.7B reference run (its
    largest planned run where it has none)."""
    lt = _grid()
    sys.path.insert(0, str(REPO / "src/pretrain/data"))
    import data_progress as dp
    order = {s: i for i, s in enumerate(lt.LADDER)}
    out = []
    for L, scheme in dp.MIXTURES:
        cfg = lt.DATA_SCHEMES[scheme]
        if cfg.get("english"):   # L = 1 English-source variants: no mixture to show
            continue
        langs = dp.language_sets(scheme).get(L, [])
        col = dp.column(dp.DEFAULT_DATA_DIR, L, scheme, langs, {})
        if langs and col["source"] in ("—", dp.ESTIMATED):
            print(f"mixtures: skip {scheme} L{L} (no exact per-language counts: {col['source']})")
            continue
        fw_total = sum(col["tokens"].values())
        en = 1.0 if L == 1 else lt.EN_SHARE / 100
        share = {"eng_Latn": en, **{k: (1 - en) * v / fw_total for k, v in col["tokens"].items()}}
        runs = [c for c in cells if c["scheme"] == scheme and c["L"] == L and c["tokens"]]
        ref = max(runs, key=lambda c: (c["size"] == "1.7B", order[c["size"]])) if runs else None
        out.append(dict(scheme=cfg["sets"] if scheme != "AT3" else "A", T=cfg["temp"], L=L,
                        name=scheme, ref_size=ref and ref["size"], ref_tokens=ref and ref["tokens"],
                        shares={k: round(v, 6) for k, v in share.items()}))
    return dict(mixtures=out)


def evaluation(languages: list[str]) -> dict:
    """The ladder page's score curves and benchmark cards.

    Curves: rq00's score_curves.csv (per language: benchmark score per size
    along the run, mean over the cells that train the language) and, for
    "all", predictivity_seeds/benchmark_curves.csv averaged the same way (per
    cell over its trained-language tasks, then over the cells of a size).
    The x grid is training tokens in Chinchilla multiples (5 = the full run);
    `sizes` carries each rung's full-run tokens and FLOPs parameters (baseline
    ladder) so the page can show tokens or compute = 6 N D.
    Cards: configs/tasks.json (n_options, languages, the example and dataset
    written by src/evals/scripts/derive_task_options.py --examples).
    The EXTRA_FAMILIES are shown as part of their main benchmark."""
    from analysis.utils import benchmark_family
    from mkdocs_hooks import _ORGS, _PEOPLE
    from snr.download.ladder import cell_params
    blocked = re.compile(rf"{_PEOPLE}|{_ORGS}|epfl|swiss", re.I)
    hp = json.loads((REPO / "src/pretrain/hyperparams/hyperparams_deep.json").read_text())["configs"]

    sc = pd.read_csv(paths.GATE_AND_CURVES / PRED / "score_curves.csv")
    sc["family"] = merge_extra(sc["family"])
    sc["c"] = (sc["chinchilla"] * 4).round() / 4          # the saves drift a few iterations off the grid
    sc["w"] = sc["score"] * sc["models"]
    g = sc.groupby(["language", "family", "size", "c"])
    cur = (g["w"].sum() / g["models"].sum()).rename("score").reset_index()
    chance = sc.groupby(["language", "family"])["chance"].mean()

    bc = pd.read_csv(paths.GATE_AND_CURVES / ALL / "benchmark_curves.csv")
    bc["family"] = merge_extra(bc["task"].map(benchmark_family))
    bc["size"] = bc["model"].str.extract(r"^lm-([\d.]+[MB])-", expand=False)
    bc["c"] = (bc["frac"] * 5 * 4).round() / 4
    per_cell = bc.groupby(["model", "size", "family", "c"])["primary_score"].mean().reset_index()
    allc = per_cell.groupby(["size", "family", "c"])["primary_score"].mean().rename("score").reset_index()
    allc["language"] = "all"
    cur = pd.concat([cur, allc[cur.columns]])
    fam_chance = chance.groupby("family").mean()

    grid = sorted(cur["c"].unique())
    pos = {c: i for i, c in enumerate(grid)}
    curves = {}
    for (lang, fam, size), d in cur.groupby(["language", "family", "size"]):
        ys = [None] * len(grid)
        for c, s in zip(d["c"], d["score"]):
            ys[pos[c]] = round(float(s), 4)
        ch = fam_chance.get(fam) if lang == "all" else chance.get((lang, fam))
        node = curves.setdefault(lang, {}).setdefault(fam, {"chance": None if ch != ch else ch, "sizes": {}})
        node["sizes"][size] = ys
        if node["chance"] is not None:
            node["chance"] = round(float(node["chance"]), 4)
    sizes = [s for s in ["90M", "175M", "350M", "600M", "1B", "1.7B", "3B"] if s in set(cur["size"])]

    tj = json.loads((REPO / "configs/tasks.json").read_text())
    meta = tj["benchmarks"]
    fams = sorted({f for lang in curves.values() for f in lang})
    cards = {}
    for fam in fams:
        tasks = {k: v for k, v in tj["tasks"].items() if EXTRA_FAMILIES.get(v["benchmark"], v["benchmark"]) == fam and "pretraining" in v["stages"]}
        opts = pd.Series([v["n_options"] for v in tasks.values() if "n_options" in v])
        m = meta.get(fam) or meta.get(re.sub(r"^rf(gm)?_", "", fam)) or {}
        examples = {}
        for k in sorted(tasks):                            # first task of each language, in name order
            v = tasks[k]
            if "example" in v and v["language"] not in examples and not fam.startswith("rfgm_"):
                src = v.get("source")
                examples[v["language"]] = dict(task=k, **v["example"], source=src,
                                               anonymized=bool(src and blocked.search(src)))
                if examples[v["language"]]["anonymized"]:
                    examples[v["language"]]["source"] = None
        cards[fam] = dict(
            # display name without its byline ("(X et al.)", "(X & Y)", "(X 2023)"): no author names on the site
            name=no_byline(m.get("name", fam)),
            venue=m.get("venue"), paper=m.get("paper") or m.get("url"),
            format=m.get("format") and re.sub(r"\s*\([^)]*\.jsonl?\)", "", m["format"]),   # no internal file paths
            n_options=int(opts.mode()[0]) if len(opts) else None,
            options_vary=bool(opts.nunique() > 1),
            languages=sorted({v["language"] for v in tasks.values()} - {"multi"}),
            # INCLUDE v2 "og" items have no English task of their own: the
            # English version of the same items is the include_v2_en family
            english_twin="include_v2_en" if fam == "include_v2_og" else None,
            # no item of INCLUDE v2 records a dataset id: the card links the v1 release
            fallback_source=dict(id="CohereForAI/include-base-44", label="INCLUDE v1") if fam.startswith("include_v2") else None,
            examples=examples)
    missing = [f for f in fams if f not in meta and re.sub(r"^rf(gm)?_", "", f) not in meta]
    if missing:
        print(f"evaluation: no tasks.json 'benchmarks' entry for {missing}")
    return dict(grid=grid, sizes={s: dict(tokens=hp[s]["predictivity"]["train_tokens"], params=cell_params(s, "deep"))
                                  for s in sizes},
                languages=["all"] + [l for l in languages if l in curves], curves=curves, benchmarks=cards)


GATE_SIZES = ["90M", "175M", "350M", "600M", "1B", "1.7B"]
# Public-model lines left off the site: internal checkpoints that are not
# released, so naming them would identify the authors (double-blind review).
UNRELEASED_LINES = {"apertus3-a06", "ap-from8b-TOP256"}
UNRELEASED = r"apertus3|a06|from8b|distill"   # guard for a line renamed upstream


def _names(keys) -> dict:
    """Display name per benchmark key (`rf_belebele` -> `Belebele RF`), the
    paper's own naming (analysis.grids.paper_name)."""
    from analysis.grids import paper_name
    return {k: paper_name(k) for k in sorted(set(keys))}


def _public_readers(tasks: set) -> tuple[dict, pd.DataFrame | None]:
    """(readers, floors) over the released public models only. readers: task
    -> the models whose own final run clears the gate on it, smallest first,
    as [model, size, post_trained]. floors: task, external_floor, external_bin
    recomputed the way above_random_external.floors does, but with the
    unreleased lines dropped, so no internal checkpoint sets a floor colour.
    ({}, None) when the external parquet is not in this checkout (set
    SNR_MULTILINGUAL_DATA_DIR)."""
    from analysis.rq00_gate_and_curves.above_random import scores_and_mask
    from analysis.rq00_gate_and_curves.above_random_external import BINS, external_models, floor_of
    from analysis.utils import build_snr_pool
    try:
        df = build_snr_pool("external", untrained=True)
    except ValueError:            # no external parquet: build_snr_pool has nothing to concatenate
        print("gate: no external parquet in this checkout, the floors view lists no public model")
        return {}, None
    m = external_models(df)
    m = m[~m["line"].isin(UNRELEASED_LINES)
          & ~m["line"].str.contains(UNRELEASED, case=False)
          & ~m["model"].str.contains(UNRELEASED, case=False)]
    df = df[df["model"].isin(m["model"])]
    _, mask, _, runs = scores_and_mask(df, runs=True)[:4]
    fl = mask.rename_axis("task").reset_index()
    fl = pd.DataFrame({"task": fl["task"], "external_floor": fl["task"].map(floor_of(fl))})
    fl["external_bin"] = fl["external_floor"].map({lvl: name for name, lv in BINS for lvl in lv})
    runs = runs[runs["above"].eq(1) & runs["task"].isin(tasks)].merge(m, on="model").sort_values(["params", "model"])
    return {t: g[["model", "size", "post_trained"]].values.tolist() for t, g in runs.groupby("task")}, fl


def gate() -> dict:
    """rq00, the page's five views: the gate per (task, size) (share of runs
    above chance), the smallest size above chance per (benchmark, language),
    the share of cells above chance against the tokens a language was trained
    on (rq01 tokens_seen.py, every checkpoint of seed 1904), the format story
    (one INCLUDE and one Belebele item as published, RF and LLM-RF; the paper's
    Figure 7 table) and the
    benchmark floors of the public models."""
    g = paths.GATE_AND_CURVES / PRED
    share = pd.read_csv(g / "above_random_share.csv")
    sizes = [s for s in GATE_SIZES if s in share.columns]

    first = pd.read_csv(g / "first_size_above_random_paper.csv")
    langs = list(dict.fromkeys(first["language"]))          # the paper's order: English, then scheme A's resource order
    # 3B (Figure 5): a cell never above chance up to 1.7B is above from 3B where at least half its tasks pass on the
    # six configurations trained to 3B, tasks pooled per (benchmark, language) as gate_panels does
    from analysis.grids import smallest_safe
    from analysis.rq00_gate_and_curves.above_random import MIN_SHARE
    from analysis.utils import FAMILY_MERGE
    at3 = (pd.read_csv(paths.SIZE_GENERALISATION / PRED / "gate_crossover_per_task.csv")
           .groupby(["benchmark", "language"])["above_3B"].mean().ge(MIN_SHARE))
    first["level"] = [("3B" if at3.get((b, l), False) else lv) if lv == "never" else lv
                      for b, l, lv in first[["benchmark", "language", "level"]].values]
    # the screened benchmarks (Figure 5's *), read at 600M, 1B and 1.7B (3B where passes_3B has a verdict); their
    # tasks of an analysed benchmark stay out, its cells are the analysed ones
    scr = pd.read_csv(g / "gate_screened_verdicts_all_considered.csv")
    scr = scr[~scr["family"].isin(first["benchmark"]) & scr["language"].isin(langs)]
    scr = scr.assign(benchmark=scr["family"].map(lambda f: FAMILY_MERGE.get(f, f)))
    probe = ["600M", "1B", "1.7B"]
    ok = scr.groupby(["benchmark", "language"])[[f"above_{s}" for s in probe] + ["passes_3B"]].mean().ge(MIN_SHARE)
    lv = smallest_safe(ok[[f"above_{s}" for s in probe]].astype(float))
    screened = pd.DataFrame({"level": [probe[int(i)] if i >= 0 else "3B" if ok.loc[k, "passes_3B"] else "never"
                                       for k, i in lv.items()]}, index=ok.index).reset_index()
    first = pd.concat([first, screened], ignore_index=True)
    order = list(first.assign(ok=~first["level"].isin(["never", "3B"])).groupby("benchmark")["ok"].sum()
                 .sort_values(ascending=False, kind="stable").index)    # the paper's order (screened ones by the same rule)

    tok = _tokens_dir()
    by_b = pd.read_csv(tok / "pass_prob_vs_train_tokens_by_benchmark_1904_ckpts_points.csv")
    every = pd.read_csv(tok / "pass_prob_vs_train_tokens_all_1904_ckpts.csv").assign(benchmark="all")
    pts = pd.concat([by_b, every])[["benchmark", "model_size", "share_above", "n_cells", "tokens", "bin_lo", "bin_hi"]]

    # one item of a letter-format benchmark as published, RF and LLM-RF (the same item in all three)
    tj = json.loads((REPO / "configs/tasks.json").read_text())["tasks"]
    fmt = []
    for fam, lang in [("include_base_44", "greek"), ("belebele", "eng_Latn")]:
        ts = dict(letter=f"{fam}_{lang}", rf=f"rf_{fam}_{lang}", llm=f"rfgm_{fam}_{lang}")
        if all("example" in tj.get(t, {}) for t in ts.values()):
            fmt.append(dict(name=_names([fam])[fam], language=tj[ts["letter"]]["language"],
                            **{k: tj[t]["example"] for k, t in ts.items()}))

    rf = pd.read_csv(paths.GATE_AND_CURVES.parent / "rq00_task_reformulation/reformulations_gate_paper.csv")

    ext = pd.read_csv(g / "above_random_external.csv")
    floors = ext[["task", "family", "language", "n_options", "ladder_floor", "external_floor", "external_bin"]]
    readers, public = _public_readers(set(floors["task"]))
    if public is not None:        # the colour follows the listed public models only
        floors = (floors.drop(columns=["external_floor", "external_bin"]).merge(public, on="task")
                  .dropna(subset=["external_floor"]))
    else:
        print("gate: WARNING floors keep above_random_external.csv buckets, which include unreleased lines")

    keys = list(share["family"]) + list(first["benchmark"]) + list(by_b["benchmark"]) + list(rf["family"]) + list(floors["family"])
    return dict(
        sizes=sizes, names=_names(keys),
        tasks=table(share[["task", "family", "language", "n_options", "random_baseline", *sizes]]),
        first_size=dict(languages=langs, benchmarks=order, levels=[*sizes, "3B"], screened=sorted(set(screened["benchmark"])),
                        cells=first[["benchmark", "language", "level"]].values.tolist()),
        pass_tokens=rows(pts),
        format_example=dict(items=fmt),
        # p kept to two significant digits (rows() rounds to 4 decimals, which zeroes most of them)
        reformulation=[dict(r, p_mcnemar=float(f"{p:.2g}")) if p == p else r for r, p in zip(rows(rf), rf["p_mcnemar"])],
        floors=dict(tasks=rows(floors), readers=readers))


def gate_example() -> dict:
    """rq00's gate explained on any task (above_random_example.py draws one):
    per task its chance level, item count, the score a run needs, the mask per
    size, every run that trains the language with its final score, Wilson
    lower bound and verdict, its score at each tenth of the run, and rq02's
    DA-size (to 1.7B) and DA-ckpt (90 % of the run) cells of the task."""
    import numpy as np
    from analysis.rq00_gate_and_curves.above_random import wilson_lcb

    def needed(n: int, chance: float):
        """The smallest accuracy whose Wilson bound over n items clears chance
        (above_random_example.needed_score), None when even 100 % does not."""
        ks = np.arange(n + 1)
        ok = ks[wilson_lcb(ks / n, np.full(n + 1, n)) > chance]
        return round(float(ok[0] / n), 4) if len(ok) else None

    g = paths.GATE_AND_CURVES / PRED
    meta = pd.read_csv(g / "above_random_scores.csv").set_index("task")
    mask = pd.read_csv(g / "above_random_mask.csv").set_index("task")
    sizes = [s for s in GATE_SIZES if s in mask.columns]
    runs = pd.read_csv(g / "above_random_runs.csv")
    runs = runs[runs["trained"] & runs["above"].notna() & runs["bucket"].isin(sizes)]   # no verdict: no chance level
    runs = runs[runs["task"].map(meta["language"]).notna() & ~runs["task"].map(meta["language"]).isin(["multi", "??"])]
    cur = pd.read_csv(paths.GATE_AND_CURVES / ALL / "benchmark_curves.csv")
    cur["k"] = (cur["frac"] * 10).round(6)
    cur = cur[cur["k"] % 1 == 0].merge(runs[["task", "model"]], on=["task", "model"])
    traj = {key: dict(zip(d["k"].astype(int), d["primary_score"].round(4))) for key, d in cur.groupby(["task", "model"])}
    da = pd.read_csv(paths.DECISION_ACCURACY / PRED / "da_all_per_benchmark_multi_axes.csv")
    da_size = da[(da["da_def"] == "DA-size") & (da["size_to"] == "1.7B")]
    da_ckpt = da[(da["da_def"] == "DA-ckpt") & da["comparison"].str.startswith("f90@")]
    cells = {t: dict(zip(d["size_from"], d["decision_acc"].round(3))) for t, d in da_size.groupby("task")}
    ckpts = {t: dict(zip(d["size_from"], d["decision_acc"].round(3))) for t, d in da_ckpt.groupby("task")}
    models = sorted(runs["model"].unique())
    idx = {m: i for i, m in enumerate(models)}
    out = {}
    for task, d in runs.groupby("task"):
        r = meta.loc[task]
        out[task] = dict(
            family=r["family"], language=r["language"], chance=round(float(r["random_baseline"]), 4),
            n_items=int(r["n_items"]), need=needed(int(r["n_items"]), float(r["random_baseline"])),
            mask=[None if pd.isna(mask.at[task, s]) else int(mask.at[task, s]) for s in sizes],
            runs=[[idx[m], b, round(float(sc), 4), round(float(lcb), 4), int(a),
                   [traj.get((task, m), {}).get(k) for k in range(1, 11)]]
                  for m, b, sc, lcb, a in d[["model", "bucket", "score", "lcb", "above"]].itertuples(index=False)],
            da_size=cells.get(task, {}), da_ckpt=ckpts.get(task, {}))
    # one file per benchmark, fetched when the reader picks it (all of them are ~4 MB)
    fams = {}
    for task, t in out.items():
        fams.setdefault(t["family"], {})[task] = t
    index = dict(sizes=sizes, models=models, names=_names(fams),
                 families={f: {k: v["language"] for k, v in sorted(ts.items())} for f, ts in sorted(fams.items())})
    return index, fams


def recipe() -> dict:
    """rq11 (which benchmark, posed and scored how) and rq10 (does the 1.7B
    ranking hold at 3B): the recommendation table, the DA-size per variant and
    size, and the DA of each proxy against the 3B and the 1.7B reference on the
    same design pairs."""
    from analysis.utils import RELIABLE_DA
    r = paths.EVALUATION_RECIPE / PRED
    ref = paths.SIZE_GENERALISATION / PRED
    rec = pd.read_csv(r / "recipe_da_size_recommendation_multi_axes.csv")
    return dict(
        tau=RELIABLE_DA, names=_names(rec["benchmark"]), recommendation=rows(rec),
        overview=rows(pd.read_csv(r / "recipe_da_size_overview_multi_axes.csv")),
        above_reference=rows(pd.concat([pd.read_csv(ref / "above_reference_3B.csv"),
                                        pd.read_csv(ref / "above_reference_1.7B_design3B.csv")])
                             .drop(columns=["non_emb", "n_matching"])))


def _tokens_dir() -> Path:
    """The tokens-seen tables (share above chance against the tokens of the
    language seen): rq00_chance_vs_train_tokens/ once that folder exists,
    rq01_scaling_predictability/ before the move."""
    d = getattr(paths, "CHANCE_VS_TRAIN_TOKENS", None)
    return (d if d is not None and (d / ALL).exists() else paths.SCALING_PREDICTABILITY) / ALL


def lookup(cells: list[dict]) -> dict:
    """The recommender's minimum-tokens table: per (benchmark, language, proxy
    size), the fewest training tokens of the language from which the benchmark
    stays above chance — the table form of the tokens-seen panels
    (pass_prob_vs_train_tokens_by_benchmark_1904_ckpts.csv, every evaluated
    tenth of every seed-1904 run). A (benchmark, language, size, L, tenth) cell
    is above chance when at least MIN_SHARE of the benchmark's tasks in that
    language are (each task by rule 1's cell rule, as in the table), the same
    family-level rule as rq00's first_size_above_random. The threshold is the
    smallest token count from which EVERY cell with at least as many tokens is
    above chance (rq00's 'stays above' reading, on the token axis instead of the
    size axis); null when the cell with the most tokens is still at chance.
    `lo`/`hi` are the token range the size's cells cover. The default budget of
    a size is the most common budget of its runs in the registry."""
    from analysis.rq00_gate_and_curves.above_random import MIN_SHARE
    c = pd.read_csv(_tokens_dir() / "pass_prob_vs_train_tokens_by_benchmark_1904_ckpts.csv",
                    usecols=["benchmark", "task", "language", "model_size", "language_scheme", "frac",
                             "train_tokens", "above_chance"])
    if c["train_tokens"].isna().any():
        print(f"lookup: {c['train_tokens'].isna().mean():.0%} of the cells have no token count "
              "(the mixture plans were unreachable when rq tokens_seen ran) and are left out")
    c = c.dropna(subset=["train_tokens"]).assign(benchmark=lambda x: merge_extra(x["benchmark"]))
    key = ["benchmark", "language", "model_size"]
    cell = (c.assign(above=c["above_chance"].astype(bool))
            .groupby([*key, "language_scheme", "frac"])
            .agg(tokens=("train_tokens", "mean"), share=("above", "mean"), n_tasks=("task", "nunique"))
            .reset_index())
    cell["ok"] = cell["share"].ge(MIN_SHARE)

    def threshold(g: pd.DataFrame) -> pd.Series:
        g = g.sort_values("tokens")
        bad = g.loc[~g["ok"], "tokens"]
        above = g.loc[g["tokens"] > bad.max(), "tokens"] if len(bad) else g["tokens"]
        return pd.Series(dict(min_tokens=above.min() if len(above) else None, lo=g["tokens"].min(),
                              hi=g["tokens"].max(), n_cells=len(g), n_tasks=g["n_tasks"].max()))

    t = cell.groupby(key).apply(threshold, include_groups=False).reset_index()
    # three significant figures: rounding to millions turned sub-million counts into 0
    t[["min_tokens", "lo", "hi"]] = t[["min_tokens", "lo", "hi"]].map(lambda v: v if pd.isna(v) else float(f"{v:.3g}"))
    sizes = [s for s in GATE_SIZES if s in set(t["model_size"])]
    budget = {s: int(pd.Series([r["tokens"] for r in cells if r["size"] == s]).mode().iloc[0]) for s in sizes}
    order = list(t.assign(ok=t["min_tokens"].notna()).groupby("benchmark")["ok"].mean()
                 .sort_values(ascending=False, kind="stable").index)
    return dict(sizes=sizes, budget=budget, min_share=MIN_SHARE, benchmarks=order, names=_names(order),
                table=table(t[[*key, "min_tokens", "lo", "hi", "n_cells", "n_tasks"]]
                            .rename(columns={"model_size": "size"})))


def above_chance_items() -> dict | None:
    """rq12: the benchmarks reduced to the items the 1.7B reference answers
    above chance (None until the analysis is merged into this checkout)."""
    d = paths.GATE_AND_CURVES.parent / "rq12_above_chance_items" / "pretraining/predictivity"
    if not d.exists():
        return None
    return dict(survival=rows(pd.read_csv(d / "above_chance_items_survival.csv")),
                da_size=rows(pd.read_csv(d / "above_chance_items_da_size_both_axes.csv")),
                gate=rows(pd.read_csv(d / "above_chance_items_gate_pass_share.csv")))


def english_only() -> dict | None:
    """rq13: do the English-only (L1) runs read the English benchmarks better
    than the multilingual runs of the same size (None until merged)."""
    d = paths.GATE_AND_CURVES.parent / "rq13_english_only" / "pretraining/predictivity"
    if not d.exists():
        return None
    return dict(verdict=rows(pd.read_csv(d / "english_only_verdict.csv")),
                scores=rows(pd.read_csv(d / "english_only_scores_summary.csv")))


def _tables() -> list:
    """(json name, builder) of the plain rqNN_ tables."""
    def da():
        # rq02 names every table by its pair set (rule 15): the site reads the multi-axis pairs
        d = pd.read_csv(paths.DECISION_ACCURACY / PRED / "da_all_per_benchmark_multi_axes.csv")
        return dict(
            early_small=rows(pd.read_csv(paths.DECISION_ACCURACY / PRED / "early_small_da_goal_summary_multi_axes.csv")),
            per_task=table(d[["language", "benchmark", "task", "da_def", "comparison", "decision_acc"]]
                           .assign(benchmark=lambda x: merge_extra(x["benchmark"]))))

    def recommend():
        """The recommender's DA per (task, comparison) and the BPB DA-goal per
        (proxy size, tenth), for each pair set: rq02's own melt of its per-task
        table (da_per_benchmark.melt_da) and the BPB mean of
        early_small_da_goal_summary, read on the one-axis or every pair."""
        from analysis.rq02_decision_accuracy.da_per_benchmark import melt_da
        from analysis.utils import AXES_SUFFIX, LANGUAGE_AGGREGATES, assign_language, benchmark_family, one_axes
        per_task = pd.read_csv(paths.DECISION_ACCURACY / PRED / "da_all_per_task_both_axes.csv")
        early = pd.read_csv(paths.DECISION_ACCURACY / PRED / "da_goal_early_small_per_task_both_axes.csv")
        early = early[(early["task"].map(benchmark_family) == "bpb") & ~early["task"].map(assign_language).isin(LANGUAGE_AGGREGATES)]
        out = {"names": _names(merge_extra(per_task["task"].map(benchmark_family)))}
        for axes in ("mono-axis", "multi-axis"):
            d = melt_da(one_axes(per_task, axes).set_index("task"))
            d = d[d["da_def"].isin(["DA-size", "DA-ckpt"])].assign(benchmark=lambda x: merge_extra(x["benchmark"]))
            wide = d.pivot_table(index=["language", "benchmark", "task"], columns="comparison", values="decision_acc")
            out[AXES_SUFFIX[axes].strip("_")] = dict(
                per_task=table(wide.reset_index()),          # one row per task, one column per comparison
                bpb_early=rows(one_axes(early, axes).groupby(["proxy_size", "frac"], as_index=False)["da"].mean()))
        return out

    def ext():
        e = paths.EXTERNAL_FRAMEWORKS / "all/external"
        return dict(ours=rows(pd.read_csv(e / "top_apertus.csv")), allenai=rows(pd.read_csv(e / "top_allenai.csv")),
                    agreement=rows(pd.read_csv(e / "shared_task_agreement.csv")),
                    per_variant=rows(pd.read_csv(e / "pearson_r_per_variant.csv")))

    def design():
        d = pd.read_csv(paths.BENCHMARK_DESIGN / PRED / "per_family_snr.csv")
        d["data_source"] = d["data_source"].map(no_byline, na_action="ignore")
        return rows(d)

    return [
        ("scaling", lambda: dict(
            regimes=rows(pd.read_csv(paths.SCALING_PREDICTABILITY / ALL / "scaling_regimes.csv")),
            families=rows(pd.read_csv(paths.SCALING_PREDICTABILITY / ALL / "rq1_families.csv")))),
        ("decision_accuracy", da),
        ("recommend", recommend),
        ("snr", lambda: dict(
            per_task=table(pd.read_csv(paths.NOISE_AND_SNR / PRED / "snr.csv")),
            effect_over_seed=table(pd.read_csv(paths.NOISE_AND_SNR / ALL / "effect_over_seed.csv")))),
        ("surrogates", lambda: dict(
            rho=rows(pd.read_csv(paths.SURROGATES / PRED / "rq3_surrogates.csv")),
            best_variant=rows(pd.read_csv(paths.SURROGATES / PRED / "best_variant_per_language.csv")))),
        ("design_decisions", lambda: dict(
            # one design decision at a time: rq05's tables are the mono-axis pairs
            da=rows(pd.read_csv(paths.DESIGN_DECISIONS / ALL / "rq4_da_size_by_intervention_mono_axis.csv")),
            effect=rows(pd.read_csv(paths.DESIGN_DECISIONS / ALL / "rq4_effect_vs_seed.csv")),
            early=rows(pd.read_csv(paths.DESIGN_DECISIONS / ALL / "rq2_da_goal_early_small_mono_axis.csv")))),
        ("transfer", lambda: dict(
            summary=rows(pd.read_csv(paths.LANGUAGE_TRANSFER / ALL / "rq5_transfer_summary.csv")),
            per_language=table(pd.read_csv(paths.LANGUAGE_TRANSFER / ALL / "rq5_transfer.csv",
                                          usecols=["L", "task", "trained", "reference_size", "k", "observed",
                                                   "pred_transfer", "pred_last", "err_transfer", "err_last"])))),
        ("external", ext),
        ("subsets", lambda: rows(pd.read_csv(paths.SUBSET_SELECTION / "all/external/summary.csv"))),
        ("benchmark_design", design),
        ("recipe", recipe),
        ("above_chance_items", above_chance_items),
        ("english_only", english_only),
    ]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lad = guarded("ladder", ladder)
    if lad is not None:
        dump("ladder", lad)
        for name, fn in [("mixtures", mixtures), ("lookup", lookup)]:
            obj = guarded(name, fn, lad["cells"])
            if obj is not None:
                dump(name, obj)
        obj = guarded("evaluation", evaluation, sorted(lad["languages"]))
        if obj is not None:
            dump("evaluation", obj)
    else:
        print("WARNING mixtures, lookup, evaluation: skipped, they need the ladder grid")
        SKIPPED.extend(["mixtures", "lookup", "evaluation"])
    obj = guarded("facts", lambda: json.loads((REPO / "documents/ladder-facts.json").read_text()))
    if obj is not None:
        dump("facts", obj)

    obj = guarded("gate", gate)
    if obj is not None:
        dump("gate", obj)
    ex = guarded("gate_example", gate_example)
    if ex is not None:
        index, fams = ex
        dump("gate_example", index)
        (OUT / "gate_example").mkdir(exist_ok=True)
        for fam, tasks in fams.items():
            (OUT / "gate_example" / f"{fam}.json").write_text(json.dumps(tasks, separators=(",", ":")))
        print(f"gate_example/  {len(fams)} files")

    for name, fn in _tables():
        obj = guarded(name, fn)
        if obj is None:
            if name in ("above_chance_items", "english_only") and name not in SKIPPED:
                print(f"{name}: skipped, its analysis folder is not in this checkout")
            continue
        dump(name, obj)

    # Per-page data of the additional views: every scripts/site_data/<page>.py
    # defines build() -> {json name: object}, dumped like the tables above.
    import importlib.util
    for mod in sorted((REPO / "scripts/site_data").glob("*.py")):
        def run(mod=mod):
            spec = importlib.util.spec_from_file_location(f"site_data_{mod.stem}", mod)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.build()
        out = guarded(f"site_data/{mod.name}", run)
        for name, obj in (out or {}).items():
            dump(name, obj)

    if SKIPPED:
        print(f"WARNING {len(SKIPPED)} JSON builds skipped on a missing input (older files kept): {', '.join(SKIPPED)}")


if __name__ == "__main__":
    main()
