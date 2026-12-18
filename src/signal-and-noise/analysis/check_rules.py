"""Check the analysis outputs on disk against analysis/RULES.md.

Reads every CSV under analysis/rq*/pretraining/ and reports each violation it
can detect from the tables alone; exits non-zero when it finds one. What it
checks, by rule:

  10  no size outside ANALYSIS_SIZES anywhere — no size ABOVE the
      reference (3B): not a value in a size-like column, not a column name
   7  no `multi` / `??` row in a table that has a language column
   5  no finite decision accuracy where the pair count is below MIN_PAIRS
      (long tables with an n_pairs column; the wide da_all_per_task_both_axes against
      its da_all_n_pairs_per_task_both_axes twin)
   6  every task name is a per-language parent, except under rq08
   3  a table with a `frac` column covers the ten tenths
  12  a CSV of the same name next to every PNG
   2  a table with `task`, `L` and `data` columns holds no untrained
      (task, L, data build) row, except under rq06 and the rq00 gate (a table
      written before 2026-10-05 carries the build in `scheme`, and is read so);
      and rq06, exempt from that, holds no benchmark outside `auto` (the probe
      candidates are not in the populations; the rq00 gate keeps them by design)

  17  every generated block names a generator the regeneration runs: a README
      `<!-- BEGIN auto:KEY (script ...) -->` block's script is in
      run_all_predictivity.sh, a paper `% BEGIN generated: KEY (script)` block's
      and a whole generated paper section's (GENERATED_TEX: they carry no
      marker, so the paper sources read clean) in scripts/refresh_analysis.sh.
      (Artifacts no generator wrote are flagged by the refresh itself.)
  18  every script that writes a `_paper` figure saves it through
      `style.save_paper`, which refuses a figure with a title or description,
      an uncapitalized axis label, or a dash or ';' in a label or legend, and
      warns (does not refuse) on unequal legend columns; the figure itself is
      checked when it is drawn.
  16  with --names: lists the decision-accuracy artifacts whose file name does
      not say which DA and which pair set. Advisory, not counted: what it
      lists today are orphans (no writer left), which rule 17 leaves to the user.

Rules 1, 4, 8, 9, 11, 13, 14, 15 and 19 need the code, not the tables; the review skill
reads them off the diff.

    python analysis/check_rules.py [--root analysis] [--quiet] [--names]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
from pandas.api.types import is_numeric_dtype

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from analysis.utils import (ANALYSIS_SIZES, AXES_SUFFIX, BBPB, EVAL_SIZES, FRAC_TOL, LANGUAGE_AGGREGATES,  # noqa: E402
                            MIN_PAIRS, NOISE_WINDOW, CKPT_DA_EARLY_FRACS, SHARED_FRACS,
                            _is_parent_task, auto_tasks, benchmark_family, is_trained)

# Rule 10, derived from the constants, never spelled out, so that moving
# TARGET_SIZE moves the check: every evaluated size past the reference — 3B
# today. The loader drops it in utils.build_snr_pool unless a caller passes
# above_reference, which the size-generalization RQ does (and rq15 for its
# flagged version (ii), rule 10). (90M was in
# this list while its batch-504 runs diverged; since the 2026-09-23 retrain
# at batch 84 it is the ladder's first rung.)
FORBIDDEN_SIZES = tuple(s for s in EVAL_SIZES if s not in ANALYSIS_SIZES)

SIZE_COLS = ("size", "proxy_size", "bucket", "reference", "reference_size", "small", "target")
# Figure families that are views of one table (rule 12, below): <stem>_*.png is
# covered by <stem>.csv. Keep this list short and justified.
SHARED_TABLES = {"da_size_vs_da_ckpt_reliable_tasks_": "da_all_reliable_tasks_both_axes",     # figure prefix -> its table
                 "benchmark_curves_paper": "benchmark_curves"}   # the bare copy of a 700k-row curve table
# folders allowed to break a rule, by rule number, each with its reason:
#  6  rq08 reads the sub-benchmarks by design; rq07 compares against AllenAI's own task names
#  2  rq06 is the untrained-language question; the rq00 gate must cover every task; rq15's
#     a4_transfer.csv is the ATLAS transfer question (untrained targets by design, A4 only)
#  7  the rq00 gate tables list every task, the aggregates included (they are not per-language tables)
# 12  rq00's score-curve viewers (~200 grids), rq07, rq08 and rq09 predate the convention and are
#     not yet converted (listed in RULES.md as open work); the 36-sweep pools are frozen (CLAUDE.md)
# 18  rq01's scaling-regimes paper figures predate the rule and are not yet converted (open work)
# 10  the EXTERNAL model pools have their own size axis (270M, 4B, 7-9B, ... 70B): their "3B"
#     is somebody else's model, not this ladder's rung, and the rule is about this ladder.
#     rq10 is the size-generalization RQ — the one analysis of OUR sweep that passes
#     above_reference=True, so its tables carry the 3B rung by design.
#     rq15 (the ATLAS comparison) runs every fit a second time on 90M-3B, flagged `version = ii` /
#     `with_3b`, by the user's decision of 2026-12-07; its 90M-1.7B rows are the primary ones. It is
#     not exempt: `RULE10_FLAGGED` checks it row by row, 3B allowed only in flagged rows.
#     above_random_external_models.csv lists the public base models by those external buckets.
#     The probe screen reads its candidates at utils.PROBE_SIZES (600M, 1B, 1.7B, 3B; probe.sh's
#     --above-reference gate): rq00's "all considered" tables and probe_survivors carry a 3B
#     column for the screened tasks once the 3B probe results land, the analysed ones never.
EXEMPT = {10: ("custom_swissai_hf", "external", "rq10_size_generalisation", "above_random_external_models.csv",
               "gate_pass_counts_all_considered.csv", "first_size_share_all_considered_paper.csv",
               "gate_screened_verdicts_all_considered.csv", "probe_survivors.csv"),
          6: ("rq08_subset_selection", "rq07_external_frameworks"),
          2: ("rq06_language_transfer", "rq00_gate_and_curves", "a4_transfer.csv"),
          7: ("rq00_gate_and_curves",),
          18: ("regimes.py",),
          12: ("rq07_external_frameworks", "rq08_subset_selection", "rq09_benchmark_design",
               "per_language", "score_curves", "per_benchmark",
               "seeds_1904", "seeds_28_1797", "seeds_28_1797_1904", "custom_swissai_hf", "external", "all")}


def _exempt(path: Path, rule: int) -> bool:
    return any(part in path.parts for part in EXEMPT.get(rule, ()))


# Rule 10, row-level: these folders may carry a size above the reference only in the rows they flag as
# the 90M-3B version (`with_3b` true, or a `version` naming (ii): "ii", "ii-i", "(ii) - (i)").
RULE10_FLAGGED = ("rq15_atlas_comparison",)


def _rule10_flagged_rows(path: Path, df: pd.DataFrame) -> pd.Series:
    """True on the rows a RULE10_FLAGGED folder declares as its 3B version; all False elsewhere."""
    flag = pd.Series(False, index=df.index)
    if any(part in path.parts for part in RULE10_FLAGGED):
        if "with_3b" in df.columns:
            flag |= df["with_3b"].astype(str).str.lower().eq("true")
        if "version" in df.columns:
            flag |= df["version"].astype(str).str.contains("ii", regex=False)
    return flag


LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"


def check_csv(path: Path) -> list[str]:
    # An unsmudged LFS pointer is three short lines that pd.read_csv parses
    # happily as a one-column table, so it raises nothing and every rule below
    # passes on a file whose contents were never read. Sniff the header instead
    # of relying on a parse error.
    try:
        with path.open("rb") as fh:
            if fh.read(len(LFS_POINTER)) == LFS_POINTER:
                return ["unreadable (git-lfs pointer, not smudged); run git lfs pull"]
    except OSError as e:
        return [f"unreadable ({type(e).__name__}: {e})"]
    try:
        df = pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:             # a table with no rows is not a violation
        return []
    except Exception as e:
        # An unreadable table is a finding, not silence: without git-lfs smudge
        # EVERY csv here is a pointer file, and returning [] would let the whole
        # check pass on a tree it never read.
        return [f"unreadable ({type(e).__name__}: {e}); is git-lfs smudged?"]
    out = []
    # rule 10 — both halves: below the ladder and above the reference
    if not _exempt(path, 10):
        rest = df[~_rule10_flagged_rows(path, df)]
        by_row = any(part in path.parts for part in RULE10_FLAGGED)     # a size column there: empty off the flagged rows
        for size in FORBIDDEN_SIZES:
            pat = re.compile(rf"(^|_){re.escape(size)}(_|$)")
            if any(pat.search(c) and (not by_row or rest[c].notna().any()) for c in df.columns):
                out.append(f"rule 10: a {size} column")
            for c in SIZE_COLS:
                if c in df.columns and (rest[c].astype(str) == size).any():
                    out.append(f"rule 10: {size} in column {c}")
    # rule 7
    for c in ("language", "lang"):
        if c in df.columns and not _exempt(path, 7):
            bad = df[c].astype(str).isin(LANGUAGE_AGGREGATES).sum()
            if bad:
                out.append(f"rule 7: {bad} rows with language in {LANGUAGE_AGGREGATES}")
    # rule 5, long form
    if "n_pairs" in df.columns and "da" in df.columns:
        bad = (df["da"].notna() & ~(df["n_pairs"] >= MIN_PAIRS)).sum()   # NaN < MIN_PAIRS is False: an absent pair count would pass
        if bad:
            out.append(f"rule 5: {bad} finite DA cells with fewer than {MIN_PAIRS} pairs")
    # rule 6
    if "task" in df.columns and not _exempt(path, 6):
        tasks = df["task"].dropna().astype(str).unique()
        facets = [t for t in tasks if not _is_parent_task(t)]
        if facets:
            out.append(f"rule 6: {len(facets)} non-parent tasks, e.g. {facets[:3]}")
    # rule 3
    if "frac" in df.columns:
        fr = df["frac"].dropna().astype(float)
        have = set((fr * 10).round().astype(int) / 10)
        missing = [f for f in SHARED_FRACS if f not in have]
        # A within-run DA-ckpt table is read against its own final checkpoint, so
        # the final is not a row of it: rule 3 names that axis itself,
        # `da_early_fracs`, the nine tenths before the final.
        if have == set(CKPT_DA_EARLY_FRACS):
            missing = []
        if missing and len(have) > 1:
            out.append(f"rule 3: frac axis lacks {missing}")
        # the hazard rule 3 names: a checkpoint axis drawn on the twentieths.
        # Rounding to tenths hides it, so test the distance to the tenths, and
        # allow the noise window, where the k/20 points are the rule (rule 4).
        off = fr[((fr * 10).round() / 10 - fr).abs() > FRAC_TOL]
        off = off[off < 1 - NOISE_WINDOW - FRAC_TOL]
        # `*_curves` tables are single-measurement viewers (BPB on its own k/20
        # save grid, the training loss on its logging interval). Rule 3 governs
        # the axis a quantity is READ on and where kinds are compared, not how
        # densely one kind may be drawn against itself.
        if len(off) and not path.stem.endswith("_curves"):
            out.append(f"rule 3: {len(off)} rows off the tenths outside the noise "
                       f"window, e.g. {sorted(set(off.round(3)))[:3]}")
    # rule 2: trained-ness is the BUILD's (`data`); before 2026-10-05 a table's
    # `scheme` column held the build label, and a table on disk may predate that
    build = "data" if "data" in df.columns else "scheme"
    if {"task", "L", build} <= set(df.columns) and not _exempt(path, 2):
        sub = df[["task", "L", build]].dropna().drop_duplicates()
        bad = [(t, L, d) for t, L, d in zip(sub["task"], sub["L"], sub[build]) if not is_trained(str(t), int(L), str(d))]
        if bad:
            out.append(f"rule 2: {len(bad)} untrained (task, L, data build) rows, e.g. {bad[:2]}")
    # rule 2, the probe candidates: rq06 reads untrained languages, never a benchmark outside `auto`
    if "task" in df.columns and "rq06_language_transfer" in path.parts:
        tasks = pd.Series(df["task"].dropna().astype(str).unique()).str.removeprefix(BBPB)
        probe = tasks[~tasks.map(benchmark_family).isin(["bpb", "loss"]) & ~tasks.isin(auto_tasks())]
        if len(probe):
            out.append(f"rule 2: {len(probe)} benchmark tasks outside `auto` (probe candidates), e.g. {list(probe[:3])}")
    return out


def check_wide_pairs(folder: Path) -> list[str]:
    """rule 5 on the wide rq02 table: da_all_per_task_both_axes against da_all_n_pairs_per_task_both_axes."""
    out = []
    for da_path in folder.rglob("da_all_per_task_both_axes.csv"):
        n_path = da_path.with_name("da_all_n_pairs_per_task_both_axes.csv")
        if not n_path.is_file():
            continue
        da = pd.read_csv(da_path); n = pd.read_csv(n_path)
        # Since rule 15 a task has one row per pair set, so `task` alone is not a
        # key: joining on it pairs a DA cell with another set's pair count as
        # soon as the two files are written in different orders.
        key = ["task", "axes"] if "axes" in da.columns and "axes" in n.columns else ["task"]
        da = da.set_index(key); n = n.set_index(key)
        # numeric only: the tables carry descriptive columns too, and comparing
        # one of those against MIN_PAIRS raises rather than reporting
        common = [c for c in da.columns if c in n.columns
                  and is_numeric_dtype(da[c]) and is_numeric_dtype(n[c])]
        n_al = n[common].reindex(da.index)
        # NaN < MIN_PAIRS is False, so an absent pair count would pass silently
        bad = int((da[common].notna() & ~(n_al >= MIN_PAIRS)).sum().sum())
        if bad:
            out.append(f"{da_path.relative_to(folder)}: rule 5: {bad} finite DA cells with fewer than {MIN_PAIRS} pairs")
    return out


def check_png_csv(folder: Path) -> list[str]:
    out = []
    for png in folder.rglob("*.png"):
        if _exempt(png, 12):
            continue
        # The CSV of the same name first. Only if there is none, allow the
        # shared table grids._csv_path writes for a _by_benchmark/_by_language
        # pair — stripping first meant a panel could point at a table computed
        # for the OTHER facet and still pass (rq05's _early panels did).
        stem = re.sub(r"_by_(benchmark|language)(?=_|$)", "", png.stem, count=1)      # as grids._csv_path
        # A family of figures that are VIEWS of one table shares it rather than
        # writing near-identical copies: reliable_tasks.py draws every
        # (threshold x reduction) cut of `da_all_reliable_tasks_both_axes.csv`, whose values do
        # not depend on either, so 12 CSVs would be 12 copies of one. The stem is
        # named explicitly — a prefix rule would let any figure point at a table
        # computed for something else, which is the failure rule 12 exists for.
        shared = next((t for pre, t in SHARED_TABLES.items() if png.stem.startswith(pre)), None)
        if not (png.with_suffix(".csv").is_file() or png.with_name(stem + ".csv").is_file()
                or (shared and png.with_name(shared + ".csv").is_file())):
            out.append(f"{png.relative_to(folder)}: rule 12: no CSV of the same name")
    return out


# Paper sections written whole by a generator, which carry no marker line: glob -> generator.
# They live in documents/paper/sections/rqs/, the hand-written ones (with marked blocks) in sections/.
GENERATED_TEX = {"app_rq*.tex": "make_rq_appendix.py", "app_fixed_populations.tex": "make_rq_appendix.py",
                 "app_02_table_languages.tex": "make_appendix_tables.py"}


def check_generators(root: Path, repo: Path) -> list[str]:
    """Rule 17: a generated block whose generator the regeneration never runs diverges in silence."""
    driver = (root.parent / "run_all_predictivity.sh").read_text()
    refresh = (repo / "scripts" / "refresh_analysis.sh").read_text()
    out = []
    for readme in [root / "README.md", *sorted(root.glob("rq*/README.md"))]:
        for key, note in re.findall(r"<!-- BEGIN auto:(\S+)(?: \(([^)]*)\))? -->", readme.read_text()):
            script = Path(note.split()[0]).name if note else ""
            if not script or script not in driver:
                out.append(f"{readme.relative_to(root)}: rule 17: block auto:{key} names "
                           f"{script or 'no generator'}, which run_all_predictivity.sh does not run")
            elif tag := re.search(r"--tag (\S+)", note):
                # a tagged run writes its own block: the driver must run the script WITH that tag
                if not re.search(rf"{re.escape(script)}\b[^\n]*--tag {re.escape(tag[1])}\b", driver):
                    out.append(f"{readme.relative_to(root)}: rule 17: block auto:{key} needs `{script} --tag {tag[1]}`, "
                               f"which run_all_predictivity.sh does not run")
    sections = repo / "documents" / "paper" / "sections"
    for tex in sorted(sections.glob("*.tex")) + sorted((sections / "rqs").glob("*.tex")):
        text = tex.read_text()
        whole = [g for pat, g in GENERATED_TEX.items() if tex.match(pat)]
        for script in re.findall(r"% BEGIN generated: \S+ \((\S+?)\)", text) + whole:
            if Path(script).name not in refresh:
                out.append(f"{tex.relative_to(repo)}: rule 17: generated by {script}, "
                           f"which scripts/refresh_analysis.sh does not run")
    return out


_PAPER = re.compile(r"""["'][^"'\s]*_paper""")                     # a path literal naming a `_paper` artifact (no space: not prose)
_SAVE = re.compile(r"\b(save|save_figure|savefig)\(")


def check_paper_writers(root: Path) -> list[str]:
    """Rule 18: a `_paper` figure is written through style.save_paper, which lints it.
    Static and per file: a file that calls save_paper passes, so a helper that
    writes a `_paper` path must route it through save_paper itself (as
    grids.level_heatmap does for any `*_paper` stem); one that does not is
    invisible here."""
    out = []
    for py in sorted(root.rglob("*.py")):
        if py.name in ("check_rules.py", "style.py") or _exempt(py, 18):
            continue
        src = py.read_text()
        written = re.sub(r"\bread_\w*\([^()]*\)", "", src)       # a `_paper` table it reads is no write
        if not (_PAPER.search(written) and _SAVE.search(src)):
            continue
        rel = py.relative_to(root)
        if "save_paper(" not in src:
            out.append(f"{rel}: rule 18: writes a `_paper` artifact without style.save_paper")
        out += [f"{rel}:{i}: rule 18: a `_paper` figure saved without style.save_paper"
                for i, line in enumerate(src.splitlines(), 1) if "_paper" in line and _SAVE.search(line)]
    return out


DA_KINDS = ("da_size", "da_ckpt", "da_goal", "da_all")            # da_all: the file holds more than one kind
PAIR_TOKENS = (*AXES_SUFFIX.values(), "_both_axes")                 # _both_axes: an `axes` column carries every pair set


def unnamed_da(root: Path) -> list[str]:
    """Rule 16, advisory: current-sweep artifacts of the DA family (rq02, and any file
    with `da` in its name elsewhere) that do not name the DA kind and the pair set."""
    out = []
    for f in sorted(root.glob("rq*/pretraining/predictivity*/*")):
        if f.suffix not in (".png", ".csv") or not ("rq02_" in str(f) or re.search(r"(^|_)da(_|$)", f.stem)):
            continue
        miss = [w for w, ok in (("the DA kind", any(k in f.stem for k in DA_KINDS)),
                                ("the pair set", any(sfx in f.stem for sfx in PAIR_TOKENS))) if not ok]
        if miss:
            out.append(f"{f.relative_to(root)}: rule 16: the name lacks {' and '.join(miss)}")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=str(Path(__file__).resolve().parent))
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--names", action="store_true", help="also list the rule-16 naming gaps (advisory)")
    a = p.parse_args()
    root = Path(a.root)
    findings = []
    # The analysis tables, plus the paper-local ones. `documents/paper/` was
    # outside every glob until 2026-09-21, so a table the paper cites could
    # break any rule in silence — which is how a re-derived audit table came
    # to carry pair counts rule 2 forbids. The paper quotes these numbers, so
    # they are held to the same rules as the tables they come from.
    # analysis/ -> src/signal-and-noise -> src -> the repo root
    repo = root.resolve().parents[2]
    paper = repo / "documents" / "paper"
    checked = sorted(root.glob("rq*/pretraining/**/*.csv"))
    checked += sorted(paper.rglob("*.csv")) if paper.is_dir() else []
    for csv in checked:
        base = root if root.resolve() in csv.resolve().parents else repo
        for f in check_csv(csv):
            findings.append(f"{csv.relative_to(base)}: {f}")
    findings += check_wide_pairs(root) + check_png_csv(root) + check_generators(root, repo) + check_paper_writers(root)
    if a.names:
        names = unnamed_da(root)
        print("\n".join(names) if not a.quiet else "", end="\n" if names and not a.quiet else "")
        print(f"rule 16 (advisory): {len(names)} decision-accuracy artifacts do not name the DA kind and the pair set")
    if not a.quiet:
        for f in findings:
            print(f)
    by_rule = pd.Series([re.search(r"rule (\d+)", f).group(1) for f in findings if re.search(r"rule (\d+)", f)]).value_counts()
    print(f"check_rules: {len(findings)} findings" + (f" (by rule: {by_rule.to_dict()})" if len(findings) else ""))
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
