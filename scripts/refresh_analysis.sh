#!/usr/bin/env bash
# Bring every derived artefact up to date with the published ladder report.
#
# Nothing under documents/ is hand-maintained except prose: the CSVs, the
# figures, the deck's generated blocks, the report PDF and the compendium all
# derive from one file, and this script regenerates the lot in dependency
# order. Run it whenever new eval results land; a plot or table can then never
# be older than the data.
#
#   bash scripts/refresh_analysis.sh              # fetch the report, then rebuild
#   bash scripts/refresh_analysis.sh --no-fetch   # rebuild from the local copy
#   bash scripts/refresh_analysis.sh --no-deck    # skip the slidev build
#   bash scripts/refresh_analysis.sh --curves     # also redraw rq00's ~150
#                                                 # acc-vs-FLOPs grids (~11 h on
#                                                 # 2026-10-10: the nightly runs
#                                                 # them as two jobs instead)
#   bash scripts/refresh_analysis.sh --no-report  # skip the deck figures, the
#                                                 # report PDF, the compendium
#                                                 # and their figure check
#   PARALLEL=1 bash scripts/refresh_analysis.sh   # the analysis as parallel lanes
#                                                 # (run_all_predictivity.sh)
#
# Two things this cannot guess, both of which silently produce stale numbers:
#
#   FORCE=1 — the fetched report carries its COMMIT time, so a report
#   published at noon and an analysis re-run that evening leave every cached
#   table "newer than the report" and the pipeline reuses them. Pass FORCE=1
#   whenever the report was regenerated since the last analysis run, which is
#   the normal case; without it only the figures downstream are redrawn.
#
#   The run takes hours, so it belongs in a Slurm allocation, not on the
#   login node (src/pretrain/CLAUDE.md).
#
# Prose is the one thing it cannot fix. The last step writes
# documents/ladder-facts.json and prints every headline number that moved, so
# the sentences quoting them can be found instead of quietly going stale.
set -uo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
PY=${PY:-python3}
# Fixed PDF creation date: an unchanged figure re-renders to the same bytes,
# so git sees no diff (PNGs are already deterministic).
export SOURCE_DATE_EPOCH=0
FETCH=1; DECK=1; REPORT=1
CURVES=${CURVES:-0}
for a in "$@"; do
  case "$a" in
    --no-fetch) FETCH=0 ;;
    --no-deck)  DECK=0 ;;
    --no-report) REPORT=0 ;;
    --curves)   CURVES=1 ;;
    *) echo "unknown flag: $a" >&2; exit 2 ;;
  esac
done
FAILED=()
step() { echo; echo "=== $* ==="; }
run()  { "$@"; [ $? -eq 0 ] || FAILED+=("$*"); }

# 1. The ladder report. It is published to an orphan branch of this repo as
#    well as to the Hub, and the branch is what a fresh clone can reach.
if [ "$FETCH" = 1 ]; then
  step "fetch the ladder report"
  if git fetch origin data/ladder-report 2>&1 | tail -2; then
    for d in "$REPO/src/signal-and-noise/data/ladder-report" "$REPO/data/ladder-report"; do
      mkdir -p "$d" && git archive origin/data/ladder-report | tar -x -C "$d"
    done
    echo "installed $(git log -1 --format='%h %s' origin/data/ladder-report)"
  else
    echo "WARNING: fetch failed, continuing with the local copy" >&2
  fi
fi
LADDER=$REPO/src/signal-and-noise/data/ladder-report/ladder_report.csv
[ -f "$LADDER" ] || { echo "no ladder report at $LADDER" >&2; exit 1; }
echo "report: $(wc -l < "$LADDER") rows, $(date -r "$LADDER" '+%Y-%m-%d %H:%M')"

# 2. The analysis. Its own cache re-runs whatever is older than the report, so
#    a refreshed report invalidates every table below it.
# The orphan check below (rule 17) asks which artifacts this refresh did not write.
STARTED=$(mktemp)
trap 'rm -f "$STARTED"' EXIT
step "analysis pipeline"
( cd src/signal-and-noise && HF_HUB_OFFLINE=1 CURVES=$CURVES bash run_all_predictivity.sh ) \
  || FAILED+=("run_all_predictivity.sh")

# 2b. The paper's figures: each is written by an rqNN script above and only
#     its PNG is copied into documents/paper/figures/ (the scripts write the
#     SVG and PDF straight into figures_svg/ and figures_pdf/), its LaTeX
#     tables into documents/paper/tables/, so the paper can never be newer
#     than the tables. Two exceptions, which the orphan scan lists: rq1 is
#     kept as submitted (make_rq_figures.KEPT) and rq2 is copied from
#     rq2_font.png, which make_font_figures.py draws outside this refresh.
step "paper figures"
( cd documents/paper/figures && $PY make_rq_figures.py ) || FAILED+=("make_rq_figures.py")
# The appendix's one page per analysis folder, written into
# documents/paper/sections/rqs/ (every generated page lives there): question
# and key finding read from each README, the figure copied just above.
( cd documents/paper/figures && $PY make_rq_appendix.py ) || FAILED+=("make_rq_appendix.py")

# 2c. The paper's audit tables: a reshape of the same rqNN tables, so the
#     numbers section 4 quotes cannot drift from the ones the figures show.
step "paper tables"
# The compute the sweep was charged, from sacct (read-only; ~15 min):
# plan/compute-costs.{md,json}, whose JSON verify_paper_results.py turns into
# the paper's node-hour and GPU-hour macros.
( cd src/pretrain && $PY compute_cost.py | tail -n 2 ) || FAILED+=("compute_cost.py")
( cd documents/paper/sections && $PY verify_paper_results.py ) || FAILED+=("verify_paper_results.py")
# 2d. The paper's generated blocks (rule 17): the setup appendices' tables (the
#     training grid, seeds, per-ladder hyperparameters, evaluated benchmarks and
#     languages (sections/rqs/app_02_table_languages.tex), read from DATA_SCHEMES / hyperparams / tasks.json and the ladder
#     report). make_surrogate_tables.py is not run: its only target,
#     app_06_snr_new.tex, is no longer in main.tex.
( cd documents/paper/figures && $PY make_appendix_tables.py ) || FAILED+=("make_appendix_tables.py")

# 3. The deck figures, then the two report figures the deck reuses.
if [ "$REPORT" = 1 ]; then
step "figures"
for f in fig_setup fig_languages fig_benchmarks fig_predictivity fig_rq6_sketch \
         fig_benchmark_predictivity fig_rqs fig_appendix fig_from_analysis; do
  echo "-- $f"
  ( cd documents/figures && HF_HUB_OFFLINE=1 $PY "$f.py" ) 2>&1 | tail -3
  [ ${PIPESTATUS[0]} -eq 0 ] || FAILED+=("$f.py")
done

fi

# 3b. The scaling-fit panel. ladder_report.py draws it on the cluster as part of
#     --plot, but this one reads the published CSV alone, so it refreshes here.
step "scaling figure"
$PY - <<'EOF' || FAILED+=("plot_scaling")
import sys
from pathlib import Path
R = Path.cwd()
for d in (R / "src", R / "src" / "pretrain", R / "src" / "signal-and-noise"):
    sys.path.insert(0, str(d))
from snr.download.ladder import ladder_dir
import ladder_report as LR
print("wrote", LR.plot_scaling(ladder_dir() / "ladder_report.csv",
                               R / "documents" / "public" / "ladder"))
EOF

if [ "$REPORT" = 1 ]; then
# 4. The report PDF.
step "report pdf"
run $PY documents/build_report.py

# 5. The compendium. Its source keeps relative paths so the diff stays
#    readable; the published copy needs them inlined, because an artifact can
#    load images only from a data URI.
step "compendium"
run $PY scripts/inline_artifact.py
fi

# 6. Checks that catch a stale or missing figure before anyone presents it.
step "checks"
# Orphans (rule 17): under FORCE=1 every generator rewrites its outputs, so an
# artifact of the current sweep older than this refresh has no generator left —
# a renamed figure's old twin, a script dropped from the driver. Flagged, not
# failed: deleting is the user's call. The frozen 36-sweep pools (their seed
# holdout and rq08's per_sample/ included) are not ours to regenerate, rq08's
# git-ignored per_item_store/ is data the store sbatch builds, not an artifact,
# and the rq00 viewer grids are only redrawn with --curves.
# Pool folders no generator writes any more, whatever FORCE says: the pools
# collapsed to four on 2026-10-05 (analysis/RULES.md, Definitions) and their
# outputs moved with the pool (old -> new). Listed per folder and kept out of the
# per-file list below so they do not bury it; the removal command is offered only
# once every file has its twin under the new pool (a step that has not rewritten
# its tables there yet, e.g. bench_bpb_da without its store, keeps the old copy).
RETIRED_POOLS="predictivity_all:predictivity_seeds predictivity_schemes:predictivity"
RETIRED_RE=$(printf '%s\n' $RETIRED_POOLS | cut -d: -f1 | paste -sd'|')
for r in $RETIRED_POOLS; do
  for d in src/signal-and-noise/analysis/rq*/pretraining/"${r%%:*}"; do
    [ -d "$d" ] || continue
    new="$(dirname "$d")/${r##*:}"
    left=$(cd "$d" && find . -type f | while IFS= read -r f; do [ -e "../${r##*:}/$f" ] || echo "${f#./}"; done)
    nl=$(printf '%s' "$left" | grep -c . || true)
    if [ "$nl" -eq 0 ]; then
      echo "  ORPHAN $d/ ($(find "$d" -type f | wc -l) files; pool retired 2026-10-05, now ${r##*:}) — remove with: git rm -r $d"
    else
      echo "  ORPHAN $d/ ($(find "$d" -type f | wc -l) files; pool retired 2026-10-05, now ${r##*:}) — keep: $nl have no twin under $new/ yet, e.g. $(printf '%s\n' "$left" | head -1)"
    fi
  done
done
if [ "${FORCE:-0}" = 1 ]; then
  # bench_bpb.csv keeps its mtime when its content did not change (the driver's fresh() reads it), so it is no orphan;
  # rq09's length_features.csv and sample_items.json come from a one-off network pull (length_features.py), no driver step
  ORPHANS=$(find src/signal-and-noise/analysis/rq*/ documents/paper/figures documents/paper/figures_svg documents/paper/figures_pdf -type f \
      \( -name '*.png' -o -name '*.csv' -o -name '*.svg' -o -name '*.pdf' -o -name '*.json' \) ! -newer "$STARTED" \
    | grep -vE '/(all|custom_swissai_hf|external|seeds_[0-9_]+(__vs__seeds_[0-9_]+)?|per_sample|per_item_store)/' \
    | grep -vE "/($RETIRED_RE)/" \
    | grep -vE 'rq08_subset_selection/bench_bpb\.csv$|rq09_benchmark_design/(length_features\.csv|sample_items\.json)$' \
    | { [ "$CURVES" = 1 ] && cat || grep -vE '/(score_curves|per_benchmark|per_language)/'; } | sort)
  n=$(printf '%s' "$ORPHANS" | grep -c . || true)
  echo "orphans: $n artifacts no generator wrote in this refresh"
  [ "$n" -eq 0 ] || printf '%s\n' "$ORPHANS" | sed 's/^/  ORPHAN /' | head -60
  [ "$n" -gt 60 ] && echo "  ... and $((n - 60)) more"
fi
[ "$REPORT" = 1 ] && { $PY - "$LADDER" <<'EOF' || FAILED+=("figure check"); }
import re, pathlib, sys
root = pathlib.Path("documents")
pub = root / "public"
report_mtime = pathlib.Path(sys.argv[1]).stat().st_mtime

slides = (root / "slides.md").read_text()
html = (root / "research-questions.html").read_text()
md = (root / "report" / "snr_predictivity_report.md").read_text()
# The paper deck too: its /paper and /extra refs resolve through the symlinks in
# public/ (paper -> ../paper/figures, extra/* -> the analysis tree), which
# is_file() follows, so a broken link or a missing figure reads as MISSING.
paper_deck = (root / "slides_paper.md").read_text()
refs = ({m.group(1).lstrip("/") for m in re.finditer(r"^image:\s*(\S+)", slides + "\n" + paper_deck, flags=re.M)}
        | {r.lstrip("/") for r in re.findall(r'<img src="(/[^"]+)"', paper_deck)}
        | {p[len("public/"):] for p in re.findall(r'src="(public/[^"]+)"', html)}
        | {m.rsplit("/ladder/", 1)[1] and "ladder/" + m.rsplit("/ladder/", 1)[1]
           for m in re.findall(r"\]\((\.\./public/ladder/[^)]+)\)", md)})

# Drawn on the cluster from the training logs, which this machine cannot read.
CLUSTER = {"ladder/ladder_report_loss.png", "ladder/pretrain_progress_plan.png",
           "ladder/pretrain_progress_simple.png", "ladder/pretrain_progress_detailed.png"}
# Only public/ladder/ holds figures derived from the report. Anything else is a
# static asset (a paper scan, a screenshot) and has no data to go stale against.
derived = {r for r in refs if r.startswith("ladder/")}
miss = sorted(r for r in refs if not (pub / r).is_file())
stale = sorted(r for r in derived - CLUSTER if (pub / r).is_file()
               and (pub / r).stat().st_mtime < report_mtime)
cluster = sorted(r for r in derived & CLUSTER if (pub / r).is_file()
                 and (pub / r).stat().st_mtime < report_mtime)
used = {"/" + r for r in refs}
allp = {f"/ladder/{q.relative_to(pub / 'ladder')}" for q in (pub / "ladder").rglob("*.png")}
print(f"slides: {len(re.split(r'^---$', slides, flags=re.M))} chunks; "
      f"{len(refs)} figures referenced ({len(derived)} derived from the report), "
      f"{len(miss)} missing, {len(stale)} older than the report, "
      f"{len(allp - used)} unreferenced")
for m in miss:
    print("  MISSING", m)
for m in stale:
    print("  STALE  ", m, "- no generator ran for it in this refresh")
for m in cluster:
    print("  CLUSTER", m, "- redraw with ladder_report.py --plot / pretrain_progress.py --plot")
sys.exit(1 if miss or stale else 0)
EOF

if [ "$DECK" = 1 ]; then
  step "slidev build"
  # The grep keeps the output to one line, but it also swallowed the reason the
  # step failed: on a node without npx the only message is "npx: command not
  # found", which matches neither pattern, so the step failed in silence. Say
  # what is missing, and treat "no node here" as a skip rather than a failure —
  # the deck builds where node is installed, and --no-deck silences the notice.
  if ! command -v npx >/dev/null 2>&1; then
    echo "  npx not found on this node — deck not built (install node, or pass --no-deck)"
  else
    ( cd documents && PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1 npx slidev build --out /tmp/slidev-refresh \
        2>&1 | grep -E "✓ built|error|not found|No such file" ) || FAILED+=("slidev build")
  fi
fi

# 7. The numbers the prose quotes.
step "headline numbers"
( cd documents/figures && HF_HUB_OFFLINE=1 $PY facts.py ) || FAILED+=("facts.py")

# 8. The site's interactive views read the tables above as JSON.
step "site data"
run $PY scripts/build_site_data.py

echo
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "############ FAILED ############"
  printf '  %s\n' "${FAILED[@]}"
  exit 1
fi
echo "############ ALL REFRESHED ############"
