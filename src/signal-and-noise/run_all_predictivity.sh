#!/usr/bin/env bash
# Full analysis of the predictivity ladder (90M–1.7B × L ∈ {1..50} × deep/shallow/swiglu/muon
# × seven data builds × seeds) from the published ladder report — the wide CSV that
# `src/pretrain/ladder_report.py --plot --publish --push-hf` writes to the HF
# dataset named in configs/hf_wandb.json (`repo_id_ladder_report`). The loader
# downloads it on first use; point SNR_LADDER_DIR at a directory holding
# ladder_report.csv to use a local copy (the cluster's capstor copy, a fixture).
#
# Idempotent: the per-task DA and SNR tables are computed once per pool and
# reused, until the ladder report is newer than them (FORCE=1 recomputes them).
# CURVES=1 also redraws rq00's ~150 acc-vs-FLOPs grids, which nothing reads
# and which cost ~11 h (2026-10-10); the default leaves the ones on disk. Output layout:
# analysis/<rqNN_name>/pretraining/<pool>/
#
# The passes run IN RESEARCH-QUESTION ORDER, so rq00's tables and figures are
# final minutes into the run and rq01's and rq02's within the first hour,
# instead of at the end. The order is also the dependency order, with two
# exceptions kept next to their inputs and marked below: rq03's effect-vs-noise
# reads rq05's decision table, and rq07 reads rq04's variant ranking.
#
#   rq00  the above-random gate (every later step reads its mask), the curves
#   rq01  scaling predictability on every seed and data build
#   rq02  decision accuracy: the per-pool tables, then every figure that reads them
#   rq03  the 22 SNR variants per pool (read rq02's DA), the seed holdout
#   rq04  surrogates: the variant ranking per pool (reads rq03), then the
#         analysis that reads rq00, rq01, rq02 and rq03 at once
#   rq05  design decisions on every seed and data build; then rq03's effect-vs-noise
#   rq06  language transfer (reads rq05)
#   rq15  the ATLAS comparison (reads rq02's token shares)
#   rq07  DataDecide agreement (reads rq03 and rq04)
#         English only: the L1 cells against the multilingual ones (reads the gate and the
#         external frameworks comparison's AllenAI table)
#   rq08  subset selection; rq09 benchmark design (reads rq03 code)
#         the above-chance items (reads the per-item store and the gate's mask)
#   then the report figures and the rules check over every table on disk.
#
# PARALLEL=1 runs the same steps as serial chains side by side (`lane` below),
# at most MAXJOBS (5) at once, each step logged whole under
# $LOG_DIR/<date>/<lane>/ (logs/regen-parallel on iopsstor). The bBPB twins'
# table is the exception: it is built synchronously before any lane is queued,
# since the cache checks (`fresh`) run at queue time. Serial mode, the
# default, ignores the lanes and runs every step in the order written.
#
# Themes: A predictivity of the evaluation (rq00-rq02), B cheap measurements
# (rq03-rq04), C generalisation (rq05-rq07), D benchmark improvement (rq08-rq09),
# then rq10, the one question past the reference (the 3B rung).
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
# Fixed PDF creation date: an unchanged figure re-renders to the same bytes,
# so git sees no diff (PNGs are already deterministic).
export SOURCE_DATE_EPOCH=0
# Steps that exited non-zero. Without this every stage failed silently and
# the script still printed ALL DONE, so a README could keep stale numbers.
FAILED=()
# The four pools (analysis/RULES.md, Definitions): `predictivity` is the grid
# seed, every design — the headline pool and the gate's. `predictivity_seeds`
# is every seed, which feeds the seed-noise estimates (rq03, rq05) and the reads
# that take every run (rq01, rq06); the two holdout pools are the replicate seeds
# and seed 1904 on exactly their cells.
POOLS=(predictivity_seeds predictivity_seeds_train predictivity_seeds_test predictivity)
# The pools whose per-pool analysis and docs are written (the canonical one
# last, so it sees the holdout).
DOC_POOLS=(predictivity_seeds predictivity)

# Per-step wall time, so the next person can see where the hours go instead
# of inferring it from output timestamps.
run() { if [ "$PARALLEL" = 1 ] && [ -z "${IN_LANE:-}" ]; then printf '%q ' "$@" >> "$RUN_DIR/$LANE/steps"; echo >> "$RUN_DIR/$LANE/steps"; return 0; fi
       local t0=$SECONDS; echo; echo ">>> $*"; "$@" 2>&1 | tee "${STEP_LOG:-/dev/null}" | grep -vE "RuntimeWarning|scores_shifted|scores = \(scores|depths|rel_noise|ckpt-DA: only one ckpt|Tasks:|families:|languages:|Per-benchmark grids|Per-language grids|projection |rms_deviation |range  |iqr  |tukey " | tail -18
       [ "${PIPESTATUS[0]}" -eq 0 ] || FAILED+=("$*")
       printf '    [%dm %02ds] %s\n' $(( (SECONDS - t0) / 60 )) $(( (SECONDS - t0) % 60 )) "${2##*/}"; }
pass() { echo; echo "############################## $* ##############################"; }
stage_of() { $PY -c "import sys,json; print(json.load(open('../../configs/models.json'))['pools'][sys.argv[1]].get('stage','pretraining'))" "$1"; }
# The cached tables have two inputs, the ladder report and the bBPB twins' table
# (bench_bpb.csv, rewritten by the first pass only when its content changes), so
# a cached table older than either was built from data we no longer have.
# Reusing it lets a whole run finish on last night's numbers while every log
# line claims success.
LADDER_CSV=$($PY -c "from snr.download.ladder import ladder_dir; print(ladder_dir() / 'ladder_report.csv')")
# an empty path would make every cached table look fresh ([ ! "" -nt f ] is true)
[ -f "$LADDER_CSV" ] || { echo "no ladder report at '$LADDER_CSV': stopping before any cached table is trusted" >&2; exit 1; }
BENCH_BPB_CSV=analysis/rq08_subset_selection/bench_bpb.csv
# FORCE=1 recomputes the cached tables even when neither input is newer — after
# a change to the kernel, the gate or the loader, which the mtime cannot see.
fresh() { [ "${FORCE:-0}" != 1 ] && [ -f "$1" ] && [ ! "$LADDER_CSV" -nt "$1" ] \
            && { [ ! -f "$BENCH_BPB_CSV" ] || [ ! "$BENCH_BPB_CSV" -nt "$1" ]; }; }
# The acc-vs-FLOPs grids (rq00) are ~150 figures nothing else reads and ~11 h
# of drawing (2026-10-10; the nightly splits them over two jobs with
# run_apertus.py --only); CURVES=1 redraws them. Every table, CSV and README
# block is written either way, so the default is a complete refresh of the
# numbers with a stale set of viewer figures.
CURVES=${CURVES:-0}
GRIDS=(--no-grids); [ "$CURVES" = 1 ] && GRIDS=()

# PARALLEL=1: `lane NAME DEP...` starts a chain; every `run` after it, up to the
# next `lane`, joins that chain (naming a lane again appends to it). A chain
# runs its steps in the order written and starts once every DEP chain has
# finished, at most MAXJOBS chains at a time; SKIP_LANES="a b" counts lanes a
# previous run finished as done (to resume one that was cut off). The DEPs follow the reads each
# step's comment states (a step that only imports another's functions does not
# wait for it); steps that write the same README take a lock on it
# (analysis/autodoc.py rewrite). Serial mode ignores the lanes.
PARALLEL=${PARALLEL:-0}
MAXJOBS=${MAXJOBS:-5}
LOG_DIR=${LOG_DIR:-/iopsstor/scratch/cscs/mariagrandury/logs/regen-parallel}
LANE=; LANES=(); declare -A LANE_DEPS=()
[ "$PARALLEL" = 1 ] && RUN_DIR=$LOG_DIR/$(date +%Y%m%d_%H%M%S) && mkdir -p "$RUN_DIR"
lane() { [ "$PARALLEL" = 1 ] || return 0; LANE=$1; shift
         [ -n "${LANE_DEPS[$LANE]+x}" ] && return 0
         LANES+=("$LANE"); LANE_DEPS[$LANE]="$*"; mkdir -p "$RUN_DIR/$LANE"; : > "$RUN_DIR/$LANE/steps"; }
run_lane() { local l=$1 i=0 line s; IN_LANE=1; FAILED=()
  while IFS= read -r line; do
    i=$((i + 1)); eval "set -- $line"; s=${2##*/}
    STEP_LOG=$RUN_DIR/$l/$(printf %02d $i)_${s%.py}.log run "$@"
  done < "$RUN_DIR/$l/steps"
  printf '%s\n' ${FAILED[@]+"${FAILED[@]}"} > "$RUN_DIR/$l/failed"; touch "$RUN_DIR/$l/done"; }
schedule() { local -A state=(); local l d ok n t0=$SECONDS
  echo "parallel: ${#LANES[@]} lanes, at most $MAXJOBS at once; logs in $RUN_DIR"
  for l in ${SKIP_LANES:-}; do state[$l]=skip; done
  while :; do
    n=0
    for l in "${LANES[@]}"; do
      [ "${state[$l]:-}" = run ] || continue
      if [ -f "$RUN_DIR/$l/done" ]; then state[$l]=done; printf '[%dm] done  %s\n' $(( (SECONDS - t0) / 60 )) "$l"; else n=$((n + 1)); fi
    done
    for l in "${LANES[@]}"; do
      [ -z "${state[$l]:-}" ] && [ "$n" -lt "$MAXJOBS" ] || continue
      ok=1; for d in ${LANE_DEPS[$l]}; do case "${state[$d]:-}" in done|skip) ;; *) ok=0 ;; esac; done
      [ "$ok" = 1 ] || continue
      state[$l]=run; n=$((n + 1)); printf '[%dm] start %s\n' $(( (SECONDS - t0) / 60 )) "$l"
      run_lane "$l" > "$RUN_DIR/$l/lane.log" 2>&1 &
    done
    [ "$n" -eq 0 ] && break
    sleep 10
  done
  for l in "${LANES[@]}"; do
    [ "${state[$l]:-}" = skip ] && continue
    [ "${state[$l]:-}" = done ] || { FAILED+=("lane $l never started (waits for: ${LANE_DEPS[$l]})"); continue; }
    while IFS= read -r d; do [ -n "$d" ] && FAILED+=("$d"); done < "$RUN_DIR/$l/failed"
  done; }

pass "the benchmark BPB twins"
# every loader adds a `bbpb_<task>` row beside a benchmark row the table has a
# value for (utils.with_bbpb_twins), so it is (re)written before anything loads;
# without the cluster-only per-item store it writes nothing and the committed table stays.
# It runs here, synchronously, in both modes (IN_LANE=1 makes `run` execute
# instead of queueing): with PARALLEL=1 the `fresh` checks below are evaluated
# while the lanes are queued, so they must already see the new bench_bpb.csv.
IN_LANE=1 run $PY analysis/rq08_subset_selection/build_per_item_store.py --bench-bpb

pass "rq00 — the above-random gate and the curves"
# The gate first: every later step reads its mask, and the rq00 panels read
# it too, so they follow it here rather than at the end of the run.
lane gate
run $PY analysis/rq00_gate_and_curves/above_random.py --only predictivity
lane rq00 gate
run $PY analysis/rq00_gate_and_curves/run_apertus.py --pool predictivity ${GRIDS[@]+"${GRIDS[@]}"}
run $PY analysis/rq00_gate_and_curves/curves.py --pool predictivity_seeds
run $PY analysis/rq00_gate_and_curves/panels.py --pool predictivity
# the reformulated twins (rf_*) against the letter originals, through the rq00 gate
run $PY analysis/rq00_task_reformulation/compare.py
# ... and the probe families' twins (README block `rf-compare-probe`; probe.sh's FAMILIES)
run $PY analysis/rq00_task_reformulation/compare.py --tag probe --families mmlu,commonsense_qa,cultural_bench_easy,bbh_mcq,acp_bench_mcq
# which probe candidates survive the gate, per language: read off the committed mask (README block `probe-survivors`)
run $PY analysis/rq00_task_reformulation/probe_survivors.py
# the ladder's gate floor against the public models' (all/external mask): size floor or benchmark floor
run $PY analysis/rq00_gate_and_curves/above_random_external.py --pool predictivity

pass "rq01 — scaling predictability"
lane rq01 gate
# The ladder-frame reads take every seed and data build (`predictivity_seeds`).
run $PY analysis/rq01_scaling_predictability/analyze.py --pool predictivity_seeds
run $PY analysis/rq01_scaling_predictability/panels.py --pool predictivity_seeds
run $PY analysis/rq01_scaling_predictability/regimes.py --pool predictivity_seeds
# the same table with what the gate and the fit minimum removed put back, per family
run $PY analysis/rq01_scaling_predictability/regimes_survivorship.py --pool predictivity_seeds
run $PY analysis/rq01_scaling_predictability/scaling_law_error.py --pool predictivity_seeds
# a language's evaluation against the tokens of that language the proxy saw (BPB DA-goal; the gate per benchmark)
run $PY analysis/rq01_scaling_predictability/tokens_seen.py --pool predictivity_seeds
# both read tokens_seen's tables: what leaving out the cells below a benchmark's token threshold does to its
# aggregate (SE, DA-size), and whether the tasks that pass at very few tokens and fail later are a constant answer,
# the longest option or a related language (reads the harness samples of the deep scheme-A ladder)
run $PY analysis/rq00_chance_vs_train_tokens/token_exclusion.py --pool predictivity
run $PY analysis/rq00_gate_and_curves/early_passes.py --pool predictivity

pass "rq02 — decision accuracy"
lane da gate
# The per-pool DA tables (the truth every later RQ reads), cached until the
# report is newer than them.
for t in "${POOLS[@]}"; do
  st=$(stage_of "$t")
  if fresh "analysis/rq02_decision_accuracy/$st/$t/da_all_per_task_both_axes.csv"; then
    echo "  (DA cached: analysis/rq02_decision_accuracy/$st/$t/da_all_per_task_both_axes.csv)"
  else
    run $PY analysis/rq02_decision_accuracy/compute_da.py --pool "$t"
  fi
done
# DA of the benchmark BPB (bBPB) against accuracy on the grid pool; reads the
# per-item store, so off the cluster it writes nothing (README block `bench-bpb`).
# Unreadable parts are skipped; pool models the store lacks are printed.
lane rq02 da rq00 rq01
run $PY analysis/rq02_decision_accuracy/bench_bpb_da.py --pool predictivity
# The majority-class chance sensitivity (rq00 README section 1c): the gate rerun with max(uniform, majority)
# into rq00_gate_and_curves/majority_chance/ (never the canonical tables), and the rq00 / rq01 / rq02 headline
# numbers under it; reads bench_bpb_da's per-task table and tasks.json's `majority` (written by --derive).
run $PY analysis/rq00_gate_and_curves/majority_chance.py
for t in "${DOC_POOLS[@]}"; do
  run $PY analysis/rq02_decision_accuracy/da_per_benchmark.py --pool "$t"
  run $PY analysis/rq02_decision_accuracy/early_small.py --pool "$t"
done
# which (benchmark, language) cells rank reliably at all: the population every
# `above_*` figure below averages over. Reads rq02's da_all_per_task_both_axes.csv, so it comes
# after compute_da and BEFORE everything that filters on it — by_L and
# scale_convergence both skip their filtered variants when it has not run yet,
# which silently costs the paper's rq2 figures.
run $PY analysis/rq02_decision_accuracy/reliable_tasks.py --pool predictivity
# two rq00 figures that READ rq01's regimes and the two rq02 tables above, so they run
# here and not in the rq00 block, where they drew the previous refresh's tables
# (CLAUDE.md bug #16): the gate on one task, run by run, with its rq02 cells;
run $PY analysis/rq00_gate_and_curves/above_random_example.py --pool predictivity --task include_v2_og_hungarian_hungary
# the twins' effect on the gate (McNemar) and on every headline reading with / without them
run $PY analysis/rq00_task_reformulation/reformulations_gate.py --pool predictivity
# per language count: pairs of design variants sharing the L (the grid seed of predictivity_seeds); rq04's panels read it
run $PY analysis/rq02_decision_accuracy/by_L.py --pool predictivity
# per design axis: the mono-axis pairs split by the one axis they move, one panel per axis (DA-ckpt and DA-goal)
run $PY analysis/rq02_decision_accuracy/by_L.py --pool predictivity --by transformation
# cross-task predictability: every parent task as the proxy for every other one (DA-size and DA-ckpt level maps)
run $PY analysis/rq02_decision_accuracy/cross_task.py --pool predictivity
# scale convergence: how small a FULLY TRAINED model still decides like the
# reference, by language count and by design axis (+ their above_80 variants);
# `--by transformation` also writes the one-panel-per-axis twin (`_transformation_panels`)
run $PY analysis/rq02_decision_accuracy/scale_convergence.py --pool predictivity
# the paper's RQ2 figure: composes the three panels from the CSVs above, so it
# runs LAST of the rq02 block — it derives nothing of its own
run $PY analysis/rq02_decision_accuracy/paper_rq2.py --pool predictivity
# the mono-axis twins (`_mono_axis`): the same three definitions over the pairs
# that move ONE design axis, which is what upstream's "every pair" is by
# construction. Same folder, so the two readings compare without opening two.
run $PY analysis/rq02_decision_accuracy/by_L.py --pool predictivity --axes mono-axis
run $PY analysis/rq02_decision_accuracy/scale_convergence.py --pool predictivity --axes mono-axis
run $PY analysis/rq02_decision_accuracy/paper_rq2.py --pool predictivity --axes mono-axis
# rq02 extensions (plan/decision_accuracy.md): the per-L lines on the L8
# languages only and on the tasks every regime shares, one panel per L8
# language with a tokens-of-that-language axis, the DA ↔ Kendall τ identity and
# the tie-convention flip rates, and the seed-replicate uncertainty. All read
# da_all_reliable_tasks_both_axes.csv, so they come after reliable_tasks.py.
run $PY analysis/rq02_decision_accuracy/scale_convergence.py --pool predictivity --by L --langs L8
run $PY analysis/rq02_decision_accuracy/scale_convergence.py --pool predictivity --by L --langs L8 --common-tasks
run $PY analysis/rq02_decision_accuracy/by_language.py --pool predictivity
run $PY analysis/rq02_decision_accuracy/agreement.py --pool predictivity
# the toy explainer of the three DA kinds, the pair sets and the value lattice (README block); it quotes
# agreement.py's tie share and by_L's per-axis pair counts, so it follows both
run $PY analysis/rq02_decision_accuracy/da_explainer.py --pool predictivity
# rq01's scaling statistics against rq02's ranking statistics, per task
run $PY analysis/rq02_decision_accuracy/scaling_vs_ranking.py --pool predictivity
# DA one rung above the ladder: the public model lines at 1B-1.7B against their 12-14B siblings (external gate)
run $PY analysis/rq02_decision_accuracy/public_ladders.py --pool predictivity
run $PY analysis/rq02_decision_accuracy/seed_uncertainty.py --pool predictivity
# do the high-resource languages rank more reliably: one pooled line per language tier, and per language against its share
run $PY analysis/rq02_decision_accuracy/language_tier.py --pool predictivity
# the three definitions on multi-axis against mono-axis pairs, same cells (exploratory)
run $PY analysis/rq02_decision_accuracy/pair_axes.py --pool predictivity
# the reliable tasks chosen out of sample (rq2 and the scale-convergence twin), and the rq02 paper
# figures on one task set per line (rule 13); both rebuild the score cube, so they need no table above
run $PY analysis/rq02_decision_accuracy/crossfit_reliable.py --pool predictivity
run $PY analysis/rq02_decision_accuracy/fixed_tasks.py --pool predictivity
# DA-size against its own no-signal null (proxy scores shuffled per cell), and on the pairs whose 1.7B
# gap exceeds seed noise (the seed sd is rq05's, read from predictivity_seeds as a function)
run $PY analysis/rq02_permutation_null/permutation_null.py --pool predictivity
run $PY analysis/rq02_decisive_pairs/decisive_pairs.py --pool predictivity

pass "rq03 — noise and the SNR variants"
# The 22 SNR variants per pool (they read rq02's DA), cached like the DA tables.
lane da
for t in "${POOLS[@]}"; do
  st=$(stage_of "$t")
  if fresh "analysis/rq03_noise_and_snr/$st/$t/snr_variants_per_task.csv"; then
    echo "  (SNR cached: analysis/rq03_noise_and_snr/$st/$t/snr_variants_per_task.csv)"
  else
    run $PY analysis/rq03_noise_and_snr/run_apertus_snr_variants.py --pool "$t"
  fi
done
# seed holdout — needs the train/test pool CSVs above
run $PY analysis/rq03_noise_and_snr/compare_seed_splits.py \
    --train-pool predictivity_seeds_train --test-pool predictivity_seeds_test
# which proxy-vs-1.7B sign flips clear the proxy's seed sd, per design axis (rq02's score cube, the gate
# and rq05's seed sd from predictivity_seeds, all read as functions: no table above it)
run $PY analysis/rq03_noise_and_snr/flip_attribution.py --pool predictivity
# effect_vs_noise reads rq05's decision table and rq03's panels read effect_vs_noise:
# both run in the rq05 block below.

pass "rq04 — surrogates"
lane rq04snr da
for t in "${DOC_POOLS[@]}"; do
  run $PY analysis/rq04_surrogates/analyze_snr_variants.py --pool "$t"
  run $PY analysis/rq04_surrogates/snr_definition_postprocess.py --pool "$t"
done
# surrogates read the headline pool's rq03 table, rq00's scores, rq01's fits and rq02's by_L
lane rq04 rq04snr rq02 rq00 rq01
run $PY analysis/rq04_surrogates/analyze.py --pool predictivity
# the same on the mono-axis pairs (rq02's DA columns, written to mono_axis/): the paper's app_rq04_surrogates_mono_axis
run $PY analysis/rq04_surrogates/analyze.py --pool predictivity --axes mono-axis
run $PY analysis/rq04_surrogates/panels.py --pool predictivity
# FineTasks' four selection criteria on the ladder, judged by DA-size, plus every surrogate against DA-size
run $PY analysis/rq04_surrogates/finetasks_criteria.py --pool predictivity
# the surrogate catalogue (literature.md) and the truths (rq02's DA, tau, rho), then the validated search
run $PY analysis/rq04_surrogates/catalogue.py --pool predictivity
run $PY analysis/rq04_surrogates/search.py --pool predictivity

pass "rq05 — design decisions"
# rq05 needs the four interventions and its early-decision read follows from
# its decision table; rq06 reads its table for the never-trained languages.
lane rq05 gate
run $PY analysis/rq05_design_decisions/analyze.py --pool predictivity_seeds
run $PY analysis/rq05_design_decisions/early_decision.py --pool predictivity_seeds
run $PY analysis/rq05_design_decisions/panels.py --pool predictivity_seeds
run $PY analysis/rq05_design_decisions/transformations.py --pool predictivity_seeds
# rq03's effect-vs-noise reads rq05's interventions and the seed replicates;
# rq03's panels draw the effect-over-seed grids from it, so they come right after
lane rq03 rq05 da
run $PY analysis/rq03_noise_and_snr/effect_vs_noise.py --pool predictivity_seeds
run $PY analysis/rq03_noise_and_snr/panels.py --pool predictivity

pass "rq06 — language transfer"
lane rq06 rq05 rq02
run $PY analysis/rq06_language_transfer/analyze.py --pool predictivity_seeds
run $PY analysis/rq06_language_transfer/panels.py --pool predictivity_seeds
# the minimal language panel: one language / English / the panel macro at the proxy against the 1.7B macro ranking
run $PY analysis/rq06_language_transfer/language_panel.py --pool predictivity
# the cross-task ranking transfer (proxy task y at 90M-1B against target task x at 1.7B; reads rq02's reliable tasks)
run $PY analysis/rq06_language_transfer/cross_task_transfer.py --pool predictivity
# above chance on untrained languages by language family (reads the gate's run-level verdicts)
run $PY analysis/rq06_language_transfer/family_transfer.py --pool predictivity

pass "rq15 — the ATLAS comparison"
# per-language BPB against ATLAS's multilingual scaling findings (curse, Eq. 7, exponents, transfer);
# reads the finals and rq02's scheme-A L50 token shares (language_tier.py); rule 2 exception for A4,
# the 3B rung as a flagged second version (rule 10); ~30-50 min on a laptop, most of it Eq. 7 on six populations
lane rq15 rq02
run $PY analysis/rq15_atlas_comparison/atlas.py --pool predictivity_seeds

pass "rq06 review3 — which languages help or hurt which (score effects of the language mix)"
# reads the finals WITH untrained languages (rule 2 exception for the partner-swap targets), the gate mask and
# rq15's reconstructed token shares (own-share adjustment), so it follows rq15
lane rq06r3 rq15 gate
LT_FINALS=${REVIEW_DIR:-${TMPDIR:-/tmp}/snr-review}/finals_seeds_untrained.pkl; mkdir -p "$(dirname "$LT_FINALS")"
fresh "$LT_FINALS" || run $PY -c "import sys; from analysis.utils import finals, ladder_frame; finals(ladder_frame('predictivity_seeds', untrained=True)).to_pickle(sys.argv[1])" "$LT_FINALS"
run $PY analysis/rq06_language_transfer/review3_language_effects.py --finals "$LT_FINALS"

pass "rq07 — external frameworks"
# rq07 needs the AllenAI-side SNR table (built from the DataDecide
# `datadecide_intermediate` split on HF, on our noise window, noise and metric:
# rebuild it after a change to any of the three; a git-lfs pointer here means
# `git lfs pull` first) and rq04's variant ranking per pool.
lane rq07 rq04snr da
ALLENAI_CSV=analysis/rq07_external_frameworks/allenai_snr_variants_per_task.csv
if [ ! -f "$ALLENAI_CSV" ]; then
  run $PY analysis/rq07_external_frameworks/build_allenai_variants.py
fi
for t in "${DOC_POOLS[@]}"; do
  if grep -q "^version https://git-lfs" "$ALLENAI_CSV" 2>/dev/null; then
    echo "  (rq07 skipped: $ALLENAI_CSV is a git-lfs pointer — run git lfs pull)"
  else
    run $PY analysis/rq07_external_frameworks/analyze.py --pool "$t"
  fi
done

pass "English only — the monolingual-English cells against the multilingual ones"
# reads the gate's mask, the decision-accuracy and noise-and-SNR computations
# (as functions), the replicate seeds and the AllenAI table of the external
# frameworks comparison above; `predictivity` holds every L1 family (deep,
# shallow, DCLM without edu, FineWeb), so this run writes the README too
lane rq13 rq00 rq01 rq02 rq03 rq07
run $PY analysis/rq13_english_only/english_only.py --pool predictivity
# the K = 1 cells of each English corpus under rq01's scaling-regime fits (reads rq01's scaling_regimes.csv)
run $PY analysis/rq13_english_only/english_regimes.py --pool predictivity
# SNR -> DA-size on the AllenAI benchmarks: DataDecide, the K = 1 cells and the multilingual groups (reads the tables above and rq07's)
run $PY analysis/rq13_english_only/allenai_snr.py

pass "rq08 — subset selection"
lane rq08 gate
run $PY analysis/rq08_subset_selection/smooth_subtasks.py --pool predictivity
run $PY analysis/rq08_subset_selection/panels.py --pool predictivity
# per-item view: reads the per-item store; the store is built by the sbatch
# (analysis/rq08_subset_selection/build_per_item_store.sbatch), not here
run $PY analysis/rq08_subset_selection/per_item_ladder.py --pool predictivity
# the items the 1.7B runs solve, chosen on half the designs, DA and SNR read on the rest (store finals; nothing without it)
run $PY analysis/rq08_subset_selection/reference_solved.py --pool predictivity

pass "the above-chance items"
# per benchmark-language task, only the items the 1.7B runs answer above chance, chosen in sample on purpose:
# how much DA-size, SNR, the gate and the scaling fit rise, under the gate first and under the items first.
# Reads the per-item store and the gate's mask (nothing without the store); DA-ckpt and the checkpoint SNR
# are computed where the store holds checkpoints and skipped (said so) on a finals-only store
lane rq12 rq01 rq02 da rq08
run $PY analysis/rq12_above_chance_items/above_chance_items.py --pool predictivity --store-pool predictivity
# rq14: the items chosen from the proxies alone (discrimination at 600M-1B on half the families), DA-size
# read on the other half against the full-task 1.7B ranking (nothing without the store)
run $PY analysis/rq14_proxy_item_selection/proxy_item_selection.py --pool predictivity --store-pool predictivity

pass "rq09 — benchmark design"
lane rq09 rq04snr da
for t in "${DOC_POOLS[@]}"; do
  run $PY analysis/rq09_benchmark_design/analyze.py --pool "$t"
done
run $PY analysis/rq09_benchmark_design/panels.py --pool predictivity
# the same characteristics against rq02's per-task DA-size (reads rq09's per_family_snr.csv and rq02's reliable tasks);
# also the item-count and skill axes (item_count_da_all_mono_axis, with rq01's scaling_regimes.csv R²) and the
# original-vs-later-added robustness table (wave_robustness_da_size_mono_axis), both copied into the paper
lane rq09da rq09 rq02 rq01
run $PY analysis/rq09_benchmark_design/design_da.py --pool predictivity

pass "rq10 — size generalisation (the 3B rung as the reference)"
# the one reader of above_reference=True: every family with a 3B final, read from
# every smaller rung; writes header-only tables and a placeholder figure until the
# 3B evaluations are in the report, so the block fills in by itself
lane rq10 gate da rq02
run $PY analysis/rq10_size_generalisation/above_reference.py --pool predictivity
# today's preview: the same four families read to 1.7B (the comparison line of panel (a))
run $PY analysis/rq10_size_generalisation/above_reference.py --pool predictivity --reference 1.7B --design 3B
# the prior question to the ranking one: which benchmarks the 3B rung lifts above
# chance that the reference cannot resolve at all (both gate columns on the 3B families)
run $PY analysis/rq10_size_generalisation/gate_crossover.py --pool predictivity
# is the framework consistent across the two references: DA-size to 3B vs to 1.7B on the same
# decisions (jackknife bands), the DA and SNR rankings of benchmarks under each, the SNR at both
# rungs; then the rq10 paper figure, which reads gate_crossover_by_benchmark.csv (so after it)
run $PY analysis/rq10_size_generalisation/reference_consistency.py --pool predictivity
# two other references: the 1B rung at each of its three seeds, and the one 3B family at K = 30
run $PY analysis/rq10_size_generalisation/reference_choice.py --pool predictivity

pass "ARR review — the analyses behind the rebuttal (outputs in <rq>/pretraining/predictivity/review/)"
# They read one pickle of the finals of predictivity_seeds with the 3B rung (above_reference=True: rq10's rule-10
# exemption; every script but scale_trend drops 3B itself), built once here; the decision-accuracy, noise and
# surrogate tables of rq02-rq04, rq07 and rq13 are read as functions or files, so the lane waits for them.
# review_cost reads review_regret's helpers and must follow it; english_share and external_scale read the
# 36-sweep and reference_hf parquets; reformulation_consistency reads the per-item store (nothing without it).
lane review gate rq00 rq01 da rq02 rq03 rq04 rq07 rq10 rq13
REVIEW_DIR=${REVIEW_DIR:-${TMPDIR:-/tmp}/snr-review}; mkdir -p "$REVIEW_DIR/coverage"
REVIEW_FINALS=$REVIEW_DIR/finals_seeds_aboveref.pkl
fresh "$REVIEW_FINALS" || run $PY -c "import sys; from analysis.utils import finals, ladder_frame; finals(ladder_frame('predictivity_seeds', above_reference=True)).to_pickle(sys.argv[1])" "$REVIEW_FINALS"
run $PY analysis/rq02_decision_accuracy/review_regret.py --finals "$REVIEW_FINALS"
run $PY analysis/rq02_decision_accuracy/review_cost.py --finals "$REVIEW_FINALS"
run $PY analysis/rq02_decision_accuracy/review_coverage.py --finals "$REVIEW_FINALS" --cache "$REVIEW_DIR/coverage"
# the App. G coverage split (<=6 vs >=13 benchmarks, the four L50 pairs) and the scheme-B tiers (ledger L28), same cache
run $PY analysis/rq02_decision_accuracy/review_coverage_split.py --finals "$REVIEW_FINALS" --cache "$REVIEW_DIR/coverage"
# what filtering frac > 0.99 inside utils.finals would move in the paper's DA-size table (ledger I3)
run $PY analysis/rq02_decision_accuracy/review_finals_effect.py --finals "$REVIEW_FINALS"
run $PY analysis/rq02_decisive_pairs/review_reference_noise.py --finals "$REVIEW_FINALS"
# the same question with the 1.7B noise read from its items (k-fold); reads the per-item store (nothing without it)
run $PY analysis/rq02_decisive_pairs/review_reference_kfold.py --finals "$REVIEW_FINALS"
run $PY analysis/rq04_surrogates/review_english_surrogates.py --finals "$REVIEW_FINALS"
# the same English control on the commonly used benchmarks (ARC, HellaSwag, OpenBookQA, MMLU, ...)
run $PY analysis/rq04_surrogates/review_english_surrogates_common.py --finals "$REVIEW_FINALS"
# within- and cross-benchmark agreement (one benchmark's languages, X at a proxy -> Y at 1.7B); reads rq09's FAMILY_META
run $PY analysis/rq09_benchmark_design/review3_benchmark_agreement.py --finals "$REVIEW_FINALS"
run $PY analysis/rq10_size_generalisation/review_scale_trend.py --finals "$REVIEW_FINALS"
# App. G's 3B rows: 1.7B vs 3B on identical decisions and at a matched size ratio (ledger L22, L24; reads the
# six 3B families at every checkpoint, built once here from the same report), the gap between configurations by
# size, and the reliable-family selection scored on 3B and on public models (L20, L23, L25, L26)
REVIEW_FRAME=$REVIEW_DIR/frame_3b_families.pkl
fresh "$REVIEW_FRAME" || run $PY -c "import sys; from analysis.utils import GRID_SEED, ladder_frame; f = ladder_frame('predictivity_seeds', above_reference=True); f[(f['seed'] == GRID_SEED) & f['family'].isin(f.loc[f['size'] == '3B', 'family'])].to_pickle(sys.argv[1])" "$REVIEW_FRAME"
run $PY analysis/rq10_size_generalisation/review_full_grid.py --finals "$REVIEW_FINALS" --frame "$REVIEW_FRAME"
run $PY analysis/rq10_size_generalisation/review_gap_scale.py --finals "$REVIEW_FINALS"
run $PY analysis/rq10_size_generalisation/review_reliable_families.py --finals "$REVIEW_FINALS"
# the gate and DA-ckpt / DA-goal / DA-size on the six 3B families at the ten tenths; which families stay reliable
# against 1.7B, against 3B and on public models (reads the reference_hf parquet)
run $PY analysis/rq10_size_generalisation/review_scale_definitions.py --finals "$REVIEW_FINALS" --frame "$REVIEW_FRAME"
run $PY analysis/rq10_size_generalisation/review_family_reliability.py --finals "$REVIEW_FINALS"
run $PY analysis/rq10_size_generalisation/review_external_scale.py
# the public base models beyond the ladder: honest nulls, size tiers, late checkpoints, the size gap (reference_hf parquet)
run $PY analysis/rq10_size_generalisation/review_external_complement.py
run $PY analysis/rq13_english_only/review_english_reading.py
# the 36-model English-share replication: seeds 28/1797 (vLLM only), then all three seeds (the headline)
run $PY analysis/rq02_decision_accuracy/review_english_share.py
run $PY analysis/rq02_decision_accuracy/review_english_share.py --seeds 28 1797 1904
# the same sweep against the ladder's findings (DA trend, gate, per-family DA); reads rq02's per-task DA and the gate mask
run $PY analysis/rq02_decision_accuracy/review_english_share_replication.py
run $PY analysis/rq00_task_reformulation/review_reformulation_consistency.py
# the camera-ready intervals of the paper's measurability, agreement and anticipation sentences, from the tables
# on disk (rq00 token shares, rq01 fit medians, rq02 DA-ckpt/DA-goal lines, rq03 600M SNR and noise medians)
run $PY analysis/rq00_chance_vs_train_tokens/review_token_share.py
run $PY analysis/rq01_scaling_predictability/review_fit_ci.py
run $PY analysis/rq02_decision_accuracy/review_early_small_ci.py
run $PY analysis/rq03_noise_and_snr/review_bpb_600m.py
# The ARR response's tables (auto_*.py, outputs in <rq>/pretraining/predictivity/arr/, rq04's in auto/) and the
# rebuttal's second pass (review2_*.py, outputs in review2/). They read whole ladder frames, each loaded once here;
# review2_common reads finals_<pool>.pkl from $REVIEW_CACHE, where REVIEW_FINALS is its finals_seeds_aboveref.pkl.
export REVIEW_CACHE=$REVIEW_DIR
FRAME_PRED=$REVIEW_DIR/frame_predictivity.pkl; FRAME_SEEDS=$REVIEW_DIR/frame_predictivity_seeds.pkl
FRAME_ABOVEREF=$REVIEW_DIR/frame_seeds_aboveref.pkl
fresh "$FRAME_PRED" || run $PY -c "import sys; from analysis.utils import ladder_frame; ladder_frame('predictivity').to_pickle(sys.argv[1])" "$FRAME_PRED"
fresh "$FRAME_SEEDS" || run $PY -c "import sys; from analysis.utils import ladder_frame; ladder_frame('predictivity_seeds').to_pickle(sys.argv[1])" "$FRAME_SEEDS"
fresh "$FRAME_ABOVEREF" || run $PY -c "import sys; from analysis.utils import ladder_frame; ladder_frame('predictivity_seeds', above_reference=True).to_pickle(sys.argv[1])" "$FRAME_ABOVEREF"
fresh "$REVIEW_DIR/finals_predictivity.pkl" || run $PY -c "import sys, pandas as pd; from analysis.utils import finals; finals(pd.read_pickle(sys.argv[1])).to_pickle(sys.argv[2])" "$FRAME_PRED" "$REVIEW_DIR/finals_predictivity.pkl"
# the task funnel and Table 6 / 7 reconciliation (reads rq00, rq01, rq02 and rq04 tables)
run $PY analysis/rq00_gate_and_curves/auto_accounting.py --out analysis/rq00_gate_and_curves/pretraining/predictivity/arr
# the no-exposure gate, the twins' gate counts, the pilot overlap, DA by format and the accuracy null
run $PY analysis/rq00_task_reformulation/auto_reformulation_validity.py --out analysis/rq00_task_reformulation/pretraining/predictivity/arr
run $PY analysis/rq01_scaling_predictability/auto_fit_null.py --out analysis/rq01_scaling_predictability/pretraining/predictivity/arr --cache "$FRAME_SEEDS"
# its decision rows are cached in the directory, so a stale cache goes when the report is newer (or FORCE=1)
fresh "$REVIEW_DIR/da_size_table/decisions.pkl" || rm -f "$REVIEW_DIR/da_size_table/decisions.pkl"
run $PY analysis/rq02_decision_accuracy/auto_da_size_table.py --cache "$REVIEW_DIR/da_size_table"
# the reference's seed noise; writes into rq02_decision_accuracy's arr/, where the paper's tables read it
run $PY analysis/rq02_decisive_pairs/auto_reference_noise.py --out analysis/rq02_decision_accuracy/pretraining/predictivity/arr --cache "$FRAME_ABOVEREF"
run $PY analysis/rq04_surrogates/auto_surrogates.py --cache "$FRAME_PRED"
run $PY analysis/rq00_task_reformulation/review2_reformulation_check.py
run $PY analysis/rq02_decision_accuracy/review2_regret.py
run $PY analysis/rq02_decisive_pairs/review2_reference_noise.py
# why English-only runs pass LLM-RF Belebele (review3/), in this order: the first two read review2's no-exposure
# floor, explain_floor also the per-item store (a 1.7B L50 run, cluster-only: it fails without it), figures all of them.
# score_proxy.py (a local stand-in model, torch, hours) is not run: figures reads its scores on disk.
run $PY analysis/rq00_task_reformulation/review3/overlap.py
run $PY analysis/rq00_task_reformulation/review3/floor_by_script.py
run $PY analysis/rq00_task_reformulation/review3/explain_floor.py
run $PY analysis/rq00_task_reformulation/review3/figures.py

pass "rq11 — the evaluation recipe"
# which benchmark, posed how (original, rf, rfgm) and scored how (accuracy, bBPB), reads the reference
# from the smallest proxy: reads rq02's per-task early-small table, so it runs after rq02 (tau = utils.RELIABLE_DA)
lane rq11 rq02
run $PY analysis/rq11_evaluation_recipe/recipe.py --pool predictivity
# the ARR per-benchmark decision guide (rq02's arr/): reads rq11's per-task table and the review lane's frame
lane guide review rq11
run $PY analysis/rq02_decision_accuracy/auto_decision_guide.py --frame "$FRAME_PRED"

pass "report figures and the rules check"
lane final gate rq00 rq01 da rq02 rq04snr rq04 rq05 rq03 rq06 rq15 rq06r3 rq07 rq13 rq08 rq12 rq09 rq09da rq10 review rq11 guide
run $PY analysis/report_figures/make_figures.py
# every table on disk against analysis/RULES.md (rule 14)
run $PY analysis/check_rules.py --quiet
[ "$PARALLEL" = 1 ] && schedule

if [ ${#FAILED[@]} -gt 0 ]; then
  echo "############################## FAILED ##############################"
  printf "  %s\n" "${FAILED[@]}"
  exit 1
fi
echo "############################## ALL DONE ##############################"
