#!/bin/bash
# launch_bpb.sh — submit score_bpb.sbatch for every cell that still has
# unscored checkpoints. The one command that drives BPB forward.
#
#   bash scripts/launch_bpb.sh --dry-run           # show the plan
#   bash scripts/launch_bpb.sh                     # submit
#   bash scripts/launch_bpb.sh --filter '600M'     # only matching cells
#   bash scripts/launch_bpb.sh --filter '600M-L50' # only matching cells
#
# Idempotent at two layers, so re-running it is always safe:
#   * here — a cell whose converted checkpoints all have bpb.json is skipped,
#     and so is one that already has a job in flight. The latter matters more
#     than it looks: score_bpb.sbatch queues its own singleton successor, so a
#     cell mid-chain has a PENDING job that would otherwise be duplicated on
#     every run of this script.
#   * inside the job — score_bpb.sbatch re-derives the due set and exits
#     without chaining when nothing is left.
set -uo pipefail

STAGING=${STAGING:-/capstor/store/cscs/swissai/infra01/msnr/msnr-hf-models}
OUT_ROOT=${OUT_ROOT:-/iopsstor/scratch/cscs/mariagrandury/data-mix-small/Megatron-LM/logs/eval_logs/mariagrandury-epflnlp/msnr}
SBATCH=${SBATCH:-$(dirname "${BASH_SOURCE[0]}")/score_bpb.sbatch}
ON_GRID=${ON_GRID:-$(dirname "${BASH_SOURCE[0]}")/on_grid_iters.awk}
DRY=0; FILTER='.'

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --filter)  FILTER="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 1 ;;
  esac
done

# squeue's exit status, not its output: a failed squeue prints nothing, which
# would read as "nothing in flight" and duplicate every mid-chain cell.
queued=$(squeue --me -h -o %j 2>/dev/null) || { echo "squeue failed" >&2; exit 1; }
n_sub=0; n_due=0
for cell in $(ls "$STAGING" 2>/dev/null | grep '^lm-' | grep -E "$FILTER"); do
    if grep -qxF "bpb-$cell" <<<"$queued"; then
        echo "in-flight $cell"; continue
    fi
    due=0; conv=0
    # .hf_complete is convert-snr.sh's last write: a half-written snapshot has
    # a config.json but no marker, and must not be scored.
    # A preempted job's off-grid saves are not scored either (on_grid_iters.awk).
    # Filtered HERE as well as inside score_bpb.sbatch: a cell whose only
    # unscored checkpoints are off-grid would otherwise read as due on every run
    # of this script and be handed a job that exits with nothing to do.
    for it in $(find "$STAGING/$cell" -name .hf_complete -printf '%h\n' 2>/dev/null \
                | xargs -r -n1 basename | sed 's/^iter_0*//' \
                | sort -n | awk -f "$ON_GRID"); do
        conv=$((conv + 1))
        [ -s "$OUT_ROOT/$cell-iter$it/bpb/bpb.json" ] || due=$((due + 1))
    done
    # "nothing converted" is not "nothing to do" — reporting it as complete
    # would hide a cell whose conversion never ran.
    (( conv == 0 )) && { echo "NO CKPTS  $cell (conversion has not run)"; continue; }
    (( due == 0 ))  && { echo "complete  $cell ($conv/$conv)"; continue; }
    n_due=$((n_due + due))
    if (( DRY )); then
        echo "would submit $cell ($due due)"
    else
        echo -n "submit    $cell ($due due) -> "
        sbatch --job-name="bpb-$cell" "$SBATCH" "$cell"
    fi
    n_sub=$((n_sub + 1))
done

echo "--- $n_sub cell(s), $n_due checkpoint(s) due$( (( DRY )) && echo ' (dry-run)')"
# bpb jobs are the drainer's best case: resumable per checkpoint, so a debug
# slot is pure gain. --ensure starts one only if none is running, so calling it
# on every launch cannot stack up racing drainers (the reason this used to be a
# printed reminder that nobody ran).
(( DRY )) || bash "$(dirname "${BASH_SOURCE[0]}")/debug_drain.sh" --ensure
