#!/bin/bash
# SNR runner — the public base models of the ARR rebuttal's tier A1 on the
# CURRENT `auto` group: every benchmark the ladder is evaluated on, letter
# originals beside their cloze (`rf_*`) and LLM-reformulated (`rfgm_*`)
# versions, in every language tasks.json lists except the `multi` aggregates
# (RULES.md: `multi` is not a language). The public models are not
# restricted to a training mixture. Samples are always written per task
# (eval_worker.py), so bBPB can be computed from them afterwards.
#
# The task list is expanded with the watcher's own rule
# (configs.tasks_for_benchmarks over auto_evals_cscs.auto_benchmarks), so it
# stays in step with tasks.json; the rf_/rfgm_ YAMLs come in through
# HARNESS_INCLUDE_PATH, as for the ladder. Per-model idempotency, the queue
# check and the optional splits are hf_base_runner.sh's.
#
# Tensor parallelism per model: TP must divide the KV-head count (CLAUDE.md
# bug #14). Up to 14B, TP=1 runs one model copy per GPU (4 workers per node);
# 27-32B use TP=2 (2 workers); 70B uses TP=4. Large models split their
# tasks across nodes (NUM_SPLITS) so a 12h slot is enough. evaluate.sbatch
# splits the task file into contiguous chunks, so the file is written in a
# hashed order: an alphabetical file puts every rf_/rfgm_ task in the last
# chunks and one split carries 3x the work of the others.
#
# evaluate.sbatch runs with HF_HUB_OFFLINE=1, so download every REPO at its
# REVISION below into the shared cache first (CLAUDE.md, "To pre-warm"):
#   hf download <REPO> --revision <REVISION>
#
# Submit through:
#   bash scripts/launch_evaluations.sh snr-pretraining-full \
#       --script runners/snr_pretraining_hf_auto.sh --time 12:00:00
# (the mode only sets defaults: this runner overrides TASKS.)

unset MODEL_CHECKPOINTS MODEL_ITERATIONS
export APPLY_CHAT_TEMPLATE=${APPLY_CHAT_TEMPLATE:-false}
export LM_EVAL_BACKEND=${LM_EVAL_BACKEND:-vllm}
export HARNESS_INCLUDE_PATH="$PWD/tasks"
# aggregate_splits.sbatch defaults to another tree than evaluate.sbatch:
# pin both to the one evaluate.sbatch writes.
export LOGS_ROOT=${LOGS_ROOT:-/iopsstor/scratch/cscs/mariagrandury/data-mix-small/Megatron-LM/logs/eval_logs}

# The current auto group in every language, one task per line.
export TASKS="$PWD/configs/signal_to_ratio/tasks_auto_all_languages.txt"
python3.11 - "$TASKS" <<'PY' || { echo "ERROR: could not expand the auto group" >&2; return 1 2>/dev/null || exit 1; }
import hashlib, sys
sys.path[:0] = ["scripts", "../pretrain", ".."]
from utils.configs import load_tasks, tasks_for_benchmarks
from auto_evals_cscs import auto_benchmarks
langs = {e.get("language") for e in load_tasks().values()} - {"multi", "??", None}
tasks = tasks_for_benchmarks(auto_benchmarks("auto"), langs)
if not tasks:
    sys.exit("empty task list")
order = sorted(tasks, key=lambda t: hashlib.md5(t.encode()).hexdigest())   # stable, balanced chunks
open(sys.argv[1], "w").write("\n".join(order) + "\n")
print(f"auto group: {len(tasks)} tasks in {len(langs)} languages -> {sys.argv[1]}")
PY

# NAME|REPO|REVISION|TP|NUM_SPLITS
HF_ENTRIES=(
    "gemma-3-1b-pt|google/gemma-3-1b-pt|main|1|1"
    "gemma-3-4b-pt|google/gemma-3-4b-pt|main|1|1"
    "gemma-3-12b-pt|google/gemma-3-12b-pt|main|1|2"
    "gemma-3-27b-pt|google/gemma-3-27b-pt|main|2|4"
    "Qwen3-1.7B-Base|Qwen/Qwen3-1.7B-Base|main|1|1"
    "Qwen3-4B-Base|Qwen/Qwen3-4B-Base|main|1|1"
    "Qwen3-8B-Base|Qwen/Qwen3-8B-Base|main|1|2"
    "Qwen3-14B-Base|Qwen/Qwen3-14B-Base|main|1|2"
    "OLMo-2-0425-1B|allenai/OLMo-2-0425-1B|main|1|1"
    "OLMo-2-1124-7B|allenai/OLMo-2-1124-7B|main|1|2"
    "OLMo-2-1124-13B|allenai/OLMo-2-1124-13B|main|1|2"
    "OLMo-2-0325-32B|allenai/OLMo-2-0325-32B|main|2|4"
    "Olmo-3-1025-7B|allenai/Olmo-3-1025-7B|main|1|2"
    "Olmo-3-1025-7B|allenai/Olmo-3-1025-7B|stage1-step1413814|1|2"
    "Olmo-3-1125-32B|allenai/Olmo-3-1125-32B|main|2|4"
    "Apertus-8B-2509|swiss-ai/Apertus-8B-2509|main|1|2"
    "Apertus-8B-2509|swiss-ai/Apertus-8B-2509|step2627139-tokens15T|1|2"
    "Apertus-70B-2509|swiss-ai/Apertus-70B-2509|main|4|12"
)

for ENTRY in "${HF_ENTRIES[@]}"; do
    IFS="|" read -r NAME REPO BRANCH MODEL_TP SPLITS <<< "$ENTRY"
    export REVISION="$BRANCH" TP="$MODEL_TP" NUM_SPLITS="$SPLITS"
    unset MODEL_CHECKPOINTS
    declare -A MODEL_CHECKPOINTS=(["${NAME}-${BRANCH}"]="$REPO")
    source runners/hf_base_runner.sh "SNR HuggingFace auto group (tier A1)"
done
unset REVISION TP NUM_SPLITS MODEL_CHECKPOINTS
