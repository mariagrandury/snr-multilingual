# CLAUDE.md

## Working rules

- **Never `rm -rf`, `mv`, or otherwise delete/relocate files or
  directories without first asking the user for permission.** Even if
  files look orphaned, redundant, or "obviously stale," ask first —
  the user may be intentionally keeping them, or moving them may
  break tracked paths. This applies to all destructive shell
  operations (`rm`, `mv` to a different parent, `git rm`, etc.).

- **Analysis work follows `src/signal-and-noise/analysis/RULES.md`.** Every
  table, figure and README number under `src/signal-and-noise/analysis/`
  obeys those rules (the above-random gate, trained languages only, ten
  checkpoints, one noise window, three pairs per decision, parent tasks only,
  `multi` is not a language, one reference size, sizes 90M–1.7B at each
  rung's own batch, no leakage, the figure conventions, names that say
  which DA and which pairs, nothing generated outside the regeneration and
  every orphan flagged). Read it before touching an `rqNN_*` script; implement
  a new rule in the shared layer (`analysis/utils.py`, the loader), never in
  one script; `python analysis/check_rules.py` must pass before a commit.

- **Reuse existing code aggressively; keep new code simple and
  boilerplate-free.** Before writing a new helper, grep the repo for
  one that already does the job (e.g. `get_slice`,
  `signal_to_noise_ratio`, `decision_acc_fast`, `_is_language_aggregate`,
  the loader helpers in `snr/download/`, the shared CLI patterns in
  `analysis/`). Don't reimplement, don't wrap-for-wrap's-sake, and
  don't add defensive scaffolding ("just in case" config flags,
  pre-validation of arguments that won't be wrong, try/except around
  pure-Python logic). When extending a script, the new diff should
  read like a small addition, not a rewrite. Prefer one direct call
  over a chain of pass-through helpers.

- **Review before every commit.** When asked to commit — or to review
  pending work — run the `review-snr` skill first (`/review-snr`,
  `.claude-shared/skills/review-snr/SKILL.md`), report, then print the
  proposed commit message and wait for approval. Never `git commit` or
  `git push` unprompted. This is enforced, not just asked:
  `.claude-shared/hooks/review-snr-gate.sh` runs as a PreToolUse hook on
  Bash (user settings, `~/.claude/settings.json`) and refuses any
  `git commit` aimed at this repo unless the pending tree matches the
  fingerprint the skill wrote with `--mark` at the end of its last run.
  If it refuses, run the review — do not look for a way around it.
  Everything lives in `.claude-shared/` because `.claude/` is gitignored;
  a fresh clone or machine needs the discovery symlinks once:
  `mkdir -p .claude/skills ~/.claude/skills && ln -sfn ../../.claude-shared/skills/review-snr .claude/skills/review-snr && ln -sfn "$PWD/.claude-shared/skills/review-snr" ~/.claude/skills/review-snr`
  (the user-level link is what makes `/review-snr` work from the parent
  directory sessions are usually started in), plus the hook block in
  `~/.claude/settings.json`.

## Project Overview

This project extends the Signal-and-Noise (SNR) framework (Heineman et al., 2025) from English-only to multilingual settings.

**Research question:** Which (subsets of) benchmarks provide reliable signal at each stage of multilingual model training?

Two sweeps, in this order:

1. **The finished 36-model sweep** (pre-July 2026: 4 sizes × 3 data mixtures ×
   3 seeds, `apertus-*`, W&B project `snr-experiments`, results in the
   `multilingual-snr/multilingual-snr-eval-results` parquet, pools
   `custom_swissai_hf` / `seeds_*`) — done; its tooling evolved in place into
   the predictivity scripts. Its numbers and the ladder's are two periods of
   one project, not one table: the harness, task set and reference size (1B
   against 1.7B) differ, so they are compared as replications of a finding,
   never pooled. `plan/next_analyses.md` says what each period can still add.
2. **The predictivity sweep** (current work): a 7-rung ladder
   90M–3B × 6 language settings × deep/shallow (+ the swiglu activation and the muon optimizer on deep at L 8/15/30) × seven data builds
   (A, AT3, B, ZH, ES, DCLMP, FWEB — the `DATA_SCHEMES` registry in
   `src/pretrain/launch_trainings.py`, the single source of truth for the
   grid; the analysis reads a build as scheme A/B/C × temperature T, never by
   its label — `src/signal-and-noise/analysis/RULES.md`, Definitions), run across CSCS and Azure. Cells are named `lm-*` and log to W&B project
   **`msnr`**. Design: [`plan/small-to-large-predictivity-training-plan.md`](plan/small-to-large-predictivity-training-plan.md).

Read [`src/pretrain/CLAUDE.md`](src/pretrain/CLAUDE.md) and
[`src/evals/CLAUDE.md`](src/evals/CLAUDE.md) before touching either side —
they carry the failure modes, and they are more current than this file.

## Architecture

```
configs/          # tasks.json, models.json, languages.json, hf_wandb.json
documents/        # Slidev presentation (scholarly theme) + project documents
plan/             # the sweep design + compute budget (the planning docs)
scripts/          # refresh_analysis.sh (rebuild everything after new results),
                  # nightly.sh {evals|ladder} (the two nightly passes, below)
                  # + nightly_ladder_setsid.sh, build_site_data.py (the site),
                  # build_configs.py, lint_models_json.py, grant_collaborator.sh,
                  # reservation_drain.sh, preempt_drain.sh (queue drainers)
src/
  evals/          # evaluation harness wrapper (lm_eval integration)
  pretrain/       # the predictivity sweep: launchers, data build, auto-evals
  signal-and-noise/  # Allen AI reference implementation + its analysis
```

Eval results are NOT in the repo: they live on the cluster at
`/iopsstor/scratch/cscs/mariagrandury/data-mix-small/Megatron-LM/logs/eval_logs/`
(and checkpoints under `.../Meg-Runs/msnr/`). The full what-lives-where table
— iopsstor working copies, capstor masters, Azure blob, the HF org policy
(`msnr` = models, `msnr-data` = published data) — is
[`plan/storage-map.md`](plan/storage-map.md).

## Key Concepts

- **Signal**: Relative dispersion of benchmark scores across training data mixtures (how well a benchmark separates models): `(max - min) / mean`
- **Noise**: Two variants:
  - Checkpoint noise: Score variability across late training checkpoints (requires many checkpoints)
  - Benchmark noise: k-fold split variability from a single evaluation run (more practical)
- **SNR**: Signal / Noise — higher means more reliable benchmark
- **Decision Accuracy**: Does the benchmark correctly rank model pairs? Pairwise ranking agreement between small and large models
- **Scaling-Law Error**: Can small model results predict large model performance?

## External Dependencies

- **lm_eval** (lm-evaluation-harness): the swiss-ai fork, installed per eval
  job from a pinned shared checkout at
  `/capstor/store/cscs/swissai/infra01/msnr/msnr-harness/` (prebuilt wheel first) —
  never a per-job GitHub clone; see `src/evals/README.md` for why and how to
  refresh it
- **signal-and-noise** (Allen AI): reference implementation at `src/signal-and-noise/`
- **wandb**: entity `mariagrandury-epflnlp` (constant in `megatron_args.sh`);
  project comes from `configs/hf_wandb.json` — **`msnr`** for the predictivity
  sweep, `snr-experiments` only for the legacy 36-model infra in `src/evals/`

## Configuration

- `configs/tasks.json`: task lists by stage, plus the `auto` benchmark group
  the watchers evaluate
- `configs/models.json`: one entry per cell — generated by
  `src/pretrain/sync_models_json.py`, not hand-edited
- `configs/hf_wandb.json`: HF org + W&B project
- `configs/languages.json`: the FineWeb→ISO code table the task/language
  matching keys off, plus the `groups` the report and deck slice by —
  `trained` is the 50 languages of the L50 mixture and is what every
  per-language figure covers, `main` the older 12-language set
- `configs/multilingual_benchmarks.csv`: one row per multilingual benchmark
  implemented in lm-evaluation-harness or lighteval (languages, framework,
  HF and paper links, items, categories, data source, format, options);
  hand-curated, read by the site's Benchmarks tab
- Each trained model configuration (a **ladder**) lives in
  `src/pretrain/hyperparams/hyperparams_<ladder>.json`: `deep` the baseline,
  `shallow` the depth level, `swiglu` the activation level, `muon` the
  optimizer level.
  `launch_trainings.LADDERS` gives each ladder its levels on the three
  intervention axes — `arch` ∈ {deep, shallow}, `activation` ∈ {xielu,
  swiglu}, `optimizer` ∈ {ademamix, muon} — so `swiglu` is a deep model with
  the swiglu activation, not an architecture, and `muon` a deep model trained
  with Muon (upstream Megatron's, ported into the shared checkout by
  `src/pretrain/patches/`)

## Development

The real entry points are documented in the two sub-READMEs
([`src/pretrain/README.md`](src/pretrain/README.md),
[`src/evals/README.md`](src/evals/README.md)). The short version, all from the
cluster login node with the `snr` conda env:

```bash
pip install -r requirements-ml.txt

# Pretraining: idempotent — re-run to drive the sweep forward
python3.11 src/pretrain/launch_trainings.py cscs --dry-run
python3.11 src/pretrain/pretrain_progress.py --plot     # status + heatmaps
python3.11 src/pretrain/data/data_progress.py           # data-mixture coverage

# Evals: the watcher converts + evaluates due checkpoints and pushes to W&B
python3.11 src/pretrain/auto_evals_cscs.py --dry-run

# Slides
cd documents && npx slidev --open

# After new eval results land. 1. publish the report (login node: needs the
# network for the Hub and the orphan-branch push)
python3.11 src/pretrain/ladder_report.py --plot --publish --push-hf --push-git

# 2a. fetch it into the cache and rebuild every derived artefact, documents
#     included (~2 h; the refresh does the fetch itself)
FORCE=1 bash scripts/refresh_analysis.sh

# 2b. the same in a Slurm job. A compute node has no network: fetch here
#     first, and build the deck afterwards. rq00's grids are NOT redrawn here:
#     they take ~11 h on the 2026-10-10 report (--curves would push the job
#     past the normal partition's 12 h wall); the nightly draws them in two
#     jobs of their own (scripts/nightly.sh, run_apertus.py --only).
git fetch origin data/ladder-report && git archive origin/data/ladder-report \
  | tar -x -C src/signal-and-noise/data/ladder-report
sbatch --account=infra01 --partition=normal --nodes=1 --time=06:00:00 \
  --job-name=snr-analysis \
  --output=/iopsstor/scratch/cscs/mariagrandury/snr-analysis-%j.log \
  --wrap='source ~/miniconda3/etc/profile.d/conda.sh && conda activate snr \
    && cd /iopsstor/scratch/cscs/mariagrandury/Projects/snr-multilingual \
    && FORCE=1 HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 \
       bash scripts/refresh_analysis.sh --no-fetch --no-deck'
cd documents && npx slidev build                # the deck the job skipped

# 2c. only analysis/ — no figures, PDF, compendium or deck. It does NOT fetch,
#     so refresh the cache first as in 2b.
cd src/signal-and-noise && FORCE=1 HF_HUB_OFFLINE=1 bash run_all_predictivity.sh

# 2d. unattended, every night. Arm once; $HOME is shared NFS so this enables
#     the timers on EVERY login node, and nightly.sh's cross-node lock is what
#     keeps that from meaning three concurrent runs.
loginctl enable-linger                      # or they die with your session
systemctl --user enable --now nightly-evals.timer nightly-ladder.timer
systemctl --user list-timers 'nightly-*'    # 00:00 evals, 04:00 ladder
cat /iopsstor/scratch/cscs/$USER/logs/nightly/last-run-{evals,ladder}.txt
```

The current state of the analysis, in prose, is the RQ READMEs under
`src/signal-and-noise/analysis/` (`README.md` there lists the RQs; each
`rqNN_*/README.md` follows the README rules at the end of `analysis/RULES.md`);
to regenerate one figure without the two-hour driver see "Regenerating one
figure" in `src/signal-and-noise/CLAUDE.md`.

`scripts/refresh_analysis.sh` is the only thing to run after new results:
it fetches `ladder_report.csv` from the orphan branch `data/ladder-report`,
re-runs the analysis, the figures, the report PDF, the compendium and the
deck, and fails if a slide points at a figure that no longer exists. Prose it
cannot fix, so its last step (`documents/figures/facts.py`) diffs the headline
numbers against `documents/ladder-facts.json` and prints the ones that moved.

`scripts/nightly.sh {evals|ladder}` automates it. `evals` (00:00) queues the
bpb chain and **restarts** the auto-eval watcher, so the running watcher always
matches the code on disk — a watcher holds its constants from import time, and
on 2026-09-21 one started before a path fix kept writing conversions to the old
capstor tree for three hours after the fix landed. The restart goes through the
watcher's own cross-node lock (`auto_evals_cscs.py --stop`, then a fresh
`--watch`), never `pgrep`, which sees one login node: on 2026-10-08 two
watchers on ln001 submitted the same 231 evals
(`src/pretrain/CLAUDE.md` #15). Start or stop a watcher by hand the same way;
a second one refuses to start. `ladder` (04:00) publishes,
installs, then submits the analysis plus two `afterany` jobs for the
`--curves` grids (per-benchmark and per-language, `run_apertus.py --only`,
10 h each), so the hours they cost do not lengthen the main refresh. One 4 h
curves job timed out on 2026-10-09 and 10-10: at 1.86M rows a per-benchmark
grid takes ~3.4 min, ~11 h for both kinds, against the 12 h MaxTime of the
`normal` partition.
While the analysis code is mid-change, `touch
/iopsstor/scratch/cscs/$USER/logs/nightly/PAUSE_REFRESH`: `ladder` still
publishes but submits nothing (remove the file to resume).

Two traps it exists for. `ladder_report.publish()` catches its own push
failures and still exits 0, so after a failed `--push-git` the fetch *succeeds*
and hands the analysis yesterday's report; the script reads publish()'s stderr,
installs the fresh CSVs from disk when a push did not land, and proves with
`cmp` that what the analysis will read is what was just generated. A
`ladder_report.py` crash stops the run outright: `cmp` cannot catch that one,
since the CSV it compares is then yesterday's on both sides. And `$HOME`
is shared NFS, so an enabled timer fires on every login node at once — on
2026-10-02 ln001, ln002 and ln003 each ran at 06:00, three `ladder-refresh`
jobs and three concurrent `--push-git`. Hence the atomic lock (per mode, with a
12 h `NIGHTLY_LOCK_TTL` takeover) and the `squeue` check before submitting.
`nightly_ladder_setsid.sh <mode> start` is the fallback when `loginctl
enable-linger` is refused, which on these nodes it keeps becoming.

Three things it cannot guess:

- **`FORCE=1`.** The fetched report carries its *commit* time, so a report
  published at noon and an analysis re-run that evening leave every cached
  table "newer than the report" and the pipeline reuses them — a whole run
  finishes on the old numbers while every log line claims success. Pass
  `FORCE=1` whenever the report was regenerated since the last analysis run.
- **It takes hours, so it belongs in a Slurm allocation.** The pipeline is
  the heavy part; the fetch and the deck build need network, which a compute
  node lacks, so fetch on the login node and submit the rest with
  `--no-fetch --no-deck`.
- **`--curves`.** rq00's ~150 acc-vs-FLOPs grids are a viewer that nothing
  reads and ~11 h of drawing on the 2026-10-10 report (an hour in September;
  the cost grows with the rows). They are skipped by default and the
  previous figures stay on disk; pass `--curves` to redraw them.

System Python on the login nodes is 3.6 — use `python3.11`.

## Conventions

- Source modules (`src/`) contain core logic with no CLI parsing
- Scripts (`scripts/`) are thin wrappers with argparse and minimal logic
- W&B logging is optional (--no-wandb flag) for local development
- Results are saved locally AND to W&B when enabled
- Checkpoint resolution supports: last N, total T (evenly spaced), or named list
- Presentation uses Slidev with `slidev-theme-scholarly`, config in `documents/`

Predictivity-sweep specifics (the 36-sweep's sizes and 30/70-style mixtures
are retired — do not carry them into new work):

- Sizes: 90M, 175M, 350M, 600M, 1B, 1.7B, 3B non-embedding — every size trains
  at every language setting except 3B, the extrapolation check above the 1.7B
  reference: deep only, seed 1904, L ∈ {8, 15} in schemes A and B plus A-L30
  and A-L50 (added 2026-09-30) — six cells. B-L30, planned with them to take
  the `scheme` axis over `MIN_PAIRS` at 3B, was removed from the grid on
  2026-10-09 before it trained (scheme B's `max_size` caps L30 at 1.7B), so
  only `L` clears `MIN_PAIRS` at the 3B reference
  ([`plan/3b_models.md`](plan/3b_models.md))
- Data: fixed 50/50 English (DCLM) + FineWeb-2, with L ∈ {1, 2, 8, 15, 30, 50}
  languages; L=1 is 100% English. The mixture varies the language *count*,
  not the English ratio.
- Data builds (`DATA_SCHEMES`; the launcher calls them schemes, the analysis
  reads each as its `letter` A/B/C and `temp` T — A and AT3 are scheme A,
  B/ZH/DCLMP scheme B, ES/FWEB scheme C): A (resource-ranked, T=1, the
  unlabelled baseline), AT3 (A's lists at T=3 — L50 both architectures, L15 and L30 deep
  only; L100 was planned and dropped, [`plan/l100_data_mixture.md`](plan/l100_data_mixture.md)), B (diversity-first, L ∈ {8, 15, 30}),
  ZH / ES (L2 with Chinese / Spanish instead of Russian), DCLMP / FWEB (L1
  with DCLM minus the edu filter / FineWeb as the English). BT3 (B's L30 list
  at T=3) was registered 2026-09-21 and retired 2026-09-23 without training:
  the AT3 L15/L30 evals gave the temperature axis four mono-axis pairs
  against a MIN_PAIRS of three, so it would have added a fifth to a served
  axis. Its 88.5B build stays on disk, unreferenced. "Variant" is the older, looser word for any
  run configuration (seed × ladder × scheme) — don't use it for the data axis.
- Cell name = Slurm job name = checkpoint dir = W&B run name:
  `lm-<size>-L<L>[-AT3|-schemeB|-ZH|-ES|-dclmP|-fweb][-b<batch>]-<deep|shallow|swiglu|muon>-seed<seed>`
  — the last token is the ladder, not the arch (`swiglu` = arch deep +
  activation swiglu); names stay as trained
- Each size trains its own budget D(N) = 100 × N tokens (5× Chinchilla)
