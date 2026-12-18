# Predictivity-sweep pretraining (CSCS + Azure)

> Pretraining infrastructure for the small-to-large predictivity sweep: a
> 7-rung size ladder (90M–3B non-embedding; the 3B rung deep only, at L ∈ {8, 15, 30, 50} in scheme A and {8, 15} in scheme B) × 6 language settings, fixed
> 50/50 English/multilingual data, each size trained to its own
> 5×Chinchilla budget. Runs split across the CSCS cluster and Azure ML —
> **both platforms execute the exact same training logic.**
> Full design: [`../../plan/small-to-large-predictivity-training-plan.md`](../../plan/small-to-large-predictivity-training-plan.md).

## TL;DR — pretrain a model

**On CSCS** (data on `/capstor`, jobs via sbatch; run from the login node):

```bash
cd src/pretrain

# 0. First time only (see "Before the first CSCS run" below):
hf download swiss-ai/Apertus-70B-2509      # tokenizer into the HF cache

# 1. Build the data mixtures (once; idempotent self-chaining Slurm jobs)
cd data && ./launch_builds.sh --dry-run && ./launch_builds.sh && cd ..

# 2. Launch — the launcher is IDEMPOTENT: done cells are skipped, active
#    cells are skipped, partial cells are resumed with auto-sized walltime.
#    Re-run the same command any time to drive the sweep to completion.
python3.11 launch_trainings.py cscs --dry-run      # always preview first
python3.11 launch_trainings.py cscs                # whole sweep (or filter)
python3.11 launch_trainings.py cscs --size 90M --langs 2   # one cell

# 3. Auto-evals while training (tmux; converts every save, evals 12/run
#    of the size's grid, on the run's own save grid, + each run's final one,
#    pushes to W&B mariagrandury-epflnlp/msnr;
#    the W&B key comes from your env or src/evals/scripts/wandb_api_key.txt).
#    The launcher starts one for you; only one runs per user, whichever login
#    node it is on — a second refuses and names the first.
python3.11 -u auto_evals_cscs.py --watch 1800
python3.11 auto_evals_cscs.py --stop       # from any login node

# 4. Monitor
python3.11 pretrain_progress.py                    # per-cell status lines
python3.11 pretrain_progress.py --plot             # + the plan table and heatmaps
python3.11 ladder_report.py                         # loss/scaling/benchmarks/BPB checks
python3.11 ladder_report.py --plot                  # + figures and ladder_report.md
python3.11 compute_cost.py                          # node-hours spent vs kept -> plan/compute-costs.md

# Regenerate AND publish all three copies (capstor, HF, the data/ladder-report
# orphan branch). Needs the snr env: git-lfs lives there, and this repo's
# pre-push hook aborts every push when it is missing from PATH.
conda activate snr
python ladder_report.py --plot --publish --push-hf --push-git
```

**On Azure** (one-time setup in [`azure/README.md`](azure/README.md) §1–§4,
data shipped per its §5):

```bash
cd src/pretrain
source azure/env.sh                                # Azure names (edit once)

bash azure/setup.sh                                # once per workspace
az ml job create --file azure/jobs/smoke.yml $AZ_ML_ARGS   # once: smoke test

python launch_trainings.py azure --dry-run         # same launcher, same flags
python launch_trainings.py azure --langs 2 --size 90M     # first real cell
python launch_trainings.py azure                   # the rest

python auto_evals_azure.py --watch 600                   # ES watcher (<=600M cells)
python auto_evals_azure.py --workspace ca --watch 600    # Canada ND watcher (1B/1.7B cells)
```

There is **no separate resume script**: `--save`/`--load` point at the same
checkpoint dir, so a resubmitted cell always continues from its latest valid
checkpoint. On CSCS the launcher additionally checks the disk before
submitting (skip done/active/corrupt, rewind a stale marker, size the
walltime to the remaining iters); on Azure resubmitting is the resume.

## The sweep

<!-- BEGIN generated: pretrain_progress.py --plot -->
| Axis | Values |
| ---- | ------ |
| Size (non-embedding) | 90M, 175M, 350M, 600M, 1B, 1.7B, 3B, every size at every setting except 3B at L ∈ {8, 15, 30, 50} only |
| Language setting L | 1, 2, 8, 15, 30, 50 (English + L−1 FineWeb-2 languages; L=1 is 100% English) |
| Seed | 1904 everywhere; ×3 on the marked columns — 64, 313, 1904 at 175M, L ∈ {1, 2, 50} · 64, 313, 1904 at 600M, L ∈ {1, 2, 50} · 28, 1797, 1904 at 1B, L ∈ {1, 2, 30} |
| Data scheme | **A** (L ∈ {1, 2, 8, 15, 30, 50}; L8 adds swiglu + muon; L15 adds swiglu + muon; L30 adds swiglu + muon) · **AT3** (L ∈ {15, 30, 50}; T=3; L15 stops at 1.7B, L30 stops at 1.7B, L50 stops at 1.7B; L15 is deep only; L30 is deep only) · **B** (L ∈ {8, 15, 30}; L30 stops at 1.7B) · **ZH** (L ∈ {2}; L2 stops at 1.7B; deep only) · **ES** (L ∈ {2}; L2 stops at 1.7B; deep only) · **DCLMP** (L ∈ {1}; deep only) · **FWEB** (L ∈ {1}; deep only) |
| Ladder (model) | deep (baseline), shallow (arch = shallow), swiglu (activation = swiglu), muon (optimizer = muon) |

**58 runs** at one intervention level (scheme A, deep — the plan grid).
Counting every scheme and the ladders each is trained in: **218 runs**.

![Planned runs per grid cell](./pretrain_progress_plan.png)

![Finished models per grid cell](./pretrain_progress_simple.png)

![Eval work outstanding per grid cell](./eval_progress.png)
<!-- END generated -->

The intervention levels are suffix-marked in the run name. The model side
is three axes — `--arch {deep,shallow}`, `--activation {xielu,swiglu}`,
`--optimizer {ademamix,muon}` — and the trained combinations are the ladders of
`LADDERS` in [`launch_trainings.py`](launch_trainings.py), each named by the
token its cells carry: `deep` (the baseline: deep, xielu, ademamix),
`shallow` (`--arch shallow`, width/depth 128, the model-depth intervention)
`swiglu` (`--activation swiglu`, the activation intervention on the deep
model) and `muon` (`--optimizer muon`, the optimizer intervention: the deep
model and LR trained with Muon instead of AdEMAMix, scheme A at L ∈ {8, 15,
30}). A combination no ladder trains (`--arch shallow --activation
swiglu`) is refused. The data axis is `--scheme`, one of the seven entries
of `DATA_SCHEMES`:

| `--scheme` | What it changes | Where it applies |
| ---------- | --------------- | ---------------- |
| `A` | the baseline: resource-ranked language lists at temperature T=1 (no name label) | L ∈ {1, 2, 8, 15, 30, 50}, the whole ladder |
| `AT3` | the same lists at T=3 — the temperature intervention | L ∈ {15, 30, 50}: L50 the whole ladder, L15 and L30 deep only (2026-09-20); seed 1904 only |
| `B` | diversity-first language lists (`data/language_sets_schemeB.json`) | L ∈ {8, 15, 30}, the whole ladder |
| `ZH` / `ES` | L2's second language is Chinese / Spanish instead of Russian | L=2 only, deep only, seed 1904 only; both to the 1.7B rung. Their builds are all the Chinese / Spanish there is, so the 1.7B repeats 1.61x (ZH) and 3.51x (ES) against Russian's 1.15x — the launcher prints the epoch count for any cell that repeats |
| `DCLMP` / `FWEB` | the ENGLISH half, not the FineWeb-2 half: `dclm_processed` (DCLM without the educational-quality filter) and plain FineWeb (crawls <= 2022). The edu-filter axis at L=1 | L=1 only, deep only, seed 1904 only, to the 1.7B rung |

Every scheme defines only the settings it covers and reads its own data
directory, so a `--scheme` sweep submits exactly its own cells — there is no
fallback to A. **L=100 is not trained** (planned as AT3 only, dropped
2026-09-20 — [`plan/l100_data_mixture.md`](../../plan/l100_data_mixture.md)):
even flattened, its tail stays below what the benchmarks can measure. L50 is
built at both temperatures and calibrates the temperature change, which AT3
replicates at L15 and L30 (deep only). Each size trains
D(N) = 100 × N tokens (5×C); the per-size schedule lives in the
`predictivity` block of the hyperparams files.

Run name = Slurm job name = Azure display name = checkpoint dir = W&B run
name: `lm-<size>-L<L>[-AT3|-schemeB|-ZH|-ES|-dclmP|-fweb][-b<batch>]-<deep|shallow|swiglu|muon>-seed<seed>`
(the last token is the ladder). Runs log to
W&B under `mariagrandury-epflnlp/msnr` — the entity is a hardcoded constant
(`megatron_args.sh`) and the project comes from
[`configs/hf_wandb.json`](../../configs/hf_wandb.json) (`wandb.project`).
Each cell is **one continuous W&B run across resumes** (deterministic run
id + `resume=allow` in `megatron_args.sh`), so multi-window trainings don't
fragment into one run per job.

Two schedule knobs are derived per cell by the launcher so the optimizer
behaves identically at every ladder size: the AdEMAMix alpha/beta3 warmup
spans the cell's full schedule (`ADEMAMIX_WARMUP` = target iters, replacing
the old fixed 100 000 that short runs never finished), and the init std is
width-scaled (`INIT_STD` = 0.008944 × √(1792/hidden), anchored so the 1B
keeps the reviewed value exactly).

**A new training run must reproduce the config the already-pretrained cells
used.** Dozens of cells are already trained; a rung trained with different
hyperparameters is not on the same ladder as the rest, and the scaling fit
cannot absorb that. So there is no way to perturb a *grid* cell's config from
the command line. The three experimental knobs that exist —
`--lr`, `--ademamix-beta3-factor` and `--gbs` — are opt-in, never defaults,
require a `--size/--langs/--seed` filter, and **force a `diag-` run name** that
the grid tooling (`NAME_RE`, `LOG_RE`, `sync_models_json`) ignores by
construction. If an experiment needs a different config, it is a diagnostic or a new axis of
its own, not an edit to an existing rung. See
[`plan/90M-rung-anomaly.md`](../../plan/90M-rung-anomaly.md) for the case that
prompted this and why the fix it proposes was *not* adopted.

## What's in this folder

**Layout rule:** the top level holds shared code and platform *pairs*
(`*_cscs` / `*_azure` side by side: the training wrappers, the auto-eval
watchers); [`azure/`](azure/) holds everything only Azure needs (infra,
job specs, in-job entrypoints); [`conversion/`](conversion/) is the CSCS
conversion toolbox; [`data/`](data/) and [`hyperparams/`](hyperparams/)
are pipeline stages.

**The training path** (one shared arguments file, two thin wrappers, one
launcher — the core design):

| File | Role |
| ---- | ---- |
| [`megatron_args.sh`](megatron_args.sh) | **The single source of the training logic.** Builds every Megatron argument (architecture, AdEMAMix, WSD schedule, torch_dist checkpointing, data blend, W&B) from env vars. Both platforms produce an identical command; the only delta is the SLURM graceful-exit trigger, added when `TRIGGER_PATH` is set. |
| [`launch_pretraining_cscs.sh`](launch_pretraining_cscs.sh) | CSCS wrapper: SBATCH header, directories under `Meg-Runs/msnr/`, SIGUSR2 trigger, srun + pyxis container, debug logging. With `PRETRAIN_CHAIN=1` it also queues a singleton successor before training and cancels it once the cell is `done`. The chain also stops on a `corrupt` cell, once `CHAIN_MAX_STALLS` (4) links in a row have ended without the checkpoint advancing (the fifth still runs, it just queues no sixth), if it cannot record that count, and at `CHAIN_MAX_ATTEMPTS` (200) links total; `CHAIN_PARTITION`/`CHAIN_WALLTIME` override what the successor inherits. Picks the container toml: the a139 capstor one, or [`container/ngc_nemo_iopsstor.toml`](container/ngc_nemo_iopsstor.toml) (same image, local EDF image store) when capstor is unavailable. |
| [`launch_pretraining_azure.sh`](launch_pretraining_azure.sh) | Azure wrapper: pinned Megatron checkout, GPU-count-aware micro-batch, torchrun. Run through `azure/jobs/pretrain.yml`. |
| [`launch_trainings.py`](launch_trainings.py) | The idempotent launcher for **both** platforms: enumerates the grid, decides skip/fresh/resume per cell, builds one env-var dict, submits via `sbatch --export` (cscs) or `az ml job create --set` (azure). |
| [`pretrain_progress.py`](pretrain_progress.py) | CSCS status: per-cell action lines (the same `cell_action` decision the launcher uses), the `--is-valid` checkpoint check (also used by `conversion/`), and the plan table + progress heatmaps (`--plot`, which also rewrites the generated grid block in this README and the plan doc). |
| [`auto_evals_cscs.py`](auto_evals_cscs.py) | CSCS auto-eval watcher (twin of `auto_evals_azure.py`): per due checkpoint submits convert (`conversion/convert-snr.sh --models`) then eval (`../evals/` `evaluate.sbatch`), pushing to W&B msnr. Idempotent. The `auto` group contains every `rf_*` and `rfgm_*` twin as well as the originals, so an ordinary pass evaluates the twins and tops up existing checkpoints with the tasks they are missing; the `auto_rf` / `auto_rfgm` groups were retired on 2026-09-23 (only `auto` and `auto_probe` remain), and the `--reformulated` flag that chose them was removed on 2026-10-03. `--group NAME` evaluates another `configs/tasks.json` group instead of `auto` (jobs get `-<name minus auto_>` as a suffix, so a probe never collides with a watcher), and `--final-only` keeps only each cell's last due checkpoint — together the screening pass `--group auto_probe --size 600M,1B,1.7B --final-only` (`../evals/README.md`, probe benchmarks). `--size` narrows to a comma-separated list; the default is the whole ladder (`launch_trainings.EVAL_SIZES`, 90M included since its 2026-09-23 retrain at batch 84), which `--name` overrides. |
| [`sync_models_json.py`](sync_models_json.py) | Upserts one `configs/models.json` entry per grid cell (paths + schedule) — the W&B push refuses cells without one. Both watchers run it automatically each pass; the CLI exists for explicit use. |
| [`auto_evals_azure.py`](auto_evals_azure.py) | Azure auto-eval watcher — same due rule against blob storage (`source azure/env.sh` first). |
| [`ladder_report.py`](ladder_report.py) | "Is the sweep going well?" from disk alone — loss curves (including divergence: best loss vs final), the per-L scaling fit with outlier rungs flagged, benchmark movement, and per-language BPB from `../evals/scripts/score_bpb.py`. Reads every account's training logs (aromanou's 1B cells are under her scratch) and a killed eval job's unmerged `per_task/` results. No W&B, no network. `--plot` writes the figures and [`ladder_report.md`](ladder_report.md): benchmarks twice, over each cell's trained languages and, for the runs evaluated in every language, over all of them; BPB in the tables is the final checkpoint's, blank until that one is scored. |
| [`compute_cost.py`](compute_cost.py) | What the sweep actually spent, in node-hours by task (pretrain, eval, BPB, convert, data), size and user: every allocation from sacct, split into **kept** (grid cells, `auto` tasks, iterations that reached a checkpoint) and the reasons the rest was not (failed, not in grid, not auto, superseded, wasted, in flight, no record). Writes [plan/compute-costs.md](../../plan/compute-costs.md), the measured counterpart of [plan/compute-budget.md](../../plan/compute-budget.md). CSCS only — Azure runs are not in sacct. |
| [`dryrun_after_build.sbatch`](dryrun_after_build.sbatch) | Runs `launch_trainings.py cscs $ARGS --dry-run` once the build job `WAIT_FOR` has fully finished: a build is a chain of 12h singleton segments, so instead of `afterok` on one segment the job requeues itself after whichever segment is current and runs when none is left (usage in its header). |

**Subfolders:**

| Dir | Contents |
| --- | -------- |
| [`azure/`](azure/) | Everything only Azure needs (guide: [`azure/README.md`](azure/README.md)): [`env.sh`](azure/env.sh) (names — edit once, `source azure/env.sh` before any az command), [`setup.sh`](azure/setup.sh) (one-time workspace/compute setup, consumes the `compute-*.yml` / `environment-*.yml` specs), [`get_megatron.sh`](azure/get_megatron.sh) (pinned Megatron checkout), [`jobs/`](azure/jobs/) (AML job specs: `pretrain.yml`, `smoke.yml`, `convert.yml`, `eval.yml`), [`convert.sh`](azure/convert.sh) / [`eval.sh`](azure/eval.sh) (job entrypoints), [`launch_evals.py`](azure/launch_evals.py) (eval launcher). |
| [`data/`](data/) | Data-mixture pipeline: [`create_data_mixture.py`](data/create_data_mixture.py) (tokenize-and-blend worker), [`build_data_mixtures.py`](data/build_data_mixtures.py) (per-sweep driver), [`language_sets_scheme{A,B,ZH,ES}.json`](data/language_sets_schemeA.json) (the nested language lists; AT3 reuses A's), [`launch_builds.sh`](data/launch_builds.sh) + [`submit_build_one.sh`](data/submit_build_one.sh) (one idempotent self-chaining Slurm job per (scheme, setting) mixture, fanned out from `DATA_SCHEMES`), [`stage_to_iopsstor.sh`](data/stage_to_iopsstor.sh) (capstor master → iopsstor training stage), [`data_progress.py`](data/data_progress.py) (per-language token coverage of every mixture, as a heatmap), [`build_status.sh`](data/build_status.sh) (is each build done, running or stalled — and the one sbatch to resume a dead chain). |
| [`hyperparams/`](hyperparams/) | The reviewed ladders, one file each: [`hyperparams_deep.json`](hyperparams/hyperparams_deep.json) (baseline) / [`hyperparams_shallow.json`](hyperparams/hyperparams_shallow.json) (depth variant) / [`hyperparams_swiglu.json`](hyperparams/hyperparams_swiglu.json) (activation variant, deep's shape) / [`hyperparams_muon.json`](hyperparams/hyperparams_muon.json) (optimizer variant, deep's configs + the Muon update scale), each with the per-size `predictivity` schedule block; their generators and shared helpers. |
| [`conversion/`](conversion/) | CSCS Megatron → HF conversion ([`convert-snr.sh`](conversion/convert-snr.sh)) and HF-Hub push ([`push-snr.py`](conversion/push-snr.py)). |

Plus [`env.toml`](env.toml) (pyxis container env file, CSCS),
[`.amlignore`](.amlignore) (keeps the AML code snapshot small) and
[`CLAUDE.md`](CLAUDE.md) (back-of-house notes and failure modes).

## 1. Build the data mixtures (once, on CSCS)

[`data/build_data_mixtures.py`](data/build_data_mixtures.py) drives
[`data/create_data_mixture.py`](data/create_data_mixture.py) to build one fixed
validation set, one English (DCLM) dataset, and one FineWeb-2 dataset per
language setting; they are blended 50/50 at train time, so each is built once.
Validation must be built first (english/fineweb read its manifest to hold out
the same rows).

Launch **one self-chaining Slurm job per mixture** so they build in parallel and
each `.bin`/`.idx` is ready to start its training run independently:

```bash
cd data
./launch_builds.sh --dry-run   # print the sbatch commands, submit nothing
./launch_builds.sh
BUILD_PARTITION=preemptable ./launch_builds.sh   # start now, 24h segments
bash build_status.sh                             # done / building / STALLED
```

`BUILD_PARTITION` (with `BUILD_TIME`, which defaults to 23:59:00 there and
11:59:59 elsewhere) picks the queue, and each chain segment passes both to its
successor. `preemptable` has every node and no group cap, so builds start
immediately instead of waiting on `normal`'s 480-node QOS limit, and its 24h
wall halves the number of segments.

Two things make that safe, both added 2026-09-20 after six chains were lost:

- **`--exclusive`, always.** `normal` is an `OverSubscribe=EXCLUSIVE`
  partition, so a build has always been given a whole node there — `AllocCPUS`
  is 288 for a job that asks for 32, and the "~9 builds pack per node" in
  `submit_build_one.sh`'s header is an intent the cluster never honoured.
  `preemptable` is `OverSubscribe=FORCE:1`, so there the request really is
  packed: six builds moved there landed on one node beside a stranger's job
  and were cancelled by the system 16 s in, before writing a line of output.
- **Two segments queued up front** (`BUILD_SEGMENTS`, 2 on `preemptable`).
  They are singletons, so they run one after another and the idempotency guard
  no-ops the extra once the mixture is built — but a kill that lands before
  the script reaches its self-chain line can no longer end the chain, which is
  how those six died.

Submit them there; don't let a drainer move them. A job already queued for
`normal` was shaped for a partition that hands out whole nodes, and
`scontrol` cannot add `--exclusive` afterwards — which is why
`scripts/preempt_drain.sh` leaves `build-*` alone.

[`data/launch_builds.sh`](data/launch_builds.sh) fans out to
[`data/submit_build_one.sh`](data/submit_build_one.sh) (one mixture per job —
the English build plus one FineWeb-2 build per (scheme, setting), read off
`DATA_SCHEMES` so a scheme added to the grid gets its build jobs for free).
Each job caps the tokenizer to ~32 cores — it peaks at ~16–32 threads, so ~9 builds pack per
node — and self-chains a `--dependency=singleton` successor to resume past the
12h wall. Builds are idempotent: a finished mixture (`.idx` present) is skipped,
a preempted one resumes from its checkpoint, so re-running is always safe.
Scheme A builds into `<DATA_DIR>/` itself; every other scheme gets its own
`--data_dir` under it (`AT3/`, `schemeB/`, `ZH/`, `ES/`), with the shared
english build and validation manifest symlinked in. A finished build stages
its mixture and, for a scheme subdir, that english link (a 92B rebuild stages
its mixture only); `launch_trainings.py
cscs` skips (`skip [no data]`) any cell whose blend files are not on the stage
yet, instead of allocating nodes that fail at dataset build.

Everything runs on the cluster's curated corpora (DCLM-edu + FineWeb-2-HQ on
`/capstor`) — nothing is downloaded from the HF Hub. To train on Azure, ship
the finished `.bin`/`.idx` builds with azcopy: see the Azure guide's §5
([`azure/README.md`](azure/README.md)).

`build_data_mixtures.py --scheme {A,AT3,B,ZH,ES,DCLMP,FWEB}` is the one knob that
matters: the scheme's registry entry supplies its language lists, its
allocation temperature (T=3 for AT3, 1 elsewhere — there is no
`--temperature` flag) and the settings it builds.
Targets are derived from the grid too: 184.0 B English, 165 B FineWeb-2 where
a 3B trains (A L8/15/30/50, B L8/15) and 92.0 B where the largest rung is
1.7B — half the largest run's budget + 10% headroom. The 52 B builds date
from when the largest rung at some settings was 1B.

The A L15/L50 and B L15 builds already on capstor are 52 B, from before the
1.7B row gained L15 and L50. They are **not** overwritten: `launch_builds.sh`
rebuilds them at 92 B into a parallel root (its `REBUILD` array), because
cells have already trained on the 52 B copies. `launch_trainings.py` reads the
92 B copy (staged to `/iopsstor/scratch/cscs/mariagrandury/data-92B`) only for
cells the 52 B one is too small for — the 1.7B at those settings — and keeps
every other rung on 52 B: the rebuild extends each language byte for byte, but
it reorders Megatron's samples and adds newer crawls. Do not swap it into the
training stage.

## 2. Launch the trainings

[`launch_trainings.py`](launch_trainings.py) takes the platform as its first
argument and the same filters everywhere. CSCS submits against the data built
in §1 on `/capstor`; Azure needs the one-time setup and data upload from
[`azure/README.md`](azure/README.md) first (`source azure/env.sh` before
launching).

```bash
# Whole sweep — always dry-run first (shows the per-cell skip/fresh/resume
# decision without submitting anything):
python launch_trainings.py cscs --dry-run
python launch_trainings.py cscs

# Azure: same grid, same flags (placement by size — Spain <=600M,
# Canada Central 1B/1.7B; --compute overrides the default cluster):
python launch_trainings.py azure --dry-run
```

**`--size` takes one size or a comma-separated list:**

```bash
python launch_trainings.py cscs --size 600M
python launch_trainings.py cscs --size 350M,175M

# "all sizes up to 1B" = every rung below the 1.7B reference (and the 3B above it):
python launch_trainings.py cscs --size 90M,175M,350M,600M,1B
```

Intervention axes and filters compose:

```bash
python launch_trainings.py cscs --arch shallow         # the depth intervention
python launch_trainings.py cscs --activation swiglu    # the activation one (L 8/15/30)
python launch_trainings.py cscs --optimizer muon       # the optimizer one (L 8/15/30)
python launch_trainings.py cscs --scheme B --langs 8   # diversity-first lists
python launch_trainings.py cscs --scheme AT3           # T=3: L15, L30 and L50
python launch_trainings.py cscs --scheme ZH            # L2 with Chinese
python launch_trainings.py cscs --size 600M --langs 8 --seed 1904
python launch_trainings.py azure --langs 1             # monolingual anchors
python launch_trainings.py cscs --test --dry-run       # smoke: 90M, L8, 50 steps
```

CSCS-only knobs: `--data_dir`, `--time` (override the auto-sized walltime),
`--account`, `--partition`, `--dependency`, `--training-steps` (cap
`--train-iters` manually), `--test`.

`--partition preemptable` starts a run now instead of queueing behind the
480-node QOS cap on `normal`, at the price of preemption. It is safe here
because the three pieces travel together: `MEGATRON_EXIT_ON_SIGTERM=1` on the
srun line (so the patched handler catches the preemption signal and Megatron
checkpoints inside the 4 min grace), `PRETRAIN_CHAIN=1` (so the wrapper queues
a singleton successor *before* it starts training, which resumes from that
save), and a walltime cap of 23:59:00 instead of 11:59:59 — `preemptable`
allows 24h, and a limit cannot be raised after submission, so it has to be
asked for here. The chain replaced `--requeue` on 2026-09-21: Clariden holds a
job on its sixth requeue (`MaxBatchRequeue=5`) and a preemption spends one, so
three runs stopped dead after five clean preemptions. Each chain link is a new
jobid, so no cap applies. `scripts/preempt_drain.sh` moves *pending* runs
there too, but only the top rungs and only those that can come back.

Diagnostic knobs (CSCS only, and see the config rule under "The sweep" —
each forces a `diag-` name, so neither can touch a grid cell):

```bash
# beta3 = 1 - 1/(F x iters): put the AdEMAMix slow-EMA timescale at F of the
# run instead of the ladder's fixed 0.9999 (= 10 000 steps at every size)
python launch_trainings.py cscs --size 90M --langs 2 --seed 1904 \
    --ademamix-beta3-factor 0.2      # -> diag-90M-L2-b84-deep-seed1904-beta3f0.2

# override the per-size peak LR from the 6ND law
python launch_trainings.py cscs --size 175M --langs 2 --seed 1904 \
    --lr 6e-4                        # -> diag-175M-L2-b168-deep-seed1904-lr0.0006
```

`diag-` cells have no `models.json` entry, so the auto-eval watcher cannot
evaluate them and is not started; read their curves in W&B (project `msnr`)
or `logs/slurm/training/pretrain-diag-*.out`. `ladder_report.py` ignores them
by design.

**Before the first CSCS run** (once):

- Pre-warm the tokenizer into the HF cache — compute nodes have no
  internet: `hf download swiss-ai/Apertus-70B-2509` on the login node.
- Use the **`swiss-ai/Megatron-LM` fork** — it carries the Apertus kernels
  (xIELU, apex qk-norm); a vanilla `nvidia/Megatron-LM` clone will not run.
  Keep it at `/iopsstor/scratch/cscs/mariagrandury/data-mix-small/Megatron-LM` and
  check its checkout matches the commit Azure pins
  (`azure/get_megatron.sh::MEGATRON_COMMIT`), so both platforms run the same
  training code, not just the same arguments:
  `git -C /iopsstor/scratch/cscs/mariagrandury/data-mix-small/Megatron-LM rev-parse HEAD`.
  This is **one shared checkout for the whole sweep**, not a per-user one —
  every cell must train off the same code for the ladder to be comparable, so
  collaborators run against this path rather than cloning their own (it is the
  `MEGATRON_LM_DIR` default in `launch_pretraining_cscs.sh`; override the
  variable only for a deliberate one-off).
- **When `/capstor` is unavailable, trainings still run — everything they read
  and write is on iopsstor.** The job picks
  `container/ngc_nemo_iopsstor.toml` automatically (the a139 toml is on
  capstor, and pyxis dies before the container starts if it cannot read it) —
  same image from the local EDF store, with the netstack hooks off because
  their libraries are on capstor and the -alps3 image carries its own,
  and drops the capstor `HF_HUB_CACHE` from `~/.bashrc` so the tokenizer
  resolves in `$HF_HOME/hub` — prefetch it once on the login node with
  `env -u HF_HUB_CACHE python -c "from transformers import AutoTokenizer;
  AutoTokenizer.from_pretrained('swiss-ai/Apertus-70B-2509')"` (17 MB).
  `CONTAINER_TOML=...` overrides the choice. Submit to an `up` partition
  (`sinfo -p normal`): jobs queued against a down partition sit on
  `PartitionDown` and the launcher counts them as in flight.
- **Re-apply the patches after any fresh clone.** A scratch cleaning sweep can
  wipe the checkout, and a re-clone reverts every fix — then **every
  resume** dies in `get_reformulation_metadata` with `AttributeError:
  'Metadata' object has no attribute 'mcore_data'` (our checkpoints predate
  `mcore_data`; the patch synthesizes the reformulation metadata from the saved
  tensor sizes), a preemption stops checkpointing on SIGTERM (CLAUDE.md #4),
  and the HF saver silently drops every swiglu `gate_proj` again (CLAUDE.md
  #14), and a muon cell dies at argument parsing (`--optimizer muon` is the
  port's). Copy the tracked, patched files over the fork's:
  ```bash
  cp patches/dist_checkpointing_strategies_torch.py \
     /iopsstor/scratch/cscs/mariagrandury/data-mix-small/Megatron-LM/megatron/core/dist_checkpointing/strategies/torch.py
  cp patches/training_dist_signal_handler.py \
     /iopsstor/scratch/cscs/mariagrandury/data-mix-small/Megatron-LM/megatron/training/dist_signal_handler.py
  cp patches/tools_checkpoint_saver_swissai_hf.py \
     /iopsstor/scratch/cscs/mariagrandury/data-mix-small/Megatron-LM/tools/checkpoint/saver_swissai_hf.py
  M=/iopsstor/scratch/cscs/mariagrandury/data-mix-small/Megatron-LM/megatron
  cp patches/optimizer_muon.py $M/core/optimizer/muon.py
  cp patches/optimizer_optimizer_config.py $M/core/optimizer/optimizer_config.py
  cp patches/training_arguments.py $M/training/arguments.py
  cp patches/training_training.py $M/training/training.py
  ```
- **Train off the iopsstor copy of the data, not the capstor master.** Megatron
  memmaps the `.bin` files and reads them shuffled (random access): capstor is
  ~28× slower per read and up to 200× on the tail, which stalls training
  unpredictably (CLAUDE.md #8). `launch_builds.sh` writes the durable master to
  capstor; `--data_dir` defaults to the iopsstor stage. iopsstor is purged
  ~30 days, so after a purge re-stage before launching — idempotent, skips
  what is already there, and gets the scheme subdirs (`AT3/`, `schemeB/`,
  `ZH/`, `ES/`) right (their english build is a symlink, not a second copy):
  ```bash
  sbatch --account=infra01 data/stage_to_iopsstor.sh   # ~2 TB: not on the login node
  ```
  Every build job also calls it for its own mixture when it finishes, so this
  is only needed after a purge or for a mixture built before staging existed.
  The default pass leaves the 92B and 165B rebuilds alone (they are not
  training-stage copies), so after a purge restage those into their own stage
  too, **by name** — a bare run with `SRC` at a rebuild root would copy the
  736 GB English build its symlinks point to. Until this runs, the six 1.7B
  cells at A-L15, A-L50 and B-L15 skip with `skip [data undersized]`, and so
  do the 3B cells until the 165B one runs:
  ```bash
  sbatch --account=infra01 \
    --export=ALL,SRC=/capstor/store/cscs/swissai/infra01/multilingual_data_mixtures/predictivity-data/rebuild-92B,DST=/iopsstor/scratch/cscs/mariagrandury/data-92B \
    data/stage_to_iopsstor.sh fineweb_L15 fineweb_L50 schemeB/fineweb_L15
  sbatch --account=infra01 \
    --export=ALL,SRC=/capstor/store/cscs/swissai/infra01/multilingual_data_mixtures/predictivity-data/rebuild-165B,DST=/iopsstor/scratch/cscs/mariagrandury/data-165B \
    data/stage_to_iopsstor.sh fineweb_L8 fineweb_L15 fineweb_L30 fineweb_L50 schemeB/fineweb_L8 schemeB/fineweb_L15
  ```
- **Pre-build the eval datasets into the iopsstor HF cache.** Compute nodes have
  no internet, so an uncached dataset fails its task (the watcher downloads it
  and retries, but that costs a job per pass). They live in `$HF_HOME/datasets` on
  iopsstor: the sweep touches them on every eval, and the cleaning policy is
  last-access based, so an active sweep keeps them alive. (After a long idle
  gap they can still be purged — the symptom is an empty directory tree and
  `FileNotFoundError: .../dataset_info.json`.) Re-run any time; it only
  fetches what's missing:
  ```bash
  python3.11 ../evals/scripts/download_eval_datasets.py
  ```

**Idempotency** (why re-running is always safe): per cell the launcher

1. skips it when its latest valid checkpoint has reached its target ("done");
2. skips it when a job with its name is already queued/running;
3. warns and skips `corrupt` cells (iter dirs on disk but none loadable) —
   nothing is ever auto-deleted;
4. otherwise submits fresh or resumes — rewinding a
   `latest_checkpointed_iteration.txt` that points at an invalid dir (the
   async-save failure mode) and sizing the walltime to the *remaining*
   iters (`ITER_MS` table + 2h30m margin for the SIGUSR2 grace).

On Azure only checks 2–4-lite apply (done-detection would need a blob
listing per cell); resubmitting a finished cell is a no-op run — Megatron
loads the final checkpoint and exits immediately.

## 3. Monitor

```bash
python3.11 pretrain_progress.py                 # what a re-launch would do, per cell
python3.11 pretrain_progress.py --filter 1.7B   # subset by name substring
python3.11 pretrain_progress.py --arch shallow --scheme B   # one ladder × scheme
python3.11 pretrain_progress.py --plot          # + the plan table and heatmaps
```

`--plot` writes three figures over the sweep grid (x = model size,
y = number of languages) and rewrites the generated grid block in this
README and in [`plan/small-to-large-predictivity-training-plan.md`](../../plan/small-to-large-predictivity-training-plan.md)
from the constants in `launch_trainings.py`, so a grid edit reaches the docs
instead of leaving stale numbers behind.

- **`pretrain_progress_plan.png`** — the plan, read off those constants:
  cell = the scheme / ladder / seed(s) of every run it calls for,
  not just a count.

The other two are read off disk, aggregated over **every** run found there
regardless of variant:

- **`pretrain_progress_simple.png`** — cell = how many finished models exist
  at (size, L), across seeds, ladders, every scheme, tokenizers.
- **`pretrain_progress_detailed.png`** — one row of binary (yellow 0 /
  blue 1) heatmaps per transformation: SEED (28 / 64 / 313 / 1797 / 1904),
  LADDER (deep / shallow / swiglu / muon), DATA (A / AT3 / B / ZH / ES), TOKENIZER (v1 for
  now). Cells a factor value was never planned at — a scheme's undefined
  settings, a seed outside that size's triple — are greyed out rather than
  drawn as permanently missing runs.

It also writes [`pretrain_progress_1b_17b.md`](pretrain_progress_1b_17b.md),
one table per rung for the runs that take days and several resubmissions:
per planned 1B / 1.7B run, the FineWeb-2 file its newest training log read
(⚠ when that is off iopsstor or differs from what a launch would pick now),
its latest checkpoint, its running or queued job (any account) and the 12h
jobs that still have to start — followed by one launch command per size ×
scheme × ladder that still has incomplete runs. The auto-eval watcher
also rewrites it after every pass, so job states stay current between
launches.

All three PNGs, the 1B/1.7B table and the generated doc blocks are refreshed
automatically at the end of every `launch_trainings.py cscs` invocation;
`eval_progress.png` (embedded above) is refreshed by the auto-eval watcher after every pass,
since that is what changes the state it shows. So is
[`eval_progress_all_languages.png`](eval_progress_all_languages.png): the
deep (xielu, AdEMAMix) seed-1904 runs of scheme A at every setting, ZH and
ES at L2 and B at L8, which the watcher always evaluates in every language
(`all_languages_run` in `auto_evals_cscs.py`), counted against that full
list. Unlike the two model
heatmaps it counts only runs the grid names — a run on disk outside the grid
is work the watcher will never do, and is reported on stderr instead of
painting its cell as permanently under-evaluated.

**Benchmark evals while pretraining** — automated on both platforms with
the same rule (**the ten tenths of training, the k/20 points of the noise
window, and each run's final one** whatever its iter — twelve checkpoints at
every size, read on the grid the run actually saved at,
`launch_trainings.due_iters`, so aromanou's 20-save 1B cells yield every save
and land on the same k/20 points as the 40-save ones. The noise window
(`NOISE_WINDOW`, the last 20 %) is added because `every` alone misses it: at
`every` = 2 a 20-save size lands on the tenths and a 60-save size on the
thirtieths, and neither hits 85 % or 95 %, which the analysis reads the
checkpoint noise on (`signal-and-noise/analysis/RULES.md` rule 4). This costs
two evals per run on the 20- and 60-save sizes and none on the 40-save ones; the planned third piece — the checkpoint nearest each
shared FLOPs milestone, so cross-size reads at equal compute land on
evaluated points rather than interpolated ones — is a 09-02 decision NOT
yet implemented: no `milestone_iters` helper exists yet) and the same
destination (W&B
**`mariagrandury-epflnlp/msnr`** — the project the training loss logs to,
so loss and benchmark curves live side by side). The `auto` group in
[`configs/tasks.json`](../../configs/tasks.json) lists **benchmark names**
(49 of them since 2026-10-09: the multilingual families, the `rf_` / `rfgm_`
twins, the promoted probe candidates and the English singletons piqa,
winogrande and boolq; read the group, not this list); each cell is evaluated on every
listed benchmark's tasks **in the languages it trains on** (English + its
setting's FineWeb-2 languages, mapped via
[`configs/languages.json`](../../configs/languages.json)) — e.g. the L2
cells get `hellaswag` + `hellaswag_ru` + … (23 tasks); L30 cells get 233,
L50 cells 329.
Both watchers are idempotent: stop them, restart them, and a pass submits
only what is missing. Two CSCS passes running AT ONCE are another matter: each
reads the queue once, so both would submit the same jobs (2026-10-08: 231
evals twice, CLAUDE.md #15). Every real pass therefore takes a lock on the
shared filesystem, `/iopsstor/scratch/cscs/$USER/logs/auto_evals/watcher.lock`
(per `--group`; `AUTO_EVALS_LOCK_DIR` overrides the directory), and refuses
to start while a live pass holds it, on this login node or any other.
`--dry-run` takes no lock. `--stop` stops the holder from any node — SIGTERM
on its own node, elsewhere a stop file it reads at its next heartbeat: within
a minute while it sleeps, after the current cell or post-pass step while it
works — and waits for the lock to go; if that times out, the request is
withdrawn and the holder keeps running. A holder that died is taken over on
the next start, and one that only stalled past its ttl exits at its next beat
once it sees the lock is no longer its own. As a
second guard, each sbatch is preceded by `squeue -h -n <job>`.

- **CSCS** — [`auto_evals_cscs.py`](auto_evals_cscs.py) scans the checkpoint
  tree each pass and, per due checkpoint: submits a
  [`conversion/convert-snr.sh`](conversion/convert-snr.sh) job (Megatron →
  HF, models.json-driven — the watcher keeps `configs/models.json` in
  sync with the grid automatically via
  [`sync_models_json.py`](sync_models_json.py); commit the diff it makes),
  then on a later pass an [`../evals/`](../evals/) `evaluate.sbatch` job
  (vLLM, TP=1, one `eval_worker.py` per GPU; every finished task is on disk
  before the next starts, so a walltime kill costs only the tasks in flight
  and the next pass resubmits the rest), which pushes to W&B from inside
  the job.

  ```bash
  python3.11 auto_evals_cscs.py --dry-run       # preview one pass
  python3.11 -u auto_evals_cscs.py --watch 1800 # a pass every 30 min, one per user
  python3.11 auto_evals_cscs.py --stop          # stop it, from any login node
  # The one-shot passes below take the same lock, so they REFUSE while a
  # watcher holds it: `--stop` it first, and restart it afterwards (or run
  # the flag as the watcher itself: `-u ... --watch 1800 --retry-held`).
  python3.11 auto_evals_cscs.py --retry-held    # after fixing a root cause
  # every auto language, not only the trained ones — always filter it:
  # unfiltered, one pass submits ~1,300 eval jobs (2026-09-13)
  python3.11 auto_evals_cscs.py --seed 1904 --all-languages --max-submit 20
  ```

  `--retry-held` exists because the failure gate has no other way out. A task
  that fails `--max-attempts` runs in a row is held back, and if *every*
  remaining task of a checkpoint is held, the checkpoint leaves `pending`
  altogether — so no job is submitted for it again and the streak can never
  reset, even once the cause is fixed. Run it once after dropping a broken
  task from the group, rebuilding the harness wheel, or repairing a dataset;
  it frees the held tasks for one pass only.

  Conversions have the same cap (since 2026-12-10). Each iter a convert job
  fails appends a line (`<time> job=<id> rc=<rc>`) to
  `<staging>/<cell>/iter_<N>/.hf_failed`; once an iter without `.hf_complete`
  has `--max-attempts` of them, the watcher leaves it out of the cell's next
  conversion and lists it in `auto_eval_errors.json` under `(conversion)`.
  `--retry-held` frees it for one pass too. The convert job itself now exits
  non-zero when any iter failed, so `sacct` shows it `FAILED`; it used to
  exit 0 whatever happened.

  Every `launch_trainings.py cscs` run **starts this watcher in the
  background** — one for the whole grid, every ladder and scheme (a pass every 30 min, log under
  `.../Megatron-LM/logs/auto_evals/`) unless one is already running, so
  trained cells reach W&B without a separate step. `--no-auto-evals` opts
  out; `--dry-run` never starts it.

- **Azure** — [`auto_evals_azure.py`](auto_evals_azure.py) does the same
  against blob storage, one watcher per workspace (each has its own blob
  store and compute; the Canada Central one overrides the job YAMLs'
  Spain-only compute):
  `source azure/env.sh && python auto_evals_azure.py --watch 600` and
  `python auto_evals_azure.py --workspace ca --watch 600`.

## Per-size cluster cost (steady state)

90M–600M are measured on **this** sweep: medians over 500k+ logged iterations
from the 2026-08-21…27 runs (flash attention, data on iopsstor), sampled
mid-run so neither cold start nor the end-of-run checkpoint flush is included,
and pooled across L. 1B and 1.7B are measured since 2026-09-11 on their first
runs (no shallow 1B yet); by wall clock, saves included, they run at 849 and
1155 ms, which is what `ITER_MS` sizes walltimes from — see
[plan/compute-budget.md](../../plan/compute-budget.md).

| Size  | Nodes | MBS | ms/iter deep | ms/iter shallow | Predictivity iters (5×C) | h (steady) |
| ----- | ----: | --: | -----------: | --------------: | -----------------------: | ---------: |
| 90M   |     3 |   7 |     **1248** |        **1154** |                    4 500 |     ~1.6 h |
| 175M  |     6 |   7 |      **844** |         **810** |                    8 540 |     ~2.0 h |
| 350M  |    14 |   3 |      **604** |         **567** |                   16 660 |     ~2.8 h |
| 600M  |    21 |   6 |      **548** |         **539** |                   28 800 |     ~4.4 h |
| 1B    |    21 |   6 |      **754** |               — |                   45 720 |     ~9.6 h |
| 1.7B  |    21 |   2 |     **1138** |        **1079** |                   81 000 |    ~25.6 h |

**Training cost does not depend on L.** Across every language setting at
a fixed size the medians vary by ≤4% (350M deep: 589–614 ms) — tokens per
iteration and sequence length are identical at every L, only the batch content
differs. The language setting costs *eval* time, not training time; the
per-(size, L) eval table is in
[plan/compute-budget.md](../../plan/compute-budget.md).

deep and shallow cost **nearly** the same per iteration, with shallow
consistently 2–8% faster (90M 1154 vs 1248; 600M 539 vs 548), as expected once
both ladders pin ffw = 4 and gqa = 4.

The medians feed `launch_trainings.py::ITER_MS` and `auto_time()` (walltime =
remaining iters × rate + 2h30m margin for the 1h SIGUSR2 grace + cold-start).
For the small sizes that margin, not the rate, dominates the request. Runs
longer than the 12h wall (1B, 1.7B) chain through resumes: each job
checkpoints out at the SIGUSR2 signal and the next `launch_trainings.py cscs`
invocation resumes it.

**Always read ms/iter as a median with its p10/p90 band.** A wide spread means
the job was I/O-bound and the number is not a cost estimate (CLAUDE.md #8);
a tight band means it is compute-bound and usable — every measured rung above
sits within 1–3% of its median. The values this table replaced were fitted
during the capstor period and were inflated by dataloader stalls: deep 175M
read 2176 against 844 now, shallow 90M 4072 against 1154.


## Possible future improvements

- **Azure micro-batch tuning** — the cluster-tuned per-GPU MBS values are
  memory-safe on Azure but leave throughput on the table with few GPUs
  (e.g. 350M on the 2-GPU node runs MBS 3 × accum 84; memory likely allows
  MBS 21). GBS 504 also forces odd divisors on 8-GPU nodes (600M/1B shrink
  6 → 3; 7 would fit better if memory allows). Measure on a pilot, then
  override per job with `--set environment_variables.MBS=…`.
- **`--chain N` for long CSCS runs** — the 1.7B (~27 h) spans ~3 walltime
  windows; today each window needs a fresh `launch_trainings.py cscs`
  invocation (the active-job skip blocks pre-queued singleton chains). A
  `--chain N` flag submitting N dependent jobs would make it hands-off.
- **Bake eval/convert deps into the AML images** — every eval job
  `pip install`s the lm-eval fork and every convert job pins transformers
  at startup (~minutes each); baking them into `apertus-eval` /
  `apertus-nemo` derivatives would shave that off all ~20 evals per cell.

## Completed: the 36-model data-mix sweep (history)

The first experiment trained **36 small multilingual Apertus models** — 4
sizes (175M–1B) × 3 FineWeb-Edu/FineWeb2-HQ mixtures (30/70, 60/40, 90/10) ×
3 seeds — each to iter 50 000 (~100B tokens). Checkpoints live under
`.../Meg-Runs/data-mix-small/apertus-<size>-fwEdu<edu>-fw2<fw2>-seed<seed>/`
and feed the `pretraining_custom` eval split ([`../evals/`](../evals/)) and
the `acc_vs_flops` curves. Its scripts evolved in place into the predictivity
tooling above (`launch_trainings.py`, `pretrain_progress.py`, and
`submit-apertus-data-mix.sh` → `launch_pretraining_cscs.sh` +
`megatron_args.sh`; the old `launch_resumes.sh` was folded into the
launcher's idempotency) — see git history for the sweep-era versions.

## See also

[`CLAUDE.md`](CLAUDE.md) — back-of-house notes: hard rules, failure modes
(TE `_extra_state` strictness, async-save shell dirs, the
`OptimizerParamScheduler` mismatch on capped resumes, …).
