# Context for Claude — signal-and-noise (Apertus fork)

## Working rules

- **Never `rm -rf`, `mv`, or otherwise delete/relocate files or
  directories without first asking the user for permission.** Even
  files that look orphaned, redundant, or "obviously stale" may be
  intentionally kept or referenced elsewhere — ask first. This
  applies to all destructive shell operations (`rm`, `mv` to a
  different parent, `git rm`, etc.).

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


This is a local fork of [allenai/signal-and-noise](https://github.com/allenai/signal-and-noise),
augmented to run the SNR / decision-accuracy pipeline on our own pretraining
ladders. Two generations of models flow through it:

- the **predictivity ladder** (current): `lm-<size>-L<L>[-schemeB]-<deep|shallow|swiglu|muon>-seed<seed>`,
  90M–1.7B × L ∈ {1, 2, 8, 15, 30, 50} (L100 was planned and dropped on
  2026-09-20, plan/l100_data_mixture.md) × deep/shallow (+ the swiglu activation and the muon optimizer on deep at L 8/15/30) × data build
  A/AT3/B/ZH/ES/DCLMP/FWEB (read as scheme A/B/C × T, analysis/RULES.md Definitions) × seeds, evaluated during training by `src/pretrain/auto_evals_*.py` and
  summarised by `src/pretrain/ladder_report.py` into **one wide CSV** published
  as the HF dataset `msnr-data/ladder-report`. That CSV is the source of truth.
- the **36-model sweep** (2026-04…06, superseded): `apertus-<size>-fwEdu<N>-fw<M>-seed<S>`
  plus the a06 main runs and the HF reference models, shipped as the
  `multilingual-snr/multilingual-snr-eval-results` parquet. Its pools and
  committed results remain runnable and are the history behind the READMEs'
  "36-sweep" sections.

If you're picking this up cold, **read [README.md](README.md) first** for what
signal, noise, decision accuracy and scaling-law error mean and how the RQs are
laid out. This file is the back-of-house memo: what is wired to what, and the
failure modes worth remembering.

---

## What's actually running

```bash
bash scripts/refresh_analysis.sh              # from the repo root: this plus every figure, doc and deck

cd src/signal-and-noise
bash run_all_predictivity.sh                  # everything, from the published ladder report
SNR_LADDER_DIR=/capstor/store/cscs/swissai/infra01/msnr/msnr-ladder-report bash run_all_predictivity.sh   # cluster copy
python analysis/rq05_design_decisions/analyze.py --pool predictivity_seeds   # one RQ
```

**Loaders.** `snr/download/ladder.py::load_predictivity_eval_results` pulls
`ladder_report.csv` (`hf_hub_download` into `<DATA_DIR>/ladder-report`, or
`$SNR_LADDER_DIR`) and melts it to the long schema (`model, size, L, ladder,
arch, activation, optimizer, data, scheme, T, seed, mix, step, task, kind,
primary_score, tokens, compute, family`). `ladder` is the cell-name token
(`deep`/`shallow`/`swiglu`/`muon`, one trained configuration); `arch` (deep|shallow),
`activation` (xielu|swiglu) and `optimizer` (ademamix|muon) are its levels on the
three intervention axes (`launch_trainings.LADDERS`), so `arch == "deep"`
also matches the swiglu cells — the deep baseline configuration is
`ladder == "deep"`. The same split for the data: the report's `scheme` is the
BUILD label and becomes `data` (A, AT3, B, ZH, ES, DCLMP, FWEB: what names
cells, lists and token shares), and `scheme` (A|B|C, the recipe at that L) and
`T` (1|3) are its levels (`DATA_SCHEMES` `letter`, `temp`), so `scheme == "A"`
also matches AT3 — the A baseline is `data == "A"`. A cached CSV from before the split (no `ladder` column,
`arch` = the token) goes through one compatibility branch in the loader.
`snr/download/apertus.py` is the parquet loader of the 36-sweep and the
external models. `analysis/utils.build_snr_pool(pool)` picks the loader from
the pool members' `source` (`configs/models.json` → `sources.<source>.loader`),
so a script never decides by model name.

**What the ladder loader does that the parquet one never had to:**

- Per-language BPB becomes tasks: `bpb_<fineweb subset>` (`bpb_rus_Cyrl`,
  `bpb_dclm` = English), `bpb_macro`; the training loss is `train_loss`. Lower
  is better, which decision accuracy (a rank agreement) and the dispersion-based
  SNR variants do not care about. The above-random gate skips them (no chance
  level). `assign_language` maps subsets through `configs/languages.json`
  (`fineweb_iso2`).
- Each benchmark gets a BPB twin, `bbpb_<task>`: the gold answer's bits per
  byte at a checkpoint, from `analysis/rq08_subset_selection/bench_bpb.csv`
  (the per-item store reduced by `build_per_item_store.py --bench-bpb`, the
  driver's first step; without the cluster-only store it keeps the committed
  table). `build_snr_pool` appends it AFTER its rule filters, as a copy of the
  original's row, so it exists only where the original is AND the store holds
  that (model, step): an inner join on `bench_bpb.csv`. The store holds every
  checkpoint of every seed-1904 ladder cell (rebuilt 2026-10-07), the seed
  replicates of the deep L1/L2/L50 (175M, 600M) and L1/L2/L30/L30-B (1B) cells,
  and five of the six 3B cells (not A-L30). The nightly only reduces the store and
  extracts nothing, so a cell evaluated after the last
  `build_per_item_store.sbatch` run has no twin until the sbatch is
  re-submitted; the loader prints those models. Its
  family is `bbpb_<family>`, its language the original's, and it is
  lower-is-better (`utils.lower_is_better`). See RULES.md "The benchmark-BPB
  twins".
- `mix` is the cell's design variant (`L8-schemeB-deep`, `launch_trainings.mix_label`)
  — the role the data mixture played in the 36-sweep — and `family`
  (`lm-L8-schemeB-deep-seed1904`) is the cross-size identity DA groups on.
- Diverged runs (`run__diverged`) and runs short of their target are dropped
  by default; the pool flag `include_diverged` keeps them. `build_snr_pool`
  also drops every size outside `utils.ANALYSIS_SIZES`, the ladder from 90M
  up to the reference (rule 10). The loader keeps only the runs at the batch a
  rung uses now (`ladder_report.on_grid`): the 90M and 175M rungs were
  retrained at batch 84 / 168 on 2026-09-23 and their diverged batch-504
  predecessors, still on disk, would otherwise share a `family` with them. The
  3B rung sits ABOVE the reference and belongs to the size-generalization
  question alone, which opts in with `above_reference=True`. Neither carries into any other pool, table or
  figure. `ANALYSIS_SIZES` derives from `TARGET_SIZE`, so moving the reference
  moves the ladder with it.
- **Shared checkpoint grid** (`shared_grid=True`): benchmark rows on the k/10
  grid every size was evaluated on, BPB rows on the k/20 save grid, plus the
  final checkpoint, and — inside the noise window — benchmark rows on the k/20
  grid too. Membership is by nearest grid point within `GRID_TOL`
  (0.5 % of the run), not exact divisibility, and a run's last save counts as
  its final within the same tolerance (bug #14). The checkpoint-noise window
  is `noise_window` (20 %) of the run read on the k/`noise_grid` (k/20) points
  — 80, 85, 90, 95, 100 %, five of them — the same grid for BPB and benchmarks
  (`utils.noise_checkpoints`, RULES.md rule 4). BPB always had those points;
  `due_iters` asks for the benchmark evals at 85 % and 95 % since 2026-09-20,
  so a run whose two new evals have not landed contributes three points, not
  five. `noise_checkpoints` keeps ONE row per grid point: a SIGUSR2 exit
  leaves an off-grid save (lm-1.7B-L1-shallow-seed1904 at 89.7 %) that BPB
  scores and that otherwise counts the 90 % point twice. The noise itself is
  `utils.checkpoint_noise`: since 2026-10-08 the residual SD around a line
  through the window (the WSD decay still rises, and the raw SD counted the
  rise as noise, 1.5–4× on the tasks with signal); the raw SD is kept,
  labelled `raw`. rq03 and rq05
  read the seed replicates for the noise that does not depend on the window.
- **The analysis-wide rules** — `analysis/RULES.md`: the gate, trained
  languages only, ten checkpoints, one noise window, three pairs, parent tasks
  only, `multi` is not a language, three tasks per language, one reference,
  sizes 90M–1.7B at each rung's own batch and no size above the reference, no
  leakage, the figure conventions.
  `build_snr_pool` applies the
  population rules at load (parents only, trained languages only; rq06 and
  rq08 opt out explicitly), the rq02 kernels enforce the pair minimum, and
  `analysis/check_rules.py` tests the tables on disk; the driver and the
  review skill run it.
- Pool member filters apply to the frame's columns (`seeds`, `sizes`, `L`,
  `ladder`, `arch`, `activation`, `optimizer`, `data`, `scheme`, `T`;
  `arch: [deep]` admits the swiglu ladder too), not to models.json names, so
  new cells and adopted off-grid seeds count whether or not the registry lists
  them; `cells_of: <pool>` keeps only the cells (`utils.CELL_KEYS`: size, L,
  ladder, data) that pool has — the seed holdout's test split.
- `tokens = iter × cell_gbs(size) × SEQ_LEN` (the rung's own batch × 4096); `compute = 6 × (N_non_emb + d·V) × tokens` from
  the reviewed hyperparams files (`configs.flops_params` convention).

**Pipeline order** (`run_all_predictivity.sh`, reorganised 2026-09-23): the
passes run in research-question order so the early questions' tables land
first — the bBPB twins' table (`build_per_item_store.py --bench-bpb`, which
rewrites `bench_bpb.csv` before any loader runs) → rq00 (`above_random.py`, the gate every later step reads; then
`run_apertus.py`, `curves.py`, `panels.py`, the rf-twin comparison) → rq01
(`analyze.py`, `panels.py`, `regimes.py`, `regimes_survivorship.py`,
`scaling_law_error.py`, all on `predictivity_seeds`) → rq02 (`compute_da.py` per
pool, `bench_bpb_da.py`, `da_per_benchmark.py`, `early_small.py`,
`reliable_tasks.py`, `by_L.py`, `cross_task.py`, `scale_convergence.py`,
`paper_rq2.py`, the `--axes mono-axis` twins, then
the extensions: `scale_convergence.py --by L --langs L8 [--common-tasks]`,
`by_language.py`, `agreement.py`, `seed_uncertainty.py`, `language_tier.py`,
`pair_axes.py`, `crossfit_reliable.py` (the reliable tasks chosen out of sample),
`fixed_tasks.py`, then `rq02_permutation_null/permutation_null.py` and
`rq02_decisive_pairs/decisive_pairs.py`) → rq03 (`run_apertus_snr_variants.py` per pool, which reads
rq02's DA; `compare_seed_splits.py`; `panels.py`) → rq04 (the variant ranking,
`analyze.py`, `finetasks_criteria.py`, then `catalogue.py` + `search.py`: ~210
proxy-only surrogates from `literature.md` and the AllenAI signal × noise grid
against every DA) → rq05 (+ rq03's
`effect_vs_noise.py`, which reads rq05's table) → rq06 → rq15 (`atlas.py`, reads rq02's token shares) → rq07 (reads rq04's
ranking) → the English-only check (`english_only.py`) → rq08 (`smooth_subtasks.py`,
`panels.py`, `per_item_ladder.py`, `reference_solved.py`) → the above-chance
items (`above_chance_items.py`) → the proxy item selection
(`rq14_proxy_item_selection/proxy_item_selection.py`, store-only) → rq09 → rq10 (`above_reference.py`, the 3B rung as the
reference, the main reader of `above_reference=True`, with rq15 reading it as a
flagged second version; filled since the 2026-09-30 report holds the four 3B
L8/L15 cells' evaluations) → rq11
(`recipe.py`: per benchmark, which format and scoring to evaluate, from rq02's
per-task table) → `report_figures/make_figures.py` →
`check_rules.py`. Three lanes sit off that line: rq06's `review3_language_effects.py`
after rq15 (it reads rq15's token shares); the ARR review lane after rq10,
before rq11 (the `review_*.py` scripts, outputs in
`<rq>/pretraining/predictivity/review/`, then the `auto_*.py` tables in `arr/`,
rq04's in `auto/`, the `review2_*.py` ones in `review2/` and rq00's `review3/`);
and `guide` (`auto_decision_guide.py`, which reads rq11's table) after both. `PARALLEL=1` runs the steps as dependency-ordered
lanes (`lane NAME DEP...`, at most `MAXJOBS` at once, `SKIP_LANES` to resume),
after building the bBPB twins' table synchronously, before any lane is queued
(the `fresh` cache checks run at queue time and must see the new
`bench_bpb.csv`); serial mode ignores the lanes.
Themes: A predictivity (rq00–rq02), B cheap measurements (rq03–rq04), C
generalisation (rq05–rq07), D benchmark improvement (rq08–rq09, rq12, rq14), E past the
reference (rq10), F the recommendation (rq11), G checks on the ladder (rq13);
`analysis/paths.py` is the one map from constant to folder. The canonical
pool (`analysis/autodoc.CANONICAL_POOL = predictivity`) is the one whose README
generators write; generators no-op on other pools. Outputs:
`analysis/<rq>/<stage>/<pool>/`.

**Regenerating one figure without the driver** (the normal way to iterate;
the driver is ~2 h): from `src/signal-and-noise`,
`export PATH=/users/mariagrandury/miniconda3/envs/snr/bin:$PATH; PYTHONPATH=$PWD:$PWD/../../src OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 SOURCE_DATE_EPOCH=0 python analysis/rqNN_*/<script>.py --pool predictivity`.
The thread caps are not optional: without them OpenBLAS spawns one thread
per core and the login node's 1000-pid slice kills the process. Scripts that
read `da_all_reliable_tasks_both_axes.csv` (everything with an `above_*` variant) need
`reliable_tasks.py` to have run on the current DA tables first.

**What the tables say (2026-09-30 snapshot, every cell of the grid evaluated except FWEB and the 3B L30/L50 rungs), so a session does not re-derive it.**
The rq00–rq02 write-up lives in the three RQ READMEs (`analysis/rq00_gate_and_curves/README.md`, `rq01_scaling_predictability/README.md`, `rq02_decision_accuracy/README.md`), figures in storyline order with Key findings and Follow-ups after each; every snapshot moves the numbers, so re-read the CSVs: (1) on the full gated population DA-size is 0.54 (90M) → 0.56 (1B),
jackknife ±0.02 (±0.03 at 1B) — the 0.64 → 0.76 of the `above_66_*` figures is a cut on DA
itself and is quoted as conditional; the per-axis cuts (`above_66_size`,
`above_66_ckpt`, `above_66_either`) are the ones to quote, never
`above_66_both`. (2) DA-ckpt over design pairs (0.74–0.82 at 90 % of a run)
sits near the seed null (two seeds of ONE design reach up to 0.75): it measures
within-run persistence, and a checkpoint-axis figure is read against
`seed_uncertainty_da_all_seed_null.png`'s null. (3) DA, Kendall τ and Spearman ρ are one
statistic (r ≥ 0.96 over 1,883 cells; 2·DA − 1 = τ_a + (T_both − T_one)/n
exactly), and the tie convention moves the reliable-task verdict on 2–7 % of
cells. Restricting to the L8 languages, to common tasks, to one language or
one language tier does not order the per-L lines, and a language's token
share does not predict its benchmarks' reliability (ρ 0.02–0.27). The twins
pass the gate (McNemar p < 0.001) but rank no better than the originals
(`rq00_task_reformulation/reformulations_gate.py` carries every headline reading with
and without them); English alone is a weak single-language proxy of the
multilingual decision (0.61 at 1B against 0.62–0.67 for every other panel
language but Japanese, 0.55) and the panel macro is the safest from
350M up (`rq06_language_transfer/language_panel.py`).

**README rules.** `analysis/RULES.md` ends with the README rules: one README
per level (`analysis/README.md` for the RQs, one per `rqNN_*/`, none under a
pool folder), the current sweep first and other sweeps in a final
"Extensions from other sweeps" section, every rq02-family figure stating its
DA kind / filter / pair set / gate pool, storyline order with cross-links,
Key findings and Follow-ups bullets after every figure, a GitHub link on
`main` after every figure, auto blocks untouched, the snapshot date stated.
A session that edits a README follows them.

**Shared helpers.** `analysis/utils.py` also carries the ladder-frame helpers
the ladder-frame scripts (rq00 curves, rq01, rq03, rq05, rq06) use — `ladder_frame` (the pool plus `frac`), `finals`,
`at_fraction`, `trained_bpb_tasks`, `size_order`, `NON_EMB`, `GRID_SEED` — and
`analysis/style.py` is the one palette (`documents/figures/style.py` re-exports
it). `analysis/grids.py` draws every per-benchmark / per-language figure: one
long figure with a subplot per benchmark (BPB first, then alphabetical) or per
language, never one file per page; each folder's `panels.py` feeds it that
folder's tables and also writes the RQ's one-page `highlights.png`. Its
conventions are the figures' contract: a CSV of the same name next to every
PNG (`<name>.csv` for `<name>_by_benchmark.png` / `_by_language.png`), white =
no value, grey = filtered out by the above-random gate (`grids.mark_gated`,
never drop the gated rows before drawing), a line under the title saying how
a cell is computed, and points along a run as Chinchilla multiples (1C–5C,
`grids.chinchilla`), not as a share of the run. The gate is
`above_random.above_chance`: a run's accuracy over the task's `n_items`
(tasks.json, `derive_task_options.py`) has a Wilson 95 % lower bound, and a
(task, size) cell is above random when at least `MIN_SHARE` (half) of the
size's runs clear chance with it — no fixed margin. `tests/` (`python -m unittest discover -s tests`) pins the
early-and-small grid of rq02 (its 100 % = 5C column is DA-size) and, in
`test_metrics.py`, the
SNR definition and the decision-accuracy kernel, including its one departure
from upstream (ties, below).

**Task metadata** comes from `configs/tasks.json` first: `assign_language`,
`benchmark_family`, `_is_parent_task` and the gate's option counts
(`above_random.task_n_options`) read the registered task's `language`,
`benchmark` and `n_options`; the token-parsing fallbacks only serve names the
36-sweep parquet carries unregistered (subject facets, standalone English
tasks). Registered tasks are per-language evaluations by construction, except
the `multi`-tagged aggregates (`include_base_44`), which are not parents.

---

## Models in scope

`configs/models.json` is the registry (read via `src/evals/scripts/utils/configs.py`).
`sync_models_json.py` writes one entry per grid cell — every ladder, every
scheme, every seed — with `params`, `n_non_emb`, `d_model`, `vocab_size`
(the FLOPs convention) and the per-size save grid. The pools:

```
predictivity               seed 1904, every ladder and data build: the grid seed, every design (headline; the gate)
predictivity_seeds         every seed, every cell (64/313 at the 175M/600M ×3 cells, 28/1797 at the 1B ×3 cells)
predictivity_seeds_train   the replicate seeds 64, 313, 28, 1797 (a seed filter only)
predictivity_seeds_test    seed 1904 on exactly the train split's cells (`cells_of`, never a hand-kept list)
seeds_*, custom_swissai_hf, external   the 36-sweep + externals (parquet loader)
```

Four pools since 2026-10-05 (analysis/RULES.md, Definitions;
plan/decision_accuracy.md §9). Until then the headline pool held schemes A/B
only and two more pools carried the rest (every build at seed 1904, and every
cell; their names are in §9); their output folders are orphans the refresh
lists (`RETIRED_POOLS` in `scripts/refresh_analysis.sh`, rule 17). The
headline pool keeps every build because L1, L2 and T = 3 have too few pairs
without them, and every pool is gated with `predictivity`'s mask.

The `snr` section of models.json is global: `small_sizes` 90M–1B,
`target_size` 1.7B (the reference of every question; rq07 alone pins 1B, the
largest rung DataDecide has; L2 ZH and ES reach 1.7B too since 2026-09-26), `da_early_fracs` the nine
evaluated tenths before the final, `noise_window` 0.2, `noise_grid` 20,
`min_pairs` 3, `min_lang_tasks` 3 (lowered from 5 on 2026-09-20: it was the
binding constraint on rq04's per-language panel, 6 languages against 17, and
it never bought significance — RULES.md "Why three tasks per language"),
`size_buckets` (singleton buckets for our sizes, pooled
buckets for the external models). The 36-sweep pools run with these values too, but they stop at 1B:
rerun today their canonical `decision_acc_size_<s>` columns (→ 1.7B) would be
empty and only the `_to_1B` scaling pairs would carry DA-size, so their
committed outputs are the 1B-reference ones and are not regenerated. Sizes and cells with no information yet
(L15 at 1.7B) are kept as white cells, not dropped from the grids. **Do not drop `da_early_fracs` / `size_buckets` /
`noise_window` / `noise_grid` / `min_pairs` / `min_lang_tasks`** (commit 56c806d dropped two of
them, and `analysis/utils.py` fails at import without them).

- **size** = `90M`…`1.7B` (the ladder, each rung at its own batch), `175M`…`1B` (36-sweep), native sizes
  for externals; **bucket** = `size_bucket(size)`.
- **family** = cross-size identity (`lm-L8-deep-seed1904` /
  `apertus-fwEdu30-fw270-seed1904`), attached at load; DA groups on it so the
  same design variant at two sizes is one pair.
- **seed** is a separate model in the signal pool of `predictivity_seeds`
  ("the same model measured twice" — ladder_report.md); the headline pool is
  seed 1904 only, and rq03 turns the replicates into a seed-noise column.

---

## Legacy inputs (36-sweep and external models)

`snr/download/apertus.py` reads the **local parquet** of the
`multilingual-snr/multilingual-snr-eval-results` HF dataset
(`$SNR_MULTILINGUAL_DATA_DIR`, default `<DATA_DIR>/multilingual_snr/data/`;
splits `pretraining_custom`, `pretraining_a06`, `reference_hf`, `posttraining`,
`distillation`), built on the cluster by `src/evals/scripts/build_hf_dataset.py`
from the eval_logs tree with `configs/models.json` for size/params/family/tokens.
`tokens` and `compute` are columns there (`compute = 6 × flops_params × tokens`,
with a `flops_basis` column saying whether the count is the ladder convention or
an external model's declared total). `_read_parquet` keeps the SNR columns,
strips the `-fwY` mix complement and numeric-size-sorts.

---

## Outputs

Each RQ writes next to its script: `analysis/<rq>/<stage>/<pool>/`. The
per-task tables are the persisted truth (`rq02/.../da_all_per_task_both_axes.csv`,
`rq03/.../snr_variants_per_task.csv`); every figure and README block is
derived from them. `*.csv` / `*.png` under this directory are git-LFS
tracked (`.gitattributes`): commit regenerated results with `git lfs`
installed, and never commit outputs produced from a fixture. Every CSV is
written at twelve significant digits (`analysis/__init__.py` sets pandas'
`to_csv` default), so a re-run on another machine no longer rewrites a
table whose numbers did not change.

---

## Cluster gotchas

- **Login node:** `clariden-ln003`. System Python is 3.6 — use a recent
  env (`miniconda3/envs/snr` or similar) when running this; the upstream
  `pyproject.toml` requires Python ≥ 3.9.
- **No outbound internet from compute nodes.** If you need to call
  `pull_predictions_from_hf` (only used for the upstream DataDecide /
  OLMo path, not Apertus), do it from the login node.
- **`/iopsstor/scratch` is the work tree.** On the cluster, this repo and
  the eval_logs that `build_hf_dataset.py` reads both live there. The
  signal-and-noise analysis itself usually runs locally on the Mac off
  the downloaded parquet.

---

## Relationship to the other packages

| Package | Path | Role |
|---|---|---|
| `signal-and-noise` (this) | `src/signal-and-noise` | SNR / decision-accuracy compute + plotting |
| `evals` | `src/evals` | eval jobs, `eval_logs`, `score_bpb.py`, W&B push, the published parquet |
| `pretrain` | `src/pretrain` | the launcher, the auto-eval watchers, `ladder_report.py` |

Flow (ladder): `pretrain/launch_trainings.py` → checkpoints →
`auto_evals_*.py` converts + evaluates every 2nd saved checkpoint, `score_bpb.py`
scores every one → `ladder_report.py --plot --publish --push-hf` →
`msnr-data/ladder-report` → `snr/download/ladder.py` → `run_all_predictivity.sh`.

---

## Hard-won bug history (don't reintroduce)

These are non-obvious gotchas that broke something in the past and are
not derivable by reading the code; some are cross-file invariants. If
you're modifying the multilingual / variant pipelines, scan this list
before editing.

### 1. `_is_language_aggregate` filter must accept 3- and 4-trailing-token forms
`analysis/rq08_subset_selection/smooth_subtasks.py:_is_language_aggregate` was originally
`<family>_<lang>` or `<family>_<lang>_<script>` only, with a hard-coded
ISO 15924 script list. That silently dropped:

- `<family>_<lang>_<format>` — every `truthfulqa_<lang>_mc1`. The whole
  multilingual TruthfulQA family (7 langs) disappeared from Case 1
  before the fix.
- `<family>_<lang>_<script>_<extra>` —
  `global_piqa_completions_spa_latn_spai` (3 trailing tokens). PIQA had
  10 langs instead of 11 before the fix.

The fix replaces the script-only allowlist with `_TRAILING_OK = {
script codes ∪ lm-eval format suffixes (mc1, mc2) }` and requires
*every* trailing token to be in that set. Subject facets like
`global_mmlu_ar_anatomy` are still correctly rejected.

If you add a new family with non-standard trailing tokens (e.g. a new
`*_mc3` format), extend `_TRAILING_OK`, not the parser.

### 2. Numeric size sort, not lexicographic
`snr/download/apertus.py:_size_key` maps `175M → 0.175`, `1B → 1.0`,
`7B → 7.0`. Both `_read_parquet` and `load_all_eval_results` sort on
this. Lexicographic string sort gives `['175M', '1B', '350M', '600M']`,
which silently breaks any plot that lays sizes left-to-right by index.
If you add a sort elsewhere, use `_size_key`.

### 3. Parent-only task filter in variant analysis
The HF parquet ships per-(lang, subject) facets like
`global_mmlu_full_ar_anatomy` alongside the per-language aggregate
`global_mmlu_full_ar`. The original cluster pipeline used
`aggregate_parents` to fold children into parents and drop them, so
its variant CSV was 104 rows. After the parquet migration,
`run_apertus_snr_variants.py` was iterating over both forms and
emitted 819 rows.

The downstream impact was on per-language Pearson r: ~57 subject
facets per language are statistical replicates of the same parent
ckpt-trajectory, so they ~6×-weighted whichever variant tracked the
subject decomposition (mpd) over the variant that tracked the
across-benchmarks signal — flipping the global "best variant" answer.

The fix is `_is_parent_task` in `run_apertus_snr_variants.py`,
mirroring `aggregate_parents` semantics:
- keep tasks in `_ENGLISH_ONLY_TASKS` (mmlu, hellaswag, …)
- keep tasks where `_is_language_aggregate(task, family)` is True
- drop everything else

The helper imports `_is_language_aggregate` from `smooth_subtasks.py`,
so the filter is shared. **Whenever you load the parquet for variant
analysis, apply this filter** — never iterate raw parquet rows.

### 4. `data_noise` is cross-mix, not per-mix step std
`run_apertus_snr_variants.py:data_noise` was originally per-mix step
std. It must be the cross-mix std of per-mix FINAL scores (the same
quantity used elsewhere as "across-corpora dispersion at the latest
ckpt"). Only `rel_std_snr` reads `data_noise`, but it's the canonical
SNR variant — under the bad definition every `rel_std` cell collapsed
to ~1.0 (signal == noise) and `rel_std`'s rank-correlation vs DA
moved from -0.017 (rank 22) to +0.170 (rank 14, alongside
`rel_dispersion` and `iqr`).

### 5. Rank variants by signed Pearson r, not R²
`analyze_snr_variants.py` ranks variants for the per-language tables.
**Use signed Pearson r descending**, not R². R² conflates +0.5 with
-0.5; ranking by R² placed anti-signals (`projection r=-0.08`,
`tukey r=-0.12`) high in the per-language tables. Now those correctly
sit at the bottom; `mpd` / `dispersion` / `range` / `quartile_deviation`
tie at the top with r=+0.244.

### 6. Skip per-language fits with n < 5 valid points
`config_snr_ax` divides by `n-2` for the confidence band. With n=2..4,
quantized decision accuracy produces meaningless fits. `analyze_snr_
variants.py` skips per-language figures when every size has <5 valid
`(snr, decision_acc)` points and raises the in-panel fit-line
threshold to `n>=5`. Affected langs in the current corpus: de, fr, th
(skipped with a log message).

### 7. Sparse-mix gate: drop sparse mixes, not whole tasks
`compute_snr_small_scale`, `_per_sample_snr`, and
`_variance_prefilter_mask` all share a "drop mixes with <2 ckpts"
gate (`_drop_sparse_mixes` in `smooth_subtasks_per_sample.py`).
Without the gate, a single sparse mix would reject the entire
(task, size) cell. Recovered 8 tasks (truthfulqa_{ar,es,eu,hi,ru,vi,zh}
_mc1 and global_piqa_completions_spa_latn_spai) plus 395 newly-finite
cells in pre-existing tasks. **No values changed on previously-finite
cells** — the gate only affects what gets emitted, not how it's
computed.

### 8. `compute_ckpt_decision_accuracy` requires exact-step matching
The function compares (early_step, late_step) pairs across mixes; if
any mix is missing the exact early step, that pair is silently
NaN-filled. Behavior is documented in the docstring; a one-shot
warning per `(size, early_step, mix)` fires when an early row is
missing for a mix. Currently 35 unique missing-cell warnings on the
real corpus, all from task-specific eval-cadence gaps (paws_*, etc).

If you change the eval cadence, expect more warnings and possibly
more NaN cells in `da_ckpt` views.

### 9. `top_benchmarks_per_language` size column is parametric
`analysis/rq04_surrogates/snr_definition_postprocess.py:top_benchmarks_per_language`
used to hardcode `da_size_col = "decision_acc_size_600M"`. Now it
follows the `size` arg (`f"decision_acc_size_{size}"`). At the default
`size` (the reference, 1.7B) the column is NaN by definition — DA-size is `small_size →
target`, so no DA-size exists for the target itself. Don't "fix" the
NaN by reverting to a hardcoded smaller size; it would mix two
different definitions in the same table.

### 10. AllenAI driver `_canonical_seed` for multi-seed corpora
For datasets with multiple seeds (DataDecide), `_canonical_seed` in
`build_allenai_variants.py` picks the most-common seed before the
SNR computation. The Apertus driver no longer needs this: each Apertus
seed is a **distinct model** in `configs/models.json`, and DA groups
on the `family` column (which strips only the size token, not the
seed). So `apertus-…-seed28` and `apertus-…-seed1797` are separate
families and the multi-seed interleaving this guard protects against
can't happen on the Apertus side. The guard is still live for the
AllenAI `random-seeds` split — don't remove it without re-checking
that path.

### 11. The gate must not NaN cells that have no chance level
`run_apertus_snr_variants.py` used to keep only `(task, size)` cells whose
above-random mask was 1; a task with no option count (per-language BPB, the
generative LAMBADA) has a NaN mask and was silently dropped from every SNR
column. The gate now removes only cells whose mask is **0** (at chance).
`mask == 0` on an Int64 mask yields `<NA>` where the mask is NA — index with
`.fillna(False)`, or pandas refuses the boolean indexer.

### 12. Reference size while the big rungs train
`snr_definition_postprocess.top_benchmarks_per_language`, rq09's `SNR_COL`
and `make_figures._ref_cols` read the configured `target_size` when its SNR
columns exist and fall back to the largest bucket in the CSV otherwise —
the ladder is analysed while 1B/1.7B are still training. The fallback is
printed / carried in a `size` column; don't hardcode `_1B` again.

### 13. `pretrain.ladder_report` is importable, but only through `src/`
rq01 and rq05 reuse `_fit` and `NON_EMB` from `src/pretrain/ladder_report.py`. The
module inserts its own directory on `sys.path` to import `pretrain_progress`
→ `launch_trainings`, which read `configs/hf_wandb.json` at import; nothing
heavier happens at import time (matplotlib is lazy). Import it as
`pretrain.ladder_report` with `src/` on the path, as `analysis/utils.py`
already arranges.


### 14. A save interval need not divide the run: grid membership is by tolerance
`lm-1B-L8-deep-seed1904` saves every 1,143 iterations against a 45,740 target
(the interval of the 45,720-target cells), so `iter * n % target == 0` put
none of its checkpoints on the shared grid and `require_final` (last ≥ target)
dropped every series: one 1B family silently missing from every DA and SNR
table. `snr/download/ladder.py` now takes the nearest grid point within
`GRID_TOL = 0.5 %` of the run and accepts a final save within the same
tolerance. Any new cell with an odd interval is covered; a cell more than
0.5 % short of its target is still (correctly) incomplete.

### 15. Population rules live in the loader, not in each script
The September 2026 review found subject facets back in `effect_vs_noise`
(bug #3 again, 81 % of its rows), untrained languages in most pools, `multi`
counted as a language, and one-pair DA cells in means. A rule enforced in
one script is lost in the next, so `analysis.utils.build_snr_pool` applies
`parents_only` and `trained_only` to every ladder pool (opt-outs
`facets=True` for rq08, `untrained=True` for rq06 and the gate), the rq02
kernels apply `MIN_PAIRS`, and `analysis/check_rules.py` fails the pipeline
when a table on disk breaks a rule. Add a new rule to `analysis/RULES.md`,
implement it in the shared layer, and teach the checker — never in a single
rqNN script.

### 16. A figure drawn before its input is a stale figure with a fresh timestamp
On 2026-09-23 the rq00 panels (`first_size_above_random`, `highlights`) were
drawn at 02:32 and the gate mask rewritten at 02:41 by a later step: 649
cells on disk against 775 recomputed, and nothing complained. The driver now
runs each RQ's panels right after the table they read (RQ order), and
`check_rules.py` cannot see this class of error — when a table is
regenerated by hand, regenerate the panels that read it in the same breath.
Same family: `scale_convergence.py --langs L8` once wrote its three `--by`
groupings to ONE stem, so the per-L L8 figure on disk was the transformation
figure; `stem_for` now carries `by`, and the driver passes `--by L`.

### 17. Filtering on the quantity drawn
Every `above_*` variant keeps the tasks whose DA cleared a cut and then
plots DA on them; the rise it shows is partly the cut (passers 0.80 against
0.55 for the rest at 1B). `reliable_tasks.py`'s `late` reduction chooses no
cell by its value but still selects tasks by it. Quote the unfiltered
figure (`scale_convergence_da_size_multi_axes.png`, `early_small_da_goal_multi_axes`) beside any filtered
one, and never call a filtered figure "free of selection bias".
---

## Legacy code (upstream DataDecide / OLMo path)

Imported by the multilingual pipeline: `snr/constants/__init__.py`
(`DATA_DIR`, `PLOT_DIR`; it pulls `constants/plot.py` and `constants/tasks.py`
with it), `snr/dataloader.py` (`get_slice`), `snr/metrics.py`,
`snr/snr_variants.py`, `snr/plot.py::config_snr_ax`,
`snr/download/{apertus,ladder,hf}.py`, `allenai_analysis/plotting/datadecide.py::plot_task_curves`.

Not imported by anything we run: `snr/ladder_wrapper.py` (needs the
`olmo-ladder` `scaling`/`fitting` packages — the paper's two-step scaling
law), `snr/metaanalysis.py`, `snr/mask_analysis.py` (instance-level IRT
masks), `snr/stats.py` (total variation / monotonicity of training curves),
`snr/snr_simple.py` (the paper's table driver; `compute_snr_small_scale`
is quoted by rq08's docstring only), `snr/autobencher/`, `snr/scripts/`,
`snr/constants/{datadecide,ladder,ladder_config.json,models,signal,smooth}.py`,
`allenai_analysis/*.ipynb` (LFS pointers) and `allenai_analysis/plotting/scaling.py`,
`analysis/rq08_subset_selection/per_sample/` (cluster-only per-item outputs
of the 36-sweep), `posttraining.ipynb`, `notebook_guidelines.md`,
`run_all_pretraining.sh` (36-sweep driver). See the root README's
"Legacy code" for the removal proposal; nothing is deleted without the
owner's call. (The pre-refactor `INSTRUCTIONS.md` / `PARALLEL_SESSIONS.md` /
`ANALYSIS_new_vs_previous.md` notes were folded into the RQ READMEs and
removed on 2026-09-23.)

---

## When upstream changes

This repo tracks `allenai/signal-and-noise`: `snr/` is the subtree merge of
upstream commit `f70bfcc` (our `a76ed63`). **Nothing under `snr/` is edited
for our analyses — our code lives in `analysis/`** — so that our numbers stay
comparable with the paper's. Verified against upstream `48fbb34` on
2026-09-16, the complete list of differences is:

- `snr/metrics.py` — `decision_acc_fast` compares ties by sign (upstream's
  `>` made the value depend on the listing order); the upstream kernel is
  kept as `decision_acc_fast_upstream`. Reason and measured effect: the
  function's docstring and `analysis/rq02_decision_accuracy/README.md`.
- `snr/snr_simple.py` — `target_size`/`target_step` parameters (latest step
  when `None`), lazy import of olmo-ladder, jagged last-5 windows, a
  `DEFAULT_TASKS` list. The jagged tolerance is moot on the ladder (every
  cell saves ≥ 20 checkpoints and ≥ 10 are evaluated).
- `snr/constants/__init__.py` — `DATA_DIR`/`PLOT_DIR` paths, no auto-mkdir.
- `snr/plot.py` — one added function, `plot_snr_da_grid`.
- `snr/download/apertus.py`, `snr/download/ladder.py` — our loaders (new files).

Re-check with `diff -rq <upstream clone>/snr src/signal-and-noise/snr`.
When pulling upstream, the local additions to watch for are:

- `analysis/` (the whole per-RQ layout, `utils.py`, `autodoc.py`, `paths.py`)
- `snr/download/apertus.py` and `snr/download/ladder.py` (local-only loaders)
- The lazy import of `run_ladder` inside `compute_scaling_law_error`
  (`snr/snr_simple.py`) — done so the Apertus path doesn't need
  `olmo-ladder` installed. If upstream re-imports it at module top, the
  Apertus run will fail with a missing-dependency error.
- The jagged-array tolerance in `compute_snr_small_scale`
  (`snr/snr_simple.py`) for half-trained mixes.

Re-apply those if a merge undoes them.
