#!/usr/bin/env python3
"""
Launch predictivity-sweep training jobs on CSCS (sbatch) or Azure ML (az ml).

The grid (see plan/small-to-large-predictivity-training-plan.md):

  * size — the 7-rung ladder (90M..3B) shared by the reviewed hyperparams
           files; --arch / --activation / --optimizer pick the ladder, one
           reviewed hyperparams file each: deep (the baseline), shallow
           (--arch shallow, the model-depth level), swiglu (--activation
           swiglu, scheme A at L in {8, 15, 30} — deep's shape at a matched
           parameter count) or muon (--optimizer muon, the same settings —
           deep's shape and LR with Muon instead of AdEMAMix). A rung is
           trained in a ladder only if that ladder's file defines it AND the
           scheme plans it there (ladders_for): 3B is deep only, and swiglu
           and muon run at three settings, not six.
  * L    — language setting in {1, 2, 8, 15, 30, 50, 100}: English + L-1
           FineWeb-2 languages. Every size trains at every setting except 3B,
           the extrapolation check, which trains at L in {8, 15} only
           (SIZE_LANG_SETTINGS).
  * scheme — the data build (DATA_SCHEMES, selected with --scheme): A is the
           resource-ranked T=1 baseline; AT3 is the same lists at T=3 and
           supplies the temperature intervention at L15, L30 and L50, which
           exists ONLY at T=3; B is diversity-first at L in {8, 15, 30};
           ZH and ES swap L2's Russian for Chinese / Spanish.
  * seed — 1904 by default; three seeds on the columns the plan marks x3, and
           the triple differs by size — (64, 313, 1904) at 175M and 600M for
           L in {1, 2, 50}, (28, 1797, 1904) at 1B for L in {1, 2, 30}
           (see SEED_TRIPLES), and deep only.

Each run trains its size's own budget D(N) = 5 x Chinchilla = 100 x N on the
fixed 50/50 English (DCLM) + FineWeb-2 mix (L=1 is 100% English), blended at
training time from the pre-built datasets (data/build_data_mixtures.py).

Both platforms run the SAME training logic: this script builds one env-var
dict per cell and hands it to megatron_args.sh through a thin platform
wrapper — launch_pretraining_cscs.sh (sbatch --export) or
launch_pretraining_azure.sh (az ml job create --set, via
azure/jobs/pretrain.yml). Azure placement is by size: <=600M on the Spain
low-priority pool, 1B/1.7B on the UK Spot pool.

IDEMPOTENT — re-running is always safe, there is no separate resume script:
  * a cell whose target checkpoint is already on disk is skipped ("done");
  * a cell with a queued/running job is skipped;
  * a partially-trained cell is resubmitted as a RESUME (--save/--load point
    at the same dir): on CSCS the remaining iters size the walltime and a
    stale latest_checkpointed_iteration.txt marker is rewound to the last
    valid checkpoint first; on Azure resubmitting simply continues.
  * a corrupt cell (iter dirs on disk but none loadable) is skipped with a
    warning — cleanup is always a human decision.
(Azure done-detection would need a blob listing per cell, so only the
active-job check runs there; resubmitting a finished cell is a no-op run —
Megatron loads the final checkpoint and exits at --train-iters.)

Usage:
    python launch_trainings.py cscs  [--data_dir DIR] [--time HH:MM:SS]
                                     [--account ACCT] [--dependency DEP]
                                     [--training-steps N] [--test] [filters]
    python launch_trainings.py azure [filters]        # `source azure/env.sh` first

Filters (both platforms): --arch {deep,shallow}, --activation {xielu,swiglu},
--optimizer {ademamix,muon}, --scheme {A,AT3,B,ZH,ES,DCLMP,FWEB},
--size 350M[,175M,...], --langs L, --seed N, --dry-run.

Diagnostic overrides (CSCS only). Each needs a --size/--langs/--seed filter,
turns the auto-eval watcher off and forces a diag- run name, so no grid cell
is ever touched (see plan/90M-rung-anomaly.md):
  --lr LR                    peak LR instead of the per-size 6ND value
  --ademamix-beta3-factor F  beta3 = 1 - 1/(F x iters): the slow-EMA memory
                             at F of the run instead of a fixed 0.9999
  --gbs N                    global batch size at the SAME token budget —
                             iters, warmup and decay scale by 504/N (N must
                             divide 504), and the name gains its token count
                             (e.g. -gbs84-tok9.29B) so it can never resume the
                             step-matched gbs252/gbs84 runs of 2026-09-09,
                             which saw 1/2 and 1/6 of the tokens

Examples:
    # the scheme-A ladder
    python3.11 pretrain/launch_trainings.py cscs --dry-run
    # three sizes, all L
    python3.11 pretrain/launch_trainings.py cscs --size 175M,350M,600M
    python3.11 pretrain/launch_trainings.py azure --size 1.7B --langs 30
    # monolingual anchors on Azure
    python3.11 pretrain/launch_trainings.py azure --langs 1
    # depth intervention
    python3.11 pretrain/launch_trainings.py cscs --arch shallow --dry-run
    # activation intervention
    python3.11 pretrain/launch_trainings.py cscs --activation swiglu --dry-run
    # optimizer intervention
    python3.11 pretrain/launch_trainings.py cscs --optimizer muon --dry-run
    # diversity-first lists
    python3.11 pretrain/launch_trainings.py cscs --scheme B --langs 8
    # T=3: L15, L30 and L50
    python3.11 pretrain/launch_trainings.py cscs --scheme AT3
    # L2 with Chinese
    python3.11 pretrain/launch_trainings.py cscs --scheme ZH
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

# .resolve() before .parent: imported through a relative sys.path entry
# (`sys.path.insert(0, '../pretrain')` from src/evals, the documented way to
# build a TASKS list) __file__ keeps the '..', so SCRIPT_DIR.parent.parent
# below lands on src/evals instead of the repo root and every config read
# fails with a path that looks nothing like the mistake.
SCRIPT_DIR = Path(__file__).resolve().parent

# The ladders: one trained model configuration each — one reviewed
# hyperparams file, and the token its cells carry in their names (kept as
# named on disk: checkpoints, W&B runs, models.json keys and HF dirs all exist
# under `lm-...-swiglu-seed1904`). Deep is the baseline; the others each move
# exactly ONE design level away from it: shallow the depth (width/depth 128 vs
# 64), swiglu the activation (2026-10-03, deep's shape at a matched parameter
# count — hyperparams/find_hyperparams_swiglu.py), muon the optimizer
# (2026-10-08, deep's file with Muon on the hidden matrices instead of
# AdEMAMix — hyperparams_muon.json).
#
# A ladder is therefore not one axis: a (deep, shallow) pair is an ARCH decision
# and a (deep, swiglu) pair an ACTIVATION one, so the analysis reads the levels
# (LADDERS below, analysis/utils.design_axes), never the token. Pooling them
# would report a depth decision three times over and call it an architecture
# effect.
HYPERPARAMS = {
    "deep": SCRIPT_DIR / "hyperparams" / "hyperparams_deep.json",
    "shallow": SCRIPT_DIR / "hyperparams" / "hyperparams_shallow.json",
    "swiglu": SCRIPT_DIR / "hyperparams" / "hyperparams_swiglu.json",
    "muon": SCRIPT_DIR / "hyperparams" / "hyperparams_muon.json",
}

# Each ladder's design levels, one intervention axis each: `arch` is the depth
# its hyperparams file describes; `activation` and `optimizer` are what
# megatron_args.sh must be told, and are emitted into the cell env ONLY when
# they differ from the baseline, so a deep or shallow cell's env dict stays
# byte-identical to what the trained cells used.
#
# The muon level runs upstream Megatron's Muon, ported into the shared checkout
# (patches/optimizer_muon.py and the three files beside it): Muon on the 2D
# hidden weights, Adam on embeddings/output/norms, no distributed optimizer
# (megatron_args.sh drops it for muon). Its one non-default setting,
# MUON_EXTRA_SCALE_FACTOR, comes from the ladder's hyperparams file (cell_env).
LADDERS = {
    "deep":    dict(arch="deep",    activation="xielu",  optimizer="ademamix"),
    "shallow": dict(arch="shallow", activation="xielu",  optimizer="ademamix"),
    "swiglu":  dict(arch="deep",    activation="swiglu", optimizer="ademamix"),
    "muon":    dict(arch="deep",    activation="xielu",  optimizer="muon"),
}
BASELINE_LADDER = "deep"


def ladder_of(arch: str, activation: str, optimizer: str) -> str:
    """The ladder that trains these levels; ValueError when none does."""
    levels = dict(arch=arch, activation=activation, optimizer=optimizer)
    for ladder, v in LADDERS.items():
        if v == levels:
            return ladder
    raise ValueError(f"no ladder trains {arch} + {activation} + {optimizer} "
                     f"(ladders: {', '.join(LADDERS)})")

# W&B project for this sweep — single source of truth is configs/hf_wandb.json.
# The entity is the constant "mariagrandury-epflnlp", hardcoded in
# megatron_args.sh (the shared training-argument file).
PROJECT_NAME = json.loads(
    (SCRIPT_DIR.parent.parent / "configs" / "hf_wandb.json").read_text()
)["wandb"]["project"]

# Tokenizer that produced the .bin token IDs (data/build_data_mixtures.py
# default). Must match at train time or the vocab/EOD ids won't line up.
TOKENIZER_MODEL = "swiss-ai/Apertus-70B-2509"

# --- Platform endpoints ------------------------------------------------------

CSCS_SUBMIT_SCRIPT = SCRIPT_DIR / "launch_pretraining_cscs.sh"
# Where training READS english_dclm.* and fineweb_L*.* — override with
# --data_dir. This MUST be an iopsstor path, not the capstor master copy:
# Megatron memmaps the .bin files and reads shuffled (= random access), which
# is capstor's worst case. Measured on identical copies of the same file,
# 112 KB random reads: capstor median 13.5 ms / p99 166 ms / max 433 ms vs
# iopsstor 0.5 ms / 5 ms / 13 ms — ~28x on the median and up to 200x on the
# tail, single-process, before the contention of 12-84 ranks x 4 workers.
# Training off capstor made iterations swing 838 -> 6059 ms at random (see
# CLAUDE.md "The capstor dataloader stall"). capstor stays the durable master
# (iopsstor is purged ~30 days); data/launch_builds.sh writes there and the
# copy is staged here for training.
CSCS_DEFAULT_DATA_DIR = "/iopsstor/scratch/cscs/mariagrandury/data"
# Where data/launch_builds.sh stages the rebuilds of the builds the grid
# outgrew: the same layout, FineWeb-2 prefixes only. 92B for the settings the
# 1.7B row gained (A-L15, A-L50, B-L15); 165B for the settings the 3B
# rung trains (A at L8/L15/L30/L50, B at L8/L15 — a 3B draws 150B from the
# multilingual half; B-L30's 165B build is staged but no cell reads it).
# fineweb_source tries them in this order, smallest first, so a cell keeps
# the smallest copy that covers its draw.
CSCS_REBUILD_DATA_DIR = "/iopsstor/scratch/cscs/mariagrandury/data-92B"
CSCS_REBUILD_DATA_DIRS = (CSCS_REBUILD_DATA_DIR,
                          "/iopsstor/scratch/cscs/mariagrandury/data-165B")

# The auto-eval watcher's stdout/stderr. Under the cluster log tree with every
# other generated log, NOT next to the source: it is an append-only file the
# launcher opens on every run, and in the repo it just shows up as untracked
# noise (or, worse, gets committed).
AUTO_EVAL_LOGS = Path(
    "/iopsstor/scratch/cscs/mariagrandury/data-mix-small/Megatron-LM/logs/auto_evals")

AZURE_JOB_YML = SCRIPT_DIR / "azure" / "jobs" / "pretrain.yml"
DATASTORE = "azureml://datastores/workspaceblobstore/paths/predictivity"
ND_SIZES = {"1B", "1.7B", "3B"}  # the 8xH100 pool; everything else runs on the
                          # Spain economy pool. Moved UK South -> Canada
                          # Central 2026-08-26 (meters + the already-granted
                          # low-priority allowance; see azure/env.sh).

# --- Grid definition (edit these to change the sweep) ------------------------

LANG_SETTINGS = [1, 2, 8, 15, 30, 50]   # L100 dropped 2026-09-20 (plan/l100_data_mixture.md)
EN_SHARE = 50  # fixed English share for the multilingual (L >= 2) settings

# The ladder, small -> large. The order is load-bearing: a scheme's
# per-setting size cap below means "this rung and every rung under it".
LADDER = ["90M", "175M", "350M", "600M", "1B", "1.7B", "3B"]
# The sizes the eval watcher and the eval-progress views cover: the whole
# ladder. 90M was off it from 2026-09-18 (nine of its ten batch-504 runs
# diverged, plan/90M-rung-anomaly.md) until the rung was retrained at its own
# batch (GBS_BY_SIZE, 2026-09-23); the old runs stay on disk and `on_grid`
# keeps them out of the report and the analyses (2026-09-25).
EVAL_SIZES = list(LADDER)

# Which language settings each size trains at. Every size covers every
# setting — the 1.7B row gained L=15 and L=50 on 2026-09-10 — except the 3B,
# added 2026-09-19 as the extrapolation check above the 1.7B reference: the
# paper's DA-across-size question is asked on benchmarks, and a 3B cell costs
# ~1,630 node-hours (measured 2026-09-22), so the rung covers only the
# settings that earn it (plan/3b_models.md). Deep only (ladders_for), seed
# 1904 only (SEED_TRIPLES has no 3B).
SIZE_LANG_SETTINGS = {size: LANG_SETTINGS for size in LADDER}
# The 3B rung: L8 and L15 since 2026-09-19, L30 and L50 added 2026-09-30.
# WHY the extra two: the finished 2x2 (A/B at L8/L15) yields only 2 mono-axis
# pairs on `L` and 2 on `list`, and rule 5 needs 3 — so NO design axis is
# reportable at the 3B reference, and rq10 cannot answer its own question.
# A-L30 + B-L30 took `L` to 6 and `list` to 3, the minimum that clears both;
# A-L50 takes `L` to 9 and gives the top rung the full language range.
# A 165B T=1 build exhausts no language at either setting (the allocation is
# proportional: every language draws ~47% of its capacity). plan/3b_models.md.
# B-L30 was REMOVED from the grid on 2026-10-09 before it trained a step
# (scheme B's max_size below): the 3B rung is the six cells A-L8/L15/L30/L50
# and B-L8/L15, so `list` is back to 2 pairs at the 3B reference.
SIZE_LANG_SETTINGS["3B"] = [8, 15, 30, 50]

# --- Data schemes -----------------------------------------------------------
#
# A data scheme is one build of the FineWeb-2 half: a language list plus a
# per-language sampling temperature. Scheme A (resource-ranked, T=1) is the
# baseline and carries no name label; every other scheme gets its own build
# directory and its own label, so two schemes can never collide in a
# checkpoint dir, a W&B run id or a models.json entry.
#
#   label     appended to the cell name (empty for the baseline)
#   subdir    directory under --data_dir holding this scheme's fineweb_L*
#   langs     the L settings where the scheme defines data at all
#   max_size  per-setting cap on the ladder; absent = the full ladder
#   temp      sampling temperature for the per-language allocation (T = 1/alpha)
#   letter    the ANALYSIS's data scheme: the recipe the build implements at
#             its L (A the resource-ranked baseline, B and C the alternatives
#             at that L), with `temp` as the separate T axis. The build label
#             names cells and data dirs; analysis/RULES.md reads (letter, temp)
#             as the design levels: A and AT3 are A at T=1 and T=3; B, ZH (L2)
#             and DCLMP (L1) are B; ES (L2) and FWEB (L1) are C
#   sets      which language_sets_scheme<X>.json supplies its language lists
#   seeds     "grid" follows SEED_TRIPLES, "single" is seed 1904 only
#   ladders   the ladders (HYPERPARAMS) the scheme is trained in
#   english   the corpus the ENGLISH half is built from, when the scheme
#             varies it (the edu-filter axis at L=1). Absent = the DCLM-edu
#             corpus every other cell reads; data/launch_builds.sh gives a
#             scheme that sets it its own english build instead of a symlink
#             to the shared one
#   english_max_year  for an English corpus laid out one directory per Common
#             Crawl snapshot: ignore the crawls after this year
#   allow_undersized  cells that deliberately train on a build smaller than
#             the grid sizes, repeating data (see the ZH note below). Full
#             cell names, never a wildcard — the launcher is re-run to drive
#             the sweep, so an exception that lives only in a command line is
#             an exception that is re-decided by memory on every pass.
#
# L=100 is not in the grid (dropped 2026-09-20, plan/l100_data_mixture.md;
# it was planned as AT3 only). At T=1 the 99-language allocation gives the
# median language 90M tokens and the smallest 3.5M; flattening (T=3) lifts
# that to 373M / 14.5M but the tail is data-limited, so the T=3 build
# realizes 75.4B and the 1.7B would repeat it (1.11 epochs). On the L50 pair,
# tripling a tail language's tokens moved its share of above-chance tasks by
# ~4 points, so neither temperature makes the L100 tail measurable on
# benchmarks. The ladder ends at L50; the temperature intervention is read
# at L50 (built both ways, calibrating T=3 against the T=1 curve) and
# replicated at L15 and L30 where nothing is starved.
DATA_SCHEMES = {
    # The activation axis rides scheme A's data at three settings: L8, L15 and
    # L30, whose language lists nest, so every language L8 trains has the three
    # mono-axis pairs rule 5 needs. L1 was the first choice (2026-10-03) and was
    # dropped on 2026-10-05: English only, it left every non-English task with
    # two pairs, i.e. no activation reading at all (its 90M run stays on disk,
    # off the grid). `ladders_by_L` and not `ladders`, so no other setting
    # plans a swiglu cell; the replicate seeds stay deep-only via seeds_for.
    # The optimizer axis (muon, 2026-10-08) rides the same three settings for
    # the same reason.
    "A": dict(label="", subdir="", langs={1, 2, 8, 15, 30, 50},
              max_size={}, temp=1.0, letter="A", sets="A", seeds="grid",
              ladders=("deep", "shallow"),
              ladders_by_L={L: ("deep", "shallow", "swiglu", "muon") for L in (8, 15, 30)}),
    # AT3 runs the whole ladder at both settings: on the filtered subset a 92B
    # L50 build at T=3 realizes 87.1B (13 of 49 languages exhausted), enough
    # for the 83.6B a 1.7B draws (0.96 epochs) — decided 2026-09-10.
    # L15 and L30 (2026-09-20, plan/l100_data_mixture.md): the temperature
    # pair replicated where no language is starved (T=1 floors 1.2B / 343M
    # tokens) — deep only, 1.7B reference (no 3B), launched 1B and 1.7B first.
    "AT3": dict(label="-AT3", subdir="AT3", langs={15, 30, 50},
                # L50 capped 2026-09-30 with the same reason the other two
                # carry: AT3 is the temperature intervention read against the
                # 1.7B reference, and it was never planned above it. The cap is
                # explicit because the 3B rung now covers L50 — without it,
                # opening that setting would create an AT3 3B cell by accident.
                max_size={15: "1.7B", 30: "1.7B", 50: "1.7B"}, temp=3.0, letter="A", sets="A", seeds="single",
                ladders=("deep", "shallow"), ladders_by_L={15: ("deep",), 30: ("deep",)}),
    # B-L30 stops at the 1.7B reference: its 3B cell was planned 2026-09-30
    # and dropped 2026-10-09 with no checkpoint (its 165B build stays staged
    # in data-165B/schemeB). Without the cap the 3B rung's L30 opens it.
    "B": dict(label="-schemeB", subdir="schemeB", langs={8, 15, 30},
              max_size={30: "1.7B"}, temp=1.0, letter="B", sets="B", seeds="grid",
              ladders=("deep", "shallow")),
    # ZH and ES are the second-language intervention at L=2. Their ceiling is
    # the SOURCE, not the budget: the swiss-ai filtered subset holds 71.8B
    # tokens of Russian (scheme A's L2), 59.9B of Chinese and 23.4B of Spanish,
    # against the 83.6B a 1.7B draws and the 47.2B a 1B draws. So no L2 build
    # can feed a 1.7B without repeating — scheme A's own L2 build is 72.8B,
    # not 92B, for this reason, and its 1.7B already repeats 1.15x.
    # Chinese runs the full ladder (2026-09-20): it is what takes L2 at 1.7B
    # from two families to three — one DA pair to three, the minimum rule 5
    # accepts (analysis/RULES.md). Its build holds 52.0B, not the 59.9B of
    # Chinese there is (it was sized when ZH stopped at 1B), so the 1.7B cell
    # repeats 1.61x against the baseline's 1.15x and carries its own
    # `allow_undersized` entry (2026-09-21 — it had been a --allow-undersized
    # flag the operator retyped on every launcher pass, so the cell was
    # skipped on every pass anyone forgot): every other ZH rung reads that
    # same 52.0B file, and a 59.9B rebuild for the top rung alone would break
    # its own ladder.
    # ZH stops at the 1.7B reference: a 3B would draw 150B of Chinese against
    # the 59.9B there is (2.5 epochs), and nothing above the reference is read.
    "ZH": dict(label="-ZH", subdir="ZH", langs={2},
               max_size={2: "1.7B"}, temp=1.0, letter="B", sets="ZH", seeds="single",
               ladders=("deep",),
               allow_undersized=("lm-1.7B-L2-ZH-deep-seed1904",)),
    # BT3 — the scheme x temperature interaction — was registered 2026-09-21
    # and RETIRED 2026-09-23 without ever being trained. Its gate (the AT3
    # L15/L30 evals) opened on 09-22 and opened AGAINST it: with AT3 L15-deep
    # and L30-deep at the 1.7B reference the temperature axis already has four
    # mono-axis pairs (A vs AT3 at L15-deep, L30-deep, L50-deep, L50-shallow)
    # where MIN_PAIRS is three, so BT3 would have added a fifth pair to a
    # served axis rather than unblock anything — at 28.8 h on 21 nodes for its
    # 1.7B alone. Removed from the registry rather than left deferred, because
    # a registered-but-unlaunched scheme is 6 cells of permanent "not started"
    # in every progress view and 6 models.json entries for runs that will
    # never exist.
    # ITS DATA BUILD IS NOT DELETED: BT3/fineweb_L30 (88.5B, built 2026-09-22
    # and staged) stays on disk. Nothing references it any more — build_status.sh
    # reads DATA_SCHEMES, so it stops listing it — and re-adding the entry
    # above is all that is needed to bring both back.
    # Spanish is the thinnest L2 source by far: the build realizes 23.9B, so
    # the 1.7B draws 83.6B = 3.51 epochs, against Russian's 1.15 and Chinese's
    # 1.61. Capped at the 1B rung on 2026-09-10 for exactly that reason;
    # UNCAPPED 2026-09-23. Two things changed the answer. The repetition sits
    # under the ~4-epoch point where the data-constrained scaling results find
    # repeated tokens still worth close to fresh ones, so the 1.7B's SCORE —
    # which is all decision accuracy reads — should land where a less-repeated
    # run would. And the cell buys the whole second-language axis: with ES at
    # the reference, L2 holds A, ZH and ES there, and the L2 data axis (`lang2` then, the scheme axis since 2026-10-05) goes from ONE
    # mono-axis pair to the three rule 5 needs, so that axis becomes
    # reportable for the first time.
    # The three epoch counts are NOT comparable, and that is the cost: record
    # 3.51x wherever L2-ES is compared with the other L2 schemes, because it is
    # the one cell in the grid whose data a reader is entitled to ask about.
    # No `allow_undersized` here, unlike ZH: this build already holds all the
    # Spanish the source has, so `undersized_build` never fires on it and an
    # entry would be dead — and worse, would mask the refusal if ES were ever
    # rebuilt SHORT of its source. The repetition is reported by
    # `fineweb_epochs` instead, which is a different question.
    "ES": dict(label="-ES", subdir="ES", langs={2},
               max_size={2: "1.7B"}, temp=1.0, letter="C", sets="ES", seeds="single",
               ladders=("deep",)),
    # The L=1 rung has no language axis, so its only family contrast is depth —
    # one pair, where rule 5 needs three. These two schemes are the third and
    # fourth families, and what they vary is the EDUCATIONAL-QUALITY FILTER:
    # the English every other cell trains on is DCLM put through an edu
    # classifier, so the contrast worth measuring is the same web text without
    # it (plan/l1_third_family.md, 2026-09-22).
    #   DCLMP  dclm_processed — the same pipeline minus the classifier. Its
    #          per-document metadata is the edu corpus's minus exactly
    #          edu_int_score and edu_score, so the filter is the only knob.
    #          ~3,282B tokens available against a 184B target.
    #   FWEB   plain FineWeb, crawls <= 2022 (DCLM's own Common Crawl window,
    #          so recency is not a second difference). ~10,105B tokens over 89
    #          crawl directories, read one file per crawl in rotation.
    # temp/sets are inert here: L=1 has no FineWeb-2 half.
    "DCLMP": dict(label="-dclmP", subdir="DCLMP", langs={1},
                  max_size={}, temp=1.0, letter="B", sets="A", seeds="single",
                  ladders=("deep",),
                  english="/capstor/store/cscs/swissai/infra01/datasets/"
                          "dclm_processed/output"),
    "FWEB": dict(label="-fweb", subdir="FWEB", langs={1},
                 max_size={}, temp=1.0, letter="C", sets="A", seeds="single",
                 ladders=("deep",),
                 english="/capstor/store/cscs/swissai/infra01/datasets/"
                         "HuggingFaceFW/fineweb/data",
                 english_max_year=2022),
}

# Seeds. Every cell runs 1904; the columns below run three. The triple is
# per SIZE because two people are filling it: 175M and 600M are this project's
# (64, 313, 1904), and the 1B column is aromanou's, already on disk with
# (28, 1797, 1904) at L in {1, 2, 30}. The grid has to name the seeds that
# EXIST — under the wrong triple the launcher submits two more runs per cell
# and the watcher never evaluates the ones already trained. L50 was added to
# the 1B triple on 2026-09-10 to match the other x3 columns and REMOVED again
# on 2026-09-21: it was never launched, it is 502 node-h, and the measured
# seed noise is near size-invariant (0.0066 at 175M, 0.0055 at 600M, 0.0054 at
# 1B), so a fourth 1B setting buys no precision the other three do not already
# give — see plan/seed_replicates.md. aromanou's 1B runs keep their own grid
# (20 saves, every 2287 iters to 45740 — see pretrain/CLAUDE.md).
SEED_SINGLE = [1904]
SEED_TRIPLES = {
    "175M": ([64, 313, 1904], {1, 2, 50}),
    "600M": ([64, 313, 1904], {1, 2, 50}),
    "1B": ([28, 1797, 1904], {1, 2, 30}),
}


def scheme_sizes(scheme: str, L: int) -> list[str]:
    """Ladder rungs a scheme trains at one setting — everything up to its
    per-setting cap. ZH and ES stop at the 1.7B reference; ES's 1.7B repeats
    its 23.9B build 3.51x (see DATA_SCHEMES)."""
    sizes = [s for s in LADDER if L in SIZE_LANG_SETTINGS[s]]
    cap = DATA_SCHEMES[scheme]["max_size"].get(L)
    return sizes[: sizes.index(cap) + 1] if cap else sizes


def cell_fineweb_subsets(L: int, scheme: str = "A") -> list[str]:
    """The FineWeb-2 subsets (``rus_Cyrl``, ...) a cell's data blend draws
    from — the setting's list in data/language_sets_scheme{A,B}.json, which
    the temperature and swap schemes share through their `sets` key; empty at
    L = 1 (100 % English). These are the keys score_bpb.py writes, so a BPB
    language is "trained" iff its subset is in this list."""
    if L == 1:
        return []
    sets_ = json.loads((SCRIPT_DIR / "data" /
                        f"language_sets_scheme{DATA_SCHEMES[scheme]['sets']}"
                        ".json").read_text())["sets"]
    return list(sets_[f"FW_L{L}"])


# The sizes each reviewed hyperparams file defines. A rung exists in a
# ladder iff its file has a config for it — the file is the only place the
# model is described, so nothing else could train it anyway.
SIZES_BY_LADDER = {ladder: tuple(json.loads(p.read_text())["configs"])
                   for ladder, p in HYPERPARAMS.items()}


def ladders_for(scheme: str, size: str, L: int) -> tuple[str, ...]:
    """Ladders a scheme trains at one cell: the scheme's ladders (or its
    `ladders_by_L` override at that setting — AT3 is deep only at L15/L30),
    minus any whose hyperparams file has no config for the size (the 3B rung
    is deep only: hyperparams_shallow.json stops at 1.7B). Every tool that
    fans a cell out over ladders must read this rather than the scheme's
    list, or it plans cells the grid never trains."""
    cfg = DATA_SCHEMES[scheme]
    return tuple(a for a in cfg.get("ladders_by_L", {}).get(L, cfg["ladders"])
                 if size in SIZES_BY_LADDER[a])


def cell_languages(L: int, scheme: str = "A") -> set[str]:
    """Canonical language codes a cell trains on: English plus its setting's
    FineWeb-2 languages, mapped through the `fineweb_iso2` table in
    configs/languages.json (covers the full 100-language set: iso639-1 where
    one exists, the FineWeb iso3 otherwise, Arabic dialects folded into ar).
    tasks.json tags its tasks with the same codes, so the auto-eval watchers
    intersect the two to pick each cell's benchmark tasks."""
    langs = {"en"}
    iso3_to_code = json.loads(
        (SCRIPT_DIR.parent.parent / "configs" / "languages.json").read_text()
    )["fineweb_iso2"]
    for code in cell_fineweb_subsets(L, scheme):
        mapped = iso3_to_code.get(code.split("_")[0])
        if mapped:
            langs.add(mapped)
    return langs

# CSCS smoke test: smallest size, one mid setting, 50 steps.
TEST_SIZE = "90M"
TEST_LANGS = 8
TEST_SEED = 1904
TEST_STEPS = 50
TEST_WARMUP = 10
TEST_DECAY = 20


def seeds_for(size: str, L: int, scheme: str = "A", ladder: str = "deep") -> list[int]:
    """Seeds for one cell: three on the columns the plan marks x3, one
    everywhere else. The extra data schemes run a single seed — they are
    intervention levels, not part of the seed-noise estimate.

    **Deep only** (2026-09-21). The seed axis is read as the noise denominator
    of the interventions, and every one of those is measured against a DEEP
    baseline: INTERVENTIONS["arch"] holds scheme A at T=1 with `deep` as the
    baseline level, and the seed-holdout pools take the replicate seeds
    wherever they exist. No analysis reads a shallow seed std, so a shallow replicate
    is 3,281 node-h nothing would load. Every replicate ever trained is in
    fact deep; this makes the grid say so."""
    if ladder != "deep" or DATA_SCHEMES[scheme]["seeds"] == "single":
        return SEED_SINGLE
    triple, langs = SEED_TRIPLES.get(size, (SEED_SINGLE, set()))
    return triple if L in langs else SEED_SINGLE


def predictivity_cells(schemes: Optional[list] = None,
                       ladder: str = "deep") -> list[dict]:
    """Every run in the grid as {size, L, seed, scheme}, in
    scheme -> size -> L -> seed order. Defaults to EVERY scheme so the
    progress, models.json and auto-eval tools see the whole sweep; the
    launcher narrows it with --scheme.

    `ladder` selects the SEED set, not the schemes: replicate seeds are deep
    only (see seeds_for), so a caller that fans a cell out over ladders must
    loop `ladder` OUTSIDE this call and pass it, or it plans shallow
    replicates the grid does not train. The cells themselves are still
    ladder-free — `ladders_for()` remains the filter for which ladder trains
    them."""
    cells = []
    for scheme in (schemes or list(DATA_SCHEMES)):
        for size in LADDER:
            for L in sorted(DATA_SCHEMES[scheme]["langs"]):
                if size not in scheme_sizes(scheme, L):
                    continue
                for seed in seeds_for(size, L, scheme, ladder):
                    cells.append({"size": size, "L": L, "seed": seed,
                                  "scheme": scheme})
    return cells


def schedule_for(cfg: dict) -> tuple[int, int, int]:
    """Per-size predictivity schedule from the config's own "predictivity"
    block (D = 100 x N tokens at 504 x 4096 tokens/iter, ~4% warmup, ~20% WSD
    decay — see "predictivity_schedule" in the file's global section). The
    top-level train_iters belongs to the fixed-token SNR sweeps and is
    ignored here."""
    p = cfg["predictivity"]
    return p["train_iters"], p["lr_warmup_iters"], p["lr_wsd_decay_iters"]


def n_checkpoints(train_iters: int) -> int:
    """Evenly spaced checkpoints per run: 20, but 40 at the 1B rung and 60 at
    the 1.7B rung — the reference models get denser sampling (every 2.5 % /
    1.7 % of training) while 40 and 60, being multiples of 20, keep every
    size on the shared k/20 grid (1B: every 2nd checkpoint, 1.7B: every 3rd).
    The thresholds sit in the wide gaps between the ~29k, ~46k and ~81k
    schedules. The generators round each schedule to this grid."""
    return 20 if train_iters < 30000 else 40 if train_iters < 60000 else 60


def save_interval(train_iters: int) -> int:
    """Per-size checkpoint interval = train_iters / n_checkpoints — exact
    division by construction, so the final checkpoint is on-grid, checkpoint
    k sits at k/n of training at every size, and the 1xC operating point
    (train_iters/5) is always checkpoint n/5 (4, 8 or 12) — the plan's
    "checkpointing at defined token counts" requirement, index-aligned across
    sizes for the SNR analysis."""
    return train_iters // n_checkpoints(train_iters)


def run_interval(saved: list[int]) -> int:
    """The save interval a run ACTUALLY used, read off its sorted saved iters:
    the most common gap between consecutive saves (the first save alone when
    there is only one; ties go to the larger gap, since off-grid saves from a
    SIGUSR2 exit only ever shorten a gap). Runs trained before the per-size
    40/60 rule — aromanou's 1B cells, 20 saves every 2287 iters — keep their
    own grid, and this is how every consumer learns it."""
    gaps = [b - a for a, b in zip(saved, saved[1:])]
    return max(set(gaps), key=lambda g: (gaps.count(g), g)) if gaps else saved[0]


# The noise window of the analysis (src/signal-and-noise/analysis/RULES.md,
# rule 4) and the grid it is read on. Checkpoint noise is the spread over the
# k/20 points in the last NOISE_WINDOW of a run, so those points have to be
# evaluated at EVERY size, not only where the size's own grid happens to hit
# them. Keep these two in step with `configs/models.json` -> `snr`; EVAL_GRID
# below has no models.json counterpart -- its analysis-side twin is the
# hardcoded utils.SHARED_FRACS (k/10), so moving one means moving the other.
NOISE_WINDOW = 0.2
NOISE_GRID = 20
# The grid the ANALYSIS reads benchmarks on (rule 3): the ten tenths of
# training, which carry the Chinchilla (k/5) and half-Chinchilla points.
# ladder._on_shared_grid discards every benchmark row off it, so evaluating
# past it is spend nothing reads — this is why the due set is pinned to the
# tenths instead of scaling with how densely a size happens to SAVE.
EVAL_GRID = 10


def due_iters(saved: list[int], target: int, every: int = 1) -> list[int]:
    """The saved iters to evaluate: the ten tenths of training (every
    `every`-th of them), expressed on the run's OWN grid so the evaluated
    fractions are the same whatever density the run saved at, plus the k/20
    points of the noise window and its final save. Saves off the run's grid
    (a SIGUSR2 exit) are never due; the final save is, whatever its iter
    (aromanou's runs end at 45740, the grid at 45720).

    **Twelve checkpoints at every size**, by construction: the ten tenths plus
    85 % and 95 %. That is exactly the benchmark set ladder._on_shared_grid
    keeps, so nothing evaluated is discarded and nothing read is missing. The
    due set deliberately does NOT scale with n_checkpoints(): 1B saves 40 and
    1.7B/3B save 60, but the analysis reads tenths at every size, and pinning
    the two together is what stops the surplus. Measured over the planned grid
    2026-09-22: 824 checkpoint-evals, of which 577 had already been computed
    and discarded (sunk) and 247 were still to come -- 128 at 1B, 71 at 3B,
    48 at 1.7B, none at 600M or below, which were always on the tenths.

    The noise window is why the rule is not the tenths alone: no size's tenths
    hit 85 % or 95 %, so those two points are added here for every size, which
    is what makes the window five checkpoints deep instead of three.

    `every` coarsens the TENTHS only; the noise-window clause ignores it, so
    85/90/95/100 % stay due whatever it is set to. `--every 2` therefore gives
    8 checkpoints (the fifths plus the window) and `--every 1000` gives 5 (the
    window alone), not the final save on its own -- which is what the rq00
    reformulation passes actually ran. Not a knob the steady state uses, and
    `--every 0` is a caller error: it divides."""
    if not saved:
        return []
    step = run_interval(saved)
    n_run = max(1, round(target / step))    # saves the run makes over the budget
    # Save j of the run sits at fraction j/n_run; it is due when that is a
    # multiple of every/EVAL_GRID, i.e. when j*EVAL_GRID is divisible by
    # n_run*every. Exact at any save density, no rounding (n_run is >= 1, and
    # `every` >= 1): n_run = 20 -> every 2nd save, 40 -> every 4th, 60 -> 6th,
    # and aromanou's 20-save 1B -> every 2nd. All ten tenths, in every case.
    # It is due as well when j/n_run is one of the k/NOISE_GRID points inside
    # the window — j*NOISE_GRID divisible by n_run, at or past the window's
    # start. Integer arithmetic throughout: a 20-save run adds j = 17 and 19,
    # a 40-save run j = 34 and 38, a 60-save run j = 51 and 57.
    # The final save: the target itself when the run saved it; otherwise the
    # first save past it (a run on the old 45740 schedule never writes 45720),
    # and nothing while the run is still short of the target.
    final = target if target in saved else saved[-1] if saved[-1] > target else target
    window_start = n_run * (1 - NOISE_WINDOW)

    def _due(i: int) -> bool:
        if i == final:
            return True
        if i % step:                        # off the run's own grid
            return False
        j = i // step
        if j * EVAL_GRID % (n_run * every) == 0:
            return True
        return j * NOISE_GRID % n_run == 0 and j >= window_start

    return [i for i in saved if _due(i)]


def mix_label(L: int, ladder: str = "deep", scheme: str = "A",
              size: Optional[str] = None) -> str:
    """Scheme label for EXP_NAME: language setting, data scheme (empty for
    the scheme-A baseline), the batch when the rung has its own, and the
    ladder — always explicit, e.g. `L8-deep`, `L8-schemeB-deep`, `L50-AT3-shallow`,
    `L2-ZH-deep`, `L2-b168-deep`.

    `size` is optional only so the callers that label a FAMILY rather than a
    cell (sync_models_json, ladder_report) can keep asking for the size-free
    form; a cell must always pass it, or two runs with different batches —
    and different losses — collide on one name."""
    batch = "" if size is None or cell_gbs(size) == GBS else f"-b{cell_gbs(size)}"
    return f"L{L}{DATA_SCHEMES[scheme]['label']}{batch}-{ladder}"


def exp_name(size: str, L: int, ladder: str, seed: int, scheme: str = "A") -> str:
    """Canonical model/cell name (e.g. `lm-90M-L8-b84-deep-seed1904`) — the
    checkpoint dir under Meg-Runs/<project>/, the W&B run id/name, and the
    prefix of eval result ids. `lm` not `apertus`: the architecture has
    diverged from Apertus. pretrain_progress.py parses this format; job
    names derive from it via job_name().

    The `-b<N>` part is what keeps the 2026-09-23 retrains of the two smallest
    rungs off the diverged runs already on disk: a new name means a new
    checkpoint dir, so the launcher can neither overwrite them nor — the real
    hazard — RESUME one, which it would otherwise do, silently continuing a
    batch-504 checkpoint into a batch-84 run (iters go 4,500 -> 27,000, so the
    old final checkpoint reads as a mid-run one)."""
    return f"lm-{size}-{mix_label(L, ladder, scheme, size)}-seed{seed}"


def job_name(kind: str, exp: str) -> str:
    """Slurm/Azure job display name: `<kind>-<cell sans the lm- prefix>`,
    e.g. `pretrain-90M-L8-deep-seed1904`, `eval-90M-L8-deep-seed1904-iter425`.
    The model name keeps its `lm-` prefix everywhere else (dirs, W&B,
    models.json); jobs drop it for the kind prefix instead."""
    return f"{kind}-{exp.removeprefix('lm-')}"


def fineweb_epochs(prefix: str, run_tokens: int) -> float:
    """How many times a cell reads its multilingual build, or 0 if unreadable.

    `undersized_build` asks whether a build is smaller than its SOURCE could
    give — a build-completeness question. It says nothing about repetition: a
    cell that exhausts a thin source passes it in silence, which is exactly
    L2-ES (3.51 epochs from all the Spanish that exists). This is the number a
    reader asks about, so the launcher prints it.
    """
    try:
        have = Path(f"{prefix}.bin").stat().st_size // BYTES_PER_TOKEN
    except OSError:
        return 0.0
    draw = run_tokens * (100 - EN_SHARE) // 100
    return draw / have if have else 0.0


def cell_schedule(cfg: dict, size: str) -> tuple[int, int, int]:
    """`schedule_for` at the rung's OWN batch — the schedule the cell trains.

    `schedule_for(cfg)` reads the hyperparams file, which is written for GBS
    504. Any caller that asks "how many iterations does this cell run?" and
    does not go through here gets 4,500 for a 90M that actually runs 27,000:
    the run reads as complete at 17% of training, and `due_iters` returns 7
    checkpoints instead of 12, quietly breaking the ten-checkpoints rule
    (RULES.md). Use this everywhere a TARGET is needed; `schedule_for` alone
    is only correct for a rung with no batch of its own.
    """
    return schedule_for(scale_for_gbs(cfg, cell_gbs(size)))


def data_blend(english: str, fineweb: str, L: int) -> str:
    """Megatron --data-path value blending English (DCLM) and FineWeb-2.

    L = 1: English only (weight 1.0). L >= 2: English and the setting's
    FineWeb-2 each at the fixed 50% share. The prefixes are the .bin/.idx
    prefixes written by data/build_data_mixtures.py — cluster paths on CSCS,
    AML input mounts on Azure.
    """
    if L == 1:
        return f"1.0 {english}"
    return f"{EN_SHARE / 100:.2f} {english} {(100 - EN_SHARE) / 100:.2f} {fineweb}"


SEQ_LEN = 4096          # megatron_args.sh; tokens per sample
BYTES_PER_TOKEN = 4     # Megatron .bin element size for the 131k vocab
# The durable master every build writes, with a <prefix>.plan.json per build:
# the per-language token estimates the builder allocated from.
DATA_MASTER = Path("/capstor/store/cscs/swissai/infra01/"
                   "multilingual_data_mixtures/predictivity-data")


def undersized_build(prefix: str, L: int, scheme: str, run_tokens: int) -> Optional[str]:
    """Why the FineWeb-2 build at `prefix` must not feed a run of `run_tokens`
    total tokens, or None when it may.

    A run drawing no more than the build holds is always fine. One drawing
    more repeats data, which is accepted only when the SOURCE is the limit —
    the build already realizes what its current target can (scheme A's L2
    Russian, ES's Spanish, ZH's Chinese). A build smaller than that is a
    stale one the grid has since outgrown (the 52B A-L15/A-L50/B-L15 copies,
    once the 1.7B row gained those settings), and training on it would repeat
    data only because the full build was not used — fineweb_source() falls
    back to the 92B rebuild stage for exactly those cells."""
    have = Path(f"{prefix}.bin").stat().st_size // BYTES_PER_TOKEN
    draw = run_tokens * (100 - EN_SHARE) // 100
    if draw <= have:
        return None
    # Per-language token estimates, from ANY build plan on the master: the
    # builder measures a language the same way whatever build it is in, and the
    # oldest builds (scheme A's L2) predate plan files altogether.
    langs = json.loads((SCRIPT_DIR / "data" / f"language_sets_scheme"
                        f"{DATA_SCHEMES[scheme]['sets']}.json").read_text())["sets"][f"FW_L{L}"]
    est: dict[str, int] = {}
    for p in sorted(DATA_MASTER.glob("fineweb_L*.plan.json")) + sorted(
            DATA_MASTER.glob("*/fineweb_L*.plan.json")):
        try:
            sources = json.loads(p.read_text())["sources"]
        except (OSError, ValueError, KeyError):
            continue
        for lang in langs:
            if f"fineweb_{lang}" in sources:
                est.setdefault(lang, sources[f"fineweb_{lang}"]["estimated_tokens"])
    unknown = [lang for lang in langs if lang not in est]
    if unknown:
        return (f"draws {draw / 1e9:.1f}B from a {have / 1e9:.1f}B build, and no "
                f"build plan under {DATA_MASTER} estimates {unknown}, so a source "
                f"limit cannot be told apart from a stale build")
    # What the builder can realize at the CURRENT target: temperature
    # allocation p^(1/T), each language capped at its estimate (it never repeats).
    sys.path.insert(0, str(SCRIPT_DIR / "data"))
    from build_data_mixtures import fineweb_target_tokens  # lazy: it imports this module
    temp, total = DATA_SCHEMES[scheme]["temp"], sum(est.values())
    w = {k: (v / total) ** (1 / temp) for k, v in est.items()}
    z, target = sum(w.values()), fineweb_target_tokens(L, scheme)
    can = sum(min(target * w[k] / z, est[k]) for k in est)
    if have >= 0.98 * can:
        return None
    return (f"draws {draw / 1e9:.1f}B ({draw / have:.2f} epochs) from a "
            f"{have / 1e9:.1f}B build the grid now sizes at {can / 1e9:.1f}B")


def fineweb_source(c: dict, data_dir: str, run_tokens: int) -> tuple[str, Optional[str]]:
    """(directory whose fineweb_L{L} the cell reads, why it must not train or None).

    The stage copy under `data_dir`, unless undersized_build refuses it; then
    the rebuild stages (CSCS_REBUILD_DATA_DIRS, 92B then 165B), when training
    off the default stage and a rebuild holds enough. English always stays on
    the stage. Every rung the stage copy fits keeps it, and a cell the 92B
    copy fits keeps that one: a rebuild extends each language byte for byte,
    but Megatron shuffles over the whole file and the extra documents are newer
    crawls, so a cell moved onto a bigger copy would stop seeing what its
    already-trained counterparts saw (verified 2026-09-13). Only cells the
    check used to refuse get a rebuild, so none switches data mid-run. The
    stage prefix must exist (main() checks first). pretrain_progress reports
    the same choice."""
    subdir = DATA_SCHEMES[c["scheme"]]["subdir"]
    cell_dir = data_dir + (f"/{subdir}" if subdir else "")
    if c["L"] == 1:
        return cell_dir, None
    short = undersized_build(f"{cell_dir}/fineweb_L{c['L']}", c["L"], c["scheme"],
                             run_tokens)
    if short and data_dir == CSCS_DEFAULT_DATA_DIR:
        for root in CSCS_REBUILD_DATA_DIRS:
            rebuilt = root + (f"/{subdir}" if subdir else "")
            if (all(Path(f"{rebuilt}/fineweb_L{c['L']}.{ext}").is_file()
                    for ext in ("bin", "idx"))
                    and not undersized_build(f"{rebuilt}/fineweb_L{c['L']}", c["L"],
                                             c["scheme"], run_tokens)):
                return rebuilt, None
    return cell_dir, short


# Width-scaled init anchor: 1/sqrt(hidden_size) scaling that keeps the
# reviewed 0.008944 exactly at the 1B width (d=1792), so the init is
# consistent across the 768..2816 ladder instead of one fixed value.
INIT_STD_ANCHOR = 0.008944
INIT_STD_ANCHOR_WIDTH = 1792


def init_std(hidden_size: int) -> float:
    return round(INIT_STD_ANCHOR * (INIT_STD_ANCHOR_WIDTH / hidden_size) ** 0.5, 6)


def cell_env(
    cfg: dict,
    size: str,
    seed: int,
    exp: str,
    blend: str,
    ladder: str = BASELINE_LADDER,
    training_steps: Optional[int] = None,
    lr_warmup_iters: Optional[int] = None,
    lr_wsd_decay_iters: Optional[int] = None,
    mbs: Optional[int] = None,
    lr: Optional[float] = None,
    beta3_factor: Optional[float] = None,
    gbs: Optional[int] = None,
) -> dict:
    """The env-var dict megatron_args.sh consumes — the platform-independent
    description of one run. Identical on CSCS and Azure by construction.

    `lr` and `beta3_factor` are DIAGNOSTIC overrides and default to None, in
    which case this returns exactly what the already-pretrained cells used —
    the ladder's comparability rests on that. Callers that pass either get a
    `diag-` run name forced on them (see main()).

    `gbs` is no longer purely diagnostic: since 2026-09-23 the 90M and 175M
    rungs carry their own grid batch (GBS_BY_SIZE), and those cells pass it
    here and are named `-b<N>` rather than `diag-`. It still defaults to None,
    so a default-batch cell's dict stays byte-identical to what the trained
    cells used — which is what makes "unchanged by default" checkable with a
    diff."""
    iters, warmup, decay = schedule_for(cfg)
    # Out-of-range factors do not fail loudly, they train garbage for hours:
    # F * iters <= 1 gives beta3 <= 0, and a negative F gives beta3 > 1.
    beta3 = None if beta3_factor is None else 1 - 1 / (beta3_factor * iters)
    if beta3 is not None and not 0 < beta3 < 1:
        raise ValueError(
            f"--ademamix-beta3-factor {beta3_factor} gives beta3={beta3:.6g} "
            f"over {iters} iters; need 0 < beta3 < 1, i.e. factor > {1/iters:.3g}")
    return {
        "MODEL_SIZE": size,
        "NUM_LAYERS": cfg["n_layers"],
        "HIDDEN_SIZE": cfg["hidden_size"],
        "FFN_HIDDEN_SIZE": cfg["ffn_hidden_size"],
        "NUM_ATTENTION_HEADS": cfg["num_attention_heads"],
        "NUM_QUERY_GROUPS": cfg["num_query_groups"],
        "MBS": mbs if mbs is not None else cfg["micro_batch_size"],
        "TRAINING_STEPS": training_steps if training_steps is not None else iters,
        "LR": lr if lr is not None else cfg["lr"],
        "LR_WARMUP_ITERS": lr_warmup_iters if lr_warmup_iters is not None else warmup,
        "LR_WSD_DECAY_ITERS": (
            lr_wsd_decay_iters if lr_wsd_decay_iters is not None else decay
        ),
        # AdEMAMix alpha/beta3 warm up over the cell's FULL schedule — always
        # the target iters, never a capped resume's --training-steps, so every
        # (re)submission runs the identical optimizer schedule.
        "ADEMAMIX_WARMUP": iters,
        # beta3's ENDPOINT is fixed at 0.9999 for every grid cell; only the
        # warmup above scales with run length. Emitted ONLY for diagnostic
        # runs, so a normal launch's dict stays byte-identical to what the
        # trained cells used and megatron_args.sh keeps its own default —
        # which is what makes "unchanged by default" checkable with a diff.
        # 8 dp, not 6: at the long rungs 1-beta3 is ~6e-5, and 6 dp would
        # round the timescale off by ~0.5%.
        **({"ADEMAMIX_BETA3": f"{beta3:.8f}"} if beta3 is not None else {}),
        # Same rule as ADEMAMIX_BETA3: emitted ONLY when overridden, so a
        # normal launch's dict stays byte-identical to what the trained
        # cells used and megatron_args.sh keeps its own GBS=504.
        **({"GBS": gbs} if gbs is not None else {}),
        # The model knobs megatron_args.sh reads, emitted ONLY where the
        # ladder differs from the deep baseline — same rule as ADEMAMIX_BETA3
        # and GBS above, and what keeps `deep`/`shallow` dicts byte-identical
        # to the ones the trained cells used. `arch` is not a knob: the
        # hyperparams file already describes the shape.
        **{k.upper(): v for k, v in LADDERS[ladder].items()
           if k != "arch" and v != LADDERS[BASELINE_LADDER][k]},
        # Muon's update scale (Moonlight's 0.2 x sqrt(max(A, B)), which lets it
        # reuse AdamW's LR and weight decay): the ladder file's, emitted for a muon ladder only.
        **({"MUON_EXTRA_SCALE_FACTOR": json.loads(HYPERPARAMS[ladder].read_text())
            ["global"]["muon_extra_scale_factor"]}
           if LADDERS[ladder]["optimizer"] == "muon" else {}),
        "SAVE_INTERVAL": save_interval(iters),
        "INIT_STD": init_std(cfg["hidden_size"]),
        "SEED": seed,
        "EXP_NAME": exp,
        "DATA_BLEND": blend,
        "TOKENIZER_MODEL": TOKENIZER_MODEL,
        "PROJECT_NAME": PROJECT_NAME,
    }


# --- CSCS (sbatch) -----------------------------------------------------------

GBS = 504  # global batch size (megatron_args.sh) — the ladder's default

# The two smallest rungs train at their own batch, and it is not a tuning
# choice: at GBS 504 they DIVERGE. AdEMAMix's slow EMA averages over a fixed
# 1/(1-beta3) = 10,000 optimizer steps, while a rung's length scales with its
# own token budget — 4,500 steps at 90M, 8,540 at 175M. Below ~1x the run the
# slow average never leaves its warmup regime and the run degrades
# monotonically after ~17% of training (90M ends 1.4 nats above its own best;
# 175M takes a recovered spike and lands +0.26 off the 350M-1.7B power law).
#
# Holding the TOKEN budget and cutting the batch multiplies the step count by
# the same factor, which shrinks that fixed 10,000-step memory to a fraction
# of the run and removes the divergence without touching a single optimizer
# constant: 90M reaches 0.37x its run at batch 84 (27,000 steps, final 2.715
# against 5.781) and 175M 0.39x at batch 168 (25,620 steps, final 2.565
# against 2.912). Note it is the STEPS that fix it, not the smaller batch per
# se — the step-MATCHED batch cuts (`diag-90M-gbs252`/`-gbs84`, same 4,500
# steps) diverge exactly like the original. See plan/90M-rung-anomaly.md.
#
# 168, not 84, at 175M: it runs on 6 nodes (DP 24) and Megatron needs
# GBS % DP == 0, so 84 is not a valid layout there. 168 is the nearest.
GBS_BY_SIZE = {"90M": 84, "175M": 168}


def cell_gbs(size: str) -> int:
    """The global batch this rung trains at. Everything downstream — the step
    count, warmup, decay, save interval, micro-batch, walltime and the cell's
    own name — is derived from this, so it is the only place the exception
    lives."""
    return GBS_BY_SIZE.get(size, GBS)


def scale_for_gbs(cfg: dict, gbs: int) -> dict:
    """`cfg` with its predictivity schedule rescaled to `gbs`, holding the
    token budget D = 100 x N: a batch k times smaller takes k times the steps.

    Scaling the predictivity block itself carries the change to everything
    derived from it — the target and the done-check, ADEMAMIX_WARMUP,
    save_interval (20 saves at 90M; n_checkpoints reads the SCALED iters, so a
    rung can cross its 30k/60k thresholds and get 40 or 60), a beta3 factor,
    the walltime and the undersized-data check.

    Both the launcher and sync_models_json call this, and they must: the
    schedule is what models.json records as num_iters and the checkpoint list,
    and a cell whose recorded schedule disagrees with what it trained is a
    cell the eval watcher looks for checkpoints of at iterations that do not
    exist. (The first --gbs pair, 2026-09-09, kept 4,500 steps instead and so
    saw 1/2 and 1/6 of the tokens — the bug this holds the budget against.)
    """
    if gbs == GBS:
        return cfg
    k = GBS // gbs
    p = cfg["predictivity"]
    return {**cfg, "predictivity": {**p, **{
        key: p[key] * k for key in
        ("train_iters", "lr_warmup_iters", "lr_wsd_decay_iters")}}}

# Cluster scale (nodes) lives in the deep hyperparams file; the shallow ladder
# shares the same non-embedding sizes, so it uses the same node counts.
NODES_BY_SIZE = {
    size: cfg["nodes"]
    for size, cfg in json.loads(HYPERPARAMS["deep"].read_text())["configs"].items()
}

# The same two constraints --gbs is checked against, applied to the grid's own
# batches at import: GBS % gbs == 0 or the scaled warmup/decay/save_interval
# stop being integers, and gbs % DP == 0 or Megatron rejects the layout after
# the nodes are allocated. A typo here would otherwise surface as 60 failed
# jobs rather than a traceback.
for _size, _gbs in GBS_BY_SIZE.items():
    assert GBS % _gbs == 0, f"GBS_BY_SIZE[{_size}]={_gbs} must divide {GBS}"
    assert _gbs % (4 * NODES_BY_SIZE[_size]) == 0, (
        f"GBS_BY_SIZE[{_size}]={_gbs} is not a multiple of DP="
        f"{4 * NODES_BY_SIZE[_size]} ({_size} runs on {NODES_BY_SIZE[_size]} nodes)")


def cscs_mbs(nodes: int, mbs: int, gbs: int = GBS) -> int:
    """Largest micro-batch <= the memory-tuned value that divides the cluster
    layout (DP = 4 GPUs x nodes; Megatron requires GBS % (DP x MBS) == 0) —
    the same resolution launch_pretraining_azure.sh does against its GPU
    count. A no-op for the deep ladder (its values are already valid); the
    shallow ladder's generator-suggested MBS (24/14/8/4/...) needs it."""
    dp = 4 * nodes
    while gbs % (dp * mbs) != 0:
        mbs -= 1
        if mbs < 1:
            raise ValueError(
                f"no micro-batch divides GBS={gbs} over DP={dp}; "
                f"pick a --gbs that is a multiple of {dp}")
    return mbs


# Per-size steady-state iter time (ms), for walltime sizing, keyed by ladder
# then size. Values carry ~20% over the measurement: under-estimating walls a
# job and costs a whole queue cycle, over-estimating only lengthens the
# request. (At 600M and above the 11:59:59 cap dominates anyway.)
#
# [m] = median over 500k+ logged iterations from the 2026-08-21..27 runs, the
# window AFTER the training data moved to iopsstor. Sampled mid-run (first 20
# and last 10 iterations dropped) so neither the cold start nor the end-of-run
# async-checkpoint flush is in the number, and pooled across L: iteration cost
# is the same to within 4% at every language setting, because tokens per
# iteration and sequence length do not change with L. Only the batch content
# does. p10..p90 sits within 1-3% of the median at every measured rung, which
# is the band that says compute-bound rather than I/O-bound.
#
# The values these replaced were fitted during the capstor period and were
# inflated by dataloader stalls (CLAUDE.md #8): deep 175M read 2176 against
# 844 now, shallow 90M 4072 against 1154. The power-of-2 GEMM aliasing
# hypothesis attached to them was refuted by a standalone benchmark (flat
# 553-633 TFLOP/s at every ladder shape) — do not reinstate it.
#
# [w] = 1B and 1.7B, measured 2026-09-11: wall-clock between the first and last
# logged iteration of every post-iopsstor job, over the iterations, x1.10.
# Wall-clock rather than the logged per-iteration time because these rungs
# save 40 and 60 checkpoints and the saves show at 1B (849 wall, 754 logged).
# The guesses they replaced (2400 / 3200) were 2.8x high — harmless for full
# 12h segments, which clamp to the cap anyway, but a run's final segment was
# requested hours too long. Shallow 1B has no run yet and takes deep's value
# (shallow is 2-8% faster at every measured rung).
#
# 3B measured 2026-09-22 the same way, over all 8 jobs of the four live cells:
# 1840-2034 ms wall, median 1924. Do NOT read this rung off the LOGGED time
# (1814-1832, near-identical across the four): at 60 saves of 57 GB the saves
# are most of the gap, which is exactly why the reference rungs are timed on
# wall-clock. The 2300 guess it replaced was only 20% high, not the ~26% a
# logged-time reading suggests.
ITER_MS = {
    "deep":    {"90M": 1500,   # [m] 1248
                "175M": 1000,  # [m]  844
                "350M": 750,   # [m]  604
                "600M": 660,   # [m]  548
                "1B": 940,     # [w]  849, 4 jobs
                "1.7B": 1280,  # [w] 1155, 11 jobs
                "3B": 2120},   # [w] 1924, 8 jobs (range 1840-2034)
    "shallow": {"90M": 1400,   # [m] 1154
                "175M": 1000,  # [m]  810
                "350M": 700,   # [m]  567
                "600M": 650,   # [m]  539
                "1B": 940,     # no shallow 1B run yet: deep's value
                "1.7B": 1230}, # [w] 1113, 1 job
}
# The swiglu ladder has not run yet, so it borrows deep's walltime sizing — the
# same stand-in the shallow 1B uses. It is the right starting guess: the FLOPs
# per token are matched by construction (same N, same tokens/iter), and the
# gated MLP trades one wide GEMM for two at 2/3 the width plus an elementwise
# multiply. Re-measure from a clean run and replace these, as the [m]/[w] marks
# above record for every other rung.
ITER_MS["swiglu"] = {s: ms for s, ms in ITER_MS["deep"].items()
                     if s in SIZES_BY_LADDER["swiglu"]}
# Muon has not run on the grid either: deep's values x 1.4. Same model FLOPs
# per token, but every DP rank runs every Newton-Schulz step (no distributed
# optimizer), a fixed per-step cost that does not shrink with the per-rank
# batch. The 90M smoke pair (2026-10-08, 1 node, batch 84, mid-run median)
# measured 726 ms/iter for muon against 633 for AdEMAMix: +94 ms, +15% at 1
# node, which is ~+40% against the 229 ms the grid's 3-node 90M runs take.
# Re-measure from the first grid runs and replace these.
ITER_MS["muon"] = {s: round(ms * 1.4) for s, ms in ITER_MS["deep"].items()
                   if s in SIZES_BY_LADDER["muon"]}
TIME_MARGIN_SEC = 9000   # 2h30m: 1h SIGUSR2 grace + cold-start + buffer
TIME_MIN_SEC = 5400      # 1h30m
TIME_MAX_SEC = 43199     # 11:59:59 (slurm normal queue cap)
# `preemptable` allows 24h. A time limit cannot be raised after submission
# (scontrol answers "Access/permission denied" to anyone but an operator, so
# no drainer can stretch a job it moves), so a run that is to live there must
# ask for the longer wall up front — and a job asking for it is refused by
# `normal`, which is why this is tied to --partition rather than a default.
TIME_MAX_PREEMPT_SEC = 86340   # 23:59:00
PREEMPT_PARTITION = "preemptable"


def iter_ms(size: str, ladder: str, gbs: int = GBS) -> int:
    """Steady-state ms per iteration at a given global batch.

    ITER_MS is measured at GBS 504. A smaller batch does NOT scale the step
    time down proportionally: a fixed per-step cost (optimizer, all-reduce,
    the dataloader's own floor) survives it, so the form is
    t(gbs) = t(504) * (gbs/504 + C).

    C = 0.02 is REFITTED (2026-09-23) from the grid runs themselves, and it
    replaces a 0.20 fitted from two diagnostics at batch 252 and 168 — the
    only data there was before the retrain launched, and an extrapolation to
    batch 84 that missed by 3.5x:

        rung            measured        gbs/504   implied C vs ITER_MS's [m]
        90M  @ gbs 84   229 ms/iter     0.1667    0.017   (median 1248)
        175M @ gbs 168  297 ms/iter     0.3333    0.019   (median  844)

    C multiplies ITER_MS, which already carries ~20% over its measured median,
    so the requests land ~20% long — 90M 2.1h against a real 1.72h, 175M 2.5h
    against 2.11h — which is the margin ITER_MS's own convention asks for. The
    old 0.20 asked for 6:45 and 6:30 for those jobs: safe, but 3.5x the real
    runtime, and across 58 jobs that is queue latency bought for nothing.

    Normalised by (1 + C) so that a default-batch rung returns ITER_MS
    EXACTLY. Without that the factor is 1.02 at gbs 504 and every rung the
    retrain never touched silently asks for a longer wall than it did before
    this function existed — 350M, 600M and 1B all moved when C was 0.20.
    """
    per_iter = ITER_MS[ladder].get(size, 2400)
    return per_iter if gbs == GBS else round(
        per_iter * (gbs / GBS + 0.02) / 1.02)


def auto_time(size: str, remaining_iters: int, ladder: str = "deep",
              cap: int = TIME_MAX_SEC, gbs: int = GBS) -> str:
    """Walltime for a run with `remaining_iters` to go, rounded up to 15 min."""
    total = remaining_iters * iter_ms(size, ladder, gbs) // 1000 + TIME_MARGIN_SEC
    total = (total + 899) // 900 * 900
    total = min(max(total, TIME_MIN_SEC), cap)
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def active_slurm_jobs() -> set[str] | None:
    """All queued/running Slurm job names, ANY user (empty off-cluster), or
    None when squeue fails — an unreachable controller must not read as an
    empty queue, or every running cell looks resumable and gets a second job
    writing its --save dir.

    Deliberately not `--me`, matching auto_evals_cscs.active_jobs(): cells are
    trained into one shared tree, so a collaborator's in-flight pretrain job
    owns that cell's checkpoint dir just as much as ours would. With `--me` we
    could not see it, would read the cell as `resume`, and would submit a
    second Megatron job writing the same --save dir.
    """
    try:
        out = subprocess.run(["squeue", "-h", "--format=%j"],
                             capture_output=True, text=True, timeout=30)
    except FileNotFoundError:
        return set()
    except subprocess.TimeoutExpired:
        return None
    return set(out.stdout.split()) if out.returncode == 0 else None


def rewind_marker(ckpt_dir: Path, want: int, dry_run: bool) -> bool:
    """Point latest_checkpointed_iteration.txt at `want` (the last VALID
    checkpoint) when it is ahead of it — e.g. after an async-save left a
    shell iter dir the marker already references. Refuses (False) if `want`
    isn't a loadable checkpoint; True when the marker is correct/rewound."""
    marker_file = ckpt_dir / "latest_checkpointed_iteration.txt"
    try:
        current = int(marker_file.read_text().strip())
    except (FileNotFoundError, ValueError):
        return True  # no marker (fresh) or unreadable — Megatron will complain
    if current <= want:
        return True
    # Validity first, dry-run second: the preview must refuse exactly what
    # the real run refuses, or it claims a resume that will not happen.
    from pretrain_progress import is_valid_iter_dir  # lazy: avoids import cycle
    if not is_valid_iter_dir(ckpt_dir / f"iter_{want:07d}"):
        print(f"    !! refusing to rewind marker: iter_{want:07d} is not a "
              f"valid checkpoint", file=sys.stderr)
        return False
    if dry_run:
        print(f"    (dry-run) would rewind marker: {current} -> {want}")
        return True
    marker_file.write_text(f"{want}\n")
    print(f"    rewound marker: {current} -> {want}")
    return True


def submit_cscs(env: dict, dry_run: bool, nodes: Optional[int] = None,
                time: Optional[str] = None, account: Optional[str] = None,
                dependency: Optional[str] = None,
                partition: Optional[str] = None) -> None:
    if partition == PREEMPT_PARTITION:
        # EXIT_ON_SIGTERM: the wrapper turns this into MEGATRON_EXIT_ON_SIGTERM
        # on the srun line, and the patched DistributedSignalHandler then
        # checkpoints on the preemption signal instead of dying on it. Only
        # here: it also makes `scancel` save before stopping, which is not what
        # you want on a job you are killing.
        #
        # PRETRAIN_CHAIN: the wrapper queues a singleton successor before it
        # starts training, so a preempted run comes back as a NEW job. Not
        # --requeue, which is what this used to pass: Clariden caps a job at
        # MaxBatchRequeue=5 requeues and a preemption spends one, so on the
        # sixth Slurm holds the run and calls it a launch failure. A chain has
        # no such cap (data/submit_build_one.sh has always worked this way).
        env = {**env, "EXIT_ON_SIGTERM": "1", "PRETRAIN_CHAIN": "1"}
    export_vars = ",".join(f"{k}={v}" for k, v in env.items())
    # PRETRAIN_DIR: sbatch spools the wrapper, so it can't find megatron_args.sh
    # from $0 — pass the real checkout dir here.
    cmd = ["sbatch", f"--job-name={job_name('pretrain', env['EXP_NAME'])}",
           f"--export=ALL,PRETRAIN_DIR={SCRIPT_DIR},{export_vars}"]
    if nodes is not None:
        cmd.append(f"--nodes={nodes}")
    if time is not None:
        cmd.append(f"--time={time}")
    if account is not None:
        cmd.append(f"--account={account}")
    if dependency is not None:
        cmd.append(f"--dependency={dependency}")
    if partition is not None:
        cmd.append(f"--partition={partition}")
        if partition == PREEMPT_PARTITION:
            # The wrapper's #SBATCH --no-requeue stands: coming back is the
            # chain's job, not Slurm's. --comment is how a job advertises that
            # it chains — the env that carries PRETRAIN_CHAIN is invisible to
            # squeue, and scripts/preempt_drain.sh has to know before it moves
            # a 21-node run onto a partition that will preempt it.
            cmd.append("--comment=selfchain")
    cmd.append(str(CSCS_SUBMIT_SCRIPT))

    print(f"  job:    {job_name('pretrain', env['EXP_NAME'])}"
          + (f"  (nodes: {nodes})" if nodes else ""))
    print(f"  export: {export_vars}")
    if dry_run:
        print("  - skipped (dry-run)\n")
        return
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ERROR: {result.stderr.strip()}", file=sys.stderr)
        sys.exit(result.returncode)
    print(f"\n{result.stdout.strip()}\n")


# --- Azure ML (az ml job create) ---------------------------------------------

def az_args(size: str) -> tuple[str, list[str]]:
    var = "AZ_ML_ARGS_CA" if size in ND_SIZES else "AZ_ML_ARGS_ES"
    try:
        return var, os.environ[var].split()
    except KeyError:
        sys.exit(f"{var} not set — run `source azure/env.sh` first.")


def active_azure_jobs(ws_args: list[str]) -> set[str]:
    """Display names of queued/running jobs in one workspace (empty on any
    az failure — the check is best-effort)."""
    states = {"NotStarted", "Queued", "Starting", "Preparing", "Running", "Finalizing"}
    try:
        # --all-results: the newest-200 default window includes completed
        # jobs, so the eval watcher's convert/eval churn can push a live
        # multi-day training out of it — and a blind dedup check would
        # resubmit the training.
        out = subprocess.run(
            ["az", "ml", "job", "list", "--all-results", "true", *ws_args,
             "--query", "[].{d:display_name,s:status}", "--output", "json"],
            capture_output=True, text=True, timeout=120)
        jobs = json.loads(out.stdout) if out.returncode == 0 else []
        return {j["d"] for j in jobs if j["s"] in states}
    except Exception:
        return set()


def submit_azure(env: dict, cell: dict, dry_run: bool,
                 data_root: Optional[str] = None,
                 compute: Optional[str] = None) -> None:
    size, L, exp = cell["size"], cell["L"], env["EXP_NAME"]
    ws_var, ws_args = az_args(size)
    data_root = data_root or f"{DATASTORE}/data"
    # --compute overrides the size->cluster default. Needed whenever the
    # planned SKU is unavailable: H100 cannot use low-priority at all and has
    # 0 dedicated quota, so the A100 clusters (gpu-nc96-a100-lp /
    # gpu-nc96-a100-ded) are the fallback. Jobs are single-node either way
    # (torchrun --standalone), so only the per-node GPU count changes; the
    # wrapper re-resolves MBS against it.
    overrides = {
        "display_name": job_name("pretrain", exp),
        "compute": compute if compute else (
            "azureml:gpu-nd96-spot" if size in ND_SIZES
            else "azureml:gpu-nc80-lp"),
        # L=1 has no FineWeb blend (data_blend uses inputs.english alone), but
        # the job spec still declares the input and downloads it — pointing it
        # at english_dclm again fetched the 686 GB build twice per monolingual
        # cell. validation/ (2 GB) is the smallest folder every workspace has.
        "inputs.fineweb.path":
            f"{data_root}/{'validation' if L == 1 else f'fineweb_L{L}'}",
        **{f"outputs.{o}.path": f"{DATASTORE}/runs/{exp}/{o}"
           for o in ("checkpoints", "logs", "cache")},
        **{f"environment_variables.{k}": v for k, v in env.items()},
    }
    if os.environ.get("WANDB_API_KEY"):
        overrides["environment_variables.WANDB_API_KEY"] = os.environ["WANDB_API_KEY"]

    cmd = ["az", "ml", "job", "create", "--file", str(AZURE_JOB_YML), *ws_args]
    for k, v in overrides.items():
        cmd += ["--set", f"{k}={v}"]

    print(f"  job: {job_name('pretrain', exp)}  [{ws_var}]  "
          f"({env['TRAINING_STEPS']} iters)")
    if dry_run:
        print("  " + " ".join(c if "WANDB_API_KEY" not in c else
                              "environment_variables.WANDB_API_KEY=***" for c in cmd) + "\n")
    else:
        subprocess.run(cmd, check=True)


# --- Driver ------------------------------------------------------------------

def run_test(data: dict, ladder: str, data_dir: str, dry_run: bool) -> None:
    cfg = data["configs"][TEST_SIZE]
    exp = f"lm-test-{TEST_SIZE.lower()}-{mix_label(TEST_LANGS, ladder)}"
    blend = data_blend(f"{data_dir}/english_dclm",
                       f"{data_dir}/fineweb_L{TEST_LANGS}", TEST_LANGS)
    print(f"=== Test run: {TEST_SIZE} | {mix_label(TEST_LANGS, ladder)} | "
          f"seed {TEST_SEED} | {TEST_STEPS} steps ===\n")
    env = cell_env(cfg, TEST_SIZE, TEST_SEED, exp, blend, ladder,
                   training_steps=TEST_STEPS,
                   lr_warmup_iters=TEST_WARMUP, lr_wsd_decay_iters=TEST_DECAY)
    # Save twice inside the short run. cell_env sizes SAVE_INTERVAL for the
    # full schedule (225 at 90M), which TEST_STEPS never reaches — so the
    # async torch_dist save, CLAUDE.md failure mode #2, went unexercised by
    # the very run meant to smoke it out.
    env["SAVE_INTERVAL"] = TEST_STEPS // 2
    submit_cscs(env, dry_run=dry_run)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("platform", choices=["cscs", "azure"],
                        help="Where to submit: cscs (sbatch) or azure (az ml)")
    parser.add_argument("--no-auto-evals", action="store_true",
                        help="CSCS only: do NOT start the auto-eval watcher. "
                             "By default a launch also starts it, so trained "
                             "cells get converted and evaluated without a "
                             "separate step.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print submit commands without running them")
    # The three levels pick the ladder (ladder_of); each defaults to the
    # baseline's, so `--arch shallow` is the shallow ladder and
    # `--activation swiglu` the swiglu one.
    base = LADDERS[BASELINE_LADDER]
    parser.add_argument("--arch", default=base["arch"],
                        choices=list(dict.fromkeys(v["arch"] for v in LADDERS.values())),
                        help="Model depth: deep (baseline) or shallow (the "
                             "model-depth level)")
    parser.add_argument("--activation", default=base["activation"],
                        choices=list(dict.fromkeys(v["activation"] for v in LADDERS.values())),
                        help="MLP activation: xielu (baseline) or swiglu (the "
                             "activation level, scheme A at L in {8, 15, 30})")
    parser.add_argument("--optimizer", default=base["optimizer"],
                        choices=list(dict.fromkeys(v["optimizer"] for v in LADDERS.values())),
                        help="Optimizer: ademamix (baseline) or muon (the "
                             "optimizer level, scheme A at L in {8, 15, 30})")
    parser.add_argument("--scheme", choices=list(DATA_SCHEMES), default="A",
                        help="Data scheme to submit: A (resource-ranked, "
                             "T=1 — the baseline), AT3 (same lists at T=3; "
                             "L15, L30 and L50 as the temperature intervention, "
                             "which exists only at T=3), B (diversity-first "
                             "lists at L in {8, 15, 30}), ZH / ES (L2 with "
                             "Chinese / Spanish instead of Russian), DCLMP / "
                             "FWEB (L1 with DCLM minus the edu filter / "
                             "FineWeb as the English). Each "
                             "reads its own <data_dir>/<subdir> and carries "
                             "its own name label, so schemes never collide.")
    parser.add_argument("--size", metavar="SIZES",
                        help="Filter by size — one or a comma-separated list "
                             "(e.g. '600M' or '350M,175M'). Default: all sizes.")
    parser.add_argument("--langs", metavar="L", type=int,
                        help=f"Filter by language setting (one of {LANG_SETTINGS})")
    parser.add_argument("--seed", metavar="SEED", type=int, help="Filter by seed")
    # CSCS-only knobs
    parser.add_argument("--data_dir", default=CSCS_DEFAULT_DATA_DIR,
                        help="CSCS only: dir holding english_dclm.* and "
                             f"fineweb_L*.* (default: {CSCS_DEFAULT_DATA_DIR})")
    parser.add_argument("--time", metavar="HH:MM:SS",
                        help="CSCS only: override sbatch --time")
    parser.add_argument("--account", metavar="ACCOUNT",
                        help="CSCS only: override sbatch --account (e.g. a139)")
    parser.add_argument("--partition", metavar="NAME",
                        help=f"CSCS only: submit to this partition. "
                             f"`{PREEMPT_PARTITION}` starts immediately "
                             f"instead of queueing behind the 480-node cap on "
                             f"`normal`, and also self-chains and lets the "
                             f"auto walltime reach 23:59:00 — the run "
                             f"checkpoints on preemption and a successor "
                             f"queued before it started resumes from that "
                             f"save (../pretrain/CLAUDE.md)")
    parser.add_argument("--dependency", metavar="DEP",
                        help="CSCS only: pass-through to sbatch --dependency")
    parser.add_argument("--training-steps", metavar="N", type=int,
                        help="CSCS only: manually cap --train-iters (the "
                             "idempotent resume logic sets this itself)")
    parser.add_argument("--test", action="store_true",
                        help=f"CSCS only: smoke test ({TEST_SIZE}, L{TEST_LANGS}, "
                             f"{TEST_STEPS} steps)")
    parser.add_argument("--compute", metavar="CLUSTER",
                        help="Azure only: override the size->cluster default, "
                             "e.g. gpu-nc96-a100-lp or gpu-nc96-a100-ded when "
                             "no H100 is obtainable (accepts a bare name or "
                             "azureml:<name>)")
    # NOT a diagnostic override: it changes no training argument, so the cell
    # keeps its grid name. It only says "train on the build that is staged,
    # repeating it, instead of waiting for a rebuild" — a data-provenance
    # decision, recorded by the run's own log line and in RULES.md rule 9.
    # It names ONE cell rather than being a boolean: a blanket opt-out would
    # let a filter that happens to match several undersized cells train them
    # all on repeated data, and the only trace is a line of stdout.
    parser.add_argument("--allow-undersized", metavar="CELL",
                        help="train CELL although its FineWeb-2 build is smaller than the "
                             "grid sizes it, repeating data rather than waiting for a "
                             "rebuild. Takes the ONE full cell name it applies to, "
                             "never a blanket opt-out: every other undersized cell is "
                             "still skipped in the same pass. For a standing decision "
                             "use the scheme's `allow_undersized` instead (L2-ZH at 1.7B "
                             "is there) — this flag is for one-off passes. "
                             "Prints what it repeats; record the epoch count wherever the "
                             "cell is compared (signal-and-noise/analysis/RULES.md rule 9).")
    # Diagnostic overrides. Every grid cell must keep the config the trained
    # cells used, so these are opt-in, never defaults, and any run that sets
    # one is renamed diag-* below — it can then never land in a grid cell's
    # checkpoint dir or W&B run id. See plan/90M-rung-anomaly.md.
    parser.add_argument("--lr", metavar="LR", type=float,
                        help="CSCS only, DIAGNOSTIC: override the per-size peak "
                             "LR. Forces a diag- run name — never a grid cell.")
    parser.add_argument("--ademamix-beta3-factor", metavar="F", type=float,
                        help="CSCS only, DIAGNOSTIC: set beta3 = 1 - 1/(F * iters) "
                             "instead of the ladder's fixed 0.9999, i.e. put the "
                             "slow-EMA timescale at F of the run. Forces a diag- "
                             "run name — never a grid cell.")
    parser.add_argument("--gbs", metavar="N", type=int,
                        help="CSCS only, DIAGNOSTIC: override the global batch "
                             "size (ladder value 504) at the SAME token budget: "
                             "iters, warmup and decay scale by 504/N. Must divide "
                             "504 and be a multiple of DP = 4 x nodes. Forces a "
                             "diag- run name — never a grid cell.")
    args = parser.parse_args()
    try:
        ladder = ladder_of(args.arch, args.activation, args.optimizer)
    except ValueError as e:
        parser.error(str(e))

    if args.platform != "cscs":
        # not-in-(None, False), not truthiness: --lr 0 is a mistake worth
        # reporting, not a value to silently drop.
        for flag in ("time", "account", "dependency", "training_steps", "test",
                     "lr", "ademamix_beta3_factor", "gbs"):
            if getattr(args, flag) not in (None, False):
                parser.error(f"--{flag.replace('_', '-')} is CSCS-only")
    elif args.compute:
        parser.error("--compute is Azure-only")

    diag = {k: v for k, v in (("lr", args.lr),
                              ("beta3f", args.ademamix_beta3_factor),
                              ("gbs", args.gbs))
            if v is not None}
    if diag:
        if any(v <= 0 for v in diag.values()):
            parser.error("--lr / --ademamix-beta3-factor / --gbs must be positive")
        # Without a filter one diagnostic flag would fan a non-standard
        # config across every fresh cell in the grid.
        if not (args.size or args.langs or args.seed):
            parser.error("a diagnostic run must be narrowed with "
                         "--size/--langs/--seed")
        # A diag- cell has no models.json entry, so the watcher could not
        # evaluate it anyway.
        args.no_auto_evals = True

    size_filter = args.size.split(",") if args.size else None
    valid_sizes = list(SIZE_LANG_SETTINGS)
    bad_sizes = [s for s in (size_filter or []) if s not in valid_sizes]
    if bad_sizes:
        parser.error(f"--size {bad_sizes} not valid. Choose from: {valid_sizes}")
    if args.gbs:
        # The schedule scales by GBS / --gbs to hold the token budget, so the
        # ratio must be whole or warmup/decay/save_interval stop being integers.
        if GBS % args.gbs:
            parser.error(f"--gbs {args.gbs} must divide {GBS} (the token budget "
                         f"is held by scaling iters by {GBS}/N)")
        # Fail here, not 200 lines later inside cscs_mbs: Megatron needs
        # GBS % (DP x MBS) == 0, and MBS >= 1 makes GBS % DP == 0 the real
        # constraint. DP = 4 GPUs x the size's node count.
        for sz in (size_filter or valid_sizes):
            dp = 4 * NODES_BY_SIZE[sz]
            if args.gbs % dp:
                parser.error(f"--gbs {args.gbs} is not a multiple of DP={dp} "
                             f"({sz} runs on {NODES_BY_SIZE[sz]} nodes); "
                             f"nearest valid: {args.gbs // dp * dp} or "
                             f"{(args.gbs // dp + 1) * dp}")
    if args.langs and args.langs not in LANG_SETTINGS:
        parser.error(f"--langs '{args.langs}' not valid. Choose from: {LANG_SETTINGS}")

    # Accept "gpu-x" or "azureml:gpu-x"; the job yml wants the azureml: form.
    az_compute = (args.compute if args.compute is None
                  or args.compute.startswith("azureml:")
                  else f"azureml:{args.compute}")

    config = HYPERPARAMS[ladder]
    data = json.loads(config.read_text())
    print(f"Platform: {args.platform} | Config: {config.name} (ladder: {ladder})")
    if args.dry_run:
        print("(dry-run — submit commands will be printed but not executed)")
    print()

    if args.test:
        run_test(data, ladder, args.data_dir, args.dry_run)
        return

    # ladders_for, not the scheme's `ladders` list: a ladder can be defined at
    # SOME of a scheme's settings only (swiglu at L in {8, 15, 30}, AT3 deep-only
    # at L15/L30), and reading the list directly refused those outright.
    trained_in = {a for L in DATA_SCHEMES[args.scheme]["langs"]
                  for size in scheme_sizes(args.scheme, L)
                  for a in ladders_for(args.scheme, size, L)}
    if ladder not in trained_in:
        print(f"Scheme {args.scheme} is not trained in the {ladder} "
              f"ladder (only {', '.join(sorted(trained_in))}).")
        return
    cells = [
        c for c in predictivity_cells([args.scheme], ladder)
        if ladder in ladders_for(c["scheme"], c["size"], c["L"])
        and (size_filter is None or c["size"] in size_filter)
        and (args.langs is None or c["L"] == args.langs)
        and (args.seed is None or c["seed"] == args.seed)
    ]
    if not cells:
        print("No cells match the given filters.")
        return
    print(f"=== {len(cells)} matching cells ===\n")

    # Idempotency state, computed once per invocation.
    if args.platform == "cscs":
        from pretrain_progress import CKPT_ROOT, cell_action  # lazy: no cycle
        active = active_slurm_jobs()
        if active is None:
            sys.exit("squeue failed — not launching without knowing which cells "
                     "already run: a second job would write the same checkpoint dir")
    else:
        active = set() if args.dry_run else set().union(
            *(active_azure_jobs(az_args(s)[1])
              for s in {c["size"] for c in cells}))

    for c in cells:
        cfg = data["configs"][c["size"]]
        # The cell's own batch, unless a diagnostic --gbs overrides it. Both
        # go through the same scaling below, so a rung with a grid batch and
        # a one-off --gbs run are described identically.
        gbs = args.gbs or cell_gbs(c["size"])
        cfg = scale_for_gbs(cfg, gbs)
        # Every non-baseline scheme keeps its FineWeb-2 build in its own
        # subdir of the same layout (the english build and the validation
        # manifest are symlinked in — see data/launch_builds.sh).
        # predictivity_cells() only emits a scheme at the settings it actually
        # defines, so unlike the old two-scheme code there is no "fall back to
        # A" case to guess at here: a cell's scheme IS its data.
        subdir = DATA_SCHEMES[c["scheme"]]["subdir"]
        cell_dir = args.data_dir + (f"/{subdir}" if subdir else "")
        exp = exp_name(c["size"], c["L"], ladder, c["seed"], c["scheme"])
        if diag:
            # Rename BEFORE anything keys off it. `diag-...` matches neither
            # pretrain_progress.NAME_RE nor ladder_report.LOG_RE, and
            # sync_models_json builds its keys from exp_name(), so a run with
            # a non-standard config is structurally unable to be mistaken for
            # a ladder rung. Not optional, for that reason.
            tag = "".join(f"-{k}{v:g}" for k, v in diag.items())
            # `-gbs<N>` alone names the step-matched pair already on disk
            # (4.64B / 1.55B tokens); the token count in the name keeps a
            # token-matched run from resuming into those checkpoints and says
            # what differs. `cfg` is already scaled, so this is the grid budget.
            if args.gbs:
                tag += f"-tok{schedule_for(cfg)[0] * args.gbs * SEQ_LEN / 1e9:.2f}B"
            exp = f"diag-{exp.removeprefix('lm-')}{tag}"
        target = schedule_for(cfg)[0]

        if job_name("pretrain", exp) in active:
            print(f"  skip [active]: {exp} already queued/running")
            continue

        if args.platform == "cscs":
            action, a, b = cell_action(CKPT_ROOT / exp, target)
            if action == "done":
                print(f"  skip [done]: {exp} (valid checkpoint at target {target})")
                continue
            if action == "corrupt":
                print(f"  *** corrupt: {exp} — {a} iter dir(s) on disk but none "
                      f"valid; SKIPPING (manual review)")
                continue
            # The data must be on the stage BEFORE nodes are allocated: a
            # missing prefix fails every rank at dataset build, minutes into
            # the job (2026-09-11: all six ZH/ES cells, whose builds had never
            # reached the stage). is_file() follows symlinks, so a dangling
            # english_dclm link counts as missing too.
            prefixes = [f"{cell_dir}/english_dclm"] + (
                [f"{cell_dir}/fineweb_L{c['L']}"] if c["L"] > 1 else [])
            missing = [p for p in prefixes
                       if not all(Path(f"{p}.{ext}").is_file() for ext in ("bin", "idx"))]
            if missing:
                print(f"  skip [no data]: {exp} — not staged: {', '.join(missing)}")
                continue
            # A build that exists but is smaller than the grid now sizes it
            # (the 52B A-L15/A-L50/B-L15 copies, once the 1.7B row gained those
            # settings) must not feed a cell that draws more than it holds:
            # Megatron silently repeats it. fineweb_source() reads such a cell's
            # FineWeb-2 half from the 92B rebuild stage instead, when it can.
            run_tokens = target * gbs * SEQ_LEN        # `target` is already at the rung's own batch
            fineweb_dir, short = fineweb_source(c, args.data_dir, run_tokens)
            # The exception is the registry's or the flag's, never a wildcard:
            # a filter that happens to match several undersized cells must not
            # train them all on repeated data.
            allowed = (exp in DATA_SCHEMES[c["scheme"]].get("allow_undersized", ())
                       or args.allow_undersized == exp)
            if short and not allowed:
                # Both ways out, because neither is always right: rebuilding
                # is wrong when the rest of the cell's own ladder reads the
                # small build (the ZH case), and repeating is wrong when it
                # does not.
                print(f"  skip [data undersized]: {exp} — {short}. Stage the "
                      f"full build, or — if repeating is the deliberate choice "
                      f"for this cell — add it to the scheme's "
                      f"`allow_undersized` (--allow-undersized for a one-off)")
                continue
            # Repetition is worth saying out loud even when nothing is wrong:
            # it is the one property of a cell's data that differs across the
            # L2 schemes (1.15x for Russian, 1.61x Chinese, 3.51x Spanish) and
            # the one a reader is entitled to ask about.
            if c["L"] > 1:
                ep = fineweb_epochs(f"{fineweb_dir}/fineweb_L{c['L']}", run_tokens)
                if ep > 1.0:
                    print(f"  repeats its multilingual half {ep:.2f}x: {exp}")
            if short:
                # The cell trains on the build it has and repeats what it
                # repeats. Deliberate for L2-ZH at 1.7B, where the alternative
                # is worse: every other ZH rung reads this same 52B file (no
                # rebuild root holds ZH), so a 59.9B rebuild would put the top
                # of the ZH ladder on data the rest of its own ladder never
                # saw — the hazard fineweb_source() documents.
                print(f"  ALLOWING UNDERSIZED BUILD: {exp} — {short}")
            # A run started on another checkpoint grid (aromanou's 1B cells: every
            # 2287 to 45740) must not be resumed from this checkout, which would
            # save every save_interval(target) from here on: the run ends on no
            # single grid, and due_iters() drops its early checkpoints.
            if action == "resume":
                from pretrain_progress import ITER_RE, is_valid_iter_dir  # lazy: cycle
                ckdir = CKPT_ROOT / exp / "checkpoints"
                saved = sorted(int(m.group(1)) for e in ckdir.iterdir()
                               if (m := ITER_RE.match(e.name)) and is_valid_iter_dir(e))
                interval = run_interval(saved) if len(saved) >= 2 else 0
                # A real grid divides every save it produced. run_interval
                # breaks ties toward the LARGER gap, so two saves around a
                # SIGUSR2 exit save — or three with one interior checkpoint
                # missing — report an interval the run never used; refusing on
                # that is permanent, because this launcher is the only resume
                # path and the cell can never grow the saves that would clear
                # it. Requiring three saves ON the inferred grid keeps
                # aromanou's 20-save 2287 cells refused and lets a run this
                # checkout just started continue.
                if interval and interval != save_interval(target) and sum(
                        1 for i in saved if i % interval == 0) >= 3:
                    print(f"  skip [foreign schedule]: {exp} saved every "
                          f"{interval} iters; this checkout would continue "
                          f"every {save_interval(target)} — resume it from the "
                          f"checkout that started it")
                    continue
            load_iter, tgt = (0, a) if action == "fresh" else (a, b)
            if action == "resume" and not rewind_marker(
                    CKPT_ROOT / exp / "checkpoints", load_iter, args.dry_run):
                continue
            blend = data_blend(f"{cell_dir}/english_dclm",
                               f"{fineweb_dir}/fineweb_L{c['L']}", c["L"])
            print(f"  [{action}] {exp}: iters {load_iter} -> {tgt}"
                  + (f"  (FineWeb-2 from {fineweb_dir})" if fineweb_dir != cell_dir else ""))
            nodes = cfg.get("nodes", NODES_BY_SIZE[c["size"]])
            submit_cscs(
                cell_env(cfg, c["size"], c["seed"], exp, blend, ladder,
                         training_steps=args.training_steps or tgt,
                         mbs=cscs_mbs(nodes, cfg["micro_batch_size"], gbs),
                         lr=args.lr, beta3_factor=args.ademamix_beta3_factor,
                         # Emit GBS whenever it is not the ladder default,
                         # whether that came from the grid or from --gbs; a
                         # default-batch cell still emits nothing, so its env
                         # stays byte-identical to what the trained cells used.
                         gbs=None if gbs == GBS else gbs),
                dry_run=args.dry_run, nodes=nodes,
                time=args.time or auto_time(
                    c["size"], tgt - load_iter, ladder,
                    TIME_MAX_PREEMPT_SEC if args.partition == PREEMPT_PARTITION
                    else TIME_MAX_SEC, gbs),
                account=args.account, dependency=args.dependency,
                partition=args.partition,
            )
        else:
            # $ENGLISH_DIR/$FINEWEB_DIR, not ${{inputs.*}}: binding expressions
            # are substituted only inside the job yml's `command`, never in an
            # environment_variables value (which is what --set writes). The yml
            # exports the mounts under these names and the wrapper expands them.
            blend = data_blend("$ENGLISH_DIR/english_dclm",
                               f"$FINEWEB_DIR/fineweb_L{c['L']}", c["L"])
            submit_azure(
                cell_env(cfg, c["size"], c["seed"], exp, blend, ladder,
                         gbs=None if gbs == GBS else gbs),
                cell=c, dry_run=args.dry_run,
                data_root=(f"{DATASTORE}/data/{subdir}" if subdir else None),
                compute=az_compute,
            )

    if args.platform == "cscs" and not args.no_auto_evals and not args.dry_run:
        # ONE watcher for the whole grid, not one per ladder. The watcher
        # covers every ladder and scheme in a pass, so a launch of the deep
        # ladder no longer leaves the shallow and scheme-B cells waiting for
        # a watcher nobody remembered to start.
        # Asked of the watcher's own lock on the shared filesystem, not
        # `pgrep`, which sees only this login node: on 2026-10-08 that let
        # this start a second watcher beside a hand-started one on ln001, and
        # both submitted the same 231 evals. Two launches racing here are
        # still safe — the second watcher refuses at its own take_lock.
        from auto_evals_cscs import lock_holder, lock_path
        held = lock_holder(lock_path())
        if held and held[1]:
            print(f"(auto-evals already watching: {held[0]})")
        else:
            AUTO_EVAL_LOGS.mkdir(parents=True, exist_ok=True)
            log = open(AUTO_EVAL_LOGS / "auto_evals.log", "a")
            # -u: block-buffered, a killed watcher loses its last output.
            subprocess.Popen([sys.executable, "-u", "auto_evals_cscs.py",
                              "--watch", "1800"], cwd=str(SCRIPT_DIR),
                             stdout=log, stderr=log, start_new_session=True,
                             env={**os.environ, "PYTHONUNBUFFERED": "1"})
            print("started auto-evals (all ladders/schemes); opt out with "
                  "--no-auto-evals")

    # Refresh the training-side figures (plan, simple, detailed), the generated
    # grid block in README.md / the plan doc and the 1B/1.7B status table.
    # plan_table and sync_docs are derived from the constants in THIS file, so
    # a grid edit reaches the docs on the next launch instead of leaving stale
    # numbers behind. eval_progress.png is NOT redrawn here: it tracks the eval
    # state the auto-eval watcher changes, so the watcher refreshes it each
    # pass. Best-effort: a plotting problem must never fail a submission.
    if args.platform == "cscs" and not args.dry_run:
        try:
            from pretrain_progress import (large_rung_status, plan_table,
                                           sync_docs, update_plots)
            update_plots()
            plan_table()
            sync_docs()
            large_rung_status()
        except Exception as e:  # e.g. matplotlib missing off-cluster
            print(f"(progress plots not refreshed: {e})", file=sys.stderr)


if __name__ == "__main__":
    main()
