# Beyond 3B: the smallest convincing experiment (ARR z9kP main weakness + Q1, Uas1 W2a)

*2026-11-25. Planning document only. Nothing here has been run, submitted or written to any cluster or cloud.
Numbers come from `plan/compute-costs.md` (2026-10-11), `plan/3b_models.md`,
`src/pretrain/launch_trainings.py` (`ITER_MS`, `DATA_SCHEMES`), `src/pretrain/auto_evals_cscs.py` (`MIN_PER_TASK`),
`rq02_decision_accuracy/.../review/cost_per_size.csv`, `rq10_size_generalisation/.../review/` and
`documents/paper/arr-review-numbers.md` (sections D and L). Every estimate that is extrapolated says so.*

## The question and what we already have

The reviewers ask whether small-to-large decision accuracy (DA) holds when the reference is larger than 3B.
Today the evidence is in two pieces, and neither answers the question for controlled decisions above 3B.

| evidence | what it says | limit |
| --- | --- | --- |
| D7, the 3B rung | DA to 3B minus DA to 1.7B on identical decisions, every interval includes 0 | half-width 0.075–0.105, so MDD ≈ 0.11–0.15 (accuracy) |
| D9, the trend | b2 (DA change per doubling of the reference) on the 3B block is −0.003 [−0.025, +0.016] | assumes DA is linear in log2(reference) |
| D10–D12, public lines | small members rank lab lines above independence at 4–8B → 27–70B (+0.089, family + pair CI [0.035, 0.148]) | between-lab decisions, accuracy only (no bBPB in the `reference_hf` parquet), an older task list, 4 lines and 6 pairs |
| D17–D18, step series | DA-ckpt and SNR at 7–8B from Apertus-8B and Olmo-3-7B | no late checkpoints for any member above 8B |

Two facts shape every option below.

1. **Power comes from configurations, not from tasks.** At 1B → 3B (mono, accuracy) there are 1,664 decisions over
   275 tasks. A binomial interval on that many independent decisions would be ±0.024. The observed half-width is
   0.075–0.105, a design effect of about 10–19. The variance is between configuration families and task clusters,
   so adding benchmarks barely moves the MDD. Adding families does.
2. **Rule 5 counts families per task.** `MIN_PAIRS` = 3 means three families trained on the task's language. The
   3B rung clears it on the L axis only (A at L 8, 15, 30, 50 and B at L 8, 15 give 7 L pairs and 2 scheme pairs).

## Cost model

### Training node-hours per run (CSCS GH200, 4 GPUs per node, 21 nodes, GBS 504 × 4096)

Measured wall-clock per run, from `ITER_MS` (`[w]` marks) and `cost_per_size.csv`:

| size | N non-emb | iters | ms/iter (wall) | node-h per run | 6ND (non-emb) | FLOP per node-h |
| --- | --: | --: | --: | --: | --: | --: |
| 1B | 0.944B | 45,740 | 849 | 236 | 5.35e20 | 2.27e18 |
| 1.7B | 1.672B | 80,993 | 1,155 | 577 | 1.68e21 | 2.91e18 |
| 3B | 2.997B | 145,200 | 1,924 | 1,630 | 5.39e21 | 3.31e18 |

At 3B the run reaches about 23 % of the GH200 bf16 dense peak on non-embedding 6ND FLOPs. Throughput per node is
still rising with size, so a plain power-law fit undershoots the cost of a larger model.

**Fit.** Least squares on log(node-h) against log(N) over 1B, 1.7B and 3B gives node-h ∝ N^1.67 (residuals within
±4 %). The two local slopes are 1.56 (1B → 1.7B) and 1.78 (1.7B → 3B), climbing toward the exponent of 2 that
D = 100N implies at constant efficiency. Three estimates bracket a new size:

- **low**: the power-law fit (efficiency keeps rising as it did from 1B to 3B)
- **central**: the 3B efficiency held flat (3.31e18 FLOP per node-h), so cost scales as N² from 3B
- **high**: 20 % below the 3B efficiency, the plausible price of tensor parallelism. The 3B already runs at
  micro-batch 1 on 96 GB, so a 7B will likely need TP = 2 or full recompute

The spread between low and high is about ±25 % around the central value. That is the uncertainty to quote.
A one-node test of the real 7B layout would replace the guess with a measurement before any commitment.

### Two numbers for the 3B: 1,630 (iteration time) and 1,216 (Slurm accounting)

The number table's row L7 (`review_cost.py`, from `plan/compute-costs.md`) gives **1,216 node-h per 3B run**: 7,297
kept node-hours over the six 3B runs (7,330 charged). The plan above uses **1,630**, from the wall-clock time per
iteration (1,924 ms median over the 8 jobs measured on 2026-09-22) × 145,200 iterations × 21 nodes. The difference
is real in the sources, and the two cannot both describe complete runs.

| check | 1B | 1.7B | 3B |
| --- | --: | --: | --: |
| iteration-time estimate (ms/iter × iters × 21 nodes) | 226 | 546 | 1,630 |
| accounted, kept node-h per run (L7) | 236 | 577 | 1,216 |
| accounted / estimate | 1.04 | 1.06 | **0.75** |

- At 1B and 1.7B the accounting sits 4–7 % above the iteration-time estimate, as it should (startup, checkpoint
  loads and lost minutes are charged but not in the per-iteration time). At 3B it sits 25 % below.
- 1,216 node-h on 21 nodes is 57.9 h, or 1,436 ms per iteration. That is 21 % faster than the fastest **logged**
  3B step time (1,814–1,832 ms, which already excludes startup and saves). A complete 3B run on 21 nodes cannot
  cost less than about 145,200 × 1.814 s × 21 = **1,537 node-h**.
- All six 3B runs are complete (`pretrain_progress_1b_17b.md`, snapshot 2026-10-10: 145,200 / 145,200, all on the
  CSCS `data-165B` builds), so the gap is not a partly counted run. The 3B total has been frozen at 7,297 / 7,330
  in every `compute-costs.md` snapshot from 2026-10-07 to 2026-10-11.
- **Most likely cause: requeued jobs are under-counted.** `compute_cost.py` calls `sacct -X` without `-D`
  (`--duplicates`). For a job requeued under the same JobID, sacct then reports only its latest instance, so the
  elapsed time of earlier instances is dropped. The 3B runs are the ones that ran with `--requeue` around
  2026-09-20/21, before the singleton chain replaced it (`src/pretrain/CLAUDE.md` #4: two 3B runs were held after
  five requeues). 1B and 1.7B ran mostly before or without that. This is a strong hypothesis, not a verified one.
  The check is one read-only command on the cluster: rerun the same `sacct` query with `-D` and compare the 3B
  total.

**Verdict.** For a per-run cost, use **1,630 node-h** (iteration time, consistent with the logged step time and
with how 1B and 1.7B reconcile). Read the accounted 1,216 as a **lower bound** that misses requeued instances. The
six 3B runs then cost about 9,800 node-h, against 7,330 charged in the accounting. Until the `-D` check is run,
the table below also shows what the 7B bands would be if 1,216 were right. That case is physically implausible on
21 nodes, so it is a sensitivity bound, not a second estimate.

| basis for 3B | fit exponent (1B–3B) | 1.7B → 3B slope | FLOP per node-h at 3B | share of peak |
| --- | --: | --: | --: | --: |
| 1,630 (used) | 1.67 (residuals ±4 %) | 1.78 | 3.31e18 | 23 % |
| 1,216 (accounted, sensitivity) | 1.42 (residuals up to 5.5 %) | 1.28 | 4.43e18 | 31 % |

### Shapes (deep ladder conventions: head dim 64, 4 query groups per KV head, FFN 4 × hidden, xIELU, AdEMAMix)

| size | example shape | N non-emb |
| --- | --- | --: |
| 5B | 40 layers × 3456 | 5.02B |
| 7B | 40 layers × 4096 (or 44 × 3840 at 6.81B) | 7.05B |

The same formula reproduces the 3B's 2.997B exactly. The final shape and LR would come from
`hyperparams/find_hyperparams_deep.py`, as for every rung.

### Per run

| run | tokens | iters | 6ND | node-h low / central / high | wall on 21 nodes (central) |
| --- | --: | --: | --: | --: | --: |
| 3B, D = 100N (measured) | 300B | 145,200 | 5.39e21 | 1,630 | 78 h |
| 7B, D = 100N | 705B | 341,500 | 2.98e22 | 6,700 / 9,000 / 11,300 | 430 h (≈ 40 segments) |
| 7B, D = 40N | 282B | 136,600 | 1.19e22 | 2,700 / 3,600 / 4,500 | 172 h |
| 7B, D = 20N | 141B | 68,300 | 5.96e21 | 1,340 / 1,800 / 2,260 | 86 h (≈ 8 segments) |
| 5B, D = 100N | 502B | 243,200 | 1.51e22 | 3,800 / 4,570 / 5,720 | 218 h |
| 5B, D = 20N | 100B | 48,600 | 3.02e21 | 760 / 915 / 1,140 | 44 h |

If the accounted 1,216 node-h per 3B run were right (sensitivity only, see above), the same three estimates would
be 4,200 / 6,700 / 8,400 for 7B at 100N, 1,680 / 2,690 / 3,360 at 40N, 840 / 1,350 / 1,680 at 20N, and
2,600 / 3,410 / 4,270 for 5B at 100N, about 25–37 % lower.

For scale: the whole sweep has kept 41,636 pretraining node-hours (50,085 in total) since 2026-08-01, and the six
3B runs cost about 9,800 at the iteration-time rate (7,330 charged in the accounting, a lower bound).

**Storage.** A 3B save is 57 GB with optimizer state. A 7B save would be about 134 GB, so 60 saves are about
8 TB per run. Keeping 20 of them would be enough for the analysis grid.

### Evaluation node-hours

Per checkpoint, one node with four vLLM workers: node-h ≈ tasks / 4 × minutes per worker-task × 1.15 / 60.
Measured minutes per worker-task: 0.59 (1B), 0.68 (1.7B). The 3B value of 0.85 is an assumption in the code and
was never fitted. The 7B value of 1.0–1.5 is extrapolated (the per-task cost grows about as N^0.19 from 90M to 1.7B
because dataset loading dominates, and compute takes over at larger sizes). Measured per-run benchmark eval at
1.7B is 41 node-h for 12 checkpoints (1,309 node-h over 32 runs), with BPB on top (36 min per checkpoint at 1.7B,
1 h at 3B).

| model | tasks per checkpoint | node-h per checkpoint | per run (12 checkpoints + BPB) |
| --- | --: | --: | --: |
| ladder 7B run, trained languages only | ~400–1,100 | 5–8 | ~100–230 (BPB on 12 to 60 saves at ~2.3 h each) |
| public ≤ 4B, `auto` in every language | 1,000 | 3–4 | — |
| public 7–14B | 1,000 | 5–7 | — |
| public 22–32B (one model per GPU, tight on 96 GB) | 1,000 | 14–20 | — |
| public 70B (TP = 4, one worker per node) | 1,000 | 40–60 | — |

The `auto` group is 49 benchmarks and 1,000 registered tasks over all languages. The bBPB twins come from the
per-item store (`build_per_item_store.py --bench-bpb`), so an external evaluation must log samples to get them.

## Tier A. Evaluation only (cheap)

None of this is controlled in the ladder's sense. No public release varies one data axis at fixed recipe at 7B or
above with three or more variants. What evaluation can buy is (1) more and tighter between-lab decisions above 3B,
(2) the bBPB reading above 3B, which the current parquet cannot give, and (3) checkpoint noise at the large members.

### What is already evaluated (`reference_hf` parquet, older task list: no `rf_` / `rfgm_` twins, no BPB, no bBPB)

| line | members evaluated (base) | intermediate checkpoints evaluated |
| --- | --- | --- |
| gemma-3 | 270m, 1b, 4b, 12b, 27b | none (none released) |
| Qwen3 | 0.6B, 1.7B, 4B, 8B, 14B | none (none released) |
| OLMo-2 | 0425-1B, 1124-7B, 1124-13B, 0325-32B | none |
| Olmo-3 | 1025-7B, 1125-32B | 7B: 16 revisions (stage1 to 6T) |
| Apertus | 8B-2509, 70B-2509 | 8B: 14 revisions (to 15T) |
| SmolLM3 | 3B | 41 revisions |
| tiny-aya | base 3B | none |

The release of Olmo-3-1025-7B covers only 40 of the 74 shared tasks, and it was scored with the HF backend while
every other model used vLLM.

### What is missing, and what to evaluate

| item | models and checkpoints | node-h (est.) | what it adds |
| --- | --- | --: | --- |
| A1. Re-run the current `auto` group, samples logged | the 16 base models of D-c at `main` (gemma-3 1b/4b/12b/27b, Qwen3 1.7B/4B/8B/14B, OLMo-2 1B/7B/13B/32B, Olmo-3 7B/32B, Apertus 8B/70B), plus Olmo-3-7B at `stage1-step1413814` and Apertus-8B at `step2627139-tokens15T` | ~180 | the 74-task overlap grows toward the full `auto` set (`rf_` twins included), bBPB above 3B for the first time, one backend and one harness snapshot for every model, Olmo-3-7B on all tasks |
| A2. Late checkpoints of the large members | five pretraining checkpoints at 80, 85, 90, 95, 100 % of stage 1 for Olmo-3-1125-32B and OLMo-2-0325-32B, the same window for Apertus-70B if its intermediate checkpoints are public, and the same five for the existing Olmo-3-7B and Apertus-8B series on the current task list | ~230 (no Apertus-70B) to ~480 | checkpoint noise and SNR at 32–70B on the ladder's own window (rule 4), DA-ckpt at the reference, and token-matched line pairs (each line's two members read at the same token count) |
| A3. More lines at rung (ii), small member 7–9B and large member 22–72B | Qwen2.5 7B → 72B, Llama-3.1 8B → 70B, gemma-2 9B → 27B, EuroLLM 9B → 22B, Salamandra 7B → 40B (base releases, verify each on the Hub first) | ~180–230 | rung (ii) grows from 4 lines and 6 pairs to up to 9 lines and 36 pairs. EuroLLM and Salamandra are multilingual-first lines, closer to the ladder's mixtures |
| A4 (optional). Pythia, deduplicated vs standard | 8 sizes × 2, finals, English tasks only | ~50 | the one public same-data, same-order, one-axis data decision that reaches 6.9B and 12B. It has one pair per size, so it fails rule 5 and is descriptive only. Multilingual tasks are at chance |

**Total for A1 + A2 + A3: about 600–900 node-hours**, 1–2 % of what the sweep has spent, and a few days of
wall time. No checkpoint conversion is needed (HF weights).

The 36-pair figure assumes every candidate line has a base release at both sizes. Three of the new lines share a
lab with an existing one (gemma-2 with gemma-3, Qwen2.5 with Qwen3, OLMo-2 with Olmo-3), and those pairs are
correlated.

**Power.** D10 has a family + pair half-width of 0.057, so MDD ≈ 0.08. If that variance is mostly between pairs,
the MDD scales as 1/√pairs: about 0.05 at 15 pairs, 0.04 at 28 and 0.033 at 36. Counting the same-lab
correlation, 6 → 9 lines should bring the between-lab MDD near 0.04–0.05. That is enough to detect a 0.05 shift
in agreement **for between-lab decisions**. It says nothing directly about the ladder's one-axis decisions, which
have much smaller effects (D5: median |Δ| about 1.0–1.4 seed SDs).

## Tier B. Training (controlled)

### Which 7B runs, mirroring how the 3B runs were chosen

The ladder's DA is mono-axis and per task. A task counts at a reference only where at least three families trained
on its language reach that reference (rule 5). The cheapest axis to clear is L in scheme A, because every scheme-A
L family already has a complete 90M → 3B series (deep, seed 1904).

| runs at 7B (deep, seed 1904, scheme A, T = 1) | L pairs | tasks that clear rule 5 | comparison it allows |
| --- | --: | --- | --- |
| **A-L8, A-L15, A-L30, A-L50 (recommended)** | 6 | L8 languages (4 families, 6 pairs) and the L15-only languages (3 families) | identical decisions against the 3B rung's scheme-A row and the 1.7B reference, so DA 7B vs 3B vs 1.7B is paired |
| A-L15, A-L30, A-L50 | 3 | L8 and L15 languages (3 families) | the minimum for rule 5, but a family bootstrap over 3 units has only 10 distinct resamples, so the interval is not trustworthy |
| A-L8, A-L30, A-L50 | 3 | L8 languages only | same weakness, fewer tasks |
| + B-L8, B-L15, B-L30 | +3 scheme pairs | the scheme axis needs all three B runs | doubles the cost for a second axis. Not recommended |

Four runs is the smallest set that gives a usable interval. It has the same family count as the 3B rung's scheme-A
row, so the paired comparison is like for like. Proxies are 90M–3B, so the 3B becomes a proxy and DA(3B → 7B) is a
new and direct number.

### Data

| build (T = 1) | available | 7B at 100N draws 352B | 5B at 100N draws 251B | 7B at 20N draws 70B |
| --- | --: | --- | --- | --- |
| A-L8 | 240B | 1.46 epochs | 1.04 epochs | existing 92B build, < 1 epoch |
| A-L15 | 287B | 1.22 epochs | 0.87 | existing 92B build |
| A-L30 | 353.6B | 0.99 (every language at ~99 % of its pool, no headroom) | 0.71 | existing build |
| A-L50 | 373.7B | 0.94 | 0.67 | existing build |
| English (DCLM) | built to 184B | needs a ~390B rebuild | needs a ~280B rebuild | existing build |

At D = 100N the 7B needs four new FineWeb-2 builds and a new English build. L8 and L15 would repeat 1.2–1.5×,
which is under the ~4 epochs at which repeated tokens stay close to fresh ones and under the 3.51× already accepted
for L2-ES. But the repetition grows across the ladder, so it has to be recorded, as RULES.md does for L2. At D = 20N
the existing builds feed every run with no repetition and no new build. The runs could start as soon as the 7B
hyperparameters are written.

### Cost of the recommended four runs

| variant | training node-h (low / central / high) | if 3B = 1,216 (sensitivity) | 6ND total | eval + BPB | wall time |
| --- | --: | --: | --: | --: | --- |
| 7B, D = 100N | 26,700 / 36,100 / 45,100 | 16,800 / 26,900 / 33,600 | 1.19e23 | ~600 | ~3 weeks per run at 21 nodes, realistically 5–8 weeks queued with 84 nodes busy |
| 7B, D = 40N | 10,700 / 14,400 / 18,000 | 6,700 / 10,800 / 13,500 | 4.8e22 | ~500 | ~2–3 weeks |
| 5B, D = 100N | 15,100 / 18,300 / 22,900 | 10,400 / 13,600 / 17,100 | 6.0e22 | ~500 | ~3–4 weeks |
| **7B, D = 20N** | **5,350 / 7,200 / 9,000** | 3,400 / 5,400 / 6,700 | **2.4e22** | **~500** | **~1–2 weeks, like the 3B rung** |

7B at D = 100N is about 72 % of everything the sweep has spent so far. It is not a camera-ready commitment. The
sensitivity column is what the accounted 3B cost would imply. It is not the planning number (see the reconciliation
above), but it is what a reader who scales from row L7 of the number table would get, so the rebuttal must not mix
the two.

### What D = 20N loses

- **Tokens per parameter.** Every proxy and both existing references train at 100 tokens per parameter. A 20N
  reference changes size and training length at once, so a DA change cannot be credited to size alone.
- **It is not a stronger model.** A 7B at 20N spends 1.1× the compute of the 3B at 100N. A rough Chinchilla-style
  loss ordering (English constants, ordering only) puts it level with the 3B (excess loss 0.49 vs 0.50, against
  0.59 for the 1.7B). The 5B at 100N and the 7B at 40N sit clearly below the 3B (0.42 and 0.44). So D = 20N tests a
  larger reference of about the same quality, not a better reference. It also may not lift belebele, MMLU or
  INCLUDE above chance, which is one reason to go above 3B at all.
- **Schedule and LR.** The LR comes from the 6ND law at the run's own budget, as on every rung, so it differs from
  what a 100N 7B would use. Warmup (4 %) and WSD decay (20 %) stay proportional. The ladder's 1×C checkpoint of a
  100N run is not equivalent, because it is taken before the decay.
- **What it keeps.** Same data builds, the same sample order family, the same architecture rules, the same
  checkpoint grid (60 saves, since it runs past 60,000 iterations) and the same evaluation.

### Benchmarks and checkpoints to evaluate

- The `auto` group (49 benchmarks, `rf_` and `rfgm_` twins included) on each run's trained languages, as for every
  ladder run, with samples logged so that the bBPB twins exist. Per-language BPB at the same checkpoints.
- The 12 checkpoints of `due_iters`: the ten tenths, plus 85 % and 95 %. The noise window (rule 4) needs 80, 85,
  90, 95 and 100 %, so five of the twelve are the minimum if evaluation must be cut. DA-size reads the final.
- Gate: the trained-runs Wilson rule at 7B, as the 3B column of the committed mask. The 7B is read only by rq10
  (`above_reference=True`), never by a table whose reference is 1.7B (rule 10).

### Power: what four 7B runs can and cannot show

**Direct paired difference (DA to 7B minus DA to 1.7B, identical decisions).** With the variance driven by
configuration families, the MDD scales about as 1/√families. From the 3B rung's MDD of 0.11–0.15 over 6 families:

| families at the new reference | MDD (80 % power, two-sided 5 %) |
| --: | --: |
| 3 | 0.16–0.21 |
| 4 (recommended) | 0.13–0.18 |
| 6 | 0.11–0.15 (the 3B rung today) |
| 8 | 0.10–0.13 |

**To detect a 0.05 change directly** needs 6 × (MDD / 0.05)², about **29–54 families** at the new reference. The
whole 1.7B row holds 32. So a direct test at 0.05 means re-training most of the 1.7B row at 7B: about 58k
node-hours at 20N and 290k at 100N. Adding tasks does not substitute, for the reason in fact 1 above.

**Trend fit (b2).** The trend model DA = b0 + b1 log2(r/p) + b2 log2(r) uses every (proxy, reference) cell and is
the more powerful reading. On the 3B block the half-width of b2 is about 0.02 per doubling. Adding a 7B reference
on four families lengthens the lever arm from about 3.1 to about 4.3 doublings, so the half-width should stay near
0.015–0.025 per doubling. Over the 2.1 doublings from 1.7B to 7B, that bounds the change to about ±0.03–0.05,
**conditional on DA being linear in log2(reference)**. This is the only affordable route to a statement at the
0.05 scale, and it must be presented as a model-based bound, not a direct test.

## Recommendation

1. **During the rebuttal: Tier A1 + A2 + A3, about 600–900 node-hours.** It refreshes the public-model evidence on
   the current task list, adds bBPB above 3B, measures checkpoint noise at 32–70B and brings the between-lab MDD
   to about 0.04–0.05. It answers "do the two stages behave the same above 3B?" for between-lab decisions only,
   and must be worded that way (D10's safe wording).
2. **For the camera-ready: four 7B runs at D = 20N (A-L8, A-L15, A-L30, A-L50, deep, seed 1904), about 7,200
   training node-hours (5,350–9,000) plus about 500 of evaluation, near the cost of the 3B rung (about 9,800 at the
   iteration-time rate).** This is the
   cheapest option that lets us write "DA to a 7B reference is X, against Y at 1.7B and Z at 3B on the same
   decisions, difference [CI]". The interval will be wide (MDD about 0.13–0.18 on the direct difference), and the
   trend fit bounds the change per doubling to about ±0.02. We would write "no detectable change" or "a change of
   at least …", never "the same". It must also say that the reference is compute-optimal (20 tokens per parameter)
   and about as strong as the 3B, so it tests reference size, not a stronger reference.
3. **If the allocation allows twice that, run the same four at D = 40N instead (about 14,400 node-hours).** That is
   a 7B clearly stronger than the 3B, still without new data builds (282B draws 141B multilingual, which needs the
   165B builds already staged for L8, L15, L30 and L50, and 141B of English from the existing 184B build). The 5B at D = 100N (about
   18,300) is the only option that keeps the ladder's 100 tokens per parameter exactly, and it is one rung up, not
   two.
4. **Before committing any training:** time one 7B layout on one node (TP, micro-batch, ms per iteration) to
   replace the ±25 % cost band with a measurement, and check that the 7B checkpoints convert to HF and evaluate.
   Rerun the cost accounting's `sacct` query with `-D` (read-only) to settle the 3B figure, and flag row L7's 3B
   value (1,216) as a lower bound until then.

### One sentence for the rebuttal

"For the camera-ready we will add four 7B models trained compute-optimally (20 tokens per parameter) on the same
four language settings as our 3B scheme-A runs, about 7,700 node-hours (on nodes of four GH200 GPUs, scaled from our measured 3B step time) including evaluation, and report decision
accuracy to that 7B reference against the 1.7B and 3B references on identical decisions with bootstrap intervals,
together with the public-model analysis re-run on our full benchmark suite (with bBPB and late checkpoints of the
32–70B models, under 1,000 node-hours). We will state its power: this design can rule out changes larger than about
0.15 directly, or about 0.05 under a log-linear trend, but not detect a 0.05 change directly."
