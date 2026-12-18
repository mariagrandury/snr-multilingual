# Plan: answering the three ARR reviews

Reviews: [arr-review-01.md](arr-review-01.md) (Uas1), [arr-review-02.md](arr-review-02.md) (LHi5),
[arr-review-03.md](arr-review-03.md) (z9kP). Answers go to `arr-review-0i-answer.md`.

Goal: every reviewer raises the score. z9kP (Overall 2.5, Soundness 2.5) is the swing vote and asks two things,
generalisation above 3B and regret. Uas1 (3) asks for cost, generalisation and the recipe breadth. LHi5 (3,
Soundness 4) asks for reference noise and the English control and is the easiest to move to 3.5.

Starting point: the auto-review work of [arr_review_auto_fixes.md](arr_review_auto_fixes.md) (commit `04c05c24`),
whose scripts (`auto_*.py`) and outputs (`<rq>/pretraining/predictivity/arr/`) are reused, not redone. All ladder
numbers come from the local ladder report the submission used (`data/ladder-report/ladder_report.csv`).

New scripts are named `review_*.py` and write to `<rq>/pretraining/predictivity/review/`. Each reuses the shared
layer (`analysis/utils.py`: `ladder_frame`, `finals`, `design_axes`, `pair_sets`, `pair_agreement`,
`bootstrap_band`, `fixed_population`, `size_matched`, the committed gate mask) and follows `analysis/RULES.md`.

## 0. Blocking issues before any answer is sent

1. **No number is traceable yet.** On 2026-11-25 every `review/` folder is empty, while the three answers quote
   numbers. Each number in an answer must point to a row of a CSV in `review/` (or `arr/`), checked by an
   independent agent. Numbers that no file reproduces are removed.
2. **Two DA populations in the paper.** §5's Figure 3 and its text (59–61 %, 62–68 % → 83–93 %) are on tasks whose
   *median DA* is ≥ 0.66, a selection on the outcome. The §5 summary (0.51–0.56) and every rebuttal number are on
   the gated, unfiltered population. The answers must name the population every time, and the revision makes the
   unfiltered gated population the headline of Figure 3, with the filtered one as a labelled conditional view.
   A reviewer who spots the 0.66 filter will read it as double dipping.
3. **The DataDecide ρ differs between files.** rq13 (`english_only_allenai_snr_da_summary.csv`) gives 0.89
   [0.57, 0.96] on 27 (benchmark, proxy) points, the LHi5 answer gives 0.86 "with all 25 recipes". One number,
   one definition, stated in both places.
4. **The English framing contradicts itself.** The unsubmitted `app_07_snr_monolingual.tex` says SNR "stops
   predicting DA as the models become multilingual", the LHi5 answer says "multilinguality is not what weakens
   them". §K below gives the one reading both results support.
5. **Reference-noise headline.** The LHi5 answer leads with a plug-in ceiling of 0.62 that its own sensitivity
   lowers to 0.54–0.57, 0.01–0.04 above the proxies. Lead with the range [0.54, 0.62], not its upper end.

## 1. Checklist: every point, its answer, its evidence

Status: ✅ strong, ⚠️ answered weakly, ❌ unanswered. Priority: **M** must-have for a score change, **S** should, **N** nice.

### Uas1 (Overall 3, Soundness 3, Confidence 4)

| Point | Planned answer | Evidence | Status | Prio |
|---|---|---|---|---|
| S1 218 models, substantial evidence | open the answer by building on it, the ladder is what makes the cost and trend analyses possible | Table 3, App. A | use | – |
| S2 important practical question | tie to the cost analysis (§L): the question now has a compute answer | §L | use | – |
| S3 measurability, scaling, agreement, scoring | the new appendices extend each of these | – | use | – |
| W1 DA treats small and large reversals alike, no cost | §A regret + weighted DA, **plus** §A's noise-floor regret and §L's compute-equivalent cost and break-even | `review/regret_*.csv`, `review/cost_*.csv` | ⚠️ regret exists, but no noise floor and no compute framing | M |
| W2a most conclusions ≤ 1.7B, few 3B | §D trend inside the ladder + §J public models up to 70B | `review/scale_trend_*.csv`, `review/external_*.csv` | ⚠️ "no claim beyond 3B" is honest but does not move a score | M |
| W2b one architecture and recipe | the ladder varies depth, activation, optimizer (list them with DA per axis) | `rq02` per-axis DA | ✅ | S |
| W2c fixed 50 % English, other multilingual strategies | §J5: the 36-model sweep varies the English share (fwEdu30/60/90) with three seeds, a replication under another recipe | `pretraining_custom` parquet | ❌ not in the answer | S |
| W3 3B configurations inconsistent | §E: six runs, Table 3 fixed | `data/rq2_3b/`, `app_01_model_ladder.tex` | ✅ | M (cheap) |
| C reformulation check in six languages only | §F every-language check | `rq00_task_reformulation/review/` | ✅ add multiple-comparison note | S |
| Reproducibility 2, Datasets 1, Software 2 | §I: an anonymous artifact link now (code, eval CSVs, guide), not only a promise | the anonymous site of footnote 2 already exists | ⚠️ promise only | M (cheap) |

### LHi5 (Overall 3, Soundness 4, Excitement 3.5, Confidence 4)

| Point | Planned answer | Evidence | Status | Prio |
|---|---|---|---|---|
| S1 important, practical, harder when multilingual | agree, and §K now separates what is multilingual | §K | use | – |
| S2 218 controlled models, a resource if released | §I anonymous link | – | use | – |
| S3 letter-format MCQ uninformative, cloze and BPB help | §L shows BPB and cloze are also the cheapest reliable choice | §L | use | – |
| Limitations honest | thank, and list what the revision adds to them | – | use | – |
| W1 how much low agreement is reference noise | §B ceiling decomposition, decisive pairs, three-seed 1B test, §J5 three-seed reference in the 36-sweep | `rq02_decisive_pairs/review/` | ✅ fix the headline (§0.5) | M |
| W2 English-only control on the same ladder | §C + §K, one consistent reading | `rq04_surrogates/review/`, `rq13_english_only/` | ⚠️ contradicts app_07, numbers differ | M |
| Typo L381–382 | the submitted PDF reads "Full results are in Figure 7." Say so plainly and reflow, drop "we will recheck" | `arr_submission.pdf` p. 5 | ⚠️ wording | M (cheap) |

### z9kP (Overall 2.5, Soundness 2.5, Confidence 3)

| Point | Planned answer | Evidence | Status | Prio |
|---|---|---|---|---|
| S important, underexplored, thorough, negative findings valuable | open with it, and make the negative finding actionable (§L) | – | use | – |
| Main weakness: generalisation above 1.7B / 3B | §D + §J | as above | ⚠️ | M |
| Q1 confidence beyond 3B | §J: gate pattern at 7–70B, line agreement 1B → 13B and 7B → 32B, SNR at 7–9B | `reference_hf` parquet | ❌ only in-ladder evidence | M |
| Q2 practical regret | §A + §L | as above | ⚠️ | M |
| Q3 benchmark coverage, low-resource languages | §G, with the minimum detectable difference stated | `rq02_decision_accuracy/review/` | ✅ low power stated | S |
| Reproducibility 3, Datasets 1, Software 1 | §I | – | ⚠️ | M (cheap) |

## 2. Analyses on the ladder

### A. Regret of proxy decisions — `rq02_decision_accuracy/review_regret.py`

As implemented: per decision, regret = |Δ_ref| when the proxy orders the pair unlike 1.7B (½|Δ_ref| on a proxy
tie). Normalised regret = Σ regret / Σ |Δ_ref| = 1 − |Δ_ref|-weighted DA (oracle 0, random 0.5). Regret in seed SDs,
costly reversals (wrong and z > 2). Developer views: benchmark mean, suite mean, best of a one-axis decision set.
Accuracy (gated), bBPB, per-language BPB, mono- and multi-axis, per proxy size.

Add (**M**):

- **Noise-floor regret.** Δ_ref is itself noisy, so a proxy that knew the true order would still "lose" against a
  single-seed 1.7B. Report the regret of a reference replicate at the same size against the reference: at 1B, seed
  1904 decisions scored against the replicate seeds (28, 1797) on the four replicated families, and the
  deconvolved oracle of §B at 1.7B. The answer then says "x of the 0.39–0.47 is the reference's own noise".
- **Costly reversals are a conditional quantity.** z > 2 is selected on the observed Δ_ref, so the gain on those
  pairs is inflated (winner's curse). Say "on pairs the reference separates by > 2 noise units", never "on large
  true effects".

### B. Reference noise — `rq02_decisive_pairs/review_reference_noise.py`

As implemented: family-pooled seed SD with three sensitivities, plug-in and deconvolved ceilings, DA by z bin,
decisive pairs, the three-seed 1B test. Keep. Changes: lead with the ceiling range (§0.5). The three-seed test
has every interval including 0, so state its minimum detectable gain (about the CI half-width) and never write
"no gain". Add the 36-sweep three-seed reference (§J5) as a second, better-powered test.

### C. English control for the surrogates — `rq04_surrogates/review_english_surrogates.py`

As implemented. Fold into §K for the answer.

### D. Beyond the reference, inside the ladder — `rq10_size_generalisation/review_scale_trend.py`

As implemented: DA(p, r) for every p < r, fixed-ratio trend per doubling of r, decisive-at-1.7B stratum, 3B
block, effect size vs seed noise. Changes: phrase the flat trend as a bound ("at most +1.2 points per doubling at
95 %"), the bBPB trend as a decline, the 3B comparison as a paired bootstrap of the difference on identical
decisions with its minimum detectable difference (≈ 0.14). The decisive-at-1.7B stratum is selected by the
model it is closest to, which the answer already says, keep it.

### E. 3B configurations

Six runs, deep, seed 1904: scheme A at K ∈ {8, 15, 30, 50}, B at K ∈ {8, 15}. bBPB on five (A-K30 has none). Table 3
already corrected in `app_01_model_ladder.tex`. Done.

### F. Reformulation consistency — `rq00_task_reformulation/review_reformulation_consistency.py`

As implemented. Add the multiple-comparison reading: 57 Belebele and 21 INCLUDE languages tested at 2.5 SE expect
about one false flag, so every flag is read after Holm (one-sided, over the languages of a family and check;
`reformulation_consistency.csv`, `p_holm_*`). Four languages survive: Belebele **tha_Thai** (cross-lingual check,
−4.1 SE, p_holm 0.0007; robust z p_holm 0.002), INCLUDE **azerbaijani** (agreement z 5.16, p_holm 3e-6; answer-key
flips z 4.50, p_holm 7e-5), INCLUDE **arabic** on agreement only (z 2.98, p_holm 0.028, borderline; flips p_holm 0.95),
and Belebele **azj_Latn** on the robust-z cross-lingual check only (p_holm 0.047; the SE test gives p_holm 0.26).
The robust z is not exactly normal, so the p values are approximate. Write "flagged for manual review", not
"broken"; Arabic and azj_Latn are borderline flags, not "not flagged after correction".

### G. Coverage and low-resource languages — `rq02_decision_accuracy/review_coverage.py`

As implemented. State the minimum detectable tier gap (≈ 0.2 at 1B, from the ±0.18–0.21 intervals), so "no
detectable dependence" is read as "smaller than 0.2 or undetectable here". Leave-one-family-out is a robustness
range, not a test, so no p-values.

## 3. Extensions

### J. Above 3B with public models (z9kP main + Q1, Uas1 W2) — **M**

Nothing trained by us exceeds 3B. Public base models of the same benchmarks show whether the two stages of the
paper (measurability, then decision reliability) behave the same at 7–70B. Different harness snapshot, old task
list (no `rf_` twins, no bBPB, accuracy only), unknown and much larger token counts, possible contamination: every
result is a model-size statement, not a parameters-at-5C one, and is never pooled with the ladder.

Data that exists:

- `src/signal-and-noise/data/multilingual_snr/data/reference_hf-00000-of-00001.parquet`, base releases only:
  gemma-3 (270m, 1b, 4b, 12b, 27b `-pt`), Qwen3 (0.6B, 1.7B, 4B, 8B, 14B `-Base`), OLMo-2 (0425-1B, 1124-7B, 1124-13B,
  0325-32B), Olmo-3 (1025-7B, 1125-32B), Apertus (8B, 70B `-2509`), tiny-aya-base (3.3B). Exclude every `-it`,
  `-Instruct`, `-SFT`, `-DPO`, `-Think`, aya-expanse, plain Qwen3 and SmolLM3-3B-Base (47 tasks only).
  Step series: Apertus-8B-2509 (14 checkpoints), Olmo-3-1025-7B (16), SmolLM3-3B-checkpoints (26).
- `.../pretraining_a06-00000-of-00001.parquet`: apertus3 1B and 3B production runs (28 checkpoints).
- Gate on the external tier: `analysis/rq00_gate_and_curves/all/external/above_random_{mask,scores}.csv`
  (124 tasks, buckets 270M–70B).
- Ladder vs public floors: `rq00_gate_and_curves/pretraining/predictivity/above_random_external{,_lines}.csv`
  (74 shared parent tasks). Already there: the ladder's 1.7B reads 64 % of them, Qwen3-1.7B-Base 93 %,
  gemma-3-1b 65 %, OLMo-2-1B 67 %, every public model ≥ 7B 85–99 %.
- Line agreement 1B → 12–14B: `rq02_decision_accuracy/pretraining/predictivity/public_ladders_da_size{,_pairs}_multi_axes.csv`
  (54 gated tasks, DA 0.87 / 0.76 / 0.57 against majority baselines 0.80 / 0.81 / 0.56, informative +0.07 / −0.06 / +0.02).

Analyses (`rq10_size_generalisation/review_external_scale.py`, light, finals only):

- **J1 Measurability at 7–70B (M).** Per public base model, the share of shared parent tasks above chance (the
  committed per-model Wilson rule), split by answer format (letter / cloze / completion) and by the language's
  resource tier. Question: does the letter-format penalty and the low-resource penalty persist at 7B+, or close?
  95 % CI: cluster bootstrap over benchmark families (tasks of one family share items and format), 1,000 reps.
  Difference letter − cloze per bucket with the same paired bootstrap. Expected use: "the measurability failure is
  a size and data floor that public models clear by 7B on n of 74 tasks, except …".
- **J2 Do small members of a line rank recipes like the large ones (M).** A line is a design variant, a bucket
  is a rung. Only cells with ≥ 3 line pairs (rule 5):
  (i) 1B → 12–14B: gemma-3, Qwen3 (1.7B), OLMo-2, 3 pairs (exists).
  (ii) 4–8B → 27–70B: gemma-3 4B → 27B, OLMo-2 7B → 32B, Olmo-3 7B → 32B, Apertus 8B → 70B, 6 pairs.
  Report DA beside the majority baseline and their difference (informative DA). Inference unit: the line, not the
  task. With 3–4 lines, the task bootstrap understates uncertainty, so report leave-one-line-out ranges as the
  interval and the task-family cluster bootstrap only as a secondary band. Question: is informative DA higher at
  (ii) than at (i)? Read as "between-lab decisions, large effects", an upper bound for the ladder's controlled
  one-axis decisions, never as the same quantity.
- **J3 SNR at 3–8B (S).** Checkpoint noise from the step series on rule 4's window (last 20 %, detrended residual
  SD): Apertus-8B 7 points (2.10M–2.63M), Olmo-3-7B 7 points (1.13M–1.41M, crosses its mid-training switch, flag),
  SmolLM3-3B 9 points. Signal = spread of the four 7–9B base models (Qwen3-8B, OLMo-2-7B, Olmo-3-7B, Apertus-8B).
  Compare **ranks only** with the ladder's 1.7B SNR over shared tasks (Spearman ρ, cluster bootstrap over
  families), since the between-lab signal is not the ladder's design signal. Question: are the tasks with high SNR
  at 1.7B still the high-SNR ones at 8B?
- **J4 Floors over tokens (N).** Token at which each task leaves chance in the three step series and the a06 1B/3B
  runs (`next_analyses.md` B2). Only if J1–J3 land early.
- **J5 A second recipe with three seeds everywhere (S, also feeds §B).** The finished 36-model sweep,
  `data/multilingual_snr/data/pretraining_custom-00000-of-00001.parquet`: 175M, 350M, 600M, 1B × fwEdu30/60/90 (the
  English share varies, about 10/20/30 % of 300 parts, to verify) × seeds 28, 1797, 1904, 103B tokens each, acc only,
  reference 1B. Gate with the same Wilson rule on these runs. DA-size of 175M–600M against 1B on the English-share
  decision (3 mixtures, 3 pairs), for (a) seed 1904 against seed 1904, (b) all 9 proxy-seed × reference-seed
  combinations (the seed spread of DA itself), (c) three-seed means at both ends, (d) the seed null. 95 % CI:
  cluster bootstrap over task families, with seeds resampled within mixture. Answers Uas1 W2c (another
  multilingual strategy, another English share) and LHi5 W1 (a real three-seed reference). Never pooled with the
  ladder (`CLAUDE.md`), stated as a replication.

### K. The English comparison, one reading (LHi5 W2) — **M**

What the submitted paper already says: the intro (prior DA work is English-only, monolingual findings "cannot be
transferred directly"), §2 (English estimates "do not transfer directly"), §4.3 + App. D.4 (on K = 1, 17 of 39 English
accuracy tasks scale predictably, the common English benchmarks among them), App. E.5 Figure 15 (English HellaSwag
predicts the other languages' 1.7B ranking at 0.45 against 0.78 among the K = 8 languages), §6 (surrogates were
"studied in English settings"). Not submitted but computed: `app_07_snr_monolingual.tex` from
`rq13_english_only/allenai_snr.py` (DataDecide ρ 0.89 [0.57, 0.96], K = 1 0.46, K = 2 0.43, K = 15 0.04, K = 30 −0.10, nine
OLMES tasks) and rq07 (SNR of the nine shared tasks agrees with DataDecide at 1B, Pearson 0.75, Spearman 0.78).

One appendix, four layers, each with a 95 % cluster bootstrap over benchmarks:

1. **Our code reproduces the English result** (rq13 DataDecide ρ, rq07 SNR agreement with a CI added, 9 tasks).
2. **Same benchmarks, English vs non-English tasks** (§C): no difference on parallel families. Report the
   difference English − non-English with its CI, since "no weaker" with [0.40, 0.80] on 15 clusters is low power.
3. **Same English tasks, English-only vs multilingual models** (rq13: K = 1 0.46 → K = 15/30 ≈ 0) and the
   language-mismatch DA (English-task DA 0.48–0.49 on K = 15/30 decisions, which only change non-English data).
4. **Same pair count on DataDecide** (subsampled to 4 and 8 recipes: median ρ 0.56 and 0.73) and, new (**S**), the
   **scale trend on DataDecide** with `review_scale_trend`'s code: DA of 150M–750M against 1B, subsampled to our pair
   count. If DataDecide DA rises with proxy size and ours does not, the flat trend is not explained by the small
   reference alone. Data: `data/data/core-00000-of-00001.parquet`, `model_type == "datadecide"`, 4M–1B.

The reading all four support: surrogates weaken for two setup reasons (few configurations per decision, effects
close to seed noise) that apply in English too, and for one multilingual reason, decisions that move data in
languages a benchmark does not test. The intro and §6 claims are rewritten to say this, the answer and app_07
use the same sentence.

### L. The cost of unreliable decisions (Uas1 W1, z9kP Q2) — **M** (L1–L3), **S** (L4), **N** (L5)

`rq02_decision_accuracy/review_cost.py`, reading §A's and §B's CSVs, no new model reads.

- **L1 Cost of a proxy (M).** Per size, N (non-embedding), D = 100N, C = 6ND, its share of a 1.7B run, and the
  measured cost per run from `plan/compute-costs.json` / `src/pretrain/compute_cost.py` (kept pretrain node-hours
  per cell). From Table 2 and the 2026-10-11 accounting (pretrain node-hours ÷ cells at that size, to be replaced by
  the per-cell attribution):

  | size | D | 6ND (FLOPs) | share of 1.7B | node-h per run | share of 1.7B |
  |---|---|---|---|---|---|
  | 90M | 9.3B | 5.2e18 | 0.3 % | ~6 | 1.1 % |
  | 175M | 17.6B | 1.9e19 | 1.1 % | ~16 | 2.8 % |
  | 350M | 34.4B | 7.1e19 | 4.2 % | ~51 | 8.9 % |
  | 600M | 59.5B | 2.1e20 | 12.6 % | ~105 | 18 % |
  | 1B | 94.4B | 5.4e20 | 32 % | ~236 | 41 % |
  | 1.7B | 167.2B | 1.7e21 | 100 % | ~577 | 100 % |
  | 3B | 299.7B | 5.4e21 | 321 % | ~1,216 | 211 % |

  6ND omits the tied 131k embedding and small runs use the GPUs less well, so the measured share is the honest
  one. Add evaluation node-hours per run (eval + bpb rows of the same file).
- **L2 Regret in compute units (M).** Convert accuracy regret into the reference compute that buys the same
  gain: the slope of the suite-mean gated accuracy per doubling of compute between 1B and 1.7B (and 1.7B → 3B on
  the six 3B families). Compute-equivalent regret = regret ÷ slope, in doublings, then in % of the reference run.
  95 % CI: joint two-way bootstrap (tasks, families) of numerator and slope, percentile interval of the ratio, and
  say when the slope's interval nears 0 (an unstable ratio). Same for bBPB and BPB in their units.
- **L3 Cost–regret frontier and break-even (M).** One table and one figure: x = cost share (L1), y = normalised
  regret net of the noise floor (§A), one point per (proxy size, scoring, aggregation: single task / benchmark mean /
  suite mean), with 95 % CIs on y. Mark the Pareto set. Expected message: per-language BPB or suite-mean accuracy at
  a 90M–350M proxy dominates single-task accuracy at 1B. Break-even per proxy: a k-way decision at the proxy costs
  k·C_p, at the reference k·C_r. Deciding at the proxy pays when k(C_r − C_p) > compute-equivalent regret × C_target,
  with C_target the run the decision is for. Report the C_target (in multiples of a 1.7B run) at which each Pareto
  point stops paying, assuming the 1.7B gain carries to the target (stated as an assumption, §D bounds it to 3B).
- **L4 Seeds or size (S).** At matched cost, 3 seeds at 600M (38 % of 1.7B FLOPs) against 1 seed at 1B (32 %), and 3
  seeds at 175M against 1 at 350M. Empirical where replicates exist (175M, 600M: deep K = 1, 2, 50, 1B: K = 1, 2, 30,
  30-B): DA of the three-seed mean against one seed on identical decisions, paired bootstrap of the difference.
  Model-based for m = 1–8 seeds: P(sign agreement) from each pair's proxy gap and s/√m, under the four seed-SD
  estimates of §B, so the answer gives a range. Expected message for accuracy: neither more seeds nor 1B reaches
  DA 0.75 on a single task, aggregation does. Low power and few replicated families: say which decisions it covers.
- **L5 An ablation campaign (N).** Expected cumulative regret over the six axes of §3.1 at one proxy, assuming
  additive effects (stated). Only as one sentence in the discussion.

## 4. Statistical requirements, per number

Every number and figure carries a 95 % interval and names its resampling unit. Default unit: the two-way cluster
bootstrap of `auto_reference_noise.boot` (tasks with their `rf_` and `bbpb_` twins as one cluster, and design
families), 1,000 reps.

| Quantity | Interval and unit | Flaw to avoid |
|---|---|---|
| DA, weighted DA, normalised regret (A) | two-way: task clusters × families | Δ_ref noise counted as proxy error (add noise floor) |
| Costly reversals, DA on decisive pairs (A, B) | two-way | selected on observed Δ_ref, conditional, winner's curse on its gain |
| Ceiling (B) | two-way + four seed-SD estimates + deconvolution | plug-in biased up, lead with the range |
| Three-seed 1B test (B, L4) | paired two-way on identical decisions | low power stated as "no gain" |
| Trend per doubling (D) | refit OLS on each replicate, two-way | cells share proxies and decisions, so no OLS SE. Flat = bound, not absence |
| 3B vs 1.7B (D) | paired bootstrap of the difference, same decisions | MDD ≈ 0.14, say it |
| §5 Figure 3 | two-way | 0.66 median-DA filter is selection on the outcome (§0.2) |
| English vs non-English ρ (C, K) | cluster bootstrap + matched draws | difference CI missing, 15 clusters |
| DataDecide subsampling (K) | percentile over 2,000 recipe subsets | compares a spread of subsets with one point estimate, show both |
| External gate shares (J1) | cluster bootstrap over families | parents only (rule 6), base releases only, contamination |
| Line agreement (J2) | leave-one-line-out, family bootstrap secondary | 3–4 lines, the task bootstrap is not the inference unit, majority baseline |
| External SNR ranks (J3) | family bootstrap of Spearman ρ | levels not comparable, between-lab signal |
| 36-sweep DA (J5) | family bootstrap, seeds within mixture | 3 pairs only, DA lattice, harness differs, never pooled |
| Compute-equivalent regret (L2) | joint bootstrap of ratio | slope near 0 makes the ratio explode |
| Frontier (L3) | CI on regret, cost is measured | extrapolation to C_target is an assumption |
| Reformulation flags (F) | item bootstrap SE | 78 tests, Holm |
| Tier gaps, coverage (G) | two-way with languages | MDD ≈ 0.2, leave-one-out is a range not a test |

Across the rebuttal, the number of reported intervals is large. Claims rest on the pre-planned headline per point
(listed in §5), the rest are descriptive and labelled so, which avoids reading the most favourable of many cuts.

## 5. Order and priority

| Order | Item | Prio | Headline it must produce |
|---|---|---|---|
| 1 | §0 blockers: traceable numbers, one DA population, one DataDecide ρ, one English reading | M | – |
| 2 | §A + noise floor, §L1–L3 | M | share of attainable gain lost, net of noise, and the cost–regret Pareto set |
| 3 | §J1, §J2 | M | gate share at 7B+, informative line DA at 1B → 13B vs 7B → 32B |
| 4 | §B (headline fixed), §D | M | ceiling range, trend bound per doubling |
| 5 | §C + §K layers 1–3 | M | English − non-English ρ difference with CI, one sentence for the intro |
| 6 | §E, typo, §I anonymous link | M (cheap) | – |
| 7 | §J5 36-sweep, §L4, §K layer 4 scale trend, §J3 | S | replication under another English share, seeds vs size |
| 8 | §F, §G notes | S | – |
| 9 | §J4, §L5 | N | – |

Per reviewer, the must-haves that move the score: z9kP §J + §L + §D, Uas1 §L + §J + §E + §I, LHi5 §B + §K.

## 6. Process

1. Build shared caches once (ladder finals with the 3B rung, the base-model subset of `reference_hf`). Heavy
   recomputation runs on the cluster, never on the 8 GB laptop.
2. Implement A (noise floor), J, K4, L in parallel, one agent each, reusing the shared layer.
3. Review loop: independent reviewers read every new script for logic errors, population mismatches, leakage,
   the flaws of §4 and RULES violations, until a round finds no substantive issue. `check_rules.py` passes.
4. Revise the three answers: straight to the point, every claim with its number, population and interval,
   following `.claude-shared/skills/draft/AGENTS.md`. Then independent agents check every number against the CSVs.
5. Nothing is committed without the review skill and approval.

## §K corrections (2026-11-25, after `review_english_reading.py` and `review2_english_control.py`)

Sources: `rq13_english_only/pretraining/predictivity/review/english_reading_layers.csv` (layers 1–4),
`.../review2/english_control_da.csv` and `english_control_rho.csv` (the like-for-like control),
`english_only_allenai_snr_da.csv` (the 27 DataDecide points), `documents/snr_multilingual_preliminary.pdf`.

### K-a. The DataDecide ρ is a reproduction check, not an estimate

- **What it rests on.** 9 OLMES tasks × 3 proxies (150M, 300M, 750M → 1B) = 27 points, 8 families (ARC-Easy and
  ARC-Challenge are one). The proxy sizes add almost no independent information: within each size the 9-task ρ is
  already 0.90–0.98, and the task-mean ρ over the 9 tasks is 0.98. The effective n is 8–9 benchmarks.
- **Why the two intervals differ.** Same point estimate (0.895), different resampling unit. `allenai_snr.summary`
  (the submitted app_07, 0.89 [0.57, 0.96]) resamples the 9 tasks as independent; `review_english_reading.layer1`
  resamples the 8 families, ARC kept together ([0.44, 0.96]). With 8–9 clusters a percentile bootstrap is itself
  unstable in its lower tail (it moves by 0.13 when one cluster is merged), and both understate the uncertainty.
  Use the family interval, **0.89 [0.44, 0.96]**, in app_07 and every answer, and add the leave-one-family-out range
  (0.80–0.93).
- **What 9 tasks can support.** That our SNR and DA code reproduces the strong SNR–DA relation of Heineman et al.
  on their own tasks and models (the sign and rough size, "ρ well above 0.4"). It cannot support a precise level,
  and it says nothing about tasks near chance, since all nine are well above chance on DataDecide. Phrase it as
  "a reproduction check of our implementation", never as "SNR predicts DA at ρ = 0.89".
- **The ladder-vs-DataDecide SNR agreement (n = 9).** Pearson (log10) 0.75 [0.33, 0.97], Spearman 0.78 [0.27, 1.00],
  8 families. It compares two different quantities (our 1.7B SNR, their 1B SNR) and mostly shows that the same
  benchmarks are high-SNR on both ladders (ARC, MMLU-RF, HellaSwag). Not worth quoting in the rebuttal; at most one
  clause in app_07, with its interval. The stronger code check would be our code's SNR on DataDecide against the
  values Heineman et al. publish (not computed).

### K-b. The preliminary report (bachelor thesis, `documents/snr_multilingual_preliminary.pdf`)

- **What it did.** 99 DataDecide models (11 corpora × 9 sizes, 4M–1B, one seed, 6198), final checkpoints, 29
  lm-eval multilingual tasks, accuracy, Pearson R between SNR and DA, no interval, no above-chance gate, the number
  of points not reported. English tasks R = 0.594; non-English R = 0.045; R = 0.293 after dropping three
  "most unstable" tasks. On the seven-task subset R = −0.088, 0.572 without the same three.
- **The evaluations are not in this repo.** No DataDecide eval on a multilingual task exists in
  `src/signal-and-noise/data/` (the `core` parquet has the 244 OLMES/English tasks only), in
  `data/multilingual_snr/`, in the root `data/`, or in the sibling `legacy-signal-and-noise` and
  `legacy-snr-multilingual` checkouts. The thesis is the only record, so none of its numbers can be recomputed or
  given an interval.
- **Weaknesses that bar quoting its numbers.** No CI (R = 0.045 vs 0.594 cannot be tested without n); the 0.293 is
  selected on the outcome (tasks dropped for being unstable); the three dropped tasks are named inconsistently
  (click, bangla_mmlu, belebele in Figures 6–7 and §6.3; bangla_mmlu, egyhellaswag, belebele in §6.2); Pearson on a
  bounded DA; one seed.
- **Never referenced, never cited (2026-11-25, replaces the earlier "withheld for anonymity" wording).** The thesis
  is unpublished and its author is a co-author of this paper, so it is not a prior work: no citation, no "a
  preliminary study observed", no footnote, in the rebuttal, the anonymous revision or the camera-ready. The
  internal source path above is for us only.
- **How it can be used.** Only as our own new result. If the DataDecide multilingual result goes into the
  rebuttal, it is stated in the first person as an analysis we ran ("we evaluated 99 DataDecide models (4M–1B,
  11 corpora) on 29 multilingual tasks") with the note "we will add this analysis to the paper", and only with
  numbers we recomputed under our rules, never the thesis's R values. The reading it supports is the gate-first
  one: English-only models score near chance on non-English tasks and SNR stops tracking DA there, a
  measurability effect (the paper's stage 1).
- **What blocks recomputing it now.** The 99 × 29 evaluations are not in any local file (checked 2026-11-25: the
  five `multilingual_snr/data/` parquets have no DataDecide model, the `core` parquet has DataDecide on the 244
  English OLMES tasks only, `~/.cache/huggingface` holds one SmolLM2 model, no W&B export exists in the repo), and
  not on the public Hub (`multilingual-snr` has only `samples`). They are probably in the private
  `multilingual-snr/multilingual-snr-eval-results` (the local copy is the five custom/reference/a06/distillation/
  posttraining splits, so it is not the full dataset) or in W&B `snr-experiments`. Fetching them needs a token on a
  machine the user approves; read-only.
- **The rebuttal-grade version, once the rows are local.** (1) Finals, one row per (model, task), accuracy.
  (2) Gate (rule 1): a task counts at a size when ≥ MIN_SHARE of the 11 corpora clear the one-sided Wilson bound over
  chance (`above_random.above_chance`, item counts from `num_instances`). Report the share of non-English tasks
  that pass per size first; that is the stage-1 result. (3) DA-size against 1B over the 55 corpus pairs per task
  (`utils.pair_agreement`), proxies 150M–750M; SNR at 1B from the DataDecide SNR code already used for app_07.
  (4) Spearman ρ(log SNR, DA) per language group (English, non-English), on gated tasks, and the difference
  English − non-English. (5) 95 % CI: cluster bootstrap over benchmark families (`grids.base`), the same
  replicates for the difference; no task dropped for being "unstable". (6) State the number of tasks and families
  per group; with 29 tasks the non-English ρ interval will be wide, so give its minimum detectable difference.

### K-c. Reconciling the two English controls

| comparison | decisions | DA (EN-only) | DA (multilingual) | difference [95 % CI] | source |
|---|---|---|---|---|---|
| rq13 layer 3, 9 OLMES tasks | L1's 6 pairs vs L15's 6 pairs | 0.71 [0.56, 0.83] | 0.48 [0.36, 0.62] | +0.22 [0.01, 0.44] | `english_reading_layers.csv` |
| review2, all pairs, EN tasks | L1's 6 pairs vs L2/L15/L30 | 0.61 [0.54, 0.67] | 0.49 [0.47, 0.51] | +0.11 [0.05, 0.19] | `english_control_da.csv` |
| review2, **deep vs shallow only**, EN tasks | the one shared decision | 0.52 [0.48, 0.57] | 0.47 [0.44, 0.50] | +0.05 [−0.01, +0.11] | same |
| review2, deep vs shallow, EN vs ML tasks | the one shared decision | 0.52 [0.48, 0.57] | 0.55 [0.52, 0.56] | −0.02 [−0.07, +0.03] | same |

- The first two rows compare **different decisions**: L1's other five pairs swap the English source (DCLM-edu,
  DCLM without the edu filter, FineWeb), the decisions with the largest effects on English tasks; L15/L30 pairs move
  T and the non-English language list, which barely move English scores. On the decision both share, depth, the
  English-only models do not rank English tasks detectably better (+0.05 [−0.01, +0.11]) and not better than the
  multilingual models rank their own languages (−0.02 [−0.07, +0.03]). rq13's per-axis table points the same way
  (L1 depth pairs 0.52, L1 English-source pairs 0.63, L2/L15/L30 depth pairs 0.44–0.49; descriptive, no interval
  computed, 663–1,989 decisions per cell).
- **Round 4: the like-for-like number now comes from a senior script** (`review_scale_trend.py`,
  `scale_trend_da_size_by_L1_both_axes.csv`, `axes == mono-axis, deep vs shallow`; number table row C6): on the K = 1
  English tasks, within K = 1 minus within K > 1, accuracy +0.022 [−0.103, +0.130], bBPB +0.041 [−0.018, +0.108]. It
  compares against every K > 1 depth pair (nine), not only L2/L15/L30, and reports the two scorings separately, so it
  replaces the review2 +0.05 [−0.01, +0.11] below in every answer.
- **The defensible statement:** "Models trained on English alone are not easier to read. On the one decision every
  setting shares (deep vs shallow), DA on English tasks differs by +0.05 [−0.01, +0.11] between English-only and
  multilingual models. The higher English-only DA in the pooled comparison comes from what is decided: an English
  corpus swap moves English benchmarks, a change to the non-English mix barely does." The gap is a decision-content
  (language-mismatch) effect, not a model effect. Low power: the depth comparison cannot exclude a gain of up to
  0.11.
- **Consequences.** (1) app_07's caption ("stops doing so as the models become multilingual") and its last
  paragraph ("a property of multilingual training") are not supported: the K = 15/30 ρ ≈ 0 is read on decisions
  that do not move English data, and DA there is 0.48 [0.36, 0.62], close to chance, so ρ has nothing to rank.
  Rewrite as "SNR tracks DA on English benchmarks when the decision moves English data (DataDecide, K = 1), and
  not when it does not (K = 15/30)". (2) The LHi5 answer and the intro use the K-c statement, and layer 3's +0.22
  is quoted only with the sentence that the decisions differ. (3) The surrogate ρ follows the same pattern:
  ρ(log SNR, DA) 0.31 [0.22, 0.39] EN/EN against 0.05 [0.01, 0.09] ML/EN, but 0.22 [0.19, 0.25] ML/ML
  (`english_control_rho.csv`, all pairs, acc + bBPB), so multilingual models read on their own languages keep
  most of the English-only surrogate signal (difference +0.10 [0.00, 0.18]).
