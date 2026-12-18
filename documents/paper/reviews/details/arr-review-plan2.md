# ARR rebuttal plan, second pass (independent)

Reviews: Uas1 (`arr-review-01.md`, OA 3), LHi5 (`arr-review-02.md`, OA 3, Soundness 4), z9kP (`arr-review-03.md`, OA 2.5, Soundness 2.5).

Every number below comes from the `review2_*` scripts, run on the cached `predictivity` and `predictivity_seeds` (+3B) finals. Unless stated otherwise:

- DA-size on **mono-axis** pairs (one design axis moved, seed 1904), final checkpoints, proxies 90M–1B against the 1.7B reference;
- rule 1 at the proxy and the reference, rule 2 (trained languages), rule 5 (at least three pairs per task and size), parent tasks of one language;
- three scorings: accuracy (all formats, original, RF and LLM-RF), bBPB (against the 1.7B bBPB), per-language BPB;
- 95 % CIs from a two-way cluster bootstrap (1,000 draws) that resamples benchmark-language tasks and design pairs independently (`review2_common.Boot`). Other cluster choices are named where used.

Sanity checks that the analysis layer is right:

- `pair_table` reproduces the committed `da_all_per_task_both_axes.csv` (mono-axis `decision_acc_size_<size>`) exactly, on all 1,324 tasks at 90M and 1,511 at 1B (max abs difference 0).
- `utils.pair_agreement` on 200 tasks at 1B gives the same DA and pair counts (difference 0).
- The regret identity `gain = 2 * gap-weighted DA - 1` (proxy ties counted half) holds exactly (0.0942 both ways, accuracy, 1B).
- The plug-in seed-noise model is checked against the observed 1B test-retest (below).
- The Belebele no-exposure result is re-read from the raw scores of the English-only (K = 1) runs.

## Grouped reviewer points

| id | reviewer | point | type |
|---|---|---|---|
| A | Uas1 W1, z9kP Q2 | DA treats small and large reversals alike, and the cost (regret) of a wrong proxy decision is not quantified | new analysis |
| B | Uas1 W2, z9kP W1, z9kP Q1 | Generalisation beyond 1.7B/3B and to other multilingual pretraining strategies (fixed 50 % English, one recipe) | new analysis + existing 3B appendix |
| C | Uas1 W3 | Table 3 and App. E.6 disagree on the 3B configurations | fix + grid count |
| D | LHi5 W1 | How much of the low agreement is noise in the single-seed reference? | new analysis + existing >2 SD result |
| E | LHi5 W2 | No clean English-only control on the same ladder for the surrogate claim | new analysis + existing rq13 |
| F | z9kP Q3 | Sensitivity to benchmark coverage and to low-resource languages | new analysis |
| G | Uas1 comment | The LLM reformulation is checked by hand in six languages only | new analysis |
| H | LHi5 typo | L381–382 "Full results are in Figure 7 and" | text fix |
| I | Uas1, z9kP reproducibility / datasets / software scores | Release of models, data and code | statement |

## A. Practical cost of unreliable decisions (Uas1 W1, z9kP Q2)

Script: `analysis/rq02_decision_accuracy/review2_regret.py` → `rq02_decision_accuracy/pretraining/predictivity/review2/`.

Computation, per (task, proxy size, mono-axis pair):

- `d_ref`, the oriented gap at 1.7B, and `gap = |d_ref|` (accuracy in points).
- `regret = gap` if the proxy picks the variant the reference ranks lower, `gap/2` if the proxy ties, 0 otherwise. A coin flip has expected regret `gap/2`.
- `gain = 1 - sum(regret)/sum(gap/2)`: the share of the oracle's advantage over a coin flip that the proxy secures (1 = oracle, 0 = coin flip). It is the magnitude-weighted DA (`2 wDA - 1`).
- "Costly" reversal: wrong and `gap > 2 sqrt(2) sd`. "Minor": wrong and within that band. `sd` is the per-task seed sd of one run (`rq05 seed_sd`, replicates at 175M–1B).
- Suite rule: one decision per pair from the mean gap over the tasks of one scoring that both variants read, i.e. what a developer averaging a suite decides. Its bootstrap resamples tasks inside the mean and pairs outside it.

Results (accuracy, `regret_by_size.csv`):

| proxy | DA | gain | mean regret (pt) | mean stake (pt) | costly reversals | minor among wrong |
|---|---|---|---|---|---|---|
| 90M | 0.51 [0.49, 0.53] | 0.10 [0.03, 0.17] | 0.68 [0.58, 0.79] | 1.50 [1.31, 1.74] | 8.2 % [6.8, 9.6] | 83 % [80, 86] |
| 1B | 0.52 [0.50, 0.55] | 0.09 [0.03, 0.16] | 0.74 [0.66, 0.86] | 1.64 [1.48, 1.84] | 7.0 % [5.9, 8.1] | 85 % [83, 87] |

- The median seed sd of one accuracy run is 0.91 points, so the mean regret per decision is below one seed sd.
- bBPB: gain 0.09–0.15, costly reversals 5.6–6.8 %.
- Per-language BPB: gain 0.93–0.98, except 0.73 [0.40, 0.90] at 600M.

Suite rule (`regret_suite.csv`):

- Accuracy averaged over the suite decides 0.70–0.81 of the pairs like the reference, with gain 0.75–0.87. For example 175M: DA 0.81 [0.60, 0.87], gain 0.87 [0.37, 0.91], mean regret 0.04 points.
- bBPB averaged naively over tasks does not help (DA 0.40–0.53).

By axis (`regret_by_axis.csv`, accuracy, pooled proxies):

- DA ranges from 0.46 (optimizer, 3 pairs) to 0.54 (T, 4 pairs).
- The gain is significant only on L (0.11 [0.05, 0.17]) and T (0.14 [0.06, 0.23]).

Message: per-task proxy decisions are close to coin flips, but 85 % of their errors fall on pairs the reference cannot separate from seed noise. The expected loss is about 0.7 accuracy points per decision, below one seed sd. Averaging accuracy over the suite recovers most of the attainable gain.

Revision: add the gain/regret table and figure to App. D next to the ε-sensitivity table, and add one sentence plus the suite result to §4.

## B. Beyond 1.7B/3B and other strategies (Uas1 W2, z9kP W1, Q1)

Script: `analysis/rq10_size_generalisation/review2_scale_trend.py` → `rq10_size_generalisation/pretraining/predictivity/review2/`.

1. Trend within the ladder (`trend.csv`). Accuracy DA-size slope per doubling of the proxy is +0.003 [-0.004, +0.010]. 1B minus 90M is +0.013 [-0.015, +0.038]. bBPB: -0.006 [-0.012, -0.000]. At the upper CI bound, reaching DA 0.75 would take more than 20 doublings, so no extrapolation within our range predicts convergence.
2. Matched proxy/reference ratios on the six 3B families, same tasks, same pairs (`ratio_matched.csv`, multi-axis 15 pairs, 287 accuracy tasks):
   - 1B → 1.7B: 0.52 [0.46, 0.57]
   - 1.7B → 3B: 0.54 [0.49, 0.59], difference +0.02 [-0.03, +0.08]
   - 600M → 1.7B: 0.51 [0.46, 0.56]
   - 1B → 3B: 0.52 [0.48, 0.57], difference +0.01 [-0.05, +0.07]
   - Mono-axis (9 pairs) agrees. bBPB: differences -0.03 [-0.08, +0.02] and 0.00 [-0.06, +0.06].
   - Agreement depends on the proxy/reference ratio, not on absolute scale. This is the evidence for persistence one rung up.
3. Effects against seed noise (`effect_vs_scale.csv`). Share of accuracy mono-axis pairs whose gap exceeds 2 seed sd of a difference:
   - all families: 0.145 [0.130, 0.161] at 90M, 0.186 [0.171, 0.205] at 1.7B;
   - six 3B families: 0.175 [0.144, 0.203] at 1.7B, 0.215 [0.186, 0.249] at 3B;
   - so about 79 % of design decisions are still within seed noise at 3B. bBPB: flat or falling (0.32 → 0.18).
   - Design effects grow slowly against noise. Reliable per-task decisions would need far larger effects or seed-averaged references (see D).
4. Other strategies. The ladder already varies the multilingual strategy along three axes (L, scheme, T), and per-axis DA is 0.48–0.54 on accuracy (`regret_by_axis.csv`). The 50 % English share and the recipe are fixed, which we state as a limitation. We do not claim results for contemporary 7B+ models.

Existing evidence: App. E.6 (3B: 0.49–0.54 accuracy, BPB 0.78–0.91), Figure 13.

Revision: add the ratio-matched comparison and the trend slope to App. E.6. In the Limitations section, state explicitly that the conclusions are established up to 3B and that the ratio-invariance is the reason to expect persistence, not a proof.

## C. 3B configurations (Uas1 W3)

`grid_3b.csv`, `grid_runs.csv`: the six 3B cells are deep, seed 1904, scheme A at K ∈ {8, 15, 30, 50} and scheme B at K ∈ {8, 15}. App. E.6 is right and Table 3 is wrong. B-L30 at 3B was planned and removed before training (scheme B caps L30 at 1.7B), and A-L50 was added.

Corrected Table 3 rows:

- A deep: 3B at K ∈ {8, 15, 30, 50}, 58 runs.
- B deep: 3B at K ∈ {8, 15}, 22 runs.

The total of 218 is unchanged (57 + 23 = 58 + 22). The frame also holds one off-grid 90M SwiGLU L1 cell, which is not counted in the 218 and enters no pair with a 1.7B reference.

## D. Reference noise (LHi5 W1)

Script: `analysis/rq02_decisive_pairs/review2_reference_noise.py` → `rq02_decisive_pairs/pretraining/predictivity/review2/`.

1. **Observed test-retest** (`test_retest.csv`). Two seeds of the same configuration decide the same design pairs alike, accuracy:
   - 175M 0.62 [0.54, 0.71], 600M 0.63 [0.56, 0.71], 1B 0.64 [0.58, 0.70];
   - bBPB 0.57–0.62.
   - Bootstrap over tasks (3–6 pairs).
   - A single-seed reference can be matched by an independent replicate only about 64 % of the time.
2. **Seed-averaged reference** (`averaged_reference.csv`). Four configurations with three 1B seeds, proxies 90M–600M against a single 1B seed (mean of the three single-seed DAs) vs the 3-seed mean:
   - accuracy +0.06 [+0.01, +0.10] at 90M, +0.06 [+0.03, +0.08] at 175M, +0.04 [+0.00, +0.08] at 350M, +0.02 [-0.03, +0.06] at 600M;
   - bBPB +0.01 to +0.05;
   - the DA against the averaged reference is 0.60–0.67 on accuracy.
3. **Noise ceiling at 1.7B** (`ceiling.csv`), plug-in model with per-task seed sd:
   - 81 % [78, 84] of accuracy decisions have a reference gap under 2 seed sds of a difference;
   - a noiseless proxy would reach 0.68 [0.67, 0.70] against the single-seed reference;
   - observed DA is 0.50–0.52, i.e. 2–12 % of the attainable above-chance agreement;
   - bBPB: ceiling 0.67, attained 29–53 %.
   - Check (`ceiling_check_1B.csv`): the model predicts a 1B test-retest of 0.68 against the observed 0.64 (accuracy) and 0.64 against 0.57 (bBPB), so the ceiling is if anything optimistic.
   - Per-language BPB beats the model ceiling (0.84–0.89 against 0.73): seed effects there are partly shared across sizes (same seed, same data order), so the model does not apply to BPB.
4. **DA by reference gap** (`da_by_z.csv`, pooled proxies):
   - accuracy: z < 1: 0.47 [0.45, 0.48], 1–2: 0.53 [0.51, 0.55], 2–3: 0.58 [0.55, 0.62], > 3: 0.66 [0.60, 0.71];
   - bBPB z ≥ 2: 0.67 [0.62, 0.72];
   - BPB z ≥ 2: 0.98 [0.94, 1.00].

Answer: reference noise caps agreement at about 0.68, which accounts for about 0.32 of the 0.48 gap between observed DA and perfect agreement. A seed-averaged reference adds up to 0.06. Proxies still reach only a small part of the attainable agreement on accuracy, more on bBPB.

Discrepancy to flag: the paper's ">2 seed SD: 0.69–0.73" comes from `decisive_pairs.py`, which pools accuracy and bBPB on tasks with at least three decisive pairs. On the unrestricted mono-axis population, z ≥ 2 gives 0.58–0.64 (accuracy) and 0.62–0.69 (bBPB). The revision states the population of that number.

Revision: new App. D paragraph and figure (ceiling, test-retest, averaged reference). Main-text summary rephrased with the ceiling.

## E. English-only control (LHi5 W2)

Script: `analysis/rq13_english_only/review2_english_control.py` → `rq13_english_only/pretraining/predictivity/review2/`.

Design: same seed, same 1.7B reference, same proxies, and four variants per decision in every setting (`english_only.mirror_groups`). The groups are L1 (deep, shallow, DCLM without edu filter, FineWeb) and their mirrors at L2, L15, L30, with all six pairs per group. Three settings:

- EN models / EN tasks: the L1 group on English benchmarks.
- ML models / EN tasks: L2/15/30 groups on English benchmarks.
- ML models / ML tasks: L2/15/30 groups on non-English benchmarks.

For each, DA-size and the Spearman rho between DA and two proxy-only surrogates: rel-std SNR (rq03 `rel_std`, rule-4 window) and early-checkpoint agreement (10 % vs final at the proxy). CIs for rho: bootstrap over tasks.

DA-size (acc + bBPB, pooled proxies, `english_control_da.csv`):

- EN/EN 0.61 [0.55, 0.68]
- ML/EN 0.49 [0.47, 0.51]
- ML/ML 0.58 [0.53, 0.63]
- EN/EN minus ML/ML: +0.03 [-0.05, +0.11]
- Accuracy alone: EN/EN 0.60 [0.51, 0.69] vs ML/ML 0.52 [0.49, 0.55], difference +0.08 [-0.01, +0.18].

Surrogate rho with DA (`english_control_rho.csv`, acc + bBPB):

| | SNR | early agreement |
|---|---|---|
| EN/EN | 0.31 [0.23, 0.39] | 0.19 [0.10, 0.28] |
| ML/EN | 0.05 [0.01, 0.09] | 0.02 [-0.03, 0.07] |
| ML/ML | 0.22 [0.19, 0.25] | 0.22 [0.19, 0.25] |

- EN/EN minus ML/ML: SNR +0.09 [-0.00, +0.18], early agreement -0.03 [-0.13, +0.06].

Message: on the same ladder, English-only models give the same picture. DA is modest, and the surrogates correlate only weakly with it (rho ≤ 0.31, ≤ 0.37 on accuracy). So the weak surrogates are not a multilingual effect: they come from the setup shared by both settings (small effects relative to seed noise, see D). The ML/EN cell is lowest because those decisions change the non-English half of the data, so their true effect on English benchmarks is small.

This qualifies the paper's framing. Fig. 3's "do not transfer to our multilingual ladder" stays true, but the attribution to multilinguality is not supported, and the revision says so. The rho levels here (6 pairs per cell) are not comparable with Fig. 3's (all pairs per task): DA quantised in sixths attenuates rho. The comparison is within this table.

Existing evidence: rq13 README (L1 DA 0.58–0.63 vs 0.45–0.53 on mirrored groups, SNR → DA rho per L).

Revision: add this control as a new appendix and change the §5 wording.

## F. Coverage and low-resource languages (z9kP Q3)

Script: `analysis/rq06_language_transfer/review2_coverage.py` → `rq06_language_transfer/pretraining/predictivity/review2/`.

1. By resource tier (`coverage_by_tier.csv`; tier = smallest scheme-A list that trains the language). Accuracy DA:

   | tier | DA | languages | families / language |
   |---|---|---|---|
   | L8 | 0.52 [0.50, 0.54] | 8 | 14.4 |
   | L15 | 0.51 [0.48, 0.54] | | |
   | L30 | 0.50 [0.47, 0.53] | | |
   | L50 | 0.51 [0.45, 0.57] | 20 | 4.9 |

   - L50 minus L8: -0.01 [-0.07, +0.05]. bBPB +0.11 [-0.04, +0.23].
   - Per-language BPB, which exists for every trained language whatever the benchmark coverage: 0.81–0.83 in every tier, L50 minus L8 +0.01 [-0.18, +0.18].
2. Coverage subsets (`coverage_subsets.csv`), accuracy:
   - ≥ 5 gated families 0.51 [0.50, 0.53] (41 languages) vs < 5: 0.50 [0.43, 0.57] (9 languages);
   - macro over languages 0.51 [0.50, 0.53] vs pooled 0.51 [0.50, 0.53];
   - without English 0.52 [0.50, 0.54].
3. Leave one benchmark family out (`coverage_lofo.csv`, twins counted with their original). Pooled accuracy DA ranges from 0.501 (without HellaSwag) to 0.519 (without Belebele). Bootstrap over benchmark families: 0.51 [0.49, 0.55].

Answer: the headline is not driven by which benchmarks exist or by high-resource languages. The limitation is coverage itself, i.e. 4.9 benchmark families per low-resource language. We say so and keep it in the Limitations section.

## G. Reformulation check in every language (Uas1 comment)

Script: `analysis/rq00_task_reformulation/review2_reformulation_check.py` → `rq00_task_reformulation/pretraining/predictivity/review2/`. CIs: bootstrap over languages.

1. No-exposure test (`reformulation_leakage.csv`): share of runs above chance on languages the run never trained on, from the gate's run table (rule 2 exception, read only there).
   - INCLUDE behaves as expected. At 1.7B, LLM-RF 0.27 [0.17, 0.39] never-trained vs 0.84 [0.71, 0.93] trained. RF 0.26 vs 0.82. The original 0.09.
   - So the LLM rewrite adds no answer leakage on INCLUDE. LLM-RF and RF match on unseen languages, and the residual comes from cross-lingual transfer.
   - Belebele does not. Never-trained runs pass at 0.98–1.00 (LLM-RF) and 0.71–0.89 (RF) at every size, against 0.02–0.17 for the original.
   - Re-read from the raw scores: the English-only 1.7B model scores 0.35 (min 0.28, chance 0.25) on LLM-RF Belebele and 0.30 on RF across 62 / 108 non-English language variants.
   - The cloze form of Belebele (passage plus scored option) can be solved partly without the language, plausibly by surface overlap between passage and options. The LLM rewrite strengthens this.
2. Same construct (`reformulation_consistency.csv`): within-size Spearman rho across the seed-1904 families, averaged per language.
   - RF vs LLM-RF: Belebele 0.24 [0.19, 0.29] (49 languages), INCLUDE 0.23 [0.19, 0.28] (36 languages).
   - Two different benchmarks in the same language (RF Belebele vs RF INCLUDE): 0.09 [0.04, 0.16].
   - Paired difference +0.15 [+0.07, +0.21] and +0.14 [+0.07, +0.20].
3. Uniform across tiers (`reformulation_gap_by_tier.csv`, LLM-RF minus RF at 1.7B, points):
   - Belebele +6.1 to +6.4 in every tier, positive in every language. The English-only models show +5.7, so this gap is itself the language-independent floor.
   - INCLUDE +1.3 to +2.5, positive in 67–93 % of languages.

Answer: we ran the systematic check. INCLUDE's rewrite passes all three tests. Belebele's cloze versions carry a language-independent floor, so "every model size passes the filter" on Belebele overstates measurability.

This contradicts a claim in §3.2. Revision:
- report the no-exposure pass rate next to the gate for every reformulated benchmark;
- gate Belebele RF / LLM-RF against the never-trained runs rather than against 1/4;
- soften the Belebele sentence.

## H. Typo (LHi5)

In the PDF, L381–382 read "Full results are in Figure 7." The source reads `Figure~\ref{fig:app_rq00_task_reformulation}`. We rewrite the sentence to name the figure's content and the per-language counts.

## I. Release

Models, checkpoints, evaluation results and code are to be released (footnote 1). The rebuttal restates this. It also points to the anonymised guide site, to the scripts named above, and to the fact that every number in the rebuttal is regenerated from them.
