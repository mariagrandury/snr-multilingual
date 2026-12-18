# ARR rebuttal: every headline number (round-3 audit)

The answer writers take numbers from this table only. All come from the `review2_*` scripts, re-run on 2026-11-25 after the round-3 fixes. They read the cached finals (`predictivity`, plus `predictivity_seeds` with 3B for the seed sd and the 3B rung). Folders, relative to `src/signal-and-noise/analysis/`:

- **R** = `rq02_decision_accuracy/pretraining/predictivity/review2/`
- **N** = `rq02_decisive_pairs/pretraining/predictivity/review2/`
- **S** = `rq10_size_generalisation/pretraining/predictivity/review2/`
- **E** = `rq13_english_only/pretraining/predictivity/review2/`
- **C** = `rq06_language_transfer/pretraining/predictivity/review2/`
- **F** = `rq00_task_reformulation/pretraining/predictivity/review2/`

Defaults, unless a row says otherwise:

- **Decisions.** DA-size on mono-axis pairs (one design axis moved). Seed 1904 at both the proxy and the reference. Final checkpoints. Proxies are 90M–1B and the reference is 1.7B. That gives 77 pairs.
- **Gate.** Rule 1 applies at the proxy and at the reference. bBPB and per-language BPB have no chance level, so they are never gated.
- **Population.** Trained languages only. Parent tasks of one language. At least three pairs per task and size.
- **Ties.** The paper's sign rule: a proxy tie against an untied reference counts as wrong, and a tie on both sides counts as agreement.
- **CIs.** 95%, from a two-way cluster bootstrap (1,000 draws) that resamples benchmark-language tasks and design pairs independently.
- **Units.** "pt" means accuracy points.

Accuracy pools all formats (original, RF, LLM-RF).

## A. Cost of a wrong proxy decision (Uas1 W1, z9kP Q2)

| # | claim | value | 95% CI | population | source: column (row) |
|---|---|---|---|---|---|
| A1 | Per-task proxy DA is near chance (accuracy) | 0.508 (90M) – 0.521 (1B), range 0.504–0.521 | 90M [0.489, 0.531]; 1B [0.498, 0.547] | 368 (90M) – 555 (1B) tasks, 77 pairs, 9,642–14,638 decisions | R/regret_by_size.csv: `da`, `da_lo`, `da_hi` (scoring=acc) |
| A2 | Same DA, proxy ties counted half (the regret's convention) | 0.524 (90M) – 0.540 (1B) | [0.504, 0.547]; [0.518, 0.565] | as A1 | R/regret_by_size.csv: `da_ties_half*` |
| A3 | Share of the oracle-over-coin-flip advantage the proxy secures ("gain"), accuracy | 0.06–0.11 (90M 0.096, 1B 0.094) | 90M [0.031, 0.172]; 1B [0.029, 0.164]; 350M 0.060 [−0.008, 0.129] | as A1 | R/regret_by_size.csv: `gain*` |
| A4 | Mean regret per decision (accuracy) | 0.68 pt (90M), 0.74 pt (1B) | [0.58, 0.79]; [0.66, 0.86] | as A1 | R/regret_by_size.csv: `mean_regret*` |
| A5 | Mean stake per decision, the reference gap (accuracy) | 1.50 pt (90M), 1.64 pt (1B) | [1.31, 1.74]; [1.48, 1.84] | as A1 | R/regret_by_size.csv: `mean_gap*` |
| A6 | Regret per decision in units of that task's seed sd, which is below one sd | 0.79 (90M), 0.71 (1B) | [0.71, 0.88]; [0.65, 0.77] | as A1, decisions whose task has a seed sd | R/regret_by_size.csv: `mean_regret_in_sd*` |
| A7 | Seed sd of one accuracy run on this population | median 0.66–0.74 pt | no CI (descriptive) | as A1 | R/regret_by_size.csv: `sd_median` |
| A8 | Costly reversals (wrong, and reference gap > 2 seed sd of a difference), accuracy | 7.6% (90M), 6.5% (1B), range 6.3–7.6% | [6.2, 9.0]; [5.4, 7.5] | as A6 | R/regret_by_size.csv: `share_costly*` |
| A9 | Minor share among reversals (within seed noise) | 82% (90M), 84% (1B), range 82–85% | [79, 85]; [82, 86] | as A6 | R/regret_by_size.csv: `minor_among_reversals*` |
| A10 | Shares of strict reversals and of ties (proxy or reference), accuracy | reversals 0.41–0.43; ties 0.067–0.076 | no CI | as A1 | R/regret_by_size.csv: `share_reversal`, `share_tie` |
| A11 | bBPB gain and costly reversals | gain 0.085–0.144; costly 5.6–6.8% | gain 175M [0.003, 0.164], 350M [0.063, 0.224] | 906 tasks, 77 pairs | R/regret_by_size.csv (scoring=bbpb) |
| A12 | Per-language BPB gain | 0.93–0.98, except 600M 0.73 | 600M [0.40, 0.90]; 90M [0.945, 0.991] | 50 BPB tasks | R/regret_by_size.csv (scoring=bpb) |
| A13 | Averaging accuracy over the suite: one decision per pair from the mean gap | DA 0.70–0.81, gain 0.75–0.87 (175M: DA 0.805, gain 0.872, regret 0.035 pt) | 175M DA [0.597, 0.870], gain [0.365, 0.909], regret [0.028, 0.187]; gain lower bound > 0 at every size (0.14–0.37) | 77 pairs, mean over the 368–555 gated accuracy tasks a pair has | R/regret_suite.csv: `da*`, `gain*`, `mean_regret*` (scoring=acc). Bootstrap: tasks inside the mean, pairs outside |
| A14 | bBPB averaged naively over the suite does not help | DA 0.40–0.53 | gain CI includes 0 at every size | 906 tasks | R/regret_suite.csv (scoring=bbpb) |
| A15 | Per-axis DA, accuracy, pooled proxies | 0.46 (optimizer, 3 pairs) to 0.54 (T, 4 pairs) | optimizer [0.42, 0.51]; T [0.52, 0.57] | per axis: L 45 pairs, scheme 12, arch 10, T 4, activation 3, optimizer 3 | R/regret_by_axis.csv: `da_*` |
| A16 | Per-axis gain, accuracy. **Holm over the six axes**: the gain stays significant on L and T only | L 0.107; T 0.142; the other four are 0.02–0.10 | L [0.054, 0.167], Holm p < 0.006; T [0.060, 0.234], Holm p = 0.020; others Holm p ≥ 0.46 | as A15 | R/regret_by_axis.csv: `gain_*`, `gain_p`, `gain_p_holm` |
| A17 | Per-axis gain, bBPB. After Holm only L survives | L 0.145; T 0.191 | L [0.083, 0.209], Holm p < 0.006; T [0.030, 0.329], Holm p = 0.071 | as A15 | R/regret_by_axis.csv (scoring=bbpb) |

## B. Beyond 1.7B and 3B (Uas1 W2, z9kP W1, Q1)

| # | claim | value | 95% CI | population | source |
|---|---|---|---|---|---|
| B1 | Accuracy DA slope per doubling of the proxy | +0.003 | [−0.004, +0.010] | as A1 | S/trend.csv `est, lo, hi` (acc, "slope per doubling") |
| B2 | Doublings to reach DA 0.75 at the upper bound | > 20 ((0.75 − 0.52) / 0.010 ≈ 23) | derived from B1's `hi` | as A1 | S/trend.csv |
| B3 | Accuracy DA, 1B minus 90M | +0.013 | [−0.015, +0.038] | as A1 | S/trend.csv (acc, "1B minus 90M") |
| B4 | bBPB slope per doubling, which falls slightly | −0.006 | [−0.012, −0.000] | 906 tasks | S/trend.csv (bbpb) |
| B5 | Ratio-matched, multi-axis, accuracy: 1B → 1.7B | 0.516 | [0.460, 0.570] | the six 3B families, 15 pairs, the same 287 tasks in all four comparisons; gated at the proxy and at the reference, 3B included (rule 1 on the 3B runs). The 3B gate drops no task here | S/ratio_matched.csv (pairs=multi-axis, scoring=acc) |
| B6 | 1.7B → 3B | 0.539 | [0.488, 0.588] | as B5 | same |
| B7 | [1.7B → 3B] minus [1B → 1.7B] | +0.023 | [−0.033, +0.081] | as B5 | same |
| B8 | 600M → 1.7B; 1B → 3B; their difference | 0.513; 0.523; +0.010 | [0.462, 0.564]; [0.475, 0.570]; [−0.051, +0.074] | as B5 | same |
| B9 | Mono-axis ratio-matched, accuracy (9 pairs, 250 tasks) | differences +0.025 and +0.024 | [−0.037, +0.091]; [−0.053, +0.095] | 9 pairs | S/ratio_matched.csv (mono-axis, acc) |
| B10 | bBPB ratio-matched differences (multi-axis) | −0.030; +0.002 | [−0.079, +0.023]; [−0.057, +0.057] | 10 pairs and 315 tasks: 5 of the 6 3B families have bBPB twins (not A-L30) | S/ratio_matched.csv (multi-axis, bbpb) |
| B11 | Share of accuracy mono-axis pairs beyond 2 seed sd of a difference, all families | 0.153 at 90M, 0.196 at 1.7B | [0.128, 0.179]; [0.167, 0.228] | 272 tasks above chance at every size 90M–1.7B, 77 pairs, the same (task, pair) at every size | S/effect_vs_scale.csv: `share_decisive_*` (acc, all) |
| B12 | The same, on the six 3B families | 0.183 at 1.7B, 0.168 at 3B. So ~83% of decisions are within seed noise at 3B | [0.131, 0.237]; [0.120, 0.227] | 272 tasks, 9 pairs | S/effect_vs_scale.csv (acc, six 3B families) |
| B13 | Change from the rung below to the top rung, paired | 1.7B − 1B (all families) +0.022; 3B − 1.7B (six 3B families) −0.001 | [+0.004, +0.040]; [−0.044, +0.055] | (task, pair) present at both sizes and gated at both, 3B included: 429 and 455 tasks | S/effect_vs_scale.csv (rows "… minus … (gated at both)") |
| B14 | Robustness with a seed sd measured at each size | 1.7B 0.221, 3B 0.205 (six families) | [0.157, 0.253]; [0.156, 0.266] | as B12 | S/effect_vs_scale.csv: `share_decisive_size_sd_*` |
| B15 | bBPB decisive share falls with scale | 0.308 (90M) to 0.174 (1.7B); 3B 0.150 | [0.275, 0.343]; [0.153, 0.198]; [0.115, 0.187] | 609 tasks | S/effect_vs_scale.csv (bbpb) |
| B16 | Median seed sd of one run does not shrink from 175M to 1B (accuracy) | 0.9 pt at 175M, 600M and 1B | no CI | 720 accuracy tasks replicated at all three sizes | S/seed_sd_by_size.csv |

## C. 3B grid (Uas1 W3)

| # | claim | value | source |
|---|---|---|---|
| C1 | The six 3B cells | deep, seed 1904. Scheme A at K ∈ {8, 15, 30, 50}, scheme B at K ∈ {8, 15}. App. E.6 is right and Table 3 is wrong | S/grid_3b.csv |
| C2 | Runs per build | A deep 58 (18 replicates); B deep 22 (2 replicates). 58 + 22 = 57 + 23, so the total is unchanged | S/grid_runs.csv |
| C3 | Total | 219 rows in grid_runs, minus one off-grid 90M SwiGLU L1 cell (A swiglu 19 = 18 + 1) = 218 | S/grid_runs.csv |

## D. Reference noise (LHi5 W1)

| # | claim | value | 95% CI | population | source |
|---|---|---|---|---|---|
| D1 | Test-retest, accuracy: two seeds of one configuration decide the same pairs alike | 175M 0.622, 600M 0.632, 1B 0.635 | two-way: [0.479, 0.773], [0.493, 0.768], [0.569, 0.720]; tasks only: [0.538, 0.709], [0.561, 0.711], [0.579, 0.698] | deep A configurations with 3 seeds; 3 pairs (175M, 600M: L1/L2/L50) or 6 pairs (1B: L1/L2/L30/L30-B). **English tasks only at 175M and 600M** (rule 2 plus three pairs: only English is trained by L1). At 1B, 75% of tasks are English (2 languages). 32/39/55 tasks | N/test_retest.csv: `est, lo, hi, lo_tasks_only, hi_tasks_only, n_languages, share_english_tasks` |
| D2 | Test-retest, bBPB | 0.567–0.624 | 1B [0.520, 0.612] | 98–116 tasks, same languages as D1 | N/test_retest.csv (bbpb) |
| D3 | Seed-averaged 1B reference minus a single-seed reference, accuracy | +0.056 (90M), +0.055 (175M), +0.041 (350M), +0.017 (600M) | [−0.014, +0.129]; [−0.003, +0.118]; [−0.024, +0.122]; [−0.042, +0.079]. **No CI excludes 0** | 4 configurations × 3 seeds at 1B, 6 pairs, 40–52 tasks (mostly English) | N/averaged_reference.csv: `diff_*`. bBPB is positive at every size too: +0.007 to +0.045, every CI includes 0 (175M [−0.003, +0.087]) |
| D4 | DA against the 3-seed mean | 0.60–0.67 (accuracy) | e.g. 175M 0.671 [0.549, 0.781] | as D3 | N/averaged_reference.csv: `mean3_*` |
| D5 | Shared seed (proxy and reference both 1904) does not inflate DA | 1904 reference minus 28/1797 references: −0.035 to +0.000 (acc), −0.040 to +0.021 (bBPB) | all CIs include 0 (e.g. acc 600M [−0.130, +0.060]) | as D3 | N/averaged_reference.csv: `shared_seed_minus_replicates_*` |
| D6 | Share of accuracy decisions whose reference gap is < 2 seed sd of a difference | 0.81 (0.806–0.814) | 90M [0.775, 0.835] | as A1 | N/ceiling.csv: `share_z_lt2_*` |
| D7 | Ceiling: DA of a noiseless proxy against the single-seed 1.7B reference (plug-in model), accuracy | 0.660–0.665 | 90M [0.650, 0.682] | as A1 | N/ceiling.csv: `ceiling_*` |
| D8 | Share of the attainable above-chance agreement reached, accuracy, sign-rule ties | 0.13–0.22 (90M 0.142, 1B 0.224) | [0.037, 0.262]; [0.102, 0.358] | as A1. Chance is 0.48, because a reference tie scores 0 | N/ceiling.csv: `attained_*` |
| D9 | The same with proxy ties counted half: like for like against a ceiling whose proxy never ties | 0.22–0.33 (90M 0.228, 1B 0.329) | [0.125, 0.347]; [0.216, 0.460] | as A1 | N/ceiling.csv: `attained_ties_half_*` |
| D10 | bBPB ceiling and share attained | 0.669; 0.29–0.53 | [0.656, 0.683]; 175M [0.148, 0.420], 90M [0.408, 0.664] | 816 bBPB tasks with a seed sd | N/ceiling.csv (bbpb) |
| D11 | Check of the plug-in model at 1B, accuracy | predicted test-retest 0.682. Observed 0.635 with sign-rule ties, **0.678 with ties half**, so the model fits | no CI | as D1 at 1B | N/ceiling_check_1B.csv |
| D12 | Same check, bBPB: the model is optimistic there | predicted 0.643, observed 0.567 | no CI | as D2 | N/ceiling_check_1B.csv |
| D13 | Per-language BPB beats the model's ceiling, so the model does not apply to BPB | DA 0.83–0.89 against a ceiling of 0.73 (600M 0.63) | ceiling [0.661, 0.796] | 50 BPB tasks | N/ceiling.csv (bpb) |
| D14 | Accuracy DA by reference gap z (seed sd of a difference), pooled proxies | z < 1: 0.467; 1–2: 0.529; 2–3: 0.579; > 3: 0.655 | [0.454, 0.480]; [0.510, 0.550]; [0.545, 0.616]; [0.602, 0.714] | as A1, pooled 90M–1B | N/da_by_z.csv (size=pooled) |
| D15 | z ≥ 2: accuracy, bBPB, BPB | 0.611; 0.669; 0.978 | [0.575, 0.655]; [0.617, 0.717]; [0.935, 1.000] | 395 / 647 / 50 tasks | N/da_by_z.csv (z=">=2", pooled) |
| D16 | z ≥ 2 per proxy size (the population behind the paper's "> 2 SD: 0.69–0.73" differs) | accuracy 0.58–0.64, bBPB 0.62–0.69 | e.g. acc 90M [0.526, 0.634] | per size | N/da_by_z.csv (z=">=2") |

## E. English-only control (LHi5 W2)

Design: the four-family groups of `english_only.mirror_groups`. Seed 1904, the 1.7B reference and proxies 90M–1B. DA is pooled over the proxies. The rho CIs come from a bootstrap over tasks.

| # | claim | value | 95% CI | population | source |
|---|---|---|---|---|---|
| E1 | DA, accuracy + bBPB, all of a group's pairs. EN models / EN tasks | 0.608 | [0.544, 0.673] | L1 group (deep, shallow, DCLM-noedu, FineWeb), 138 tasks, 3,978 decisions | E/english_control_da.csv (scoring=acc+bbpb, size=pooled) |
| E2 | ML models / EN tasks | 0.493 | [0.473, 0.512] | L2/L15/L30 mirror groups, 143 English tasks | same |
| E3 | ML models / ML tasks | 0.581 | [0.534, 0.631] | L15/L30 groups, 976 non-English tasks | same |
| E4 | EN/EN minus ML/ML | +0.027 | [−0.052, +0.110] | E1 vs E3 | same ("EN-only minus [ML models, ML tasks]") |
| E5 | Accuracy alone: EN/EN vs ML/ML, and the difference | 0.600 vs 0.520; +0.081 | [0.513, 0.692] vs [0.490, 0.554]; [−0.008, +0.181] | 40 vs 391 tasks | E/english_control_da.csv (scoring=acc) |
| E6 | Like for like: the deep-vs-shallow decision alone (acc + bBPB). EN/EN; ML/ML; difference | 0.523; 0.545; −0.022 | [0.481, 0.565]; [0.522, 0.565]; [−0.067, +0.030] | the deep-vs-shallow pair of each group | E/english_control_da.csv (scoring="acc+bbpb, deep vs shallow") |
| E7 | Deep vs shallow, accuracy only: EN/EN minus ML/ML | −0.013 | [−0.123, +0.089] | 173 vs 2,519 decisions | E/english_control_da.csv (scoring="acc, deep vs shallow") |
| E8 | Spearman rho, rel-std SNR → DA (acc + bBPB). EN/EN; ML/EN; ML/ML | 0.314; 0.051; 0.217 | [0.222, 0.386]; [0.006, 0.092]; [0.187, 0.248] | 663 / 2,037 / 7,187 (task, group, size) points | E/english_control_rho.csv (surrogate=log10_snr) |
| E9 | Spearman rho, early-checkpoint agreement → DA (acc + bBPB) | 0.189; 0.020; 0.219 | [0.094, 0.283]; [−0.031, 0.067]; [0.192, 0.248] | as E8 | E/english_control_rho.csv (surrogate=early_agreement) |
| E10 | EN/EN minus ML/ML rho, acc + bBPB: SNR; early agreement | +0.097; −0.031 | [+0.001, +0.177]; [−0.132, +0.064] | as E8 | E/english_control_rho.csv ("EN-only minus [ML models, ML tasks]") |
| E11 | The same per scoring (recommended: pooling two scorings mixes SNR scales). SNR rho difference: accuracy; bBPB | +0.204; +0.094 | [−0.006, +0.387]; [−0.011, +0.197] | acc 40 vs 391 tasks; bBPB 98 vs 585 | E/english_control_rho.csv (scoring=acc / bbpb) |
| E12 | SNR rho, accuracy only: EN/EN vs ML/ML | 0.373 vs 0.169 | [0.166, 0.553] vs [0.120, 0.221] | 173 vs 2,502 points | E/english_control_rho.csv (scoring=acc) |

## F. Coverage and low-resource languages (z9kP Q3)

| # | claim | value | 95% CI | population | source |
|---|---|---|---|---|---|
| F1 | Accuracy DA by resource tier: L8 (high) / L15 / L30 / L50 (low) | 0.516 / 0.508 / 0.500 / 0.508 | [0.496, 0.537] / [0.480, 0.539] / [0.471, 0.529] / [0.448, 0.565] | 8 / 7 / 15 / 20 languages; 14.4 / 9.1 / 6.5 / 4.9 gated benchmark families per language; proxies pooled | C/coverage_by_tier.csv (acc) |
| F2 | L50 minus L8, accuracy | −0.008 | [−0.069, +0.049] | as F1 | C/coverage_by_tier.csv ("L50 minus L8") |
| F3 | L50 minus L8, bBPB | +0.106 | [−0.039, +0.230] | as F1 | C/coverage_by_tier.csv (bbpb) |
| F4 | Per-language BPB by tier (no coverage gap) | 0.81–0.83 in every tier; L50 − L8 +0.014 | diff [−0.178, +0.177] | 50 BPB tasks | C/coverage_by_tier.csv (bpb) |
| F5 | Accuracy DA, languages with ≥ 5 vs < 5 gated families | 0.512 vs 0.502 | [0.496, 0.530] vs [0.430, 0.565] | 41 vs 9 languages | C/coverage_subsets.csv |
| F6 | Macro over languages vs pooled over decisions (accuracy) | 0.514 vs 0.512 | [0.500, 0.528] (language bootstrap) vs [0.495, 0.530] | 50 languages, 560 tasks | C/coverage_subsets.csv |
| F7 | Without English (accuracy) | 0.515 | [0.497, 0.536] | 49 languages | C/coverage_subsets.csv |
| F8 | Leave one benchmark family out: range of pooled accuracy DA | 0.501 (without HellaSwag) to 0.519 (without Belebele) | family-cluster CI of the full value 0.512 [0.488, 0.548] | 36 families; a twin counts with its original | C/coverage_lofo.csv |

## G. Reformulation check in every language (Uas1 comment)

CIs come from a bootstrap over languages.

| # | claim | value | 95% CI | population | source |
|---|---|---|---|---|---|
| G1 | INCLUDE: share of runs above chance on never-trained languages, 1.7B. LLM-RF / RF / original | 0.273 / 0.257 / 0.093 | [0.173, 0.385] / [0.159, 0.367] / [0.061, 0.129] | 43 languages, 300 runs (original 300) | F/reformulation_leakage.csv (INCLUDE, never trained, 1.7B) |
| G2 | INCLUDE trained languages, 1.7B, LLM-RF / RF | 0.842 / 0.824 | [0.713, 0.934] / [0.713, 0.913] | 36 languages, 437 runs | same (trained) |
| G3 | INCLUDE: the LLM rewrite adds no leakage (LLM-RF minus RF, same run and language, never trained) | +0.017 at 1.7B, −0.043 to +0.017 across sizes | 1.7B [−0.031, +0.067]; every size's CI includes 0 except 90M (−0.043 [−0.095, −0.003]) | 43 languages, 300 run-language pairs | F/reformulation_leakage.csv (format "LLM-RF minus RF (same runs)") |
| G4 | Belebele: never-trained runs pass LLM-RF / RF at every size | LLM-RF 0.98–1.00; RF 0.71–0.89; original 0.02–0.17 | e.g. RF 1.7B [0.835, 0.946], original 1.7B [0.127, 0.217] | 48 languages, 387 runs | F/reformulation_leakage.csv (Belebele, never trained) |
| G5 | Belebele: LLM-RF passes more never-trained runs than RF on the same runs | +0.08 (1.7B) to +0.21 (90M) | 1.7B [0.031, 0.142] | 48 languages, 324 pairs | F/reformulation_leakage.csv (Belebele, "LLM-RF minus RF") |
| G6 | English-only 1.7B run (one run, deep L1) on non-English Belebele: margin over chance (0.25) | LLM-RF +9.1 pt (passes 100% of 58 variants, min 0.281); RF +4.1 pt (passes 76% of 104 variants) | LLM-RF [8.2, 10.4]; RF [3.6, 4.5] | 48 / 93 languages | F/reformulation_no_exposure_summary.csv (format LLM-RF / RF, 1.7B); per-task values in F/reformulation_no_exposure_floor.csv |
| G7 | English-only run on INCLUDE, 1.7B | LLM-RF +1.4 pt, RF +1.5 pt (passes 26% / 28% of languages) | [0.5, 2.3]; [0.6, 2.4] | 43 languages | F/reformulation_no_exposure_summary.csv |
| G8 | Same construct: within-size Spearman rho across seed-1904 families, RF vs LLM-RF, **gated (both tasks above chance at that size)**. Belebele; INCLUDE | 0.230; 0.362 | [0.173, 0.291]; [0.290, 0.440] | 49 languages / 281 (language, size) cells; 29 / 91 | F/reformulation_consistency.csv (gate = "both above chance") |
| G9 | Two different benchmarks in one language (RF Belebele vs RF INCLUDE), gated | 0.108 | [0.019, 0.193] | 29 languages, 95 cells | same |
| G10 | Paired difference, same benchmark minus different benchmarks, gated. Belebele; INCLUDE | +0.114; +0.254 | [+0.000, +0.223]; [+0.148, +0.373] | 29 languages | same, rows "[…] minus [different benchmarks]" |
| G11 | The same three rhos ungated (round 2's numbers) | 0.243; 0.234; 0.093; differences +0.146, +0.141 | [0.194, 0.294]; [0.186, 0.279]; [0.036, 0.155]; [0.073, 0.214], [0.068, 0.204] | 49 / 36 / 36 languages | F/reformulation_consistency.csv (gate = "ungated") |
| G12 | LLM-RF minus RF accuracy at 1.7B, trained models, by tier: Belebele | +6.1 to +6.4 pt in every tier, positive in every language | L8 [4.2, 8.5] … L50 [5.4, 6.8] | 8 / 7 / 15 / 19 languages. Gating changes nothing | F/reformulation_gap_by_tier.csv |
| G13 | The same gap on the English-only run (language-independent part) | +4.3 pt at 1.7B (+3.6 to +3.9 below) | [3.7, 4.9] | 48 languages | F/reformulation_no_exposure_summary.csv ("LLM-RF minus RF (score, points)", Belebele) |
| G14 | INCLUDE gap by tier, gated | +1.8 to +2.8 pt; positive in 83–100% of languages | L8 [1.2, 3.1], L30 [0.3, 3.5], L50 [1.8, 3.9] | 6 / 6 / 6 / 10 languages | F/reformulation_gap_by_tier.csv (gate = "both above chance") |
| G15 | INCLUDE gap on the English-only run | −0.1 pt at 1.7B | [−0.6, +0.4] | 43 languages | F/reformulation_no_exposure_summary.csv |

## Changes against `arr-review-plan2.md`: do not reuse the plan's numbers

- **A.** At 90M the DA is 0.508 and costly reversals are 7.6%, not 0.51 and 8.2%. The minor share among reversals is 82–85%. The seed sd on the gated decisions is 0.66–0.74 pt, not 0.91. Use A6 (regret 0.71–0.79 seed sd, with a CI) rather than comparing the mean regret with a median sd. "Significant only on L and T" survives Holm for accuracy (A16). For bBPB only L survives.
- **B.** At 3B, 83% of decisions are within seed noise, not 79%: decisive share 0.168 [0.120, 0.227].
- **D.**
  - The averaged-reference gain is +0.02 to +0.06, with **every CI including 0**. The plan's [+0.01, +0.10] intervals came from a task-only bootstrap.
  - The share attained is 0.13–0.22 under the sign rule and 0.22–0.33 with ties half, not 2–12%.
  - The 1B check fits once ties are counted half (0.678 against 0.682). It is not "optimistic" on accuracy, only on bBPB.
  - Test-retest is an English-task number at 175M and 600M.
- **E.**
  - The pooled acc + bBPB SNR-rho gap EN/EN − ML/ML is now +0.097 [+0.001, +0.177], which just excludes 0. Per scoring the gap includes 0 (E11).
  - On the one like-for-like decision (deep vs shallow, E6) EN/EN is not higher.
  - Write "the surrogates are weak in both settings, and on the shared decision English-only is not more predictable". Do not write "identical".
  - Caveat: an ML/ML language outside scheme B's list has 3 families, so its DA is quantised in thirds, not sixths. That attenuates the ML rho more than the EN rho.
- **G.**
  - The consistency rhos are now gated. INCLUDE rises to 0.36. Belebele's margin over the different-benchmarks baseline has a lower bound of 0.000 (G10).
  - The English-only Belebele LLM-RF − RF gap is +4.3 [3.7, 4.9], not +5.7. About two thirds of the trained models' +6.2 is language-independent.
  - The English-only run scores LLM-RF Belebele at +9.1 pt over chance on 58 variants (48 languages), not 62/108.
  - The "never trained" floor rests on one English-only run per size.

## Caveats every answer must respect

- **Pair-cluster bands are coarse on small axes.** The activation and optimizer axes have 3 pairs and T has 4, so the pair half of the two-way bootstrap is coarse there. Read A15–A17 on those axes as exploratory, even after Holm.
- **The ceiling uses a noisy seed sd.** The ceiling (D7–D10) and the z bins (D14–D16) take a per-task seed sd, the median over 1–3 replicated cells of 3 seeds each. The 1B check (D11) validates the model on accuracy, but on mostly English tasks.
- **The 3B end is gated (fixed 2026-11-25).** The committed gate has no 3B column, so `review2_scale_trend.py` now adds one with the same rule on the 3B runs (`above_reference.gate_mask`). It changes only B13's 3B row: 457 → 455 tasks, CI [−0.041, +0.054] → [−0.044, +0.055]. B5–B12 and B14 are unchanged, because their populations already required the task above chance at every size from 90M (B11, B12, B14) or at 600M, 1B and 1.7B (B5–B10). A-L30 at 3B has no bBPB twins.
- **The plan's sanity claim is now out of date.** `pair_table` no longer matches the committed `da_all_per_task_both_axes.csv` "exactly". It differs on 5 English bBPB tasks (`bbpb_boolq`, `bbpb_piqa`, `bbpb_toksuite_*`) because `load_finals` now drops non-final bBPB rows (frac ≤ 0.99). On the unfiltered finals it matches with 0 differences at 90M and 1B (1,894 tasks). The committed pipeline still reads those non-final rows as finals.
- **The Belebele gate does not mean language competence.** The cloze Belebele variants pass the gate without the language (G4–G6), so "above chance" says nothing about it for those tasks. G8 and G12 gate them anyway, by rule.
