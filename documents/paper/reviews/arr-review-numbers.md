# ARR rebuttal: the number table (senior answers)

This file is the only number source for `arr-review-0{1,2,3}-answer.md`. Every row names the CSV and column it comes
from. It was rebuilt on 2026-11-25 in round 3 of the code review, from outputs regenerated that day, and audited in round 4
(same day; changes listed at the end). The `review2_*`
scripts and `arr-review-numbers2.md` are a separate pipeline: do not mix their numbers into these answers.

Folders, relative to `src/signal-and-noise/analysis/`:

- **R** = `rq02_decision_accuracy/pretraining/predictivity/review/`
- **N** = `rq02_decisive_pairs/pretraining/predictivity/review/`
- **S** = `rq10_size_generalisation/pretraining/predictivity/review/`
- **U** = `rq04_surrogates/pretraining/predictivity/review/`
- **E** = `rq13_english_only/pretraining/predictivity/review/`
- **F** = `rq00_task_reformulation/pretraining/predictivity/review/`

Defaults, unless a row says otherwise:

- **Decisions.** DA-size: proxies 90M–1B (seed 1904) against the 1.7B final (seed 1904). Final checkpoints only, with
  `frac > 0.99` everywhere (see I3). Mono-axis pairs move one design axis (77 pairs); multi-axis pairs are every pair
  (496).
- **Population.** Trained languages only, parent tasks only, at least 3 pairs per (task, size).
- **Gate.** Accuracy is gated at the proxy and at 1.7B (rule 1). bBPB and per-language BPB have no chance level and are
  never gated, so accuracy and bBPB rest on different task sets: 368–555 accuracy tasks against 906 bBPB tasks.
  Developer views (suite mean, benchmark mean, best of set) also have a `proxy only` gate, which is the reading to
  quote, because a developer picks tasks before the reference exists.
- **Ties.** `da` uses the paper's sign rule: a tie on one side only is a miss, and a tie on both sides agrees (0.4–0.5 %
  of accuracy decisions). `da_ties_half` counts a tie on **either** side (or both) as 1/2, which is what the noise
  ceiling assumes. Normalised regret counts a proxy tie as 1/2; a reference tie has |Δ_ref| = 0 and carries no weight.
  bBPB has no ties. 6.6–7.6 % of accuracy decisions have a tie on at least one side (`share_tie`).
- **Averaging.** A, B, D and L pool decisions (Σ agree / Σ decisions, the pair-weighted ratio). G (`review_coverage`)
  and the paper's Table `arr_da_size` / Figure 3 are the **mean over tasks**. The two differ by up to 0.06 on the same
  decisions (accuracy, 1B, mono: pooled 0.521, task mean 0.524; bBPB, 90M, multi: pooled 0.604, task mean 0.660), so never set a G number against an A/B/D number.
- **Power.** "Half-width" is half the 95 % interval. The minimum detectable difference (MDD, 80 % power, two-sided 5 %)
  is ≈ 2.8 SE ≈ 1.43 × the half-width, so a null result rules out only effects above the MDD, not above the half-width.
- **Intervals.** 95 % two-way cluster bootstrap. Units: task clusters (a task with its `rf_`/`rfgm_`/`bbpb_` twins)
  × configuration families, 1,000 draws (500 in S). Suite means also resample the tasks inside each mean.
- **Scoring.** acc = benchmark accuracy (all formats pooled). bBPB = the gold answer's bits per byte, read against the
  1.7B bBPB. The PI asks for both side by side. Per-language BPB is quoted only where it is the coverage-free reading.

---

## A. Regret: what a wrong proxy decision costs (Uas1 W1, z9kP Q2)

Definition: regret = |Δ_ref| when the proxy orders a pair against 1.7B, and |Δ_ref|/2 on a proxy tie. Normalised
regret = Σ regret / Σ |Δ_ref| = 1 − |Δ_ref|-weighted DA. An oracle scores 0 and a coin flip scores 0.5.

| # | claim | acc | bBPB | population | source (file: column, rows) | safe wording / what it does NOT support |
|---|---|---|---|---|---|---|
| A1 | A single-task proxy decision loses this share of the 1.7B gain (normalised regret, mono-axis, 90M–1B range) | 0.445–0.470; 1B 0.453 [0.395, 0.501] | 0.418–0.454; 1B 0.438 [0.366, 0.505] | mono-axis, 368–555 acc / 906 bBPB tasks, per decision | R `regret_da_size_both_axes.csv`: `norm_regret`, `_lo`, `_hi` (`line == all`) | Close to the coin's 0.5. This is per task and per decision; it does not describe a developer who averages over tasks (A4). |
| A2 | The same on multi-axis pairs | 0.394–0.422; 1B 0.400 [0.348, 0.444] | 0.397–0.429; 1B 0.416 [0.368, 0.466] | multi-axis | same | — |
| A3 | Mean regret per decision | 0.68–0.74 acc points (1B mono 0.74 [0.63, 0.88]) | 2.6–2.8 % of the task's 1.7B bBPB (1B mono 2.74 [2.14, 3.73]) | as A1 | R same: `mean_regret` | Units differ, so do not compare acc and bBPB in level. |
| A4 | Developer view, suite mean, gate at the proxy only (the reading to quote): normalised regret | 175M–1B: 0.06–0.16 (mono), 0.07–0.14 (multi); 1B multi 0.075 [0.039, 0.263] | 0.33–0.53 (mono), 0.35–0.46 (multi); 1B multi 0.459 [0.271, 0.623] | 77 mono / 496 multi pairs; the mean over the tasks both configurations read | R `regret_da_size_suite_mean_both_axes.csv` (`gate == proxy only`): `norm_regret`, `_lo`, `_hi` (tasks × configurations resampled) | Averaging accuracy over the suite recovers most of the gain from 175M up, but **not at 90M**: mono 0.726 [0.203, 0.873], multi 0.599 [0.226, 0.742], above a coin's 0.5. This is driven by 14 tasks (8 `cultural_bench_easy` countries) that are above chance at 90M but not at 1.7B. The bBPB suite mean does not improve on per-task bBPB. Intervals are wide. |
| A5 | Same, gate at proxy and 1.7B (sensitivity) | 1B multi 0.080 [0.039, 0.270]; 90M multi 0.129 [0.044, 0.402] | 1B multi 0.459 [0.274, 0.627] | as A4 | same file (`gate == proxy and 1.7B`) | The two gates differ at every size for mono-axis accuracy (1B 0.106 vs 0.147), not only at 90M. |
| A6 | Benchmark-mean view (one benchmark's tasks averaged), proxy-only gate | 1B mono 0.338 [0.230, 0.446]; 90M 0.403 [0.299, 0.516] | 1B mono 0.395 [0.298, 0.484] | per (benchmark, pair) | R `regret_da_size_benchmark_mean_both_axes.csv`: `norm_regret` | — |
| A7 | Best of a one-axis set: regret relative to a random pick (per task), proxy-only gate | 0.89–0.96 (1B 0.913 [0.848, 0.988]) | 0.85–0.93 (1B 0.884 [0.798, 0.978]) | 35 one-axis sets | R `regret_best_of_set_mono_axis.csv` (`view == per task`, `line == all`): `regret_vs_random` | The proxy beats a random pick by about 10 % of the random regret. The sets share configurations, so the interval is optimistic. |
| A8 | Same, suite mean | 175M–1B 0.26–0.45 (1B 0.397 [0.140, 0.771]); **90M 1.36 [0.98, 1.68]** (worse than random) | 0.68–1.38, no size better than random with confidence | same | same (`view == suite mean`) | Suite-mean accuracy beats random from 175M only. |
| A9 | Costly reversals: a strict reversal with z > 2 against the family-pooled seed SD (**headline**) | 2.9–4.9 % of decisions (1B mono 2.9 % [2.0, 3.9]) | 2.5–3.2 % | decisions with a seed SD | R `regret_da_size_both_axes.csv`: `share_costly_reversal` | Conditional on the observed Δ_ref (winner's curse). Write "on pairs the 1.7B run separates by more than two noise units", never "large true effects". |
| A10 | Same with the per-task seed SD (sensitivity) | 5.0–6.9 % | 3.1–3.9 % | same | same: `share_costly_reversal_task_sd` | The per-task SD rests on 2–10 df, so it inflates z. Quote it as an upper sensitivity only. |
| A11 | Regret in seed SDs, per decision | 1B mono 0.48 [0.42, 0.54] | 1B mono 0.47 [0.41, 0.53] | same | same: `mean_regret_sd_per_decision` | — |
| A12 | Noise floor: a same-size rerun (seed 28/1797 against seed 1904 at 1B, 4 configurations, 6 pairs) loses a share of the gain of | 0.365 [0.180, 0.624] | 0.394 [0.253, 0.584] | 54 acc / 116 bBPB tasks | R `cost_noise_floor_da_size_multi_axes.csv` (`kind == rerun`, `size == 1B`, `view == per task`): `norm_regret` | Descriptive (4 configurations). |
| A13 | On exactly those decisions, the 1B proxy against 1.7B minus the rerun (paired) | −0.011 [−0.255, +0.247] | +0.090 [−0.235, +0.360] | same | same (`kind == proxy - rerun (paired)`) | On these decisions the 1B proxy is indistinguishable from a rerun of the reference recipe at the same size. The interval is ±0.25, so a gap up to that size cannot be excluded. This is not "proxy regret is all noise". |

Headline sentence: "On single-task decisions a 90M–1B proxy loses 0.42–0.47 of the attainable 1.7B gain (acc and bBPB
alike), close to the 0.36–0.39 a same-size rerun of the reference recipe loses. Averaging accuracy over the suite cuts
the loss to 0.06–0.16 from 175M up (proxy-side gate), but not at 90M."


### A-r. Recovered from the committed answers (round 5)

Numbers the committed answers (`git show 030a7038`) quoted and the round-3/4 table dropped, recomputed with the
current conventions (finals `frac > 0.99`, committed gate, rule 5, two-way bootstrap task clusters × configurations).
Unless named, the source is R `regret_da_size_both_axes.csv` (`line == all`).

| # | claim (committed answer) | acc | bBPB | population | source | safe wording / old → verified |
|---|---|---|---|---|---|---|
| A14 | Per-language BPB, normalised regret per task (01 W1, 03 Q2: "1–5 %, 13 % at 600M mono") | — | — | per-language BPB, 50 languages, ungated: mono 90M–1B 0.013–0.039 (1B 0.028 [0.007, 0.078]), **600M mono 0.130 [0.030, 0.308]**; multi 0.010–0.051 (1B 0.016 [0.004, 0.042]) | `rule == bpb`: `norm_regret`, `_lo`, `_hi` | Verified (1–5 %, 13 % at 600M mono). The 600M depth pairs are not size-matched. Per-language BPB, not bBPB. |
| A15 | Weighting by \|Δ_ref\| raises DA (01 W1: "by only 3–6 points, to 0.53–0.61") | weighted − plain DA: mono +0.026 to +0.043 (1B +0.026 [−0.007, +0.064]); multi +0.040 to +0.055 (1B +0.040 [+0.014, +0.068]); weighted DA 0.530–0.606 | −0.028 to +0.007, every interval includes 0 (1B mono +0.001 [−0.052, +0.059]) | as A1/A2 | `weighted_da_minus_da`, `_lo`, `_hi` (new, paired on each replicate); `weighted_da` | Verified for accuracy (2.6–5.5 points). The mono intervals at 350M and 1B include 0. bBPB gains nothing from weighting. |
| A16 | Costly reversals as a share of the wrong decisions (01 W1, 03 Q2: "13–17 %") | headline family SD: mono 7.0–9.3 % (1B 7.0 % [5.0, 9.4]), multi 8.3–12.1 % (1B 8.3 % [6.6, 10.4]); per-task SD: 12.8–17.0 % | family SD 6.1–7.5 %; task SD 7.7–8.6 % | decisions with a seed SD | `costly_among_wrong`, `costly_among_wrong_task_sd` (+ `_lo`, `_hi`) | **Old → corrected:** 13–17 % is the per-task-SD sensitivity (as the old 5–7 % costly share, now A10). With the headline family SD: 7–12 %. |
| A17 | The base rate: share of all decisions the 1.7B run separates by z > 2 (01 W1, 03 Q2: "9–15 %") | family SD: mono 10.5–11.5 % (1B 10.5 % [8.0, 14.1]), multi 13.9–15.3 % (1B 13.9 % [11.2, 17.6]); task SD 15.9–20.3 % | family SD 9.5 % / 12.4 % (mono / multi, every size); task SD 11.9 % / 14.5 % | same | `share_decisive`, `share_decisive_task_sd` (new) | Verified (11–15 % with the family SD; B7's `share_pairs_kept` 9–15 % reads the decisive table's population). Read A16 against A17 **with the same SD**: costly among wrong 7–12 % against a base rate of 11–15 % (family), 13–17 % against 16–20 % (task). "Wrong decisions do not concentrate on clearly separated pairs" holds under both SDs. |
| A18 | Regret per wrong decision in seed SDs (01 W1, 03 Q2: "1.5–1.8 seed SDs") | family SD 1.12–1.34 (1B mono 1.12 [1.03, 1.23]); per-task SD 1.55–1.75 (1B mono 1.57 [1.41, 1.76]) | family SD 1.01–1.11; task SD 1.15–1.22 | same | `mean_regret_sd_per_wrong`, `mean_regret_sd_per_wrong_task_sd` (new) | **Old → corrected:** 1.5–1.8 is the per-task SD (inflated, A10). Headline: "a wrong decision costs 1.1–1.3 seed SDs". |
| A19 | Expected loss per decision (01 W1, 03 Q2: "0.68–0.76 accuracy points") | 0.68–0.76 points over both pair sets (mono 0.68–0.74, multi 0.72–0.76; 1B multi 0.74 [0.63, 0.88]) | 2.6–3.1 % of the 1.7B bBPB (multi 2.9–3.1 %) | as A1/A2 | `mean_regret`, `_lo`, `_hi` | Verified. A3 quotes the mono range only. |
| A20 | Mean \|Δ_ref\| (01 W1: "1.5–1.9") | mono 1.50–1.64, multi 1.73–1.86 points (1B multi 1.86 [1.63, 2.17]) | 6.3 % (mono), 7.3 % (multi) | same | `mean_abs_gap`, `_lo`, `_hi` | Verified. |
| A21 | Suite mean with the **gate at both ends** (the committed answers' gate: "6–13 %, DA 0.70–0.83"; "1B, all pairs 0.08 [0.03, 0.17]") | normalised regret 90M–1B mono 0.064–0.123, multi 0.070–0.131; DA 0.70–0.83; **1B multi 0.080 [0.039, 0.270]** | 0.33–0.53 (both gates) | R `regret_da_size_suite_mean_both_axes.csv` (`gate == proxy and 1.7B`) | `norm_regret`, `da` (+ `_lo`, `_hi`) | Values verified; **interval corrected [0.03, 0.17] → [0.039, 0.270]**: the round-3 bootstrap also resamples the tasks inside each mean. Quote A4 (proxy-only gate) instead: 175M–1B 0.06–0.16, DA 0.69–0.82 (175M–1B, proxy-only gate, max 0.8246), 90M fails. |
| A22 | Benchmark mean (03 Q2: "27–40 %") | both gates 0.27–0.40 (mono 0.31–0.40, multi 0.27–0.38; 1B multi 0.268 [0.188, 0.355]); proxy-only 0.29–0.41 | 0.35–0.40 | R `regret_da_size_benchmark_mean_both_axes.csv` | `norm_regret`, `_lo`, `_hi` | Verified. A6 gives the proxy-only reading. |
| A23 | Best of a one-axis set (01 W1, 03 Q2: "0.89–0.95 per task, 0.24–0.47 suite mean") | gate at both ends: per task 0.887–0.952 (1B 0.910 [0.842, 0.980]); suite mean 0.238–0.465 (1B 0.241 [0.084, 0.503]) | — | R `regret_best_of_set_mono_axis.csv` (`gate == proxy and 1.7B`, `line == all`) | `regret_vs_random` (+ `_lo`, `_hi`) | Verified under the old gate. Quote A7/A8 (proxy only): per task 0.89–0.96; suite mean 175M–1B 0.26–0.45 and **90M 1.36 [0.98, 1.68]**, which the old "0.24–0.47" hides. |

## B. Reference noise (LHi5 W1)

Seed SD: the replicate-seed variance pooled over the benchmark family and over 175M/600M/1B (primary). The
sensitivities are the per-task SD, the SD extrapolated to 1.7B, and the item-scaled SD. All ranges below are over
proxy sizes 90M–1B.

| # | claim | acc | bBPB | population | source | safe wording |
|---|---|---|---|---|---|---|
| B1 | **Lead with the range.** Deconvolved noise ceiling: the highest DA a noiseless proxy could reach against a single-seed 1.7B | mono 0.540–0.546 [0.527, 0.576]; multi 0.568–0.573 [0.553, 0.606] | mono 0.531 [0.520, 0.547]; multi 0.549 [0.535, 0.557] | mono 9,616–14,604 acc / 23,464 bBPB decisions | N `reference_noise_decomposition_da_size_both_axes.csv`: `ceiling_deconv_family`, `_lo`, `_hi` | The plug-in ceiling is biased upward. Lead with the deconvolved range [0.54, 0.62] (deconvolved to plug-in), never with the 0.62 alone. |
| B2 | Plug-in ceiling mean Φ(m) | mono 0.619–0.623; multi 0.640–0.646 | mono 0.608; multi 0.627 | same | same: `oracle_family` (`_lo`/`_hi` ±0.02) | Upper end of the range. |
| B3 | Ceiling over the four SD choices (deconvolved) | mono 0.523–0.636; multi 0.547–0.691 | 0.519–0.575 | same | same: `ceiling_deconv_{family,task,extrap,items}` | The per-task SD gives the highest ceiling and the extrapolated SD the lowest. |
| B4 | Observed DA, paper convention | mono 0.504–0.521 (1B 0.521 [0.486, 0.564]); multi 0.530–0.560 (1B 0.560 [0.528, 0.596]) | mono 0.549–0.590 (1B 0.559 [0.519, 0.596]); multi 0.583–0.605 (1B 0.592 [0.559, 0.623]) | same | same: `da`, `da_lo`, `da_hi` | — |
| B5 | **Like-for-like:** DA with a tie counted 1/2 | mono 0.535–0.554 [0.505, 0.595]; multi 0.560–0.593 | = DA (no ties) | same | same: `da_ties_half`, `_lo`, `_hi`; `share_tie` 6.6–7.5 % | Accuracy DA, counted like the ceiling, sits **level with the deconvolved ceiling**: `da_ties_half_minus_ceiling_deconv` is −0.007 to +0.014 (mono) and −0.013 to +0.024 (multi). Say "within reach of what one reference seed allows", not "proxies are perfect". |
| B6 | bBPB DA exceeds its own deconvolved ceiling | — | +0.017 to +0.059 (mono) | same | same: `da_ties_half_minus_ceiling_deconv`, `interpretable` = False | The independent-noise model with the family SD is misspecified for bBPB. Do not quote a bBPB ceiling as a bound. |
| B7 | DA on decisive pairs (\|gap\| > 2√2 s at 1.7B, k = 2) | mono 0.63–0.69; multi 0.65–0.75 (1B multi 0.746 [0.675, 0.811]) | mono 0.65–0.72; multi 0.75–0.79 | k = 2 keeps 9–10 % (mono acc), 14–15 % (multi acc), 8 % / 12 % (bBPB) | N `decisive_da_size_both_axes.csv` (`k == 2`): `da`, `da_lo`, `da_hi`, `share_pairs_kept` | Selected on the observed reference gap, so conditional (winner's curse). |
| B8 | DA(1B) − DA(90M) on the same decisions; Holm over 24 rows | multi: k0 +0.049 [0.017, 0.083], p_holm 0.064; k1 +0.097, p_holm 0.019; k2 +0.134 [0.052, 0.215], p_holm 0.022; mono: every p_holm ≥ 0.96 | −0.013 to −0.050, every p_holm = 1 | same | N `decisive_da_size_trend_both_axes.csv`: `da_diff`, `_lo`, `_hi`, `p_holm` | "A larger proxy helps on multi-axis accuracy, significant after Holm on the k = 1–2 strata only." Not on mono-axis, not on bBPB. |
| B9 | bBPB minus acc DA, same (task, size, pair), k = 0 | — | multi +0.07 to +0.12 (all p_holm ≤ 0.014); mono +0.05 to +0.12 (p_holm 0.013–1.0) | benchmark tasks with both scorings | N `decisive_da_size_bbpb_vs_acc_both_axes.csv`: `da_diff`, `p_holm` | At k = 2 only 90M multi survives Holm (p_holm 0.026). |
| B10 | Three-seed 1B reference: gain of the mean of three seeds over one seed | multi +0.017 to +0.056; mono +0.004 to +0.046; every interval includes 0, half-width 0.09–0.15 (upper ends +0.12 to +0.20) | multi +0.009 to +0.047; mono +0.013 to +0.054; every interval includes 0 | 4 designs (deep L1, L2, L30-A, L30-B), 90M–600M proxies; multi 40–52 acc / 116 bBPB tasks, mono 29–39 / 98 | N `seed_reference_da_size_both_axes.csv`: `gain_mean3`, `_lo`, `_hi`; expected under noise `gain_mean3_expected` 0.016–0.024 (acc), 0.010–0.028 (bBPB) | **Low power.** Gains up to the upper interval ends (+0.12 to +0.20 on accuracy; MDD 0.13–0.22) cannot be excluded. Never write "no gain". |
| B11 | Shared-seed check: DA against 1B seed 1904 minus DA against the replicate seeds | −0.040 to +0.030, every interval includes 0 | −0.039 to +0.015 | same | same: `seed1904_minus_reps` | No sign of shared-seed noise, also low power. |
| B12 | Second recipe, three-seed reference (36-model sweep): see C7–C9 | | | | | |

### B-r. Recovered from the committed answers (round 5)

Source folder N; `reference_noise_decomposition_da_size_both_axes.csv` unless named. Accuracy unless named, ranges over 90M–1B.

| # | claim (committed answer 02) | acc | bBPB | population | source | safe wording / old → verified |
|---|---|---|---|---|---|---|
| B13 | "Seed noise caps the DA ... at about 0.62" (the lead) | plug-in 0.619–0.623 mono [0.602, 0.645], 0.640–0.646 multi | 0.608 / 0.627 | as B1 | `oracle_family`, `_lo`, `_hi` (= B2) | Verified, but **do not lead with 0.62** (B1): the deconvolved ceiling is 0.54 / 0.57. Lead with "0.54–0.62". |
| B14 | "Accuracy DA is at chance below one noise unit (0.48–0.51) and rises with z in every bin, to 0.71–0.77 (mono) and 0.74–0.84 (multi) above three units" | z < 1: 0.476–0.507 (lowest lo 0.448); z > 3: mono 0.709–0.773 [0.520, 0.905], multi 0.741–0.841 [0.623, 0.908] | z < 1 0.52–0.56; z > 3 0.68–0.85 | rule 5 within each bin | N `decisive_da_size_by_z_both_axes.csv`: `da`, `da_lo`, `da_hi` | Verified. |
| B15 | "Two thirds of pairs (62–68 %) lie below one unit" | mono 66.6–67.4 % [61.6, 71.4], multi 61.7–62.7 % [57.0, 66.7] | 69.9 % / 65.8 % | decisions every SD choice scores | `share_z_below_1` (+ `_lo`, `_hi`, new) | Verified. The z > 2 share beside it: mono 10.5–11.5 %, multi 13.9–15.4 % (`share_z_above_2`, new; = A17). |
| B16 | Plug-in ceiling "0.60–0.66 (mono) and 0.63–0.68 (multi) across four seed-SD estimates" | mono 0.604–0.662, multi 0.626–0.684 | 0.59–0.65 | as B1 | `oracle_{family,task,extrap,items}` (+ `_lo`, `_hi` each) | Verified (plug-in, biased upward; B3 gives the deconvolved spread). |
| B17 | "The proxies sit 0.10–0.12 (mono) and 0.08–0.11 (multi) below it" (plug-in) | mono 0.098–0.116 [0.062, 0.149], multi 0.080–0.114 [0.052, 0.142] | 0.02–0.06 | same | `rest`, `rest_lo`, `rest_hi` | Verified, against the plug-in ceiling only. |
| B18 | Deconvolved ceiling "0.01–0.04 above the proxies" | ceiling − DA: mono +0.019 to +0.039 (90M +0.036 [+0.007, +0.067]; 1B +0.019 [−0.012, +0.052]); multi +0.008 to +0.044 (1B +0.008 [−0.015, +0.039]); **like for like** (`da_ties_half` − ceiling): mono −0.007 to +0.014, multi −0.013 to +0.024, every interval includes 0 | ceiling below DA by 0.02–0.06 (misspecified, B6) | same | `ceiling_deconv_minus_da`, `da_ties_half_minus_ceiling_deconv` (+ `_lo`, `_hi`, new: paired on the ceiling's 50 resamples) | Point range verified. **Corrected reading:** the 0.01–0.04 gap compares DA (ties a miss) with a ceiling (ties 1/2); counted alike there is no detectable gap (B5). Six of the ten accuracy intervals of the paper-convention gap include 0. |
| B19 | "The 1B proxy's DA against a noiseless reference spans 0.52–0.81 (mono) and 0.61–0.94 (multi) across noise models" | 1B: mono 0.523–0.813, multi 0.606–0.943; plug-in constant-q 0.588 [0.439, 0.750] / 0.715 [0.603, 0.817] | every bBPB fit on a bound | same | `q_model_min`, `q_model_max`; `q_family`, `_lo`, `_hi` | Verified; model range, no interval ("too wide to conclude from"). |
| B20 | Three-seed test: "raises DA by 0.00–0.06 (acc) and 0.01–0.05 (bBPB), 116–273 accuracy pairs per cell; predicted 0.01–0.03" | +0.004 to +0.056 (every interval includes 0, [−0.104, +0.203] overall); 116–273 pairs; expected +0.016 to +0.024 | +0.009 to +0.054; expected +0.010 to +0.028 | B10 | N `seed_reference_da_size_both_axes.csv`: `gain_mean3` (+ `_lo`, `_hi`), `n_pairs`, `gain_mean3_expected` | Verified (= B10). |
| B21 | Share of the gap to 1 that reference noise alone explains, (1 − ceiling) / (1 − DA ties-half), accuracy, 90M–1B, both pair sets, per seed-SD choice (02 W1) | family 0.97–1.06; task 0.7185–0.82; extrapolated 1.02–1.11; items 0.78–0.89: at least 71 % under every choice | — | point estimates | same as B1/B3 | N `reference_noise_decomposition_da_size_both_axes.csv`: `ceiling_deconv_{family,task,extrap,items}`, `da_ties_half` | "Under every seed-SD estimate, reference noise alone accounts for at least 71 % of the gap between the proxies' DA and 1." Point estimates, no interval. |

## C. English (LHi5 W2, Uas1 W2c)

### C-a. What the submitted paper already says (`arr_submission.pdf`)

- Intro, l. 61–63: findings "in monolingual settings cannot be transferred directly". §2, l. 42–43: earlier work was
  "conducted in English settings". §6, l. 544: surrogates "have primarily been studied in English settings".
- §4.3, l. 414–416, and **App. D.4** (l. 1908–1924): on the monolingual English models (K = 1: DCLM-Edu, DCLM without
  the edu filter, FineWeb), 17 of the 39 English accuracy tasks are predictable along both size and training. This
  includes ARC, HellaSwag, OpenBookQA and the cloze forms of MMLU, Global-MMLU, Belebele and CommonsenseQA. Global PIQA
  is the one popular benchmark above chance that does not scale predictably.
- **App. E.5, Figure 15** (l. 2135–2141): on HellaSwag, the four European K = 8 languages predict each other's 1.7B
  ranking at 0.78 (0.79 for their own). English predicts the other languages' ranking at only 0.45.
- **`app_07_snr_monolingual.tex` is not in the submission.** Its caption ("stops doing so as the models become
  multilingual") is contradicted by C5 and must be rewritten before it enters the revision (plan §K-c).

### C-b. The four layers

| # | claim | value | 95 % CI | population | source | safe wording |
|---|---|---|---|---|---|---|
| C1 | Layer 1, reproduction check: DataDecide ρ(log SNR, DA), **intermediate split** (the rq13 / app_07 number) | 0.89 (0.895) | [0.44, 0.96] by 8 families; leave-one-family-out 0.80–0.93 | 9 OLMES tasks × 150M/300M/750M → 1B, 25 recipes, 27 points, ungated | E `english_reading_layers.csv` (layer 1, "DataDecide rho"): `value`, `lo`, `hi`, `leave_one_family_out_*` | **Use this one for the reproduction check.** "Our implementation reproduces the strong SNR–DA relation on DataDecide." Effective n = 8 families, so do not quote a precise level. The 9-task interval [0.57, 0.96] of `english_only_allenai_snr_da_summary.csv` treats ARC-E and ARC-C as independent: do not use it. |
| C2 | DataDecide ρ, **core split** (last five checkpoints), all 25 recipes | 0.86 (0.856) | [0.22, 0.96] by 8 families | same tasks, core split | U `review_english_surrogates_da_size_datadecide_subsets_multi_axes.csv` (`k_recipes == 25`): `rho_pooled`, `rho_pooled_lo`, `rho_pooled_hi` | **Use this one for the subset comparison** (C3). The subsets are drawn from the core split, so set them against 0.86, not 0.89. |
| C3 | DataDecide cut to our pair count: 4 recipes (6 pairs) and 8 recipes (28 pairs) | median 0.56 and 0.73 | 95 % range over 2,000 subsets [0.21, 0.79] and [0.53, 0.86] | core split | U same file (`k_recipes` 4, 8); summary in `..._literature_multi_axes.csv` | A spread over recipe draws, not a CI. The ladder's English-only L1 (0.46, C5) is inside the 4-recipe range. |
| C4 | Layer 2, same benchmarks, English vs non-English tasks (parallel families): ρ(SNR, DA) | EN 0.615, non-EN 0.621, difference −0.006 | EN [0.383, 0.791]; non-EN [0.540, 0.685]; diff [−0.196, +0.156] | Figure 4 population, 14 parallel families, 143 EN tasks | E `english_reading_layers.csv` (layer 2): `value`, `lo`, `hi` | "No detectable difference; the interval cannot exclude ±0.2." Every benchmark (39 families): −0.157 [−0.300, +0.021]. |
| C5 | Layer 3, same English tasks, English-only vs multilingual models: ρ(log SNR, DA) | L1 0.458, L2 0.431, L15 0.038, L30 −0.095 | L1 [−0.133, 0.804]; L15 [−0.401, 0.368] | rq13 four-family groups, 9 OLMES tasks, 6 pairs | same (layer 3) | Mean DA L1 0.705 against L15 0.483 (difference +0.222 [0.010, 0.435]). **Different decisions:** L1's pairs swap the English corpus and L15/L30's pairs move non-English data, so this is a decision-content effect, not a model effect. Quote it only with that sentence. |
| C6 | Like-for-like: the one decision both regimes make (deep vs shallow, mono-axis `arch` pairs), the K = 1 English tasks, DA to 1.7B within K = 1 minus within K > 1 (**recomputed in round 4 by a senior script**; replaces the review2 +0.05) | acc: K = 1 0.491 [0.388, 0.574] vs K > 1 0.469 [0.393, 0.543], diff +0.022 [−0.103, +0.130]; bBPB: 0.535 [0.479, 0.586] vs 0.493 [0.454, 0.533], diff +0.041 [−0.018, +0.108] | as given (two-way bootstrap, task clusters × families, shared draws) | 40 acc / 98 bBPB English tasks, 90M–1B proxies; K = 1 has one arch pair (173 acc / 490 bBPB decisions), K > 1 nine (1,557 / 4,410); rule 5 met by the regime's (task, proxy) cell | S `scale_trend_da_size_by_L1_both_axes.csv` (`axes == mono-axis, deep vs shallow`): `da`, `lo`, `hi`, `diff_vs_K>1`, `diff_lo`, `diff_hi` | "On the one decision both share, English-only models do not rank English tasks detectably better than multilingual models (+0.02 [−0.10, +0.13] accuracy, +0.04 [−0.02, +0.11] bBPB)." Low power: MDD ≈ 0.17 (acc) / 0.09 (bBPB). Both DAs sit near 0.5, so this says depth is hard to call at every K, not that the two regimes are equally good. The K = 1 side rests on one design pair (2 families), so its interval comes mostly from the task resample. |
| C6b | Same ladder, K = 1 vs K > 1 decisions, English tasks they share (scale_trend) | acc mono 0.590 vs 0.476, diff +0.113 [−0.010, +0.217]; bBPB mono 0.612 vs 0.511, diff +0.101 [+0.007, +0.208] | as given | 40 acc / 98 bBPB English tasks; K = 1 moves scheme (3 pairs) and arch (1), K > 1 mostly L | S `scale_trend_da_size_by_L1_both_axes.csv`: `da`, `diff_vs_K>1`, `diff_lo`, `diff_hi`, `axes_moved` | Different axes are moved (the table says so), so this is the same confound as C5. |
| C6c | Layer 4: DA per doubling of proxy size, DataDecide (25 recipes, 90M–750M) vs ladder L1 | DataDecide +0.038 [0.016, 0.062]; at 4 recipes the median is +0.038 (range −0.005 to +0.083); ladder L1 +0.066 [0.018, 0.106] | as given | 9 OLMES tasks | E `english_reading_layers.csv` (layer 4) | The English-only ladder rises with proxy size like DataDecide, so a small reference alone does not flatten the trend. |

### C-r. Recovered from the committed answers (round 5)

Source U = `review_english_surrogates_da_size_*` (cluster bootstrap over (benchmark, language) task clusters with
their twins, 500 draws) unless named; E = rq13 `english_reading_layers.csv` (family bootstrap, the stricter interval).

| # | claim (committed answer 02, W2) | value | 95 % CI | population | source | safe wording / old → verified |
|---|---|---|---|---|---|---|
| C13 | "ρ is 0.62 [0.40, 0.80] for English (15 task clusters) and 0.62 [0.59, 0.65] for non-English tasks" | English 0.615, non-English 0.621 | task clusters: [0.404, 0.804] (15 clusters) and [0.585, 0.652]; **families (quote these, C4): [0.383, 0.791] and [0.540, 0.685]**, difference −0.006 [−0.196, +0.156] | parallel benchmarks, 14 families, 143 English (task, proxy) rows | U `_multi_axes.csv` (`stratum == parallel benchmarks`, `scoring == pooled`, `proxy == all proxies`); E layer 2 | Values verified; old intervals are the task-cluster ones. The family interval also counts the 14-family sample. |
| C14 | "English sits at the 51st percentile of 1,000 draws of as many non-English clusters, matched by family" | 0.509 (share of draws ≤ English) | matched draws 0.437–0.731 (median 0.612) | same | U `_matched_multi_axes.csv` (`parallel benchmarks`, `all proxies`, `pooled`, rel std): `share_draws_le_english`, `matched_*` | Verified. A percentile, not an interval. |
| C15 | "Over every benchmark, English is lower (0.42 against a matched 0.58)" | English 0.423, matched non-English median 0.579 (0.0 % of draws ≤ English); non-English 0.581 | English [0.286, 0.550] (task clusters), [0.266, 0.606] (families); matched [0.499, 0.652]; **difference −0.157 [−0.300, +0.021] (families, E layer 2)** | every benchmark, 39 families, 605 English rows | U `_matched_multi_axes.csv` (`every benchmark`); E layer 2 | **Old → qualified:** below every matched draw, but the family interval of the difference includes 0. Write "lower on the English-only families, a difference the family bootstrap cannot confirm". |
| C16 | "The gap comes from English-only families such as BBH and ACP-Bench" | English tasks of the one-language-group families (ACP-Bench, BBH, BoolQ, CommonsenseQA, MathQA, MMLU, OpenBookQA, PIQA, TokSuite math/STEM, ToxiGen, WinoGrande): ρ 0.310; against 0.615 on the parallel families | [0.162, 0.433]; 47 task clusters | every-benchmark rows outside the parallel families, English text families excluded | U `_multi_axes.csv` (`stratum == one-language-group families`, `group == English`, `all proxies`, `pooled`, new) | Verified: the English-only families carry the low English ρ. Non-English-only families: 0.519 [0.458, 0.560]. Their DA is also lower (mean 0.52 against 0.59 (English tasks of the parallel families)), so this is a property of those benchmarks, not of English. |
| C17 | "On all 70 English task clusters they share [the K = 1 control] ρ is 0.32 [0.21, 0.42]" | 0.323 | [0.206, 0.418] | L1 four families, 6 pairs, 663 (task, proxy) rows, 70 clusters | U `_four_family_multi_axes.csv` (`group == L1`, `all proxies`, `pooled`) | Verified. |
| C18 | "In the same six-pair layout at K = 15 and 30 ... English-task DA is 0.48–0.49 and ρ is −0.03 to 0.03" | mean DA L15 0.485, L30 0.489; ρ L15 −0.026, L30 +0.026 | DA [0.467, 0.508] and [0.471, 0.506] (task clusters, six pairs fixed; new); ρ [−0.097, +0.047] and [−0.058, +0.119] | 70 clusters each | same (`group` L15, L30): `mean_da`, `mean_da_lo`, `mean_da_hi`, `rho`, `lo`, `hi` | Verified. The DA interval holds the six pairs fixed, so it is narrow; on the nine OLMES tasks E gives L15 0.483 [0.355, 0.617], L30 0.457 [0.378, 0.526]. |
| C19 | "English-only control ... on the nine OLMES tasks ρ is 0.46 [−0.08, 0.81]" | 0.458 | **[−0.133, 0.804]** (E layer 3); the old [−0.075, 0.813] is rq13's `allenai_snr` summary | 9 OLMES tasks, 6 pairs | E layer 3 (`rho(log10 SNR, DA) L1`) = C5 | **Old → corrected interval** to the senior one. |
| C20 | Introduction rewording: "ρ = 0.53–0.62 for the two strongest" (paper Figure 4) | relative-std SNR 0.527–0.598; early-checkpoint agreement 0.536–0.616 (90M–1B); pooled over proxies 0.547 / 0.574 | per proxy [0.481, 0.633] (SNR) and [0.494, 0.648] (early); pooled [0.518, 0.576] / [0.548, 0.597] | Figure 4's population (English-text families kept), 1,274–1,461 tasks per proxy, 650–655 clusters | U `_multi_axes.csv` (`group == all tasks (Figure 4)`, new; 90M reproduces `rq3_surrogates_paper.csv`, 0.546 on 1,274 tasks) | Verified; the paper prints no interval, these are new. |
| C21 | §6 rewording: "ρ = 0.62 ... median ρ = 0.56 against 0.46" | 0.62 (C13); DataDecide 4 recipes median 0.559; ladder L1 0.458 | 0.56: 95 % of subsets [0.208, 0.787]; 0.46: [−0.133, 0.804] | — | C3, C5 | Verified. |

### C-c. A second recipe: the 36-model English-share sweep (Uas1 W2c, LHi5 W1)

Recipe: 175M/350M/600M → 1B, mixtures fwEdu30/60/90 (30/60/90 % English), three seeds (28, 1797, 1904), accuracy only,
reference 1B. It uses another harness snapshot and is never pooled with the ladder. Each task carries 3 English-share
decisions per seed (mono-axis).

**Backend decision (PI): the three-seed version is the headline.** Seed 1904's finals mix the megatron_lm and vLLM
backends, and two checks show no backend effect:

- `english_share_backend_check.csv`: seed 1904 minus the mean of the two vLLM seeds on its megatron mixes is +0.52 pt
  [0.13, 0.89] at 175M. The placebo (28 − 1797, both vLLM) is −0.75 [−1.98, +0.01], as large in magnitude. At 600M it
  is −0.53 [−1.11, +0.04] against a placebo of +0.27, and at 1B +0.21 [−0.60, +1.18] against −0.74. These are run
  offsets, not a backend shift.
- The direct comparison (commit `9294908d`, `src/evals/scripts/compare_backends.py`, one 175M checkpoint scored by
  both backends): 68/68 tasks, mean difference −0.014 pt, median |diff| 0.26 pt, largest |z| 1.09, none above 1.96.

| # | claim | three seeds (28, 1797, 1904): **headline** | two seeds (28, 1797, vLLM only) | population | source | safe wording |
|---|---|---|---|---|---|---|
| C7 | DA-size of the English-share decision, proxy seed s against 1B seed s (`matched`), all tasks | 175M 0.660 [0.491, 0.810]; 350M 0.722 [0.578, 0.843]; 600M 0.711 [0.565, 0.837] | 0.671 [0.494, 0.817]; 0.718 [0.535, 0.857]; 0.726 [0.585, 0.842] | 36–45 gated parent tasks, 3 pairs per seed | R `english_share_da_size_both_axes_seeds28-1797-1904.csv` / `english_share_da_size_both_axes.csv` (`variant == matched`, `group == all`): `value`, `lo`, `hi` | Intervals: two-way bootstrap, benchmark families × seeds (a crude resample with 2–3 seeds). Another recipe and harness, so a replication, never pooled with the ladder. |
| C8 | DA above the seed null (`matched − seed_null`) | 175M +0.219 [0.068, 0.352]; 350M +0.270 [0.101, 0.407]; 600M +0.225 [0.111, 0.316] | +0.181 [0.021, 0.333]; +0.250 [0.046, 0.409]; +0.259 [0.123, 0.367] | same | same (`variant == matched[all] - seed_null[all]`) | The English-share decision is read above its own seed null at every proxy size, in both versions. |
| C9 | A three-seed mean at both ends (`mean_both`) against one seed (`matched`) | 175M +0.071 [0.028, 0.124]; 350M +0.016 [−0.071, +0.104]; 600M +0.111 [0.044, 0.192] | +0.032 [−0.046, +0.117]; +0.036 [−0.072, +0.145]; +0.074 [0.000, 0.163] | same | same (`variant == mean_both[all] - matched[all]`) | Averaging seeds helps at 175M and 600M in the three-seed version. With two seeds only 600M reaches the boundary. Seed averaging at both ends of a better-powered reference: this is the counterpart of B10. |
| C10 | English vs FineWeb2-HQ tasks (`matched[en] − matched[fw2hq]`) | 175M +0.173 [−0.066, +0.429]; 350M +0.007; 600M +0.102 [−0.087, +0.320] | +0.093; +0.012; +0.062 | 9–11 EN / 27–34 non-EN tasks | same | No detectable difference. Interval half-width ≈ 0.2. |
| C11 | **Seed null at 175M shifts with seed 1904** | 0.441 [0.394, 0.494] (below 0.5) | 0.491 [0.405, 0.586] | 36 tasks | same (`variant == seed_null`, `size == 175M`) | **Flag.** With seed 1904 in, some 175M mixes cross backends between proxy and 1B, which pulls the null below 0.5. 350M (0.452 [0.386, 0.514]) and 600M (0.486) stay level with 0.5. If the answer quotes the null, quote both versions. |
| C12 | Seed test-retest at 1B (`ref_retest`) | 0.757 [0.662, 0.843] | 0.752 [0.642, 0.846] | 47 tasks | same | The ceiling a one-seed 1B reference allows on this decision. |

## D. Scale (z9kP main weakness + Q1, Uas1 W2a)

### D-a. Inside the ladder: does DA rise as the reference grows, at a fixed proxy-to-reference ratio?

Model: DA = b0 + b1 log2(r/p) + b2 log2(r), fitted over every (p, r) cell, p < r ∈ {350M, 600M, 1B, 1.7B}, on the 32
seed-1904 families complete from 90M to 1.7B. b2 is the change per doubling of the reference. Holm runs over scorings ×
pair sets × populations.

| # | claim | acc | bBPB | population | source | safe wording |
|---|---|---|---|---|---|---|
| D1 | DA change per doubling of the reference (b2), all gated decisions | mono +0.002 [−0.010, +0.012]; multi +0.006 [−0.003, +0.014]; p_holm 1.0 | mono −0.021 [−0.031, −0.012]; multi −0.018 [−0.025, −0.011]; p_holm ≤ 0.001 | 14 cells per line | S `scale_trend_da_size_fit_both_axes.csv` (`block == ladder`, `population == all gated`, `model == log2(r/p) + log2(r)`, `term == log2(r)`): `coef`, `lo`, `hi`, `p_holm` | Accuracy: **a bound, not an absence**: "at most +1.2 (mono) / +1.4 (multi) points of DA per doubling at 95 %". bBPB: a decline per doubling, significant after Holm. |
| D2 | Same on fixed decisions (present at every (p, r)) | mono +0.005 [−0.007, +0.017]; multi +0.010 [+0.001, +0.020], p_holm 0.69 | mono −0.021; multi −0.018 (p_holm ≤ 0.001) | rule 13 | same (`population == fixed`) | The multi-axis accuracy rise does not survive Holm. |
| D3 | Decisive-at-1.7B stratum (z > 2 at 1.7B, scored against r < 1.7B) | multi +0.033 [+0.006, +0.058], p_holm 0.30; mono +0.017 [−0.028, +0.066] | mono −0.032 [−0.064, +0.003]; multi −0.013 | selected by the 1.7B run | same (`population == decisive at 1.7B (fixed), r<1.7B`) | Selected by the model it is closest to. Not significant after Holm. |
| D4 | DA to 1.7B per proxy (ladder block, all gated) | mono 0.504–0.521 (1B 0.521 [0.489, 0.563]); multi 0.530–0.560 (1B 0.560 [0.531, 0.597]) | mono 0.550–0.591 (1B 0.562 [0.522, 0.600]); multi 0.584–0.606 (1B 0.594 [0.564, 0.621]) | 368–555 acc / 906 bBPB tasks | S `scale_trend_da_size_both_axes.csv` (`block == ladder`, `population == all gated`, `ref == 1.7B`): `da`, `lo`, `hi` | Accuracy equals B4; bBPB differs by ≤ 0.001 because B4 drops the decisions without a seed SD. |
| D5 | Effect size against seed noise: median \|Δ\| / seed SD per size (row 2 of the figure, now with error bars) | acc mono, same-size SD: 175M 1.37 [1.14, 1.56], 600M 1.41 [1.18, 1.52], 1B 1.23 [1.07, 1.40]; pooled SD 90M → 1.7B 1.02 → 1.19 [1.05, 1.31] | bBPB mono, same-size SD: 175M 1.53 [1.32, 1.84], 600M 1.32, 1B 1.01 [0.90, 1.14]; pooled SD 90M → 1.7B 1.27 → 0.94 [0.84, 1.06] | fixed decisions, tasks with a same-size SD at 175M/600M/1B | S `scale_trend_effect_vs_seed_sd_both_axes.csv`: `median_delta_over_size_sd`, `_lo`, `_hi`, `median_delta_over_pooled_sd`, `_lo`, `_hi` | The bootstrap holds the seed SD fixed, so the interval is too narrow. The per-task SD inflates the ratio (1/s is biased up), so read this as descriptive. |
| D6 | Recipe breadth: DA to 1.7B per moved axis (mono, pooled over proxies) | L 0.527, T 0.543, arch 0.497 (0.504 size-matched), scheme 0.502, activation 0.473, optimizer 0.473 | L 0.581, T 0.649, arch 0.514, scheme 0.518, activation 0.539, optimizer 0.523 | activation and optimizer rest on 3 design pairs | S `scale_trend_da_size_by_axis_mono_axis.csv`: `da`, `lo`, `hi`, `n_design_pairs`, `da_size_matched` | The 3-pair axes are descriptive. |

### D-b. The 3B rung

| # | claim | acc | bBPB | population | source | safe wording |
|---|---|---|---|---|---|---|
| D7 | DA to 3B minus DA to 1.7B, identical decisions, paired bootstrap | mono −0.036 to +0.021, multi −0.033 to +0.008; every interval includes 0, half-width 0.075–0.105 | mono −0.049 to +0.026; multi −0.045 to +0.037; every interval includes 0, half-width 0.08–0.15 | 6 families (5 for bBPB), 90M–1B proxies; 178–275 acc / 293 bBPB tasks (mono) | S `scale_trend_da_size_3B_vs_1.7B_both_axes.csv`: `da_3B`, `da_17B`, `diff_lo`, `diff_hi` | **MDD ≈ 0.11–0.15 (accuracy), 0.12–0.22 (bBPB).** "No detectable change, low power." Never "the same". |
| D8 | DA to 3B per proxy, fixed decisions | mono 0.470–0.520; 1.7B → 3B 0.533 [0.437, 0.629] | mono 0.491–0.559; 1.7B → 3B 0.499 | 176 acc / 293 bBPB tasks | S `scale_trend_da_size_both_axes.csv` (`block == 3B`, `population == fixed`, `ref == 3B`) | The paper's "0.51–0.52 at 1.7B → 3B" (l. 515) uses its own pooled population. Here the fixed population gives 0.533 / 0.540 (mono / multi). |
| D9 | Trend b2 on the 3B block (r up to 3B) | mono −0.003 [−0.025, +0.016] | mono −0.015 [−0.037, +0.010] | 6 families, 463–500 of 500 replicates | S fit file (`block == 3B`) | Same reading as D1, wider. |

### D-c. Public base models above 3B

From the external-model agent, final. These are between-lab decisions with large effects, an upper bound for the
ladder's controlled one-axis decisions and never pooled with it. Accuracy only: the `reference_hf` parquet has no BPB
and no bBPB, so it cannot replicate the bBPB finding.

Source folder: S, files `external_scale_*` (review_external_scale.py) and `external_complement_*`
(review_external_complement.py). The `_pretrain_end` twins read Olmo-3-7B and Apertus-8B at the end of pretraining.
A decision is a line pair (one lab's model family), and it agrees when the small members order the pair like the large
members.

| # | claim | value | 95 % CI | population | source (file: rows, column) | safe wording |
|---|---|---|---|---|---|---|
| D10 | (ii) 4–8B → 27–70B: DA minus **independence** (reference outcomes shuffled across tasks within each pair; the numerator of Cohen's κ). **The honest null.** | +0.089 (DA 0.712, independence 0.623, κ ≈ 0.24) | family [0.057, 0.120]; family + pair [0.035, 0.148]; leave-one-line-out 0.045–0.131; permutation p < 0.001 | 4 lines (gemma-3 4b→27b, OLMo-2 7B→32B, Olmo-3 7B→32B, Apertus 8B→70B), 6 pairs, 128 gated tasks | S `external_complement_da_size_baselines_multi_axes.csv` (`rung == (ii) 4-8B -> 27-70B`, `statistic == da_minus_independence`): `value`, `fam_*`, `two_way_*`, `lolo_*`, `p_perm` | "Small members of public lines rank the lines above chance agreement, modestly (κ ≈ 0.24)." Between-lab decisions with large effects: an upper bound for controlled one-axis decisions, never the same quantity. |
| D11 | (ii) against the other baselines | vs coin +0.21; vs **proxy-only majority** +0.053; vs oracle majority −0.12; vs size_ref +0.33 | family + pair (quote this): coin [0.011, 0.377], proxy-only majority [−0.073, +0.182] (includes 0), oracle majority [−0.338, +0.042]. Family only: [0.161, 0.259], [0.004, 0.095], [−0.177, −0.069] | same | same file (`da_minus_coin`, `da_minus_proxy_majority`, `da_minus_oracle_majority`, `da_minus_size_ref`); also `external_scale_lines_da_size_multi_axes.csv` (`statistic == informative_proxy`) | The proxy-only majority (on every task, the order the small members give most often) is the leakage-free constant. The oracle majority reads the reference outcomes, so DA below it is not "worse than useless". |
| D12 | (i) 1B → 12–14B, DA minus independence | +0.14 (DA 0.750, independence 0.611, κ ≈ 0.36) | family [0.086, 0.187]; family + pair [0.079, 0.201] | 3 lines (gemma-3, Qwen3, OLMo-2), 3 pairs, 104 tasks | same file (`rung == (i) 1B-1.7B -> 12-14B`) | Against the proxy-only majority: +0.010, family + pair [−0.163, +0.295] (family only [−0.066, +0.203]), not distinguishable. |
| D13 | (ii) at the end of pretraining | DA − independence +0.115 | [0.06, 0.16] | same, `_pretrain_end` | `external_complement_da_size_baselines_multi_axes_pretrain_end.csv` | The checkpoint choice does not change the reading. |
| D14 | Size tiers: per-task Spearman of the line ordering, small vs large tier, minus a permutation null | ~1B → 4–8B +0.35 [0.23, 0.46]; ~1B → ≥14B +0.28 [0.16, 0.39]; 4–8B → ≥14B +0.33 [0.19, 0.42] | family bootstrap | 53–100 tasks, 3–5 lines | S `external_complement_da_size_tiers_rho_multi_axes.csv` (`statistic == rho_minus_null`) | Above the null in every tier pair. Not a rise with size. |
| D15 | **Size gap:** agreement per decade of the size ratio | −0.10 | [−0.13, −0.06] | public line pairs | S `external_complement_da_size_by_size_gap_multi_axes.csv` (+ `_quadruples`) | The farther the reference from the proxy, the lower the agreement. |
| D16 | Proxy size at a fixed gap | −0.015 | [−0.07, +0.05] | same | same | Not robust leave-one-line-out on `pretrain_end`. **Do not claim that agreement rises above 3B.** |
| D17 | Late checkpoints at 3–8B: DA-ckpt between step-series checkpoints | 0.70–0.85, but only +0.04 to +0.09 over independence | per fraction in the file | Apertus-8B, Olmo-3-7B, SmolLM3-3B step series | S `external_complement_da_ckpt_multi_axes.csv` (`da`, `da_minus_independence`) | Mostly the lab gap, not within-run stability. |
| D18 | SNR at 7–9B relative to the ladder's 1.7B (median log10 ratio) | 0.47 (≈ 3×); signal ×4.2 (log10 0.62), noise ×1.26 (log10 0.10) | [0.41, 0.65] | 46 shared tasks, 12 families | S `external_complement_snr_7_9B_summary.csv` (`median_log10_snr_ratio`, `_signal_`, `_noise_`) | Between-lab signal, not the ladder's design signal. Compare ranks only. |
| D19 | Task-rank agreement of SNR, 7–9B vs ladder 1.7B | ρ 0.32 | [−0.07, 0.62] | 46 tasks | same (`spearman_rho_snr_7_9B_vs_ladder_1.7B`) | **Underpowered:** cannot say whether the high-SNR tasks stay high-SNR. |
| D20 | acc_norm vs acc | no difference (SNR log ratio 0.027 [−0.028, +0.060]) | — | 63 tasks | same (`median_log10_snr_acc_norm_over_acc_7_9B`); `external_complement_da_size_acc_vs_acc_norm_multi_axes.csv` | The parquet has no BPB, so this is **not** a replication of the bBPB finding. |
| D21 | Measurability at 7–70B: share of the 74 shared parent tasks above chance | ladder 1.7B 64 %; Qwen3-1.7B 93 %; gemma-3-1b 65 %; OLMo-2-1B 67 %; every public model ≥ 7B 88–99 % (87.5 % OLMo-2-7B and Olmo-3-7B to 98.6 % Qwen3-14B; public models are scored on 40–72 of the 74 tasks) | family bootstrap in the file | 74 shared parent tasks | S `external_scale_gate_share.csv` | Model size, not parameters at 5× Chinchilla. Token counts are unknown and much larger, and contamination is possible. |


### D-d. Recovered from the committed answers (round 5)

| # | claim (committed answer) | acc | bBPB / BPB | population | source | safe wording / old → verified |
|---|---|---|---|---|---|---|
| D22 | "Accuracy DA is 0.50–0.56 for every proxy and every reference from 350M to 1.7B" (01 W2, 03 W1) | mono 0.504–0.524, multi 0.528–0.560; every interval inside [0.471, 0.597] | bBPB mono 0.550–0.615, multi 0.584–0.641 | ladder block, all gated, every (p, r < 1.7B and r = 1.7B) cell | S `scale_trend_da_size_both_axes.csv` (`block == ladder`, `population == all gated`): `da`, `lo`, `hi` | Verified. |
| D23 | Decisions clearly decided at 1.7B (z > 2), scored against references 350M–1B: "DA 0.60–0.70" | mono 0.601–0.656 [0.492, 0.754]; multi 0.611–0.698 [0.542, 0.764] | bBPB mono 0.649–0.726, multi 0.744–0.774 | selected by the 1.7B run | same (`population == decisive at 1.7B (fixed), r<1.7B`) | Verified. Selected by the model the nearer references resemble (D3). |
| D24 | "Per-language BPB shows no trend (DA 0.63–0.93)" | — | per-language BPB DA mono 0.630–0.903, multi 0.789–0.926; b2 mono −0.016 [−0.059, +0.023], multi +0.004 [−0.015, +0.024], p_holm 1.0 | 50 languages (ladder block; 15–20 is the 3B block) | S `scale_trend_da_size_both_axes.csv` (`rule == bpb`); fit file (`term == log2(r)`) | Verified. |
| D25 | 3B, identical decisions: "accuracy DA 0.48–0.52 against 3B and 0.48–0.53 against 1.7B (difference intervals within ±0.14)" | against 3B 0.477–0.524, against 1.7B 0.483–0.529; difference intervals inside [−0.142, +0.130] | bBPB 0.491–0.577 against 3B, 0.530–0.565 against 1.7B | 6 families (5 bBPB) | S `scale_trend_da_size_3B_vs_1.7B_both_axes.csv`: `da_3B`, `da_17B`, `diff_lo`, `diff_hi` | Verified. MDD as D7. |
| D26 | "1.7B orders 3B accuracy decisions with DA 0.52–0.53 and per-language BPB with 0.93–0.94" (03 W1) | all gated: mono 0.523 [0.427, 0.600], multi 0.527 [0.436, 0.589]; fixed 0.533 / 0.540 | per-language BPB mono 0.942 [0.750, 1.000] (15 languages, 86 decisions), multi 0.930 [0.799, 1.000]; bBPB 0.499 / 0.504 | 3B block, `size == 1.7B`, `ref == 3B` | S `scale_trend_da_size_both_axes.csv` | Verified. Six configurations: a consistency check. |
| D27 | "The median accuracy \|Δ\| is 1.3–1.4 same-size seed SDs at 175M, 600M and 1B" | all gated: mono 1.27–1.37 (1B 1.27 [1.18, 1.41]), multi 1.40–1.41 (1B 1.40 [1.26, 1.57]); fixed (D5) 1.23–1.51 | — | tasks with a same-size SD | S `scale_trend_effect_vs_seed_sd_both_axes.csv` (`block == ladder`): `median_delta_over_size_sd`, `_lo`, `_hi` | Verified (1.2–1.5 over populations). The interval holds the SD fixed (D5). |
| D28 | "K = 1 decisions agree more than K > 1: +0.11 [−0.01, 0.23]" (01 W2) | +0.113 [−0.010, +0.217] | — | mono-axis accuracy | = C6b | Verified; upper bound 0.23 → 0.217. Different axes moved (C6b): quote C6 for the like-for-like reading. |
| D29 | Share of decisions beyond two noise units (z = \|Δ\| / (√2 s) > 2, s the family-pooled seed SD of 175M–1B) on the six 3B configurations, same (task, pair) decisions gated at 1.7B and at 3B (01 W2, 03 W1) | mono 1.7B 8.5 % [4.9, 12.5], 3B 8.0 % [3.9, 12.1], change −0.005 [−0.043, +0.044]; multi 8.3 % → 7.9 %, −0.004 [−0.043, +0.038] | mono 7.1 % [4.1, 9.7] → 6.7 % [3.9, 9.7], −0.003 [−0.041, +0.035]; multi 7.1 % → 7.1 %, −0.000 [−0.036, +0.043] | 455 acc / 449 bBPB tasks, 1,907 / 1,560 decisions (mono); two-way cluster bootstrap, B = 500 | S `scale_trend_decisive_share_3B_vs_1.7B_both_axes.csv` (`review_scale_trend.decisive_share`) | "92–93 % of 3B decisions stay within seed noise, unchanged from 1.7B." The 3B noise unit is the 175M–1B family SD carried up, as at 1.7B. Replaces the FRESH pipeline's "83 %" (per-task SD, numbers2 B12). |

## E. 3B configurations (Uas1 W3)

| # | claim | value | source | safe wording |
|---|---|---|---|---|
| E1 | Six 3B runs, deep, seed 1904: scheme A at K ∈ {8, 15, 30, 50} and scheme B at K ∈ {8, 15} | 6 families | S `scale_trend_3B_configs.csv` | Matches App. E.6 (l. 2145–2147). Table 3 of the submission was wrong. It is corrected in `app_01_model_ladder.tex`. |
| E2 | Accuracy tasks scored at 3B per family | A-K8 326, A-K15 485, A-K30 720, A-K50 938, B-K8 239, B-K15 349 | same: `accuracy` | — |
| E3 | bBPB at 3B on five of six (A-K30 has none) | 209–816 tasks | same: `bbpb` | — |
| E4 | B-L30 at 3B was planned and removed before training (2026-10-09) | — | `CLAUDE.md`, `plan/3b_models.md` | — |

## F. Reformulation consistency in every language (Uas1 comment)

Population: the per-item store, final checkpoints, seed 1904, trained languages only. Item difficulty is the mean
`acc_norm` of every 90M–1.7B run (since 2026-11-27, at the authors' request; 1B and 1.7B alone gave 0.731 and 0.834). RF = letters dropped, same items (the meaning-preserving reference). LLM-RF =
Gemini rewrite. Headline population: gated at 1B and 1.7B in both twins, alignment not uncertain. Medians carry a
language-bootstrap CI; per-language values carry an item-bootstrap CI (new in round 3, also drawn as bars in
`reformulation_consistency.png`).

| # | claim | value | 95 % CI | population | source | safe wording |
|---|---|---|---|---|---|---|
| F1 | Belebele: ceiling-corrected agreement of RF and LLM-RF item difficulty (median over languages) | 0.767 | [0.748, 0.786] | 57 languages | F `reformulation_consistency_summary.csv` (`languages == gated and alignment not uncertain`): `median_rho_ceiling_corrected`, `_lo`, `_hi` | Shows no language-specific degradation; it does not prove meaning is preserved (difficulty near chance partly reflects surface features). |
| F2 | INCLUDE: the same | 0.845 | [0.818, 0.872] | 21 languages | same | — |
| F3 | Excess answer-key flips over the split-half noise (median) | Belebele 1.5 % [1.4, 1.7]; INCLUDE 1.1 % [0.7, 1.3] | as given | same | same: `median_flip_excess`, `_lo`, `_hi` | A share of ALL items, not an upper bound on defects (a flip shows only on RF-confident items). Never compare it with the manual review's 5–7 %: use F3b. |
| F3b | Excess flips per RF-confident item (the only items where a flip can show), headline population (gated, alignment not uncertain) | Belebele 7.1 %; INCLUDE 5.8 % | — | same | F `reformulation_consistency_summary.csv`: `median_flip_excess_given_rf_confident` | The bound on the defect rate if defects do not depend on RF difficulty (script docstring, check 3). F3's 2.7 % / 2.0 % are shares of ALL items and are NOT an upper bound: never write "below the manual review's 5–7 %". Write "consistent with". |
| F4 | Belebele cross-lingual check (33 parallel languages): LLM-RF minus RF, disattenuated (median) | +0.001 | [−0.010, +0.010] | 32 gated parallel languages | same: `median_xl_disatt_diff` | — |
| F5 | **Flags after Holm** (one-sided p in the bad direction, Holm over the languages of a family and check) | Belebele: **tha_Thai** only (check 2: −3.8 SE, p_holm 0.0024; robust z p_holm 0.0004). INCLUDE: **azerbaijani** (agreement p_holm 6e-9, answer key 1e-12) and **arabic** (agreement 0.0011, answer key 0.005) | — | headline population | F `reformulation_consistency_summary.csv`: `holm_*` | Three languages flagged for manual review: Thai, Azerbaijani, Arabic. |
| F6 | Azerbaijani INCLUDE per-language values | agreement 0.547 [0.468, 0.617]; excess flips 5.2 % [4.0, 7.2] (Arabic 0.659 [0.589, 0.724], 3.0 % [1.6, 4.4]) | item bootstrap | 1 language | F `reformulation_consistency.csv`: `rho_ceiling_corrected_lo/hi`, `flip_excess_lo/hi` | Alignment verified by ll/byte. Likely a heavier rewrite, consistent with azj_Latn on Belebele. |
| F7 | The committed `arr/` outputs of `auto_reformulation_validity.py` | `da_by_format(_summary).csv` predates the round-2 code change. No senior answer, row of this table or plan section quotes any `arr/` file of rq00, and no `review_*.py` imports `auto_reformulation_validity` (re-checked in round 4), so it was **not re-run**. | — | — | `rq00_task_reformulation/pretraining/predictivity/arr/` | Stale. Do not quote `da_by_format*` (one qualifying task anyway). Re-run before any revision text cites it. |
| F8 | Language counts (01 comment: "59 Belebele and 36 INCLUDE languages"; "INCLUDE: 19 of the 21 languages above chance with a sound alignment; Japanese and Malayalam could not be aligned") | Belebele 59 (57 gated at 1B and 1.7B in both twins). INCLUDE 36; **23** gated, **21** gated with an alignment that is not uncertain. Uncertain alignment: Japanese and Korean (gated), Malayalam and Nepali (not gated) | counts | — | F `reformulation_consistency_summary.csv`: `n` per `languages`; `reformulation_consistency.csv`: `alignment`, `gate_*` | **Old → corrected:** "19 of 21" → "21 of the 23 gated languages"; "Japanese and Malayalam" → "Japanese and Korean" (Malayalam is uncertain but below chance, so it was never in the gated count). |
| F9 | Cross-lingual check: "33 parallel languages; only Thai outside 2.5 SE (−4.1); Azerbaijani next (−2.4)" | 33 parallel (32 gated); tha_Thai −3.79 SE, azj_Latn −2.18 SE, zho_Hans −1.70 | — | Belebele | F `reformulation_consistency.csv`: `xl_diff_over_se`; summary `n_cross_lingual`, `min_xl_diff_over_se` | Verified. After Holm, azj_Latn is flagged on the robust z only (F5). |
| F10 | "A median 9 % (Belebele) of the items RF answers confidently" flip | Belebele 6.3 % [5.7, 7.3] (raw flips among RF-confident items), 7.1 % excess over the split-half floor; INCLUDE 4.7 % [3.2, 5.5] raw, 5.8 % excess | language bootstrap (raw only) | gated and not uncertain | F summary: `median_flip_given_rf_confident` (`_lo`, `_hi`), `median_flip_excess_given_rf_confident` (no interval) | Verified. An upper bound on meaning-changing rewrites only if defects do not depend on difficulty. |
| F11 | Manual review: "5–7 % of rewrites change the answer, 230 items over 23 tasks" | 230 items, 23 tasks, 5–7 % | — | 8 languages read | paper App. D (`app_04_auto_measurability.tex`, l. 34) | Paper number, not recomputed. |

## G. Coverage and low-resource languages (z9kP Q3)

DA in this section is the **mean over tasks** (Figure 3's reading, `review_coverage`), not the pooled ratio of A/B/D.
Tier = the smallest scheme-A L that trains the language (L8 high-resource … L50 lowest). "all pairs" reads a task on
the pairs whose two members train its language (an L50-tier task has only 4 mono / 6 multi pairs). "L50 pairs" reads
every task on the same L50 decisions.

| # | claim | acc | bBPB | population | source | safe wording |
|---|---|---|---|---|---|---|
| G1 | DA-size by tier at 1B (all pairs, mono) | L8 0.522 [0.474, 0.586]; L15 0.517; L30 0.510; L50 0.550 [0.312, 0.706] | L8 0.552; L15 0.569; L30 0.583; L50 0.689 [0.417, 0.860] | 180/95/154/126 acc tasks | R `coverage_da_size_by_tier_both_axes.csv`: `da`, `lo`, `hi`, `n_tasks`, `median_pairs` | The L50 interval is wide (4 pairs per task). |
| G2 | **L8 − L50 gap within benchmark** (headline): hierarchical bootstrap (families, then languages within tier) and the exact within-family permutation p | 90M all pairs: mono +0.175 [−0.175, +0.386], perm p < 0.001; multi +0.204 [−0.082, +0.402], p < 0.001. 90M L50 pairs: +0.10 / +0.11, p 0.11 / 0.07. 1B: −0.06 to +0.04, p 0.16–0.66 | 90M all pairs: mono −0.099 [−0.292, +0.202], p < 0.001; multi −0.124 [−0.299, +0.117]. 1B all pairs: −0.130 / −0.130, p < 0.001. L50 pairs: −0.007 to −0.101 | 10 (acc) / 14 (bBPB) benchmark families, median 6–8 L50 languages per family | R `coverage_da_size_within_benchmark_gap_both_axes.csv`: `gap`, `hier_lo`, `hier_hi`, `perm_p`, `perm_p_holm` (Holm within scoring) | **Verdict.** The permutation test is conditional on these families. Within them, at 90M, L8 tasks agree more on accuracy and **less** on bBPB, but only when read on more and different decisions (all pairs). On common decisions (L50 pairs) the gap halves and is not significant. The hierarchical interval, which generalises to new families and languages, includes 0 in every row. Write "no tier dependence that generalises beyond these families". The bBPB sign flip comes from the T = 3 pairs, which move the low-resource languages by 2.8 seed SDs. |
| G3 | Same gap, the other two intervals (tests table) | 90M multi all pairs: nanmean bootstrap +0.204 [−0.027, +0.291]; conditional (draws keeping every family) narrower | — | same | R `coverage_da_size_tests_both_axes.csv` (`test == L8 - L50 gap within benchmark`): `estimate`, `lo`, `hi`, `conditional_lo`, `conditional_hi`, `share_draws_all_families` | The conditional interval is too narrow. Do not quote it. |
| G4 | Pooled L8 − L50 tier gap (not within benchmark) | 1B mono −0.028 [−0.197, +0.209]; 90M +0.042 [−0.114, +0.143] | 1B mono −0.137 [−0.302, +0.139]; L50 pairs 1B −0.171 [−0.378, −0.000] | same | same (`test == L8 - L50 tier gap`) | Accuracy half-width 0.10–0.20 (1B mono 0.20), so the **MDD is ≈ 0.15–0.29** (0.29 at 1B mono). "A tier gap below about 0.3 at 1B would go undetected here", never "no dependence". |
| G5 | DA rise 1B − 90M | acc +0.03 (mono) to +0.05 (multi), multi borderline (sign share 0.03) | no rise | same | R `coverage_da_size_sensitivity_both_axes.csv` | Leave-one-family-out is a robustness range, not a test: no p-values. |

### G-r. Recovered from the committed answers (round 5)

Source folder R. Counts are per language (accuracy tasks in `configs/tasks.json`, `auto_decision_guide.per_task`);
"above chance" is the committed gate at that size. Tier means carry a language-bootstrap interval (new).

| # | claim (committed answer 03, Q3) | acc | bBPB / BPB | population | source | safe wording / old → verified |
|---|---|---|---|---|---|---|
| G6 | "The 20 languages that enter at K = 50 average 10.9 accuracy tasks from 6.6 benchmarks, the eight K = 8 languages 40.8 from 17.6" | K = 50 tier: 10.9 tasks [9.1, 12.6] (1B row), 6.65 benchmarks [5.5, 7.6]; K = 8 tier: 40.8 [20.8, 66.5], 17.6 [14.1, 22.1]; K = 15: 22.7, K = 30: 15.7 | — | 20 / 15 / 7 / 8 languages per tier | `coverage_tasks_by_tier.csv`: `n_acc_tasks`, `n_acc_benchmarks` (+ `_lo`, `_hi`) | Verified ("6.6" is 6.65; write 6.7 or "about 7"). |
| G7 | "After the gate they keep 4.6–7.2 tasks against 15.6–22.6 (90M–1.7B)" | K = 50: 4.55 (90M) [3.8, 5.3] → 7.15 (1.7B) [6.05, 8.3]; K = 8: 15.6 (90M) [8.3, 22.9] → 22.6 (1.7B) [14.4, 32.5] | — | same | same: `above_chance` (+ `_lo`, `_hi`) | Verified. |
| G8 | "Bosnian keeps none at 90M and 175M" | bs: 1 accuracy task (Global PIQA, non-parallel), above chance from 350M | — | — | `coverage_tasks_by_tier.csv`: `languages_none_above_chance`; `coverage_by_language.csv` | Verified; it is the only language with none. |
| G9 | "At 1B, accuracy DA is 0.51–0.58 in every tier" | mono 0.510–0.550, multi 0.530–0.584 (L50 multi 0.584 [0.385, 0.743]) | — | all pairs, task mean | `coverage_da_size_by_tier_both_axes.csv` | Verified (G1 gives the mono rows). |
| G10 | "The gap between the K = 8 and K = 50 tiers is −0.03 [−0.20, 0.21] (mono) and −0.01 [−0.18, 0.17] (multi)" | mono −0.028 [−0.197, +0.209]; multi −0.013 [−0.175, +0.174] | — | 1B, all pairs | `coverage_da_size_tests_both_axes.csv` (`test == L8 - L50 tier gap`) | Verified (= G4). |
| G11 | "Per-language DA does not track benchmark count (Spearman 0.09–0.14)" | 1B all pairs: mono 0.136 [−0.165, +0.441] (p 0.34), multi 0.089 [−0.218, +0.407] (p 0.53) | — | 49 languages (rule 8) | same (`test == Spearman vs n benchmarks`): `estimate`, `lo`, `hi` (new, languages resampled), `p_perm_descriptive` | Verified. Interval ±0.3: an association below about 0.4 would go undetected; descriptive (languages share pairs). |
| G12 | "At 90M, within the same benchmark, K = 8 languages agree more: +0.18 [0.08, 0.27] (mono) and +0.20 [0.11, 0.31] (multi), over 10 benchmarks; by 1B −0.06 and −0.03" | 90M +0.175 [−0.175, +0.386] mono, +0.204 [−0.082, +0.402] multi (10 families); 1B −0.059 and −0.028 | — | all pairs | `coverage_da_size_within_benchmark_gap_both_axes.csv`: `gap`, `hier_lo`, `hier_hi` | **Old → corrected (intervals):** the old intervals kept only the draws in which every thin family survives (conditional, too narrow, G3). The hierarchical interval includes 0 (G2). Point values verified. |
| G13 | "Leaving out English or any one benchmark family moves the headlines by at most 0.02 (English, accuracy: 0.003)" | largest shift +0.018 [+0.004, +0.036] (multi 600M, without Belebele); English left out ≤ 0.003 (1B multi +0.003 [−0.001, +0.015]) | bBPB largest +0.019 [+0.008, +0.032] (multi 175M, without INCLUDE v2 EN); English left out +0.005 to +0.016 | headline task means, 90M–1B, both pair sets | `coverage_da_size_sensitivity_both_axes.csv` (`subset` starting `without`, `English left out`): `delta`, `delta_lo`, `delta_hi` (new, paired) | Verified. A range over leave-outs (robustness), not a test. |
| G14 | "bBPB DA on K = 50-tier languages is 0.05–0.11 above the headline" | — | L50 tier minus headline +0.052 to +0.110 (1B mono +0.093 [−0.130, +0.218], multi +0.102 [−0.071, +0.219]); **every interval includes 0** | all pairs, task mean | same (`subset == L50 tier`, `scoring == bBPB`) | Point values verified; **add "not significant"**: the old text read a difference the interval does not support. |
| G15 | "There the temperature pairs differ by 2.8 seed SDs in bBPB, against 0.9–1.4 in the other tiers" | — | L50 tier T pairs 2.82 [2.31, 3.16] (deep) and 2.82 [2.33, 3.20] (shallow); other tiers 0.90–1.37; depth pairs 0.62–1.09 | 1B tasks of the L50-pair reading, mono-axis | `coverage_per_pair_decomposition_by_tier_mono_axis.csv`: `median_ref_gap_seed_sd` (+ `_lo`, `_hi`, new: tasks resampled, seed SD fixed) | Verified. |
| G16 | "Per-language BPB ... at 1B has DA 0.83–0.95 in every tier" | — | per-language BPB mono 0.827–0.912 (L50 0.912 [0.359, 1.000]), multi 0.887–0.946 | 1B, one task per language | `coverage_da_size_by_tier_both_axes.csv` (`scoring == BPB`) | Verified; the L50 mono interval reaches 0.36 (4 pairs). |

## H. L381 (LHi5 typo)

| # | claim | source | wording |
|---|---|---|---|
| H1 | The submitted PDF reads, at l. 381–382 (p. 5): "… all trained languages. Full results are in Figure 7." | `arr_submission.pdf` (text at l. 382) | The sentence is complete in the submission; the line break before "Figure 7" made it read as unfinished. Say so plainly and reflow it in the revision. Do not promise to "recheck". |

## I. Reproducibility (Uas1 Repro 2, z9kP Repro 3)

| # | item | value | source |
|---|---|---|---|
| I1 | What an anonymous artifact can carry now | code (`src/signal-and-noise/analysis/`, the driver), the ladder report CSV, the eval CSVs, a guide; HF/W&B/GitHub links stay `REMOVED_LINK` until the decision (rule 19) | `RULES.md` rule 19 |
| I2 | Every rebuttal number regenerates from one driver | the ten senior `review_*.py` scripts and `review_external_complement.py` are now steps of `run_all_predictivity.sh` (pass "ARR review") | `src/signal-and-noise/run_all_predictivity.sh` |
| I3 | **bBPB final-checkpoint caveat** | `utils.finals` takes each (model, task)'s last checkpoint, and the bBPB store stops early on 11 seed-1904 runs (71 rows: 1.7B L2-ZH at 10 %, 1.7B L1-FWEB at 90 %, 1.7B L2-ES at 95 %, and 8 smaller runs). Every review script filters `frac > 0.99`; **the paper's own bBPB figures still read those non-final rows as finals.** Round 4 measured the effect on the paper's Table `arr_da_size` (bBPB `all (906)` and `paired fixed (353)`, both pair sets, 90M–1B): every task-mean DA moves by ≤ 0.0005 (largest: multi-axis paired fixed 90M, 0.7028 → 0.7024), accuracy rows by 0, task counts unchanged, so no two-decimal number in the paper changes. `utils.finals` is left as is; filtering it is the user's call. | `utils.finals`; finals pickle `frac`; scratchpad `r4/finals_effect.csv` |

## L. Cost (Uas1 W1, z9kP Q2)

Same population as A (both scripts give identical per-task and suite point estimates, checked to 1e-12; the suite-mean intervals differ by up to 0.02 because the two bootstraps draw separately, so quote A's interval for the regret and L's for the doublings). Cost: measured CSCS
pretraining node-hours per run as a share of a 1.7B run (`cost_per_size.csv`: 90M 1.1 %, 175M 2.8 %, 350M 8.9 %,
600M 18 %, 1B 41 %). 6ND shares: 0.3 / 1.1 / 4.2 / 12.5 / 33 %. Slope: the gain per doubling of compute from 1B to
1.7B (1.59 doublings), gated at both. **Round 3 fixes:** the suite mean now has a `proxy only` gate and a two-way
bootstrap that resamples the tasks inside each mean and the slope's tasks. The script also now reads finals with
`frac > 0.99` (before, it read the 71 non-final bBPB rows, so its bBPB numbers differed from A's).

| # | claim | acc | bBPB | population | source (R `cost_regret_da_size_both_axes.csv` unless named) | safe wording |
|---|---|---|---|---|---|---|
| L1 | Slope: gain per doubling of compute, 1B → 1.7B | 1.70–1.78 points [1.53, 1.93] | 3.3 % of the 1.7B bBPB [2.6, 3.8] (per task); suite 2.86 [1.97, 3.80] | tasks gated at 1B and 1.7B | `slope`, `slope_lo`, `slope_hi`; `unstable_slope` False everywhere | — |
| L1b | Total accuracy gain 1B → 1.7B (01 W1, 03 Q2: "accuracy rises by 2.7–2.8 points") | slope × 1.59 doublings = 2.70–2.83 points | — | as L1 | L1 `slope` × 1.59 | Derived from L1, the doubling count is the 6ND ratio of the two rungs. |
| L2 | A wrong single-task decision costs this much reference compute (per task, mono) | 0.39–0.43 doublings = +31–35 % of a 1.7B run (1B: 0.422 [0.347, 0.516]) | 0.80–0.87 doublings = +74–83 % (1B: 0.837 [0.603, 1.305]) | per task, gate at both ends | `regret_doublings`, `_lo`, `_hi`; `extra_compute` | Assumes the 1B → 1.7B slope; mean regret over mean slope. |
| L3 | Same for the suite mean, gate at the proxy only (multi) | 175M–1B 0.03–0.06 doublings = +2–4 % (1B 0.032 [0.018, 0.112] = +2.3 % [1.2, 8.1]); **90M 0.360 [0.104, 0.823]** | 0.33–0.43 doublings (1B 0.431 [0.236, 0.839]) | `gate == proxy only`, `view == suite mean` | same | Suite-mean accuracy at 175M or above is the cheap reliable choice. The bBPB suite mean is not. |
| L4 | Pareto set (measured cost against normalised regret, within pair set and scoring) | per-task 90M (mono, multi); suite mean 175M (mono, multi), 600M (multi) | per-task 90M (mono); suite mean 90M, 350M (multi), 350M (mono) | quotable views: per task at both gates, suite mean proxy-only | `pareto` | The Pareto set mixes views. "A small proxy read on the suite mean dominates a 1B single-task read." |
| L5 | Break-even target: the proxy pays until the target run is this many 1.7B runs (2-way decision, measured cost) | suite mean, proxy-only, multi, 175M–1B: 46–81 (1B 52 [15, 96]); per task 3.5–6.3 | suite mean 3.3–8.6 (mono and multi mixed); **multi-axis only 3.4–7.0** (1B 3.39 [1.50, 6.67]); mono-axis only 3.3–8.6 (1B 3.28 [1.20, 12.58]); per task 1.3–2.6 (1B mono 1.50 [0.80, 2.28]) | as above | `breakeven_target_measured`, `_lo`, `_hi` (`view == suite mean`, `gate == proxy only`, split by `pairs`) | Assumes the 1.7B regret and the 1B → 1.7B gain carry to the target (D bounds that to 3B only) and that the 1.7B decision itself loses nothing (conservative for the proxy). No interval on cost. |
| L6 | Net of the noise floor (y − 1B rerun floor) | per task 0.03–0.11 (1B mono 0.088 [−0.227, +0.320]) | per task 0.00–0.06 | conservative interval (y_lo − floor_hi, y_hi − floor_lo) | `net_of_floor`, `_lo`, `_hi` | Every interval includes 0. The suite-mean floor rests on 3–4 configurations (interval [0, 1]), so suite-mean "net" values are not informative. |
| L7 | **Absolute cost per run** (6ND with the trained D ≈ 100N, Table 2; measured CSCS pretraining node-hours, Clariden, 4 GH200 per node, kept node-hours to 2026-10-11 over the runs of the size) | 90M: 5.0e18 FLOPs, 6.4 node-h (25 GPU-h); 175M: 1.85e19, 16.1 (64); 350M: 7.2e19, 51.1 (204); 600M: 2.14e20, 105 (420); 1B: 5.66e20, 236 (944); **1.7B: 1.71e21, 577 (2,307)**; 3B: 5.40e21, 1,216 (a LOWER BOUND, do not quote: below the physical floor of ~1,537 node-h from the fastest logged 3B step, most likely requeued instances dropped by `sacct -X` without `-D`. Iteration-time estimate 1,630, see arr-beyond-3b-plan.md) (4,865) | — | 33 / 38 / 32 / 38 / 40 / 32 / 6 runs | R `cost_per_size.csv`: `C_6ND`, `C_6N_100N`, `pretrain_node_h_per_run`, `pretrain_gpu_h_per_run`, `cluster`; the 3B row in S `cost_per_size_above_reference.csv` (rule 10 keeps 3B out of rq02) | Measured, no interval. 6N·100N gives 4.9e18 … 1.73e21 (3B 5.4e21). Azure runs are not in the accounting; the 1.7B figure (577 node-h) sits 7 % above the iteration-time estimate of `plan/compute-budget.md` (25.6 h × 21 nodes = 538), so no 1.7B run is missing from it. Eval + BPB add 17–75 node-h per run (`eval_bpb_node_h_per_run`). |
| L8 | Absolute cost of one doubling at the reference (L1) | one more 1.7B run: 1.71e21 FLOPs, 577 node-h; it buys 1.70–1.78 accuracy points | 3.3 % of the bBPB | as L1 | L7 × L1 | — |
| L9 | **A wrong single-task decision in absolute compute** (per task, per decision = the expected loss, and per wrong decision) | per decision 181–206 node-h, 5.3e20–6.1e20 FLOPs (1B mono 196 [157, 248] node-h, 5.8e20 [4.6e20, 7.3e20]); **per wrong decision** 0.88–1.09 doublings = 487–651 node-h, 1.4e21–1.9e21 FLOPs (1B mono 568 [439, 758] node-h, 1.68e21), about one 1.7B run | per decision 427–544 node-h (1B mono 453 [299, 848]); per wrong decision 1.88–2.39 doublings = 1,550–2,450 node-h, 4.6e21–7.3e21 FLOPs (1B mono 1,590 [927, 3,760]) | per task, gate at both ends, 90M–1B, both pair sets | `extra_compute_node_h`, `extra_compute_flops`, `extra_compute_per_wrong_node_h`, `extra_compute_per_wrong_flops`, `wrong_doublings` (+ `_lo`, `_hi`) | Reference compute at the 1.7B scale that would buy back the lost gain, under L2's slope assumption. Per wrong decision counts a proxy tie as half a wrong decision. Interval: the doubling interval through 2^x − 1 (the cost itself has none). |
| L10 | Same on the suite mean, gate at the proxy only (multi) | 175M–1B: per decision 11.7–22.9 node-h (1B 13.1 [7.1, 46.6]; 3.9e19 FLOPs); per wrong decision 70–121 node-h (1B 78.8 [53.5, 185]); **90M 164 [43, 444] per decision** | 1B 201 [102, 455] per decision, 548 [302, 1,320] per wrong decision | `view == suite mean`, `gate == proxy only` | same | — |
| L11 | **Break-even target in absolute compute** (L5 × one 1.7B run) | suite mean, proxy only, multi, 175M–1B: 26,400–46,700 node-h, 8.2e22–1.5e23 FLOPs (1B 30,000 [8,400, 55,300] node-h; 1.0e23 [2.8e22, 1.85e23] FLOPs); per task 3.5–6.3 runs = 2,000–3,640 node-h (1B mono 2,010 [1,580, 2,500]), 6.7e21–1.1e22 FLOPs | suite mean multi 1,960–4,050 node-h (1B 1,960 [864, 3,840]), mono 1,890–4,970; per task 752–1,520 node-h (1B mono 867 [464, 1,320]), 2.5e21–4.5e21 FLOPs | as L5 | `breakeven_target_node_h` (= `breakeven_target_measured` × 577), `breakeven_target_flops` (= `breakeven_target` × 1.71e21, the 6ND share) (+ `_lo`, `_hi`) | Same assumptions as L5. The FLOPs and node-hour targets differ because the measured cost ratios are not the 6ND ratios. For scale: the 3B run cost 1,216 node-h (L7), so per-task bBPB breaks even below a 3B run. |
| L12 | What a proxy saves on one two-way decision (2 (C_1.7B − C_p)) | 90M 1,140 node-h / 3.40e21 FLOPs; 175M 1,120 / 3.37e21; 350M 1,050 / 3.27e21; 600M 944 / 2.98e21; 1B 682 / 2.28e21 | same | — | `saving_node_h`, `saving_flops` | Measured, no interval. |
| L13 | **Deciding with bBPB, scored in accuracy** (01 W1): the accuracy decisions, ordered by the bBPB twin at the proxy, loss counted in accuracy at 1.7B (`bbpb_acc`), against the same decisions ordered by accuracy (`accuracy_twin`) | per task, gate proxy and 1.7B, 1B: share lost mono 46 [40, 50] % (acc) vs 43 [38, 48] % (bBPB), multi 40 [35, 45] vs 39 [34, 43]; points lost mono 0.75 [0.63, 0.91] vs 0.71 [0.60, 0.87], multi 0.75 [0.63, 0.91] vs 0.72 [0.61, 0.88]; node-h mono 205 [162, 262] vs 192 [153, 247], multi 205 [163, 263] vs 196 [157, 248]; target size 3.3 [2.9, 3.7] vs 3.4 [3.0, 3.8] B. Suite mean, gate proxy only, 1B: share mono 14 [4, 50] vs 21 [3, 58], multi 9 [4, 29] vs 14 [3, 42]; points mono 0.08 [0.03, 0.32] vs 0.12 [0.01, 0.48], multi 0.07 [0.04, 0.24] vs 0.11 [0.03, 0.37]; node-h mono 19 [6, 81] vs 27 [3, 128], multi 17 [10, 58] vs 27 [7, 98]; target size mono 10.9 [5.2, 18.6] vs 9.0 [4.2, 25.4], multi 11.5 [6.2, 15.3] vs 9.1 [4.8, 17.6] B | — (both scored in accuracy) | the accuracy decisions whose two configurations both have a bBPB twin score (about 95 % of per-task decisions, 13 tasks without a twin) | `cost_regret_da_size_both_axes.csv` rows `bbpb_acc`, `accuracy_twin`; target size = 1.7 × √`breakeven_target` (6ND, D = 100N) | Accuracy-gated tasks only: the regime where accuracy is at chance is not covered. |
| L14 | Paired difference bbpb_acc − accuracy_twin on identical decisions, same bootstrap draws (01 W1: "1–5 points lower per task, 37 lower to 6 higher on the suite mean, every interval including 0"; "DA +0.02 to +0.07 on all pairs, detectably") | share lost per task: multi −0.016 to −0.047 (90M −0.047 [−0.104, +0.007], 1B −0.016 [−0.056, +0.025]), mono −0.013 to −0.050, every interval includes 0; suite mean: multi −0.314 (90M) to +0.054, mono −0.374 (90M) to +0.064, every interval includes 0. DA per task: multi +0.025 to +0.072, every interval excludes 0 (1B +0.025 [+0.002, +0.049]); mono +0.031 to +0.057, excludes 0 at 90M and 350M only | — | as L13 | `cost_bbpb_vs_accuracy_da_size_both_axes.csv`: `*_diff`, `*_diff_lo`, `*_diff_hi` | "Not detectably different in accuracy lost". Never "bBPB loses less". |
| L16 | **Benchmarks that stay reliable** (01 W2, 03 Q1): per-family accuracy DA minus the all-benchmark DA per (proxy, reference) cell, averaged over cells; 95 % task bootstrap (1,000 draws). Only the paper's references: 1.7B (proxies 90M–1B, 5 cells) and 3B (90M–1.7B, 6 cells) | →1.7B, all pairs: HellaSwag +0.219 [0.173, 0.250], 5/5 cells above, 26 tasks; XStoryCloze +0.119 [0.059, 0.146] 5/5; Global-MMLU +0.062 [0.028, 0.087] 4/5; MMMLU +0.061 [0.020, 0.093] 4/5; M-MMLU +0.048 [0.023, 0.068] 3/5. Single-axis: HellaSwag +0.211 [0.173, 0.239]. →3B: HellaSwag all pairs +0.106 **[−0.007, 0.231]** 6/6, single-axis +0.174 [0.085, 0.264] 6/6; MMMLU +0.126 [0.094, 0.149]; M-MMLU +0.077 [0.032, 0.144]; Global-MMLU +0.073 [0.016, 0.126] (all 6/6); XStoryCloze +0.007 [−0.108, 0.057] 4/6. Public 4–8B → 27–70B: XStoryCloze 0.784 (9 tasks), HellaSwag 0.758 (7), Global-MMLU 0.625 (10, below), all 0.712; MMMLU/M-MMLU not in the public suite. With intermediate references (350M–1B) translated MMLU is at the average (−0.02 to +0.05); not quoted | — | N `rq10_size_generalisation/review_family_reliability.py` → `review/family_reliability_da_size_both_axes.csv`, `review/family_reliability_public.csv` | "HellaSwag above the average benchmark for every proxy size against 1.7B and 3B (all-pairs interval at 3B includes 0, single-axis does not), and on public models. Translated MMLU above against both references (not every proxy size: 3–5 of 5 against 1.7B). XStoryCloze above for every proxy size against 1.7B and on public models, at the average against 3B." Never claim public models for translated MMLU, never claim the family ranking transfers (ρ 0.10–0.19). |
| L18 | **What scale changes, under every DA reading** (z9kP W1/Q1, Uas1 W2, general response): the six 3B configurations, accuracy (rule 1 gate; trained languages; ties a miss) and per-language BPB, both pair sets, 95 % task bootstrap (1,000 draws, shared for the paired difference) | Above chance (938 accuracy tasks of the six families; mask of `predictivity` up to 1.7B, 3B column from the 3B runs): 90M 41 %, 175M 44 %, 350M 48 %, 600M 54 %, 1B 60 %, 1.7B 64 %, **3B 83 %**. On the 537-task paper panel: 261 → 423 (Global-MMLU 1 → 29, INCLUDE 6 → 36, Belebele 17 → 57). Tasks above chance at 1.7B and 3B, identical decisions: DA-size 3B − 1.7B −0.035 to +0.009 (1 of 10 cells detectable), DA against 3B 0.47–0.51; DA-goal (10–90 % checkpoints) −0.052 to +0.036 (6 of 50 detectable, 5 of them negative), DA against 3B 0.45–0.52. DA-ckpt at 90 % of training: 0.71–0.78 at 90M–1.7B, 0.66 [0.63, 0.68] at 3B (all pairs; single-axis 0.66–0.78); at 10 %: 0.46–0.51 at every size. Tasks above chance at 3B only: DA-size against 3B 0.42–0.50. Per-language BPB: DA-ckpt 0.95–1.00 from 50 % of training at every size; DA-size against 3B 0.71–0.86 (vs 1.7B within −0.08 to +0.02) | — | N `rq10_size_generalisation/review_scale_definitions.py` → `review/scale_definitions_gate.csv`, `review/scale_definitions_da.csv` | "Scale changes which tasks are measurable (41 % at 90M, 64 % at 1.7B, 83 % at 3B), not agreement under any DA reading." DA-ckpt at 90 % sits near the seed null (two seeds of one design agree up to 0.75): never present 3B's 0.66 as a decline. The 3B-only tasks have their own population, never compare their DA with the both-references population as a causal effect of scale. |
| L17 | **LLM meaning check of the rewrites** (01 C1, 02 Limitations): Sonnet 5.5 judge (Claude Code agents, frozen v2 prompt with a checklist), blind to the gold answer, on 30 random rewrites per task over all 102 production tasks (59 Belebele, 43 INCLUDE; 3,060 items) plus 102 each of identity, mismatch and three synthetic-defect controls | controls: identity 102/102 score 2, mismatch 102/102 score 0; synthetic defects (passage removed, gold option replaced, stem cut) score 0 on 290/306 and ≤1 on 300/306. Rewrites: meaning changed (score 0, not only an option reference) 1.3 % [0.9, 1.8] (Belebele 0.9 % [0.5, 1.4], INCLUDE 1.9 % [1.2, 2.8]); option referring to other options ('all/none of the above', INCLUDE only, a property of the source item that the letter-free format breaks for the programmatic version too) 1.7 % [0.9, 2.5] (INCLUDE 4.0 % [2.2, 5.9]); any change, score ≤1, 7.5 % [6.1, 8.9]. Highest score-0 tasks: INCLUDE Tagalog 27 %, Nepali 20 %, Arabic 20 % (30 items each, mostly option references). Pilot (230 human-labelled items, development set): 8/15 severe defects score 0, 4/197 clean items score 0 | — | scratch `judge/` (`build_v2.py`, `PROMPT_v2.md`, `score_v2.py`, `prod_v2_results.json`); rewrites copied read-only from `/capstor/.../rf-data/rfgm/`. Intervals: task bootstrap, 2,000 draws. Committed in `analysis/rq00_task_reformulation/llm_judge/` (`build_batches.py` reproduces the judged batches byte for byte, `prompt.md`, `batches/`, `annotations/`, `*_key.json`, `score.py` → `prod_results.json`, `v1_pilot/`). DA without the flagged items (`da_without_flagged.py` → `da_without_flagged.csv`, `flagged_items.csv`): rfgm tasks, all pairs, 90M–1B, change −0.004 to +0.001 (Belebele −0.0003 to +0.0009, INCLUDE −0.0036 to +0.0005); 56 of the 78 flagged rows are in the store (the others are untrained INCLUDE languages), each doc_id verified by the gold byte count; only the 30-item sample per task was judged | "An LLM judge blind to the answer finds a meaning change in 1.3 % of rewrites (0.9 % Belebele, 1.9 % INCLUDE)." Never say the judge proves meaning is preserved. The 230-item agreement is a development set, not a validation. |
| L15 | Target size in parameters for the full accuracy population (01 W1: "3.4–4.2B per task, about 12–16B on the suite mean") | per task multi 90M–1B 3.4–4.2 B (1B 3.4 [3.0, 3.8]); suite mean, proxy only, multi, 175M–1B 11.8–15.8 B (1B 13.0 [6.9, 17.7]). 01 W1 table, 1B multi, full accuracy population: suite mean 7 [4, 27] %, 0.06 [0.03, 0.20] points, 13 [7, 47] node-h, 559 tasks; per task 40 [34, 45] %, 0.74 [0.62, 0.89] points, 196 [157, 252] node-h | — | as L5 | 1.7 × √`breakeven_target` (6ND, D = 100N); L5's 3.5–5.9 / 46–81 are the node-hour multiples | Assumes the target trains on 100 tokens per parameter. |

## Independent recomputation (round 3)

Script: `/private/tmp/claude-501/-Users-mariagrandury-Projects-epfl-snr-multilingual/3d30f03a-ef4e-4eee-927f-b56f25f593af/scratchpad/rr3/indep.py`,
log in the same folder (`indep.log`). It uses its own loops over the raw finals and reuses only definitions (design
axes, `rule_of`, the committed mask, `gate_mask`, `benchmark_family`). Every value matches its CSV to the printed
precision:

| headline | CSV | independent |
|---|---|---|
| A1 normalised regret, mono acc, 1B | 0.453 | 0.4529 |
| B2 plug-in ceiling, mono acc, 1B; B5 `da_ties_half` | 0.619; 0.554 | 0.6187; 0.5540 |
| B2 plug-in ceiling, multi acc, 90M; B5 | 0.644; 0.560 | 0.6440; 0.5602 |
| A4/L3 suite mean, proxy-only, multi / mono acc, 1B | 0.075 / 0.147 | 0.0748 / 0.1466 |
| D4 DA 1B → 1.7B, ladder block (32 families), mono / multi acc | 0.521 / 0.560 | 0.5208 / 0.5604 |
| D 3B block, DA 1B → 3B, all gated, mono / multi acc | 0.522 / 0.525 | 0.5222 / 0.5249 |
| L cost per-task and suite rows against A's tables | identical | max abs diff 0.0 |

## Round 4 audit (2026-11-25)

Independent script: `/private/tmp/claude-501/-Users-mariagrandury-Projects-epfl-snr-multilingual/3d30f03a-ef4e-4eee-927f-b56f25f593af/scratchpad/r4/indep4.py`
(own loops over the raw finals; log `indep4.log` beside it). Re-run: `review_scale_trend.py` (all its other CSVs
byte-identical to round 3) and `review_coverage.py` (fresh decision rows under the new code-hashed cache key; every
CSV identical to round 3, so the old cache was not stale).

| row | CSV | independent (raw finals) |
|---|---|---|
| A1 norm. regret mono acc 90M / 1B; bBPB 90M / 1B | 0.452 / 0.453; 0.422 / 0.438 | 0.4518 / 0.4529; 0.4220 / 0.4376 |
| A2 multi acc 1B; bBPB 1B | 0.400; 0.416 | 0.3996; 0.4164 |
| A3 mean regret mono 1B acc / bBPB | 0.74 / 2.74 | 0.7428 / 2.7424 |
| B4/D4 DA mono acc 90M / 1B; multi bBPB 90M / 1B | 0.508 / 0.521; 0.604 / 0.594 | 0.5082 / 0.5208; 0.6044 / 0.5935 |
| B5 `da_ties_half` mono acc 90M / 1B; multi 1B | 0.537 / 0.554; 0.593 | 0.5369 / 0.5540; 0.5926 |
| G1 1B mono acc by tier L8 / L15 / L30 / L50 (task mean) | 0.522 / 0.517 / 0.510 / 0.550 | 0.5217 / 0.5167 / 0.5101 / 0.5496 |
| `gate_mask` vs committed mask on 90M–1.7B | — | 0 differing cells (3B column: 778 pass, 155 at chance) |

Checked against their CSVs (values and intervals): A1–A3, A7–A11, B1–B2, B4–B5, B7–B8, B10–B11, C6b, C7–C12, D1–D4,
D7–D9, F1–F6, G1, G2, G4, L1–L6. Gates: every ladder row uses the committed `predictivity` mask (accuracy at proxy
and 1.7B; developer views also proxy-only); the 3B block adds the 3B column from the same trained-runs Wilson rule.
Rule 5 is applied per (task, proxy) cell in every DA; the C6 deep-vs-shallow rows meet it at the regime's cell.
`frac > 0.99` is applied by every senior script that reads ladder finals.

Changes in round 4 (old → new): C6 review2 +0.05 [−0.01, +0.11] → senior acc +0.022 [−0.103, +0.130], bBPB +0.041
[−0.018, +0.108]; B4 bBPB mono upper 0.591 → 0.590 and intervals added; B10 half-width 0.10–0.13 → 0.09–0.15, "a gain
up to about 0.10" → "up to +0.12 to +0.20", expected gain 0.017–0.028 → 0.016–0.024 (acc) / 0.010–0.028 (bBPB), mono
task counts 29–39 / 98 added; D4 intervals added; D7 mono acc −0.037 → −0.036, multi −0.032 → −0.033, bBPB mono
−0.050 → −0.049, half-width 0.08–0.12 → 0.075–0.105 (acc) / 0.08–0.15 (bBPB), MDD 0.10–0.14 → 0.11–0.15 (acc) /
0.12–0.22 (bBPB); G4 "MDD ≈ 0.2 (half-width 0.15–0.21)" → half-width 0.10–0.20, MDD 0.15–0.29; F6 lower bound 0.471 →
0.470; the Ties, Averaging and Power defaults rewritten (`da_ties_half` counts a tie on either side as 1/2; G is a task
mean, A/B/D/L are pooled).

**Interval convention for D10–D12 (added after the answer reviews):** quote the family + pair (`two_way_*`) interval, which resamples task families and line pairs. The family-only interval leaves out the variation from having only 6 or 3 pairs and is too narrow. Source: `external_complement_da_size_baselines_multi_axes.csv`. Under this convention independence is still beaten (D10 [0.035, 0.148], D12 [0.079, 0.201], permutation p < 0.001), but the proxy-only majority is not (D11 includes 0).

## Round 5: recovered numbers and absolute cost (2026-11-25)

Every number the committed answers (`git show 030a7038:documents/paper/arr-review-0{1,2,3}-answer.md`) quoted was traced to
a row. Those already in the table: A1–A4, A7–A10 (A3 0.74 points / 2.74 % at 1B mono), B1–B2, B4, B7 (1B multi decisive
0.746 [0.675, 0.811]), B8, B10, C1–C6b, D1–D3, D5, D7, E1–E3, F1–F5, G1–G4, L1–L6 (6ND shares 0.3 / 1.1 / 4.2 / 12.5 /
33 %; bBPB per-task break-even 1.3–2.6). The rest are the new rows A14–A23, B13–B20, C13–C21, D22–D28, F8–F11, G6–G16 and
L7–L12, each recomputed by a senior script (new columns only; every pre-existing column of every regenerated CSV is
identical to the staged one, max abs diff 0).

Code (minimal additions, no shared function touched): `review_regret.py` (`weighted_da_minus_da` paired difference via a
`diffs` argument of `boot_ratios`; `share_decisive(_task_sd)`, `mean_regret_sd_per_wrong_task_sd`); `review_cost.py`
(`wrong_doublings`, absolute `_flops` / `_node_h` columns, `saving_*`, `C_6N_100N`, GPU-hours, the 3B row written to rq10's
review folder as `cost_per_size_above_reference.csv` because rule 10 keeps 3B out of rq02); `review_coverage.py`
(`coverage_tasks_by_tier.csv`; Spearman `lo`/`hi`; sensitivity `delta_lo`/`delta_hi`; per-pair gap interval);
`review_reference_noise.py` (`share_z_below_1`, `share_z_above_2`, paired intervals of the deconvolved-ceiling gaps);
`review_english_surrogates.py` (the one-language-group stratum, the Figure 4 all-task group, four-family `mean_da_lo`/`_hi`).

Old → corrected:

- A16/A18: "13–17 % of wrong decisions are costly" and "1.5–1.8 seed SDs per wrong decision" used the per-task SD
  (inflated, A10). Headline family SD: 7–12 % and 1.1–1.3 SDs.
- A21: suite mean at 1B, multi, gate at both ends, [0.03, 0.17] → [0.039, 0.270] (the tasks inside the mean are now
  resampled). The quotable reading is A4 (proxy-only gate), whose 90M row fails.
- A23: best of set "0.24–0.47" on the suite mean is the both-ends gate; under the proxy-only gate 90M is 1.36 (worse
  than random).
- B18: "the deconvolved ceiling sits 0.01–0.04 above the proxies" compares a ties-as-miss DA with a ties-as-1/2 ceiling;
  like for like the gap is −0.013 to +0.024 and every interval includes 0.
- C15: "English is lower over every benchmark" holds against matched draws but not under the family bootstrap
  (−0.157 [−0.300, +0.021]).
- C19: the 9-task English-only ρ interval [−0.08, 0.81] → [−0.133, 0.804].
- D28: K = 1 vs K > 1 upper bound 0.23 → 0.217.
- F8: INCLUDE "19 of 21 ... Japanese and Malayalam" → "21 of the 23 gated languages; Japanese and Korean uncertain".
- G12: the 90M within-benchmark intervals [0.08, 0.27] / [0.11, 0.31] were conditional (too narrow) → hierarchical
  [−0.175, +0.386] / [−0.082, +0.402].
- G14: the bBPB L50-tier excess (+0.05 to +0.11) is not significant at any size (every interval includes 0).
- L5: the bBPB suite-mean break-even 3.3–8.6 mixes pair sets; multi-axis alone is 3.4–7.0, mono-axis alone 3.3–8.6.
