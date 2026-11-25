# Response to reviewer z9kP

Thank you for the review. We answer each point and list the changes.

## Generalisation beyond 1.7B and 3B (main weakness, Q1)

We cannot train contemporary sizes and claim nothing beyond 3B, but inside the ladder we tested whether decision accuracy (DA) improves as the reference grows. A decision is a task, a pair of configurations at seed 1904 and a smaller proxy; accuracy tasks must be above chance at both sizes. We report single-axis pairs (the configurations differ along one design axis) and all pairs. With s a task's seed SD, one noise unit is √2 s. Intervals are 95% cluster bootstraps over tasks and configurations.

- Accuracy DA is 0.50–0.56 for every proxy and every reference from 350M to 1.7B. Controlling for the proxy-to-reference size ratio, DA changes per doubling of the reference by +0.002 [−0.010, 0.012] on single-axis pairs and +0.006 [−0.003, 0.014] on all pairs, and by +0.010 [0.001, 0.020] on the decisions present at every reference size. There is no evidence of a rise with reference size; any rise is at most about 1–2 points per doubling.
- Decisions clearly decided at 1.7B (by more than two noise units, z > 2) agree more: scored against references of 350M–1B, their DA is 0.60–0.70 and rises about 3 points per doubling on all pairs (3.3 [0.6, 5.8]; 1.7 [−2.8, 6.6] on single-axis pairs). This is partly by construction, since references nearer 1.7B resemble the model that selected these decisions.
- bBPB agreement falls about 2 points per doubling (−0.018 to −0.021, intervals below 0). Per-language BPB shows no trend (DA 0.63–0.93).
- The 3B rung matches 1.7B. On the six deep 3B configurations (scheme A at language count K ∈ {8, 15, 30, 50}, B at K ∈ {8, 15}), 1.7B orders 3B accuracy decisions with DA 0.52–0.53 and per-language BPB with 0.93–0.94. On identical decisions, accuracy DA is 0.48–0.52 against 3B and 0.48–0.53 against 1.7B (difference intervals within ±0.14). With six configurations, this is a consistency check.

Rankings would stabilise at larger scale only if design effects outgrew seed noise. Up to 1B they do not (the median accuracy |Δ| is 1.3–1.4 same-size seed SDs at 175M, 600M and 1B); beyond 3B we cannot rule it out.

Changes: an appendix on reference size, with the trend fits, the analysis of decisions clearly decided at 1.7B and the 3B comparison. Limitations adds: "Within 90M–3B, accuracy agreement shows no evidence of rising with reference size (at most about 1–2 points per doubling); on decisions clearly decided at the reference it rises by about 3 points per doubling. We make no claim beyond 3B."

## Regret of wrong proxy decisions (Q2)

We now measure it. Regret is |Δ_ref| when a 90M–1B proxy orders a pair unlike 1.7B; normalised regret, Σ regret / Σ |Δ_ref|, is the share of the attainable 1.7B gain lost (oracle 0, random choice 0.5).

- On a single task, a proxy loses 0.39–0.47 of the gain on accuracy and 0.40–0.45 on bBPB, across proxy sizes and pair sets (1B, all pairs, accuracy: 0.40 [0.35, 0.44]), close to random choice.
- Costly reversals, wrong decisions on pairs the reference separates by more than two noise units, are 5–7% of accuracy decisions and 13–17% of the wrong ones. That is about the share of such pairs among all pairs (9–15%): wrong decisions are mostly small because most pairs are, not because errors concentrate on near-ties. A wrong decision costs 1.5–1.8 seed SDs, and the expected loss is 0.68–0.76 accuracy points per decision.
- Aggregating helps on accuracy. Choosing by one benchmark's mean loses 27–40% of the gain; by the mean over all tasks both configurations are evaluated on, 6–13% (DA 0.70–0.83; 1B, all pairs: 0.08 [0.03, 0.17]). On bBPB the suite mean still loses 33–53%. Picking the best of configurations that differ along one axis costs 0.89–0.95 of a random pick's regret on a single accuracy task and 0.24–0.47 on the suite mean.
- Per-language BPB loses 1–5% per task (13% at 600M on single-axis pairs, whose depth pairs are not size-matched).

Changes: a new appendix on the cost of wrong decisions, with these tables and a figure of weighted against plain DA by proxy size. The decision-accuracy section adds: "On a single accuracy task, choosing by a proxy forgoes 39–47% of the attainable 1.7B gain (random choice: 50%), and 5–7% of its decisions are costly reversals; choosing by mean accuracy over the suite reduces the loss to 6–13%."

## Sensitivity to benchmark coverage and low-resource languages (Q3)

At 1B, accuracy DA shows no detectable dependence on resource tier or coverage, but the test has little power for the lowest-resource tier.

- Coverage is uneven: the 20 languages that enter at K = 50 average 10.9 accuracy tasks from 6.6 benchmarks, the eight K = 8 languages 40.8 from 17.6. After the gate they keep 4.6–7.2 tasks against 15.6–22.6 (90M–1.7B); Bosnian keeps none at 90M and 175M.
- At 1B, accuracy DA is 0.51–0.58 in every tier. The gap between the K = 8 and K = 50 tiers is −0.03 [−0.20, 0.21] on single-axis pairs and −0.01 [−0.18, 0.17] on all pairs, and per-language DA does not track benchmark count (Spearman 0.09–0.14). The intervals are wide: a K = 50-tier task is read only on the four K = 50 configurations (median 4 single-axis pairs, 6 in all).
- At 90M, within the same benchmark, the K = 8 languages agree more: +0.18 [0.08, 0.27] on single-axis pairs and +0.20 [0.11, 0.31] on all pairs, over the 10 benchmarks that cover both tiers. By 1B the gap is gone (−0.06 and −0.03).
- Leaving out English or any one benchmark family moves the accuracy and bBPB headlines by at most 0.02 (English, accuracy: 0.003).
- bBPB DA on K = 50-tier languages is 0.05–0.11 above the headline. This comes from the design, not coverage: there the temperature pairs differ by 2.8 seed SDs in bBPB, against 0.9–1.4 in the other tiers, because T = 3 shifts tokens toward low-resource languages.
- Per-language BPB needs no benchmark, covers all 50 languages, and at 1B has DA 0.83–0.95 in every tier.

Changes: an appendix on benchmark coverage, with DA by tier and coverage and the leave-one-out results, a recommendation to read per-language BPB for languages with few gated tasks, and the low power for K = 50-tier languages in Limitations.

## Reproducibility, datasets and software

We attached no artifacts during anonymous review, but no result depends on private data. The training corpora (DCLM, FineWeb, FineWeb-2) and the benchmarks are public, and Appendices A–C give every size's hyperparameters, the language list of every data build and the evaluation protocol. As the paper states, all artifacts will be released upon publication: models and checkpoints (Apache 2.0), evaluation results, data mixtures, reformulated benchmarks, and training and analysis code. The revision adds a section listing each artifact with its license, and the evaluation settings of every task (prompt format, number of few-shot examples, metric).
