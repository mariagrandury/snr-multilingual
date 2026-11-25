# Response to reviewer Uas1

Thank you for the review. We answer each point and list the changes.

## W1. The cost of a wrong decision

Decision accuracy (DA) indeed counts a near-tie and a large reversal alike, so we now measure what a wrong decision costs. A decision is a task, a pair of configurations and a proxy (90M–1B) scored against the 1.7B reference at seed 1904; accuracy tasks must be above chance at both sizes. We report single-axis pairs (the configurations differ along one design axis) and all pairs. Regret is |Δ_ref| when the proxy orders the pair unlike 1.7B; normalised regret, Σ regret / Σ |Δ_ref|, is the share of the attainable 1.7B gain lost (oracle 0, random choice 0.5). With s a task's seed SD, one noise unit is √2 s. Intervals are 95% cluster bootstraps over tasks and configurations.

- On a single task, choosing by the proxy loses 0.39–0.47 of the attainable gain on accuracy and 0.40–0.45 on bBPB across proxy sizes and pair sets (1B, all pairs, accuracy: 0.40 [0.35, 0.44]); per-language BPB loses 1–5% (13% at 600M on single-axis pairs, whose depth pairs are not size-matched). Weighting by |Δ_ref| raises accuracy DA by only 3–6 points (to 0.53–0.61).
- Costly reversals, wrong decisions on pairs the reference separates by more than two noise units, are 5–7% of accuracy decisions and 13–17% of the wrong ones. That is about the share of such pairs among all pairs (9–15%): wrong decisions are mostly small because most pairs are, not because errors concentrate on near-ties. A wrong decision costs 1.5–1.8 seed SDs; the expected loss is 0.68–0.76 accuracy points per decision, against a mean |Δ_ref| of 1.5–1.9.
- Choosing by mean accuracy over the tasks both configurations are evaluated on loses only 6–13% of the gain (DA 0.70–0.83); for bBPB the suite mean does not help (33–53%). Picking the best of configurations that differ along one axis costs 0.89–0.95 of a random pick's regret on a single accuracy task and 0.24–0.47 on the suite mean.

Changes: a new appendix on the cost of wrong decisions, with these tables and a figure of weighted against plain DA by proxy size. The decision-accuracy section adds: "On a single accuracy task, choosing by a proxy forgoes 39–47% of the attainable 1.7B gain (random choice: 50%), and 5–7% of its decisions are costly reversals; choosing by mean accuracy over the suite reduces the loss to 6–13%."

## W2. Larger models and other recipes

We agree that nothing above 3B can be claimed. Inside the ladder, we tested whether agreement improves as the reference grows.

- Accuracy DA is 0.50–0.56 for every proxy and every reference from 350M to 1.7B. Controlling for the proxy-to-reference size ratio, DA changes per doubling of the reference by +0.002 [−0.010, 0.012] on single-axis pairs and +0.006 [−0.003, 0.014] on all pairs, and by +0.010 [0.001, 0.020] on the decisions present at every reference size. There is no evidence of a rise with reference size; any rise is at most about 1–2 points per doubling.
- Decisions clearly decided at 1.7B (by more than two noise units, z > 2) agree more: scored against references of 350M–1B, their DA is 0.60–0.70 and rises about 3 points per doubling on all pairs (3.3 [0.6, 5.8]; 1.7 [−2.8, 6.6] on single-axis pairs). This is partly by construction, since references nearer 1.7B resemble the model that selected these decisions.
- bBPB agreement falls about 2 points per doubling (−0.018 to −0.021, intervals below 0). Per-language BPB shows no trend (DA 0.63–0.93).
- On the six 3B configurations and identical decisions, accuracy DA is 0.48–0.52 against 3B and 0.48–0.53 against 1.7B (difference intervals within ±0.14).
- Design effects do not grow relative to seed noise up to 1B: the median accuracy |Δ| is 1.3–1.4 same-size seed SDs at 175M, 600M and 1B.

The ladder varies language count K (1–50), language-selection scheme (A/B/C), sampling temperature, depth, activation, optimizer, the English corpus (DCLM-Edu, DCLM, FineWeb) and the second language at K = 2. It does not vary the English share: 50% for K > 1, 100% at K = 1. Decisions among K = 1 models agree more than among K > 1 models (+0.11 [−0.01, 0.23], single-axis accuracy pairs), but on four design pairs that move other axes, so this is suggestive at most.

Changes: an appendix on reference size, with the trend fits, the analysis of decisions clearly decided at 1.7B and the 3B comparison. Limitations adds: "Within 90M–3B, accuracy agreement shows no evidence of rising with reference size (at most about 1–2 points per doubling); on decisions clearly decided at the reference it rises by about 3 points per doubling. We make no claim beyond 3B, nor for English shares other than 50% (K > 1) and 100% (K = 1)."

## W3. The 3B configurations

Table 3 was wrong; Appendix E.6 is correct. The six 3B runs are all deep at seed 1904: scheme A at K ∈ {8, 15, 30, 50} and scheme B at K ∈ {8, 15}. Every 3B result uses these six, except 3B bBPB, which rests on five (A K = 30 has no bBPB evaluation). Table 3 is corrected; the run totals do not change.

## Comment. Does the reformulation preserve meaning?

We added an automatic check over all 59 Belebele and 36 INCLUDE languages. Using item difficulty from the 1B and 1.7B runs, it compares each LLM-rewritten item (LLM-RF) with its programmatic twin (RF), which keeps question and options verbatim: rank agreement between the twins (corrected for split-half reliability), agreement with the item's difficulty in the other Belebele languages, and the share of items right in RF but wrong in LLM-RF, net of a noise floor. With models this close to chance, it can reveal language-specific degradation but cannot prove that meaning is preserved.

- Belebele, 57 languages above chance: median corrected agreement 0.73, 2.7% excess answer flips, no language flagged on either. On the cross-lingual check (33 parallel languages) only Thai falls outside 2.5 SE (−4.1, normal on the other two checks); Azerbaijani is next (−2.4).
- INCLUDE: 19 of the 21 languages above chance with a sound item alignment pass (median 0.83, 2.0% excess flips). Azerbaijani is an outlier, likely a heavier rewrite, consistent with its Belebele result; Arabic is borderline. Japanese and Malayalam could not be aligned.

The automatic estimate brackets the manual one (5–7% of rewrites change the answer, 230 items over 23 tasks): 2.7% of all items, and a median 9% (Belebele) of the items RF answers confidently, an upper bound if defects do not depend on difficulty. Changes: an appendix on reformulation consistency with the per-language table, flagging Azerbaijani (INCLUDE) and Thai (Belebele).

## Reproducibility, datasets and software

No result depends on private data. The training corpora (DCLM, FineWeb, FineWeb-2) and the benchmarks are public, and Appendices A–C give every size's hyperparameters, the language list of every data build and the evaluation protocol. As the paper states, all artifacts will be released upon publication: models and checkpoints (Apache 2.0), evaluation results, data mixtures, reformulated benchmarks, and training and analysis code. The revision adds a section listing each artifact with its license, and the evaluation settings of every task (prompt format, number of few-shot examples, metric).
