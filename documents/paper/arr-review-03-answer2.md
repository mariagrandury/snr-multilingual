# Response to Reviewer z9kP

Thank you for the careful review. You find the problem important and underexplored, the study of 218 models thorough, and the negative findings valuable. New analyses on the same ladder show no sign that they fade with scale, put a number on their cost, and show that they do not depend on which benchmarks exist.

Some terms first. A proxy is the small model a decision is made on (90M to 1B here), and the reference is the larger model whose ranking it should predict (1.7B). Decision accuracy (DA) is the share of model pairs the proxy orders like the reference. Unless stated otherwise, a decision compares two models that differ on one design axis (77 pairs). The seed standard deviation (sd) of a task is the spread of its score across runs that differ only in seed. Intervals are 95% CIs from a bootstrap that resamples benchmark-language tasks and design pairs. We keep every task above chance, without the median-DA filter of Section 5, so DA here is lower than the paper's 0.59 to 0.61.

## Scale and reference size (W1, Q1)

- **No trend within the ladder.** Accuracy DA rises by +0.003 [−0.004, +0.010] per doubling of the proxy. Even at the upper bound, reaching DA 0.75 would take more than 20 doublings.
- **No gain one size up at the same size ratio.** We take the six configurations trained to 3B and all 15 pairs among them (one or more axes moved), on the same 287 tasks. 1B to 1.7B gives 0.516 [0.460, 0.570] and 1.7B to 3B gives 0.539 [0.488, 0.588], a difference of +0.023 [−0.033, +0.081]. 600M to 1.7B against 1B to 3B differs by +0.010 [−0.051, +0.074]. So moving the reference up one size improves agreement by at most about 0.08.
- **Design effects stay inside seed noise.** We count the decisive pairs, those whose accuracy gap at a given size exceeds two seed sd of a difference. On the six 3B configurations their share is 0.183 [0.131, 0.237] at 1.7B and 0.168 [0.120, 0.227] at 3B. So about 83% of decisions at 3B are still within seed noise. Seed noise does not shrink either: the median seed sd of one run is 0.9 points at 175M, 600M and 1B.

Why does this matter beyond 3B? Agreement depends on effect size. DA is 0.467 [0.454, 0.480] when the reference gap is below one seed sd of a difference and 0.655 [0.602, 0.714] above three. Reliable proxies at larger scale would need design effects to outgrow seed noise. From 1.7B to 3B they do not: the paired change in the decisive share is −0.001 [−0.044, +0.055].

Two more points. First, small proxies do predict the 3B rankings, just not through benchmark accuracy. Per-language BPB (bits per byte on held-out text in each language) reaches 0.78 to 0.91 DA against 3B from every proxy (Appendix E.6). Second, proxy decisions are made at small scale by design. Our proxy-to-reference ratios (1.7× to 33×) cover that use, and our references are larger than the 1B reference of the English DataDecide study. We do not claim results at 70B, but nothing in the ladder predicts that the pattern fades.

**Revision.** Appendix E.6 gains the trend slope, the ratio-matched comparison and the decisive-pair result. The Limitations section states that the conclusions are established up to 3B, and gives these results as the reason to expect them to persist.

## Practical regret of wrong proxy decisions (Q2)

For every pair, the proxy picks the variant it scores higher. The regret is the 1.7B accuracy gap when that pick is wrong, and 0 otherwise. The gain is the share of an oracle's advantage over a coin flip that the proxy secures (1 is the oracle, 0 a coin flip).

| Proxy | DA | Gain | Mean regret | Mean gap at stake | Costly reversals |
|---|---|---|---|---|---|
| 90M | 0.508 [0.489, 0.531] | 0.096 [0.031, 0.172] | 0.68 pt [0.58, 0.79] | 1.50 pt [1.31, 1.74] | 7.6% [6.2, 9.0] |
| 1B | 0.521 [0.498, 0.547] | 0.094 [0.029, 0.164] | 0.74 pt [0.66, 0.86] | 1.64 pt [1.48, 1.84] | 6.5% [5.4, 7.5] |

- **A per-task proxy secures little of the gain**, 0.06 to 0.11. The CI excludes zero at every size except 350M.
- **A wrong pick costs little.** The mean regret is 0.79 [0.71, 0.88] seed sd of the task at 90M and 0.71 [0.65, 0.77] at 1B. That is below the noise of a single run.
- **Most errors fall on pairs that do not matter.** 82% [79, 85] of reversals at 90M and 84% [82, 86] at 1B are on pairs whose 1.7B gap is within seed noise (two seed sd of a difference). A costly reversal, a wrong pick beyond that noise, happens in 6.3% to 7.6% of decisions across proxy sizes, about one in fourteen.
- **Averaging over the suite makes decisions useful.** One decision per pair from the mean accuracy over all tasks agrees with the reference on 0.70 to 0.81 of pairs and recovers 0.75 to 0.87 of the gain. At 175M, DA is 0.805 [0.597, 0.870] and the gain 0.872 [0.365, 0.909]. The lower bound of this gain is above 0 at every proxy size.
- **Per-language BPB recovers 0.93 to 0.98 of the gain**, except at 600M (0.73 [0.40, 0.90]).

**Revision.** The regret table and a figure go into Appendix E.2, next to the near-tie analysis, with one paragraph in Section 5.4.

## Benchmark coverage and low-resource languages (Q3)

- **By resource tier.** Languages enter the mixtures in order of resources. Accuracy DA is 0.516 [0.496, 0.537] in the eight highest-resource languages (14.4 benchmark families each) and 0.508 [0.448, 0.565] in the twenty that only the 50-language mixture trains (4.9 families each). The difference is −0.008 [−0.069, +0.049], so a low-resource deficit larger than 0.07 is ruled out.
- **Per-language BPB, free of coverage gaps.** BPB exists for every trained language. Its DA is 0.81 to 0.83 in every tier. With only 50 tasks the low-minus-high difference is imprecise (+0.014 [−0.178, +0.177]), but it points to no deficit.
- **Coverage subsets.** Languages with at least five benchmark families give 0.512 [0.496, 0.530], those with fewer 0.502 [0.430, 0.565]. Weighting languages equally (0.514 [0.500, 0.528]) or removing English (0.515 [0.497, 0.536]) changes nothing.
- **Leave one benchmark out.** Dropping any one of the 36 families moves pooled accuracy DA between 0.501 (without HellaSwag) and 0.519 (without Belebele). A bootstrap over families gives 0.512 [0.488, 0.548].

The finding does not hinge on high-resource languages or on any single benchmark. The real limit is coverage itself: about five benchmark families per low-resource language, which widens their intervals.

**Revision.** A new subsection of Appendix E, "Benchmark coverage", gives these numbers as a table.

## Reproducibility, data and software

On publication we release all 218 models with their checkpoints, the data builds, the evaluation results, the training and analysis code, and the per-benchmark guide (footnotes 1 and 2). Appendices A to C give every hyperparameter, mixture share and task configuration. A released script regenerates every number here.

## Summary of the revision

Appendix E.6 and the Limitations section gain the scale analyses, Appendix E.2 and Section 5.4 the regret analysis, and a new subsection of Appendix E the coverage table. The conclusions stay the same, now with explicit bounds on scale, cost and coverage.
