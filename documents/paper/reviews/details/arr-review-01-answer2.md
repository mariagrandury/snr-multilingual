# Response to Reviewer Uas1

Thank you for a careful review. The 218-model ladder lets us answer each point with a new analysis, without new training. Some terms first. A proxy is the small model a decision is made on (90M to 1B here), and the reference is the larger model whose ranking it should predict (1.7B). Unless stated otherwise, a decision compares two models that differ on one design axis (77 pairs). Intervals are 95% CIs from a bootstrap that resamples both benchmark-language tasks and model pairs. We keep every task above chance, without the median-DA filter of Section 5, so DA here is lower than the paper's 0.59 to 0.61.

## W1. The practical cost of unreliable decisions

You are right that decision accuracy (DA, the share of model pairs the proxy orders like the reference) counts every reversal the same. The regret of a decision is the 1.7B accuracy gap between the two models when the proxy picks the worse one, and 0 otherwise. The gain is the share of an oracle's advantage over a coin flip that the proxy secures (1 is the oracle, 0 a coin flip).

| Proxy | DA | Gain | Mean regret | Mean gap at stake | Costly reversals |
|---|---|---|---|---|---|
| 90M | 0.508 [0.489, 0.531] | 0.096 [0.031, 0.172] | 0.68 pt [0.58, 0.79] | 1.50 pt [1.31, 1.74] | 7.6% [6.2, 9.0] |
| 1B | 0.521 [0.498, 0.547] | 0.094 [0.029, 0.164] | 0.74 pt [0.66, 0.86] | 1.64 pt [1.48, 1.84] | 6.5% [5.4, 7.5] |

The seed standard deviation (sd) of a task is the spread of its score across runs that differ only in seed.

- **A wrong pick costs little.** The mean regret is 0.79 [0.71, 0.88] seed sd of the task at 90M and 0.71 [0.65, 0.77] at 1B. That is below the noise of a single run.
- **Most errors fall on pairs that do not matter.** 82% [79, 85] of reversals at 90M and 84% [82, 86] at 1B are on pairs whose 1.7B gap is within seed noise (two seed sd of a difference). A costly reversal, a wrong pick beyond that noise, happens in 6.3% to 7.6% of decisions across proxy sizes.
- **Averaging over the suite makes decisions useful.** One decision per pair from the mean accuracy over all tasks agrees with the reference on 0.70 to 0.81 of pairs and recovers 0.75 to 0.87 of the gain. At 175M, DA is 0.805 [0.597, 0.870] and the gain 0.872 [0.365, 0.909]. The lower bound of this gain is above 0 at every proxy size.

**Revision.** The regret table and a figure go into Appendix E.2, next to the near-tie analysis, with one paragraph in Section 5.4. Single-task proxy decisions are noisy but cheap, and suite averages are reliable.

## W2. Larger models and other multilingual strategies

We cannot train 7B+ models, so we asked whether anything in the ladder suggests that the instability fades with scale. Nothing does.

- **No trend within the ladder.** Accuracy DA rises by +0.003 [−0.004, +0.010] per doubling of the proxy. Even at the upper bound, reaching DA 0.75 would take more than 20 doublings.
- **No gain one size up at the same size ratio.** We take the six configurations trained to 3B and all 15 pairs among them (one or more axes moved), on the same 287 tasks. 1B to 1.7B gives 0.516 [0.460, 0.570] and 1.7B to 3B gives 0.539 [0.488, 0.588], a difference of +0.023 [−0.033, +0.081]. 600M to 1.7B against 1B to 3B differs by +0.010 [−0.051, +0.074]. So moving the reference up one size improves agreement by at most about 0.08.
- **Design effects stay inside seed noise.** We count the decisive pairs, those whose accuracy gap at a given size exceeds two seed sd of a difference. On the six 3B configurations their share is 0.183 [0.131, 0.237] at 1.7B and 0.168 [0.120, 0.227] at 3B. So about 83% of decisions at 3B are still within seed noise.
- **Other strategies and recipes.** Three of our six axes are multilingual strategies (number of languages, language selection, sampling temperature), and three change the recipe (depth, activation, optimizer). Accuracy DA is 0.46 to 0.54 on all six. After Holm correction for six tests, the gain is significant only on the number of languages (0.107 [0.054, 0.167]) and on temperature (0.142 [0.060, 0.234], only four pairs). We agree that the English share is fixed at 50%, and we claim nothing for other shares.

**Revision.** Appendix E.6 gains the trend slope, the ratio-matched comparison and the decisive-pair result. The Limitations section states that the conclusions are established up to 3B and with a fixed English share.

## W3. The 3B configurations

Appendix E.6 is correct and Table 3 is wrong. The six 3B models are deep, seed 1904, with scheme A at K ∈ {8, 15, 30, 50} and scheme B at K ∈ {8, 15}, where K is the number of training languages. In Table 3 the scheme-A deep row becomes "3B at K ∈ {8, 15, 30, 50}, 58 runs" and the scheme-B deep row "3B at K ∈ {8, 15}, 22 runs". The total of 218 is unchanged, and every 3B result in the paper used these six models.

## Comment. A systematic check of the reformulations

Belebele and INCLUDE have a model-based (LLM) rewrite besides the programmatic cloze rewrite, which scores the answer text instead of a letter. We checked both benchmarks in every language (48 and 43) with three tests. These intervals resample languages.

1. **Leakage: does a rewrite let a model pass in a language it never saw?** On INCLUDE at 1.7B, the model-based rewrite is above chance on 0.273 [0.173, 0.385] of never-trained runs, against 0.842 [0.713, 0.934] of trained ones. It adds no leakage over the programmatic rewrite (+0.017 [−0.031, +0.067] on the same runs). Belebele's cloze versions do leak. They pass on 0.98 to 1.00 (model-based) and 0.71 to 0.89 (programmatic) of never-trained runs at every size. An English-only 1.7B model scores 9.1 points [8.2, 10.4] above chance on the model-based rewrite of Belebele, in 48 languages it never saw (one English-only run per size).
2. **Same construct.** Two rewrites of one benchmark rank the models more alike than two different benchmarks in that language. With both tasks above chance, Spearman's rho is 0.230 [0.173, 0.291] for Belebele and 0.362 [0.290, 0.440] for INCLUDE, against 0.108 [0.019, 0.193] for two different benchmarks (paired differences +0.114 [+0.000, +0.223] and +0.254 [+0.148, +0.373]).
3. **Uniform across languages.** On INCLUDE, the model-based minus programmatic gap at 1.7B is +1.8 to +2.8 points in every resource tier. On the English-only run it is −0.1 [−0.6, +0.4], so the gain needs the language. On Belebele the gap is +6.1 to +6.4 points in every tier, but +4.3 [3.7, 4.9] of it also appears on the English-only run. About two thirds of it does not depend on the language.

So INCLUDE's rewrite passes all three tests, while Belebele's cloze versions carry a floor that needs no exposure to the language.

**Revision.**
- Appendix D.2 reports the three tests for Belebele and INCLUDE, and reads Belebele's cloze versions against the never-trained floor instead of chance.
- In Section 4.2, the claim that every model size passes the filter on Belebele gains this qualification.
- The Limitations section describes this check instead of the six-language inspection.

## Reproducibility, data and software

All models, checkpoints, data mixtures, evaluation results and analysis code will be released (footnote 1), with the scripts behind every number here.
