# Response to Reviewer LHi5

Thank you for a careful and constructive review. The 218-model ladder let us run both controls you ask for. It has three seeds for several configurations and an English-only rung trained like every other model.

Some terms first. A proxy is the small model a decision is made on (90M to 1B here), and the reference is the larger model whose ranking it should predict (1.7B, seed 1904). Decision accuracy (DA) is the share of model pairs the proxy orders like the reference. Unless stated otherwise, a decision compares two models that differ on one design axis (77 pairs). bBPB is the bits per byte of the correct answer, a likelihood score with no chance level. Intervals are 95% CIs from a bootstrap that resamples benchmark-language tasks and design pairs. We keep every task above chance, without the median-DA filter of Section 5, so DA here is lower than the paper's 0.59 to 0.61.

## W1. How much of the low agreement is reference noise?

Reference noise is the main limit. Even a noiseless proxy would match the single-seed reference on only about 0.66 of accuracy decisions, against 0.51 to 0.52 for real proxies.

1. **Noise ceiling at 1.7B.** The seed standard deviation (sd) of a task is the spread of its score across runs that differ only in seed. We take it from the 175M to 1B replicates.
   - 81% of accuracy decisions have a 1.7B gap below two seed sd of a difference (90M: [78, 84]).
   - A noiseless proxy would agree with the single-seed reference on 0.660 to 0.665 of decisions (90M: [0.650, 0.682]). For bBPB this ceiling is 0.669 [0.656, 0.683].
   - The noise model fits accuracy. At 1B it predicts a test-retest (agreement between two seeds, item 2) of 0.682, and we observe 0.678 (ties counted half, mostly English tasks). On bBPB it is optimistic (0.643 predicted, 0.567 observed), so the bBPB ceiling is an upper bound.
2. **Observed test-retest.** Two seeds of the same configuration order the same pairs alike on 0.635 [0.569, 0.720] of accuracy decisions at 1B. At 175M and 600M it is 0.622 and 0.632, on English tasks, the only language all replicated configurations train. Not even a replicate of the reference matches it much more than two times in three.
3. **Agreement rises with the reference gap.** Accuracy DA is 0.467 [0.454, 0.480] when the reference gap is below one seed sd of a difference and 0.655 [0.602, 0.714] above three.
4. **Seed-averaged reference.** On the four configurations with three 1B seeds (six pairs, mostly English tasks), averaging the reference raises accuracy DA by +0.02 to +0.06, to 0.60 to 0.67. The change is positive at every proxy size, on bBPB too. With six pairs no single interval excludes zero (90M: +0.056 [−0.014, +0.129]). We read it as a consistent direction, not a measured effect size.

**How the headroom splits.** Chance agreement is 0.48, because a reference tie scores zero. That leaves 0.52 between chance and perfect agreement. Reference noise takes 0.34 of it (1 − 0.66), about two thirds. Of the remaining 0.18, accuracy proxies reach 0.23 to 0.33 when proxy ties count half (90M 0.228 [0.125, 0.347], 1B 0.329 [0.216, 0.460]). bBPB proxies reach 0.29 to 0.53.

**One correction.** The "0.69 to 0.73" in the Section 5 summary reads multi-axis pairs (two or more axes moved), with accuracy and bBPB pooled. On the single-axis pairs used throughout, pairs beyond two seed sd give 0.611 [0.575, 0.655] on accuracy and 0.669 [0.617, 0.717] on bBPB. The revision quotes these and names the population.

**Revision.** A new subsection of Appendix E, "Reference noise", gives the ceiling, the test-retest, DA by reference gap and the averaged reference, with a figure. The Section 5 summary quotes the ceiling. The Limitations section recommends a seed-averaged reference when compute allows.

## W2. An English-only control on the same ladder

You are right that the submission lacked this control, and it changes our wording. It uses the same seed, reference and proxies. K is the number of training languages. The English-only group (K = 1: deep, shallow, DCLM without the edu filter, FineWeb) is compared with mirror groups at K = 2, 15 and 30. Every group has four variants and six pairs. Scores pool accuracy and bBPB, and the ρ intervals resample tasks only. SNR is the signal-to-noise ratio of a benchmark. Early agreement is the ranking agreement between a proxy's 10% and final checkpoints.

| Models / tasks | DA | ρ(SNR, DA) | ρ(early agreement, DA) |
|---|---|---|---|
| English-only / English | 0.61 [0.54, 0.67] | 0.31 [0.22, 0.39] | 0.19 [0.09, 0.28] |
| Multilingual / English | 0.49 [0.47, 0.51] | 0.05 [0.01, 0.09] | 0.02 [−0.03, 0.07] |
| Multilingual / multilingual | 0.58 [0.53, 0.63] | 0.22 [0.19, 0.25] | 0.22 [0.19, 0.25] |

English-only minus multilingual (first row minus last):

- DA: +0.03 [−0.05, +0.11].
- On the one decision both groups share, deep against shallow, the English-only models are not more predictable: 0.52 [0.48, 0.57] against 0.55 [0.52, 0.57], a difference of −0.02 [−0.07, +0.03].
- Early agreement: −0.03 [−0.13, +0.06].
- SNR: +0.10 [+0.001, +0.18], just above zero. Per scoring the gap is +0.20 [−0.01, +0.39] on accuracy and +0.09 [−0.01, +0.20] on bBPB.

So the surrogates are weak in both settings, and English-only decisions are not measurably easier to predict. SNR keeps a modest edge on English-only models. Part of it may be mechanical: some multilingual groups have only three variants in a given language, which coarsens DA and lowers its correlations. The middle row is low because those decisions change the non-English half of the data, so their true effect on English benchmarks is small.

The other factors you list are held fixed or measured. Pairs per decision are equal across rows. On reference size, we take the six configurations trained to 3B and all 15 pairs among them (one or more axes moved). Agreement from 1B to 1.7B and from 1.7B to 3B differs by only +0.023 [−0.033, +0.081] on accuracy. We also count the decisive pairs, those whose accuracy gap exceeds two seed sd of a difference. At 3B their share is 0.168 [0.120, 0.227], so about 83% of decisions are still within seed noise.

**Revision.** The table goes into a new subsection of Appendix F, "English-only control". We no longer attribute the weak surrogates to multilinguality alone. The introduction and Section 6 will say that the surrogates are weak on our ladder in both settings, that SNR tracks DA somewhat better on English-only models, and that the common cause is design effects that are small against seed noise (W1). The correlations here are lower than in Figure 4 because each group holds six pairs, so we compare rows within this table only.

## L381–382: unfinished sentence

Thank you. We rewrite the sentence in Section 4.2 to say what Figure 7 shows: for each letter-format benchmark, the share of tasks above chance in the original, programmatic and model-based formats at each model size. In the same paragraph we qualify the claim that every model size passes on Belebele. An English-only 1.7B model scores 9.1 points [8.2, 10.4] above chance on the model-based rewrite of Belebele, in 48 languages it never saw. So part of that gain needs no exposure to the language. For INCLUDE this floor is small, +1.4 points [0.5, 2.3].

## Summary of the revision

Two new appendix subsections (reference noise in Appendix E, the English-only control in Appendix F), a narrower surrogate claim, and fixes to the Section 5 summary and to the Section 4.2 sentence on Figure 7.
