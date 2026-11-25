# Response to reviewer LHi5

Thank you for the review. We answer each point and list the changes.

## W1. How much of the low agreement is reference noise

A large part. Seed noise in the single-seed 1.7B reference alone caps the decision accuracy (DA) on accuracy tasks that any proxy can show at about 0.62, so DA should be read against 0.62, not 1. The proxies' 0.50–0.56 still falls short of that cap, and they agree with the reference well above chance only on the pairs it separates clearly.

Population: pairs of configurations at seed 1904, proxies 90M–1B against 1.7B, accuracy tasks above chance at both sizes; single-axis pairs differ along one design axis, all pairs along any. s is the seed SD pooled per benchmark family over replicate seeds; one noise unit is √2 s, so z = |Δ_1.7B| / (√2 s). Intervals are 95% cluster bootstraps over tasks and families; ranges are over proxy sizes.

Model-free evidence:
- Agreement tracks how clearly the reference separates a pair: accuracy DA is at chance below one noise unit (0.48–0.51) and rises with z in every bin, to 0.71–0.77 on single-axis and 0.74–0.84 on all pairs above three units. Two thirds of pairs (62–68%) lie below one unit.
- On pairs separated by more than two units (9–15% of pairs), accuracy DA is 0.63–0.69 (single-axis) and 0.65–0.75 (all pairs). These replace the §5 summary's 0.69–0.73, which pooled accuracy with bBPB and used one median seed SD.
- Once reference noise is cut, a proxy-size trend appears: on all pairs, 1B minus 90M accuracy DA is +0.05 [0.02, 0.08] at any z and +0.13 [0.05, 0.22] above two units. bBPB shows no such trend.
- Direct test. Four 1B configurations have three seeds (deep; language count K = 1, 2, 30 in scheme A, K = 30 in scheme B). Taking their three-seed mean as the reference instead of one seed raises the DA of the 90M–600M proxies by 0.00–0.06 on accuracy and 0.01–0.05 on bBPB (116–273 accuracy pairs per cell). Every interval includes 0: the noise model's predicted 0.01–0.03 cannot be told from no gain at this size.

The ceiling. A proxy that knew the true ordering would agree with the reference on 0.62 of single-axis and 0.64–0.65 of all accuracy pairs (plug-in estimate; 0.60–0.66 and 0.63–0.68 across four seed-SD estimates). The proxies sit 0.10–0.12 (single-axis) and 0.08–0.11 (all pairs) below it.

Sensitivity (model-based). The plug-in ceiling is biased upwards; deconvolving the distribution of true gaps lowers it to 0.54 [0.53, 0.58] (single-axis) and 0.57 [0.55, 0.61] (all pairs), 0.01–0.04 above the proxies. It falls below bBPB's observed DA, so it is a bound only. The 1B proxy's DA against a noiseless reference spans 0.52–0.81 (single-axis) and 0.61–0.94 (all pairs) across noise models, too wide to conclude from.

Changes. A new appendix on reference noise gives the ceiling decomposition, the three-seed test and a figure of DA against z. In the §5 summary, the sentences from "Seed-to-seed noise" to "0.69 to 0.73" become: "Seed noise in the single-seed 1.7B reference alone limits the accuracy DA a proxy can show to about 0.62 (0.64 on all pairs), so DA should be read against this ceiling rather than 1. The proxies' 0.50–0.56 lies below it. On pairs the reference separates by more than two noise units, accuracy DA is 0.63–0.75."

## W2. English-only control on the same ladder

We agree, and narrow the claim. On this ladder the surrogates are no weaker on English than on non-English tasks of the same benchmarks; both groups share the single seeds and the 1.7B reference, so multilinguality is not what weakens them. ρ is Spearman's between the relative-std SNR and DA-size (90M–1B against 1.7B, all pairs, tasks above chance), with 95% cluster bootstraps.

- Language split of Figure 4's population, on benchmark families with both English and non-English tasks, excluding English text tagged with another language (INCLUDE v2 EN, CulturalBench, BLEnD). ρ is 0.62 [0.40, 0.80] for English (15 task clusters) and 0.62 [0.59, 0.65] for non-English tasks. English sits at the 51st percentile of 1,000 draws of as many non-English clusters, matched by family. Over every benchmark, English is lower (0.42 against a matched 0.58). The gap comes from English-only families such as BBH and ACP-Bench.
- English-only control. The ladder's only monolingual models are the four K = 1 configurations (DCLM-Edu deep and shallow, DCLM deep, FineWeb deep), giving 6 pairs. On the nine OLMES tasks, ρ is 0.46 [−0.08, 0.81], and on all 70 English task clusters they share it is 0.32 [0.21, 0.42].
- DataDecide (Heineman et al., 2025), same computation on the nine OLMES tasks: with all 25 recipes ρ is 0.86. The median over random 8-recipe subsets is 0.73 (95% of subsets 0.53–0.86), and over 4-recipe subsets (our 6 pairs) 0.56 (0.21–0.79), a range containing our 0.46. DataDecide's reference is 1B, so a small reference alone does not remove the correlation; few configurations per decision weaken it. Limits: DataDecide has three proxies, its noise window is the last five checkpoints of the released core split, and its tasks are not gated.
- Language mismatch. In the same six-pair layout at K = 15 and 30, the decisions change only non-English data; English-task DA is 0.48–0.49 and ρ is −0.03 to 0.03.

Changes. A new appendix on the English-only control, with the language split, the K = 1 control and the DataDecide subsampling, and three rewordings:

- Introduction, replacing "statistics computed from the proxy runs alone, used to predict ranking agreement in monolingual settings, do not transfer to our multilingual ladder": "Statistics computed from the proxy runs alone predict ranking agreement only moderately (ρ = 0.53–0.62 for the two strongest), and as well on English as on non-English tasks of the same benchmarks. They weaken when a decision compares few configurations and when it changes data in languages the benchmark does not test."
- §6, after "no single surrogate consistently predicts DA": "This weakness is not specific to multilingual benchmarks: on families with English and non-English tasks, the relative-std SNR correlates with DA equally for English and non-English tasks (ρ = 0.62), and on DataDecide cut to four recipes it is about as weak as on our English-only models (median ρ = 0.56 against 0.46)."
- Introduction, motivation: monolingual findings "need not transfer" to multilingual settings, instead of "cannot be transferred directly".

## L381–382

In the submitted PDF the sentence ends "Full results are in Figure 7." (L382), just before the §4.3 heading; the column break may make it look unfinished. We will recheck it.
