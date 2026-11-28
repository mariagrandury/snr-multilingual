# General Response

We thank the reviewers for their careful reviews. All three find the question important and practical, whether small proxy models and early checkpoints can reliably guide multilingual pretraining decisions (R1 S2, R2 S1, R3 S1). All three value the scale of the controlled study, 218 models from 90M to 3B in up to 50 languages (R1 S1, R2 S2, R3 S2). R2 finds our results on answer formats, cloze reformulation and BPB-based scoring directly useful for small-scale ablations (S3), and R3 values the distinction between benchmark measurability and decision reliability and our negative findings (S3).

Below, a **model configuration** is one pretraining setup of our ladder, it varies language count, language selection scheme, data sampling temperature, depth, activation, and optimizer. **Decision accuracy (DA)** is the share of decisions (two configurations compared on one task) on which a small proxy model and the reference prefer the same configuration (0.5 when decisions are random).

The reviewers raise three shared concerns. We answer each with new analyses on our 218-model ladder and two additional sources: public models from four families up to 70B (about 1,500 GH200 GPU hours of evaluation), and a separate 36-model ladder that varies the English share and has three seeds per configuration (about 41,000 GPU hours of pretraining and evaluation). None of these results below is in the submitted paper but will be added to the camera-ready version to strengthen the work. We summarise them here and detail them in the individual responses.

**Do the findings hold at larger scale? (R1 W2, R3 W1 and Q1).** R1 and R3 note that our largest reference is 1.7B, with six configurations extended to 3B, and ask whether our findings hold for larger models. New analyses of the 3B configurations and of public models up to 70B confirm the paper's two-stage findings beyond our main reference. Scale makes benchmarks measurable: the share of accuracy tasks above chance rises from 66% at 1.7B to 83% at 3B (App. E.6), and public models of 7B or more are above chance on 88–99% of the evaluated tasks. However, measurability does not imply reliable decisions. Using 3B as reference, agreement does not detectably rise under any of the paper's three settings: scale agreement (a fully trained proxy model against the fully trained reference), target agreement (an intermediate checkpoint of a proxy model against the fully trained reference) and within-model training agreement (an intermediate checkpoint against the final checkpoint of the same model). Public models from four families (Gemma-3, OLMo-2, Olmo-3, Apertus), whose design choices differ far more than our controlled interventions, also agree only modestly up to 70B (DA 0.712, Cohen's κ ≈ 0.24). Finally, the paper's practical recommendations for small-scale ablations hold at scale too. HellaSwag agrees with the reference better than the average benchmark against 1.7B (+0.22 DA), against 3B (+0.17 on single-axis pairs) and among public models.

<!-- TODO add here too the literature review -->
<!-- TODO improve link between last sentences -->

**What does a wrong decision cost? (R1 W1, R3 Q2).** R1 notes that DA counts a reversal between near-identical configurations and a large reversal alike, and R1 and R3 ask what is the practical cost of a wrong decision. We ran a new analysis that measures the performance and computational costs of every wrong decision, and we will use it to strengthen the paper's motivation. For decisions made based on mean accuracy over the suite, a 175M–1B proxy model loses 0.05–0.10 accuracy points per decision (7–14% of the attainable gain). We estimate that making decisions based on the smaller proxy models instead of with 1.7B models therefore saves compute (2,730–4,560 GH200 GPU hours per decision) for final models up to about 12–16B parameters. Decisions based on a single task lose about 40% of the gain, but only 0.72–0.76 accuracy points per decision, because large reversals are rare.

<!-- TODO improve end, conclusion? -->

**Do the findings depend on our multilingual data mixture recipe? (R1 W2, R2 W2).** Our controlled ladder varies language count, language selection scheme, sampling temperature, depth, activation, and optimizer. R1 notes that the English share is fixed at 50%, and R2 asks for an English-only control to separate the effect of multilinguality from the rest of our setup. We pretrain a separate 36-model ladder that varies the English share (30%, 60% and 90%), with three seeds per configuration. Its small models rank this share well above seed noise (DA 0.66–0.72), so fixing it at 50% in our main ladder does not hide a choice that small models fail to rank. A new English-only control on our 218-model ladder finds no detectable difference in how well the signal-to-noise ratio predicts DA on English and non-English tasks of the same benchmarks, so the weak decision reliability we report is not specific to non-English tasks.

<!-- **How reliable are the measurements behind the decisions? (R2 W1)** R2 notes that most configurations, including the 1.7B reference, use a single seed, and asks how much of the low ranking agreement we find comes from this noise. New analyses show that our proxies agree with this reference as well as its seed noise allows. Even a proxy that knew the true 1.7B ranking (averaged over seeds) would agree with the single-seed reference on only 0.54–0.57 of accuracy decisions, and our proxies are not detectably below this ceiling. When the reference separates two configurations by more than two seed standard deviations, accuracy DA rises to 0.65–0.75, and in our separate 36-model ladder, averaging three seeds raises DA by +0.07 and +0.11 at two of three proxy sizes. -->

<!-- **How reliable are the LLM reformulations? (R1 C1, R2 Limitations).**  R1 and R2 ask whether our LLM reformulation of letter-format benchmarks preserves item meaning. A new LLM-based check of the reformulated benchmarks, over all 59 Belebele and 43 INCLUDE languages, finds a meaning change in only 1.3% [0.9, 1.8] of the reformulated items, and removing them changes DA by −0.004 to +0.001. -->

**Changes to the paper.** We will use the additional page to include the key new results and add appendices on the cost of wrong decisions, on generalisation to larger scale and other recipes, on reference noise, on the English-only control, on benchmark coverage and on the reformulation checks, and update the introduction, §5 and the Limitations section accordingly. These additions bound the paper's claims more precisely and make its practical message more concrete. We will release the models and all checkpoints, the evaluation results, the reformulated benchmarks and the code. The project page linked in the paper (footnote 2) already turns the findings into a guide for practitioners, with a recommender of reliable benchmarks and a table of the multilingual benchmarks available per language. We address the remaining points in the individual responses, and will address all other comments in the camera-ready version.

# Reviewer 1: Uas1

## Scores

- Confidence: 4 = Quite sure. I tried to check the important points carefully. It's unlikely, though conceivable, that I missed something that should affect my ratings.
- Soundness: 3 = Acceptable: This study provides sufficient support for its main claims. Some minor points may need extra support or details.
- Excitement: 3 = Interesting: I might mention some points of this paper to others and/or attend its presentation in a conference if there's time.
- Overall Assessment: 3 = Findings: I think this paper could be accepted to the Findings of the ACL.

## Summary

This paper investigates whether evaluations of small multilingual language models can reliably guide pretraining decisions at larger scales. The authors train 218 models ranging from 90M to 3B parameters, varying language mixtures, architectures, optimizers, and other design choices, and evaluate their performance across multilingual benchmarks. The findings show that evaluation reliability depends on model size, language exposure, answer format, and scoring method, while smaller models often fail to predict the relative performance of design choices at larger scales.

## Strengths

- S1. Extensive experimental evaluation. The paper trains 218 models across multiple scales, language mixtures, and pretraining configurations, providing substantial empirical evidence
- S2. Meaningful research problem. The paper investigates an important practical question: whether small-scale experiments can reliably guide multilingual LLM development
- S3. The paper examines benchmark measurability, scaling behavior, decision agreement, and scoring strategies, providing insights into the limitations of small-scale evaluations

## Weaknesses

- W1. The paper measures decision reliability using pairwise ranking agreement between small and large models. However, this metric treats minor ranking differences and major performance reversals equally. Although the authors analyze near-tied models, they do not quantify how much performance is lost when selecting a configuration based on a small model. Consequently, the results do not clearly establish the practical cost of unreliable decisions.
- W2. Although the paper trains 218 models, most conclusions rely on models up to 1.7B parameters, with only limited experiments at 3B. All models follow a shared architecture and training recipe, including a fixed 50% English allocation in multilingual settings. It remains unclear whether the observed decision reliability patterns extend to substantially larger models or different multilingual pretraining strategies.
- W3. There is an inconsistency in the reported 3B configurations. Table 3 lists 3B models for schemes A and B at language counts of 8, 15, and 30, whereas Appendix E.6 lists scheme A at 8, 15, 30, and 50 and scheme B at 8 and 15. Please clarify which configurations were used in the 3B generalization experiments.

## Comments and Questions

- C1. The LLM-based benchmark reformulation is manually inspected in six languages. A more systematic check of whether reformulation preserves question meaning across languages would strengthen the evaluation.

## Reproducibility, Datasets and Software

- Reproducibility: 2 = They would be hard pressed to reproduce the results: The contribution depends on data that are simply not available outside the author's institution or consortium and/or not enough details are provided.
- Datasets: 1 = No usable datasets submitted.
- Software: 2 = Documentary: The new software will be useful to study or replicate the reported research, although for other purposes it may have limited interest or limited usability. (Still a positive rating)

## R1 Answer

We thank R1 for a careful review and for recognising the extensive evaluation of our 218 controlled models (S1), the practical importance of the question (S2) and the breadth of our analyses of measurability, scaling, agreement and scoring (S3). R1's main concerns are the practical cost of a wrong decision (W1) and whether our findings extend to larger models and other training configurations (W2). We answer both with new analyses from three sources. On our 218-model ladder, we measure the performance and computational cost of every wrong decision and the agreement as the reference grows to 3B. Beyond our ladder, we evaluate open-weight public models from four families up to 70B, and report also results on a separate 36-model ladder that varies the English share (30%, 60% and 90%). We also ran two new systematic checks of the LLM reformulation over all languages, one of them with an LLM judge (C1). The project website linked in the paper (footnote 2, scaling-reliability.netlify.app) already turns our findings into a guide for practitioners. These additions make the practical message of the paper more concrete, and we thank R1 for the suggestions that led to them.

### W1. The cost of unreliable decisions

<!-- The paper measures decision reliability using pairwise ranking agreement between small and large models. However, this metric treats minor ranking differences and major performance reversals equally. Although the authors analyze near-tied models, they do not quantify how much performance is lost when selecting a configuration based on a small model. Consequently, the results do not clearly establish the practical cost of unreliable decisions. -->

R1 notes that decision accuracy (DA) counts a reversal between two near-identical configurations and a large reversal alike, the paper examines near-tide configurations (§5) and the reviewer asks how much a wrong decision actually costs. We ran a new analysis that measures the performance and computational costs of every wrong decision. We thank the reviewer for this suggestion, as we will use it to strengthen the paper's motivation.

When the proxy size and the 1.7B reference prefer different configurations, choosing based on the proxy size loses the performance gain of the better configuration at 1.7B. We report as performance cost the share of that attainable gain lost (0% when every decision matches the reference, 50% when decisions are random). This cost weights each wrong decision by how much the two configurations differ at 1.7B, so a reversal between near-identical configurations costs little and a large reversal costs much.

The computational cost converts lost accuracy points into compute. Between 1B and 1.7B, accuracy rises by 2.7–2.8 points. Each lost point costs the extra compute needed for the final model to gain it back. One 1.7B run costs 577 node-hours (nodes of four GH200 GPUs). Since a decision compares two configurations, deciding with two 90M–1B models instead of two 1.7B ones saves 2 × (577 − proxy cost) = 682–1,140 node-hours. This saving is fixed, but the compute needed to recover the lost points grows with the size of the final model, the one trained after the decision. Making a decision based on the small model pair is therefore worth using up to the final model size at which the compute needed to recover the lost points equals the compute saved.

We find that for decisions made based on mean accuracy over the suite, a 175M–1B proxy model loses only 0.05–0.10 accuracy points per decision (7–14% of the attainable gain, over all 496 pairs of configurations). Moreover, making decisions based on the smaller proxy models instead of with 1.7B models saves compute for final models up to about 12–16B parameters.

Decisions based on a single task lose about 40% of the gain (all pairs), but still only 0.72–0.76 accuracy points per decision, because large reversals are rare. Wrong decisions on pairs the 1.7B run separates by more than two seed standard deviations (i.e., seed standard deviations of the difference between two runs that differ only in seed) are 3–5% of accuracy decisions, and 88–93% of wrong accuracy decisions are between configurations it cannot separate from seed noise. Even then, the proxy model is worth using for final models up to 3.4–4.2B. These limits assume that the performance cost and the gain per doubling measured at 1.7B hold at the final model size, and that the final model is trained on 100 tokens per parameter like our models. The table gives both costs for a 1B proxy model on all pairs, with 95% intervals.

| Decision based on                                                   | Suite mean (559 tasks) | One task          |
| ------------------------------------------------------------------- | ---------------------- | ----------------- |
| Share of the 1.7B gain lost (%)                                     | 7 [4, 27]              | 40 [34, 45]       |
| Accuracy points lost per decision                                   | 0.06 [0.03, 0.20]      | 0.74 [0.62, 0.89] |
| Computational cost per decision for a 1.7B final model (node-hours) | 13 [7, 47]             | 196 [157, 252]    |
| Proxy worth using for final models up to (B parameters)             | 13.0 [6.9, 17.7]       | 3.4 [3.0, 3.8]    |

**Changes.** We will include a motivational sentence on the cost of unreliable decisions to the introduction, an appendix on the cost of wrong decisions, report the performance and computational costs beside DA in §5, and replace “our study does not ... quantify its impact” with these numbers.

## W2. Larger models and other recipes

<!-- W2. Although the paper trains 218 models, most conclusions rely on models up to 1.7B parameters, with only limited experiments at 3B. All models follow a shared architecture and training recipe, including a fixed 50% English allocation in multilingual settings. It remains unclear whether the observed decision reliability patterns extend to substantially larger models or different multilingual pretraining strategies. -->

<!-- We study decision reliability with controlled experiments up to our 1.7B reference, with six configurations extended to 3B. These controlled experiments vary language count, language selection scheme, sampling temperature, depth, activation, and optimizer, fixing the English share at 50%. We find that decision reliability averaged over benchmarks does not improve with scale, although some benchmarks stay reliable throughout. -->

R1 asks whether the decision reliability patterns we present extend to models larger than our reference and to pretraining recipes with different multilingual mixtures. As our Limitations section states, compute limited our controlled model pretraining experiments to 3B, after consuming almost 200,000 GH200 GPU hours. However, our 1.7B and 3B references are larger than DataDecide's 1B (Magnusson et al., 2025), and our proxies are up to 33× smaller than the reference, which matches how proxies are used in practice.
To address the generalization concern raised, we ran new analyses of three sources: the six configurations trained to 3B, public models from 4 families (Gemma-3, OLMo-2, Olmo-3, Apertus) from 4B to 70B (about 1,500 GPU hours), and pretrain a separate 36-model ladder (175M–1B) that varies the English share (30%, 60% and 90%) and has three seeds per configuration (about 41,000 GPU hours). All three support the paper's conclusions beyond our original setting.

**Literature.**
Our references are 1.7B and 3B non-embedding parameters, and our proxies are 1.7× (1B) to 19× (90M) smaller than the 1.7B reference and up to 33× smaller than the 3B reference. This matches how proxies are used in practice: DataDecide shows that ranking pretraining data at 150M already predicts the best data for a 1B target well (~7×), DoReMi tunes the data mixture of an 8B model with a 280M proxy (~29×, Xie et al., 2023), RegMix selects the mixture for a 1B model using 1M-parameter proxies (~1000×, Liu et al., 2024), and the OLMo 2 model ladder predicts 7B and 13B models from 190M–1.3B models (~5× to ~70×, Bhagia et al., 2024). Our ratios thus fall within, and toward the conservative end of, the range used in prior work.

<!-- DataDecide, Magnusson et al. 2025, ICML: https://proceedings.mlr.press/v267/magnusson25a.html -->
<!-- DoReMi, Xie et al. 2023, NeurIPS (Advances in NeurIPS 36): https://papers.neurips.cc/paper_files/paper/2023/file/dcba6be91359358c2355cd920da3fcbd-Paper-Conference.pdf -->
<!-- RegMix, Liu et al. 2025, ICLR: https://proceedings.iclr.cc/paper_files/paper/2025/hash/5f67d864aae6115374fed7beddd119e0-Abstract-Conference.html -->
<!-- Model ladders, Bhagia et al. 2025, COLM: https://arxiv.org/abs/2412.04403 -->

**Model size.**
The paper's main findings hold one size above our reference (3B) and in public models up to 70B. Scale changes which benchmarks are above chance, not whether small-model decisions transfer. Scale makes benchmarks measurable: the share of accuracy tasks above chance rises from 66% at 1.7B to 83% at 3B (App. E.6) and reaches 88–99% for public models of 7B or more. Measurability, however, does not make decisions reliable. With the 3B reference, agreement does not detectably rise under any of the paper's three settings: scale agreement (a proxy's final model against the reference), target agreement (an intermediate checkpoint against the reference) and within-model training agreement (an intermediate checkpoint against the final checkpoint of the same model).

<!-- This is consistent with the effects of our controlled design choices staying close to seed noise: 8.0% [3.9, 12.1] of single-axis accuracy decisions exceed two seed standard deviations of the difference between two runs that differ only in seed at 3B, against 8.5% at 1.7B. -->

This is consistent with our ladder's design choice axes, which stay close to seed noise at both sizes. Even easier decisions agree only modestly up to 70B. The proxy 4–8B public models order the six pairs like the reference 27-70B models with accuracy DA 0.712 on 128 tasks. These are differences between labs, much larger than our controlled one-axis design choices, yet their agreement is only +0.089 [0.035, 0.148] above what independent rankings would give (κ ≈ 0.24). This margin above independence drops by 0.10 [0.06, 0.13] for every 10x increase in the large/small model ratio.

<!-- shorter version: Public model families, whose design choices differ far more than ours, also agree only modestly up to 70B (Cohen's κ ≈ 0.24), and less as the size gap grows. -->

The limits we report are therefore unlikely to be an artefact of small scale.

Although we find that decision reliability averaged over benchmarks does not improve with scale, some benchmarks scale predictably and stay reliable throughout.
For example, HellaSwag agrees better than the median benchmark against both references and among public models.
The project page linked in the paper (footnote 2, scaling-reliability.netlify.app) turns such results into a per-benchmark guide for practitioners.

<!-- improve link between sentences -->

<!-- OPTIONAL: For the camera-ready we will re-run the public-model analysis on our full benchmark suite (with bBPB and late checkpoints of the 32–70B models, under 1,000 node-hours). -->

**Training configurations.**
The ladder varies the language count (1–50), language-selection scheme, sampling temperature, depth, activation and optimizer. If we focus on each design choice separately, single-task DA on single-axis pairs is 0.47–0.54 on accuracy and 0.51–0.65 on bBPB, so the low agreement on a single task is not specific to one kind of decision.

<!-- add also the avg task -->

The one design choice the original model ladder fixes is the English share, at 50% (100% for monolingual models). We pretrain a separate 36-model ladder that varies this share (30, 60, 90%) with three seeds per configuration. In this case, sizes 175M–600M serve as proxies against the 1B reference, and the small models rank the English share decision with DA 0.66–0.72, +0.22 to +0.27 above the DA of pairs that differ only in seed.
This higher DA is consistent with the English share affecting model quality more than our other design choices. At a fixed token budget, giving more of it to other languages lowers performance per language, the “curse of multilinguality” (Conneau et al., 2020; Chang et al., 2024). This is precisely why we decided to fix the English share in the original ladder.

<!-- Conneau: https://aclanthology.org/2020.acl-main.747 -->
<!-- Chang: https://aclanthology.org/2024.emnlp-main.236 -->

<!-- differentiate between single-axis and multi? -->

|                                           | 1.7B reference     | 3B reference       | Public models (4B–70B) |
| ----------------------------------------- | ------------------ | ------------------ | ---------------------- |
| Tasks above chance (%)                    | 66                 | 83                 | 88–99                  |
| Scale agreement (DA-size), acc            | 0.50–0.56          | 0.47–0.51          | 0.71                   |
| Scale agreement (DA-size), bBPB           | 0.55–0.64          | 0.49–0.58          | –                      |
| Scale agreement (DA-size), BPB            | 0.63–0.93          | 0.94 [0.75, 1.00]  | –                      |
| Within-model training agreement (DA-ckpt) | 0.71 [0.68, 0.73]  | 0.66 [0.63, 0.68]  | 0.70–0.85              |
| Target agreement (DA-target)              | 0.43–0.52          | 0.45–0.52          | –                      |
| HellaSwag minus average benchmark         | +0.22 [0.17, 0.25] | +0.17 [0.09, 0.26] | +0.05                  |
| Decisions beyond 2 seed SDs (%)           | 8.5 [4.9, 12.5]    | 8.0 [3.9, 12.1]    | –                      |

_DA on accuracy unless stated, 95% bootstrap intervals in brackets, – not measured. 1.7B and 3B references: our ladder, 90M–1B proxies (1.7B for BPB against 3B), 3B on the six configurations of App. E.6. bBPB: bits per byte of the gold answer. BPB: bits per byte on held-out text of each language. SDs: standard deviations of the difference between two runs that differ only in seed. Public models: 4–8B against 27–70B._

|                                  | 1.7B ref.           | 3B ref.            | 3B − 1.7B            | Public |
| -------------------------------- | ------------------- | ------------------ | -------------------- | ------ |
| Tasks above chance (%)           | 66                  | 83                 | +17                  | 88–99  |
| Scale agreement                  | 0.50 [0.48, 0.52]   | 0.50 [0.49, 0.52]  | 0.00 [−0.02, +0.02]  | 0.71   |
| Scale agreement, all pairs       | 0.51 [0.49, 0.52]   | 0.51 [0.49, 0.52]  | 0.00 [−0.02, +0.01]  | –      |
| Target agreement                 | 0.50 [0.48, 0.51]   | 0.49 [0.48, 0.50]  | −0.01 [−0.02, +0.01] | –      |
| Scale agreement, bBPB            | 0.55 [0.53, 0.56]   | 0.53 [0.51, 0.54]  | −0.02 [−0.04, +0.00] | –      |
| Scale agreement, bBPB, all pairs | 0.56 [0.55, 0.57]   | 0.54 [0.53, 0.56]  | −0.02 [−0.03, +0.00] | –      |
| Reliable − other benchmarks      | +0.12 [0.08, 0.16]  | +0.13 [0.10, 0.16] | +0.01 [−0.03, +0.05] | –      |
| Reliable − other, bBPB           | +0.05 [0.01, 0.09]  | +0.09 [0.04, 0.13] | +0.03 [−0.02, +0.09] | –      |
| HellaSwag − median               | +0.25 [0.19, 0.31]  | +0.11 [0.03, 0.22] | −0.14 [−0.24, −0.01] | +0.05  |
| HellaSwag, bBPB − median         | +0.05 [−0.05, 0.23] | +0.20 [0.08, 0.41] | +0.15 [+0.04, +0.26] | –      |
| XStoryCloze, bBPB − median       | +0.17 [−0.05, 0.41] | +0.24 [0.05, 0.38] | +0.08 [−0.20, +0.21] | –      |
| Global-MMLU − median             | +0.08 [0.01, 0.14]  | +0.09 [0.05, 0.17] | +0.01 [−0.05, +0.12] | −0.09  |
| MMMLU − median                   | +0.09 [0.03, 0.16]  | +0.09 [0.08, 0.18] | 0.00 [−0.06, +0.13]  | –      |

*DA on accuracy unless stated, 95% bootstrap intervals in brackets, – not measured. Both reference columns keep the proxy-to-reference size ratio fixed: 90M, 175M, 350M, 600M and 1B proxies against 1.7B, and 175M, 350M, 600M, 1B and 1.7B proxies against 3B (1.7–19× and 1.8–17×), pooled. They compare identical decisions: the six configurations trained to 3B (App. E.6), single-axis pairs unless stated, and the accuracy tasks above chance at both references and both proxies. 3B − 1.7B: paired difference. Scale agreement: a proxy's final model against the reference. Target agreement: a proxy's intermediate checkpoints (10–90% of training) against the reference. bBPB: bits per byte of the gold answer (five configurations). Reliable benchmarks: the benchmarks above the median benchmark against 1.7B on the configurations *not* trained to 3B, scored out of sample against all other benchmarks. Median: the median DA over benchmarks with at least five tasks. Public models: 4–8B against 27–70B.*

**Changes.** We will add an appendix on generalization in terms of scale and pretraining configurations, to present the results of our new analyses on the 3B configurations, the public models and the English share.

<!-- The Limitations section will state that above 3B our evidence comes exclusively from public models, whose between-lab decisions differ more than our controlled ones, and that the English share is varied in a separate model ladder. -->

## W3. The 3B configurations

<!-- W3. There is an inconsistency in the reported 3B configurations. Table 3 lists 3B models for schemes A and B at language counts of 8, 15, and 30, whereas Appendix E.6 lists scheme A at 8, 15, 30, and 50 and scheme B at 8 and 15. Please clarify which configurations were used in the 3B generalization experiments. -->

R1 points out that Table 3 and App. E.6 list different 3B configurations. We thank the reviewer for noticing this inconsistency. Appendix E.6 provides the correct configurations, we will correct Table 3 accordingly.

## C1. Does the reformulation preserve meaning?

<!-- **The LLM-based benchmark reformulation is manually inspected in six languages. A more systematic check of whether reformulation preserves question meaning across languages would strengthen the evaluation.** -->

R1 suggests a more robust verification that the LLM reformulation of Belebele and INCLUDE items into cloze statements preserves their meaning in every language. The paper already shows, in App. D.2, that the LLM reformulation adds no length cue (the correct option is the longest in 22.2% of the original items and 21.9% of the reformulated ones). We thank the reviewer for this robustness suggestion and ran two new checks over all languages.

**Meaning preserving verification.** We compare with Claude Sonnet, a model of a different family than the one that reformulated the items (Gemini), 30 random LLM-reformulated items per language with their original items, for all 59 Belebele and 43 INCLUDE languages. The LLM judge does not see the correct answer. It answers the reformulated question, checks for missing information, options that refer to other options, changed content and added cues. Then, it scores each original-reformulated pair: 0 (meaning or answer changed), 1 (minor change, same answer) or 2 (same meaning). On control items with known defects (e.g., passage removed, correct option replaced, question cut), it scores 0 or 1 on 300/306, and on unchanged items 2 on 102/102. It finds a meaning change in 1.3% [0.9, 1.8] of the reformulated items (Belebele 0.9%, INCLUDE 1.9%). It also finds that 1.7%, all in INCLUDE, are items whose original options refer to other options (“all of the above”), which no reformulation without answer letters can keep. Removing the flagged items changes DA on these benchmarks by −0.004 to +0.001.

**Difficulty ranking verification.** The LLM reformulation makes items easier overall, which is why more tasks clear chance. A reformulation that keeps the meaning of an item should still keep its difficulty relative to the other items. We compare each LLM-reformulated item with its programmatic cloze reformatting, which keeps the question and options verbatim and only drops the answer letters. For all the 90M–1.7B models, the ranking of items by difficulty agrees at a median 0.767 [0.748, 0.786] over the 57 Belebele languages above chance and 0.845 [0.818, 0.872] over 21 INCLUDE languages.

Neither check can prove that meaning is preserved, but both find defective reformulations rare, and removing them does not change DA. We will add an appendix with the judge's prompt, its annotations and the per-language tables.

## Reproducibility, datasets and software

The training corpora (DCLM, FineWeb, FineWeb-2) and the original benchmarks are public, and Appendices A–C give every size's hyperparameters, the language list of every data build and the evaluation protocol. We will release the models and all intermediate checkpoints under Apache 2.0, the reformulated benchmarks as freely as each original benchmark's licence allows, the data mixtures under [TODO], and the evaluation results. We will release the code, which can be used to generate data mixtures, pretrain models, evaluate them, reformulate benchmarks, and analyze their decision reliability. This can be used to reproduce the paper results but also to adapt the work for a specific use case, for example, by changing the target languages or benchmarks.

# Reviewer 2: LHi5

- Confidence: 4 = Quite sure
- Soundness: 4 = Strong
- Excitement: 3.5
- Overall Assessment: 3 = Findings

## Summary

This paper studies whether small proxy models can reliably inform pretraining decisions for multilingual LLMs. The authors train 218 models across different scales and pretraining configurations and evaluate how well decisions made using smaller models agree with those from a 1.7B reference model. The results show that many benchmarks are not measurable at small scales, and even when they are, agreement with the larger model is often weak. BPB-based scoring improves agreement, but the proposed surrogate metrics are still not reliable enough to consistently predict when proxy-model decisions will transfer.

## Strengths

- S1. The research question itself is important and very practical. Small proxy models are commonly used to make pretraining decisions, but it is not obvious that these decisions will hold at larger scales. This becomes even more challenging in the multilingual setting, where languages can behave quite differently.
- S2. The paper trains a controlled set of 218 multilingual models, requiring roughly 199K GPU hours. If the models, checkpoints, and evaluation results are released as planned, this could be a useful resource for future work on multilingual scaling, data mixtures, and evaluation.
- S3. Several results are directly relevant when designing small-scale ablations. In particular, the paper shows that letter-based multiple-choice benchmarks such as Belebele, Global-MMLU, and INCLUDE are often not informative at small scales. Reformulating them as cloze tasks substantially improves measurability, while BPB-based scoring tends to produce more stable rankings than accuracy.

## Weaknesses

- W1. I would suggest checking how much of the low agreement is actually due to noise in the reference model. Most configurations, including the 1.7B reference, use only one seed. Interestingly, the paper itself shows that when the reference separates two choices by more than two seed standard deviations, agreement improves quite substantially.
- W2. The paper argues that surrogates previously studied in monolingual settings do not transfer well to the multilingual setting, but I did not see a clean English-only analysis on this same model ladder. Without that comparison, it is difficult to separate effects of multilinguality from other aspects of the setup, such as single seeds, limited variant pairs, or the relatively small reference model. An English-only control using the same setup would make this claim much more convincing.

## Reproducibility

- Reproducibility: 4
- Datasets: 4
- Software: 4

# R2 Answers

## W1. How much of the low agreement is reference noise

<!-- I would suggest checking how much of the low agreement is actually due to noise in the reference model. Most configurations, including the 1.7B reference, use only one seed. Interestingly, the paper itself shows that when the reference separates two choices by more than two seed standard deviations, agreement improves quite substantially. -->

R2 suggests checking how much of the low agreement comes from noise in the 1.7B reference, which uses a single seed, and notes that the paper already shows higher agreement when the reference separates two configurations by more than two seed standard deviations. Our Limitations section names this risk (most configurations use a single seed), and our new analyses measure it: on accuracy, reference noise explains most of the low agreement, and our proxies agree with the reference about as well as its seed noise allows.

With one seed, the 1.7B reference ranking differs from the true 1.7B ranking (the ranking averaged over seeds), so even a proxy that knew the true ranking would disagree with the reference on some decisions. Such a proxy would agree with the single-seed reference on only about 0.54 of accuracy decisions on single-axis pairs (the 77 pairs of configurations that differ in one design choice) and 0.57 on all pairs (table below). Our proxies reach this ceiling, within intervals that include 0, and under each of the four ways we estimated seed noise, reference noise alone accounts for at least 71% of the gap between our proxies' accuracy DA and perfect agreement.

R2's observation also holds when we measure it directly: DA rises steadily with the gap between the two configurations at 1.7B. Most accuracy decisions compare configurations that differ by less than one seed standard deviation of the difference between two runs, and on those, accuracy DA is at chance. As the reference separates a pair more clearly, DA rises steadily, with accuracy and with bBPB, and on the pairs separated by more than three such standard deviations it reaches up to 0.84. When a design choice clearly matters at 1.7B, small proxies therefore mostly rank it correctly.

We pretrain another model ladder to extend our analysis on seeds and find that averaging seeds raises agreement. Our separate 36-model ladder varies the English share (30%, 60% and 90%) with three seeds per configuration and uses 175M–600M models as proxies against a 1B reference. In this ladder, averaging three seeds for both the proxy and the reference raises DA at 175M and 600M (not detectably at 350M). In the main 218-model ladder, using the mean of the four 1B configurations with three seeds as the reference raises the accuracy DA of the 90M–600M proxies by about as much as seed noise predicts, although four configurations are too few to detect a gain of this size. Averaging seeds is therefore a practical way to make small-scale decisions more reliable.

Ranges over proxy sizes, 95% intervals in brackets. A seed SD is the standard deviation of the difference between two runs that differ only in seed.

| Accuracy DA | Single-axis pairs | All pairs |
|---|---|---|
| **218-model ladder, one 1.7B seed, 90M–1B proxies** | | |
| Ceiling (proxy knowing the true ranking) | 0.540–0.546 [0.527, 0.576] | 0.568–0.573 [0.553, 0.606] |
| Our proxies (ties counted half) | 0.535–0.554 [0.505, 0.595] | 0.560–0.593 |
| Pairs within 1 seed SD (62–67%) | 0.48–0.51 | 0.48–0.51 |
| Pairs beyond 2 seed SDs | 0.63–0.69 | 0.65–0.75 |
| Pairs beyond 2 seed SDs, bBPB | 0.65–0.72 | 0.75–0.79 |
| Pairs beyond 3 seed SDs | 0.71–0.77 | 0.74–0.84 |
| **218-model ladder, three 1B seeds, 4 configurations, 90M–600M proxies** | | |
| Change against one seed | +0.004 to +0.046 | +0.017 to +0.056 |
| Expected from seed noise | +0.016 to +0.024 | +0.016 to +0.024 |
| **36-model ladder, three seeds, 175M–600M proxies, 1B reference (single-axis)** | | |
| One seed at both ends | 0.66–0.72 | – |
| Three seeds at both ends | 0.73–0.82 | – |
| Change at 175M | +0.07 [0.03, 0.12] | – |
| Change at 350M | +0.02 [−0.07, 0.10] | – |
| Change at 600M | +0.11 [0.04, 0.19] | – |

**Changes.** New appendices on reference noise (ceiling, three-seed tests, DA against the reference gap) and on the cost of wrong decisions. In §5, the sentences from “Seed-to-seed noise” to “0.69 to 0.73” will state the accuracy ceiling (about 0.54–0.57, 0.52–0.69 over the seed-noise estimates), that reference noise accounts for at least 71% of the gap to 1, and the DA on pairs the reference separates by more than two seed standard deviations.

## W2. English-only control on the same ladder

<!-- The paper argues that surrogates previously studied in monolingual settings do not transfer well to the multilingual setting, but I did not see a clean English-only analysis on this same model ladder. Without that comparison, it is difficult to separate effects of multilinguality from other aspects of the setup, such as single seeds, limited variant pairs, or the relatively small reference model. An English-only control using the same setup would make this claim much more convincing. -->

R2 asks for an English-only control on the same ladder, to separate the effect of multilinguality on the surrogates from other aspects of our setup (single seeds, few configuration pairs, a small reference). We ran this control as a new experiment, and it sharpens our claim: the weakness of the surrogates is not detectably specific to non-English tasks. The paper already reports two English results on this ladder: on the monolingual English models, 17 of the 39 English accuracy tasks scale predictably with both model size and training (§4.3, App. D.4), and on HellaSwag, English predicts the 1.7B ranking of the other languages at only 0.45, against 0.78 among the four European languages of the 8-language mixture (App. E.5). Below, ρ is the Spearman correlation between the relative-std SNR and DA, over tasks (accuracy and bBPB pooled, except on DataDecide and the nine OLMES tasks, which use accuracy).

The control compares English and non-English tasks in three ways. First, on the same benchmarks, the surrogate is as predictive in English as in other languages. Over all 39 families the English ρ is lower, but this difference is not detectable when benchmark families are resampled, and the lower English value comes with benchmarks that exist only in English, such as BBH and ACP-Bench. Second, on the one decision both kinds of models share (deep against shallow), English-only models do not rank English tasks detectably better than multilingual models, with accuracy or with bBPB. Finally, the surrogate stays predictive within the English-only models, whose decisions change the English data, while for the multilingual models at 15 and 30 languages, whose decisions do not, it has no relation with DA on the same English tasks.

ρ is the Spearman correlation between SNR (relative std) and DA over tasks, and DA is measured on English tasks. The multilingual models of the last row are the 15- and 30-language configurations, whose decisions do not change the English data. 95% intervals in brackets.

| | English | Non-English | Difference |
|---|---|---|---|
| ρ, 14 families with both | 0.62 [0.38, 0.79] | 0.62 [0.54, 0.69] | −0.01 [−0.20, +0.16] |
| ρ, all 39 families | 0.42 | 0.58 | −0.16 [−0.30, +0.02] |
| | **English-only models** | **Multilingual models** | **Difference** |
| Accuracy DA, deep vs shallow | 0.49 | 0.47 | +0.02 [−0.10, +0.13] |
| bBPB DA, deep vs shallow | 0.54 | 0.49 | +0.04 [−0.02, +0.11] |
| ρ, 70 English task clusters | 0.32 [0.21, 0.42] | −0.03 to +0.03 | – |

<!-- Do we need the paragraph below? Does it add strength to our answer? Half of it. The DataDecide part (few configurations weaken rho even in English, and its range contains our 0.46) answers R2's "limited variant pairs" and "small reference" directly: keep it. The seed sentence is fine (one line, points to W1). The 3B and public-model sentences repeat R1/general, use the old per-proxy 3B numbers (-0.036 to +0.021, superseded by the matched-ratio result) and the public kappa is about decisions, not surrogates: they dilute the answer. Proposed replacement for everything after "...a range that contains our 0.46.": -->
<!-- "English and non-English tasks share the single-seed reference, whose noise explains most of the low accuracy agreement (W1), and a small reference does not remove the relation either, since DataDecide's 1B reference is smaller than ours. A larger reference does not change agreement on our ladder (general response)." -->
Among the other aspects R2 lists, the number of configurations matters most. With few configurations, the relation weakens even in English: on the nine OLMES tasks the English-only models give ρ = 0.46 [−0.13, 0.80], and to test whether six pairs can explain such a value, we used DataDecide (English, 25 recipes, 1B reference). Our own analysis, to be added to the paper, reproduces its strong SNR–DA relation (ρ = 0.89 [0.44, 0.96]), but with only 4 of its recipes, which give six pairs, the median ρ falls from 0.86 (all 25 recipes, on the checkpoints the subsets use) to 0.56, and 95% of the subsets lie between 0.21 and 0.79, a range that contains our 0.46. English and non-English tasks share the single-seed reference, whose noise explains most of the low accuracy agreement (W1). A small reference alone does not remove the relation either, since DataDecide's 1B reference is smaller than ours. Moving to a larger reference does not change agreement: replacing our 1.7B reference by 3B changes accuracy DA by −0.036 to +0.021 on identical decisions, every interval including 0, and public models agree only modestly up to 70B, although their between-lab decisions differ more than ours. The 4–8B public models of four families order pairs of families like the 27–70B models of the same families with accuracy DA 0.712, only +0.089 [0.035, 0.148] above what independent rankings would give (κ ≈ 0.24).

<!-- [OPTIONAL, pending compute decision: For the camera-ready we will re-run the public-model analysis on our full benchmark suite (with bBPB and late checkpoints of the 32–70B models, under 1,000 node-hours).] -->

**Changes.** We will add an appendix on the English control and one on scale. The introduction's “statistics computed from the proxy runs alone, used to predict ranking agreement in monolingual settings, do not transfer to our multilingual ladder” becomes “Statistics computed from the proxy runs alone predict ranking agreement moderately (ρ = 0.53–0.62 for the two strongest), with no detectable difference in the SNR correlation between English and non-English tasks of the same benchmarks. They weaken when a decision compares few configurations and, on English tasks, when it does not change English data.” “Cannot be transferred directly” becomes “need not transfer”.

## Limitations: LLM reformulation -> Same as R1 C1

<!-- The limitations section is honest and covers the key points: compute limits on scale, mostly single seeds, uneven benchmark coverage across languages, no contamination check, and possible errors from LLM-based reformulation. -->

R2 finds our Limitations section honest and complete, and lists among its points possible errors from the LLM reformulation. The paper shows in App. D.2 that the LLM reformulation adds no length cue (the correct option is the longest in 22.2% of the original items and 21.9% of the reformulated ones). Two new systematic checks over all languages now show that the reformulation preserves the meaning of almost all items.

**Meaning preserving verification.** We compare with Claude Sonnet, a model of a different family than the one that reformulated the items (Gemini), 30 random LLM-reformulated items per language with their original items, for all 59 Belebele and 43 INCLUDE languages. The LLM judge does not see the correct answer. It answers the reformulated question, checks for missing information, options that refer to other options, changed content and added cues. Then, it scores each original-reformulated pair: 0 (meaning or answer changed), 1 (minor change, same answer) or 2 (same meaning). On control items with known defects (e.g., passage removed, correct option replaced, question cut), it scores 0 or 1 on 300/306, and on unchanged items 2 on 102/102. It finds a meaning change in 1.3% [0.9, 1.8] of the reformulated items (Belebele 0.9%, INCLUDE 1.9%). It also finds that 1.7%, all in INCLUDE, are items whose original options refer to other options (“all of the above”), which no reformulation without answer letters can keep. Removing the flagged items changes DA on these benchmarks by −0.004 to +0.001.

**Difficulty ranking verification.** The LLM reformulation makes items easier overall, which is why more tasks clear chance. A reformulation that keeps the meaning of an item should still keep its difficulty relative to the other items. We compare each LLM-reformulated item with its programmatic cloze reformatting, which keeps the question and options verbatim and only drops the answer letters. For all the 90M–1.7B models, the ranking of items by difficulty agrees at a median 0.767 [0.748, 0.786] over the 57 Belebele languages above chance and 0.845 [0.818, 0.872] over 21 INCLUDE languages.

Neither check can prove that meaning is preserved, but both find defective reformulations rare, and removing them does not change DA. We will add an appendix with the judge's prompt, its annotations and the per-language tables.

## C1. Unfinished sentence

<!-- L381–382: “Full results are in Figure 7 and” is an unfinished sentence. -->

R2 points out that the sentence at L381–382 is unfinished. We thank the reviewer, as the sentence should indeed end after “Figure 7.”, and we will fix it in the camera-ready version.

# Reviewer 3: z9kP

## Scores

- Confidence: 3 = Pretty sure, but there's a chance I missed something. Although I have a good feel for this area in general, I did not carefully check the paper's details, e.g., the math or experimental design.
- Soundness: 2.5
- Excitement: 3 = Interesting: I might mention some points of this paper to others and/or attend its presentation in a conference if there's time.
- Overall Assessment: 2.5 = Borderline Findings

## Summary

This paper presents a comprehensive empirical investigation of whether decisions made using smaller proxy models and intermediate training checkpoints reliably transfer to larger-scale multilingual pretraining. The authors conduct an extensive evaluation involving 218 models across multiple parameter scales, training configurations, and up to 50 languages. The study makes a valuable contribution by distinguishing benchmark measurability from decision reliability and demonstrating that measurable performance differences and predictable scaling trends do not necessarily relay into reliable cross-scale model rankings.

## Strengths

- S1. The paper investigates an important and relatively underexplored problem in multilingual LLM development: whether decisions made using smaller proxy models and intermediate training checkpoints reliably transfer to larger-scale pretraining. The authors conduct an extensive empirical study involving 218 multilingual models across different parameter scales, training configurations, and up to 50 languages. The experimental evaluation is thorough, and the negative findings are valuable.

## Weaknesses

- W1. My primary concern is the generalizability of the findings to genuinely large-scale multilingual pretraining. Although the authors conduct an extensive set of experiments, the largest reference model is 1.7B parameters, with only a limited subset of configurations extended to 3B. It is therefore unclear whether the observed ranking instability would persist at substantially larger scales.

## Questions

- Q1. How confident are the authors that the observed decision-reliability patterns generalize beyond the 3B reference scale to contemporary large multilingual LLMs?
- Q2. Can the authors quantify the practical performance regret associated with making incorrect pretraining decisions using smaller proxy models?
- Q3. How sensitive are the findings to multilingual benchmark coverage, particularly for low-resource languages?

## Reproducibility

- Reproducibility: 3 = They could reproduce the results with some difficulty. The settings of parameters are underspecified or subjectively determined, and/or the training/evaluation data are not widely available.
- Datasets: 1 = No usable datasets submitted.
- Software: 1 = No usable software released.

# R3 Answer

## W1 and Q1. Do the findings hold beyond 3B?

<!-- W1. My primary concern is the generalizability of the findings to genuinely large-scale multilingual pretraining. Although the authors conduct an extensive set of experiments, the largest reference model is 1.7B parameters, with only a limited subset of configurations extended to 3B. It is therefore unclear whether the observed ranking instability would persist at substantially larger scales. -->

<!-- Q1. How confident are the authors that the observed decision-reliability patterns generalize beyond the 3B reference scale to contemporary large multilingual LLMs? -->

Same as R1 W2

## Q2. What does a wrong proxy decision cost?

<!-- Can the authors quantify the practical performance regret associated with making incorrect pretraining decisions using smaller proxy models? -->

Same as R1 W1

## Q3. Benchmark coverage and low-resource languages

<!-- Q3. How sensitive are the findings to multilingual benchmark coverage, particularly for low-resource languages? -->

R3 asks how sensitive our findings are to benchmark coverage, in particular for low-resource languages. For accuracy, we find no effect of language resources that holds beyond our benchmark families, so our findings are not driven by the best-covered languages. The project website linked in the paper (footnote 2, scaling-reliability.netlify.app, page “Benchmarks”) lists every multilingual benchmark implemented in lm-evaluation-harness or lighteval with the languages it covers, and Appendix C.2 lists the benchmarks we evaluate. As our Limitations section states, few benchmarks exist for many low- and mid-resource languages, which limits the statistical strength of our tests for the lowest-resource languages. To answer R3's question, we ran a new analysis that groups languages into tiers by the smallest language count (8, 15, 30 or 50) at which our main data build includes them, so the 50-language tier holds the lowest-resource languages. Here, DA is the mean over tasks.

Coverage drops sharply with resources, but agreement does not (table below). The lowest-tier languages have about a quarter of the accuracy tasks of the highest tier, and about a third as many above chance. Agreement, however, does not detectably drop with coverage: at 1B, on single-axis pairs (pairs of configurations that differ in one design choice), accuracy DA is level across the four tiers, and the gap between the highest and the lowest tier includes 0. Most lowest-tier languages are trained only by the four 50-language configurations, so most of their tasks have four single-axis pairs: two change the depth (deep against shallow, at temperature 1 and at temperature 3) and two change the sampling temperature (1 against 3, for the deep and for the shallow model). With four pairs per lowest-tier task, a gap smaller than about 0.3 could go undetected. With bBPB, the bits per byte of the gold answer, DA rises towards the lowest tier, but not detectably. This is consistent with our design: sampling at temperature 3 gives these languages more training data, and on their tasks the pairs that change the temperature differ in bBPB by a median 2.8 seed standard deviations at 1.7B, against 0.9–1.4 in the other tiers. On the two depth pairs alone, lowest-tier bBPB agrees with the reference as often as in the other tiers.

A task is read on the single-axis pairs whose two configurations train its language, so the number of pairs varies between tasks. DA at 1B, 95% intervals resampling configuration families and languages. The last two rows group the languages by our diversity-first data build (scheme B) instead.

| Tier (language count) | 8 (highest) | 15 | 30 | 50 (lowest) |
|---|---|---|---|---|
| Languages | 8 | 7 | 15 | 20 |
| Accuracy tasks | 40.8 | 22.7 | 15.7 | 10.9 |
| Benchmarks | 17.6 | 11.4 | 8.6 | 6.7 |
| Tasks above chance, 90M–1.7B | 15.6–22.6 | 8.6–14.3 | 6.7–11.4 | 4.6–7.2 |
| Pairs per task, median (range) | 51 (39–77) | 26 (26–36) | 14 (11–22) | 4 (4–8) |
| Accuracy DA | 0.52 [0.47, 0.59] | 0.52 [0.44, 0.61] | 0.51 [0.42, 0.61] | 0.55 [0.31, 0.71] |
| bBPB DA | 0.55 [0.51, 0.61] | 0.57 [0.49, 0.66] | 0.58 [0.49, 0.69] | 0.69 [0.42, 0.86] |
| Per-language BPB DA | 0.83 [0.67, 0.96] | 0.85 [0.66, 1.00] | 0.85 [0.66, 1.00] | 0.91 [0.36, 1.00] |
| Accuracy DA, scheme-B tiers | 0.53 [0.48, 0.60] | 0.52 [0.38, 0.63] | 0.52 [0.46, 0.59] | 0.53 [0.39, 0.65] |
| bBPB DA, scheme-B tiers | 0.55 [0.51, 0.62] | 0.60 [0.45, 0.77] | 0.57 [0.49, 0.64] | 0.67 [0.51, 0.84] |

The same holds across languages and benchmarks. Across 49 languages, accuracy DA does not detectably follow the number of benchmarks (Spearman 0.14 [−0.17, +0.44]), and English, the best-covered language, has lower DA than the non-English tasks of the same 14 benchmark families (−0.047 [−0.101, −0.014]). The result does not depend on how we form the tiers: grouping the languages by our diversity-first data build instead moves 23 of the 50 languages to another tier, and accuracy DA stays level (highest minus lowest +0.01 [−0.13, +0.15]). No single language or benchmark drives the overall result: leaving out English or any one benchmark family changes the overall DA by at most 0.018 [0.004, 0.036] (accuracy) and 0.019 [0.008, 0.032] (bBPB). Comparing tiers within the same benchmark, which removes differences in benchmark mix, gives the only hint of a tier effect. At 90M, highest-tier tasks agree with the reference more than lowest-tier tasks of the same benchmark (+0.175 on accuracy, single-axis pairs, 10 benchmark families). This gap is detectable when we resample tasks within our benchmark families, but not when we also resample the families and languages ([−0.175, +0.386]), and at 1B it is −0.06 (single-axis pairs) and −0.03 (all pairs).

For languages with few tasks above chance, a measure that needs no benchmark remains reliable: per-language BPB covers all 50 languages and agrees with the reference far better than benchmark scores in every tier, the lowest included. We will recommend it for these languages.

**Changes.** We will add an appendix on coverage with these analyses, and state in Limitations the smallest tier gap we could detect.

## Reproducibility, datasets and software

Same as R1 Reproducibility
