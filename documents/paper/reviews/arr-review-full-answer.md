# General Response (5,001)

We thank the reviewers for their careful reviews. All find it important and practical to ask whether small proxy models and early checkpoints can reliably guide multilingual pretraining decisions. All value the scale of the controlled study, 218 models from 90M to 3B in up to 50 languages (~200,000 GH200 GPUh). Moreover, R2 finds our results on answer formats, cloze reformulation and BPB-based scoring directly useful for small-scale ablations, and R3 values the distinction between benchmark measurability and decision reliability and our negative findings.

Below, a **configuration** is one pretraining setup of our ladder, which varies language count, language selection scheme, sampling temperature, depth, activation and optimizer. A **single-axis pair** is 2 configurations that differ in one design choice. **Decision accuracy (DA)** is the share of decisions (2 configurations compared on one task) on which a small proxy model and the reference prefer the same configuration. A **seed SD** is the standard deviation of the difference between 2 runs that differ only in seed. **Benchmark BPB (bBPB)** is the bits per byte of a benchmark's gold answer.

We answer the raised concerns with new analyses on our 218-model ladder and 2 additional sources: public models from 4 families up to 70B (~1,500 GPUh on evaluation), and a separate 36-model ladder that varies the English share with 3 seeds per configuration (~41,000 GPUh on pretraining and evaluation). All results are new and will be added to the camera-ready version to strengthen the work.

**Do the findings hold at larger scale? (R1 W2, R3 W1 and Q1).** New analyses of the 3B configurations and of public models up to 70B confirm the paper's findings beyond our main reference. Our references are also larger than DataDecide's 1B (Magnusson et al., 2025), and our proxies, up to 19× and 33× smaller, sit at the conservative end of the proxy-to-target ratios used in prior work (~5× to ~1000×). Scale makes benchmarks measurable: accuracy tasks above chance rise from 66% at 1.7B to 83% at 3B (App. E.6), and public models of 7B or more are above chance on 88–99% of the tasks. However, measurability doesn't imply reliable decisions. With the 3B reference, agreement doesn't detectably rise under any of the paper's 3 settings: scale agreement (final proxy against final reference), target agreement (intermediate proxy checkpoint against final reference) and within-model agreement (intermediate against final checkpoint of the same model). Public models, whose lab differences exceed our controlled interventions, also agree only modestly up to 70B (DA 0.712; Cohen's κ ≈ 0.24, where 0 is chance agreement). Our practical recommendations for small-scale ablations also hold at scale.

**What does a wrong decision cost? (R1 W1, R3 Q2).** R1 notes that DA counts a reversal between near-identical configurations and a large reversal alike, and R1 and R3 ask what a wrong decision costs in practice. A new analysis measures the performance and computational cost of every wrong decision. Deciding based on mean accuracy over the suite, a 175M–1B proxy loses 0.05–0.10 accuracy points per decision (7–14% of the attainable gain). Making decisions based on these proxies instead of 1.7B models saves 2,730–4,560 GH200 GPU hours per decision. We estimate that this exceeds the compute the final model (trained with the chosen configuration) needs to recover the lost accuracy up to ~12–16B parameters.

**Do the findings depend on our multilingual data mixture recipe? (R1 W2, R2 W2).** R1 notes that the English share is fixed at 50%, and R2 asks for an English-only control to distinguish the effect of multilinguality on DA surrogates. We fixed the share on purpose, as it affects quality more than our other choices, the “curse of multilinguality” (Conneau et al., 2020). In the separate ladder (30%, 60% and 90% English), small models rank this large-effect choice well above seed noise (DA 0.66–0.72). A new English-only control on our ladder finds that the signal-to-noise ratio (SNR; Heineman et al., 2025) predicts DA as well on English as on non-English tasks of the same benchmarks (Spearman ρ 0.62 in both). What weakens it, in English too, is the small number of configurations: our pipeline reproduces DataDecide's strong SNR–DA relation (ρ = 0.89), which falls to a median 0.56 with 4 of its 25 recipes.

<!-- **How reliable are the measurements behind the decisions? (R2 W1)** R2 notes that most configurations, including the 1.7B reference, use a single seed, and asks how much of the low ranking agreement we find comes from this noise. New analyses show that our proxies agree with this reference as well as its seed noise allows. Even a proxy that knew the true 1.7B ranking (averaged over seeds) would agree with the single-seed reference on only 0.54–0.57 of accuracy decisions, and our proxies are not detectably below this ceiling. When the reference separates two configurations by more than two seed standard deviations, accuracy DA rises to 0.65–0.75, and in our separate 36-model ladder, averaging three seeds raises DA by +0.07 and +0.11 at two of three proxy sizes. -->

<!-- **How reliable are the LLM reformulations? (R1 C1, R2 Limitations).** R1 and R2 ask whether our LLM reformulation of letter-format benchmarks preserves item meaning. A new LLM-based check of the reformulated benchmarks, over all 59 Belebele and 43 INCLUDE languages, finds a meaning change in only 1.3% [0.9, 1.8] of the reformulated items, and removing them changes DA by −0.004 to +0.001. On control items with known defects, it scores 0 or 1 on 300/306. -->

**Changes to the paper.** We will strengthen the motivation and practical claims of our work by using the additional page for the key new results and add appendices on the cost of wrong decisions, generalisation to larger scale and other recipes, and reliability of our findings, with all results and their confidence intervals. As planned, we will release all model checkpoints, the evaluation results, the reformulated benchmarks and the code to reproduce all findings. We will also add the new results to the project page linked in footnote 2, which already turns the findings into a guide for practitioners.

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

## R1 Answer (5,351)

We thank R1 for recognising our extensive evaluation of 218 controlled models (S1), the practical importance of the question (S2) and the breadth of our analyses (S3).

<!-- R1's main concerns are the practical cost of a wrong decision (W1) and whether our findings extend to larger models and other training configurations (W2). We answer both with new analyses from three sources. On our 218-model ladder, we measure the performance and computational cost of every wrong decision and the agreement as the reference grows to 3B. Beyond our ladder, we evaluate open-weight public models from four families up to 70B, and report also results on a separate 36-model ladder that varies the English share (30%, 60% and 90%). We also ran two new systematic checks of the LLM reformulation over all languages, one of them with an LLM judge (C1). The project website linked in the paper (footnote 2, scaling-reliability.netlify.app) already turns our findings into a guide for practitioners. These additions make the practical message of the paper more concrete, and we thank R1 for the suggestions that led to them. -->

### W1. Cost of unreliable decisions

<!-- W1. The paper measures decision reliability using pairwise ranking agreement between small and large models. However, this metric treats minor ranking differences and major performance reversals equally. Although the authors analyze near-tied models, they do not quantify how much performance is lost when selecting a configuration based on a small model. Consequently, the results do not clearly establish the practical cost of unreliable decisions. -->

R1 notes that DA counts small and large reversals alike (§5 examines near-tied configurations) and asks what a wrong decision costs. A new analysis measures its performance and computational cost, strengthening our paper's contributions.

<!--
When the proxy size and the 1.7B reference prefer different configurations, choosing based on the proxy size loses the performance gain of the better configuration at 1.7B. We report as performance cost the share of that attainable gain lost (0% when every decision matches the reference, 50% when decisions are random). This cost weights each wrong decision by how much the two configurations differ at 1.7B, so a reversal between near-identical configurations costs little and a large reversal costs much.

The computational cost converts lost accuracy points into compute. Between 1B and 1.7B, accuracy rises by 2.7–2.8 points. Each lost point costs the extra compute needed for the final model to gain it back. One 1.7B run costs 577 node-hours (nodes of four GH200 GPUs). Since a decision compares two configurations, deciding with two 90M–1B models instead of two 1.7B ones saves 2 × (577 − proxy cost) = 682–1,140 node-hours. This saving is fixed, but the compute needed to recover the lost points grows with the size of the final model, the one trained after the decision. Making a decision based on the small model pair is therefore worth using up to the final model size at which the compute needed to recover the lost points equals the compute saved. -->

We define the performance cost as the share of attainable 1.7B accuracy gain lost when choosing based on the proxy ranking (0% if all decisions match the reference, 50% if random), so a reversal between near-identical configurations costs little and a large one costs much.

The computational cost converts each lost accuracy point into the extra compute the final model needs to regain it. Making a decision with two 90M–1B models instead of two 1.7B ones (577 node-hours each) saves 682–1,140 node-hours. This saving is fixed, while the compute to recover the lost points grows with the final model, so proxies are worth up to the size where the two are equal.

Deciding on mean accuracy over the suite, a 175M–1B proxy loses only 0.05–0.10 accuracy points per decision (7–14% of the attainable gain) and saves compute for final models up to about 12–16B parameters. Deciding on a single task loses about 40% of the gain but only 0.72–0.76 points, because large reversals are rare: 88–93% of wrong decisions are between configurations the 1.7B run cannot separate from seed noise. Even then, the proxy is worth using for final models up to 3.4–4.2B.

**Changes.** A motivating sentence in the introduction, the costs beside DA in §5, and an appendix with all results and CIs.

## W2. Generalization

<!-- W2. Although the paper trains 218 models, most conclusions rely on models up to 1.7B parameters, with only limited experiments at 3B. All models follow a shared architecture and training recipe, including a fixed 50% English allocation in multilingual settings. It remains unclear whether the observed decision reliability patterns extend to substantially larger models or different multilingual pretraining strategies. -->

R1 asks whether our findings extend to larger models and other multilingual mixtures. As our Limitations section states, compute limited our controlled pretraining to 3B, after ~200,000 GH200 GPUh. We run new analyses on this ladder, 4-70B public models (~1,500 GPUh), and a separate 175M-1B 36-model ladder (~41,000 GPUh). All three support the paper's conclusions beyond our original setting.

**Literature.** Our 1.7B and 3B references are up to 19× and 33× larger than our proxies. DataDecide ranks data at 150M for a 1B target (~7×, Magnusson et al., 2025), DoReMi tunes an 8B model's mixture with a 280M proxy (~29×, Xie et al., 2023), RegMix a 1B model's with 1M proxies (~1000×, Liu et al., 2024), and the OLMo 2 ladder predicts 7B and 13B models from 190M–1.3B ones (~5× to ~70×, Bhagia et al., 2024). Our ratios are thus at the conservative end of prior work.

<!-- DataDecide, Magnusson et al. 2025, ICML: https://proceedings.mlr.press/v267/magnusson25a.html -->
<!-- DoReMi, Xie et al. 2023, NeurIPS (Advances in NeurIPS 36): https://papers.neurips.cc/paper_files/paper/2023/file/dcba6be91359358c2355cd920da3fcbd-Paper-Conference.pdf -->
<!-- RegMix, Liu et al. 2025, ICLR: https://proceedings.iclr.cc/paper_files/paper/2025/hash/5f67d864aae6115374fed7beddd119e0-Abstract-Conference.html -->
<!-- Model ladders, Bhagia et al. 2025, COLM: https://arxiv.org/abs/2412.04403 -->

**Model size.** The paper's main findings hold at 3B and in public models up to 70B: scale changes which benchmarks are above chance (66% of accuracy tasks at 1.7B, 83% at 3B, 88–99% for public models of 7B or more), not whether small-model decisions transfer. At the same proxy-to-reference size ratio, scale agreement against 3B and 1.7B does not detectably change. Although lab differences are easier to rank than our controlled one-axis interventions, public models also agree modestly: DA 0.712, only +0.089 [0.035, 0.148] above independent rankings (κ ≈ 0.24). The decision reliability limits we report are thus unlikely to be an artefact of small scale. Some benchmarks like HellaSwag stay reliable among larger public models.

**Training configurations.** Per design choice, single-task DA is 0.47–0.54, so the low agreement is not decision-specific. The one choice our ladder fixes is the English share (50%). In the separate ladder, 175M–600M proxies rank the share (30%, 60%, 90%) against the 1B reference with DA 0.66–0.72, +0.22 to +0.27 above seed-only pairs. It affects performance more than our other choices, the “curse of multilinguality” (Conneau et al., 2020; Chang et al., 2024), which is why we fixed it in the original ladder.

<!-- Conneau: https://aclanthology.org/2020.acl-main.747 -->
<!-- Chang: https://aclanthology.org/2024.emnlp-main.236 -->

**Changes.** An appendix on scale and recipe generalization (3B, public models, English share) with all results and CIs.

## W3. 3B configurations

<!-- W3. There is an inconsistency in the reported 3B configurations. Table 3 lists 3B models for schemes A and B at language counts of 8, 15, and 30, whereas Appendix E.6 lists scheme A at 8, 15, 30, and 50 and scheme B at 8 and 15. Please clarify which configurations were used in the 3B generalization experiments. -->

We thank R1, Appendix E.6 gives the correct 3B configurations, we will correct Table 3.

## C1. LLM reformulation

<!-- **The LLM-based benchmark reformulation is manually inspected in six languages. A more systematic check of whether reformulation preserves question meaning across languages would strengthen the evaluation.** -->

R1 asks for a systematic check that the reformulation preserves meaning. The paper shows that it adds no length cue (App. D.2), and we ran 2 new checks over all 59 Belebele and 43 INCLUDE languages.

Claude Sonnet compares 30 random Gemini-reformulated items per language with their originals, blind to the correct answer, and scores each pair: 0 (meaning or answer changed), 1 (minor change, same answer) or 2 (same meaning). It scores 0 or 1 on 300/306 control items with known defects. It finds a meaning change in only 1.3% [0.9, 1.8] of the reformulated items, and removing them changes DA by −0.004 to +0.001.

Items also keep their relative difficulty. Over our 90M–1.7B models, their difficulty ranking agrees with that of their cloze version (question and options verbatim) at a median 0.767 [0.748, 0.786] on Belebele and 0.845 [0.818, 0.872] on INCLUDE.

**Changes.** An appendix with the judge's prompt, annotations and per-language tables.

## Reproducibility

Appendices A–C give every hyperparameter, data build and the evaluation protocol, and the corpora and benchmarks are public. We will release all model checkpoints, the reformulated benchmarks, the data mixtures, the evaluation results and code.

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

# R2 Answers (5,191)

We thank R2 for finding the question important and practical (S1), our 218-model ladder a useful resource (S2) and our results on answer formats and BPB-based scoring directly relevant for small-scale ablations (S3).

## W1. Reference noise

<!-- I would suggest checking how much of the low agreement is actually due to noise in the reference model. Most configurations, including the 1.7B reference, use only one seed. Interestingly, the paper itself shows that when the reference separates two choices by more than two seed standard deviations, agreement improves quite substantially. -->

R2 suggests checking how much of the low agreement comes from noise in the single-seed 1.7B reference. Our Limitations section named this risk, and new analyses quantify it. Our proxies agree with the reference as well as its seed noise allows.

We estimate the 1.7B seed noise from our replicate seeds at 175M, 600M and 1B, pooled per benchmark family. From this noise and each pair's observed 1.7B gap, we estimate how often a single 1.7B seed orders the pair like the average over many seeds. This is the highest DA any proxy can reach against our reference: ~0.54 on single-axis pairs and 0.57 on all pairs. This ceiling is low because most realistic design choices change 1.7B accuracy by ~1 seed SD, so a single-seed reference resolves few of them, whatever the proxy. Our proxies reach it (difference intervals include 0), and under all 4 estimates of seed noise (family-pooled, per task, extrapolated to 1.7B, item-scaled), reference noise accounts for at least 71% of the gap between their accuracy DA and 1.

R2's observation also holds: DA rises steadily with the gap between the two configurations at 1.7B, with accuracy and bBPB, and reaches up to 0.84 on pairs separated by more than three seed SDs. When a design choice clearly matters at 1.7B, small proxies mostly rank it correctly.

We pretrain another model ladder and find that averaging seeds raises agreement. In our separate 36-model ladder (175M–600M proxies, 1B reference, 3 seeds per configuration), averaging 3 seeds for proxy and reference raises DA at 175M (+0.07 [0.03, 0.12]) and 600M (+0.11 [0.04, 0.19]), a practical way to make small-scale decisions more reliable.

**Changes.** Appendices on reference noise (ceiling, 3-seed tests, DA by reference gap) with all results and CIs. §5 will state the ceiling, the share of the gap it explains and the DA on pairs separated by more than 2 seed SDs.

## W2. Surrogate English-only control

<!-- The paper argues that surrogates previously studied in monolingual settings do not transfer well to the multilingual setting, but I did not see a clean English-only analysis on this same model ladder. Without that comparison, it is difficult to separate effects of multilinguality from other aspects of the setup, such as single seeds, limited variant pairs, or the relatively small reference model. An English-only control using the same setup would make this claim much more convincing. -->

R2 asks for an English-only control on the same ladder, to separate the effect of multilinguality on surrogates of DA (statistics computed from proxy runs alone, such as SNR; Heineman et al., 2025) from single seeds, few configuration pairs and a small reference. We ran it, and it sharpens our claim: the surrogates' weakness isn't detectably specific to non-English tasks. The paper already reports that 17 of 39 English tasks scale predictably for the monolingual models (§4.3, App. D.4). Below, ρ is the Spearman correlation over tasks between DA and SNR (spread of final scores across configurations over checkpoint noise), one of our 2 strongest surrogates.

The control compares English and non-English tasks in 3 ways. First, on benchmarks that exist in English and in other languages, SNR predicts DA as well on the English tasks as on the non-English ones (ρ = 0.62 for each, no detectable difference). Second, on the one decision that English-only and multilingual models share (deep against shallow), English-only models don't rank English tasks detectably better. Third, what matters is whether a decision changes the English training data. The English-only models compare different English corpora, and among them SNR still predicts DA on English tasks (ρ = 0.32 [0.21, 0.42]). The 15- and 30-language models keep the same English data and compare non-English languages, so English tasks have little to rank, and there SNR has no relation with DA on them.

What weakens the SNR–DA relation, in English too, is the small number of configurations. Our pipeline reproduces DataDecide's strong SNR–DA relation (English, 25 recipes, 1B reference: ρ = 0.89 [0.44, 0.96]), but keeping only 4 random recipes (6 pairs) lowers it to a median ρ of 0.56, with 95% of 2,000 subsets between 0.21 and 0.79. With so few configurations, even a strong relation is hard to measure. Our English-only models, on the 9 OLMES tasks we evaluate, give ρ = 0.46 [−0.13, 0.80], within the range DataDecide itself gives at this scale of comparison. The small reference also doesn't explain the weak relation, since DataDecide's 1B reference is smaller than ours.

<!-- [OPTIONAL, pending compute decision: For the camera-ready we will re-run the public-model analysis on our full benchmark suite (with bBPB and late checkpoints of the 32–70B models, under 1,000 node-hours).] -->

**Changes.** Make more concrete the introduction's sentence on surrogate transfer to our multilingual ladder. Appendices on the English control and on scale with all results and CIs.

<!-- The introduction's “statistics computed from the proxy runs alone ... do not transfer to our multilingual ladder” becomes “Statistics computed from the proxy runs alone predict ranking agreement moderately (ρ = 0.53–0.62 for the two strongest), with no detectable difference in the SNR correlation between English and non-English tasks of the same benchmarks. They weaken when a decision compares few configurations and, on English tasks, when it does not change English data.” -->

## L1. LLM reformulation

<!-- The limitations section is honest and covers the key points: compute limits on scale, mostly single seeds, uneven benchmark coverage across languages, no contamination check, and possible errors from LLM-based reformulation. -->

R2 finds our Limitations section honest and complete, including possible errors from the LLM reformulation. The paper shows that it adds no length cue (App. D.2), and a new check over all 59 Belebele and 43 INCLUDE languages shows that it preserves meaning. Blind to the answer, Claude Sonnet catches 300/306 control items with known defects and finds a meaning change in only 1.3% [0.9, 1.8] of Gemini's reformulations. Removing these changes DA by −0.004 to +0.001. We will add an appendix with the judge's prompt, annotations and per-language tables.

## C1. Unfinished sentence

<!-- L381–382: “Full results are in Figure 7 and” is an unfinished sentence. -->

We thank R2, the sentence at L381–382 should end after “Figure 7.”, and we will fix it.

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

# R3 Answer (5,005)

We thank R3 for highlighting the importance of the problem, the extensive study of 218 models in up to 50 languages, the thorough evaluation and the value of our negative findings (S1).

## W1 and Q1. Size generalization

<!-- W1. My primary concern is the generalizability of the findings to genuinely large-scale multilingual pretraining. Although the authors conduct an extensive set of experiments, the largest reference model is 1.7B parameters, with only a limited subset of configurations extended to 3B. It is therefore unclear whether the observed ranking instability would persist at substantially larger scales. -->

<!-- Q1. How confident are the authors that the observed decision-reliability patterns generalize beyond the 3B reference scale to contemporary large multilingual LLMs? -->

R3 asks whether our findings extend to larger models. As our Limitations section states, compute limited our controlled pretraining to 3B, after almost 200,000 GH200 GPUh. We run new analyses on this ladder and 4-70B public models (~1,500 GPUh), which support the paper's conclusions beyond our original setting.

**Literature.** Our 1.7B and 3B references are larger than DataDecide's 1B (Magnusson et al., 2025), and our proxies are up to 19× and 33× smaller than them. DataDecide ranks data at 150M for a 1B target (~7×), DoReMi tunes an 8B model's mixture with a 280M proxy (~29×, Xie et al., 2023), RegMix a 1B model's with 1M proxies (~1000×, Liu et al., 2024), and the OLMo 2 ladder predicts 7B and 13B models from 190M–1.3B ones (~5× to ~70×, Bhagia et al., 2024). Our ratios are thus at the conservative end of prior work.

<!-- DataDecide, Magnusson et al. 2025, ICML: https://proceedings.mlr.press/v267/magnusson25a.html -->
<!-- DoReMi, Xie et al. 2023, NeurIPS (Advances in NeurIPS 36): https://papers.neurips.cc/paper_files/paper/2023/file/dcba6be91359358c2355cd920da3fcbd-Paper-Conference.pdf -->
<!-- RegMix, Liu et al. 2025, ICLR: https://proceedings.iclr.cc/paper_files/paper/2025/hash/5f67d864aae6115374fed7beddd119e0-Abstract-Conference.html -->
<!-- Model ladders, Bhagia et al. 2025, COLM: https://arxiv.org/abs/2412.04403 -->

**Model size.** The paper's main findings hold at 3B and in public models up to 70B: scale changes which benchmarks are above chance (66% of accuracy tasks at 1.7B, 83% at 3B, 88–99% for public models of 7B or more), not whether small-model decisions transfer. At the same proxy-to-reference size ratio, scale agreement against 3B and 1.7B doesn't detectably change. Although lab differences are easier to rank than our controlled one-axis interventions, public models also agree modestly: DA 0.712, only +0.089 [0.035, 0.148] above independent rankings (κ ≈ 0.24). The decision reliability limits we report are thus unlikely to be an artefact of small scale. Some benchmarks like HellaSwag stay reliable among larger public models.

**Changes.** An appendix on scale generalization (3B, public models) with all results and their confidence intervals.

## Q2. Cost of wrong decisions

<!-- Can the authors quantify the practical performance regret associated with making incorrect pretraining decisions using smaller proxy models? -->

R3 asks for the practical performance regret associated with making incorrect pretraining decisions using smaller proxy models. We ran a new analysis of the performance and computational cost of wrong decisions, we will use it to strengthen the paper's motivation.

We define the performance cost as the share of attainable 1.7B accuracy gain lost when choosing based on the proxy ranking (0% if all decisions match the reference, 50% if random), so a reversal between near-identical configurations costs little and a large one costs much.

The computational cost converts each lost accuracy point into the extra compute the final model needs to regain it. Making a decision with two 90M–1B models instead of two 1.7B ones (577 node-hours each) saves 682–1,140 node-hours. This saving is fixed, while the compute to recover the lost points grows with the final model, so proxies are worth up to the size where the two are equal.

Deciding on mean accuracy over the suite, a 175M–1B proxy loses only 0.05–0.10 accuracy points per decision (7–14% of the attainable gain) and saves compute for final models up to about 12–16B parameters. Deciding on a single task loses about 40% of the gain but only 0.72–0.76 points, because large reversals are rare: 88–93% of wrong decisions are between configurations the 1.7B run can't separate from seed noise. Even then, the proxy is worth using for final models up to 3.4–4.2B.

**Changes.** A motivating sentence in the introduction, the costs beside DA in §5, and an appendix with all results and their confidence intervals.

## Q3. Sensitivity to low-resource languages

<!-- Q3. How sensitive are the findings to multilingual benchmark coverage, particularly for low-resource languages? -->

R3 asks how sensitive our findings are to benchmark coverage, especially for low-resource languages. We searched for every multilingual benchmark implemented in lm-evaluation-harness or lighteval, and the project website (footnote 2, page “Benchmarks”) lists them with the languages covered. As our Limitations section states, few exist for many low-resource languages. A new analysis groups languages into tiers by the smallest language count (8, 15, 30 or 50) whose mixture includes them. The lowest tier has about a quarter of the tasks of the highest, yet accuracy DA doesn't detectably differ across tiers (gap including 0). Across 49 languages, DA doesn't detectably follow the number of benchmarks (Spearman 0.14 [−0.17, +0.44]), and English, the best-covered language, has lower DA than non-English tasks of the same benchmarks (−0.047 [−0.101, −0.014]). Grouping the languages by our diversity-first mixtures instead (scheme B), accuracy DA stays level (+0.01 [−0.13, +0.15]), and per-language BPB, which needs no benchmark, agrees with the reference much better than benchmark scores in every tier.

**Changes.** An appendix on language coverage with all results and their confidence intervals in tables.

## Reproducibility

We will release the models and all checkpoints (Apache 2.0), the data mixtures, the reformulated benchmarks, the evaluation results and the code to build mixtures, pretrain, evaluate and analyze decision reliability.
