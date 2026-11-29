The rebuttal is not multi-turn, we will only answer once.  
Each of the responses is limited to 5000 characters.

# General Response (5026 chars)

We thank the reviewers for their careful reviews. All find it important and practical to ask whether small proxy models and early checkpoints can reliably guide multilingual pretraining decisions. All value the scale of the controlled study, 218 models from 90M to 3B in up to 50 languages (\~200,000 GH200 GPUh). Moreover, R2 finds our results on answer formats, cloze reformulation and BPB-based scoring directly useful for small-scale ablations, and R3 values the distinction between benchmark measurability and decision reliability and our negative findings.

Below, a **configuration** is one pretraining setup of our ladder, which varies language count, language selection scheme, sampling temperature, depth, activation and optimizer. A **single-axis pair** is two configurations that differ in one design choice. **Decision accuracy (DA)** is the share of decisions (two configurations compared on one task) on which a small proxy model and the reference prefer the same configuration. A **seed SD** is the standard deviation of the difference between two runs that differ only in seed. **Benchmark BPB (bBPB)** is the bits per byte of a benchmark's gold answer.

We address the raised concerns with new analyses on our 218-model ladder and two additional sources not included in the original paper: public models from 4 families up to 70B (\~1,500 GPUh on evaluation), and a separate 36-model ladder that varies the English share with 3 seeds per configuration (\~41,000 GPUh on pretraining and evaluation). All results are new and will be added to the camera-ready version to strengthen the work.

**Do the findings hold at larger scale? (R1 W2, R3 W1 and Q1).** New 3B and public-models analyses support our findings beyond the main reference. Our references are also larger than DataDecide's 1B (Magnusson et al., 2025), and our proxies, up to 19× and 33× smaller, sit at the conservative end of the proxy-to-target ratios used in prior work (\~5× to \~1000×). Scale makes benchmarks measurable: accuracy tasks above chance rise from 66% at 1.7B to 83% at 3B (App. E.6), and public models of 7B or more are above chance on 88–99% of the tasks. However, measurability doesn't imply reliable decisions. With the 3B reference, agreement doesn't detectably rise under any of the paper's three settings: scale agreement (final proxy vs. final reference), target agreement (intermediate proxy checkpoint vs. final reference) and within-model agreement (intermediate vs. final checkpoint of the same model). Among public models (4-8B vs. 27-70B from Gemma3, Olmo2, Olmo3 and Apertus), whose lab differences exceed our controlled interventions, DA is 0.712, only \+0.089 \[0.035, 0.148\] above the 0.62 that independent rankings give (Cohen's κ ≈ 0.24), and at a fixed size ratio it doesn't change with model size. Benchmarks selected as reliable without the 3B runs stay more reliable against 3B (+0.12 \[0.08, 0.16\] DA).

**What does a wrong decision cost? (R1 W1, R3 Q2).** R1 and R3 ask what a wrong decision costs in practice. A new analysis measures the performance and computational cost of every wrong decision. Deciding based on mean accuracy over the suite, a 175M–1B proxy loses 0.05–0.10 accuracy points per decision (7–14% of the attainable gain). Making decisions based on these proxies instead of 1.7B models saves 2,730–4,560 GH200 GPU hours per decision. We estimate that this exceeds the compute the final model (trained with the chosen configuration) needs to recover the lost accuracy up to \~12–16B parameters.

**Do the findings depend on our multilingual data mixture recipe? (R1 W2, R2 W2).** R1 notes that the English share is fixed at 50%, and R2 asks for an English-only control to distinguish the effect of multilinguality on DA surrogates. We fixed the share on purpose, as it affects quality more than our other choices, the “curse of multilinguality” (Conneau et al., 2020). In the separate ladder (30%, 60% and 90% English), small models rank this large-effect choice well above seed noise (DA 0.66–0.72). A new English-only control on our ladder finds that the signal-to-noise ratio (SNR; Heineman et al., 2025\) predicts DA as well on English as on non-English tasks of the same benchmarks (Spearman ρ 0.62 in both). What weakens the SNR-DA relation, in English too, is the small number of configurations. Our pipeline reproduces DataDecide's strong relation (ρ \= 0.89), which falls to a median ρ of 0.56 with 4 of its 25 recipes.

**Changes to the paper.** We will strengthen the motivation and practical claims of our work by using the additional page for the key new results and add appendices on the cost of wrong decisions, generalisation to larger scale and other recipes, and reliability of our findings, with all results and their confidence intervals. As planned, we will release all model checkpoints, the evaluation results, the reformulated benchmarks and the code to reproduce all findings. We will also add the new results to the project page (footnote 2), which already turns the findings into a guide for practitioners.

# Reviewer 1: Uas1

## Scores

- Confidence: 4 \= Quite sure. I tried to check the important points carefully. It's unlikely, though conceivable, that I missed something that should affect my ratings.
- Soundness: 3 \= Acceptable: This study provides sufficient support for its main claims. Some minor points may need extra support or details.
- Excitement: 3 \= Interesting: I might mention some points of this paper to others and/or attend its presentation in a conference if there's time.
- Overall Assessment: 3 \= Findings: I think this paper could be accepted to the Findings of the ACL.

## Summary

This paper investigates whether evaluations of small multilingual language models can reliably guide pretraining decisions at larger scales. The authors train 218 models ranging from 90M to 3B parameters, varying language mixtures, architectures, optimizers, and other design choices, and evaluate their performance across multilingual benchmarks. The findings show that evaluation reliability depends on model size, language exposure, answer format, and scoring method, while smaller models often fail to predict the relative performance of design choices at larger scales.

## Strengths

- S1. Extensive experimental evaluation. The paper trains 218 models across multiple scales, language mixtures, and pretraining configurations, providing substantial empirical evidence
- S2. Meaningful research problem. The paper investigates an important practical question: whether small-scale experiments can reliably guide multilingual LLM development
- S3. The paper examines benchmark measurability, scaling behavior, decision agreement, and scoring strategies, providing insights into the limitations of small-scale evaluations

## Weaknesses

- W1. The paper measures decision reliability using pairwise ranking agreement between small and large models. However, this metric treats minor ranking differences and major performance reversals equally. Although the authors analyze near-tied models, they do not quantify how much performance is lost when selecting a configuration based on a small model. Consequently, the results do not clearly establish the practical cost of unreliable decisions.
- W2. Although the paper trains 218 models, most conclusions rely on models up to 1.7B parameters, with only limited experiments at 3B. All models follow a shared architecture and training recipe, including a fixed 50% English allocation in multilingual settings. It remains unclear whether the observed decision reliability patterns extend to substantially larger models or different multilingual pretraining strategies.
- W3. There is an inconsistency in the reported 3B configurations. Table 3 lists 3B models for schemes A and B at language counts of 8, 15, and 30, whereas Appendix E.6 lists scheme A at 8, 15, 30, and 50 and scheme B at 8 and 15\. Please clarify which configurations were used in the 3B generalization experiments.

## Comments and Questions

- C1. The LLM-based benchmark reformulation is manually inspected in six languages. A more systematic check of whether reformulation preserves question meaning across languages would strengthen the evaluation.

## Reproducibility, Datasets and Software

- Reproducibility: 2 \= They would be hard pressed to reproduce the results: The contribution depends on data that are simply not available outside the author's institution or consortium and/or not enough details are provided.
- Datasets: 1 \= No usable datasets submitted.
- Software: 2 \= Documentary: The new software will be useful to study or replicate the reported research, although for other purposes it may have limited interest or limited usability. (Still a positive rating)

## R1 Answer (5176 chars)

We thank the reviewer for recognising our extensive evaluation of 218 controlled models (S1), the practical importance of the question (S2) and the breadth of our analyses (S3).

### W1. Cost of unreliable decisions

The reviewer notes that DA treats small and large reversals equally (§5 examines near-tied configurations) and asks what a wrong decision costs in practice. We address this through a new analysis of the performance and computational cost of proxy-based decisions.

We define the performance cost as the share of attainable accuracy gain at 1.7B lost when making a decision based on the proxy ranking. We then estimate the computational cost as the additional compute needed to recover this loss at the final model scale. Making a decision using two 90M–1B models instead of two 1.7B ones (2,308 GPUh each) saves 2,730–4,560 GPUh. Proxy-based decisions are cheaper up to the final size at which recovering the lost accuracy offsets these savings.

When decisions are based on mean suite accuracy, 175M–1B proxies lose only 0.05–0.10 accuracy points per decision (7–14% of the attainable gain) with estimated compute savings extending to final model sizes of 12–16B. When decisions are based on individua tasks, proxies lose \~40% of the attainable gain but only 0.72–0.76 acc points, because large reversals are rare and 88–93% of wrong decisions are near-ties. Even in this setting, proxy-based decisions are estimated to remain computationally beneficial up to 3.4–4.2B.

**Changes.** A motivating sentence in the introduction, the costs beside DA in §5, and an appendix with all results and CIs.

## W2. Generalization

R1 asks whether our findings extend to larger models and other multilingual mixtures. As our Limitations section states, compute limited our controlled 218-model ladder to 3B, after \~200,000 GH200 GPUh. For this rebuttal, we pretrain and evaluate a 175M-1B 36-model ladder (\~41,000 GPUh), evaluate 4-70B public models (\~1,500 GPUh), and run new analyses on the original ladder. All support the paper's conclusions beyond our original setting.

**Literature.** Our 1.7B and 3B references are up to 19× and 33× larger than our proxies. DataDecide ranks data at 150M for a 1B target (\~7×, Magnusson et al., 2025), DoReMi tunes an 8B model's mixture with a 280M proxy (\~29×, Xie et al., 2023), RegMix a 1B model's with 1M proxies (\~1000×, Liu et al., 2024), and the OLMo 2 ladder predicts the performance of 7B and 13B models from 190M–1.3B ones (\~5× to \~70×, Bhagia et al., 2024). Our proxy-to-reference size ratios are therefore within the range studied in prior work.

**Model size.** Our findings are consistent across scales that increasing model size improves measurability (66% of tasks at 1.7B, 83% at 3B, 88–99% for public models), but we observe no detectable change in scale agreement between the 1.7B and 3B references at the same proxy-to-reference size ratio. Although lab differences should be easier to rank than our controlled one-axis interventions, public models agree modestly: DA 0.712, only \+0.089 \[0.035, 0.148\] above the 0.62 that independent ranking gives (κ ≈ 0.24). The decision reliability limits we report are thus unlikely to be an artefact of small scale. Moreover, benchmarks identified as reliable without the 3B runs remain more reliable at 3B (+0.12 \[0.08, 0.16\] DA).

**Training configurations.** In the separate ladder, 175M–600M proxies rank English share (30%, 60%, 90%) against the 1B reference with DA 0.66–0.72, \+0.22 to \+0.27 above seed-only pairs. It affects performance more than our other choices (the “curse of multilinguality”, Conneau et al., 2020; Chang et al., 2024), which is why we decided to keep it fixed it to 50% when designing the original ladder.

**Changes.** An appendix on scale and recipe generalization (3B, public models, English share) with all results and CIs.

## W3. 3B configurations

We thank R1, Appendix E.6 gives the correct 3B configurations, we will correct Table 3\.

## C1. LLM reformulation

R1 asks for a systematic check that the reformulation preserves meaning. The paper shows that it adds no length cue (App. D.2), and we ran two new checks over all 59 Belebele and 43 INCLUDE languages.

Claude Sonnet 5.5 compares 30 random Gemini-reformulated items per language with their originals. Blind to the correct answer, it scores each pair 0 (meaning or answer changed), 1 (minor change, same answer) or 2 (same meaning). It catches 300/306 control items with known defects, scores all 102 unchanged controls as same meaning, and finds a meaning change in only 1.3% \[0.9, 1.8\] of reformulated items. Removing these changes DA by −0.004 to \+0.001.

Items also keep their relative difficulty. Over our 90M–1.7B models, their difficulty ranking agrees with that of their cloze version at a median 0.767 \[0.748, 0.786\] on Belebele and 0.845 \[0.818, 0.872\] on INCLUDE.

**Changes.** An appendix with the judge's prompt, annotations and per-language tables.

## Reproducibility

Appendices A–C give every hyperparameter, data build and the evaluation protocol, and the corpora and benchmarks are public. We will release all model checkpoints, the reformulated benchmarks, the data mixtures, the evaluation results and code.

# Reviewer 2: LHi5

- Confidence: 4 \= Quite sure
- Soundness: 4 \= Strong
- Excitement: 3.5
- Overall Assessment: 3 \= Findings

## Summary

This paper studies whether small proxy models can reliably inform pretraining decisions for multilingual LLMs. The authors train 218 models across different scales and pretraining configurations and evaluate how well decisions made using smaller models agree with those from a 1.7B reference model. The results show that many benchmarks are not measurable at small scales, and even when they are, agreement with the larger model is often weak. BPB-based scoring improves agreement, but the proposed surrogate metrics are still not reliable enough to consistently predict when proxy-model decisions will transfer.

## Strengths

- S1. The research question itself is important and very practical. Small proxy models are commonly used to make pretraining decisions, but it isn't obvious that these decisions will hold at larger scales. This becomes even more challenging in the multilingual setting, where languages can behave quite differently.
- S2. The paper trains a controlled set of 218 multilingual models, requiring roughly 199K GPU hours. If the models, checkpoints, and evaluation results are released as planned, this could be a useful resource for future work on multilingual scaling, data mixtures, and evaluation.
- S3. Several results are directly relevant when designing small-scale ablations. In particular, the paper shows that letter-based multiple-choice benchmarks such as Belebele, Global-MMLU, and INCLUDE are often not informative at small scales. Reformulating them as cloze tasks substantially improves measurability, while BPB-based scoring tends to produce more stable rankings than accuracy.

## Weaknesses

- W1. I would suggest checking how much of the low agreement is actually due to noise in the reference model. Most configurations, including the 1.7B reference, use only one seed. Interestingly, the paper itself shows that when the reference separates two choices by more than two seed standard deviations, agreement improves quite substantially.
- W2. The paper argues that surrogates previously studied in monolingual settings do not transfer well to the multilingual setting, but I did not see a clean English-only analysis on this same model ladder. Without that comparison, it's difficult to separate effects of multilinguality from other aspects of the setup, such as single seeds, limited variant pairs, or the relatively small reference model. An English-only control using the same setup would make this claim much more convincing.

## Reproducibility

- Reproducibility: 4
- Datasets: 4
- Software: 4

# R2 Answers (5214 chars)

We thank R2 for finding the question important and practical (S1), our 218-model ladder a useful resource (S2) and our results on answer formats and BPB-based scoring directly relevant for small-scale ablations (S3).

## W1. Reference noise

R2 suggests checking how much of the low agreement comes from noise in the single-seed 1.7B reference. Our Limitations section named this risk, and new analyses quantify it. Our proxies agree with the reference as well as its seed noise allows.

We estimate the 1.7B seed noise from our replicate seeds at 175M, 600M and 1B, pooled per benchmark family. From this noise and each pair's observed 1.7B gap, we estimate how often a single 1.7B seed orders the pair like the average over many seeds. Under independent seed noise, this gives an estimated DA ceiling of \~0.54 on single-axis pairs and 0.57 on all pairs. This ceiling is low because most realistic design choices change 1.7B accuracy by \~1 seed SD, so a single-seed reference resolves few of them, whatever the proxy. Our proxies reach it (difference intervals include 0), and under all 4 estimates of seed noise (family-pooled, per task, extrapolated to 1.7B, item-scaled), reference noise accounts for at least 71% of the gap between their accuracy DA and 1\.

As R2 notes, the paper reports higher agreement on pairs the reference separates by more than 2 seed SDs. Finer bins show that DA rises steadily with this gap: it’s at chance (0.48–0.51) below 1 seed SD and reaches 0.71–0.84 above 3 seed SDs. When a design choice clearly matters at 1.7B, small proxies mostly rank it correctly.

We pretrain a new separate 36-model ladder: 175M–600M proxies, 1B reference, 3 seeds per configuration. Averaging 3 seeds for proxy and reference raises DA at 175M (+0.07 \[0.03, 0.12\]) and 600M (+0.11 \[0.04, 0.19\]), though not detectably at 350M (+0.02 \[−0.07, \+0.10\]). It can make small-scale decisions more reliable.

**Changes.** Appendices on reference noise (ceiling, 3-seed tests, DA by reference gap) with all results and CIs. §5 will state the ceiling, the share of the gap it explains and the DA on pairs separated by more than 2 seed SDs.

## W2. Surrogate English-only control

The reviewer asks for an English-only control to separate the effect of multilinguality on surrogates of DA (statistics computed from proxy runs alone) from single seeds, few configuration pairs and a small reference. We conduct this additional analysis and find that weaker SNR–DA correlations are not detectably specific to non-English tasks and can partly be explained by the limited number of configurations per decision. Throughout this analysis, ρ denotes the Spearman correlation over tasks between DA and SNR (spread of final scores across configurations over checkpoint noise; Heineman et al., 2025).

We compare English and non-English settings in two ways. First, on benchmarks available in both English and other languages, SNR predicts DA as well on the English tasks as on the non-English ones (ρ \= 0.62 for each, no detectable difference). Second, for the interventions that both English-only and multilingual models share (deep against shallow), English-only models don't rank English tasks detectably better.

The limited number of configurations weakens the SNR–DA relation, including in English. Our pipeline reproduces DataDecide's strong SNR–DA relation (English, 25 recipes, 1B reference: ρ \= 0.89 \[0.44, 0.96\]), but keeping only 4 random recipes (6 pairs) lowers it to a median ρ of 0.56, with 95% of 2,000 subsets between 0.21 and 0.79. With so few configurations, even a strong relation is hard to measure. Our English-only models, on the 9 OLMES tasks we evaluate, give ρ \= 0.46 \[−0.13, 0.80\], within the range DataDecide gives with 4 recipes. The reference model size alone cannot explain the weaker correlations, since DataDecide uses a smaller reference (1B).

**Changes.** We will revise the introduction: surrogates predict DA moderately, with no detectable English/non-English difference, and weaken with few configurations. Appendices on the English control and on scale with all results and CIs.

## L1. LLM reformulation

R2 finds our Limitations section honest and complete, including possible errors from the LLM reformulation. The paper shows that it adds no length cue (App. D.2), and a new check over all 59 Belebele and 43 INCLUDE languages finds meaning changes rare. Claude Sonnet 5.5 catches 300/306 control items with known defects, scores all 102 unchanged controls as same meaning, and finds a meaning change in only 1.3% \[0.9, 1.8\] of the Gemini-reformulations. Removing them changes DA by −0.004 to \+0.001. We will add an appendix with the judge's prompt, annotations and per-language tables.

## C1. Unfinished sentence

We thank R2, the sentence at L381–382 should end after “Figure 7.”, and we will fix it.

# Reviewer 3: z9kP

## Scores

- Confidence: 3 \= Pretty sure, but there's a chance I missed something. Although I have a good feel for this area in general, I did not carefully check the paper's details, e.g., the math or experimental design.
- Soundness: 2.5
- Excitement: 3 \= Interesting: I might mention some points of this paper to others and/or attend its presentation in a conference if there's time.
- Overall Assessment: 2.5 \= Borderline Findings

## Summary

This paper presents a comprehensive empirical investigation of whether decisions made using smaller proxy models and intermediate training checkpoints reliably transfer to larger-scale multilingual pretraining. The authors conduct an extensive evaluation involving 218 models across multiple parameter scales, training configurations, and up to 50 languages. The study makes a valuable contribution by distinguishing benchmark measurability from decision reliability and demonstrating that measurable performance differences and predictable scaling trends do not necessarily relay into reliable cross-scale model rankings.

## Strengths

- S1. The paper investigates an important and relatively underexplored problem in multilingual LLM development: whether decisions made using smaller proxy models and intermediate training checkpoints reliably transfer to larger-scale pretraining. The authors conduct an extensive empirical study involving 218 multilingual models across different parameter scales, training configurations, and up to 50 languages. The experimental evaluation is thorough, and the negative findings are valuable.

## Weaknesses

- W1. My primary concern is the generalizability of the findings to genuinely large-scale multilingual pretraining. Although the authors conduct an extensive set of experiments, the largest reference model is 1.7B parameters, with only a limited subset of configurations extended to 3B. it's therefore unclear whether the observed ranking instability would persist at substantially larger scales.

## Questions

- Q1. How confident are the authors that the observed decision-reliability patterns generalize beyond the 3B reference scale to contemporary large multilingual LLMs?
- Q2. Can the authors quantify the practical performance regret associated with making incorrect pretraining decisions using smaller proxy models?
- Q3. How sensitive are the findings to multilingual benchmark coverage, particularly for low-resource languages?

## Reproducibility

- Reproducibility: 3 \= They could reproduce the results with some difficulty. The settings of parameters are underspecified or subjectively determined, and/or the training/evaluation data are not widely available.
- Datasets: 1 \= No usable datasets submitted.
- Software: 1 \= No usable software released.

# R3 Answer (5398 chars)

We thank R3 for highlighting the importance of the problem, the extensive study of 218 models in up to 50 languages, the thorough evaluation and the value of our negative findings (S1).

## W1 and Q1. Size generalization

R3 asks how confident we are about our findings extending to larger models. As our Limitations section states, compute limited our controlled pretraining to 3B, after \~200,000 GH200 GPUh. We run new analyses on this ladder and 4-70B public models (\~1,500 GPUh). We are confident at 3B, where our evidence is controlled, and moderately confident beyond, because public models differ by lab, not by one controlled choice. Both sets support the main finding: scale makes benchmarks measurable but doesn't make small-model decisions transfer better.

**Literature.** Our 1.7B and 3B references are larger than DataDecide's 1B (Magnusson et al., 2025), and our proxies are up to 19× and 33× smaller than them. DataDecide ranks data at 150M for a 1B target (\~7×), DoReMi tunes an 8B model's mixture with a 280M proxy (\~29×, Xie et al., 2023), RegMix a 1B model's with 1M proxies (\~1000×, Liu et al., 2024), and the OLMo 2 ladder predicts 7B and 13B models from 190M–1.3B ones (\~5× to \~70×, Bhagia et al., 2024). Our ratios are thus at the conservative end of prior work.

**Model size.** Scale changes which benchmarks are above chance (66% of accuracy tasks at 1.7B, 83% at 3B, 88–99% for public models of 7B or more), not whether small-model decisions transfer. At the same proxy-to-reference size ratio, scale agreement against 3B and 1.7B doesn't change detectably. Although lab differences should be easier to rank than our controlled one-axis interventions, public models (4–8B vs. 27–70B members of 4 families) agree only modestly: DA 0.712, just \+0.089 \[0.035, 0.148\] above the 0.62 that independent rankings give (κ ≈ 0.24). At a fixed size ratio, their agreement doesn't change with model size, and it falls as the size gap grows. The decision reliability limits we report are thus unlikely to be an artefact of small scale.

**Changes.** An appendix on scale generalization (3B, public models) with all results and their confidence intervals.

## Q2. Cost of wrong decisions

R3 asks what wrong proxy decisions cost. We ran a new analysis of the performance and computational cost of wrong decisions, and we will use it to strengthen the paper's motivation.

We define the performance cost as the share of attainable 1.7B accuracy gain lost when choosing based on the proxy ranking, so a reversal between near-tie configurations costs little and a large reversal much. The computational cost converts each lost accuracy point into the extra compute the final model needs to regain it. Making a decision with two 90M–1B models instead of two 1.7B ones saves 2,730-4,560 GPUh. Proxy-based decisions are cheaper up to the final-model size where recovering the lost points costs as much as this saving.

Deciding on mean accuracy over the suite, a 175M–1B proxy loses only 0.05–0.10 accuracy points per decision (7–14% of the attainable gain) and saves compute for final models up to \~12–16B parameters. Deciding on a single task loses \~40% of the gain but only 0.72–0.76 points, because large reversals are rare: 88–93% of wrong decisions are between configurations the 1.7B run can't separate from seed noise. Even then, the proxy is worth using for final models up to 3.4–4.2B.

**Changes.** A motivating sentence in the introduction, the costs beside DA in §5, and an appendix with all results and their confidence intervals.

## Q3. Sensitivity to low-resource languages

The reviewer asks how sensitive our findings are to benchmark coverage, especially for low-resource languages. We searched for every multilingual benchmark implemented in lm-evaluation-harness or lighteval, and the project website (footnote 2, page “Benchmarks”) lists them. As discussed in our Limitations section, few exist for many low-resource languages. We assess whether this scarcity affects our findings through three additional analyses for this rebuttal. First, we group languages into tiers by the smallest language count (8, 15, 30 or 50\) whose mixture includes them. Since that mixture adds languages by resource level, the 50 tier holds the lowest-resource languages. It has a quarter of the tasks of the 8 tier, but DA doesn't change detectably across tiers. Second, across 49 languages, a language’s DA doesn't detectably follow the number of benchmarks. Third, English, the best-covered language, has lower DA than the non-English tasks of the same benchmarks (−0.047 \[−0.101, −0.014\]). Our findings therefore appear robust to differences in benchmark coverage, with consistent results across both mixture schemes. For languages with few benchmarks, we recommend per-language BPB, which shows higher agreement with the reference than benchmark scores.

**Changes.** An appendix on language coverage with all results and their confidence intervals in tables.

## Reproducibility

We will release the models and all checkpoints (Apache 2.0), the data mixtures, the reformulated benchmarks, the evaluation results and the code to build mixtures, pretrain, evaluate and analyze decision reliability.
