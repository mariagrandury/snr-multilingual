Deadline Monday 23:59 AoE.  
The rebuttal is not multi-turn, we will only answer once.  
Each of the responses is limited to 5000 characters.

# General Response (4970 chars)

We thank the reviewers for recognizing the practical importance of using small proxy models and early checkpoints to reliably guide multilingual pretraining decisions. All value the scale of the controlled study, 218 models from 90M to 3B in up to 50 languages (\~200,000 GH200 GPUh). R2 finds our results on answer formats, cloze reformulation and BPB-based scoring directly useful for small-scale ablations, and R3 values the distinction between benchmark measurability and decision reliability and our negative findings.

Below, a **configuration** is one pretraining setup of our ladder, which varies language count, language selection scheme, sampling temperature, depth, activation and optimizer. A **single-axis pair** is two configurations that differ in one design choice. **Decision accuracy (DA)** is the share of decisions (two configurations compared on one task) on which a small proxy model and the reference prefer the same configuration. A **seed SD** is the standard deviation of the difference between two runs that differ only in seed. **Benchmark BPB (bBPB)** is the bits per byte of a benchmark's gold answer.

**Do the findings hold at larger scale? (R1 W2, R3 W1 and Q1).** New 3B and public-models analyses support our findings beyond the main reference. Our references are also larger than DataDecide's 1B (Magnusson et al., 2025), and our proxies, up to 19× and 33× smaller, sit at the conservative end of the proxy-to-target ratios used in prior work (\~5× to \~1000×). Scale makes benchmarks measurable: accuracy tasks above chance rise from 66% at 1.7B to 83% at 3B (App. E.6), and public models of 7B or more are above chance on 88–99% of the tasks. However, measurability doesn't imply reliable decisions. With the 3B reference, agreement doesn't detectably rise under any of the paper's three settings: scale agreement (final proxy vs. final reference), target agreement (intermediate proxy checkpoint vs. final reference) and within-model agreement (intermediate vs. final checkpoint of the same model). Among public models (4-8B vs. 27-70B from Gemma3, Olmo2, Olmo3 and Apertus), whose lab differences exceed our controlled interventions, DA is 0.712, only \+0.089 \[0.035, 0.148\] above the 0.62 that independent rankings give (Cohen's κ ≈ 0.24), and at a fixed size ratio it doesn't change with model size. Benchmarks selected as reliable without the 3B runs stay more reliable against 3B (+0.12 \[0.08, 0.16\] DA).

**What does a wrong decision cost? (R1 W1, R3 Q2).** R1 and R3 ask what a wrong decision costs in practice. A new analysis measures the performance and computational cost of every wrong decision. Deciding based on mean accuracy over the suite, a 175M–1B proxy loses 0.05–0.10 accuracy points per decision (7–14% of the attainable gain). Deciding based on these proxies instead of 1.7B models saves 2,730–4,560 GH200 GPU hours per decision. We estimate that this exceeds the compute the final model (trained with the chosen configuration) needs to recover the lost accuracy up to \~12–16B parameters.

**Do the findings depend on our multilingual data mixture recipe? (R1 W2, R2 W2).** R1 notes that the English share is fixed at 50%, and R2 asks for an English-only control to distinguish the effect of multilinguality on DA surrogates. We fixed the share on purpose, as it affects quality more than our other choices, the “curse of multilinguality” (Conneau et al., 2020). In the separate ladder (30%, 60% and 90% English), small models rank this large-effect choice well above seed noise (DA 0.66–0.72). A new English-only control on our ladder finds that the signal-to-noise ratio (SNR; Heineman et al., 2025\) predicts DA as well on English as on non-English tasks of the same benchmarks (Spearman ρ 0.62 in both). What weakens the SNR-DA relation, in English too, is the small number of configurations. Our pipeline reproduces DataDecide's strong relation (ρ \= 0.89), which falls to a median ρ of 0.56 with 4 of its 25 recipes.

**Changes to the paper.**

- We will strengthen the motivation and practical claims of our work by using the additional page for the key new results  
- Add appendices on the cost of wrong decisions, generalisation to larger scale and other recipes, and reliability of our findings, with all new results.

**Reproducibility.** Appendices A–C give every hyperparameter, data build and the evaluation protocol, and the corpora and benchmarks are public. As planned, we will release all model checkpoints, the evaluation results, the reformulated benchmarks and the code to reproduce all findings. We will also add the new results to the project page (footnote 2), which already turns the findings into a guide for practitioners.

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

# R1 Answer (5173 chars)

We thank the reviewer for recognising our extensive evaluation of 218 controlled models (S1), the practical importance of the question (S2) and the breadth of our analyses (S3). 

## W1. Cost of unreliable decisions \-\> just citations

The reviewer notes that DA treats small and large reversals equally (§5 examines near-tied configurations) and asks what a wrong decision costs in practice. 

TODO: paragraph with literature on accuracy loss due to data mixture decisions. “Performance gaps at scale might be due to x,y,z”

## W2. Generalization

R1 asks whether our findings extend to larger models and other multilingual mixtures. As our Limitations section states, compute limited our controlled 218-model ladder to 3B, after \~200,000 GH200 GPUh. 

**Literature.** Our 1.7B and 3B references are up to 19× and 33× larger than our proxies. Prior work demonstrates the validity of these ranges: DataDecide ranks data at 150M for a 1B target (\~7×, Magnusson et al., 2025), RegMix predicts a 1B model's performance with 1M proxies (\~1000×, Liu et al., 2024). Our proxy-to-reference size ratios are therefore within the range studied in prior work.

**Model size.** Considering the references above, we designed the controlled scaling experiments on purpose at these sizes: we train until 1.7B and extend 6 configurations to 3B as validation. Our findings separate measurability, scores above chance, from scale agreement, ranking... First, we find that increasing model size improves measurability: 66% of tasks at 1.7B, 83% at 3B, 88–99% for X 7-70B public models newly evaluated. However, we observe no detectable change in scale agreement between the 1.7B and 3B references at the same proxy-to-reference size ratio (value). Benchmarks identified as reliable without the 3B runs remain more reliable at 3B (with \+0.12 \[0.08, 0.16\] difference between DA3B-1.7B). 

**Training configurations.** In the separate ladder, 175M–600M proxies rank English share (30%, 60%, 90%) against the 1B reference with DA 0.66–0.72. It affects performance more than our other choices (the “curse of multilinguality”, Conneau et al., 2020; Chang et al., 2024), which is why we decided to keep it fixed to 50% when designing the original ladder.   
TODO: introduce only point the separate ladder if running the analysis on it give use the same DA trends, same reliable benchmarks, same conclusions. Otherwise simply explain why we fixed it to 50%.

## C1. LLM reformulation

R1 asks for a systematic check that the reformulation preserves meaning. We ran two new checks over all 59 Belebele and 43 INCLUDE languages.

First, we have Claude Sonnet 5.5 compare 30 random Gemini-reformulated items per language with their originals. Blind to the correct answer, it scores each pair 0 (meaning or answer changed), 1 (minor change, same answer) or 2 (same meaning). It catches 300/306 control items with known defects (passage removed, correct option replaced, question cut), scores all 102 unchanged controls as same meaning, and finds a meaning change in only 1.3% \[0.9, 1.8\] of reformulated items. Removing these changes DA by −0.004 to \+0.001.

Items also keep their relative difficulty. Over our 90M–1.7B models, their accuracy ranking agrees with that of their cloze version at a median 0.767 \[0.748, 0.786\] on Belebele and 0.845 \[0.818, 0.872\] on INCLUDE.  
TODO: Explain more clearly what i mean with the ranking, seems different but it’s just acc ranking, DA.

## Changes

TODO: Update all changes sections to have bullet points and not prose

- Add a motivating sentence in the introduction, the costs beside DA in §5.  
-  Appendices on scale and recipe generalization, practical costs, and LLM reformulation (judge's prompt, annotations and per-language tables) with all new results and CIs.   
- W3. Correct the 3B configurations in Table 3 to match Appendix E.6.

# 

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

# R2 Answers (4840 chars)

We thank R2 for finding the question important and practical (S1), our 218-model ladder a useful resource (S2) and our results on answer formats and BPB-based scoring directly relevant for small-scale ablations (S3).

## W1. Reference noise

R2 suggests checking how much of the low agreement comes from noise in the single-seed 1.7B reference. Our Limitations section named this risk, and new analyses quantify it. 

We don’t have seed noise at 1.7B, but we can estimate the effect in two ways:

As R2 notes, the paper reports higher agreement on pairs the reference separates by more than 2 seed SDs. Smaller bins show that DA rises steadily with this gap: it’s at chance (0.48–0.51) below 1 seed SD and reaches 0.71–0.84 above 3 seed SDs. When a design choice clearly matters at 1.7B, small proxies mostly rank it correctly. TODO: phrase this as totally relevant for R2’s question since after all what matters about reference noise is how much it’s going to change the reference value and maybe affect the ties or change the ranking slightly

TODO: Instead of estimating seed noise at 1.7B, use k-fold noise (how much the score changes when selecting only a subset of the benchmark), which we already implement as a measure of noise for the surrogates. k=5

We pretrain a new separate 36-model ladder: 175M–600M proxies, 1B reference, 3 seeds per configuration. Averaging 3 seeds for proxy and reference raises DA at 175M (+0.07 \[0.03, 0.12\]) and 600M (+0.11 \[0.04, 0.19\]), though not detectably at 350M (+0.02 \[−0.07, \+0.10\]). It can make small-scale decisions more reliable.

## W2. Surrogate English-only control

The reviewer asks for an English-only control to separate the effect of multilinguality on surrogates of DA (statistics computed from proxy runs alone) from single seeds, few configuration pairs and a small reference. 

TODO: We calculate the correlation between surrogates (all, not only SNR) and DA only on english benchmark with all models (also multilingual, full ladder). i.e. same setup, but only rank the EN benchmarks.

## Changes

TODO: enumerate changes

Revise the introduction: surrogates predict DA moderately, with no detectable English/non-English difference, and weaken with few configurations. State in §5 the ceiling, the share of the gap it explains and the DA on pairs separated by more than 2 seed SDs.  
Add appendices on the English control, on reference noise (ceiling, 3-seed tests, DA by reference gap), on LLM reformulation (judge's prompt, annotations and per-language tables). End the sentence at L381–382 after “Figure 7.”.

# 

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

# R3 Answer (5103 chars)

We thank R3 for highlighting the importance of the problem, the extensive study of 218 models in up to 50 languages, the thorough evaluation and the value of our negative findings.

## W1 and Q1. Size generalization

R3 asks how confident we are about our findings extending to larger models. As our Limitations section states, compute limited our controlled pretraining to 3B, after \~200,000 GH200 GPUh. We are confident that our findings extend to 3B, where our evidence is controlled.

**Literature.** Our 1.7B and 3B references are up to 19× and 33× larger than our proxies. Prior work demonstrates the validity of these ranges: DataDecide ranks data at 150M for a 1B target (\~7×, Magnusson et al., 2025), RegMix predicts a 1B model's performance with 1M proxies (\~1000×, Liu et al., 2024). Our proxy-to-reference size ratios are therefore within the range studied in prior work.

**Model size.** Update as R1.

## Q2. Cost of wrong decisions

R3 asks what wrong proxy decisions cost. We run new analyses to measure it in terms of performance and compute.

Update as R1.

## Q3. Sensitivity to low-resource languages

The reviewer asks how sensitive our findings are to benchmark coverage, especially for low-resource languages. We included for every multilingual benchmark implemented in lm-evaluation-harness or lighteval, common evaluation frameworks. 

For low-resource languages, we assess whether benchmark scarcity affects our findings through a new analysis.

TODO: Divide languages with only 2 benchmarks vs languages with \+10 (check this threshold so numbers are comparable), compare DA between these two groups.

## Changes

TODO: enumerate changes  
A motivating sentence in the introduction about practical cost savings. Appendices on scale generalization (3B, public models), performance and computational cost and language coverage, with all new results and CIs.

