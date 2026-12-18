# Meta Review

Metareview:
This paper investigates whether small proxy models and intermediate checkpoints can reliably guide multilingual pretraining decisions through an extensive empirical study involving 218 models. The reviewers appreciate the practical importance of the research question and the comprehensive experimental analysis. However, concerns remain regarding generalizability to larger models, the influence of reference-model variance, and the practical cost of incorrect decisions. The author response provides additional evidence addressing several of these concerns, although generalization beyond the evaluated scales remains unverified.

Summary Of Reasons To Publish:
The paper presents a substantial empirical study that distinguishes benchmark measurability from decision reliability. The negative findings regarding cross-scale ranking agreement, together with the analyses of benchmark reformulation and scoring strategies, provide valuable insights for multilingual LLM development.

Summary Of Suggested Revisions:
The authors should further clarify the impact of reference-model variance, quantify decision regret using their own experimental results rather than relying on prior studies, and appropriately limit claims regarding generalization to larger models. The additional analyses should be incorporated into the manuscript, and the promised research artifacts should be released to facilitate reproducibility.

Overall Assessment: 3 = Findings: I think this paper could be accepted to the Findings of the ACL.

# General Answer

Comment:
We thank the reviewers for recognizing the practical importance of using small proxy models and early checkpoints to reliably guide multilingual pretraining decisions. All value the scale of the controlled study, 218 models from 90M to 3B in up to 50 languages (~200,000 GH200 GPUh). R2 finds our results on answer formats, cloze reformulation and BPB-based scoring directly useful for small-scale ablations, and R3 values the distinction between benchmark measurability and decision reliability and our negative findings.

Terminology definitions used in our answers: a configuration is one pretraining setup of our ladder, which varies 6 design choices: language count, language selection scheme, sampling temperature, depth, activation and optimizer. A decision compares a pair of configurations on one task. Decision accuracy (DA) is the share of decisions on which a small proxy model and a larger reference model prefer the same configuration.

Do the findings hold at larger scale? (R1 W2, R3 W1 and Q1) Our controlled experiments are run on models up to 1.7B and validated in 6 configurations on a 3B reference. Our 1.7B and 3B references are up to 19× and 33× larger than our proxies, within the range used in prior work (7× in DataDecide, Magnusson et al., 2025, 1000× in RegMix, Liu et al., 2025). Scale improves whether a task scores statistically above chance. On the configurations trained to 3B, the share of tasks above chance rises from 66% at 1.7B to 83% at 3B, and 11 newly evaluated public base models of 7–70B are above chance on 88–99%. However, measurability doesn't guarantee reliable decisions. With the 3B reference, ranking agreement doesn't improve in any of the three paper settings. We also find that score differences between configurations barely grow with scale (median 0.63–0.78 accuracy points from 90M to 3B), while seed noise grows too. Finally, benchmarks selected as reliable at 1.7B stay more reliable at 3B.

What does a wrong decision cost? (R1 W1, R3 Q2) Prior work provides ample evidence for this cost. Wang et al. (2026) define the decision regret of a proxy-based data decision as how much worse the larger model is with the recipe the proxies select than with the recipe that is best at that scale, and show that this regret can exceed 0.25 in validation loss. Ye et al. (2025) show that an optimised data mixture for a 1B model reaches a validation loss the default mixture would need an estimated 48% more training steps to reach. Liu et al. (2025) train 64 1B models on different data mixtures and find that the score on a single task varies by up to 14.6 points across them.

Do the findings depend on our multilingual data mixture recipe? (R1 W2, R2 W2) R1 notes that the English share is fixed at 50%, and R2 asks for an English-only control to distinguish the effect of multilinguality on DA surrogates (statistics computed from proxy runs). We fixed the share by design, because how much data each language gets has a large effect on performance, so varying it could have dominated our other design choices, and adding it as a design choice would have multiplied the configurations to train. Consequently, we limited the ladder to a representative set of multilingual mixtures varying the number, selection and sampling temperature of non-English languages. We pretrain a separate 36-model ladder that varies the English share (30%, 60% or 90%, 175M–1B, 3 seeds) and it replicates our main findings: measurability rises with size, a larger proxy doesn't reliably raise DA, and if we rank the benchmark families by their DA on each ladder, both rankings agree. Furthermore, a new English-only control finds that the surrogates predict DA no detectably worse on English than on non-English tasks of the same 14 benchmarks.

Changes
Strengthen the motivation and practical claims of our work by using the additional page for the key new results.
Add appendices on generalisation to larger scale and other recipes and reliability of our findings, with all new results.
Add the new results to the project page (footnote 2), which already turns the findings into a guide for practitioners.
Reproducibility
Appendices A–C give every hyperparameter, data build and the evaluation protocol, and the corpora and benchmarks are public. We will release all model checkpoints, the evaluation results, the reformulated benchmarks and the code to reproduce all findings.

References
Magnusson et al. (2025). DataDecide: How to Predict Best Pretraining Data with Small Experiments. ICML.
Heineman et al. (2025). Signal and Noise: A Framework for Reducing Uncertainty in Language Model Evaluation. NeurIPS.
Liu et al. (2025). RegMix: Data Mixture as Regression for Language Model Pre-training. ICLR.
Wang et al. (2026). Can Small Training Runs Reliably Guide Data Curation? Rethinking Proxy-Model Practice. ICLR.
Ye et al. (2025). Data Mixing Laws: Optimizing Data Mixtures by Predicting Language Modeling Performance. ICLR.

# Reviewer 1

Paper Summary:
This paper investigates whether evaluations of small multilingual language models can reliably guide pretraining decisions at larger scales. The authors train 218 models ranging from 90M to 3B parameters, varying language mixtures, architectures, optimizers, and other design choices, and evaluate their performance across multilingual benchmarks. The findings show that evaluation reliability depends on model size, language exposure, answer format, and scoring method, while smaller models often fail to predict the relative performance of design choices at larger scales.

Summary Of Strengths:
Extensive experimental evaluation. The paper trains 218 models across multiple scales, language mixtures, and pretraining configurations, providing substantial empirical evidence
Meaningful research problem. The paper investigates an important practical question: whether small-scale experiments can reliably guide multilingual LLM development
The paper examines benchmark measurability, scaling behavior, decision agreement, and scoring strategies, providing insights into the limitations of small-scale evaluations
Summary Of Weaknesses:
W1. The paper measures decision reliability using pairwise ranking agreement between small and large models. However, this metric treats minor ranking differences and major performance reversals equally. Although the authors analyze near-tied models, they do not quantify how much performance is lost when selecting a configuration based on a small model. Consequently, the results do not clearly establish the practical cost of unreliable decisions.

W2. Although the paper trains 218 models, most conclusions rely on models up to 1.7B parameters, with only limited experiments at 3B. All models follow a shared architecture and training recipe, including a fixed 50% English allocation in multilingual settings. It remains unclear whether the observed decision reliability patterns extend to substantially larger models or different multilingual pretraining strategies.

W3. There is an inconsistency in the reported 3B configurations. Table 3 lists 3B models for schemes A and B at language counts of 8, 15, and 30, whereas Appendix E.6 lists scheme A at 8, 15, 30, and 50 and scheme B at 8 and 15. Please clarify which configurations were used in the 3B generalization experiments.

Comments Suggestions And Typos:
The LLM-based benchmark reformulation is manually inspected in six languages. A more systematic check of whether reformulation preserves question meaning across languages would strengthen the evaluation.

Confidence: 4 = Quite sure. I tried to check the important points carefully. It's unlikely, though conceivable, that I missed something that should affect my ratings.
Soundness: 3 = Acceptable: This study provides sufficient support for its main claims. Some minor points may need extra support or details.
Excitement: 3 = Interesting: I might mention some points of this paper to others and/or attend its presentation in a conference if there's time.
Overall Assessment: 3 = Findings: I think this paper could be accepted to the Findings of the ACL.
Ethical Concerns:
There are no concerns with this submission

Reproducibility: 2 = They would be hard pressed to reproduce the results: The contribution depends on data that are simply not available outside the author's institution or consortium and/or not enough details are provided.
Datasets: 1 = No usable datasets submitted.
Software: 2 = Documentary: The new software will be useful to study or replicate the reported research, although for other purposes it may have limited interest or limited usability. (Still a positive rating)

# Reviewer 1: Answer

We thank the reviewer for recognising our extensive evaluation (S1), the practical importance of the question (S2) and the breadth of our analyses (S3).

W1. Cost of unreliable decisions
The reviewer notes that DA treats small and large reversals equally and asks how much performance is lost when a configuration is chosen with a small model.

Decision accuracy (DA) is the share of decisions (2 configurations compared on one task) on which a small proxy and a larger reference prefer the same configuration. It was introduced by DataDecide (Magnusson et al., 2025) and used by Heineman et al. (2025) to study ranking agreement across scales in English, in both cases unweighted.

Regarding performance loss, prior work validates this in multiple settings. Wang et al. (2026) define the decision regret of a proxy-based data decision as how much worse the larger model is with the recipe the proxies select than with the recipe that is actually best at that scale, and show that with proxies trained at standard learning rates, this regret can exceed 0.25 in validation loss. Ye et al. (2025) show that an optimised data mixture for a 1B model reaches a validation loss the default mixture would need an estimated 48% more training steps to reach. Liu et al. (2025) train 64 1B models on different data mixtures and find that the score on a single task varies by up to 14.6 points across them.

W2. Generalization
R1 asks whether our findings extend to larger models and other multilingual mixtures.

Literature. Our 1.7B and 3B references are up to 19× and 33× larger than our proxies. Prior work uses proxy-to-reference ratios in this range: DataDecide ranks data at 150M for a 1B target (7×, Magnusson et al., 2025) and RegMix selects the data mixture of a 1B model with 1M proxies (1000×, Liu et al., 2025).

Model size. Considering the prior work above, we train up to 1.7B and extend 6 configurations to 3B as validation. Our findings separate measurability from ranking agreement. Measurability is whether a task, a benchmark in one language, scores statistically above chance at a given size. Ranking agreement is whether a proxy ranks a pair of configurations like the reference does, measured by DA (Magnusson et al., 2025). First, we find that increasing model size improves measurability: on the configurations trained to 3B, 66% of tasks are above chance at 1.7B and 83% at 3B, and 11 newly evaluated public models of 7–70B from 5 families (Gemma3, Qwen3, Olmo2, Olmo3 and Apertus) are above chance on 88–99%. However, ranking agreement doesn't improve when changing the 1.7B reference to 3B in any of the paper's settings: intermediate or final proxy checkpoint against final checkpoint of the same or reference model. Scale and target agreement also don't change detectably when we compare the 1.7B and 3B references at a similar proxy-to-reference size ratio. Moreover, the score differences between configurations barely grow with scale (median 0.63–0.78 accuracy points from 90M to 3B), while seed noise, measured on our replicate seeds at 175M, 600M and 1B, grows too. Finally, benchmarks identified as reliable at 1.7B (e.g., HellaSwag, XStoryCloze) remain more reliable at 3B, with +0.12 [0.08, 0.16] DA over the other benchmarks.

Training configurations. The share of data each language gets has a large effect on performance (Chang et al., 2024). Varying the English share could hide the effect of the other design choices and would have multiplied the configurations to train, so we limited the ladder to a representative set of multilingual mixtures varying the number, selection and sampling temperature of non-English languages. We pretrain a separate 36-model ladder varying the English share (30%, 60% or 90%) with sizes 175M–1B. Our main findings largely replicate on it: measurability rises with size, a larger proxy doesn't reliably raise DA, and benchmark families rank similarly (Spearman ρ = 0.70 against 1B).

C1. LLM reformulation
R1 asks for a systematic check that the reformulation preserves meaning. We run a new check over all 59 Belebele and 43 INCLUDE languages. We have Claude Sonnet 5.5 compare 30 random Gemini-reformulated items per language with their originals. Blind to the correct answer, it scores each pair 0 (meaning or answer changed), 1 (minor change, same answer) or 2 (same meaning). For calibration, it catches 300/306 control items with inserted defects (passage removed, correct option replaced, question cut), and scores all 102 unchanged controls as same meaning.

The pipeline finds a meaning change in only 1.3% [0.9, 1.8] of reformulated items. Removing these changes DA by −0.004 to +0.001.

Changes
Include a motivating sentence in the introduction, the costs beside DA in §5.
Add appendices on scale and recipe generalization, practical costs, and LLM reformulation (judge's prompt, annotations and per-language tables) with new results.
W3. Correct the 3B configurations in Table 3 to match Appendix E.6.

# Reviewer 2

Paper Summary:
This paper studies whether small proxy models can reliably inform pretraining decisions for multilingual LLMs. The authors train 218 models across different scales and pretraining configurations and evaluate how well decisions made using smaller models agree with those from a 1.7B reference model. The results show that many benchmarks are not measurable at small scales, and even when they are, agreement with the larger model is often weak. BPB-based scoring improves agreement, but the proposed surrogate metrics are still not reliable enough to consistently predict when proxy-model decisions will transfer.

Summary Of Strengths:
The research question itself is important and very practical. Small proxy models are commonly used to make pretraining decisions, but it is not obvious that these decisions will hold at larger scales. This becomes even more challenging in the multilingual setting, where languages can behave quite differently.
The paper trains a controlled set of 218 multilingual models, requiring roughly 199K GPU hours. If the models, checkpoints, and evaluation results are released as planned, this could be a useful resource for future work on multilingual scaling, data mixtures, and evaluation.
Several results are directly relevant when designing small-scale ablations. In particular, the paper shows that letter-based multiple-choice benchmarks such as Belebele, Global-MMLU, and INCLUDE are often not informative at small scales. Reformulating them as cloze tasks substantially improves measurability, while BPB-based scoring tends to produce more stable rankings than accuracy.
Summary Of Weaknesses:
I would suggest checking how much of the low agreement is actually due to noise in the reference model. Most configurations, including the 1.7B reference, use only one seed. Interestingly, the paper itself shows that when the reference separates two choices by more than two seed standard deviations, agreement improves quite substantially.
The paper argues that surrogates previously studied in monolingual settings do not transfer well to the multilingual setting, but I did not see a clean English-only analysis on this same model ladder. Without that comparison, it is difficult to separate effects of multilinguality from other aspects of the setup, such as single seeds, limited variant pairs, or the relatively small reference model. An English-only control using the same setup would make this claim much more convincing.
Comments Suggestions And Typos:
L381–382: "Full results are in Figure 7 and" is an unfinished sentence.

Confidence: 4 = Quite sure. I tried to check the important points carefully. It's unlikely, though conceivable, that I missed something that should affect my ratings.
Soundness: 4 = Strong: This study provides sufficient support for all of its claims. Some extra experiments could be nice, but not essential.
Excitement: 3.5
Overall Assessment: 3 = Findings: I think this paper could be accepted to the Findings of the ACL.
Limitations And Societal Impact:
The limitations section is honest and covers the key points: compute limits on scale, mostly single seeds, uneven benchmark coverage across languages, no contamination check, and possible errors from LLM-based reformulation.

Ethical Concerns:
There are no concerns with this submission

Needs Ethics Review: No
Reproducibility: 4 = They could mostly reproduce the results, but there may be some variation because of sample variance or minor variations in their interpretation of the protocol or method.
Datasets: 4 = Useful: I would recommend the new datasets to other researchers or developers for their ongoing work.
Software: 4 = Useful: I would recommend the new software to other researchers or developers for their ongoing work.

# Reviewer 2: Answer

We thank the reviewer for finding the question important and practical (S1), our 218-model ladder a useful resource (S2) and our results on answer formats and BPB-based scoring directly relevant for small-scale ablations (S3).

W1. Reference noise
The reviewer suggests checking how much of the low agreement comes from noise in the single-seed 1.7B reference, which we mention in our Limitations section. We measure ranking agreement with decision accuracy (DA; Magnusson et al., 2025), which is the share of decisions (two configurations compared on one task) on which a small proxy and the 1.7B reference prefer the same configuration. Reference noise matters when it changes which configuration the reference prefers. We estimate the effect of reference noise in three ways.

First, as the reviewer notes, the paper reports higher ranking agreement on pairs the reference separates by more than twice the standard deviation of the score difference between two runs that differ only in seed (§5). Expanding on that analysis, we find that DA rises steadily with the reference's gap: below 1 seed SD it's at chance (0.48–0.51) and reaches 0.71–0.84 above 3 seed SDs.

Second, Appendix E.2 calculates how many reversed decisions become correct depending on the gap between scores we consider as a tie. If a reversal between 2 configurations that differ by at most ε accuracy points at 1.7B counts as a tie, 755 reversed decisions become correct at ε = 0.5, 1,099 at ε = 1 and 1,308 at ε = 2, and DA rises by a similar amount at every proxy size. Many disagreements are therefore near-ties at the reference.

Finally, we measure reference's noise based on how consistently it scores on benchmark subsets. For each decision, we compute the difference between the 2 configurations' 1.7B scores on every benchmark item, and the standard error of its mean over the items, which measures how much the gap would change with another sample of items. On accuracy, DA again rises from around chance below 1 standard error to 0.74–0.80 above 3 standard errors.

W2. Surrogate English-only control
The reviewer asks for an English-only control to separate the effect of multilinguality on surrogates of DA (statistics computed from proxy runs) from single seeds, few configuration pairs and a small reference. Our paper tests whether different surrogates predict DA on our multilingual ladder: 22 definitions of signal-to-noise ratio (SNR, Heineman et al., 2025) and 5 other surrogates. We now repeat this analysis on English benchmarks only. On the 14 benchmarks that are available both in English and other languages, the surrogates predict DA no detectably worse in English than in the other languages. For example, SNR reaches a Spearman correlation ρ with DA of 0.62 on both English and non-English tasks. Only 4 of the 22 surrogates show a detectable but slight difference.

Changes
Revise the introduction: surrogates predict DA moderately, with no detectable English/non-English difference.
Add an appendix on reference noise and the English control.
W3. End the sentence at L381–382 after “Figure 7.”.

# Reviewer 3

Paper Summary:
This paper presents a comprehensive empirical investigation of whether decisions made using smaller proxy models and intermediate training checkpoints reliably transfer to larger-scale multilingual pretraining. The authors conduct an extensive evaluation involving 218 models across multiple parameter scales, training configurations, and up to 50 languages. The study makes a valuable contribution by distinguishing benchmark measurability from decision reliability and demonstrating that measurable performance differences and predictable scaling trends do not necessarily relay into reliable cross-scale model rankings.

Summary Of Strengths:
The paper investigates an important and relatively underexplored problem in multilingual LLM development: whether decisions made using smaller proxy models and intermediate training checkpoints reliably transfer to larger-scale pretraining. The authors conduct an extensive empirical study involving 218 multilingual models across different parameter scales, training configurations, and up to 50 languages. The experimental evaluation is thorough, and the negative findings are valuable.

Summary Of Weaknesses:
My primary concern is the generalizability of the findings to genuinely large-scale multilingual pretraining. Although the authors conduct an extensive set of experiments, the largest reference model is 1.7B parameters, with only a limited subset of configurations extended to 3B. It is therefore unclear whether the observed ranking instability would persist at substantially larger scales.

Comments Suggestions And Typos:
How confident are the authors that the observed decision-reliability patterns generalize beyond the 3B reference scale to contemporary large multilingual LLMs?

Can the authors quantify the practical performance regret associated with making incorrect pretraining decisions using smaller proxy models?

How sensitive are the findings to multilingual benchmark coverage, particularly for low-resource languages?

Confidence: 3 = Pretty sure, but there's a chance I missed something. Although I have a good feel for this area in general, I did not carefully check the paper's details, e.g., the math or experimental design.
Soundness: 2.5
Excitement: 3 = Interesting: I might mention some points of this paper to others and/or attend its presentation in a conference if there's time.
Overall Assessment: 2.5 = Borderline Findings
Ethical Concerns:
There are no concerns with this submission

Needs Ethics Review: No
Reproducibility: 3 = They could reproduce the results with some difficulty. The settings of parameters are underspecified or subjectively determined, and/or the training/evaluation data are not widely available.
Datasets: 1 = No usable datasets submitted.
Software: 1 = No usable software released.

# Reviewer 3: Answer

We thank the reviewer for highlighting the importance of the problem, the extensive study of 218 models in up to 50 languages, the thorough evaluation and the value of our negative findings.

W1 and Q1. Size generalization
R3 asks how confident we are about our findings extending to larger models. As our Limitations section states, compute limited our controlled pretraining to 3B, after ~200,000 GH200 GPUh. We are confident that our findings extend to 3B, where our evidence is controlled.

Literature. Our 1.7B and 3B references are up to 19× and 33× larger than our proxies. Prior work uses proxy-to-reference ratios in this range: DataDecide ranks data at 150M for a 1B target (7×, Magnusson et al., 2025) and RegMix selects the data mixture of a 1B model with 1M proxies (1000×, Liu et al., 2025).

Model size. Considering the prior work above, we train up to 1.7B and extend 6 configurations to 3B as validation. Our findings separate measurability from ranking agreement. Measurability is whether a task, a benchmark in one language, scores statistically above chance at a given size. Ranking agreement is whether a proxy ranks a pair of configurations like the reference does, measured by DA (Magnusson et al., 2025). First, we find that increasing model size improves measurability: on the configurations trained to 3B, 66% of tasks are above chance at 1.7B and 83% at 3B, and 11 newly evaluated public models of 7–70B from 5 families (Gemma3, Qwen3, Olmo2, Olmo3 and Apertus) are above chance on 88–99%. However, ranking agreement doesn't improve when changing the 1.7B reference to 3B in any of the paper's settings: intermediate or final proxy checkpoint against final checkpoint of the same or reference model. Scale and target agreement also don't change detectably when we compare the 1.7B and 3B references at a similar proxy-to-reference size ratio. Moreover, the score differences between configurations barely grow with scale (median 0.63–0.78 accuracy points from 90M to 3B), while seed noise, measured on our replicate seeds at 175M, 600M and 1B, grows too. Finally, benchmarks identified as reliable at 1.7B (e.g., HellaSwag, XStoryCloze) remain more reliable at 3B, with +0.12 [0.08, 0.16] DA over the other benchmarks.

Q2. Cost of wrong decisions
The reviewer notes that DA treats small and large reversals equally and asks how much performance is lost when a configuration is chosen with a small model.

Decision accuracy (DA) is the share of decisions (2 configurations compared on one task) on which a small proxy and a larger reference prefer the same configuration. It was introduced by DataDecide (Magnusson et al., 2025) and used by Heineman et al. (2025) to study ranking agreement across scales in English, in both cases unweighted.

Wang et al. (2026) define the decision regret of a proxy-based data decision as how much worse the larger model is with the recipe the proxies select than with the recipe that is actually best at that scale, and show that with proxies trained at standard learning rates, this regret can exceed 0.25 in validation loss. Ye et al. (2025) show that an optimised data mixture for a 1B model reaches a validation loss the default mixture would need an estimated 48% more training steps to reach. Liu et al. (2025) train 64 1B models on different data mixtures and find that the score on a single task varies by up to 14.6 points across them.

Q3. Sensitivity to low-resource languages
The reviewer asks how sensitive our findings are to benchmark coverage, especially for low-resource languages. We considered every multilingual benchmark implemented in lm-evaluation-harness or lighteval, two common evaluation frameworks. The median of the 50 languages we train on has 9 benchmarks, from 1 (Bosnian) to 31 (English).

For low-resource languages, we assess whether benchmark scarcity affects our findings through a new analysis. We compare DA between the 11 languages with the fewest benchmarks (≤6: Albanian, Azerbaijani, Bosnian, Czech, Georgian, Kazakh, Latvian, Malay, Norwegian, Slovenian and Thai) and the 11 with the most (≥13: Arabic, Chinese, English, French, German, Hindi, Italian, Portuguese, Russian, Spanish and Vietnamese), on the common decisions. Languages with few benchmarks don’t show a detectably lower DA. With 1B proxies, DA is 0.49 in the low-coverage group against 0.58 in the high-coverage group, and with 600M proxies we observe no difference.

Changes
Include a motivating sentence in the introduction about practical cost savings.
Add appendices on scale generalization (3B, public models), performance cost and language coverage, with all new results.

# Responsible NLP Checklist

A1 Potential Risks: Yes
A1 Elaboration: Ethical Considerations
B Use Or Create Scientific Artifacts: Yes
B1 Cite Creators Of Artifacts: Yes
B1 Elaboration: Appendix C "Evaluation"
B2 Discuss The License For Artifacts: Yes
B2 Elaboration: Appendix A "Model Ladder"
B3 Data Contains Personally Identifying Info: N/A
B4 Data Contains Offensive Content: N/A
B5 Documentation Of Artifacts: Yes
B5 Elaboration: Appendix B "Data Mixtures" and C "Evaluation"
B6 Statistics For Data: Yes
B6 Elaboration: Appendix B "Data Mixtures"
C Computational Experiments: Yes
C1 Model Size And Budget: Yes
C1 Elaboration: Appendix A "Model Ladder"
C2 Experimental Setup And Hyperparameters: Yes
C2 Elaboration: Section 3 "Experimental Setup", Appendix A "Model Ladder" and C "Evaluation"
C3 Descriptive Statistics: Yes
C3 Elaboration: Analysis Sections 4-6, Appendix D-F
C4 Parameters For Packages: Yes
C4 Elaboration: Section 3.2 "Evaluation" and Appendix C "Evaluation"
D Human Subjects Including Annotators: No
E Substantive Ai Assistance In Research Or Writing: Yes
E1 Information About Substantive Ai Assistance: Yes
E1 Elaboration: AI Use Statement
