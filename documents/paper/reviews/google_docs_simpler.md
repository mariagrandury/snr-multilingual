Deadline Monday 23:59 AoE.  
The rebuttal is not multi-turn, we will only answer once.  
Each of the responses is limited to 5000 characters.

# General Response (5812 chars)

We thank the reviewers for recognizing the practical importance of using small proxy models and early checkpoints to reliably guide multilingual pretraining decisions. All value the scale of the controlled study, 218 models from 90M to 3B in up to 50 languages (~200,000 GH200 GPUh). R2 finds our results on answer formats, cloze reformulation and BPB-based scoring directly useful for small-scale ablations, and R3 values the distinction between benchmark measurability and decision reliability and our negative findings.

Some terminology definitions used in our responses: a configuration is one pretraining setup of our ladder, which varies 6 design choices: language count, language selection scheme, sampling temperature, depth, activation and optimizer. A pair is two configurations, and a decision compares a pair on one task. A single-axis pair is two configurations that differ in one design choice. Decision accuracy (DA) is the share of decisions on which a small proxy model and a larger reference model prefer the same configuration.

**Do the findings hold at larger scale? (R1 W2, R3 W1 and Q1).** Our controlled experiments are run on models up to 1.7B and validated in 6 configurations on a 3B reference. Our 1.7B and 3B references are up to 19× and 33× larger than our proxies, within the range used in prior work (~7× in DataDecide, Magnusson et al., 2025, to ~1000× in RegMix, Liu et al., 2025). Moreover, new analyses on our 3B models and larger public models support the same conclusions as for our main 1.7B reference. First, scale improves whether a task scores statistically above chance: a model is above chance when the lower bound of the one-sided 95% Wilson interval on its accuracy exceeds 1 over the number of answer options. On the 6 configurations trained to 3B, the share of tasks on which at least half of a size's configurations are above chance rises from 66% at 1.7B to 83% at 3B, and 11 newly evaluated public base models of 7–70B are above chance on 88–99% of the shared tasks each was scored on. However, measurability doesn't imply reliable decisions. With the 3B reference, ranking agreement doesn't improve in any of the paper's 3 settings (scale, target and within-model agreement), and scale and target agreement don't change detectably at a similar proxy-to-reference size ratio either. We also find that score differences between configurations barely grow with scale (median 0.63–0.78 accuracy points from 90M to 3B), while seed noise grows too. Finally, benchmarks selected as reliable without the 3B runs stay more reliable at 3B.

**What does a wrong decision cost? (R1 W1, R3 Q2).** We calculate ranking agreement using decision accuracy, which measures whether small-scale decisions transfer (Magnusson et al., 2025). Wang et al. (2026) define the decision regret of a proxy-based data decision as how much worse the larger model is with the recipe the proxies select than with the recipe that is actually best at that scale, and show that with proxies trained at the learning rates commonly used in the literature, this regret can exceed 0.25 in validation loss. Prior work has also shown the effect on performance of data mixture decisions like the ones we study. For example, Ye et al. (2025) show that an optimised data mixture for a 1B model reaches a validation loss the default mixture needs about 48% more training steps to reach, Xie et al. (2023) show that domain weights (the share of each data source) chosen with a 280M proxy reach the default weights' accuracy at 8B with 2.6x fewer steps, and Liu et al. (2025) train 64 1B models that differ only in their data mixture and find that the score on a single task varies by up to 14.6 points across them.

**Do the findings depend on our multilingual data mixture recipe? (R1 W2, R2 W2).** R1 notes that the English share is fixed at 50%, and R2 asks for an English-only control to distinguish the effect of multilinguality on DA surrogates (statistics computed from proxy runs). We fixed the share by design, because how much data each language gets has a large effect on performance (the “curse of multilinguality”, Conneau et al., 2020, Chang et al., 2024), so varying it could have dominated our other design choices, and adding it as a design choice would have multiplied the configurations to train, so we limited the ladder to a representative set of multilingual mixtures varying the number, selection and sampling temperature of non-English languages. We pretrain a separate 36-model ladder that varies the English share (30%, 60% or 90%, 175M–1B, 3 seeds) and it largely replicates our main findings: measurability rises with size, a larger proxy doesn't reliably raise DA, and if we rank the benchmark families by their DA on each ladder, the 2 rankings agree. A new English-only control finds that the surrogates of our paper, including 18 of its 22 SNR definitions, predict DA no detectably worse on English than on non-English tasks of the same 14 benchmarks (the signal-to-noise ratio of Heineman et al., 2025, reaches ρ 0.62 on both).

**Changes to the paper.**

- We will strengthen the motivation and practical claims of our work by using the additional page for the key new results.
- Add appendices on generalisation to larger scale and other recipes, reference noise, the English-only control, the reformulation check and benchmark coverage, with all new results.
- We will also add the new results to the project page (footnote 2), which already turns the findings into a guide for practitioners.

**Reproducibility.** Appendices A–C give every hyperparameter, data build and the evaluation protocol, and the corpora and benchmarks are public. We will release all model checkpoints, the evaluation results, the reformulated benchmarks and the code to reproduce all findings.

<!-- References:
1. DataDecide (Magnusson et al., 2025), https://proceedings.mlr.press/v267/magnusson25a.html
2. Signal and Noise (Heineman et al., 2025), https://proceedings.neurips.cc/paper_files/paper/2025/hash/18b3b2947174ae9b1a8fc91ff89f4eb6-Abstract-Conference.html
3. Data Mixing Laws (Ye et al., 2025), https://proceedings.iclr.cc/paper_files/paper/2025/hash/cc84bfabe6389d8883fc2071c848f62a-Abstract-Conference.html
4. DoReMi (Xie et al., 2023), https://proceedings.neurips.cc/paper_files/paper/2023/hash/dcba6be91359358c2355cd920da3fcbd-Abstract-Conference.html
5. RegMix (Liu et al., 2025), https://proceedings.iclr.cc/paper_files/paper/2025/hash/5f67d864aae6115374fed7beddd119e0-Abstract-Conference.html
6. Rethinking Proxy-Model Practice (Wang et al., 2026), https://openreview.net/forum?id=2FZC0c06jP
7. XLM-R (Conneau et al., 2020), https://aclanthology.org/2020.acl-main.747/
9. When Is Multilinguality a Curse? (Chang et al., 2024), https://aclanthology.org/2024.emnlp-main.236/
-->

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

# R1 Answer (short: 8146 chars, full: 26736 chars)

We thank the reviewer for recognising our extensive evaluation of 218 controlled models (S1), the practical importance of the question (S2) and the breadth of our analyses (S3).

## W1. Cost of unreliable decisions

**Context.** The reviewer notes that DA treats near-ties and large reversals equally and asks us to quantify how much performance is lost when a configuration is chosen with a small model.

**Key points.**

- DA as the standard measure:
  - **DataDecide** (Magnusson et al., 2025), [ICML 2025](https://proceedings.mlr.press/v267/magnusson25a.html), §2.3: "The metric we use to capture this is decision accuracy, an accuracy over all pairs of data recipes A and B where either A or B is defined as the correct winner based on which achieves higher performance at the target scale." It prices the compute of small-scale decisions (§3.1: "More compute makes better decisions."), but scores every wrong decision equally and doesn't quantify what a wrong decision costs.
  - **Signal and Noise** (Heineman et al., 2025), [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/18b3b2947174ae9b1a8fc91ff89f4eb6-Abstract-Conference.html), §2.1: "We hypothesize that if model scores are very close together, or the evaluations are very noisy, it is more likely that the ranking from small to large models will change, leading to worse decision accuracy." Its DA is also unweighted, and it doesn't quantify what a wrong decision costs.
- The cost of a suboptimal data mixture:
  - **Data Mixing Laws** (Ye et al., 2025), [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/cc84bfabe6389d8883fc2071c848f62a-Abstract-Conference.html), abstract: an optimised mixture for a 1B model trained on 100B tokens reaches "a performance comparable to the one trained for 48% more steps on the default mixture." The metric is validation perplexity on the Pile (Figure 8), and the 48% is estimated with their scaling law over training steps.
  - **DoReMi** (Xie et al., 2023), [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/dcba6be91359358c2355cd920da3fcbd-Abstract-Conference.html), abstract (domain weights set with a 280M proxy for an 8B model): "DoReMi improves average few-shot downstream accuracy by 6.5% points over a baseline model trained using The Pile's default domain weights and reaches the baseline accuracy with 2.6x fewer training steps."
  - **RegMix** (Liu et al., 2025), [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5f67d864aae6115374fed7beddd119e0-Abstract-Conference.html), §5.1, over 64 1B models that differ only in their data mixture: "the data mixture significantly impacts downstream performances, with the largest performance ∆ reaching 14.6 on the Lambada task."
- The cost of a wrong proxy decision:
  - **Rethinking Proxy-Model Practice** (Wang et al., 2026), [ICLR 2026](https://openreview.net/forum?id=2FZC0c06jP), §6.2: "standard learning rate proxies can incur >0.25 validation loss degradation when k is small."
- The axes we vary also move large-model scores:
  - Data quality (our English sources: DCLM-Edu, DCLM, FineWeb). **FineWeb-Edu** (Penedo et al., 2024), [NeurIPS 2024 D&B](https://proceedings.neurips.cc/paper_files/paper/2024/hash/370df50ccfdf8bde18f8f9c2d9151bda-Abstract-Datasets_and_Benchmarks_Track.html), §4: "training a 1.71B model on 350 billion tokens ... MMLU score increases from 33% to 37% ... and ARC score goes from 46% to 57%."
  - English only against multilingual (our 1-language against multilingual mixtures). **What Language Model to Train if You Have One Million GPU Hours?** (Le Scao et al., 2022), [Findings of EMNLP 2022](https://aclanthology.org/2022.findings-emnlp.54/), Table 6: "Multilingual pretraining very significantly diminishes English zero-shot generalization." (1.3B, English only 41.72 against 13 languages 38.55.)
  - Number of languages (our 1–50 languages). **XLM-R** (Conneau et al., 2020), [ACL 2020](https://aclanthology.org/2020.acl-main.747/), §5.1: "the overall XNLI accuracy decreases from 71.8% to 67.7% as we go from XLM-7 to XLM-100."
  - Data filtering across scales. **Data matching target tasks** (Mizrahi et al., 2025), [arXiv preprint, no peer-reviewed venue found](https://arxiv.org/abs/2507.12466), §1: "smaller models perform best with aggressively filtered data (top 3% at 10^20 FLOPs), while larger models benefit from greater data diversity (top 30% at 10^23 FLOPs)."

**Short response.**

Decision accuracy (DA) is the share of decisions (2 configurations, i.e. pretraining setups, compared on one task) on which a small proxy model and a larger reference model prefer the same configuration. It measures whether small-scale model design decisions transfer to larger scales. It was introduced by DataDecide (Magnusson et al., 2025) and used by Heineman et al. (2025) to study ranking agreement across scales in English. Both use it unweighted, so every wrong decision counts the same, whatever its score gap.

Wang et al. (2026) define the decision regret of a proxy-based data decision as how much worse the larger model is with the recipe the proxies select than with the recipe that is actually best at that scale. They show that with proxies trained at the learning rates commonly used in the literature, this regret can exceed 0.25 in validation loss. That is, the larger model trained on the recipe the proxies choose has a validation loss more than 0.25 higher than the same model trained on the best recipe. Prior work has also shown the effect on performance of data mixture decisions like the ones we study. For example, Ye et al. (2025) show that a better data mixture for a 1B model trained on 100B tokens reaches a validation loss that the default mixture (RedPajama's original domain proportions) needs about 48% more training steps to reach. Xie et al. (2023) choose domain weights, the share of each data source in the training mixture, with a 280M proxy. They show that at 8B these weights reach the accuracy of the Pile's default weights with 2.6x fewer training steps. Liu et al. (2025) train 64 1B models that differ only in their data mixture and find that the score on a single task varies by up to 14.6 points across them.

**Detailed response.**

Each **configuration** is one pretraining setup, and a **decision** compares two configurations on one task. **Decision accuracy (DA)** is the fraction of pairwise choices on which a proxy and larger reference prefer the same configuration (Magnusson et al., 2025; Heineman et al., 2025). DA gives the same weight to a near-tie and a large reversal, so the reviewer asks what a wrong proxy choice can cost. Unweighted pairwise DA is the standard measure of whether small-scale decisions transfer. DataDecide (Magnusson et al., 2025) and Signal and Noise (Heineman et al., 2025) use the same metric, and DataDecide studies how much compute small-scale decisions need ("More compute makes better decisions"), but neither weights a wrong decision by its size. Heineman et al. hypothesise, and then test, that rankings are more likely to change from small to large models when scores are close together or the evaluation is noisy, which suggests that part of the wrong decisions are near-ties that cost little.

But the data-mixture decisions proxies are used for can be costly. Optimising the mixture of a 1B model trained on 100B tokens gives the validation loss on the Pile of the default mixture trained for about 48% more steps, as estimated by their scaling law (Ye et al., 2025). Domain weights chosen with a 280M proxy raise an 8B model's average few-shot accuracy by 6.5 points and reach the default weights' accuracy with 2.6x fewer training steps (Xie et al., 2023). Across 64 1B models that differ only in their data mixture, the largest gap on a single task is 14.6 points (LAMBADA, Liu et al., 2025). Wang et al. (2026) measure the cost of proxy-based data choices directly, as regret: proxies trained with a standard learning rate can select recipes that cost the target over 0.25 in validation loss.

The axes we vary are of the same kind. Data quality: educational filtering lifts a 1.7B model from 33% to 37% on MMLU and from 46% to 57% on ARC (Penedo et al., 2024). English only against multilingual: training a 1.3B model on 13 languages rather than English only lowers its English zero-shot average from 41.7 to 38.6 (Le Scao et al., 2022). Number of languages: going from 7 to 100 languages at fixed capacity lowers a masked language model's XNLI accuracy from 71.8 to 67.7 (Conneau et al., 2020). And the best data choice can change with scale: a filtering rate best at 10^20 FLOPs is predicted to be no longer best at 10^23 FLOPs (Mizrahi et al., 2025). These results show why a wrong proxy ranking can matter in practice.

<!-- References:
1. DataDecide (Magnusson et al., 2025), https://proceedings.mlr.press/v267/magnusson25a.html
2. Signal and Noise (Heineman et al., 2025), https://proceedings.neurips.cc/paper_files/paper/2025/hash/18b3b2947174ae9b1a8fc91ff89f4eb6-Abstract-Conference.html
3. Data Mixing Laws (Ye et al., 2025), https://proceedings.iclr.cc/paper_files/paper/2025/hash/cc84bfabe6389d8883fc2071c848f62a-Abstract-Conference.html
4. DoReMi (Xie et al., 2023), https://proceedings.neurips.cc/paper_files/paper/2023/hash/dcba6be91359358c2355cd920da3fcbd-Abstract-Conference.html
5. RegMix (Liu et al., 2025), https://proceedings.iclr.cc/paper_files/paper/2025/hash/5f67d864aae6115374fed7beddd119e0-Abstract-Conference.html
6. Rethinking Proxy-Model Practice (Wang et al., 2026), https://openreview.net/forum?id=2FZC0c06jP
7. FineWeb-Edu (Penedo et al., 2024), https://proceedings.neurips.cc/paper_files/paper/2024/hash/370df50ccfdf8bde18f8f9c2d9151bda-Abstract-Datasets_and_Benchmarks_Track.html
8. One Million GPU Hours (Le Scao et al., 2022), https://aclanthology.org/2022.findings-emnlp.54/
9. XLM-R (Conneau et al., 2020), https://aclanthology.org/2020.acl-main.747/
10. Data matching target tasks (Mizrahi et al., 2025), https://arxiv.org/abs/2507.12466 (arXiv only)
-->

## W2. Generalization

**Context.** R1 asks whether our findings extend to larger models and other multilingual mixtures, given that most conclusions rest on models up to 1.7B, with a shared architecture and training recipe and a fixed 50% English share.

**Key points.**

- Definitions:
  - Measurability: a task (a benchmark in one language) scores statistically above chance at a given size.
  - Above chance: the lower bound of the one-sided 95% Wilson interval on a model's accuracy exceeds 1 over the number of answer options. A size is above chance on a task when at least half of its configurations are.
  - Accuracy tasks: tasks scored by accuracy. BPB scores have no chance level, so they're exempt from this filter.
  - Scale agreement: a proxy ranks 2 configurations like the reference does (DA).
  - Single-axis pair: 2 configurations that differ in one design choice.
- Setup:
  - The main ladder runs 90M–1.7B. 6 configurations extend to 3B.
  - We evaluate 11 public base models of 7–70B from 5 families.
  - We pretrain a separate 36-model ladder that varies the English share (30/60/90%) with 175M–1B models, 3 seeds and a 1B reference.
- Assumptions:
  - The public models are larger and train on far more tokens than ours, so they show the effect of scale in a broad sense, not of parameters alone.
  - The matched-ratio and reliable-family intervals resample tasks only.
  - The 2 ladders are compared as replications and never pooled.
- Verified findings:
  - Tasks above chance, on the 6 configurations trained to 3B: 66% at 1.7B and 83% at 3B. Public models: 88–99% of the tasks each was scored on (40–72 of 74), against 64% for our 1.7B models on these 74 tasks.
  - At about the same proxy-to-reference ratio, single-axis accuracy DA is 0.50 against both 1.7B and 3B (+0.00 [−0.02, +0.02]).
  - On the same decisions, 3B against 1.7B: scale agreement −0.00 [−0.02, +0.02], target agreement −0.01 [−0.03, +0.00], within-model agreement 0.70 → 0.66 (−0.04 [−0.07, −0.01]), single-axis accuracy.
  - Among the 6 configurations that reach 3B, the median accuracy gap between 2 configurations stays at 0.63–0.78 points from 90M to 3B, without a trend (3B against 1.7B: ×0.95 [0.74, 1.35]). Seed noise grows with size too, so a decision's signal-to-noise doesn't improve.
  - Families selected as reliable without the 3B runs keep a +0.12 [0.08, 0.16] DA advantage over the others against both references.
  - 36-model ladder: DA doesn't rise with proxy size (+0.05 [−0.01, +0.12]), as on our single-axis pairs.
  - 36-model ladder: measurability rises (+8.7 points, against +13.3 on our ladder).
  - 36-model ladder: family rankings agree (ρ 0.70 against 1B, 0.54 against 1.7B).
  - 36-model ladder: DA is higher (0.66–0.72), consistent with its decision being larger relative to seed noise.

**Short response.**

R1 asks whether our findings extend to larger models and other multilingual mixtures. We designed our ladder of controlled pretraining runs around a 1.7B reference, with 6 configurations extended to 3B as a validation, and a fixed 50% English share. As our Limitations section states, compute limited the controlled ladder to these sizes, and its 218 models took ~200,000 GH200 GPUh.

**Literature.** Our 1.7B and 3B references are up to 19× and 33× larger than our proxies. Prior work uses sizes and proxy-to-target ratios across this range: DataDecide ranks data recipes at 150M for a 1B target (~7×, Magnusson et al., 2025), and RegMix selects the data mixture of a 1B model with 1M-parameter proxies (~1000×, Liu et al., 2025). Our proxy-to-reference size ratios are therefore within the range studied in prior work.

**Model size.** Considering the prior work above, we designed the controlled scaling experiments on purpose at these sizes: we train up to 1.7B and extend 6 configurations to 3B as validation. Our findings separate measurability from ranking agreement. Measurability is whether a task, a benchmark in one language, scores statistically above chance at a given size. A model is above chance when the lower bound of the one-sided 95% Wilson interval (a standard confidence interval for an accuracy) exceeds 1 over the number of answer options, the accuracy of random guessing. A size counts as above chance on a task when at least half of its configurations are. Ranking agreement is whether a proxy ranks a pair of configurations like the reference does, measured by DA (Magnusson et al., 2025). First, we find that increasing model size improves measurability. On the 6 configurations trained to 3B, 66% of accuracy tasks (tasks scored by whether the model picks the correct answer) are above chance at 1.7B and 83% at 3B. We also newly evaluate 11 public models, released base models of 7–70B from 5 families (Gemma3, Qwen3, Olmo2, Olmo3 and Apertus). They're above chance on 88–99% of the tasks shared with our ladder on which each was scored (ARC, Belebele, CommonsenseQA, Global-MMLU, HellaSwag, MMLU, MultiBLiMP, OpenBookQA, PAWS-X, PIQA, TruthfulQA, XCOPA, XNLI, XStoryCloze and XWinograd). However, ranking agreement doesn't improve when we replace the 1.7B reference with the 3B one. This holds in all 3 settings of the paper: scale agreement (final proxy against final reference), target agreement (a proxy checkpoint partway through training against the final reference), and within-model agreement (intermediate against final checkpoint of the same model). Scale and target agreement also don't change detectably when we compare the 1.7B and 3B references at a similar proxy-to-reference size ratio, i.e. 90M–1B proxies against 1.7B and 175M–1.7B proxies against 3B. Within-model agreement compares checkpoints of the same model, so it has no size ratio. Moreover, the score differences between configurations barely grow with scale. Their median is 0.63–0.78 accuracy points from 90M to 3B on the 6 configurations trained to 3B. Meanwhile, seed noise, the score variation between runs that differ only in seed, grows too, as measured on our replicate seeds at 175M, 600M and 1B. Finally, we identify reliable benchmarks, those with high DA against 1.7B, without using the 3B runs: ARC, Global-MMLU, HellaSwag, LAMBADA, M-MMLU, MMMLU and XStoryCloze. These remain more reliable against the 3B reference, with +0.12 [0.08, 0.16] DA over the other benchmarks.

**Training configurations.** The share of data each language gets has a large effect on performance (the "curse of multilinguality", Conneau et al., 2020; Chang et al., 2024). Varying this share could hide the effect of the other design choices we vary in our ladder, so we decided to fix the English share at 50%. Adding the English share as another design choice would also have multiplied the configurations to train, so we limited the ladder to a representative set of multilingual mixtures varying the number, selection and sampling temperature of non-English languages. We pretrain a separate 36-model ladder varying the English share (30%, 60% or 90%) with sizes 175M–1B and 3 seeds per configuration. Our main findings largely replicate on it. Measurability rises with size. Letter-format multiple-choice tasks, which are scored by the option letter the model picks (A, B, C or D), stay at chance at every size on both ladders. A larger proxy doesn't reliably raise DA. And if we rank the benchmark families by their DA on each ladder, the 2 rankings agree (Spearman rank correlation ρ = 0.70, where 1 means identical rankings, against that ladder's 1B reference). HellaSwag and ARC are among the most reliable families and XNLI and XCOPA among the least on both ladders.

**Detailed response.**

We designed our ladder on purpose with a 1.7B reference, extended to 3B for 6 configurations, and a fixed 50% English share. We distinguish **measurability** (whether a task, a benchmark in one language, scores statistically above chance at a given size: a model is above chance when the lower bound of the one-sided 95% Wilson interval on its accuracy exceeds 1 over the number of answer options, and a size counts as above chance on a task when at least half of its configurations are) from **scale agreement**, measured by DA (whether a proxy ranks two configurations as the reference does). As our Limitations section states, compute limited our controlled 218-model ladder to 3B, which took ~200,000 GH200 GPUh (§3).

**Literature.** Our 1.7B and 3B references are up to 19× and 33× larger than our proxies. Prior work uses proxy-to-target ratios across this range: DataDecide ranks data recipes with 150M proxies for a 1B target (~7×, Magnusson et al., 2025), and RegMix selects the data mixture of a 1B model with 1M-parameter proxies (~1000×, Liu et al., 2025).

**Model size.** Every configuration trains up to 1.7B, and 6 extend to 3B as a validation check.

- _Measurability improves with scale._ On the 6 configurations trained to 3B, 66% of accuracy tasks are above chance at 1.7B and 83% at 3B (App. E.6). To extend this, we evaluate 11 public base models of 7–70B from 5 families (Gemma3 12B and 27B, Qwen3 8B and 14B, Olmo2 7B, 13B and 32B, Olmo3 7B and 32B, Apertus 8B and 70B) on the 74 tasks (15 benchmark families, original answer formats) shared with our ladder. They're above chance on 88–99% of the tasks each was scored on (40–72 of the 74), against 64% for our 1.7B models on the 74 tasks. These models also train on far more tokens than ours, so this shows that most of our benchmarks become measurable at larger scale in a broad sense (more parameters and more training), not with parameters alone.
- _Scale agreement doesn't detectably improve with scale._ We compare the 2 references at about the same proxy-to-reference size ratio (90M–1B proxies against 1.7B, 175M–1.7B proxies against 3B, ratios 1.7–18.9× and 1.8–17.1×), on the same tasks and pairs. Single-axis accuracy DA is 0.50 with either reference (difference +0.00 [−0.02, +0.02], an interval that resamples tasks only, not the 6 configurations). We see no sign that a larger reference makes small-model decisions transfer better, though 6 configurations can't rule out a change below about 0.15. The paper's other 2 settings agree: on the same decisions, single-axis accuracy target agreement (intermediate proxy checkpoint against final reference) changes by −0.01 [−0.03, +0.00] from the 1.7B to the 3B reference, and within-model agreement (intermediate against final checkpoint of the same model) falls from 0.70 to 0.66 (−0.04 [−0.07, −0.01]), within the range 2 runs of the same configuration reach (up to 0.75).
- _Differences between configurations barely grow with scale._ On the same 275 tasks and 1,182 single-axis decisions among the 6 configurations trained to 3B, the median accuracy gap between 2 configurations is 0.67, 0.71, 0.63, 0.73, 0.77, 0.78 and 0.73 points at 90M, 175M, 350M, 600M, 1B, 1.7B and 3B (3B against 1.7B: ×0.95 [0.74, 1.35]). Over the full ladder (90M–1.7B), the gap grows by only +2.8% [−0.4, +6.5] per doubling of model size (+4.8% [+1.5, +7.0] on all pairs), while seed noise grows too (0.48, 0.53 and 0.63 points at 175M, 600M and 1B on tasks above chance at all three), so the signal-to-noise of a decision doesn't improve (1.4, 1.4 and 1.2 seed SDs). Since DA rises with the reference gap and the 3B gaps are no larger than the 1.7B ones, an unchanged DA is what we'd expect (the gaps predict a change of −0.002 [−0.013, +0.004]).
- _The reliable benchmarks stay reliable._ We select the benchmark families whose DA against 1.7B is clearly above the median family (95% interval above it), using only the configurations that weren't trained to 3B. Scored on the 3B configurations, these families keep a higher DA than the others both against 1.7B (+0.12 [0.08, 0.16]) and against 3B (+0.12 [0.08, 0.16], intervals that resample tasks). As a group, the benchmarks selected against 1.7B (ARC, Global-MMLU, HellaSwag, LAMBADA, M-MMLU, MMMLU and XStoryCloze) remain more reliable than the rest against 3B.

**Training configurations.** We kept the English share fixed at 50% because the share of data each language gets is a large effect (the "curse of multilinguality", Conneau et al., 2020<!-- https://aclanthology.org/2020.acl-main.747/ -->, Chang et al., 2024<!-- https://aclanthology.org/2024.emnlp-main.236/ (EMNLP 2024; models up to 45M, perplexity) -->), so varying it would have dominated every other decision. To test whether our findings hold under a different recipe, we pretrain a separate ladder of 36 models that varies exactly this choice: 30%, 60% or 90% English, 175M to 1B, 3 seeds each, with 1B as the reference, FineWeb-Edu plus FineWeb2-HQ data, 103B tokens at every size and a different evaluation harness version. The main findings largely replicate:

- _Proxy size._ DA on the English-share decision is 0.66, 0.72 and 0.71 for 175M, 350M and 600M proxies, a change of +0.05 [−0.01, +0.12]. On our ladder's single-axis pairs the change is +0.00 [−0.02, +0.03] against 1.7B. On neither ladder does a larger proxy reliably help.
- _Measurability._ On the original answer formats, the share of tasks above chance grows from 36.5% at 175M to 45.2% at 1B (+8.7 points [1.0, 18.0]), against 34.8% to 48.1% (+13.3 [6.0, 22.0]) on our ladder. Letter-format multiple-choice tasks stay at chance on both.
- _Reliable benchmarks._ Benchmark families rank by DA similarly on both ladders: Spearman ρ is 0.70 [0.53, 0.88] over the 9 shared families when both use 175M and 350M proxies against 1B, and 0.54 [0.25, 0.75] over 10 shared families against our 1.7B reference at similar size ratios. Against 1B, HellaSwag and ARC are among the 3 most reliable families on both ladders, and XNLI and XCOPA among the 3 least.
- _Level._ The English-share decision is ranked more reliably than our ladder's decisions (0.66–0.72 against 0.51–0.57). Its configurations differ pairwise by a median 1.8–2.2 seed standard deviations (175M–1B), against 1.2–1.5 on our ladder. This matches our finding that decisions which clearly matter at the reference are ranked better, and that reliability depends on the design choice.

## C1. LLM reformulation

**Context.** R1 asks for a systematic check that the LLM reformulation preserves question meaning across languages, beyond our manual inspection of 6 languages.

**Key points.**

- Setup: Claude Sonnet 5.5 compares 30 random Gemini rewrites per language with their originals, in all 59 Belebele and 43 INCLUDE languages we rewrote with the LLM (3,060 items), blind to the correct answer.
- Scores: 0 (meaning or answer changed), 1 (minor change, same answer), 2 (same meaning).
- Judge validation: all 102 unchanged control items score 2. Of 306 deliberately broken items, 290 score 0 and 300 score below 2.
- Finding: 1.3% [0.9, 1.8] of rewrites change meaning (41 items).
- Finding: removing all 78 items scored 0 (the 41 meaning changes plus 37 options that refer to other options) changes the DA of the rewritten tasks by −0.004 to +0.001 (90M–1B proxies).

**Short response.**

R1 asks for a systematic check that the LLM reformulation of benchmark items preserves meaning. In this reformulation, an LLM rewrites each letter-format question and its options as declarative statements, so that models are scored on the answer text instead of the option letter. We run a new check over all 59 Belebele and 43 INCLUDE languages we rewrote with an LLM (Gemini). We have Claude Sonnet 5.5 compare 30 random Gemini-reformulated items per language with their originals. Blind to the correct answer, Claude scores each pair 0 (meaning or answer changed, or an option that refers to other options), 1 (minor change, same answer) or 2 (same meaning). Claude catches 300/306 control items, which we deliberately broke (passage removed, correct option replaced, question cut). It scores all 102 unchanged controls as same meaning. It finds a meaning change in only 1.3% [0.9, 1.8] of reformulated items. Removing every item Claude scores 0 changes the DA of the rewritten tasks by −0.004 to +0.001 (with 90M–1B proxies).

**Detailed response.**

We run a new check over all 59 Belebele and 43 INCLUDE languages we rewrote with the LLM. We have Claude Sonnet 5.5 compare 30 random Gemini-reformulated items per language with their originals. Blind to the correct answer, it scores each pair 0 (meaning or answer changed), 1 (minor change, same answer) or 2 (same meaning). Of 306 control items with known defects (passage removed, correct option replaced, question cut), it scores 290 as changed in meaning and 300 as changed at all. It scores all 102 unchanged controls as same meaning, and finds a meaning change in only 1.3% [0.9, 1.8] of reformulated items. Removing all 78 items it scores 0 (the 41 meaning changes plus 37 options such as "all of the above" that refer to other options) changes the DA of the rewritten tasks by −0.004 to +0.001 (90M–1B proxies).

## W3. 3B configurations

**Context.** R1 points out that Table 3 and Appendix E.6 list different 3B configurations and asks which ones were used.

**Key points.**

- The 6 3B configurations: scheme A at 8, 15, 30 and 50 languages, scheme B at 8 and 15 languages, deep, one seed.
- Appendix E.6 is correct, Table 3 is wrong.

**Short response.** Appendix E.6 is correct: the 6 configurations trained to 3B are scheme A (languages chosen by corpus size) at 8, 15, 30 and 50 languages and scheme B (languages chosen for diverse scripts and families) at 8 and 15 languages, all with the deep architecture and one seed. Table 3 wrongly lists scheme B at 30 languages, a configuration dropped before training, and omits scheme A at 50 languages. We'll fix Table 3.

## Changes

- Introduction: a motivating sentence on the practical cost of proxy decisions, with the literature above.
- New appendix on generalisation: the 3B matched-ratio comparison, the reliable benchmarks scored at 3B, the 11 public models, and the English-share ladder replication.
- New appendix on the LLM reformulation: the judge's prompt, annotations and per-language tables.
- W3: correct the 3B configurations in Table 3 to match Appendix E.6.

# Reviewer 2: LHi5

- Confidence: 4 = Quite sure
- Soundness: 4 = Strong
- Excitement: 3.5
- Overall Assessment: 3 = Findings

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

# R2 Answers (short: 4329 chars, full: 17377 chars)

We thank R2 for finding the question important and practical (S1), our 218-model ladder a useful resource (S2) and our results on answer formats and BPB-based scoring directly relevant for small-scale ablations (S3).

## W1. Reference noise

**Context.** R2 suggests checking how much of the low agreement comes from noise in the single-seed 1.7B reference, noting that agreement improves when the reference separates 2 choices by more than 2 seed SDs.

**Key points.**

- Definitions:
  - DA: the share of decisions (2 configurations compared on one task) on which a small proxy and the 1.7B reference prefer the same configuration.
  - Seed SD: the standard deviation of the score difference between 2 runs that differ only in seed.
- Setup:
  - DA is binned by the reference gap of each decision, in seed SDs (90M–1B proxies against 1.7B, accuracy).
  - 5-fold item noise: for each decision, the standard error (SE) of the 1.7B score difference across 5 folds of the benchmark's items, derived from the k-fold noise we use for the surrogates, applied to the paired item differences. It's available for 475 of 560 accuracy tasks (those with item-level 1.7B scores) and, since the swiglu, muon and FineWeb 1.7B runs have no item-level scores, for 67% of single-axis and 50% of all accuracy decisions.
  - We pretrain a separate 36-model ladder (175M–600M proxies, 1B reference, 30/60/90% English) with 3 seeds per configuration.
- Assumptions:
  - Reference noise matters only when it can flip which configuration the reference prefers, so on close pairs.
  - The item-noise ceiling treats each observed 1.7B gap as the true gap plus normally distributed item noise, independent of the proxy (the proxy sees the same items, so this may overstate the share it explains).
- Verified findings:
  - On accuracy, DA is at chance (0.48–0.51) below 1 seed SD and 0.71–0.84 above 3 seed SDs.
  - Two thirds of accuracy decisions (62–67%) fall below 1 seed SD.
  - In 5-fold item SEs, single-axis accuracy DA is 0.46 [0.44, 0.49] below 1 SE (ties, 11% of this bin, count as misses; 0.51 counted as half), 0.53 at 1–2, 0.59 at 2–3 and 0.74 [0.64, 0.82] above 3 (all pairs: 0.80 [0.73, 0.86]).
  - Half of the accuracy decisions (49–53%) fall below 1 item SE.
  - Item noise alone caps the DA of a perfect proxy at about 0.72 (single-axis) and 0.76 (all pairs), so under this model it explains about 60% (58–63%) of the gap between DA (ties counted as half) and 1.
  - On accuracy, item noise is somewhat smaller than, but comparable to, seed noise (median ratio 0.84). On bBPB it's much smaller (0.12), so bBPB disagreement is mostly not an item-sampling effect (item noise explains about 15–18% of it).
  - Averaging 3 seeds of proxy and reference raises DA by +0.07 [0.03, 0.12] at 175M and +0.11 [0.04, 0.19] at 600M, not detectably at 350M (+0.02 [−0.07, +0.10]).
  - Averaging the reference's seeds alone gives +0.03 [−0.01, +0.07] at 175M, +0.02 [−0.03, +0.08] at 350M and +0.06 [0.00, 0.12] at 600M.

**Short response.**

The reviewer suggests checking how much of the low agreement comes from noise in the single-seed 1.7B reference, a risk we mention in our Limitations section. We measure ranking agreement with decision accuracy (DA, Heineman et al., 2025). DA is the share of decisions (2 configurations, i.e. pretraining setups, compared on one task) on which a small proxy model and the 1.7B reference model prefer the same configuration. Reference noise matters when it changes which configuration the reference prefers. We estimate the effect of reference noise in 2 ways.

As the reviewer notes, the paper reports higher ranking agreement on pairs the reference separates by more than 2 seed SDs (§5). A seed SD is the standard deviation of the score difference between 2 runs that differ only in seed. Expanding on that analysis, we find that DA rises steadily with the reference's score gap, i.e. how far apart the 1.7B reference scores the 2 configurations, in seed SDs. On tasks scored by accuracy, DA is at chance (0.48–0.51, a coin flip) below 1 seed SD and reaches 0.71–0.84 above 3 seed SDs.
So proxies mostly fail on decisions that are not clear at the reference size, and mostly succeed when a design choice is clear at the reference size.

We also measure the reference's noise based on how consistently it scores on benchmark subsets. For each decision, we compute the difference between the 2 configurations' 1.7B scores on every benchmark item, and the standard error of the mean of these differences over the items. This standard error measures how much the gap would change with another sample of items. On tasks scored by accuracy, DA again rises from around chance below 1 standard error to 0.74–0.80 above 3 standard errors.

**Detailed response.**

Each **configuration** is one pretraining setup; a **decision** compares two configurations on one task. **Decision accuracy (DA)** is the share of decisions on which a small proxy and the 1.7B reference prefer the same configuration. A **seed SD** is the standard deviation of score differences between runs that differ only in seed. R2 suggests checking how much of the low agreement comes from noise in the single-seed 1.7B reference. Our Limitations section named this risk, and new analyses quantify it. Reference noise matters only through one mechanism: it can flip which configuration the reference prefers. That can only happen when the two configurations are close at 1.7B, so the question is how much of the disagreement sits on such close pairs.

**DA by reference gap.** As R2 notes, the paper reports higher agreement on pairs the reference separates by more than 2 seed SDs. Finer bins show that DA rises steadily with this gap. On accuracy, it's at chance (0.48–0.51) below 1 seed SD, where a reseeded reference could easily prefer the other configuration, and reaches 0.71–0.84 above 3 seed SDs, where it couldn't. Two thirds of accuracy decisions (62–67%) fall below 1 seed SD. So proxies mostly fail on decisions the reference itself can't make reliably, and mostly succeed when a design choice clearly matters at 1.7B.

**Reference noise from the benchmark items (5-fold).** Instead of extrapolating seed noise to 1.7B, we measure the noise of each 1.7B decision directly from its items. For each decision we split the benchmark's items into 5 folds and compute the standard error (SE) of the 1.7B score difference across folds, derived from the k-fold noise we already use for the surrogates and applied to the paired item differences. It measures how much the reference's preference would change with another sample of benchmark items. DA rises steadily with the 1.7B gap in these units: on single-axis accuracy decisions it's 0.46 [0.44, 0.49] below 1 SE (ties, 11% of this bin, count as misses, 0.51 if counted as half), 0.53 between 1 and 2, 0.59 between 2 and 3 and 0.74 [0.64, 0.82] above 3 (0.80 [0.73, 0.86] on all pairs), with the same rise at every proxy size. Half of the accuracy decisions (49–53%) fall below 1 SE. Treating each observed gap as the true gap plus item noise independent of the proxy, a perfect proxy would reach a DA of only about 0.72 (single-axis) or 0.76 (all pairs), so item noise alone explains about 60% (58–63%) of the gap between DA (ties counted as half) and 1. Since the proxy is scored on the same items, this may overstate the share. On accuracy, item noise is somewhat smaller than, but comparable to, seed noise (median ratio 0.84), and the reference carries both. On bBPB it's much smaller (0.12), so bBPB disagreement comes mostly from seed noise or from real ranking changes between scales (item noise explains about 15–18% of it). This analysis covers 475 of the 560 accuracy tasks, those with item-level 1.7B scores, and 67% of single-axis and 50% of all accuracy decisions, since the swiglu, muon and FineWeb 1.7B runs have no item-level scores.

**3 seeds per configuration.** We pretrain a separate 36-model ladder, not in the paper, with 3 seeds per configuration (175M, 350M and 600M proxies, 1B reference, 30%, 60% or 90% English). On its English-share decision, averaging the 3 seeds of both proxy and reference raises DA at 175M (+0.07 [0.03, 0.12]) and 600M (+0.11 [0.04, 0.19]), though not detectably at 350M (+0.02 [−0.07, +0.10]). Averaging the reference's seeds alone gives +0.03 [−0.01, +0.07] at 175M, +0.02 [−0.03, +0.08] at 350M and +0.06 [0.00, 0.12] at 600M. Reducing seed noise thus makes small-scale decisions more reliable, and at 175M and 600M the reference alone gives about half of that gain, detectable only at 600M.

## W2. Surrogate English-only control

**Context.** The reviewer asks for an English-only control to separate the effect of multilinguality on surrogates of DA (statistics computed from proxy runs alone) from single seeds, few configuration pairs and a small reference.

**Key points.**

- Definitions:
  - A surrogate is a statistic computed from proxy runs alone to predict DA (e.g. SNR, early-checkpoint agreement).
  - ρ is the Spearman correlation between a surrogate and DA over (task, proxy) rows.
- Setup:
  - Figure 4's population is unchanged (full ladder, 90M–1B proxies, 1.7B reference, the same pairs and gate).
  - It is split by the language of the benchmark.
  - Intervals come from a paired family bootstrap.
  - The cleanest comparison uses the 14 benchmarks that exist in English and in other languages.
- Assumption: this control varies the benchmark language, not the training language.
- Verified findings:
  - On the shared benchmarks, SNR ρ is 0.62 on English and 0.62 on non-English tasks (−0.01 [−0.19, +0.16]). No difference of the 8 Figure 4 surrogates excludes 0.
  - All 22 SNR definitions of the appendix, same rows and bootstrap: on the shared benchmarks 18 show no detectable difference (including the 3 strongest: relative dispersion 0.63 against 0.56, relative std 0.62 against 0.62, relative mean pairwise distance 0.59 against 0.63), 3 are worse in English (IQR, MAD, quartile deviation) and 1 is better in English (projection, −0.10 in the other languages). Over all benchmarks, 10 are worse in English and 1 is better (projection).
  - Over all benchmarks, English is, if anything, lower (−0.16 [−0.32, +0.04], an interval that includes 0), driven by English-only benchmarks such as BBH.

**Short response.**

Surrogates are statistics computed from proxy runs alone to predict DA. Our paper tests whether surrogates predict DA on our ladder: 22 definitions of the signal-to-noise ratio (SNR, Heineman et al., 2025), which compares how far apart models score with how much scores vary (appendix), and the other surrogates of Figure 4, such as checkpoint noise, the score variation over the last training checkpoints, and the fit of a scaling law, how well scores follow a scaling trend. We now repeat this analysis on English benchmarks only. On the 14 benchmarks that are available both in English and other languages, the surrogates predict DA no worse in English than in the other languages, with few exceptions. For example, the SNR of Heineman et al. (2025) reaches a Spearman correlation ρ with DA of 0.62 on both English and non-English tasks (a rank correlation, where 1 means the surrogate orders the (task, proxy size) rows exactly as DA does). Of the 22 SNR definitions, 18 show no detectable difference, including the 3 strongest. 3 are detectably worse in English, and only 1 is detectably better in English, a definition that barely predicts DA in the other languages (ρ = −0.10). None of the other surrogates of Figure 4 shows a detectable difference.
Over all benchmarks, English isn't better either, mainly because the DA of English-only benchmarks such as BBH is predicted worst.
We also restrict the analysis to the benchmarks commonly used in model development, the same set as in our appendix on which English tasks scale predictably: ARC easy and challenge, HellaSwag, OpenBookQA, and the cloze forms of MMLU, Global-MMLU, Belebele and CommonsenseQA, which score the text of each answer option instead of its letter. There, the result holds for the strongest surrogates. The SNR of Heineman et al. (2025) reaches ρ = 0.53 on English and 0.61 on non-English tasks, the other 2 relative-spread SNR definitions are equally close (0.57 against 0.61 and 0.50 against 0.57), and early-checkpoint agreement (agreement of an early checkpoint with the final one) reaches 0.51 and 0.60. Across all 22 SNR definitions, 9 show no detectable difference and 8 are worse in English. The 5 that are better in English (the 4 discrepancy-based definitions and projection) predict DA poorly in the other languages (ρ between −0.08 and 0.29). This restriction rests on only 8 English tasks.

**Detailed response.**

We repeat the surrogate analysis of Figure 4 on English benchmarks only: the same 8 surrogates (not only SNR), the same DA and all models of the full ladder, multilingual ones included. Only the set of benchmarks we rank changes. ρ denotes the Spearman correlation between a surrogate and DA over (task, proxy) rows.

**How.** We keep the setup of Figure 4 unchanged: the full ladder (English-only and multilingual models), the same 90M–1B proxies, the same 1.7B reference, the same pairs and the same above-chance filter. For every task and proxy we have the task's DA and the value of each of the 8 surrogates of Figure 4 (SNR in 3 variants, signal alone, noise alone, agreement of an early checkpoint with the final one, margin above chance, and the fit of a scaling law). We then compute the Spearman correlation ρ between each surrogate and DA over the English tasks only, and separately over the non-English tasks only. Only the set of tasks changes. The intervals resample whole benchmark families, so English and non-English tasks of the same benchmark move together and their difference gets a paired interval. The cleanest comparison uses the 14 benchmarks that exist in English and in other languages, which holds the benchmark fixed and changes only the language.

**Findings.** This control holds the models fixed and changes only the language of the benchmark.

- _On the same benchmarks, we detect no difference between English and other languages._ On the 14 benchmarks that exist in both, SNR (Heineman et al., 2025) reaches ρ = 0.62 on English and 0.62 on non-English tasks (difference −0.01 [−0.19, +0.16]), and early-checkpoint agreement 0.57 against 0.60 (−0.03 [−0.28, +0.21]). None of the 8 differences is distinguishable from 0. With only 15 English tasks, differences up to about 0.2 for SNR and 0.3 for early-checkpoint agreement can't be excluded. So the language of the benchmark isn't what limits the surrogates.
- _The 22 SNR definitions agree._ We repeat the comparison for all 22 SNR definitions of our appendix, on the same rows and with the same paired family bootstrap. On the 14 shared benchmarks, 18 definitions show no detectable difference, including the 3 relative-spread definitions that predict DA best (relative dispersion 0.63 on English against 0.56, relative standard deviation 0.62 against 0.62, relative mean pairwise distance 0.59 against 0.63). 3 robust-spread definitions (interquartile range, median absolute deviation, quartile deviation) are worse in English, and only the projection definition is better in English, where it reaches 0.26 against −0.10 in the other languages, so it barely predicts DA there. Over all benchmarks, 10 definitions are worse in English and the same 1 is better.
- _The commonly used benchmarks._ Restricted to ARC (easy and challenge), HellaSwag, OpenBookQA and the cloze forms of MMLU, Global-MMLU, Belebele and CommonsenseQA (8 English tasks, 7 families), SNR reaches 0.53 on English against 0.61 on non-English tasks (−0.08 [−0.32, +0.12]) and early-checkpoint agreement 0.51 against 0.60 (−0.09 [−0.31, +0.20]). Of the 22 SNR definitions, 9 show no detectable difference, including the 3 relative-spread ones (relative mean pairwise distance 0.57 against 0.61, relative std 0.53 against 0.61, relative dispersion 0.50 against 0.57), 8 are worse in English, and 5 are better in English: the 4 discrepancy-based definitions (0.55–0.67 against 0.22–0.29) and projection (0.20 against −0.08). These 5 predict DA poorly in the other languages, and their intervals are wide (upper bounds up to 0.98).
- _Over all benchmarks, English isn't better either._ With every benchmark included, English is, if anything, lower (SNR 0.42 against 0.58, −0.16 [−0.32, +0.04], an interval that includes 0), mainly because English-only benchmarks such as BBH are predicted worst (0.31). In English, as in Figure 4, SNR and early-checkpoint agreement are among the strongest surrogates, and signal alone and margin above chance are the weakest.

We'll therefore revise the paper's claim that surrogates from monolingual work don't transfer to our multilingual ladder (Introduction and §6): their moderate correlation (about 0.6) isn't specific to multilingual benchmarks.

## Changes

- Introduction and §6: surrogates predict DA moderately, with no detectable difference between English and other languages.
- §5: DA by reference gap.
- New appendix on reference noise: DA by reference gap, the 5-fold item-noise analysis and the 3-seed tests.
- New appendix on the English-only control: the full surrogate table.
- End the sentence at L381–382 after "Figure 7.".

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

- W1. My primary concern is the generalizability of the findings to genuinely large-scale multilingual pretraining. Although the authors conduct an extensive set of experiments, the largest reference model is 1.7B parameters, with only a limited subset of configurations extended to 3B. it's therefore unclear whether the observed ranking instability would persist at substantially larger scales.

## Questions

- Q1. How confident are the authors that the observed decision-reliability patterns generalize beyond the 3B reference scale to contemporary large multilingual LLMs?
- Q2. Can the authors quantify the practical performance regret associated with making incorrect pretraining decisions using smaller proxy models?
- Q3. How sensitive are the findings to multilingual benchmark coverage, particularly for low-resource languages?

## Reproducibility

- Reproducibility: 3 = They could reproduce the results with some difficulty. The settings of parameters are underspecified or subjectively determined, and/or the training/evaluation data are not widely available.
- Datasets: 1 = No usable datasets submitted.
- Software: 1 = No usable software released.

# R3 Answer (short: 1620 chars, full: 5761 chars)

We thank R3 for highlighting the importance of the problem, the extensive study of 218 models in up to 50 languages, the thorough evaluation and the value of our negative findings.

## W1 and Q1. Size generalization

Do not boder answering this, I will copy the R1 answer.

## Q2. Cost of wrong decisions

Do not boder answering this, I will copy the R1 answer.

## Q3. Sensitivity to low-resource languages

**Context.** The reviewer asks how sensitive our findings are to benchmark coverage, especially for low-resource languages.

**Key points.**

- Setup:
  - Coverage: the number of benchmarks with an accuracy task in a language, counting format variants separately and reformulations once.
  - Low group: 11 languages with ≤6 benchmarks. High group: 11 languages with ≥13.
  - Both groups are read on the same decisions: the 4 single-axis pairs among the 50-language configurations, which train every language.
  - Intervals use a 2-way bootstrap over languages and configuration families.
- Assumptions:
  - Coverage and training data go together here (the low group is mostly lowest-resource), so the 2 can't be separated.
  - The power is low: differences below ~0.25 go undetected.
- Verified findings:
  - At 1B (accuracy), DA is 0.49 in the low group and 0.58 in the high group (+0.09 [−0.08, +0.23]).
  - On accuracy, every split and proxy size gives an interval that includes 0. On bBPB, the most extreme split (only 3 languages on the low side) goes the other way.
  - On the shared benchmarks at 1B, the gap is +0.03 per task and +0.10 per benchmark, with intervals that include 0.

**Short response.**

The reviewer asks how sensitive our findings are to benchmark coverage, especially for low-resource languages. We searched every multilingual benchmark implemented in lm-evaluation-harness or lighteval, 2 common evaluation frameworks. Still, coverage, the number of benchmarks with an accuracy-scored task in a language, varies: the median of the 50 languages we train on has 9 benchmarks, from 1 (Bosnian) to 31 (English).

For low-resource languages, we assess whether benchmark scarcity affects our findings through a new analysis. We measure decision accuracy (DA), the share of decisions between 2 pretraining configurations on which a small proxy model and the 1.7B reference model prefer the same configuration. We compare DA between the 11 languages with the fewest benchmarks (the low-coverage group, ≤6: Albanian, Azerbaijani, Bosnian, Czech, Georgian, Kazakh, Latvian, Malay, Norwegian, Slovenian and Thai) and the 11 with the most (the high-coverage group, ≥13: Arabic, Chinese, English, French, German, Hindi, Italian, Portuguese, Russian, Spanish and Vietnamese). Both groups are read on the same 4 pairs of configurations, all trained on the 50 languages, so every language is trained in both configurations of each pair. Languages with few benchmarks show no detectable drop in DA. With 1B proxies, DA is 0.49 in the low-coverage group against 0.58 in the high-coverage group, and with 600M proxies we observe no difference.

**Detailed response.**

Here, **coverage** is the number of benchmarks with an accuracy task in a language, counting format variants separately and reformulations once. We compare 11 languages with at most 6 such benchmarks against 11 with at least 13.

We considered 95 benchmarks (reformulated variants counted separately), including language-specific suites screened to raise low-resource coverage, but most low-resource benchmarks stayed at chance at 1B–1.7B and couldn't be used. Coverage still varies a lot: the median trained language has 9 benchmarks, from 1 (Bosnian) to 31 (English).

**How.** We count, for each of the 50 trained languages, the benchmarks with an accuracy task in that language. We split the languages into the 11 with the fewest benchmarks (≤6: Azerbaijani, Bosnian, Czech, Georgian, Kazakh, Latvian, Malay, Norwegian, Slovenian, Albanian, Thai) and the 11 with the most (≥13: Arabic, Chinese, English, French, German, Hindi, Italian, Portuguese, Russian, Spanish, Vietnamese). We compare their DA on exactly the same decisions: the 4 pairs among the 50-language configurations, which train every language (deep against shallow with temperature 1 and with temperature 3, and temperature 1 against 3 for the deep and for the shallow models), read with every proxy against its 1.7B reference. The intervals resample both languages and configurations.

**Findings.**

- _Languages with few benchmarks show no detectable drop in DA._ With 1B proxies on accuracy, DA is 0.49 [0.40, 0.64] in the low-coverage group and 0.58 [0.49, 0.70] in the high-coverage group (difference +0.09 [−0.08, +0.23]). It's −0.02 [−0.14, +0.10] with 600M proxies, and +0.07 [−0.06, +0.17] with a different split (≤8 against ≥10 benchmarks, 24 and 19 languages). Every accuracy interval includes 0. On bBPB, the most extreme split (≤3 against ≥15 benchmarks, only 3 languages on the low side) goes the other way.
- _Holding the benchmark fixed doesn't reveal a clear gap either._ Restricted to the benchmarks both groups have (Belebele, INCLUDE, Global-MMLU and other multilingual suites), at 1B the difference is +0.03 when every task counts equally and +0.10 when every benchmark counts equally (both about +0.02 at 90M), with intervals that include 0. The data can't tell whether the remaining gap comes from the benchmarks or from the languages.

## Changes

- Introduction: a motivating sentence on the practical cost of proxy decisions, with the literature above.
- New appendix on generalisation: the 3B matched-ratio comparison, the reliable benchmarks scored at 3B and the 11 public models.
- New appendix on benchmark coverage: the per-language counts and the coverage-group comparison.
