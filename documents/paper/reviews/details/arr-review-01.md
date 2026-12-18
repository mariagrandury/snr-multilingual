# Reviewer Uas1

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
Knowledge Of Or Educated Guess At Author Identity: No, I do not have even an educated guess about author identity
Publication Ethics Policy Compliance: I did not use any generative AI tools for this review
