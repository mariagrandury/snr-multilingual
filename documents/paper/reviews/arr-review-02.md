# Review LHi5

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
Knowledge Of Or Educated Guess At Author Identity: No, I do not have even an educated guess about author identity
Publication Ethics Policy Compliance: I did not use any generative AI tools for this review
