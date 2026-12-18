# Review z9kP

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
Knowledge Of Or Educated Guess At Author Identity: No, I do not have even an educated guess about author identity
Publication Ethics Policy Compliance: I used a privacy-preserving tool exclusively for the use case(s) approved by PEC policy, such as language edits
