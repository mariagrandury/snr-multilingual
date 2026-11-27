# How to write a rebuttal

*EPFL NLP Lab*

**What is a rebuttal?** A rebuttal is a response to the reviewers of your paper after they have provided feedback on your submission. However, despite being addressed to the reviewers, the rebuttal is a document that will also be read by the **area chair/editor**, the person who makes the ACCEPT / REJECT recommendation for the paper. This means our response must speak to the area chair more than any individual reviewer.

### Process of writing a good rebuttal

**Move past your first impressions:** Getting reviews back can be *rough*. A piece of work that you’ve put a lot of effort into may have gotten negative feedback. You may be thinking: 

* The reviewers used AI to generate the review (probable)  
* The reviewers just didn’t understand your work (possible)   
* The reviewers are idiots (probably not)  
* The reviewers were unfair (maybe)

Let’s move past this stage as quickly as possible. Take a day to process the disappointment; vent to me or a labmate; write out an angry response (that you then discard). All these are great\! But when it comes time to write the rebuttal, we should be dispassionate.

**Copy the reviews to a Google Doc:** Set up a Google Doc and copy each review listed in its original form into this doc. Next, for each reviewer, make a list of their listed strengths and weaknesses, no matter how small. Make a list of the questions they ask as well. 

**Write an initial draft:** Write an initial draft response to each reviewer’s concerns (i.e., a paragraph under each listed weakness). Don’t worry about the word count or hashing out a perfect response. Just get the arguments against their point into the draft. Make sure to contextualize each weakness the reviewer listed (more on this below). Also, provide an answer to each question.

**Make a list of experiments you could (or should) run:** As you craft your response, consider the experiments you could run to satisfy / rebut the reviewers’ concerns. Make a checklist of these experiments (in the Google Doc) and why they address the reviewer’s concern. If an experiment would strengthen your response, get it running. It might take some time to finish.

**Aggregate responses to common questions by the reviewers.** Reviewers often list the same weakness, so consolidate responses to common reviewer concerns and draft an additional *general* response that will be addressed to the reviewers (and AC) jointly. It’s important to do this because concerns that multiple reviewers have are likely the most important ones to address. These will also help you focus your response (and prioritize experiments). This is also an implicit signal to the AC about which concerns you think are the most important. 

**Get Feedback:** Talk to me about your rebuttal. Talk to colleagues on the project about it.

**Revise:** Once your thoughts are on paper, you’ve started running experiments, and you’ve gotten feedback, start writing your final draft. Fine-tune your arguments to make them more convincing. Introduce results from experiments as they come in. Make sure to state explicitly that these are new results. We want the AC / reviewer to know we put effort into running these.

**Cut:** Shorten the response. Which arguments can be more concise? Which points should we leave out? It’s fine to not address every single point in a rebuttal, particularly if there are space limitations. However, we should add a summary sentence at the end of the rebuttal saying that all other concerns will be addressed in the camera-ready (which often gets an extra page). 

Even if there is no response limit, we should try to limit the cognitive load on the area chair and the reviewer. They probably won’t read a 10k word rebuttal as closely. Also, ”long rebuttal \== lots of problems with original paper” is an easy cognitive shortcut for ACs to make.

### 

### Core considerations:

**Provide context for any point you make in your rebuttal:** We are writing a response to the AREA CHAIR**.** We should assume they have not (and possibly, will not) read our paper. Consequently, it is important that when responding*,* **we provide context by summarizing the issue raised by the reviewer.** This serves three purposes. 

**First**, it’s worth repeating: we should *always* assume the area chair hasn’t read our paper. Providing this context saves them the effort of figuring out what the reviewer’s point was, and how our response addresses it. **Second**, at least two weeks have gone by since the reviewer submitted their review. They probably do not clearly remember each issue they had with our paper. Contextualization saves them the effort of figuring out why they listed this is an issue. Any time we can reduce the cognitive load on our evaluators, we should.

Finally, **re-stating the problem lets us contextualize it in such a way that our response is stronger**. Remember, the AC doesn’t know why this is a concern and the reviewer doesn’t remember why this was a concern. Re-frame the problem in such a way that you can provide a stronger response\! As long as they don’t disagree with the framing, both the AC and reviewer are more likely to accept the arguments in your response. The reviewer may even think your framing is better than the way they initially described the problem\!

**Do new experiments, provide facts:** We make the rebuttal stronger by providing evidence in the form of references, facts, and numbers (run new experiments, include new figures, etc.) to support the arguments in our rebuttal. 

It is completely fair to include new material in the rebuttal. The goal is to make our rebuttal arguments stronger, and show that we know *much* more about the topic than the reviewers. Some conferences will instruct you not to include new information in the rebuttal. **Ignore this.** At best, the reviewers (and AC) won’t care about this instruction and reward you for running new experiments. At worst, the new experiments will be ignored, and, if the paper is rejected, you have new content for a re-submission. **Noone will penalize you for running new experiments and reporting their results. It is typically the best way to change a reviewer’s mind.**

**Answer questions confidently:** When you answer the question, give a confident answer.  That way, you signal to the area chair that you resolved the question. At the end, mention how we will fix the issue (if there’s an issue to be fixed) and what additional material we are going to include in the paper to do so (see more about this below). Avoid philosophical debates as much as possible. The statements we make should be backed up by results or by references. 

**Answer questions holistically:** Give high level answers, rather than precise quick answers. For example, a reviewer may ask “What was the value of hyperparameter C?” The reviewer probably doesn’t care about the specific value, but wants to know that you’ve thought about its effect. So, a bad way to answer is  “C=0.2”. A good answer would be “We tuned the value of C on the validation set and found that C=0.2 gives the best performance. However, we observed that the precise value of C does not have a big impact on the performance of our method”. 

We want to give precise, factual answers, but also want to show we thought about the problem (e.g., we did not set the value arbitrarily). Also, doing it this way is more likely to implicitly address bigger potential concerns the reviewer may have had (e.g., this value could have a big impact on our results).

**Understand the expectations / limitations:** Different conferences have different rebuttal formats. Some conferences give you a character-limited text box where you’re limited to \< N characters. Others, allow you a single PDF page with greater formatting options. Finally, some have no limitations (e.g., ICLR). 

The venue will affect how many points you can address (and how to address them). If you’re limited by space, group reviewer concerns by topic, and select the most salient ones to address. Try to think like a reviewer: *which of these comments is what actually bothers them?* These are the points we must make sure to address\! Also, think of the load on the reviewers. **We shouldn’t sacrifice clarity for brevity, but we should keep responses crisp and to-the-point.**

### Things to keep in mind

**Highlight positive comments by the reviewers:** Remember, this is a response to the Area chair too. The first thing you want them to see in the rebuttal is the GOOD things the reviewers said about your paper\! 

**Acknowledge good suggestions made by the reviewer:** If those suggestions are easy to fix, say they are fixable and will be fixed in the final version. Try to conclude each response to a point raised by a reviewer with how we are going to update the paper to make it better.

**It is fair to push back:** If a reviewer’s suggestion/question doesn’t make sense, say there is a misunderstanding and explain why their concern isn’t valid. However, think about why the reviewer is asking a question and why they might be confused. If the reviewers did not understand part of our paper, we may have explained poorly at the start and need to write it better. If that’s the case, acknowledge it and promise to clarify these issues for the final version. 

We should push back ONLY for technical disagreement. Don’t argue with reviewers about *stylistic* (“This section could be clearer”) or *material* (“The authors should discuss…”) points. In these cases, thank the reviewers for their suggestions and promise to fix whatever is fixable even if you think nothing is wrong.

**Some conventions to obey:**

1) Remember, you are really writing to the area chair / editor who has not read the paper. Your arguments should reflect that your primary audience is detached from the content  
2) Use 3rd person: “R3 asks” not “You ask”  
3) Clearly denote what is the question / concern and your answer.   
   1) Use “\>\>” or some other convention.  
4) Contextualize the concern/question carefully   
   1) Better to be verbose than too concise  
5) Answer holistically   
   1) Use full sentences  
   2) Think about the larger problem that is hinted by certain questions  
6) Empathize   
   1) Think what could have confused the reviewer.  
7) Be respectful, but also push back on technical misunderstandings  
8) Know the expectations for the conference / journal

### 

### Structure of the rebuttal

1) Introductory paragraph:  
   1) Thank the reviewer(s) for their help and suggestions, which will make the paper better  
   2) Quickly summarize (1,2 sentences) what is the main concern of the review(s).   
      1) If the reviewers says something positive about our paper, mention it as well, and use that to emphasize the strong points of your paper  
   3) Explain what we did to fix the manuscripts.   
      1) For example, we ran additional experiments which further validated the strong performance of our method; We edited the paper to clarify the points and improved the writing.  
   4) Say that based on reviewer’s feedback our paper is now even better and more understandable.  
2) Answers to specific questions one by one (or a topic of questions if responding to multiple reviewers at once):  
   1) If you are responding to several reviewers at once, then group the issues into clusters and respond to each cluster separately.   
      1) Use “\>\>” to identify clusters  
   2) Provide a full sentence description of the question.   
      1) Give enough context that somebody who has not read the paper but has skimmed the review will understand what the question/issue is.  
   3) Provide the technical answer.   
      1) Include additional experimental results, etc.   
      2) Make sure you answer in a way that an uninformed outsider will understand. For example, if you run new experiments, say “we run new experiments,” don’t just quote numbers.  
   4) Provide a high-level answer so that the meta reviewer can understand whether this is a real issue or a small fixable issue.  
   5) Conclude with how you are going to change the final version of the paper to fix the issue

### 

### 

### Miscellaneous

**Why is it important to write a strong rebuttal?** A meta-study of ACL 2018 demonstrated that papers that were able to increase even a single reviewer score had a \~50% acceptance rate at the conference, while papers that whose scores stayed the same only had an acceptance rate of \~24%. 

### Acknowledgements

Some of the content of this document was adapted from a document written by Jure Leskovec in 2019\.

### Example Rebuttals

[https\://drive.google.com/drive/folders/1fPxzXtlD4RzeWrAGW6lA31g0selsqHMp](https://drive.google.com/drive/folders/1fPxzXtlD4RzeWrAGW6lA31g0selsqHMp)

