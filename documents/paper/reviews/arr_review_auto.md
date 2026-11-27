# ARR review: "Small Scale, Big Decisions: Evaluating Decision Reliability in Multilingual LLM Pretraining"

## Paper summary

The paper asks when evaluations of small proxy models lead to the same pretraining decisions as evaluations of larger models, in a multilingual setting. The authors train a ladder of 218 decoder-only models with the Apertus recipe: seven sizes from 90M to 3B non-embedding parameters, each trained on 100 tokens per parameter with a warmup-stable-decay schedule. Six design choices vary: the number of training languages (1 to 50), the language-selection scheme, the sampling temperature, depth, optimizer and activation. Most configurations use one seed; a few have replicate seeds at 175M, 600M and 1B. Every run is evaluated at twelve checkpoints, on held-out bits-per-byte (BPB) in 50 languages and on benchmark–language tasks (938 analysed), scored by accuracy and by the bits-per-byte of the gold answer (bBPB). Letter-format benchmarks are also rewritten as cloze items, with rules (RF) or with an LLM (LLM-RF).

The analysis has three parts. The first is measurability: a one-sided Wilson test decides whether a model is above chance on a task. Letter-format benchmarks rarely pass up to 1.7B, while their cloze versions pass in most languages, and passing depends on model size and on the tokens seen of the task's language. The second is agreement: decision accuracy (DA) compares the ranking of design variants at a proxy (a smaller model or an earlier checkpoint) with the ranking of the final 1.7B models or of the same model's final checkpoint. Agreement across sizes is modest, depends on the design axis, rises during training and does not improve with a 3B reference. Against the 1.7B accuracy, bBPB at the proxy agrees more often than accuracy at the proxy, most at the smallest sizes. The third is anticipation: statistics computed on the proxy alone (SNR variants, scaling-fit R², margin above chance, early-checkpoint agreement) correlate only moderately with DA.

The stated contributions are an open model ladder with its measurements, a per-benchmark guide with token thresholds, and recommendations on task filtering, reformulation and scoring.

## Paper summary (summarized)

The paper studies when small multilingual pretraining ablations lead to the same decisions as larger runs. It trains 218 models from 90M to 3B parameters, varying six design choices, and evaluates twelve checkpoints per run on held-out text and on benchmark–language tasks in up to 50 languages. It finds that letter-format benchmarks stay at chance at these sizes while cloze rewrites become measurable, that rankings at small proxies often differ from the 1.7B ranking, and that proxy-only statistics predict this agreement only moderately.

## Summary of strengths

1. The question matters to anyone who runs pretraining ablations, and multilingual settings add factors, such as per-language token budgets, that English studies do not cover. The ladder is large and controlled, at a scale few groups can afford (199,200 GPU hours). The setup is documented with care: the run counts of Table 3 can be recomputed exactly, and the token budgets of Table 2 match D = 100N within 0.2%.
2. The definitions are careful. The one-sided Wilson filter is well specified, and I could reproduce the margins on p. 23 (for example 2.44 points for 900 items) and several "Margin" values of Table 7. Tie handling in DA is explicit, and the majority-class check of the chance level (p. 25) is a good addition.
3. The measurability results are solid. Rewriting the items as cloze moves Belebele, Global-MMLU and INCLUDE from 5, 1 and 3 passing languages at 1.7B to 86, 35 and 31, with paired McNemar tests (p. 25). This confirms in many more languages what OLMES (Gu et al., 2025) and FineTasks (Kydlíček et al., 2024) found for cloze versus letter formats. The per-language token view (Table 7, Figure 8) is new and useful.
4. The comparison of scoring rules is fair. The authors note that matching bBPB with its own value at 1.7B is "an easier target than the reference's accuracy" (p. 35), and then test bBPB against the reference accuracy: it is the better proxy on 57–71% of the tasks where both readings are defined, with a paired Wilcoxon test at every size, and the gain is largest at the smallest proxy.
5. Many sensitivity analyses are reported, including results that weaken the authors' own story: near-ties (Table 9), multi-axis pairs, a 3B reference (Figure 21), the split by scoring rule (Figure 17), and per-language BPB as a low-noise control. The Limitations section is candid about single seeds and benchmark coverage.
6. If released as promised, the 218 models (Apache 2.0, p. 16) and their evaluation measurements (p. 8) will be a reusable resource for multilingual scaling and evaluation research, much as DataDecide (Magnusson et al., 2025) has been for English data decisions.

## Summary of strengths (summarized)

The question is important and practical, and the controlled ladder of 218 models is a rare resource for multilingual work. The setup and the above-chance filter are carefully defined and documented. The measurability results are solid: cloze rewrites make Belebele, Global-MMLU and INCLUDE measurable in many more languages, with paired tests. The comparison of scoring rules is fair and shows that bBPB at a small proxy predicts the reference's accuracy ranking better than accuracy does. The authors report many sensitivity analyses, including results that weaken their own story.

## Summary of weaknesses

The ladder is valuable and the measurability results are solid. My concerns are about the agreement analysis and how its results are summarised. All the fixes below use runs the authors already have, and most could be reported in the response period. Points marked [*] are those where a convincing answer could change my assessment.

1. [*] The headline agreement results depend on task selection and on pooling scoring rules. Figure 3 keeps only tasks "whose median DA across proxy points reaches at least 0.66" (p. 6, l. 462–463) and pools accuracy with bBPB; its curve is almost the bBPB panel of Figure 17. On accuracy alone, DA rises from 0.56 at 90M to 0.69 at 1B (p. 35, l. 2100–2103), while the main text says agreement "shows no consistent improvement with increasing model size" (p. 7, l. 488–489). The text, the summary box on p. 7 and Appendix E.3 also give different values (59–61%, 0.51–0.56, 0.57–0.58), and the set of accuracy tasks grows with proxy size (368 to 555, Figure 20). Suggested fix: report DA per scoring rule, on all tasks that pass the filter and on a fixed set that passes at every size, for single- and multi-axis pairs, in one table with intervals and counts. Base Figure 3 and the summary boxes on it, and move the 0.66 selection to the appendix. If accuracy DA rises with size and bBPB DA does not, the paper gains a practical message: which scoring rule to trust at which proxy size.

2. [*] Low agreement is attributed to the proxies, but the noise of the reference ranking is not measured. There are no replicate seeds at 1.7B or 3B, and the 1.7B models agree with the 3B ranking on accuracy in only 0.51 of pairs (p. 35, l. 2166–2167). Table 9 shows that agreement grows with the reference gap: 48.5% for gaps of at most 0.1 points, 79.8% for gaps of 1 to 2 points (my computation from the table). The summary on p. 7 reports 0.69–0.73 for pairs separated by "more than two seed standard deviations", but the method is not described. Suggested fix: (a) estimate the seed standard deviation per task from the replicates at 175M, 600M and 1B; (b) compute DA between the seed-1904 and replicate-seed rankings, which gives a ceiling; (c) turn the seed noise into an expected ceiling for each line of Figure 3, without treating the observed gaps as true gaps; (d) report DA by standardized reference gap; (e) average the 95% and 100% checkpoints at the reference (Heineman et al., 2025); (f) describe the two-standard-deviation analysis; (g) state the conclusion relative to the ceiling. If proxies recover the clear reference decisions, this is a positive and practical result; if they do not, the main conclusion becomes much stronger.

3. [*] No uncertainty is reported for decision accuracy, and some comparisons rest on few model pairs. No DA value has an interval. Per proxy size there are four temperature pairs and three optimizer and three activation pairs (Table 3), so the claim that temperature has "higher agreement (72–75%)" (p. 7, l. 490–492) rests on four pairs. The 3B check uses nine pairs. The SNR definition is selected among 22 candidates on the same data on which it is evaluated (p. 37–38), and Figure 4 pools accuracy and bBPB tasks: the pooled 0.60 at 350M is above both per-scoring ranges given in the appendix (0.46–0.58 and 0.33–0.40; p. 39). Suggested fix: cluster-bootstrap intervals over configurations and tasks for every DA and for the differences the text interprets; pair counts per axis and size; individual pairs for the small axes; a simple model of agreement against the standardized reference gap and the axis, which would show whether the axis effect is an effect-size effect; SNR selection on half of the languages and evaluation on the other half; and Figure 4 split by scoring rule in the main text, as in Figure 20.

4. Several summary claims are broader than the evidence, and most can be fixed by rewording. (a) Tokens, format and scoring "impact decision reliability more than changes to proxy model size" (p. 2, l. 087–091): scoring is supported, but there is no DA comparison by format, and the only DA-versus-tokens analysis (Figure 18) uses BPB, where proxy size matters more. (b) "Reformulating tasks can improve evaluations' decision reliability" (p. 8, l. 622–623): only measurability is shown; please reword, or compare DA for original and reformulated items where both pass. (c) Statistics from monolingual work "do not transfer to our multilingual ladder" (p. 2, l. 099–102): no monolingual comparison is run on the ladder, and prior work measures DA on whole benchmarks, not single benchmark–language tasks; please compare English with non-English tasks, or soften. (d) "about ten times fewer tokens" at 1.7B than at 90M (p. 25, l. 1871–1873) holds for three INCLUDE variants but reverses for MMLU (Okapi) RF and MMMLU RF in Table 7. (e) The compute recommendation (p. 5, l. 416–420) rests on R² of fits with few points; a three-point fit reaches R² ≥ 0.5 by chance half of the time. Please report the points per fit and a permutation baseline. (f) "up to ρ = 0.93 for HellaSwag" (p. 8, l. 585–586) is not shown anywhere. (g) The conclusion (p. 8, l. 615–618) should be scoped to the tested recipe, token budget, reference size and unit of analysis.

5. The validity of the reformulated tasks is not established. LLM-rewritten Belebele passes in "every trained language at every size" (p. 25, l. 1827–1828), with thresholds at the smallest token counts of Table 7 (at most 440K tokens of the language for the 90M model). This points to a surface cue rather than reading comprehension. Only length is checked as a cue, and the manual review (six languages, p. 9) gives no languages, item counts or error rates. Suggested fix, all evaluation-only: report pass rates of runs on languages outside their mixture (the deep build A runs are already evaluated on every language, p. 21); score options without the passage or the question (Balepur et al., 2024); report lexical overlap between passage and options; document the manual review and release the prompt; document INCLUDE v2 and mark machine-translated benchmarks in Table 6.

6. Counts and setup descriptions contradict each other, so the populations behind the figures cannot be reconstructed. Examples: 938 analysed tasks (p. 4) against 695 in Table 6 and 933 in Appendix E.6; 52 benchmarks (p. 3) against 40 and 34 rows in Table 6; 229 discarded tasks (p. 19) against 1,488 − 938 = 550; two different screening rules on p. 19–21; Belebele "of 105 languages" (p. 5) against 94 in Table 6. Suggested fix: one accounting table or flow diagram from the 95 considered benchmarks to the population of each figure, with the rule at each step.

7. The per-benchmark guide gives only half of what contribution 2 promises, and the "how early" results overlap with the learning-rate decay. Table 7 gives above-chance thresholds, but no table gives "the counts at which we observe decision reliability" (p. 2, l. 109–112). In Figure 3b, the largest rise in agreement falls between the 80% and 90% checkpoints, in the decay phase. Suggested fix: a per-benchmark table of DA with intervals and the smallest proxy size or token count at which DA reaches a stated level; DA-ckpt split before and during the decay; checkpoint noise for SNR computed around a trend; DA on language-averaged benchmark scores, which is how practitioners usually decide.

8. The positioning does not separate what confirms prior work from what is new. bBPB is introduced with "We propose it" (p. 21, l. 1733), but Heineman et al. (2025), which the paper cites, already define and test this metric. FineTasks (Kydlíček et al., 2024) selected multilingual tasks with criteria close to this paper's, and the RF format is the cloze formulation of OLMES (Gu et al., 2025). Suggested fix: credit Heineman et al. for bBPB, and add a short paragraph stating which results confirm prior findings in 50 languages and which are new (cross-scale DA in 50 languages, per-language token thresholds, the 3B check). This would make the contribution clearer, not smaller.

What would raise my score. With points 1–3 addressed and the rewording in points 4 and 8, I would raise Soundness to 3.5 and Overall to 3.5. I would support 4 if, in addition, the noise analysis in point 2 leads to a clear statement (proxies recover the decisions above a stated noise level, or they stay well below the seed ceiling), the reformulated tasks are checked with the baselines in point 5, the counts are reconciled (point 6), and the per-benchmark guide in point 7 is added. The paper would then offer both a well-supported result and practical guidance.

## Summary of weaknesses (summarized)

The ladder is valuable and the measurability results are solid. My concerns are about the agreement analysis and how it is summarised. All suggested fixes use existing runs. Points marked [*] could change my assessment.

1. [*] The main agreement figure uses tasks selected for high agreement and pools accuracy with bBPB. On accuracy alone, agreement rises with proxy size (p. 35), which the main text denies (p. 7). Please report DA per scoring rule, on all tasks and on a fixed set, in one table that the text and boxes quote.
2. [*] Reference noise is not measured, and the 1.7B and 3B accuracy rankings agree at chance level (p. 35). Please use the replicate seeds to build a seed-to-seed ceiling, report DA by reference gap in noise units, and state the conclusion relative to that ceiling.
3. [*] No DA value has an interval, and some claims rest on three or four model pairs. Please add cluster-bootstrap intervals, pair counts, and a check of whether the design-axis differences are effect-size differences.
4. Some summary claims go beyond the evidence, for example that reformulation improves decision reliability (p. 8) and that monolingual findings do not transfer (p. 2). Please reword or add the matching analyses.
5. The reformulated items may contain a surface cue: LLM-RF Belebele passes even with less than half a million tokens of the language. Please add no-exposure and partial-input baselines.
6. Several counts contradict each other. One accounting table would resolve them.
7. The guide lacks the promised per-benchmark DA, and the checkpoint results overlap with the learning-rate decay. Please add the DA table and separate the decay phase.
8. Please credit Heineman et al. (2025) for bBPB and say which results confirm prior work.

With 1–3 addressed and the rewording in 4 and 8, I would raise my overall score to 3.5. With a clear result from the noise analysis, the baselines in 5, the accounting in 6 and the guide in 7, I would support 4.

## Comments, suggestions and typos

Related work

- Heineman et al. (2025) and Magnusson et al. (2025) are cited, but their findings most relevant to this paper are not discussed: BPB of the correct answer as a higher-SNR metric, checkpoint averaging to reduce noise, and continuous likelihood metrics as better small-scale proxies (see weaknesses 2 and 8).
- Bhagia et al. (2025), already cited for the ladder convention, predict task accuracy through an intermediate loss; this supports the bBPB results.
- Schaeffer et al. (2024), "Why has predicting downstream capabilities of frontier AI models with scale remained elusive?", explains why accuracy is harder to predict than likelihood-based scores. It is different from the cited Schaeffer et al. (2026).
- Balepur et al. (2024) on answering multiple-choice questions without the question, for the reformulation checks (weakness 5), and Artetxe et al. (2020) on translation artifacts, for the machine-translated benchmarks.

Citations and artifacts

- INCLUDE v2: the cited paper and the harness have 44 languages, and I could not find a public source for a 42-language "v2" with Marathi and Slovak. Please document it.
- LAMBADA is credited to the harness, "LAMBADA (Gao et al., 2024)" (Table 6, p. 22). Please cite Paperno et al. (2016) and say that the French, German, Italian and Spanish versions are machine-translated.
- Chen et al. (2025) is cited for "only some evaluations provide predictable development signal" (p. 2, l. 136–138), but that paper studies sub-scaling due to data density and training strategies. Schaeffer et al. (2024) would fit better.
- Used but not cited: Chinchilla (Hoffmann et al., 2022), FineWeb (Penedo et al., 2024), the original ARC (Clark et al., 2018) and HellaSwag (Zellers et al., 2019), AdamW (Loshchilov and Hutter, 2017) and the Llama-3 RoPE scaling (Grattafiori et al., 2024).
- The WSD schedule is credited to Hägele et al. (2024) (p. 16); it was introduced in MiniCPM (Hu et al., 2024), which is already in the reference list.
- Global PIQA: the cited title and author order match arXiv v2, whose title drops "Physical"; please cite v2 explicitly.
- "LM Evaluation Harness v0.4x" (p. 21, l. 1712–1713) is not a version. Please give the exact release or commit and the number of few-shot examples per task.

Responsible NLP checklist

- B1 (cite creators) is "Yes", but some artifacts are uncited or credited to the wrong source (above).
- B2 (licences) points to Appendix A, which states only the licence of the released models. Please add the licences of the corpora (FineWeb-2, FineWeb2-HQ and FineWeb: ODC-By; DCLM-Edu: CC BY 4.0), of the benchmarks, and the terms that apply to the Gemini rewrites. Belebele is CC BY-SA 4.0, so released RF and LLM-RF versions must keep that licence.
- The questions on personal information and offensive content are answered "N/A", but the Ethical considerations discuss both (p. 9, l. 681–686). "Yes" with a pointer to that section would be accurate.
- C2 and C4 (setup and packages): the harness version, few-shot counts, and the Gemini prompt and settings are missing.

Statistical presentation

- DA is "0.5 in expectation for random, tie-free rankings" (p. 32, l. 1956–1957), but a pair tied on one side counts as disagreement, so the null is below 0.5 where ties are frequent (0.46–0.50 for accuracy tasks at chance, p. 34). Please compare "close to pairwise chance" statements with a permutation null.
- A one-line citation for the Wilson interval and the McNemar test would help readers.

Presentation and formatting

- Several figures and tables are hard to read when printed: Figures 8–10 have text of about 2–3 pt at A4 size and Figure 6 about 4 pt; the point labels of Figure 2 and the legend of Figure 1 are about 3.5–4.5 pt; Tables 4, 6 and 7 are set in 6.0, 7.0 and 6.2 pt; the three summary boxes (pp. 6–8) are in 9 pt.
- Figure 3 is the main agreement figure but is computed on a selected subset (weakness 1); its caption gives the 0.66 rule, but please also say that this rule selects tasks with high agreement.
- Figure 2a is described as "for each benchmark", but it shows 11 benchmarks; TruthfulQA, discussed in the text, is not visible.
- "TruthfulQA has a median model size-fit R2 of 0.97 but ρ = −0.75" (p. 5, l. 404–405): TruthfulQA (MC2) never passes the filter (Table 7), so please name the variant that was fitted.
- The abstract speaks of "218 multilingual models"; 30 of the 218 runs are English-only (K = 1).
- The Figure 8 caption says the share above chance "rises with every decade of the language's tokens from 10M on", while the text says "from 100M tokens of the language" (p. 25).
- Table 1 lists seeds "1904 (default), 313, 64"; the text adds 28 and 1797 (p. 18). Table 8 and Appendix E.1 define "DA-target", but the appendix also uses "DA-goal" (p. 35), glossed only in passing; please use one name.
- The 600M runs agree least with 1.7B on BPB (0.74, against 0.89–0.94 at the other sizes, p. 34), and several axes dip at 600M in Figures 3a and 17. Did anything unusual happen in these runs?

Typos

- "Full results are in Figure 7 and" (p. 5, l. 381–382): unfinished sentence.
- "a strong and consistent decrease in predictability with model size" (p. 5, l. 405–406): presumably a decrease in accuracy.
- "models rarely exceeds chance" (p. 5, l. 377): "exceed".
- "No metrics computed from proxy evaluations predicts DA" (p. 8 box): "No metric ... predicts".
- "the smallest models sizes" (p. 16, l. 1399–1400): "model sizes".
- "(Figure 8.)" (p. 25, l. 1859), "benchmarks scale predictably ." (p. 28, l. 1908–1909), "accuracy. (Figure 19)." (p. 39, l. 2243), "checkpoint.." (Figure 18 caption): punctuation.

## Comments, suggestions and typos (summarized)

- Related work: please discuss the findings of Heineman et al. (2025) and Magnusson et al. (2025) that matter most here (gold-answer BPB, checkpoint averaging, likelihood metrics at small scale), and consider Schaeffer et al. (2024), Balepur et al. (2024) and Artetxe et al. (2020).
- Citations: please document INCLUDE v2, cite Paperno et al. (2016) for LAMBADA, replace Chen et al. (2025) on p. 2, add the missing citations (Chinchilla, FineWeb, ARC, HellaSwag, AdamW, Llama-3 RoPE scaling, MiniCPM for WSD), and give the exact harness version and few-shot counts.
- Checklist: please add the licences of corpora, benchmarks and Gemini rewrites (B2), and answer the personal-information and offensive-content questions with a pointer to the Ethical considerations.
- Statistics: please compare "close to chance" statements with a permutation null, since one-sided ties pull the null below 0.5.
- Presentation: several figures (1, 2, 6, 8–10) and tables (4, 6, 7) are too small to read on A4, and the summary boxes use a smaller font. Please also check the 600M dips, the TruthfulQA variant, and the typos listed in the full comments.

## Limitations and societal impact

Mostly yes. The Limitations section is candid about compute ("comparisons at 3B covering only a subset of configurations"), single seeds ("leaving our estimates of decision reliability sensitive to noise in the reference rankings"), benchmark coverage, contamination ("We do not check for benchmark contamination") and possible errors in the model-based rewrites (p. 9). The Ethical considerations discuss the compute cost, the absence of safety tuning, and the risk that "evaluation-driven decisions may favour better-represented languages and communities" (p. 9). How the single seeds and the filter affect the main claims is discussed in weaknesses 1 and 2, so I do not repeat it here. Two points are missing.

First, the paper's own recommendations could narrow which languages inform design decisions. The authors recommend filtering tasks that are not above chance, and Appendix C.2 notes that "most of the low-resource benchmarks didn't pass the above chance threshold at 1B or 1.7B and weren't included in the analysis" (p. 21). Tasks in languages with fewer training tokens also pass the filter less often (Figure 8, Table 7). A practitioner who follows the guide would therefore decide mostly on better-resourced languages, while choices such as sampling temperature or language count directly trade high-resource against low-resource languages. This is a case of under-exposure of languages (Hovy and Spruit, 2016). The paper already has a partial remedy: per-language BPB covers all 50 languages and ranks pairs most reliably (0.74–0.94, p. 7). Please list, from the grid of Figure 6, which languages drop out of the analysis at each proxy size, report DA separately for lower-resource languages where possible, and recommend per-language BPB as the signal for languages whose benchmarks do not pass the filter.

Second, the environmental cost is acknowledged but not quantified. An energy and CO2 estimate for the 199,200 GPU hours, using the GH200 hardware stated on p. 18 and the location of the cluster, would complete the Ethical considerations.

## Limitations and societal impact (summarized)

Mostly yes. The authors are candid about single seeds, compute, benchmark coverage, contamination, rewrite errors, the lack of safety tuning, and the risk that evaluation-driven decisions favour better-represented languages (p. 9). Two additions would help. First, most low-resource benchmarks did not pass the above-chance screening (p. 21), and tasks in languages with fewer training tokens pass the filter less often (Figure 8), so decisions guided by the filter would rest mostly on better-resourced languages; please list, from Figure 6, the languages that drop out at each size and recommend per-language BPB, which covers all 50 languages, as the signal for them. Second, please add an energy and CO2 estimate for the 199,200 GPU hours.

---

# Detailed review (for reference)

*Draft for María (ARR October 2026 cycle). Page numbers are PDF pages; "l." gives the margin line numbers. Quotes are literal and were checked against the text. Numbers marked "recomputed" come from the paper's own tables; numbers marked "read" were measured from the embedded figure images by pixel position against the grid lines (about ±0.01). Scripts and outputs are in `/tmp/claude-0/-home-claude/004f4c01-bb47-57d9-8fa4-b3c7e8e851a1/scratchpad/reviews/ssbd/`. An independent fact-check on 17 November 2026 confirmed the claims; its change log is `/tmp/claude-0/-home-claude/004f4c01-bb47-57d9-8fa4-b3c7e8e851a1/scratchpad/verify8/ssbd_changes.md`.*

## 1. Paper summary

The paper studies when evaluations of small proxy models give reliable decisions for larger multilingual pretraining runs. The authors pretrain a controlled ladder of 218 decoder-only models with the Apertus recipe: seven sizes (90M to 3B non-embedding parameters), each trained on D = 100N tokens with a warmup-stable-decay schedule. Six design choices vary: number of training languages (1 to 50), language-selection scheme, sampling temperature, depth, optimizer and activation. Most configurations use one seed; replicate seeds exist at 175M, 600M and 1B for a few configurations. Every run is evaluated at twelve checkpoints on held-out bits-per-byte (BPB) in 50 languages and on benchmark–language tasks (938 analysed), scored by accuracy and by the bits-per-byte of the gold answer (bBPB). Letter-format benchmarks are also rewritten as cloze items, either programmatically (RF) or with gemini-3.8-flash (LLM-RF).

The analysis has three parts:

- **Measurability (§4, App. D).** A one-sided Wilson test decides whether a configuration is above chance. Letter-format benchmarks rarely pass up to 1.7B; their cloze versions pass in most languages. Pass rates depend on model size and on the tokens seen of the task's language (Table 7 gives token thresholds per benchmark). Tasks that pass scale predictably with size and training.
- **Agreement (§5, App. E).** Decision accuracy (DA; Magnusson et al., 2025) compares the ranking of design variants at a proxy point with the ranking of the final 1.7B models (scale and target agreement) or of the same model's final checkpoint (within-model agreement). Agreement across scales is modest, depends on the design axis, rises during training, and does not improve with a 3B reference. Against the 1.7B accuracy, the proxy's bBPB agrees more often than the proxy's accuracy, most at the smallest proxies, where accuracy is closest to chance.
- **Anticipation (§6, App. F).** Statistics computed at the proxy alone (SNR variants, scaling-fit R², margin above chance, early-checkpoint agreement) correlate only moderately with DA (best ρ ≈ 0.53–0.62).

Stated contributions (p. 2, l. 105–116): an open ladder with measurements; a per-benchmark guide with token thresholds for the above-chance filter "and the counts at which we observe decision reliability"; and general recommendations on task filtering, reformulation and scoring.

## 2. Summary of strengths

- **S1. An important, practical question, studied at a scale few groups can afford.** Ablation-driven pretraining decisions are central to model development, and multilingual settings add factors (per-language token budgets, transfer) that English studies do not cover. The ladder is large and controlled: I recomputed Table 3 from its rows (32 configurations per size from 90M to 1.7B, plus 6 at 3B and 20 replicate runs, giving 218), and Table 2 is internally consistent (steps × batch × 4,096 equals D = 100N within 0.2% for all 19 rows; recomputed).
- **S2. Careful definitions.** The above-chance filter is well specified and correct: I reproduced the required margins quoted on p. 23 (9.00, 2.44, 0.74 and 0.60 points for 100, 900, about 9,000 and about 14,000 items) and several "Margin" values of Table 7 (e.g., 0.021 for ARC (MT), 0.038 for XCOPA, 0.125 for TokSuite). Tie handling in DA is explicit, and the identity 2·DA − 1 = τa + (T_both − T_one)/n (p. 32) is correct (I checked the algebra). The majority-class check of the chance level (p. 25, l. 1785–1795) is a good addition.
- **S3. Solid measurability results.** Dropping the answer letters moves Belebele, Global-MMLU and INCLUDE from 5, 1 and 3 passing languages at 1.7B to 86, 35 and 31, with paired McNemar tests ("McNemar p ≤ 5.8 × 10−8", p. 25, l. 1823). This confirms, in many more languages, what OLMES (Gu et al., 2025) and FineTasks (Kydlíček et al., 2024) reported for cloze versus letter formats, and the per-language token view (Table 7, Figure 8) is new and useful.
- **S4. A fair comparison of scoring rules.** The authors note that comparing bBPB with its own value at 1.7B is "an easier target than the reference's accuracy" (p. 35, l. 2106–2107) and then test bBPB against the reference accuracy: it is the better proxy "on 57–71% of these tasks (Wilcoxon p < 10−7 at every size)" (p. 35, l. 2113–2114). This is the right paired test for this claim.
- **S5. Many sensitivity analyses and honest reporting.** Near-ties (Table 9, Figure 13), the tie/difference categories (Figure 14), multi-axis versus single-axis pairs, a 3B reference (Figure 21) and per-language BPB as a low-noise control are all reported, including results that weaken the authors' own story (e.g., Figure 17 and Figure 20). The Limitations section is candid about single seeds and benchmark coverage.
- **S6. A promised resource.** Releasing the 218 models under Apache 2.0 (p. 16, l. 1388–1389) and the evaluation measurements (p. 8) would help work on multilingual scaling and evaluation, as the DataDecide suite (Magnusson et al., 2025) has done for English data decisions.

## 3. Summary of weaknesses

**Fatal vs fixable.** I see no fatal flaw in the experiments, and the ladder is valuable. The problems are in what the analyses show and how the results are summarised. W1–W3 concern the main agreement claims; they need re-analysis, but all of it can be done with runs and evaluations the authors already have (replicate seeds, per-item outputs, unfiltered tasks). W4, W6 and W8 mostly need rewording and reconciliation. W5 and W7 need small additional analyses. Each point ends with a concrete fix; the questions at the end are those whose answers would most change my assessment.

**W1. The headline agreement results depend on task selection and on pooling accuracy with bBPB, and the numbers given for them do not match.** *[Serious; fixable with existing data]*

- *Selection on the outcome.* Figure 3, the main agreement figure, keeps only tasks with high observed agreement: "We focus on accuracy and bBPB tasks whose median DA across proxy points reaches at least 0.66 in either model-size or training-checkpoint DA. This heuristic threshold selects tasks with higher observed ranking agreement." (p. 6, l. 462–466). The appendix adds that "a result on these tasks is conditional on that selection" (p. 32, l. 1964–1965). The main text never gives the unselected values next to Figure 3.
- *Pooling hides the accuracy trend.* Figure 3 pools accuracy and bBPB tasks. I read its "all pairs" line as 0.64, 0.61, 0.63, 0.60 and 0.64 from 90M to 1B. Figure 17, which is "Figure 3 split by scoring, on the same single-axis pairs and task selection" (p. 36), gives 0.65, 0.61, 0.63, 0.60, 0.63 for bBPB (read; within 0.011 of Figure 3a at every size) and 0.56, 0.62, 0.63, 0.62, 0.69 for accuracy (read). The appendix text confirms the accuracy trend: "On the tasks that rank reliably, accuracy agrees more with the reference at larger proxies (DA-size from 0.56 at 90M to 0.69 at 1B), while bBPB stays at 0.60–0.65 at every size (Figure 17)." (p. 35, l. 2100–2103). Figure 17's own title is "On accuracy a larger proxy decides more like the 1.7B reference, while on bBPB it does not." (p. 36). So Figure 3 essentially shows bBPB.
- *Different numbers for the same quantity.*
  - Main text: "Overall, agreement remains modest (59–61% across all pairs) and shows no consistent improvement with increasing model size." (p. 7, l. 486–489). Figure 3a, which this sentence describes, reads 0.60–0.64.
  - Summary box on the same page: accuracy is "close to pairwise chance: 0.51-0.56 at every proxy size" (p. 7, box after l. 532). The closest figure I found is Figure 16 (left, blue bars: multi-axis pairs, tasks above chance at the proxy), which I read as 0.50, 0.52, 0.51, 0.53 and 0.55. This is a different task and pair population from Figure 3, and the box does not say so.
  - Appendix E.3: "Pooled over pairs, DA-size is 0.58, 0.57, 0.58, 0.58 and 0.58 from 90M to 1B." (p. 34, l. 2089–2091), for accuracy and bBPB pooled on multi-axis pairs.
  - 3B: the main text gives "DA of 0.51–0.52" (p. 7, l. 516), the appendix "only 0.51 on accuracy" (p. 35, l. 2166–2167), and Figure 21 pools accuracy with bBPB.
- *No fixed population across sizes.* The Limitations say "we report fixed-population comparisons" (p. 9, l. 656–657), but I could not find one for accuracy DA across proxy sizes on tasks above chance (the only fixed set across sizes, in Figure 16, right, is the tasks at chance at every size). Tasks enter only when "above chance at the proxy and at 1.7B" (p. 34, l. 2083–2084), so the set of accuracy tasks grows with proxy size (from 368 at 90M to 555 at 1B, Figure 20). Part of any trend with size may come from the changing set.
- *Why it matters.* The main-text claim of "no consistent improvement with increasing model size" (p. 7, l. 488–489) and the conclusion that "increasing proxy size does not consistently resolve this problem within our ladder" (p. 8, l. 620–622) hold for bBPB but not for accuracy, the metric most developers use for ablations. Readers of the main text get the opposite message from the appendix.
- *How to fix.* All steps use evaluations the authors already have.
  1. Compute DA-size separately for each scoring rule: accuracy (letter formats that pass the filter, plus RF and LLM-RF, also shown separately), bBPB and per-language BPB.
  2. Use three task populations. (i) All tasks above chance at the proxy and at 1.7B, which is the current rule. (ii) A fixed set: the tasks above chance at every proxy size and at 1.7B, so that the same tasks enter every size. If 90M leaves too few tasks, start the fixed set at 175M and say so. (iii) The current selection (median DA ≥ 0.66), as a sensitivity analysis only.
  3. Report single-axis and multi-axis pairs separately.
  4. Put the result in one main-text table: rows for scoring rule × population × pair set, columns for the five proxy sizes, and in each cell the DA, its 95% interval (W3), and the number of tasks and pairs. The per-axis breakdown can go to the appendix.
  5. Base Figure 3a on population (ii) and move the selected version to the appendix. If space is short, the table can replace the per-axis lines of Figure 3a.
  6. Take every number in the text and in the three summary boxes from this table, and name the population in the same sentence. For example: "On accuracy, on the N tasks that pass at every size, DA-size rises from X at 90M to Y at 1B; on bBPB it stays between Z1 and Z2."
  7. If the fixed set confirms Figure 17 (accuracy DA rises with proxy size, bBPB DA does not), revise p. 7, l. 488–489 and p. 8, l. 620–622. This also gives a practical message that the paper does not state yet: which scoring rule to trust at which proxy size.

**W2. Low agreement is attributed to the proxies, but the noise of the reference ranking is not measured.** *[Serious; fixable with existing runs]*

- *Single seed at the reference.* "Every configuration trains with seed 1904. A subset of the deep scheme-A configurations also trains two replicate seeds: 64 and 313 at 175M and 600M (K ∈ {1, 2, 50}), and 28 and 1797 at 1B (K ∈ {1, 2, 30}, and scheme B at K = 30)." (p. 18, l. 1505–1509). There is no replicate at 1.7B or 3B, and "Seed replicates are never ranked against each other as design variants, every ranking compares configurations at seed 1904." (p. 32, l. 1987–1990). So no analysis estimates how well a ranking agrees with itself under a different seed.
- *An undocumented seed analysis.* The summary box on p. 7 states: "On the design-variant pairs that the 1.7B reference model separates by more than two seed standard deviations, the share ordered correctly is 0.69 to 0.73." I found no description of this analysis, and with no 1.7B replicates it is unclear where the seed standard deviation comes from. Appendix F also states that "§6 reports every intervention's effect against the seed noise" (p. 38, l. 2208–2209), but §6 contains no such analysis.
- *The reference itself is unstable on accuracy.* "the 1.7B models themselves reach only 0.51 on accuracy and 0.95 on BPB" against the 3B ranking (p. 35, l. 2166–2167). A 1.7B accuracy ranking that matches the 3B ranking at chance level means either that the true effects reverse between 1.7B and 3B, or that the accuracy differences are below the noise at both sizes. The stable BPB rankings (0.95) on the same models favour the second reading. In either case, a proxy cannot be expected to recover a ranking that the next size up does not reproduce.
- *Agreement grows with the size of the reference difference (recomputed from Table 9, p. 33).* Table 9 gives cumulative counts; the bands are: gap ≤ 0.1 points, 173 of 357 pairs agree (48.5%); 0.1–0.25, 373/625 (59.7%); 0.25–0.5, 648/967 (67.0%); 0.5–1, 975/1,319 (73.9%); 1–2, 824/1,033 (79.8%). This steady rise is what sampling noise produces. For scale: a 900-item task at 40% accuracy has a binomial standard error of 1.6 points, so an unpaired difference between two models has a standard error of about 2.3 points (recomputed), before any seed variation. The total number of pairs behind Table 9 is not given, so the share of near-ties is unknown.
- *Acknowledged, but central.* The Limitations note that "most configurations use a single seed, leaving our estimates of decision reliability sensitive to noise in the reference rankings." (p. 9, l. 650–652). I raise this acknowledged limitation (ARR H16) because the main conclusion, "Our findings challenge the assumption that ablations at smaller scales reliably identify the best choices for larger multilingual models." (p. 8, l. 615–618), rests on DA values that reference noise alone could produce, and the authors have the runs to measure it.
- *How to fix.* Steps 1 to 7 need no new training.
  1. Estimate seed noise per task. At 175M, 600M and 1B, each replicate configuration has three seeds. Pool the within-configuration variance over configurations to get a seed standard deviation per task and scoring rule. Report how it changes from 175M to 1B and how the 1.7B value is obtained. This is probably how the "two seed standard deviations" result on p. 7 was computed; please describe it in the appendix.
  2. Measure seed-to-seed agreement. On the replicate configurations, rank the variants with seed 1904 and with each replicate seed, and compute DA between the two rankings. This is the agreement to expect when only the seed changes. Report it per size and scoring rule. The replicate runs are evaluated only on the languages they train. The seed estimate of step 1 still covers every trained language at 175M and 600M (through the K = 50 replicates) and the 34 languages of the two K = 30 lists at 1B, but with one or two replicated configurations per language, so pool it over the tasks of a benchmark or model it as a function of accuracy and number of items. This check is narrower: only English (and Russian at 1B) has three or more replicated pairs, all from the language-count and scheme axes, so pool these pairs over tasks and use step 4 for the other axes.
  3. Estimate item-sampling noise, which tells whether a decision would hold on new items of the same benchmark. Report it separately from the ceiling of step 4: the proxy and the reference are scored on the same items, and the seed noise of step 1 already includes how a rerun changes the answers on these items. For a difference between two models, use the paired standard error from the per-item values (available for the 406 pairs with per-item scores) or a bootstrap over items; the binomial standard error of each model is usually an upper bound.
  4. Compute an expected ceiling. Standardize each reference gap, z = Δ/s, where s is the seed standard deviation of a pair difference (√2 times the per-model value of step 1 if the two runs vary independently). Do not treat the observed z as the true gap: this inflates the ceiling for near-ties, to 0.75 when the true gap is zero. Instead, for each design axis (pooling tasks), estimate the reliability of the gaps as r = 1 − 1/mean(z²) (0 if negative). Under a normal approximation, two runs that differ only in seed order a pair the same way with probability 1/2 + arcsin(r)/π. This gives an expected ceiling for each line of Figure 3; plot the observed DA against it and compare it with the seed-to-seed DA of step 2.
  5. Report DA by standardized gap. Bin the reference pairs by z = Δ/s (for example below 1, 1–2, 2–3 and above 3) and report DA per bin, per proxy size and scoring rule, with intervals. Table 9 already shows DA rising with the gap. If DA is high for large z, the paper can state a positive and practical result: a small proxy recovers the reference decision when the reference effect is clearly above noise, and the disagreements concern near-ties that matter little at the reference. If DA stays low even for large z, the main conclusion becomes much stronger than it is now. Either result improves the paper.
  6. Reduce reference noise. Average the 95% and 100% checkpoints of each reference model (both are already evaluated), as Heineman et al. (2025) recommend, and check whether DA changes.
  7. Read the 3B check against the same ceiling. If most 1.7B-vs-3B gaps on accuracy are within noise, the statement that "increasing proxy model size to 1.7B is still not sufficient" (p. 7, l. 517–518) is about noise, not about the proxy, and should say so.
  8. Optional, if compute allows: two extra seeds for two or three configurations at 1.7B would measure reference noise directly.
  9. State the conclusion relative to the ceiling. For example: "Within our ladder, proxies from 90M to 1B order X% of design pairs as the 1.7B reference does on accuracy and Y% on bBPB, against a seed-to-seed ceiling of Z%."

**W3. No uncertainty is reported for decision accuracy, and several comparisons rest on very few model pairs.** *[Serious; fixable]*

- *No intervals.* The paper gives no confidence interval for any DA value (I searched the text for "interval", "bootstrap" and "standard error"; the only standard error is for Figure 18). Apart from the Wilson above-chance filter, the only tests are McNemar (measurability) and Wilcoxon (bBPB versus accuracy).
- *Few pairs per design axis.* From Table 3 I count, per proxy size, 4 single-axis temperature pairs (deep at K ∈ {15, 30, 50}, shallow at K = 50), 3 optimizer pairs and 3 activation pairs (K ∈ {8, 15, 30}), 10 depth pairs and 12 data-scheme pairs (recomputed; script `grid_pairs.py`). DA is computed only for comparisons "involving at least three variant pairs" (p. 6, l. 456–457). If, as stated, "each model is evaluated only on languages included in its training mixture" (p. 3, l. 262–263), a task in a language outside the scheme-A K = 8 list has at most two optimizer and two activation pairs, so these two lines of Figure 3a come from English and seven languages only, and each task-level DA takes one of the values 0, 1/3, 2/3 or 1.
- *Pooling over tasks does not add independent decisions.* The same four temperature pairs are reused on every task. So "sampling temperature consistently exhibiting higher agreement (72–75%) than other design choices" (p. 7, l. 490–492) describes four model pairs per size, with no interval. A likely mechanism is that temperature and language count change the token share of each language, which gives large, predictable effects on per-language tasks; the claim that reliability "depends more on the type of model intervention" (p. 7, l. 493–495) would be clearer if DA were related to the size of each intervention's effect at the reference.
- *3B.* The 3B check uses six configurations and "the nine single-axis pairs of these configurations", where "only the number of languages has three or more pairs" (Figure 21 caption, p. 40).
- *Surrogates.* The SNR definition is chosen on the same data on which it is evaluated: "we evaluate several candidates and select the pair with the strongest empirical correlation to DA" (p. 37, l. 2193–2195), among 22 definitions (p. 38, l. 2227). The correlations in Figure 4 pool accuracy tasks with 906 bBPB tasks at every size (n = 1,274 − 368 = … = 1,461 − 555 = 906; recomputed against the accuracy counts of Figure 20). Split by scoring, the appendix gives 0.46–0.58 on bBPB and 0.33–0.40 on accuracy for the relative-standard-deviation SNR (p. 39, l. 2248–2250), but Figure 4 shows 0.60 at 350M, above both. A pooled correlation larger than both within-group correlations means that part of it comes from the difference between the two groups (bBPB tasks have both higher DA and higher SNR). The main text reports only the pooled values.
- *How to fix.*
  1. Use a cluster bootstrap. Resample configurations within each design axis and resample tasks, both with replacement, and recompute DA 1,000 to 2,000 times. Report 95% percentile intervals for every DA in Figures 3, 16, 17 and 21 and in the text. Resampling configurations rather than pairs keeps the dependence between pairs that share a model.
  2. For each comparison the text interprets (between axes, sizes or scoring rules), compute the difference inside each bootstrap sample and report its interval.
  3. Give the number of model pairs per axis and size in the Figure 3 legend or in a small table.
  4. For temperature, optimizer and activation, which have three or four pairs per size, show the pairs individually (for example as dots) instead of one percentage.
  5. Relate agreement to effect size. Fit a logistic model of pair-level agreement on the standardized reference gap (W2) and the design axis. If the axis effect disappears once the gap is in the model, the finding becomes "agreement depends on how large the effect is at the reference". This is more general and more useful than a ranking of axes.
  6. Select the SNR definition on a random half of the languages and report its correlation on the other half. Repeat over many splits and report the mean and range. Alternatively, add intervals to the correlations of all 22 definitions in Figure 19.
  7. Show the surrogate correlations per scoring rule in Figure 4 (two panels, as in Figure 20), with bootstrap intervals for ρ. The pooled values can move to the appendix.

**W4. Several summary claims are broader than the evidence.** *[Fixable mostly by rewording, or with the analyses in W1–W3]*

- *(a) Tokens, format and scoring "more than" proxy size.* "We find that the per-language training tokens seen, expected answer format, and scoring strategy impact decision reliability more than changes to proxy model size across the scales we test." (p. 2, l. 087–091). Scoring is supported (S4). For format, there is no DA comparison between original and reformulated items: originals at chance are filtered out, and RF/LLM-RF are pooled into accuracy (Figure 17 caption). For tokens, the only DA-versus-tokens analysis (App. E.4, Figure 18) uses held-out BPB, and there proxy size changes DA more than tokens: per-language BPB DA-size is "0.94, 0.94, 0.89, 0.74 and 0.92" from 90M to 1B (p. 34, l. 2091–2093), although the final 600M checkpoint has seen 6.4 times more tokens of each language than the 90M one (59.5B versus 9.3B in total, Table 2). And accuracy DA rises with size (W1). Note that the abstract lists "proxy model size" first among the factors (p. 1, l. 019–023), which is closer to the evidence.
- *(b) Reformulation and decision reliability.* "Reformulating tasks can improve evaluations' decision reliability" (p. 8, l. 622–623). What is shown is that reformulation makes tasks measurable. This is a prerequisite for DA, not evidence of higher DA. Not supported as stated.
- *(c) Transfer from monolingual settings.* "statistics computed from the proxy runs alone, used to predict ranking agreement in monolingual settings, do not transfer to our multilingual ladder" (p. 2, l. 099–102); see also "decision reliability findings in monolingual settings cannot be transferred directly to multilingual settings" (p. 1, l. 059–062). The paper runs no monolingual comparison on its own ladder, and the prior results use a different unit of analysis: DataDecide reports about 80% correct decisions from 150M to 1B on whole benchmarks (Magnusson et al., 2025), and Heineman et al. (2025) correlate SNR with DA across whole OLMES benchmarks (R = 0.791, their §4.1). Here each DA is computed on a single benchmark–language task, a much noisier unit (W2). The correlations found here (ρ = 0.53–0.62 for the two best surrogates) are moderate, positive and stable across sizes (Figure 4). The ladder has English tasks and English-only models, but Appendix D.4 repeats only the scaling analysis. Please compare English with non-English tasks, and per-language with language-averaged benchmark scores, or soften the claim.
- *(d) Token thresholds.* "Where a benchmark reaches the threshold, a 1.7B model needs about ten times fewer tokens of the language than a 90M one: ARC (Okapi), for example, reaches 50% at 3.3B tokens at 600M and at 320M tokens at 1.7B." (p. 25, l. 1871–1875). The example compares 600M, not 90M. From Table 7 (recomputed, 90M versus 1.7B, 50% threshold): INCLUDE RF 8.7×, INCLUDE LLM-RF 9.5× and INCLUDE v2 RF (OG) 9.6× fewer tokens, but MMLU (Okapi) RF needs more tokens at 1.7B (16M versus 980K), as does MMMLU RF (93M versus 30M), and Global-MMLU RF, XNLI and XWinograd differ by at least about 1.2–1.7× (bounds). Please restrict the statement to the benchmarks where it holds.
- *(e) The compute recommendation.* "We therefore recommend, within the scales we test, spending ablation compute on additional model sizes rather than on a longer run of one size: the model-size fits give a consistent trend on every task the training fits do, and on more." (p. 5, l. 416–420). This rests on R² of scaling fits, not on decision accuracy. The size fits use only the sizes that pass the filter (p. 23, l. 1767–1768), and the number of points per fit is not reported. Without any true relation, a straight-line fit through three points reaches R² ≥ 0.5 half of the time, through four points 29% of the time and through six points 12% of the time (recomputed from R² ~ Beta(1/2, (n−2)/2) and checked by simulation). Training fits use at least five checkpoints (p. 28, l. 1888), where the chance rate is 18% or less. So part of the asymmetry may be mechanical. Please report the number of points per fit and a permutation baseline, and tie the recommendation to DA.
- *(f) Statements without visible support.* "up to ρ = 0.93 for HellaSwag" (p. 8, l. 585–586) is not shown in any figure or table and is a maximum over benchmarks, and its n is not given; the seed-noise analysis (W2) and the "fixed-population comparisons" (W1) are announced but not found for the tasks above chance.
- *(g) Scope of the conclusion.* The authors say they "limit our claims to the observed settings" (p. 9, l. 695–696), but the conclusion states that the findings "challenge the assumption that ablations at smaller scales reliably identify the best choices for larger multilingual models" (p. 8, l. 615–618). The tested setting is one recipe, D = 100N, a 1.7B reference (3B with six configurations on one axis) and per-task DA. Please scope the conclusion to this setting.
- *How to fix.* Most points need rewording only. Suggested wording, to adapt as the authors see fit:
  - (a) p. 2, l. 087–091: "The scoring strategy affects decision reliability more than proxy size within the scales we test. The answer format and the training tokens of the language decide whether a task can be measured at all." If the authors want to keep the claim about tokens, they need a DA analysis on accuracy and bBPB as a function of tokens of the language, at fixed proxy size.
  - (b) p. 8, l. 622–623: "Reformulating tasks makes them measurable at small scales, which is a precondition for using them in ablations." To keep the original claim, compare DA for the original and reformulated versions on the same pairs, where both are above chance (for example at 1B against 1.7B). Few letter-format tasks pass at both sizes, so this comparison may cover only a handful of tasks, and rewording is the simpler fix.
  - (c) p. 2, l. 099–102 and p. 1, l. 059–062: "Surrogates that track DA for whole English benchmarks in prior work correlate only moderately with DA on single benchmark–language tasks in our ladder." To keep the stronger claim, compare English with non-English tasks on the same ladder, and per-language with language-averaged benchmark scores.
  - (d) p. 25, l. 1871–1875: name the benchmarks where the tenfold reduction holds (INCLUDE RF, INCLUDE LLM-RF, INCLUDE v2 RF (OG)), say that it reverses for MMLU (Okapi) RF and MMMLU RF, and use a 90M example.
  - (e) p. 5, l. 416–420: report the number of points per fit. Compare size fits and training fits with the same number of points (for example by subsampling checkpoints), and add a permutation baseline (shuffle the x-values within each task and refit). If the recommendation should stay, show that adding sizes raises DA, or present it as a hypothesis.
  - (f) p. 8, l. 585–586: give the per-benchmark correlations in an appendix table with n and intervals, or remove the HellaSwag value.
  - (g) p. 8, l. 615–618: "Within one training recipe, a token budget of 100 tokens per parameter and a 1.7B reference, ablations at smaller scales often do not recover the reference decision on single benchmark–language tasks." Add the ceiling from W2 once it is available.

**W5. The validity of the reformulated tasks is not established.** *[Moderate; fixable with analyses on existing evaluations]*

- *Evidence of a surface cue.* The LLM-rewritten Belebele passes in "every trained language at every size" (p. 25, l. 1827–1828). Table 7 places its thresholds at the smallest token count in the table at every size, at most 440K tokens of the language for the 90M model. A 90M model that has seen less than half a million tokens of a language should not answer reading-comprehension questions in that language above chance; lexical overlap between the passage and the rewritten correct completion, shared names and numbers, or transfer from the English half of the data are more likely explanations. The RF version shows the same pattern for its 50% threshold. Only one cue is checked: "The rewrite introduces no length cue" (p. 25, l. 1829–1832). Answering from the options alone is a known artifact of multiple-choice benchmarks (Balepur et al., 2024).
- *Thin validation.* "model-based reformulation may introduce errors or alter item meaning. To minimize the latter, we manually review the generations in six languages and iterate on the prompt." (p. 9, l. 667–671). The six languages, the number of items reviewed and the error rate are not given, nor are the prompt and the generation settings.
- *Undocumented sources.* "INCLUDE v2 (Romanou et al., 2025)" has 42 languages (Table 6, p. 22) and lists Marathi and Slovak among its languages; the published INCLUDE has 44 languages without them (Romanou et al., 2025; lm-evaluation-harness `include` README). Its RF versions enter Table 7. Several analysed benchmarks are machine-translated (ARC (MT), the Okapi sets, and four of the five LAMBADA languages according to the EleutherAI lambada_openai dataset card), which the paper mentions only generically ("Most popular benchmarks are machine-translated from English", p. 2, l. 146–147). Translation artifacts change what a benchmark measures (Artetxe et al., 2020).
- *Why it matters.* Contribution 3 recommends reformulation, and the intro presents the reformulated scores as making these benchmarks "measurable" (p. 2, l. 091–095). Above chance is necessary, but it does not show that the score reflects the target capability in that language.
- *How to fix.* All steps are evaluation-only.
  1. Add a no-exposure baseline. The deep seed-1904 runs of build A at every K are already evaluated "on every task in every language, regardless of their training mixture" (p. 21, l. 1674–1678). Report the pass rates of the English-only (K = 1) runs on non-English RF and LLM-RF tasks, and more generally of these runs on the tasks in languages outside their mixture. Frequent passes would point to a cue in the format.
  2. Add partial-input baselines. Score the options without the passage, and without both passage and question. This is a standard check for multiple-choice artifacts (Balepur et al., 2024).
  3. Measure lexical overlap between the passage and each option. Report whether correct options overlap more, and how often a "pick the option with the highest overlap" rule is right.
  4. If a cue is found, report results on the items where the cue does not decide the answer, or rewrite the distractors so that they match the correct option in overlap.
  5. Document the manual review: the six languages, the number of items checked, the error rate and the main error types. Release the prompt and the generation settings. A native-speaker check of about 50 items in a few languages, including a lower-resource one, would make the validation much stronger.
  6. Document INCLUDE v2 (source, language list, licence). Add a column to Table 6 that marks each benchmark as native, human-translated or machine-translated. DA by benchmark origin would be an informative extra analysis.

**W6. Counts and setup descriptions contradict each other, so the analysed populations cannot be reconstructed.** *[Fixable; important for reproducibility]*

- Benchmarks: "20 multilingual benchmark families" (p. 1, l. 012–013); "52 downstream benchmarks covering 50 languages" (p. 3, l. 252–253; again p. 19, l. 1657); "We considered 95 benchmarks" (p. 19, l. 1640). Table 6 (p. 22) has 60 rows: "Analysed (40 benchmarks, 695 tasks)" lists 34 rows (22 with more than one language), and "Screened, not analysed (26 benchmarks, 485 tasks)" lists 26 (recomputed).
- Tasks: "We analyse 938 benchmark–language tasks, listed in Table 6." (p. 4, l. 312–313), but Table 6 says 695; 695 + 485 = 1,180, not the 1,488 considered (p. 19, l. 1640–1641); "discarded the 229 tasks" (p. 19, l. 1652), but 1,488 − 938 = 550; Appendix E.6 counts "of 933" (p. 35, l. 2160).
- Selection rule: "discarded the 229 tasks that stayed at chance at both 1B and 1.7B" (p. 19, l. 1651–1653) versus "removing tasks for which the final checkpoints of the 600M, 1B, 1.7B and 3B models did not achieve above-chance performance" (p. 19, l. 1661 – p. 21, l. 1664). Under the first rule, it is unclear how "for 34% of tasks, no model up to 1.7B passes the filter" (p. 4, l. 314–315); perhaps the screening used single models and the filter uses half of the configurations, but the paper does not say. Note also that the screening uses the reference sizes, so the measurability percentages describe a pre-selected population.
- Belebele: "from 5 to 86 of 105 languages" (p. 5, l. 373), while Table 6 gives 94 languages (49 trained) and Table 7 gives 48; and the letter-format benchmarks are said to keep "at most three language tasks at any model size" (p. 4, l. 319–321), yet Belebele keeps 5 at 1.7B. The counts out of 105, 37 and 43 seem to include untrained languages, while App. D.1 says "Only the models whose mixture trains the task's language are considered." (p. 23, l. 1765–1766).
- Table 6: "Trained" exceeds "Langs" for ACP-Bench (2 > 1), BBH (2 > 1) and CulturalBench (16 > 8), although the caption defines Trained as a subset. INCLUDE v2 "Trained 42" is impossible for the 44 INCLUDE languages, seven of which are validation-only in Table 4.
- 3B configurations: Table 3 lists builds A and B at "3B at K ∈ {8, 15, 30}" (p. 18), while App. E.6 uses "scheme A at K ∈ {8, 15, 30, 50} and scheme B at K ∈ {8, 15}" (p. 35, l. 2146–2147). The E.6 version matches Figure 21 ("only the number of languages has three or more pairs" holds for its 7 language-count and 2 scheme pairs, but not for the 6 and 3 of the Table 3 version; recomputed) and the remark "all but K = 30" (p. 35, l. 2154–2155).
- Table 1 lists seeds "1904 (default), 313, 64"; the text adds 28 and 1797 (p. 18, l. 1508).
- Table 7: "ten of the 30 benchmark formats never reach 50% of their evaluations above chance" (p. 25, l. 1867–1869). Table 7 has 28 rows, and I count 7 whose 50% threshold is never reached at any size (10 if one adds Global PIQA, PAWS-X and CulturalBench-easy, which reach it at one size only).
- BPB: "reaching 1.00 for the BPB across 50 languages" (p. 5, l. 395–396) versus the Figure 2b panel title "bpb (30 tasks, spread 0.02)".
- Naming: Table 8 and App. E.1 define "DA-target", but the appendix also uses "DA-goal" (p. 35, l. 2118; Figures 17, 18, 21), glossed only in passing. Please use one name.
- *How to fix.* Add one accounting table or flow diagram in the appendix, with one row per step: (1) benchmarks and tasks considered; (2) the screening rule, the model sizes it used and the tasks it removed; (3) the analysed set; (4) the tasks that pass the above-chance filter at each size; (5) the population behind each figure and summary box. Columns: rule, benchmarks, tasks, languages, and where the population is used. Then correct each count listed above against this table. The table would also resolve the Belebele denominators and the question of untrained languages.

**W7. The per-benchmark guide delivers only half of what the contribution promises, and the "how early" results are confounded by the learning-rate schedule.** *[Moderate]*

- *Missing half.* The contribution promises "the per-language training-token thresholds at which training configurations pass the above-chance filter and the counts at which we observe decision reliability" (p. 2, l. 109–112). Table 7 gives only "the above-chance thresholds" (p. 5, l. 421 – p. 6, l. 425). No table gives DA per benchmark or the token counts at which decisions become reliable.
- *Decay phase.* The last 20% of each run is "the decay phase of the schedule, over which we estimate checkpoint noise" (p. 18, l. 1522–1524). The steepest rise in within-model agreement happens there: in Figure 3b, every curve takes its largest step between 4C (80%) and 4.5C (90%), about 0.07–0.09, larger than any earlier step (read; about 0.74–0.85 at 4C and 0.83–0.93 at 4.5C). So the question of how early proxies can be trusted is partly a question of whether a checkpoint is before or after the decay. The relative standard deviation over these five checkpoints also includes the systematic improvement during decay, so it overstates noise for the SNR surrogates. Cooling down intermediate checkpoints, which WSD makes cheap (Hägele et al., 2024, already cited), would separate the two effects.
- *Unit of decision.* Practitioners usually decide on averaged benchmark scores, not on one language task at a time (W4c).
- *How to fix.*
  1. Add a per-benchmark guide for decisions: one row per benchmark and format, with the number of tasks, DA at each proxy size (with intervals and the scoring rule), and the smallest proxy size and tokens of the language at which DA reaches a stated level (for example within a fixed margin of the W2 ceiling). This delivers the second half of contribution 2.
  2. Report DA-ckpt separately for the checkpoints before the decay (10–70%) and during it (80–100%), and mention the decay in §5.1 and §5.3.
  3. Estimate checkpoint noise for the SNR surrogates from the residuals around a linear trend over the five decay checkpoints, or from the 95% and 100% checkpoints only, and check whether the surrogate correlations change.
  4. Optional: short cooldowns from a few intermediate checkpoints for one model size would separate training progress from the decay effect. The WSD schedule makes this cheap.
  5. Compute DA on language-averaged benchmark scores (for each pair, the mean over the languages that both models train) and compare it with the per-task DA. This matches how practitioners usually decide.

**W8. The positioning does not separate what confirms prior work from what is new.** *[Minor to moderate; rewriting]*

- bBPB is presented as new: "We propose it as measurement where benchmark accuracy is not above chance." (p. 21, l. 1733–1734). Heineman et al. (2025), cited for SNR, define bits-per-byte as the negative log-likelihood of the correct answer divided by its UTF-8 bytes and show that it raises SNR for most benchmarks (their §5.3). DataDecide (Magnusson et al., 2025) found that continuous likelihood metrics make small-scale decisions much more predictive. Bhagia et al. (2025) predict accuracy through an intermediate loss, and Schaeffer et al. (2024) explain why accuracy-type metrics degrade the relation between scores and scale.
- FineTasks (Kydlíček et al., 2024) is cited only for low signal at small scale (p. 1, l. 058–059). It selected multilingual tasks with 1.5B models in nine languages using criteria close to this paper's (non-random performance, monotonicity, seed-based signal-to-noise, ordering consistency across checkpoints) and found that letter-format scores stay random for a long time while cloze scores improve from the start. The RF format is the cloze formulation that OLMES (Gu et al., 2025) recommends for weaker models.
- *How to fix.*
  1. Replace "We propose it as measurement where benchmark accuracy is not above chance." (p. 21, l. 1733–1734) with, for example, "Following Heineman et al. (2025), we use it as a measurement where benchmark accuracy is not above chance."
  2. Add a short paragraph to the related work or to §4. A possible version: "Our measurability results extend two findings to 50 languages. Cloze formulations become measurable earlier than letter-based multiple choice (Gu et al., 2025; Kydlíček et al., 2024), and likelihood-based scores of the gold answer give more reliable small-scale signal than accuracy (Magnusson et al., 2025; Heineman et al., 2025). What is new is the per-language view: token thresholds for measurability per benchmark and language, cross-scale decision accuracy in 50 languages, and a check against a 3B reference."
  3. Present RF as the cloze formulation of OLMES (Gu et al., 2025), and LLM-RF as the new variant.

### Questions for the authors (answers could change my assessment)

1. Which task set, pair set (single- or multi-axis) and scoring rule produce "59–61%" (p. 7, l. 487), "0.51-0.56" (p. 7 box) and "0.58, 0.57, 0.58, 0.58 and 0.58" (p. 34)? What is DA-size per proxy size for accuracy alone, without the 0.66 selection, on a set of tasks fixed across sizes? (W1)
2. How was the seed standard deviation at 1.7B obtained for the "two seed standard deviations" analysis (p. 7 box), given that no 1.7B configuration has replicate seeds? (W2)
3. What is the DA between the seed-1904 ranking and the replicate-seed rankings at 175M, 600M and 1B, for accuracy, bBPB and BPB? (W2)
4. How many model pairs enter each line of Figure 3a at each size, and what are bootstrap intervals over configurations and tasks? (W3)
5. What is the total number of pairs behind Table 9, and which pair set and tasks does it use? (W2)
6. On the same items and pairs, what is DA for original, RF and LLM-RF versions where the original is above chance? (W4b)
7. How do the English-only (K = 1) models score on non-English LLM-RF Belebele and RF tasks, and how do models score with the passage or question removed? (W5)
8. Which six languages were reviewed for LLM-RF, how many items, and what error rate did you find? What is the prompt? (W5)
9. What is "INCLUDE v2": source, language list (including Marathi and Slovak), licence? (W5, W6)
10. Is DA different between English and non-English tasks, and between per-language and language-averaged benchmark scores? (W4c, W7)
11. Did anything unusual happen in the 600M runs? Their BPB rankings agree least with 1.7B (0.74, against 0.89–0.94 at the other sizes, p. 34, l. 2091–2093), and several axes dip at 600M in Figures 3a and 17. (W4a)
12. Which harness release or commit and how many few-shot examples did you use per task? (Comments)

### What would raise my scores

Everything below uses runs the authors already have, except the optional 1.7B seeds in W2. Most of it could be reported in the response period.

- Soundness 2.5 → 3.5: the table of W1 (per scoring rule, on a fixed population, with counts), the seed-noise ceiling and the DA by standardized gap of W2 (Q2, Q3, Q5), the intervals of W3 (Q4), and the rewording of W4.
- Soundness 3.5 → 4: in addition, the no-exposure and partial-input baselines of W5 (Q7), the accounting table of W6, and the split of the decay phase in W7.
- Excitement 3.5 → 4: a clear and practical result from W2 and W3. For example, "a proxy recovers the reference decision when the reference effect exceeds k noise units", or "agreement depends on the size of the effect, not on the design axis". Also the per-benchmark decision guide of W7 and the English versus non-English comparison of W4c (Q10).
- Overall 2.5 → 3.5: the Soundness 3.5 items plus the positioning of W8. Overall 3.5 → 4: a clear result from the noise analysis of W2, the baselines of W5, the accounting table of W6 and the per-benchmark guide of W7. The decay split of W7 and the comparison of W4c would strengthen the paper further. The paper would then offer a well-supported conclusion about proxy reliability and practical guidance on which proxy size, format and scoring rule to trust.

## 4. Comments, suggestions and typos

**Related work (suggestions; all checked on primary sources).**

- Heineman et al. (2025) and Magnusson et al. (2025) are cited, but their findings most relevant to this paper are not discussed: BPB of the correct answer as a higher-SNR metric, checkpoint averaging to reduce noise, and continuous likelihood metrics as better small-scale proxies (see W2, W8).
- Bhagia et al. (2025), already cited for the ladder convention, predict task accuracy through an intermediate loss; this supports the bBPB results.
- Schaeffer et al. (2024), "Why has predicting downstream capabilities of frontier AI models with scale remained elusive?", explains why accuracy is harder to predict than likelihood-based scores (probability mass on specific incorrect choices). It is different from the cited Schaeffer et al. (2026).
- FineTasks (Kydlíček et al., 2024) and OLMES (Gu et al., 2025): see W8.
- Balepur et al. (2024) on answering multiple-choice questions without the question, for the reformulation checks (W5).
- Artetxe et al. (2020) on translation artifacts, for the machine-translated benchmarks (W5).

**Citations and artifacts** (re-checked against primary sources).

- INCLUDE v2: see W5. The cited paper and the harness have 44 languages; I could not find a public source for a 42-language "v2" with Marathi and Slovak.
- LAMBADA is credited to the harness, "LAMBADA (Gao et al., 2024)" (Table 6, p. 22). Please cite Paperno et al. (2016) and say that the French, German, Italian and Spanish versions are machine-translated (harness `lambada_multilingual` README).
- Chen et al. (2025) is cited for "Scaling-law studies further suggest that only some evaluations provide predictable development signal (Chen et al., 2025; Schaeffer et al., 2026)." (p. 2, l. 136–138). That paper studies sub-scaling due to data density and training strategies, not which evaluations scale predictably. Please replace it, for example with Schaeffer et al. (2024).
- Used but not cited: Chinchilla (Hoffmann et al., 2022; p. 4, l. 338–339; p. 16, l. 1403–1405), FineWeb (Penedo et al., 2024; p. 16, l. 1449–1450), the original ARC (Clark et al., 2018) and HellaSwag (Zellers et al., 2019) (p. 19, l. 1644–1645; p. 21, l. 1722), AdamW (Loshchilov and Hutter, 2017; p. 17, l. 1485) and the Llama-3 RoPE scaling (Grattafiori et al., 2024; p. 16, l. 1418).
- The WSD schedule is credited to Hägele et al. (2024) (p. 16, l. 1425–1426); it was introduced in MiniCPM (Hu et al., 2024), which is already in the reference list.
- Global PIQA: the cited title and author order match arXiv v2 (29 May 2026), whose title drops "Physical"; please cite v2 explicitly, since v1 has a different title.
- "We use the LM Evaluation Harness v0.4x (Gao et al., 2024)" (p. 21, l. 1712–1713) is not a version. The v0.4 series has many releases and task definitions change between them; please give the exact release or commit and the number of few-shot examples per task.

**Responsible NLP checklist.**

- B1 (cite creators) is "Yes", but some artifacts are uncited or credited to the wrong source (above).
- B2 (licences) points to Appendix A, which states only the licence of the released models (p. 16, l. 1388–1389). Please add the licences of the corpora (FineWeb-2, FineWeb2-HQ and FineWeb: ODC-By; DCLM-Edu: CC BY 4.0), of the benchmarks, and the terms that apply to the Gemini rewrites. Belebele is CC BY-SA 4.0, so released RF/LLM-RF versions must keep that licence.
- The questions on personal information and offensive content are answered "N/A", but the paper itself discusses both: "We rely on the source datasets' filtering and apply no additional filtering for personal information or offensive content. We also do not perform any safety tuning, so the models may reproduce sensitive information or generate harmful, biased, or misleading content." (p. 9, l. 681–686). "Yes, Ethical considerations" would be accurate.
- C2 and C4 (setup and packages): the harness version, few-shot counts, and the Gemini prompt and settings are missing (above).

**Statistical presentation.**

- DA is "0.5 in expectation for random, tie-free rankings" (p. 32, l. 1956–1957), but a pair tied on one side counts as disagreement. Where ties are frequent, the null is below 0.5: accuracy tasks at chance give 0.46–0.50 (p. 34, l. 2098–2099). Please compare "close to pairwise chance" statements with a permutation null rather than 0.5.
- A one-line citation for the Wilson interval and the McNemar test would help readers.

**Presentation and formatting.**

- Several figures and tables are hard to read when printed: Figures 8–10 have text of about 2–3 pt at A4 size (Figure 8 about 2 pt) and Figure 6 about 4 pt (measured from the embedded images); the point labels of Figure 2 and the legend of Figure 1 are about 3.5–4.5 pt; Tables 4, 6 and 7 are set in 6.0, 7.0 and 6.2 pt; the three summary boxes (pp. 6–8) are in 9 pt instead of 11 pt.
- Figure 3 is the main agreement figure but is computed on a selected subset (W1); its caption gives the 0.66 rule, but please also say that this rule selects tasks with high agreement, or replace the figure.
- Figure 2a is described as "for each benchmark", but it shows 11 benchmarks; TruthfulQA, discussed in the text, is not visible.
- "TruthfulQA has a median model size-fit R2 of 0.97 but ρ = −0.75" (p. 5, l. 404–405): TruthfulQA (MC2) never passes the filter (Table 7; Figure 11 caption), so please name the variant that was fitted.
- The abstract speaks of "218 multilingual models" (p. 1, l. 010); 30 of the 218 runs are English-only (K = 1; recomputed from Table 3).
- The Figure 8 caption says the share above chance "rises with every decade of the language's tokens from 10M on", while the text says it "rises from 100M tokens of the language" (p. 25, l. 1853–1854).
- Units: §4.1 speaks of "42% of tasks" (p. 4, l. 335), while App. D.3 counts evaluations (task, size, K, checkpoint).
- Please explain the dips at 600M (Q11).

**Typos.**

- "Full results are in Figure 7 and" (p. 5, l. 381–382): unfinished sentence.
- "indicating a strong and consistent decrease in predictability with model size" (p. 5, l. 405–406): presumably a decrease in accuracy, not in predictability.
- "models rarely exceeds chance" (p. 5, l. 377): *exceed*.
- "No metrics computed from proxy evaluations predicts DA" (p. 8 box): *No metric … predicts*.
- "the smallest models sizes" (p. 16, l. 1399–1400): *model sizes*.
- "(Figure 8.)" (p. 25, l. 1859), "benchmarks scale predictably ." (p. 28, l. 1908–1909), "accuracy. (Figure 19)." (p. 39, l. 2243), "checkpoint.." (Figure 18 caption): punctuation.

## 5. Confidence

**4.** Quite sure. Multilingual evaluation is my area. I recomputed the tables, read the key figures, and checked the statistics and the added references. I could not access the models or measurements, so I could not recompute DA itself.

## 6. Soundness

**2.5.** The measurability results, the comparison of scoring rules and the setup are well supported (S2–S4). The central agreement claims are not yet: the main figure is selected on its outcome and dominated by bBPB, the accuracy trend in the appendix contradicts the main text (W1), reference noise is not separated from proxy unreliability (W2), and no DA comparison has an interval (W3).

## 7. Excitement

**3.5.** The question is important, the ladder is unique for multilingual work, and the measurability and scoring findings are useful in practice. The novel part, cross-scale decision reliability, is the part whose interpretation is least settled (W1, W2).

## 8. Overall assessment

**2.5.** Borderline Findings. The resource and the measurability analysis have clear merit. The agreement analysis needs re-analysis with existing data (noise ceiling, fixed populations, intervals) and the summary claims need rescoping; with these, I would expect to support 3.5 (see the list of what would raise my scores, end of section 3).

## 9. Best paper justification

N/A.

## 10. Limitations and societal impact

See the field "Limitations and societal impact" at the top of this file. The authors' Limitations and Ethical considerations are candid. The two additions are the effect of the above-chance filter on which languages inform design decisions, and an energy and CO2 estimate. The effect of single seeds and of the filter on the claims is covered in W1 and W2.

## 11. Ethical concerns

None beyond those the paper discusses. The models are small research models without safety tuning, and the paper says so (p. 9, l. 680–689).

## 12. Needs ethics review

No. There are no human subjects; the risks of releasing small base models trained on filtered web data are discussed, and releasing such model suites is common research practice.

## 13. Reproducibility

**3.** Training is documented in unusual detail (Tables 1–4, App. A–B), but the harness version, few-shot counts, the Gemini prompt and settings, the source of INCLUDE v2 and the task-selection rule are missing or contradictory (W5, W6), and nothing is available to reviewers yet.

## 14. Datasets

**3.** Potentially useful. The promised per-checkpoint measurements of 218 models would be valuable, but they are not available for review, and the reformulated benchmark items are not validated and have no stated licence (W5).

## 15. Software

**4.** Useful. The promised model ladder, with seven sizes and up to 50 languages under Apache 2.0 (p. 16, l. 1388–1389), would be a reusable resource for multilingual scaling research. It is not available for review, so this score assumes the release happens as stated.

## 16. Knowledge of author identity

1

---

## Confidential comments to the AC

The project page linked in footnote 2 (https://scaling-reliability.netlify.app) was checked on 3 November 2026 and shows no author information (checkpoint and repository links are replaced by "Link momentarily removed for double blind review"). However, its metadata names the theme "mkdocs-material-9.8.0", released on 24 October 2026, after the 12 October deadline, so the version online is not the one available at submission. This review relies only on the PDF.

---

## Appendix A: Claim verification (for María)

Verdicts: **Supported**, **Partly supported**, **Not supported** (no evidence in the paper, or evidence against), **Overclaimed** (evidence exists but the claim goes beyond it). "Recomputed" = from the paper's tables with the scripts in `ssbd/`; "read" = measured from the figure image.

| # | Claim (quote, location) | Evidence checked | Verdict |
|---|---|---|---|
| 1 | "a controlled ladder of 218 multilingual models" (p. 1, l. 009–010); "199,200 GPU hours" (p. 3, l. 201) | Table 3 recomputed: 32 configurations × 6 sizes + 6 at 3B + 20 replicates = 218; 30 runs are English-only (K = 1). GPU hours not checkable. | Supported (wording: not all "multilingual") |
| 2 | "20 multilingual benchmark families" (p. 1, l. 012–013); "52 downstream benchmarks covering 50 languages" (p. 3, l. 252–253) | Table 6: 34 analysed rows (header says 40), 22 with >1 language; 26 screened; 95 considered (p. 19). | Not supported (counts inconsistent; W6) |
| 3 | "We analyse 938 benchmark–language tasks, listed in Table 6." (p. 4, l. 312–313) | Table 6 header: 695 analysed + 485 screened = 1,180; 1,488 − 938 = 550 ≠ 229 discarded; 933 in App. E.6. | Not supported as stated (W6) |
| 4 | "for 34% of tasks, no model up to 1.7B passes the filter" (p. 4, l. 314–315) | Not recomputable; population pre-selected by conflicting rules (p. 19, l. 1651–1653 vs p. 19, l. 1661 – p. 21, l. 1664). | Partly supported |
| 5 | Wilson filter margins: "9.00 … 2.44 … 0.74 … 0.60" (p. 23, l. 1780–1784) | Recomputed exactly (one-sided 95% Wilson, m = 2 or 4); Table 7 margins 0.021, 0.038, 0.125 also reproduced. | Supported |
| 6 | RF raises passing languages "from 5 to 86 of 105 … from 1 to 35 of 37 … from 3 to 31 of 43" (p. 5, l. 372–375), McNemar p ≤ 5.8 × 10−8 (p. 25, l. 1823) | Paired test appropriate. Denominators conflict with Table 6 (Belebele 94/49) and with "at most three language tasks" (p. 4, l. 319–321); untrained languages apparently included despite D.1. | Supported (measurability); counts inconsistent |
| 7 | "Question reformatting as cloze items makes Belebele, Global-MMLU and INCLUDE scores measurable" (p. 2, l. 091–095) | Above chance yes; validity of what is measured not checked (LLM-RF Belebele passes at ≤440K tokens at 90M, Table 7). | Partly supported (W5) |
| 8 | Measurability depends on tokens and size (p. 4, l. 328–350; App. D.3) | Table 7 and Figure 8 show both; descriptive, no intervals. | Supported |
| 9 | "a 1.7B model needs about ten times fewer tokens of the language than a 90M one" (p. 25, l. 1871–1873) | Table 7 recomputed: 8.7×, 9.5×, 9.6× for INCLUDE RF, LLM-RF, v2 RF (OG); reversed for MMLU (Okapi) RF (16M vs 980K) and MMMLU RF (93M vs 30M); ≥1.2–1.7× (lower bounds) for Global-MMLU RF, XNLI, XWinograd. Example compares 600M. | Overclaimed |
| 10 | "ten of the 30 benchmark formats never reach 50%" (p. 25, l. 1867–1868) | Table 7 has 28 rows; 7 never reach 50% (10 counting rows reaching it at one size only). | Not supported as stated (minor) |
| 11 | "Across 431 tasks … median R2 … 0.87"; "74% (311 tasks) achieve R2 ≥ 0.5 on both" (p. 5, l. 393–395, 409–411) | Internally consistent (311/0.74 ≈ 420 ≤ 431). Points per fit not reported; with 3 points R² ≥ 0.5 by chance 50% of the time (recomputed). Figure 2a shows 11 benchmarks; "bpb (30)" vs "50 languages". | Partly supported |
| 12 | "no accuracy or BPB task exhibits predictable scaling across training checkpoints without also scaling predictably across model sizes" + compute recommendation (p. 5, l. 411–420) | Asymmetry reported; may be partly mechanical (fewer points in size fits); recommendation rests on R², not DA. | Partly supported / Overclaimed (recommendation) |
| 13 | "TruthfulQA has a median model size-fit R2 of 0.97 but ρ = −0.75" (p. 5, l. 404–405) | TruthfulQA (MC2) never passes the filter (Table 7; Figure 11); variant unclear; "predictability" should be accuracy. | Unclear |
| 14 | DA-ckpt rises "from approximately 62–68% at early checkpoints to 83–93%" (p. 6, l. 473–475) | Figure 3b read: consistent. The steepest rise falls in the WSD decay phase (80–100%). | Supported (interpretation caveat, W7) |
| 15 | "agreement remains modest (59–61% across all pairs) and shows no consistent improvement with increasing model size" (p. 7, l. 486–489) | Figure 3a read 0.64/0.61/0.63/0.60/0.64; selected tasks; ≈ bBPB panel of Figure 17; accuracy alone 0.56 → 0.69 (Figure 17 read; p. 35, l. 2100–2103). | Not supported as stated (W1) |
| 16 | Temperature "consistently exhibiting higher agreement (72–75%)" (p. 7, l. 490–492) | Figure 3a read 0.73–0.75; 4 temperature pairs per size (recomputed from Table 3); no intervals. | Partly supported (W3) |
| 17 | Target agreement for smaller models "approximately 58–64%" (p. 7, l. 501–502) | Figure 3c read: consistent; same population caveats. | Supported (W1 caveat) |
| 18 | "Even at 1.7B, benchmark accuracy shows low agreement with the 3B reference, with DA of 0.51–0.52 … increasing proxy model size to 1.7B is still not sufficient" (p. 7, l. 514–520) | App. E.6 gives 0.51; Figure 21 pools with bBPB; 6 configurations, 9 pairs, one axis with ≥3 pairs; Table 3 vs E.6 configurations conflict; reading confounded by reference noise. | Overclaimed (W2, W3) |
| 19 | Summary box: accuracy "close to pairwise chance: 0.51-0.56 at every proxy size" (p. 7) | Closest: Figure 16 left read 0.50–0.55 (other population); conflicts with 0.56 → 0.69 (selected) and 0.57–0.58 (E.3). | Partly supported (population unstated) |
| 20 | Summary box: per-language BPB "ranging from 0.74 to 0.94" (p. 7) | Matches App. E.3 (p. 34, l. 2091–2093). | Supported |
| 21 | Summary box: pairs separated by "more than two seed standard deviations" ordered correctly at "0.69 to 0.73" (p. 7) | No method in the paper; no 1.7B replicate seeds (p. 18, l. 1505–1509). | Not supported |
| 22 | "log-likelihood-based scoring on benchmark gold answers improves ranking agreement" (p. 2, l. 097–099) | App. E.3: better than accuracy on 57–71% of tasks, Wilcoxon p < 10−7 at every size; Figure 16. Novelty overstated (Heineman et al., 2025). | Supported (W8 for novelty) |
| 23 | Near-ties raise DA but keep the trends (p. 33–34; Table 9) | Table 9 internally consistent (reversed + correct = within, every ε); recomputed bands: agreement 48.5% → 79.8% as the reference gap grows. | Supported (and informative for W2) |
| 24 | DA ≈ Kendall's τ (r = 0.99) and 2·DA − 1 = τa + (T_both − T_one)/n (p. 32) | Identity verified algebraically; r not checkable. | Supported |
| 25 | Surrogates: early-checkpoint agreement ρ = 0.54–0.62, relative-std SNR 0.53–0.60, R² 0.45–0.49 (p. 8, l. 571–574) | Figure 4 values match. n = accuracy + 906 bBPB tasks (recomputed). SNR definition selected among 22 on the same data. Pooled 0.60 at 350M exceeds both per-scoring maxima (0.58, 0.40). | Partly supported (W3) |
| 26 | "statistics … used to predict ranking agreement in monolingual settings, do not transfer to our multilingual ladder" (p. 2, l. 099–102) | No monolingual comparison on the same ladder; prior work uses whole-benchmark units (DataDecide ~80%; Heineman et al. R = 0.791); correlations here moderate and stable. | Not supported (W4c) |
| 27 | "up to ρ = 0.93 for HellaSwag" (p. 8, l. 585–586) | Not shown in any figure or table. | Not supported |
| 28 | "§6 reports every intervention's effect against the seed noise" (p. 38, l. 2208–2209) | §6 has no such analysis. | Not supported |
| 29 | "we report fixed-population comparisons" (p. 9, l. 656–657) | None found for DA across proxy sizes on tasks above chance (Figure 21 fixes tasks across references only; Figure 16, right, fixes only the tasks at chance at every size). | Not supported |
| 30 | Tokens, format and scoring "impact decision reliability more than changes to proxy model size" (p. 2, l. 087–091) | Scoring: yes. Format: no DA comparison. Tokens: only BPB (Figure 18), where size matters more (0.94 at 90M vs 0.74 at 600M with 6.4× more tokens). Accuracy DA rises with size (Figure 17). | Overclaimed (W4a) |
| 31 | "Reformulating tasks can improve evaluations' decision reliability" (p. 8, l. 622–623) | Only measurability shown; RF/LLM-RF pooled into accuracy in DA figures. | Not supported (W4b) |
| 32 | Contribution 2: thresholds "and the counts at which we observe decision reliability" (p. 2, l. 107–112) | Table 7 gives only above-chance thresholds; no per-benchmark DA table. | Partly supported (W7) |
| 33 | Contribution 1: open ladder and measurements (p. 2, l. 105–106) | "All artifacts will be publicly released upon publication." (footnote 1); not available for review. | Promised (not verifiable) |
| 34 | LLM-RF "introduces no length cue" (p. 25, l. 1829–1832) | Length checked only; other cues not; no-exposure pass rates suggest a cue. | Partly supported (W5) |
| 35 | At 3B, tasks above chance rise "from 612 to 778 of 933 (+27%)" (p. 35, l. 2159–2161) | 778/612 = 1.271 (recomputed); total 933 vs 938 elsewhere. | Supported (count mismatch minor) |
| 36 | Cross-language HellaSwag DA 0.78 / 0.79 / 0.45 (p. 35, l. 2135–2141) | Heatmap not read in detail. | Not checked |
| 37 | Table 2: D = 100N, tied embedding "101M at 90M and 302M at 1.7B" (p. 16, l. 1397–1398) | Recomputed: steps × batch × 4,096 = D within 0.2% (19 rows); 100.7M and 302.0M. | Supported |

## References (BibTeX)

Added or corrected references used in this review. Each was checked on a primary source (arXiv abstract page, ACL Anthology XML, or the proceedings page recorded in an earlier check, as noted).

```bibtex
@inproceedings{heineman2025signal,
  title     = {Signal and Noise: A Framework for Reducing Uncertainty in Language Model Evaluation},
  author    = {Heineman, David and Hofmann, Valentin and Magnusson, Ian and Gu, Yuling and Smith, Noah A. and Hajishirzi, Hannaneh and Lo, Kyle and Dodge, Jesse},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {38},
  pages     = {19286--19327},
  year      = {2025},
  doi       = {10.52202/085713-0576},
  url       = {https://arxiv.org/abs/2508.13144},
  note      = {Page range checked on the publisher page of the DOI (proceedings.com, 17 Nov 2026)}
}

@article{schaeffer2024elusive,
  title   = {Why Has Predicting Downstream Capabilities of Frontier {AI} Models with Scale Remained Elusive?},
  author  = {Schaeffer, Rylan and Schoelkopf, Hailey and Miranda, Brando and Mukobi, Gabriel and Madan, Varun and Ibrahim, Adam and Bradley, Herbie and Biderman, Stella and Koyejo, Sanmi},
  journal = {arXiv preprint arXiv:2406.04391},
  year    = {2024},
  url     = {https://arxiv.org/abs/2406.04391}
}

@inproceedings{balepur2024artifacts,
  title     = {Artifacts or Abduction: How Do {LLMs} Answer Multiple-Choice Questions Without the Question?},
  author    = {Balepur, Nishant and Ravichander, Abhilasha and Rudinger, Rachel},
  booktitle = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages     = {10308--10330},
  year      = {2024},
  doi       = {10.18653/v1/2024.acl-long.555},
  url       = {https://arxiv.org/abs/2402.12483}
}

@inproceedings{artetxe2020translation,
  title     = {Translation Artifacts in Cross-lingual Transfer Learning},
  author    = {Artetxe, Mikel and Labaka, Gorka and Agirre, Eneko},
  booktitle = {Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  pages     = {7674--7684},
  year      = {2020},
  doi       = {10.18653/v1/2020.emnlp-main.618},
  url       = {https://arxiv.org/abs/2004.04721}
}

@inproceedings{paperno2016lambada,
  title     = {The {LAMBADA} dataset: Word prediction requiring a broad discourse context},
  author    = {Paperno, Denis and Kruszewski, Germ{\'a}n and Lazaridou, Angeliki and Pham, Ngoc Quan and Bernardi, Raffaella and Pezzelle, Sandro and Baroni, Marco and Boleda, Gemma and Fern{\'a}ndez, Raquel},
  booktitle = {Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages     = {1525--1534},
  year      = {2016},
  doi       = {10.18653/v1/P16-1144},
  url       = {https://arxiv.org/abs/1606.06031}
}

@inproceedings{zellers2019hellaswag,
  title     = {{HellaSwag}: Can a Machine Really Finish Your Sentence?},
  author    = {Zellers, Rowan and Holtzman, Ari and Bisk, Yonatan and Farhadi, Ali and Choi, Yejin},
  booktitle = {Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics},
  pages     = {4791--4800},
  year      = {2019},
  doi       = {10.18653/v1/P19-1472},
  url       = {https://arxiv.org/abs/1905.07830}
}

@article{clark2018arc,
  title   = {Think you have Solved Question Answering? Try {ARC}, the {AI2} Reasoning Challenge},
  author  = {Clark, Peter and Cowhey, Isaac and Etzioni, Oren and Khot, Tushar and Sabharwal, Ashish and Schoenick, Carissa and Tafjord, Oyvind},
  journal = {arXiv preprint arXiv:1803.05457},
  year    = {2018},
  url     = {https://arxiv.org/abs/1803.05457}
}

@article{hoffmann2022chinchilla,
  title   = {Training Compute-Optimal Large Language Models},
  author  = {Hoffmann, Jordan and Borgeaud, Sebastian and Mensch, Arthur and others},
  journal = {arXiv preprint arXiv:2203.15556},
  year    = {2022},
  url     = {https://arxiv.org/abs/2203.15556}
}

@article{penedo2024fineweb,
  title   = {The {FineWeb} Datasets: Decanting the Web for the Finest Text Data at Scale},
  author  = {Penedo, Guilherme and Kydl{\'i}{\v{c}}ek, Hynek and Ben Allal, Loubna and Lozhkov, Anton and Mitchell, Margaret and Raffel, Colin and Von Werra, Leandro and Wolf, Thomas},
  journal = {arXiv preprint arXiv:2406.17557},
  year    = {2024},
  url     = {https://arxiv.org/abs/2406.17557}
}

@article{loshchilov2017adamw,
  title   = {Decoupled Weight Decay Regularization},
  author  = {Loshchilov, Ilya and Hutter, Frank},
  journal = {arXiv preprint arXiv:1711.05101},
  year    = {2017},
  url     = {https://arxiv.org/abs/1711.05101}
}

@article{grattafiori2024llama3,
  title   = {The {Llama} 3 Herd of Models},
  author  = {Grattafiori, Aaron and Dubey, Abhimanyu and others},
  journal = {arXiv preprint arXiv:2407.21783},
  year    = {2024},
  url     = {https://arxiv.org/abs/2407.21783}
}

@article{chang2026globalpiqa,
  title   = {Global {PIQA}: Evaluating Commonsense Reasoning Across 100+ Languages and Cultures},
  author  = {Chang, Tyler A. and Arnett, Catherine and Sadallah, Abdelrahman and Eldesokey, Abdelrahman and Kashar, Abeer and others},
  journal = {arXiv preprint arXiv:2510.24081v2},
  year    = {2026},
  url     = {https://arxiv.org/abs/2510.24081v2},
  note    = {Version 2, 29 May 2026; v1 (28 Oct 2025) is titled "Global PIQA: Evaluating Physical Commonsense Reasoning Across 100+ Languages and Cultures"}
}

@inproceedings{hovy2016social,
  title     = {The Social Impact of Natural Language Processing},
  author    = {Hovy, Dirk and Spruit, Shannon L.},
  booktitle = {Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)},
  pages     = {591--598},
  year      = {2016},
  doi       = {10.18653/v1/P16-2096},
  url       = {https://aclanthology.org/P16-2096/}
}
```
