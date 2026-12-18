# Co-author briefing, 2026-12-08: new analyses and camera-ready plan

All intervals are 95 %. "pts" = accuracy points; BPB effects are % gain (−100·ln BPB). Every number below has a script and CSV in the repo (uncommitted); paths are given per section. Details and the full TODO list: [camera_ready_fixes.md](camera_ready_fixes.md).

## Decisions needed today

1. **Belebele LLM-RF (§4.2):** qualify the sentence and read it against the English-only floor, or report RF as the Belebele reformulation (§1).
2. **9th page:** which of A (reference noise in §5), B (cost of wrong decisions + recommendations), C (small generalisation table) (§5).
3. **Appendix additions and cuts:** which of the shortlisted analyses go in, and whether the App. E near-tie block (no generator) is cut (§5).
4. **New analyses in the paper:** language dependencies (§2) and benchmark agreement (§3): appendix, 9th page, or website only.
5. **App. G numbers that changed after porting the scratch scripts** (§4).
6. **ATLAS:** in or out of the paper (§6).
7. **Reviewer weaknesses:** confirm the recommended option per topic and the owed rebuttal promises (§0).

## 0. Reviewer weaknesses, our answers and options

Sources: R1 = Uas1 (Overall 3, Soundness 3, Confidence 4), R2 = LHi5 (3, Soundness 4, Confidence 4), R3 = z9kP (2.5, Soundness 2.5, Confidence 3); AC = the AC assessment of our 28 Nov draft (`arr-ac-review.md`); Auto = the automated review (`arr_review_auto.md`, secondary, Overall 2.5). **Posted rebuttal** = the short 1 Dec version (`google_docs_simpler.md`); R3 received R1's answers for W1/Q1 and Q2. Only its promises are owed. The 29 Nov draft (`arr-review-full-answer.md`) was not posted: it is marked "unposted draft" below. Appendix letters follow the current `main.tex` (A ladder, B data, C evaluation, D measurability, E agreement, F anticipation, G generalisation). Status: **Paper** = answered in the current paper; **Rebuttal** = answered in the posted rebuttal only; **Partial**; **Open**.

| Id | Who | Weakness (one line) | Status |
|---|---|---|---|
| R1-W1, R3-Q2 | R1, R3; AC cross-cutting #1, #4 | DA counts all reversals alike; the cost of a wrong decision is not quantified | Partial: App. E plus one sentence in §5.4. The posted answer gave only literature |
| R1-W2a, R3-W1, R3-Q1 | R1, R3 (R3's only concern); AC top-5 #4 | Conclusions rest on ≤1.7B and a few 3B runs: do they hold at larger scale? | Partial: App. G plus 3 lines in §5.3. Public-model agreement is in neither paper nor posted rebuttal |
| R1-W2b | R1 | Fixed 50 % English share and one recipe | Paper (App. G replication). The rationale is in the rebuttal only |
| R1-W3 | R1 | Table 3 and App. E.6 list different 3B configurations | Paper (fixed in the App. A table) |
| R1-C1 | R1; AC R2 #10 | The LLM reformulation is checked by hand in only six languages | Paper (App. D judge, Limitations). The promised per-language tables are open |
| Auto-W5 | Auto | LLM-RF Belebele may contain a surface cue | Open (App. D hedged, §4.2 not; decision 1) |
| R2-W1 | R2; AC top-5 #2; Auto-W2 | How much low agreement is noise in the single-seed reference? | Partial: App. E and the §5 Summary box. The §5 body promise is open |
| R2-W2 | R2; AC top-5 #3; Auto-W4c | No English-only control for the "surrogates don't transfer" claim | Paper (App. F, intro, §6) |
| R2-C1 | R2 | Unfinished sentence at L381–382 | Paper (fixed) |
| R3-Q3 | R3 | Sensitivity to benchmark coverage in low-resource languages | Partial: App. G. The promised per-language counts are `[TODO]` |
| R1, R3 repro | R1 (Datasets 1), R3 (Datasets 1, Software 1) | Nothing released yet | Rebuttal (release promise). The data licence is undecided |
| Auto-W1, W3, W4, W7 | Auto | Fig. 3 selects tasks on the outcome; few DA intervals; overclaims; guide half delivered; decay confound | Partial: unselected headline with CI in the §5 box. §5.2 wording and 14 `[TODO: CI]` are open |
| Auto-W3 (SNR) | Auto | SNR definition chosen among 22 on the evaluation data | Open |
| Auto-W6, W8 | Auto | Counts contradict; positioning against prior work | Partial: accounting table (App. C) and bBPB credited to Heineman et al. No Related Work paragraph |

### 0.1 Cost of wrong decisions (R1-W1, R3-Q2)

- **Context:** R1: the authors "do not quantify how much performance is lost when selecting a configuration based on a small model". R3-Q2 asks for the "practical performance regret". The AC wants near-chance DA tied to the cost result (cross-cutting #1), wants single-task loss called close to a coin flip (R1 #5), and wants 90M explained (#4).
- **TL;DR:** The paper already goes beyond what we posted: the cost analysis is in App. E, but the main text gives it one sentence.
- **What we answered:** that DA is the standard unweighted measure (DataDecide, Heineman et al.), plus literature on what mixture decisions cost: Wang et al. 2026 regret > 0.25 validation loss; Ye et al. 48 % more steps; Xie et al. 2.6× fewer steps; Liu et al. up to 14.6 pts on one task. Owed: an intro sentence on the cost of proxy decisions, now done (intro, 14.6 pts and 0.25). In the paper: App. E "Single tasks forgo much of the gain", the §5.4 sentence, and a Conclusion pointer.
- **Options:**
  - **A (recommended; 9th page B, ~20 lines).** Expand §5.4 to 4–5 lines and restore the commented-out recommendations in `05_conclusions.tex`:
    - Single task: loses 39–42 % of the attainable gain (within [35, 47], excludes 50 %), 0.72–0.76 pts per decision (within [0.60, 0.91]). Say "close to a coin flip's 50 %". The single-axis value, 45–47 % (within [38, 52]), covers 50 %.
    - Suite mean: 7–14 % from 175M (within [4, 37]). At 90M it loses 60 % [23, 74], so the recommendation is to decide at 175M or above.
    - Clear decisions are rare: 10–15 % of pairs exceed two seed SDs (within [8, 20]), and proxies reverse 2.9–4.9 % of all decisions this way (within [2.0, 6.4]).
    - Recommendations: check the gate at the per-language budget; score the answer text; prefer bBPB/BPB at small proxies; decide on suite means at ≥175M; treat gaps below one seed SD as ties or average seeds.
  - **B (appendix, optional, from the unposted draft):** a compute break-even. A proxy saves 682–1,140 node-hours per decision and pays off up to final models of ~12–16B on the suite mean. State both assumptions: the 1B → 1.7B accuracy slope and 100 tokens per parameter. Risk: the 3B node-hours are undercounted (`sacct -D` fix pending). Never claim "bBPB loses less" (ledger L14: not detectably different).

### 0.2 Reference noise (R2-W1, Auto-W2)

- **Context:** R2: "check how much of the low agreement is actually due to noise in the reference model". This is the best-rated reviewer (Soundness 4). AC top-5 #2: near-chance DA must read as "effects below seed noise", not "proxies fail". The auto review flags it [*].
- **TL;DR:** Answered in the rebuttal and in App. E. The main text has only the Summary-box numbers, so the owed "§5: DA by reference gap" is half kept.
- **What we answered:** accuracy DA is at chance (0.48–0.51) below 1 seed SD and 0.71–0.84 above 3. In item-SE units it rises from around chance to 0.74–0.80. Owed: "§5: DA by reference gap" and an appendix with DA by gap, 5-fold item noise and the 3-seed tests. In the paper:
  - App. E: `tab:da_ref_noise`; a ceiling of 0.72/0.76, with item noise explaining 58–63 % of the distance to 1 `[TODO: CI]`; seed averaging on the English-share ladder (+0.07 [0.03, 0.12] at 175M, +0.11 [0.04, 0.19] at 600M with the third seed).
  - The §5 Summary: >3 seed SDs 0.77 [0.62, 0.88] single-axis, 0.83 [0.75, 0.90] all pairs.
  - A Limitations sentence.
- **Options:**
  - **A (recommended; 9th page A, ~22 lines).** Move `tab:da_ref_noise` to §5.4 (4×4, ~14 lines). Replace "Accounting for near-tied scores as expected increases DA…" with a 6–8-line paragraph: DA at chance below one unit (0.46–0.51), 0.74–0.83 above three, half the decisions under one item SE, and the seed-averaging gains (350M: +0.02 [−0.07, +0.10]). This closes the owed promise.
  - **B (with A if the loader is run anyway):** fix rule 5 being applied after pooling (open item 2). The >3 row moves to ~0.80/0.84 and the range to ~0.76–0.84. The bias is conservative, so leaving it is defensible.
  - **C (recommended cut):** drop the App. E near-tie block (`tab:da_tolerance`, `fig:da_tolerance`, `fig:effect_categories`). It has no generator, `tab:da_ref_noise` supersedes it, and the cut saves ~1 page.
  - TODO: fill the 4 `[TODO: CI]` of the ceiling paragraph. Keep the hedge that 1.7B has no replicate seeds.

### 0.3 Generalisation beyond 1.7B/3B (R1-W2a, R3-W1/Q1, R1-W3)

- **Context:** R1: "unclear whether the observed decision reliability patterns extend to substantially larger models". R3's primary concern: "How confident are the authors that the … patterns generalize beyond the 3B reference scale?". R3 is the borderline reviewer (2.5). AC top-5 #4: answer with calibrated confidence and the fixed-ratio public result. R1-W3: the 3B configurations disagree between Table 3 and App. E.6.
- **TL;DR:** App. G answers this with controlled 3B evidence and public-model measurability. The most direct above-3B evidence (public-model agreement and the fixed-ratio result) is in neither the paper nor the posted rebuttal.
- **What we answered:**
  - Measurability: 66 % → 83 % of tasks above chance from 1.7B to 3B, and 88–99 % for 11 public 7–70B models.
  - Agreement: no improvement against 3B in any of the 3 settings, and no detectable change at a matched size ratio.
  - Configuration gaps stay at a median 0.63–0.78 pts from 90M to 3B.
  - Reliable families stay ahead: +0.12 [0.08, 0.16].
  - R1-W3: E.6 is correct, and Table 3 is fixed (now in App. A).
  - Owed: the App. G generalisation appendix (done) and the Table 3 fix (done).
  - In the paper: App. G `tab:generalisation`; §5.3 (DA 0.50 [0.48, 0.52] against either reference, matched ratio +0.00 [−0.02, +0.02]); Limitations.
- **Options:**
  - **A (recommended; 9th page C, ~18 lines).** A 4–5-row extract of `tab:generalisation` in §5.3, replacing ~3 of the current 6 lines on 3B. Rows:
    - Tasks above chance: 66 % → 83 %.
    - Matched-ratio DA: +0.00 [−0.02, +0.02], captioned "changes below ~0.15 cannot be ruled out".
    - Reliable families against 3B: +0.12 (after the port the interval is [0.09, 0.15]).
    - English-share ρ = 0.70 [0.53, 0.88].
  - **B (recommended, App. G: 2 rows and 3 sentences; from the unposted draft).** Public-model agreement:
    - DA 0.712, only +0.089 [0.035, 0.148] above the 0.623 expected under independence (κ ≈ 0.24), over four families and six pairs.
    - At a fixed size ratio, agreement does not change with size: −0.015 [−0.071, +0.054] per tenfold size.
    - It falls as the size gap grows: −0.103 [−0.132, −0.060] per tenfold ratio.
    - Risks: between-lab, not controlled. Port `matched_bench.py` first. Never write "holds" or "rises". The benchmark selection does not transfer to public models (−0.009; the ported interval is [−0.300, +0.136]).
  - **C (cheap, Limitations):** one calibrated sentence (AC R3 #1): direct controlled evidence at 3B, indirect evidence beyond.
- **TODOs (App. G port, §4 of this briefing):**
  - Reliable families: 3B interval [0.08, 0.16] → [0.09, 0.15]. Quote only single-axis accuracy.
  - Check that §5.3's [0.48, 0.52] is the either-reference figure, not the matched one (ported lower bound 0.486).
  - The 66 % → 83 % row needs its `[TODO: CI]`.
  - Port the coverage split (open item 6).
  - Already consistent in the paper: DA-target [−0.02, 0.00]; gap ratio ×0.94 [0.72, 1.37], with the caption now excluding it from "tasks only".

### 0.4 Fixed English share and other recipes (R1-W2b)

- **Context:** R1: "fixed 50 % English allocation … unclear whether [patterns] extend to … different multilingual pretraining strategies".
- **TL;DR:** The replication is in the paper. Why we fixed the share is said only in the rebuttal.
- **What we answered:** we fixed the share by design, because per-language data share dominates performance (curse of multilinguality: Conneau et al. 2020; Chang et al. 2024). A 36-model ladder at 30/60/90 % English replicates the main findings (family rankings ρ 0.70). Owed: covered by the App. G promise (done). In the paper (App. G):
  - DA change with proxy size +0.05 [−0.01, +0.12].
  - Measurability +8.7 pts [1.0, 18.0], against 13.3 [6.0, 22.0] on our ladder.
  - Family rankings ρ = 0.70 [0.53, 0.88]; 0.54 [0.25, 0.75] against our 1.7B reference.
  - The share decision reaches DA 0.66–0.72 against 0.53–0.54 for our ladder's decisions.
- **Options:**
  - **A (recommended, 1–2 lines in §3 or App. B):** the rationale sentence. XLM-R (Conneau et al. 2020) is not in `custom.bib` yet; Chang et al. 2024 is.
  - **B (only if ATLAS is in, decision 6):** at fixed English tokens, English BPB does not detectably rise with K (elasticity 0.0014 [−0.0016, 0.0042], ≤ ~1.4 % BPB from K = 2 to 50). The one large English effect is L1 → L2, +4.3 % BPB. One sentence, after the rq15 README settles.
  - **C (website or App. E):** rq06 says the same from our side. Per-language BPB follows token share (+5.8 [+5.5, +6.1] per ln share), not count (+0.17 [−0.02, +0.47] per ln L).

### 0.5 English-only control: is it multilinguality? (R2-W2)

- **Context:** R2: "I did not see a clean English-only analysis on this same model ladder". AC top-5 #3: concede that the attribution changes, give the ±0.2 power, don't call it a sharpening.
- **TL;DR:** Done. The control is in App. F, and the intro and §6 claims were revised as promised.
- **What we answered:** SNR reaches ρ 0.62 on both English and non-English tasks of the same 14 benchmarks, and 18 of 22 SNR definitions show no detectable difference. We committed to revising the intro/§6 claim and adding the full surrogate table. In the paper:
  - Intro: "correlate only moderately … and no better on English benchmarks".
  - §6: one sentence.
  - App. F: −0.01 [−0.19, +0.16]; all benchmarks −0.16 [−0.32, +0.04]; differences up to ~0.2 not excluded; `tab:english_control_22`.
- **Options:**
  - **A (recommended, App. F, 2 sentences; from the unposted draft):** the DataDecide reproduction says what weakens SNR–DA: the number of configurations, not the language. SNR predicts DA at ρ = 0.89 [0.44, 0.96] with 25 recipes, and at a median of 0.56 with 4 (95 % of subsets within [0.21, 0.79]). Do not re-enable `app_07_snr_monolingual.tex`: its headline is the claim the control overturned.
  - **B (appendix, half a page; decision 4):** answer the follow-up R2 would ask ("then what is multilingual-specific?") with rq06 (§2 of this briefing), replacing the HellaSwag example. A same-subfamily partner lifts untrained Latin-script languages by +1.3 pts [+0.6, +2.0] (BPB +6.6 % [+3.9, +9.7]). A Spanish partner lifts Portuguese HellaSwag by +4.8 [+1.8, +7.8]. Removing Russian costs Ukrainian MultiBLiMP −18.8 [−26.6, −11.1]. Caveat: one seed per effect.
  - Do not add rq13's English-only DA comparison: it is confounded, because L1 decisions change the English data.

### 0.6 Surrogates and SNR robustness (Auto-W3; R2 summary)

- **Context:** the auto review says the SNR definition is "selected among 22 candidates on the same data on which it is evaluated" and that Fig. 4 pools accuracy and bBPB. R2's summary reads the surrogates as "not reliable enough".
- **TL;DR:** The §6 ρ values now carry intervals, and App. F splits them by scoring. The selection-on-the-same-data objection is answered nowhere yet.
- **What we answered:** nothing beyond the English control (0.5). No promise is owed.
- **Options:**
  - **A (recommended, App. F, 2 sentences):** a held-out choice of SNR definition gives r 0.53 [0.50, 0.57], equal to in-sample. Raw (not detrended) noise drops ρ to 0.19–0.48, the disclosure that "depends strongly on how noise is defined" invites.
  - **B:** move the per-size ρ intervals repeated in §6 ¶3–4 to App. F (CI table #17–19) and keep them once in the Summary.
  - **C (one clause):** rq03: seed noise is 1.75× the detrended checkpoint noise.

### 0.7 Reformulation validity (R1-C1, Auto-W5)

- **Context:** R1 asks for "a more systematic check of whether reformulation preserves question meaning". The auto review notes that LLM-RF Belebele passes with at most 440K tokens of the language: "a surface cue rather than reading comprehension". AC R2 #10 says never claim the judge proves meaning is preserved.
- **TL;DR:** The meaning check is done and in the paper. The new floor analysis (§1) shows that LLM-RF Belebele partly passes without the language, and §4.2 still says model-based reformulation "yields further improvements" without a caveat (decision 1).
- **What we answered:** a judge blind to the answer finds a meaning change in 1.3 % [0.9, 1.8] of 3,060 rewrites. It passes 300/306 broken controls and 102/102 unchanged ones. Dropping the flagged items moves DA by −0.004 to +0.001.
  - Owed: an appendix with "the judge's prompt, annotations and per-language tables". The prompt figure and score table are done. **Per-language tables are still owed**: the paper only says per-item judgements are released with the code.
  - The App. D paragraph title is already "An LLM judge finds few meaning changes", so the rename listed in §5 of this briefing looks done.
  - In the paper: App. D judge paragraph and `tab:llm_judge`; the App. D Belebele caveat; Limitations.
- **Options:**
  - **A (minimum, recommended):** qualify §4.2 in one sentence and read LLM-RF Belebele against the English-only floor: 9.1 [8.2, 10.1] pts above chance against 5.0 [4.4, 5.6] for RF, an LLM-RF gain of 4.2 [3.6, 4.8]. INCLUDE has no such cue (floor +1.4 [0.5, 2.3], gain −0.1 [−0.6, +0.4]).
  - **B (A plus App. D, ~1/3 page, figure `english_only_floor_belebele_paper.png`):** the mechanism.
    - Overlap explains at most ~60 % of the gain: an overlap-only rule gains +2.5 [1.1, 4.0].
    - The Romance family floor is 16.6 [15.1, 18.1].
    - A trained 1.7B L50 model gains +9.5 [5.3, 13.5] on overlap-favoured items against +3.8 [1.4, 6.3] on the rest.
  - **C:** report RF as the Belebele reformulation and keep LLM-RF for INCLUDE. It is cleaner, but it rewrites §4.2's "every model size passes" and Fig. 7's reading.
  - Not run: passage-removed scoring (`make_ablation_tasks.py` is ready; it needs a cluster job and approval).
- **TODOs:**
  - Reconcile App. D's "7–9 pp above chance on average against 3–4 pp for RF" with the new 9.1 / 5.0.
  - Reconcile `camera_ready_fixes.md`'s 9.1 [8.2, 10.4] with the new [8.2, 10.1].
  - Fill the `[TODO: CI]` on the DA change in the judge paragraph.
  - Add the per-language judge table, or a website pointer if co-authors accept that for the promise.

### 0.8 Benchmark coverage and low-resource languages (R3-Q3)

- **Context:** R3: "How sensitive are the findings to multilingual benchmark coverage, particularly for low-resource languages?". AC R3 #5–6: say that the tiers are a resource axis and that power is low.
- **TL;DR:** Answered in App. G. The owed per-language counts are still `[TODO: confirm upload]`.
- **What we answered:** with 1B proxies, DA is 0.49 for the 11 lowest-coverage languages against 0.58 for the 11 highest, with no difference at 600M. Owed: a "new appendix on benchmark coverage: the per-language counts and the coverage-group comparison". In the paper: the App. G paragraph and table row (+0.09 [−0.08, +0.23]), which notes the confound with training data and that differences below ~0.25 go undetected; App. C language coverage (English 31 benchmarks, median of eight for the other 49).
- **Options (open item 4):**
  - **A (recommended, matches the promise):** a one-column appendix table of the 50 languages with their counts, ~1/3 page.
  - **B:** name the 11 + 11 languages in the text (2 lines).
  - **C:** upload the counts to the website and keep the pointer. This is the weakest reading of "appendix".
  - Optional: rq09 (§3) finds that benchmarks covering more languages are less consistent (ρ = −0.45 [−0.74, −0.05]). Port the coverage split to `review_coverage.py` first (open item 6).

### 0.9 Task selection in Fig. 3, intervals and overclaims (Auto-W1, W3, W4, W7)

- **Context:** the auto review's [*] points:
  - Fig. 3 keeps tasks with median DA ≥ 0.66 and pools accuracy with bBPB, while accuracy DA rises with size in the appendix.
  - No DA intervals; the temperature claim rests on four pairs.
  - Overclaims (W4a–g); the guide is half delivered; the "how early" result overlaps with the LR decay (W7).
  - No ARR reviewer raised these. They are the first soundness objections a new reader would raise.
- **TL;DR:** Partly fixed. The §5 Summary now gives the unselected accuracy DA, 0.50–0.56 (within [0.47, 0.60]). W4b, W4c and W4d are reworded. §5.2 still says "no consistent improvement with increasing model size", the intro still claims tokens, format and scoring matter "more than changes to proxy model size" (W4a), and 14 `[TODO: CI]` remain (10 in the main text).
- **What we answered:** nothing (not a reviewer point). Nothing is owed.
- **Options:**
  - **A (recommended, appendix item 1, ~1/3 page):** DA per scoring rule, unselected, with the no-signal null.
    - Accuracy DA rises +0.06 [0.01, 0.11] from 90M to 1B (multi-axis; [−0.00, 0.12] with benchmarks resampled; single-axis +0.04 [−0.02, 0.09]).
    - bBPB beats accuracy by 0.20 [0.10, 0.26] at 90M and 0.10 [0.03, 0.14] at 1B.
    - The Fig. 3 selection sits 0.07–0.17 above the unfiltered tasks. The null is 0.47 (0.45–0.49).
    - Soften §5.2 to "at most a modest rise".
  - **B (appendix item 2, half a column):** DA-ckpt rises 0.07–0.10 between the 80 % and 90 % checkpoints, in the decay. Add one clause in §5.1. Language averages raise accuracy DA by 0.05–0.08.
  - **C (appendix item 4, ~half a page):** a compressed per-benchmark guide, which backs contribution 2. Unselected, only HellaSwag (accuracy and bBPB) and XStoryCloze bBPB reach τ = 0.75, all at 1B.
  - **D (decision 4):** the rq09 agreement heatmaps (§3). HellaSwag and per-language BPB at the proxy predict other benchmarks' 1.7B accuracy ranking better than those benchmarks predict themselves (+0.05 [+0.01, +0.08] and +0.05 [+0.01, +0.09]).
  - CIs: keep the 4 that carry claims and still need computing: the two §4.1 token comparisons and temperature-vs-rest, each as one difference interval, and per-language BPB 0.74–0.94. Move the other 13 (CI table above).

### 0.10 Presentation, positioning, reproducibility (R2-C1, Auto-W6, W8; R1/R3 repro)

- **Context:** R2 flags the unfinished sentence at L381–382. The auto review flags inconsistent counts (W6), and asks to credit Heineman et al. for bBPB and to separate confirmations from new results (W8). R1 and R3 scored Datasets 1 and R3 scored Software 1.
- **TL;DR:** The fixes are in. Positioning and the release licence are open.
- **What we answered:** the L381 fix, and the release of all checkpoints, evaluation results, reformulated benchmarks and code. Owed: the release and "new results on the project page". In the paper: L381 fixed; `tab:app_accounting` (App. C) maps the considered benchmarks to each figure's population; bBPB is introduced "following Heineman et al." (App. C).
- **Options:**
  - **A (optional, 9th page D, ~10 lines):** a Related Work paragraph on proxies for pretraining decisions: DataDecide, DoReMi, RegMix, Wang et al.; OLMES/FineTasks for formats. Today DataDecide appears only in the intro.
  - **B (required before release):** decide the data-mixture licence. Models and checkpoints are Apache 2.0; reformulated benchmarks follow each source licence.
  - **C (owed):** push the new results to the project page.

### 0.11 Camera-ready TODOs with no reviewer weakness

- `utils.finals` returns 71 non-final bBPB rows. Filter `frac > 0.99`, regenerate with `FORCE=1` and check `facts.py`. Effect ≤ 0.0005; no two-decimal number changes.
- `check_rules.py` rule 18 false positive on `review_english_reading.py`.
- 3B node-hours undercounted (1,216 against a floor of ~1,537 per run). Rerun `sacct -D` (read-only) and update `plan/compute-costs` and the ledger.
- Page budget: the Conclusion is at the top of p. 9. Every main-text addition beyond options A–C of §5 needs an offsetting cut.
- Appendix cuts unrelated to reviewers: merge the two full-page curve grids of App. D (~1.5 pages); drop one full-page bBPB figure of App. E (1 page); shrink the English scaling figure to a column.
- rq15 hygiene if ATLAS goes in: two orphan CSVs, the RULES.md rule 10 line, "17×" → 18×.
- A clean five-lens review round before submission; run `/review-snr` before each commit.

## 1. Belebele: English-only models pass the LLM rewrite without the language

Scripts and figures: `src/signal-and-noise/analysis/rq00_task_reformulation/review3/` (README section "Why do English-only runs pass LLM-RF Belebele?"). Proposed figure: `review3/english_only_floor_belebele_paper.png`.

| English-only 1.7B, pts above chance | LLM-RF | RF | LLM-RF gain |
|---|---|---|---|
| All non-English (58 variants) | 9.1 [8.2, 10.1] | 5.0 [4.4, 5.6] | 4.2 [3.6, 4.8] |
| Native Latin | 11.3 [9.9, 12.8] | 6.2 [5.4, 7.1] | 5.1 [4.2, 6.0] |
| Romanised | 5.3 [3.9, 6.5] | 2.6 [1.2, 3.5] | 2.7 [1.0, 4.5] |
| Non-Latin | 7.6 [7.0, 8.3] | 4.1 [3.6, 4.6] | 3.5 [2.9, 4.1] |
| Romance family | 16.6 [15.1, 18.1] | | 7.2 |

- **Why the LLM judge did not catch it:** the judge checked meaning preservation (1.3 % changed). It did not test whether an item can be solved without reading the language.
- **Passage overlap explains at most ~60 % of the gain.** The rewrite keeps the correct option's overlap with the passage but lowers the distractors'. A pure "pick the most-overlapping option" rule gains +2.5 pts [1.1, 4.0] from the rewrite, against the 4.2-pt gain. The rest fits partial reading through cognates (highest on Romance, grows with model size).
- **Trained models show the same pattern:** the 1.7B L50 model gains +9.5 [5.3, 13.5] on overlap-favoured items against +3.8 [1.4, 6.3] on the rest.
- **Not run:** passage-removed scoring on our English-only model (no model on the Hub; a cluster script `review3/make_ablation_tasks.py` is ready). No item-level English-only scores exist.
- **Recommendation:** qualify §4.2 and read LLM-RF Belebele against the English-only floor. Do not filter items. If one Belebele reformulation must be chosen, RF is cleaner (floor 5.0 vs 9.1).

## 2. Which languages help or hurt which (rq06)

Script: `analysis/rq06_language_transfer/review3_language_effects.py`; outputs and heatmaps in `rq06_language_transfer/pretraining/predictivity_seeds/review3/`; README section "Which languages help or hurt which". Proposed paper figures: `review3_partner_effects_heatmap_paper.png`, `review3_examples_heatmap_paper.png`.

**Partner effects on untrained languages** (six swaps pooled: L2 Spanish/Chinese/Russian; scheme B vs A at L8/15/30; bootstrap over target languages):

| Relation to partner | Target script | Accuracy (pts) | BPB (%) | Targets (acc / BPB) |
|---|---|---|---|---|
| Same subfamily | Latin | +1.3 [+0.6, +2.0] | +6.6 [+3.9, +9.7] | 13 / 24 |
| Same subfamily | non-Latin | +3.2 [+0.8, +7.3] | +6.3 [+3.3, +9.6] | 7 / 21 |
| Same family only | Latin | +0.4 [+0.2, +0.8] | | 29 |
| Same family only | non-Latin | +0.4 [+0.2, +0.7] | | 23 |
| Same script only | Latin | +0.04 [−0.04, +0.13] | −0.7 [−1.9, +0.8] | 20 / 15 |
| Same script only | non-Latin | −0.2 [−1.5, +0.8] | +5.1 [−0.8, +11.3] | 6 / 5 |

- Partners help untrained languages of the same subfamily; family helps a little; a shared Latin script alone does nothing. A shared non-Latin (Cyrillic) script lifts BPB of Kazakh, Kyrgyz and Mongolian (+14–15 % in the swaps that drop Russian) but not their accuracy (5–6 targets: read with care).
- For languages both configurations already train, a partner makes no visible difference (accuracy −0.13 [−0.26, −0.01]).

**Language count vs token share** (each language's score on ln L and ln share jointly, scheme A at every L plus AT3 at L15/30/50; ln L and ln share correlate −0.61, −0.36 within a language and size):

| Scoring | Count (per ln L) | Share (per ln share) |
|---|---|---|
| Per-language BPB | +0.17 [−0.02, +0.47] | +5.8 [+5.5, +6.1] |
| Accuracy | −0.42 [−0.62, −0.28] | +0.34 [+0.20, +0.48] |
| bBPB | −0.8 [−1.3, −0.5] | +3.5 [+3.0, +4.1] |

- **BPB follows the token share only.** The slope fitted on non-English languages predicts English's L1→L2 BPB loss (−4.2 % observed, −0.25 % [−0.64, +0.15] left).
- **Accuracy has a real cost of adding languages at fixed share:** about −0.29 pts per doubling of L. From a language's first L to L50, accuracy −0.30 pts (count part −0.44), bBPB −0.98 % (about half each), BPB −1.06 % (share part −1.40).
- **By resource tier (accuracy, first L → L50):** L8 languages −0.6 [−0.7, −0.4], L15 −0.2 [−0.4, −0.1], L30 −0.1 [−0.2, −0.0]. Russian loses ~2 pts (share 50 % → 10 %).

**New examples like HellaSwag** (same sign at all six sizes; t interval over sizes):

| Example | Effect |
|---|---|
| Spanish partner → Portuguese HellaSwag | +4.8 pts [+1.8, +7.8] (+8.3 at 1.7B); Portuguese BPB +17.8 % [+16.5, +19.1] (+21.9 % against the ZH partner) |
| Spanish partner → French / Italian HellaSwag | +2.2 [+0.6, +3.8] / +2.0 [+0.5, +3.5] |
| Removing Russian → Ukrainian / Belarusian MultiBLiMP | −18.8 [−26.6, −11.1] / −15.3 [−20.6, −10.0]; Ukrainian BPB −50.7 % |
| Romance list at L8 → Portuguese / Catalan HellaSwag | +2.5 [0.8, 4.2] / +1.6 [0.2, 3.1] |
| Russian → Kazakh (Cyrillic, Turkic) | +1.3 pts [0.7, 1.9], BPB +26 % |
| Adding languages → Russian HellaSwag, L2 → L50 | −3.9 [−5.0, −2.8] |

**Small vs large:** partner effects on BPB keep their sign from 90M to 1.7B (0.89–1.00 of effects beyond seed noise). Single-task accuracy effects of adding languages do not (a coin flip at every size): the accuracy curse is a small average, not a reproducible per-task effect.

**Task level:** same-subfamily partner, accuracy: median +0.6 pts over 346 tasks, 25 % with an interval above 0 (unrelated targets: 5 %, the false-positive floor).

**Caveats:** one seed per effect; only 3 L2 partners and 3 list swaps; coarse relatedness labels; no bBPB for untrained targets (twins exist only for trained tasks).

## 3. Benchmark agreement (rq09)

Script: `analysis/rq09_benchmark_design/review3_benchmark_agreement.py`; outputs and heatmaps in `rq09_benchmark_design/pretraining/predictivity/review3/`; README section "Benchmark agreement: within a benchmark and across benchmarks". Proposed for the appendix: the heatmaps `review3_agreement_by_scoring_heatmap_mono_axis_paper.png` and `review3_cross_benchmark_da_size_by_target_heatmap_mono_axis_paper.png`, and the figure `review3_cross_benchmark_da_size_common_mono_axis_paper.png`. Setup: 77 single-axis pairs, seed 1904, proxies 90M–1B against 1.7B; intervals resample benchmark families and pairs.

**Do a benchmark's language versions rank configurations alike?** On accuracy, barely more than two different benchmarks of one language do. Scored as BPB, they do.

| At 1.7B | Within a benchmark | Within minus between benchmarks |
|---|---|---|
| Accuracy | 0.57 [0.52, 0.63] | +0.04 [−0.02, +0.09] |
| bBPB | 0.70 [0.66, 0.75] | +0.13 [+0.09, +0.17] |
| Per-language BPB | 0.84 [0.77, 0.92] | +0.24 [+0.16, +0.32] |

- HellaSwag is the one accuracy benchmark with many languages that is consistent: 0.80 [0.72, 0.87] over 26 languages. Belebele RF (0.52), MultiBLiMP (0.49), INCLUDE (0.47–0.49) and Global PIQA (0.45) are at or below chance.
- Format does not explain it (original 0.59, cloze 0.53, LLM rewrite 0.49). bBPB is more consistent than accuracy in all 15 scripts.
- By category, reading comprehension is least consistent (0.45 [0.43, 0.51]); reasoning (BBH, ACP-Bench) and sentiment (NoReC) rank configurations against the other benchmarks (own DA 0.44 and 0.40).

**Does benchmark X at a proxy predict benchmark Y at 1.7B, in the same language?** (accuracy targets, 90M–1B pooled)

| Predictor | Every target | Above chance at proxy and 1.7B (37) | `above_66_either` (21) |
|---|---|---|---|
| The target itself (DA-size) | 0.53 [0.49, 0.57] | 0.53 [0.49, 0.57] | 0.61 [0.54, 0.68] |
| Another accuracy benchmark, vs own | −0.03 [−0.06, 0.00] | −0.03 [−0.06, −0.00] | −0.07 [−0.13, −0.02] |
| Per-language BPB, vs own | +0.05 [+0.01, +0.09] | +0.06 [+0.02, +0.10] | +0.06 [−0.01, +0.13] |
| HellaSwag accuracy, vs own | +0.05 [+0.01, +0.08] | +0.07 [+0.03, +0.09] | +0.08 [+0.04, +0.12] |

- **Another benchmark is never a better predictor than the target itself.**
- **HellaSwag and per-language BPB at the proxy predict the 1.7B accuracy ranking of other benchmarks better than those benchmarks predict themselves.** This holds under every target filter (BPB's interval touches 0 only under `above_66_either`, which inflates the own value). Example: they predict MMLU RF at 0.68–0.69 against MMLU RF's own 0.59.
- **The lead exists on accuracy targets only:** on bBPB targets BPB ties own (0.00 [−0.03, +0.03]). So the lead says accuracy is noisy, not that BPB measures the benchmarks better.
- **Benchmark features:** item count is the one that orders everything (DA ρ = 0.62 [0.36, 0.80]); translated benchmarks are not better; benchmarks covering more languages are less consistent (ρ = −0.45 [−0.74, −0.05]).

**Caveats:** one seed, so no seed null for agreement; many single-benchmark values rest on 2–5 languages; per-task intervals resample pairs only.

## 4. Numbers ported from lost scratch scripts

15 numbers quoted in the paper or rebuttal lived only in scratch folders. All now have committed scripts and CSVs (rq02, rq04, rq10; ledger `arr-review-numbers.md` updated). 12 reproduce exactly. Changes for App. G:
- DA-target 1.7B vs 3B: interval now [−0.02, −0.00] (printed [−0.03, +0.00]).
- Matched size ratio: 3B lower bound 0.49 (printed 0.48).
- Gap ratio 3B/1.7B: 0.944 (printed 0.95); the printed interval is the two-way bootstrap but the caption says tasks only.
- Reliable families out of sample: single-axis accuracy reproduces (+0.12, interval [0.09, 0.15], printed [0.08, 0.16]); the all-pairs, bBPB and per-family values do not and should not be quoted.

## 5. Camera-ready plan

Full version: [camera_ready_fixes.md](camera_ready_fixes.md), section "Proposals for the camera-ready (9th page and appendix)". The posted rebuttal is the 1 Dec simpler draft, so only its promises are owed.

**Promises still open:** reference noise in §5 (option A below); per-language benchmark counts in App. G. (The App. D header "The rewrite preserves meaning", which contradicted the AC's R2 point #10, now reads "An LLM judge finds few meaning changes".)

**The 9th page** (Limitations, Ethics and AI Use do not count; A–C fit together, ~60 lines):
- **A (recommended):** the reference-noise table (DA by size of the 1.7B gap) in §5.4. Answers R2 W1, the AC's second priority, and a rebuttal promise.
- **B:** the cost of wrong decisions (one task forgoes 39–42 % of the attainable gain; the suite mean 7–14 %) plus the commented-out recommendations paragraph in the Conclusion. Answers R1 W1, R3 Q2.
- **C:** a 4–5-row version of the generalisation table in §5.3. Answers R3's only concern and R1 W2.
- **D (optional):** a Related Work paragraph on proxies for pretraining decisions (auto review only).

**Appendix additions, ranked:**
1. DA on the tasks not selected for Fig. 3 (the auto review's top objection). On all tasks DA rises with proxy size by +0.06 [0.01, 0.11], so §5.2's "no consistent improvement" needs softening.
2. Within-run agreement rises mostly during the learning-rate decay; one qualifying clause in §5.1.
3. Public-model agreement is +0.089 [0.035, 0.148] above independence and flat in model size (R3 Q1; now committed).
4. A shortened per-benchmark decision guide (backs contribution 2).
5. Language transfer: the new rq06 examples (§2 of this briefing) replace the single HellaSwag example.
- New candidates from today: the benchmark-agreement heatmaps (§3) and the Belebele English-only floor figure (§1).
- Two sentences on the DataDecide reproduction in App. F (SNR predicts DA at ρ = 0.89 [0.44, 0.96] with 25 recipes, a median 0.56 with 4): they explain the English control.

**Candidate cuts (~4 pages):** the App. E near-tie block (no generator survives); two full-page curve grids merged into one; one redundant bBPB figure; the old HellaSwag transfer example.

**Which CIs stay in the main text** (full table: camera_ready_fixes.md, "Which confidence intervals belong in the main text"). Rule: keep an interval when it carries a claim (headline, a comparison the interval decides, a null result); move it to the appendix when a figure or table already shows it.
- **Keep (9):** the §5 headlines (accuracy DA 0.50–0.56 [0.47, 0.60]; per-language BPB 0.74–0.94, interval to fill; DA above 3 seed SDs 0.77 [0.62, 0.88] / 0.83 [0.75, 0.90]); the 3B nulls (DA 0.50 [0.48, 0.52]; matched ratio +0.00 [−0.02, +0.02]); the single-task cost 39–42 % (within [35, 47], excludes 50 %); the §6 Summary ρ ranges; the token-budget comparisons in §4.1 and the temperature-vs-other-axes comparison in §5.2, each as one interval on the difference.
- **Move (13):** descriptive R² values, within-model and target DA ranges, the English-share replication, the suite-mean cost intervals, and the §6 per-size ρ (repeated three times in §6 today).
- **Space:** moving them saves only 3–5 lines; where intervals sit does not decide the 9-page fit.
- **Open:** 19 `[TODO: CI]` markers remain (12 in the main text, 7 in Apps. D, E and G); 4 of them are "keep" and need an interval computed.

## 6. ATLAS comparison (rq15)

Do our per-language BPB trends reproduce ATLAS's multilingual scaling findings (Longpre et al., arXiv 2510.22037)? Script `analysis/rq15_atlas_comparison/atlas.py`; README with a "Bottom line" at the top, a generated synthesis table (one row per ATLAS claim, verdict rule in code), the 90M–3B version of every estimate, and five architecture populations as robustness checks (1 of 100 conclusions changes). Deep ladder, 90M–1.7B, seed 1904.

**In short: what we share with ATLAS and where we differ.**
- **Shared, significant:** the English tax. Adding a second language costs English +4.3 % BPB at every size; our design halves English's tokens at that step, so this is close to the same effect.
- **Shared direction, not significant in rq15:** related languages help each other. More same-genus data (given script, scheme B vs A) lowers BPB, by 32.6 % per unit share [−50.0, −8.6], but the Holm-corrected test over ATLAS's seven transfer claims does not pass (p 0.14). rq06 (§2) confirms it more firmly: a same-subfamily partner lifts languages it was not trained on by +1.9 accuracy points [+0.9, +3.5] and +6.2 % BPB [+4.2, +8.6].
- **Shared direction, inconclusive:** the penalty on English shrinks with model size (−0.32 % per decade [−0.64, +0.01]; the interval just reaches zero).
- **Different: script on its own.** ATLAS reports transfer by script. In rq15 the script effect depends on Cyrillic (the jackknife reaches zero), and in rq06 a shared script alone gives nothing, except Russian helping Kazakh and Kyrgyz.
- **Different: the curse.** ATLAS's curse parameters, taken together, are rejected on our ladder; our estimates sit nearer zero.
- **Different: the exponent.** ATLAS finds that adding languages lowers English's scaling exponent; our local English slope rises slightly.
- **Inconclusive:** whether a larger model beats more data at the margin.
- **One line for co-authors:** we reproduce ATLAS's English tax and the direction of its family transfer; we do not reproduce its curse values on 90M–1.7B models.

| ATLAS claim | Ours [95 %] | Verdict |
|---|---|---|
| Curse on capacity, φ = 0.11 (with ψ = −0.04) | φ = 0.044 [−0.002, 0.124], ψ = −0.059 [−0.144, 0.020] | Each inconclusive alone; ATLAS's pair rejected jointly (Mahalanobis² 58, cut 5.99) |
| Curse on English at fixed English data | K elasticity 0.0014 [−0.0016, 0.0042] (≤ ~1.4 % BPB from K = 2 to 50) | Inconclusive, bounded |
| The penalty shrinks with model size | −0.32 % per decade [−0.64, +0.01] | Inconclusive (ATLAS's direction) |
| Multilingual training taxes English | L1 → L2: +4.3 % BPB (3.8–4.6 over sizes) | Consistent (it halves English tokens) |
| Multilingual training lowers the exponent | English slope rises +0.0040 [+0.0006, +0.0072] | Not the same comparison (local total-loss slopes) |
| Size beats data at the margin | a − b = 0.014 [−0.014, 0.041] | Inconclusive |
| Same-script / same-family transfer | Script −19.7 [−26.3, −13.2] %, jackknife reaches 0 (Cyrillic drives it); genus given script (B vs A) −32.6 [−50.0, −8.6], Holm p 0.14 | ATLAS's direction, no verdict |
| Fit quality vs Chinchilla | Eq. 7 better by 0.05 pp on held-out 1.7B, worse by 4.0 pp on held-out builds | Not the same comparison |

- **For the paper:** at most one sentence. It supports the fixed 50 % English design: at that share English BPB does not move with the number of languages beyond ~1.4 %, and the one large English effect is halving its tokens. It also agrees with §2: a language's loss follows its own tokens, not the language count. It says nothing about benchmark reliability.
- **Committed** (`6ddcb48a`): the orphan CSVs are removed, RULES.md rule 10 names rq15's flagged 3B rows, and the span caveat reads 18×.

## 7. Paper review loop

- **Earlier rounds (4 + 1):** 162 + 42 rulings applied (numbers, overclaims, pair sets, the English control, generalisation wording, intervals added). Length-only cuts were reverted on request; text is no longer cut for space.
- **Today's capped round:** a network outage killed 4 of the 5 reviewers, so only the style review ran; all five lenses then signed off on its rulings (one objection, resolved: the 3B matched-ratio sentence in §5 no longer claims "adding the 1.7B proxies does not help", a comparison that was not run).
- **Afternoon rounds (3 + 2):** every round ended with all five reviewers signing off, but none came back with zero findings; the last ones were rounding of printed intervals (e.g. 0.70 [0.68, 0.72], not [0.69, 0.73]) and wording, not claims. Main changes: the §5 Summary box names its task set; the 3B sentence says its intervals resample tasks, not the six configurations; the English-share and reference-noise sentences use one population each; the 22-definition chance clause applies only to the single "higher" detection. 18 `[TODO: CI]` markers remain, with no interval in any CSV.
- **Build:** 48 pages (47 before the afternoon rounds), no undefined references; the Conclusion starts on page 9 (submitted source: 41 pages locally, 40 on Overleaf).
- **Added on request:** the LLM-judge prompt and score table (App. D.2), the 22-definition English-control table (App. F), verified citations for Gemma 3, Qwen3, OLMo 2, Olmo 3 and Claude Sonnet 5.5.

## 8. Commits

Committed on `feat/website` after `/review-snr` (not pushed): `6ddcb48a` rq15 ATLAS, `df13d862` rq06 language effects, `474acd2e` rq09 benchmark agreement, `8b7d2e7e` rq00 Belebele floor, `6cdeeb8c` ported review scripts and the 22-definition control, `35fb7d6e` paper appendices, CIs and this briefing, `074ef387` website (the slides' figure versions).
