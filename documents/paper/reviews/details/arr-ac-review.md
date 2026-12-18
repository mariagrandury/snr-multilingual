# AC assessment of the rebuttal (draft of 2026-11-28)

Scope: `arr-review-full-answer.md` (visible text only; HTML comments read for intent). Claims were spot-checked against
`arr-review-numbers.md` and the submitted sources, not fully audited. Character counts below are for the visible text, with
comments stripped and blank-line runs collapsed: General 4,992, R1 4,991, R2 4,996, **R3 5,012 (over the 5,000 limit)**.

## Overall assessment

The rebuttal is substantive. Every weakness gets a new analysis, almost every number carries an interval, and the promised
changes are concrete (an appendix plus a named sentence or section). It would not change the meta-review's direction, but
it could lift it by about half a point. The analyses are strong. The main risk is framing.

- **Most likely to move: R1 (3 → 3.5).** W1 (cost), W3 (3B table) and C1 (meaning check) are answered directly with
  exactly what was asked. W2 is answered as well as compute allows. Two things could still keep R1 at 3: the stark
  "single-task accuracy DA is 0.47–0.54" (it reads as "proxies are at chance"), and the "+0.00 [−0.02, +0.02]" scale result,
  which a confidence-4 reviewer may check against the low-power caveats in the appendix.
- **Already positive, could move or stall: R2 (3; Soundness 4).** The W1 reference-noise analysis is the best piece of the
  rebuttal. But the rebuttal never says what it implies for the paper's headline, and W2 quietly reverses an introduction
  claim while calling it a sharpening. A careful reviewer with Soundness 4 rewards candour and penalises spin. This answer
  decides whether R2 goes to 3.5 or stays at 3.
- **Least likely to move, and the borderline one: R3 (2.5).** R3 has one real concern, scale beyond 3B. The only evidence
  above 3B is four public model families (six family pairs). That evidence is presented more confidently than it can bear,
  and the most direct public-model result (agreement does not change with size at a fixed size ratio) is missing. R3 asked
  "how confident are the authors". A calibrated answer to that is more likely to move a confidence-3 reviewer than a list
  of supporting numbers.

A cross-cutting framing problem runs through all four answers. Together, the new results say that **low agreement mostly
reflects design choices whose 1.7B effects are within seed noise**: proxies reach the ceiling that noise allows, 88–93% of
wrong decisions are within noise, DA reaches 0.71–0.84 when effects exceed 3 SDs, and wrong decisions cost little on the
suite mean. That reading is coherent and strengthens the paper's practical message. But it now appears only inside R2's
answer, because the General Response paragraph that carried it is commented out. R1 and R3 see "0.47–0.54", "40% of the
gain lost" and "88–93% within seed noise" without the explanation that ties them together.

---

## General Response: 3.5 / 5

It is well organised, with definitions up front and a bold question per section. It has three problems: the unifying
noise story is missing, some sentences are hard to parse, and two claims are stronger than the ledger allows.

1. **Restore a compressed reference-noise paragraph (highest priority).** The "Changes" paragraph promises an appendix on
   the "reliability of our findings" that the visible text never introduces. The definitions of *seed SD*, *single-axis
   pair* and *bBPB* are also unused in the visible General text; only R2's answer uses them. Suggested paragraph (~520
   chars):
   > **Is low agreement a property of the proxies or of the decisions? (R2 W1).** Mostly of the decisions. Most design
   > choices we compare change 1.7B accuracy by less than seed noise, so even a proxy that knew the seed-averaged 1.7B
   > ranking would agree with our single-seed reference on only 0.54–0.57 of accuracy decisions, and our proxies are not
   > detectably below that. When the reference separates two configurations by more than three seed SDs, accuracy DA
   > reaches 0.71–0.84.

   **Cut to pay for it (~550 chars):** the literature sentence in the scale section ("Our references are also larger than
   DataDecide's 1B … (~5× to ~1000×)", ~330 chars; it is repeated in full in R1 and R3), the sentence "Our practical
   recommendations for small-scale ablations also hold at scale." (~75 chars; vague and unsupported as written, see item 3),
   and the thanks paragraph shortened to one sentence ("All three reviewers find the question important and value the scale
   of the controlled study (218 models, 90M–3B, up to 50 languages, ~200,000 GH200 GPUh); R2 and R3 single out …",
   saving ~150 chars).

2. **The public-model sentence needs its baseline and its denominator.** Current text: "Public models, whose between lab
   design choices differ far more than our controlled interventions, also agree only modestly up to 70B (DA 0.712, Cohen's
   κ ≈ 0.24)." A skimmer will compare 0.712 with the ladder's ~0.5 and conclude that agreement *rises* with scale. That is
   the opposite of the intended point. Also, κ = 0.24 against DA 0.712 makes no sense unless chance is 0.62, not 0.5.
   Suggested wording:
   > Among public models (4–8B and 27–70B members of Gemma 3, OLMo 2, Olmo 3 and Apertus; six family pairs), raw DA is
   > 0.71 because between-lab differences are large, but only +0.09 [0.04, 0.15] above the 0.62 expected if small and
   > large members ranked the families independently (κ ≈ 0.24). At a fixed size ratio, their agreement does not change
   > with model size; it falls as the size gap grows.

   The last sentence (ledger L25: slope −0.015 [−0.071, +0.054] per tenfold size; −0.10 per tenfold ratio) is the most
   direct evidence the rebuttal has for R3 Q1, and it is currently unused anywhere. Also fix "between lab" → "between-lab".

3. **"Our practical recommendations for small-scale ablations also hold at scale."** No evidence follows this sentence, and
   the ledger warns that the benchmark selection does *not* transfer to public models (L26: "Never claim the selection
   transfers to public models"). Either cut it (recommended) or make it specific and checkable: "Benchmarks selected as
   reliable without the 3B runs stay more reliable against 3B (+0.12 [0.08, 0.16] DA)" (ledger L23).

4. **Rewrite the cost sentence, which is grammatically broken and switches units.** "Making decisions based on these proxies
   instead of 1.7B models saves 2,730–4,560 GH200 GPU hours per decision, more than the lost accuracy costs to recover for
   final models up to about 12–16B parameters." Suggested wording:
   > Deciding with these proxies instead of 1.7B models saves 2,730–4,560 GPU hours per decision; recovering the lost
   > accuracy in the final model costs less than that saving up to final models of about 12–16B parameters.

   R1 and R3 quote the same saving in node-hours (682–1,140). Pick one unit everywhere; GPU hours match the
   "~200,000 GPUh" used throughout. Also say why the range starts at 175M (see Cross-cutting #4).

5. **3B agreement: say "low power", not only "not detectable".** "With the 3B reference, agreement does not detectably rise
   under any of the paper's three settings" is accurate. But with six 3B configurations, the family-level detectable
   difference is about 0.11–0.15 (ledger D7: "No detectable change, low power. Never 'the same'"). Add "(six configurations,
   so only changes above ~0.1 would be detectable)". This costs ~70 chars and protects against R1, who already asked
   precisely about the 3B configurations. Within-model agreement actually *falls* detectably at 3B (0.70 → 0.66, ledger
   L22). "Does not rise" stays true, but do not say "unchanged" anywhere.

6. **Typo:** "Heinemann et al., 2025" → "Heineman et al., 2025" (R2's answer spells it correctly).

---

## R1 (Uas1): 4 / 5

This is the strongest answer. W1 and C1 do exactly what was asked, and W3 is a one-line fix. Improvements, ranked:

1. **Context for "Single-task accuracy DA is 0.47–0.54 for every design choice".** On its own, this says the proxies are at
   or below a coin flip. R1 will read it that way, and it undercuts the cost section. Tie it to the ceiling:
   > Single-task accuracy DA is 0.47–0.54 for every design choice, at the 0.54–0.57 ceiling that seed noise in a
   > single-seed reference allows (General Response), so the limit is not specific to one choice.

   (+~80 chars.)

2. **"At the same proxy-to-reference ratio, scale agreement against 3B differs from that against 1.7B by only +0.00 [−0.02,
   +0.02]."** "Differs by only +0.00" with a ±0.02 interval reads as "identical, tightly measured". The interval resamples
   tasks only, over six configurations. The family-level detectable difference is ~0.1 (ledger D7). R1 asked specifically
   about the 3B configurations, so expect them to notice. Suggested wording:
   > At the same proxy-to-reference ratio, agreement against 3B does not detectably differ from agreement against 1.7B
   > (+0.00 [−0.02, +0.02] over tasks; with six configurations, changes below ~0.1 would go undetected).

3. **"Our findings hold at 3B and in public models up to 70B."** For public models this is an overclaim: they are a
   different quantity (between-lab, six pairs), and the ledger calls them an upper bound, "never the same quantity". Change
   it to "Our findings are consistent at 3B and in public models up to 70B". Also explain "independent rankings" as in
   General #2 ("+0.089 above the 0.62 expected under independent rankings").

4. **"and HellaSwag stays reliable among larger public models."** The ledger says the opposite. Public HellaSwag is +0.05
   over the median family with no interval (L20), and the selected benchmarks agree about as well as the others on public
   models (L26, −0.009 [−0.10, +0.10]). Cut it (−70 chars). If you want a benchmark-level claim, use the ladder one:
   "HellaSwag and the other benchmarks selected without the 3B runs stay more reliable at 3B" (L23).

5. **Be upfront that single-task decisions are close to random, then pivot to the recommendation.** "On a single task it
   loses about 40% of the gain" leaves R1 to notice that 50% is random. Say it, because the contrast is the useful
   message:
   > On a single task it loses about 40% of the gain, close to a coin flip's 50%, yet only 0.72–0.76 points … Averaging over
   > the suite cuts the loss to 7–14%, so decide on suite means, not single tasks.

6. **State the two assumptions of the compute conversion** in a parenthesis: "(assuming the 1B → 1.7B accuracy slope and
   100 tokens per parameter for the final model)". It is short, and it pre-empts the obvious challenge to "pays off up to
   12–16B". Cut "strengthening our paper's contributions" from the W1 opening (filler) to pay for it.

7. **W3: list the configurations and fix the comma splice.** "We thank R1, Appendix E.6 gives the correct 3B
   configurations, we will correct Table 3." Suggested wording:
   > We thank R1: Appendix E.6 is correct. The six 3B runs (deep, one seed) are scheme A at L = 8, 15, 30, 50 and scheme B
   > at L = 8, 15. We will correct Table 3.

   (+~90 chars; it confirms which data underlie the 3B claims.)

8. **C1: report the false-positive control and do not drop the option-reference category.**
   - "It catches 300/306 control items with known defects" says nothing about false alarms. Add "and rates 102/102 unchanged
     controls as identical". A reviewer's first question about an LLM judge is whether it flags everything.
   - The 1.3% excludes a further 1.7% of items (4.0% on INCLUDE) whose options refer to other options ("all of the above"),
     which the letter-free format breaks (ledger L17). The appendix will show this, so mention it: "plus 1.7% whose options
     refer to other options, a property of the source items that any letter-free version breaks".
   - Name the model versions (judge and rewriter); "Claude Sonnet" / "Gemini" is not reproducible.
   - "Difficulty" paragraph: "agrees … at a median 0.767" leaves out what the statistic is. Say "a ceiling-corrected Spearman
     correlation of item difficulty, median over languages, of 0.77 [0.75, 0.79] …".

   **Cut to pay for items 1–8 (~400 chars needed):** the **Literature** paragraph down to one sentence ("Our proxy-to-reference
   ratios (up to 19× and 33×) are at the conservative end of prior work, e.g. DataDecide ~7×, DoReMi ~29×, OLMo 2 ladders
   ~5–70×, RegMix ~1000×", saving ~250 chars), the **Reproducibility** paragraph's first sentence (~120 chars; the release
   promise is what matters), and the duplicated explanation in W1 ("This saving is fixed while the recovery cost grows with
   the final model, so the proxy pays off up to the size where the two meet." can become "The proxy pays off up to the
   final-model size where recovery costs equal this saving.").

9. **Formatting:** W1 uses `###`, while W2, W3 and C1 use `##`. Make them consistent.

---

## R2 (LHi5): 3.5 / 5

The W1 analysis is excellent and directly engages R2's own observation. The W2 control was run exactly as asked. The
weaknesses are in interpretation and framing, and with a Soundness-4 reviewer those weigh heavily.

1. **W1: say what the ceiling result means for the paper.** "on accuracy, our proxies agree with the reference as well as
   its seed noise allows" answers R2's question, but it invites a follow-up: *then is the paper's negative finding an
   artefact of a noisy reference?* Answer that before R2 asks:
   > This locates the limit rather than removing it: most of the design choices we compare change 1.7B accuracy by less
   > than seed noise, so neither a single-seed proxy nor a single-seed reference can order them. For practitioners, the
   > consequence is the same: single-seed accuracy on single tasks does not resolve such choices, while bBPB, suite means
   > and multiple seeds help.

   (~380 chars.)

2. **W1: simplify the "71%" sentence.** "Our proxies reach it (difference intervals include 0), and under all four seed-noise
   estimates, reference noise accounts for at least 71% of the gap between their accuracy DA and 1." "All four seed-noise
   estimates" is undefined, and "71% of the gap to 1" is hard to read next to "they reach the ceiling". Suggested wording:
   > Counting ties alike, proxy DA and this ceiling do not detectably differ. However we estimate the seed noise (per
   > family, per task, per item, or extrapolated), reference noise alone explains at least 71% of the proxies' shortfall
   > from perfect agreement.

3. **W1: "accuracy DA reaches up to 0.84 on pairs separated by more than three seed SDs" quotes the top of a range.**
   The ledger range is 0.71–0.84 (B14). Write "0.71–0.84". R2 explicitly cited the paper's >2 SD result, so also give the
   below-1-SD bin ("at chance, 0.48–0.51, below one SD"). That contrast is the cleanest single illustration of the claim.

4. **W1: report the 350M result in the three-seed test.** "averaging 3 seeds … raises DA at 175M (+0.07 [0.03, 0.12]) and
   600M (+0.11 [0.04, 0.19])" is presented after "175M–600M proxies", which leaves out the middle size. Add "(350M: +0.02
   [−0.07, +0.10])". Omitting it looks selective to exactly this reviewer. Cut "a practical way to make small-scale
   decisions more reliable", which point 1 now covers.

5. **W2: own the revision instead of calling it a sharpening (highest priority for R2).** The submitted introduction says
   proxy-only statistics "do not transfer to our multilingual ladder". The control shows the weakness is *not* specific to
   multilinguality, and the rebuttal itself rewrites that sentence. Calling this "it sharpens our claim" will read as spin to
   a reviewer who asked precisely to separate multilinguality from the other factors, and found that the other factors
   explain it. Suggested opening:
   > We ran it, and it changes how we attribute the result: the surrogates' weakness is not detectably specific to
   > non-English tasks; it comes mainly from the small number of configurations per decision. We will revise the
   > introduction and §6 accordingly (wording below).

   This concession costs nothing (R2 already suspected it) and earns credibility for W1.

6. **W2: report the power of the English vs non-English comparison.** "SNR is as predictive in English as in other
   languages (ρ = 0.62 in both, no detectable difference)" should carry the interval of the difference, "−0.01 [−0.20,
   +0.16]" (ledger C4: "the interval cannot exclude ±0.2"). Saying it now is better than R2 finding it in the appendix.

7. **W2: rewrite the third point, which is the hardest sentence in the rebuttal to parse.** "SNR stays predictive within the
   English-only models, whose decisions change the English data (ρ = 0.32 [0.21, 0.42]), but has no relation with DA on the
   same English tasks for the 15- and 30-language models, whose decisions do not." Suggested wording:
   > In English-only models every decision changes the English training data, and SNR predicts DA on English tasks
   > (ρ = 0.32 [0.21, 0.42]). In 15- and 30-language models the English data is identical across configurations, and SNR
   > has no relation to DA on those same tasks.

8. **W2: cut "The paper already reports that 17 of 39 English tasks scale predictably for the monolingual models (§4.3,
   App. D.4)."** (~140 chars.) It concerns scaling predictability, not surrogates of DA, so it distracts from the control.

9. **W2 Changes: name "the two strongest".** "ρ = 0.53–0.62 for the two strongest" → "for the two strongest, SNR and
   early-checkpoint agreement". A camera-ready sentence that cannot be read without the paper is unconvincing.

10. **L1: "shows that it preserves meaning" contradicts the authors' own ledger** (L17: "Never say the judge proves meaning
    is preserved"). Change it to "finds a meaning change in only 1.3% [0.9, 1.8] of Gemini's reformulations". Apply the
    false-positive and option-reference fixes from R1 #8 here too, or the two answers will differ in completeness.

    **Cuts to pay for 1–10 (~600 chars needed):** item 8 (−140); the W2 restatement of R2's request ("R2 asks for an
    English-only control on the same ladder, to separate the effect of multilinguality on surrogates of DA … from single
    seeds, few configuration pairs and a small reference" → "R2 asks for an English-only control to separate
    multilinguality from the setup's other factors", about −120, keeping the surrogate definition); the L1 opening
    restatement of R2's praise (−90); the W1 method sentence "We estimate the 1.7B seed noise from our replicate seeds at
    175M, 600M and 1B, pooled per benchmark family." folded into point 2's parenthesis (−80); C1 shortened to "Fixed:
    L381–382 ends after 'Figure 7.'" (−50); the closing DataDecide clause "A small reference does not remove the relation
    either, since DataDecide's 1B reference is smaller than ours." shortened to "DataDecide's reference (1B) is smaller than
    ours." (−60). If space is still short, move the public-model pointer out of the W2 "Changes" (scale is R1's and R3's
    topic).

---

## R3 (z9kP): 3.5 / 5 for content, but currently **over the limit (5,012)**

R3 is the borderline reviewer, with one main concern (W1/Q1). Q2 and Q3 are answered well. W1/Q1 lists supporting
numbers but does not give R3 what they asked for: a statement of *how confident* the authors are.

1. **Lead W1/Q1 with a calibrated answer to "how confident".** Suggested first lines, replacing "R3 asks whether our
   findings extend to larger models.":
   > Confident at 3B, where we have direct controlled evidence; moderately confident beyond, where the evidence is
   > indirect (public models, which differ by lab, not by one controlled choice). Both point the same way: scale makes
   > benchmarks measurable but does not make small-model decisions transfer better.

   A confidence-3 reviewer is more likely to accept calibrated confidence than an unqualified "the findings hold".

2. **Add the fixed-ratio public result, the most direct answer to Q1** (see General #2): "At a fixed size ratio, public-model
   agreement does not change from ~1.6B → 7B to ~7B → 21B; it falls as the size gap grows." It answers "would ranking
   instability persist at substantially larger scales?" more directly than the 0.712 figure.

3. **Remove or qualify the two overclaims in "Model size".**
   - "Although lab differences are easier to rank than our controlled one-axis interventions, public models also agree
     modestly" states as fact something the rebuttal does not show. Use "Although lab differences should be easier to rank
     …" (as in R1), or better, the κ framing of General #2.
   - "Some benchmarks like HellaSwag stay reliable among larger public models." is contradicted by the ledger (R1 #4). Cut
     it (−75 chars).
   - "At the same proxy-to-reference size ratio, scale agreement against 3B and 1.7B does not detectably change" is good
     wording, but "scale agreement" is defined only in the General Response. Write "agreement of final proxies with the 3B
     and 1.7B references".

4. **Link Q2 back to W1.** The cost analysis bears directly on R3's large-scale worry, and R3 is not told. Add one
   sentence to Q2:
   > For final models beyond ~12–16B, the same calculation says a decision is worth making at 1.7B or larger. This is a
   > concrete, scale-dependent guideline we will add to the paper.

   It turns a potential objection (if proxies pay off only up to 16B, what about 70B?) into a practical result.

5. **Q3: say explicitly that the tiers are a resource axis.** "groups languages into tiers by the smallest language count
   (8, 15, 30 or 50) whose mixture includes them" only answers "low-resource" if the reader knows scheme A adds languages
   in order of resources. Add "since scheme A adds languages by resource level, the L50 tier holds the lowest-resource
   languages" (~95 chars).

6. **Q3: present low power as part of the answer, not a hidden caveat.** "accuracy DA does not detectably differ across
   tiers (gap including 0)" gives no number, and the ledger warns that a tier gap below ~0.3 would go undetected (G4).
   Suggested wording:
   > accuracy DA does not detectably differ across tiers, though the intervals are wide (±0.2) precisely because the
   > lowest tier has a quarter of the tasks: sparse coverage limits how well any finding can be checked for low-resource
   > languages, which is why we recommend per-language BPB there.

   Then give the BPB number, which is currently only "much better": per-language BPB DA ≈ 0.76–0.94 against ≈ 0.52 for
   accuracy (ledger L28).

7. **Q3: the English sentence works against the coverage argument.** "English, the best-covered language, has lower DA than
   non-English tasks of the same benchmarks (−0.047 …)" is meant to show that coverage does not drive DA. But next to
   R2's "SNR is as predictive in English", a reader who sees both answers may sense a tension. Keep it if space allows, but
   it is the first thing to cut.

8. **Reproducibility (Datasets 1, Software 1):** a promise to release will not change these scores. If ARR's anonymity rules
   allow it, give an anonymised link now (code, evaluation results, reformulated benchmarks), or point to what the footnote-2
   project page already exposes. Even a partial artefact is more persuasive than a promise.

   **Cuts (need 12 chars to get under the limit, plus ~600 for items 1–6):** the first two sentences of Q3 about searching
   lm-evaluation-harness/lighteval and the website's Benchmarks page (~230 chars; tangential to sensitivity); the
   "Literature" paragraph to one sentence as in R1 (~250); the HellaSwag sentence (~75); the opening restatement in Q2 "R3
   asks for the practical performance regret associated with making incorrect pretraining decisions using smaller proxy
   models." (~130; R3 knows what they asked); the item 7 English sentence if still short (~150). Also fix "4-70B" →
   "4–70B" and "we will use it" (comma splice in Q2: "…wrong decisions, we will use it…" → "…wrong decisions and will
   use it…").

---

## Cross-cutting issues

1. **The unifying story is not visible to R1 or R3** (see Overall). The noise ceiling, "88–93% within noise", "0.47–0.54 DA"
   and "40% of the gain" belong together. Put the one-paragraph version in the General Response and refer to it from R1 W2
   and R1/R3 cost ("see General Response").

2. **Units and ranges differ across answers for the same quantity.**
   - Compute saving: General "2,730–4,560 GH200 GPU hours"; R1/R3 "682–1,140 node-hours". Use one unit.
   - Proxy range: the saving is quoted for "90M–1B" and the loss for "175M–1B", in the same paragraph. See #4.
   - Above-chance share: "66% at 1.7B, 83% at 3B" is consistent with the paper's App. E.6 counts (612 and 778 of 933), and
     the ledger warns not to use 600/783. Keep it as is.

3. **The public-model claims are stated three slightly different ways.** General: lab choices "differ far more". R1: "should
   be easier to rank". R3: "are easier to rank" (asserted as fact). Use R1's hedge, or better, the independence-baseline
   framing of General #2, everywhere. Name the four families once (in the General Response): no answer currently says which
   public models were used, and a reviewer cannot judge "up to 70B" without that.

4. **The 90M exclusion is unexplained.** The suite-mean loss is quoted for 175M–1B because at 90M the suite mean does worse
   than random (regret 0.60, 0.62 points; ledger L19, A4). A reader who notices the different ranges will suspect
   cherry-picking. Saying it is short and useful: "(at 90M, the suite mean is no better than a coin flip, so decide at 175M or
   above)". It turns a hidden weakness into a recommendation.

5. **Statements the authors' own ledger forbids.** Fix all of these before sending:
   - "HellaSwag stays reliable among larger public models" (R1, R3) vs L26 "Never claim the selection transfers to public
     models".
   - "shows that it preserves meaning" (R2 L1) vs L17 "Never say the judge proves meaning is preserved".
   - "+0.00 [−0.02, +0.02]" presented as "differs by only" (R1) vs D7 "Never 'the same'".
   - "up to 0.84" (R2) vs B14's range 0.71–0.84.

6. **Definitions.** The General Response defines DA, configuration, single-axis pair, seed SD and bBPB, and only R2's answer
   uses the last three. That is acceptable on OpenReview, where every reviewer sees the General Response. But "scale
   agreement" (R1, R3), "independent rankings" (R1, R3), "four seed-noise estimates" (R2) and "the two strongest" (R2) are
   either defined nowhere or only in the General Response. Each needs a few words in place.

7. **Tone** is respectful throughout and not defensive. Small fixes: remove filler ("strengthening our paper's
   contributions", "to strengthen the work"), fix the comma splices (R1 W3, R3 Q2), and use consistent headings ("R1 Answer"
   vs "R2 Answers"; `###` vs `##` in R1).

---

## Top-5 priorities

1. **Fix the statements the ledger forbids** (Cross-cutting #5): the HellaSwag-on-public-models claim (R1, R3), "preserves
   meaning" (R2), "+0.00 [−0.02, +0.02]" read as identity (R1, and add the low-power caveat in the General Response), and
   "up to 0.84". These are the sentences a careful reviewer can refute from the camera-ready appendix.
2. **Put the reference-noise / effect-size story in the General Response** (~520 chars, paid for by cutting the duplicated
   literature sentence and "recommendations also hold at scale"). Refer to it from R1's "0.47–0.54" and from the cost
   paragraphs so near-chance DA reads as "effects below seed noise", not "proxies fail".
3. **R2 W2: concede the attribution change plainly** ("it changes how we attribute the result") instead of "it sharpens our
   claim". Report the ±0.2 power of the English/non-English difference, and rewrite the unparseable third point.
4. **R3: get under 5,000 characters, then lead with a calibrated "how confident" answer.** Add the fixed-ratio public result
   (agreement flat with size at a fixed ratio), tie Q2's 12–16B break-even back to the scale concern, and say that the Q3
   tiers are a resource axis.
5. **Make the public-model and cost numbers readable.** Name the four families and six pairs. Explain that 0.712 sits on a
   0.62 independence baseline (hence κ ≈ 0.24). Use one compute unit. State the two assumptions of the break-even
   calculation, and why 90M is excluded from the suite-mean figure.
