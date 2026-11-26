# Response to reviewer Uas1

We thank the reviewer for a careful review. The 218-model ladder they value lets us answer W1 and W2 with new measurements: the price of a wrong decision in node-hours and FLOPs, and agreement as the reference grows from 350M to 3B.

Unless stated, a decision orders two configurations on one task, read at a 90M–1B proxy and at the 1.7B reference (seed 1904, final checkpoints). Single-axis pairs change one design choice (77 of the 496 pairs). Accuracy uses the 364–555 tasks above chance at the proxy and at the reference (368–555 against 1.7B), bBPB (bits per byte of the gold answer, which has no chance level) all 906. Both use fewer tasks at the 3B rung, per design axis, in the seed-replicate and English-only comparisons, and where a statistic needs a seed SD. Brackets are 95% bootstrap intervals. One noise unit is √2 s, with s the seed SD pooled per benchmark family. Unless a point names another unit, they resample task clusters and configurations. The 36-model sweep resamples benchmark families and seeds, DataDecide and the public-model size-gap slope resample benchmark families, and the reformulation check resamples languages (items, for a single language). Compute is measured CSCS pretraining node-hours (4 GH200 GPUs per node) and 6ND FLOPs: a 1.7B run costs 577 node-hours (1.71e21 FLOPs).

## W1. The cost of unreliable decisions

We agree that DA counts a near-tie and a reversal alike, so we now measure the loss. Normalised regret is the share of the attainable 1.7B gain lost when the proxy orders a pair against the reference (oracle 0, coin flip 0.5).

- **A single task loses close to a coin's share.** The proxy loses 0.39–0.47 of the gain on accuracy and 0.40–0.45 on bBPB (1B, all pairs: 0.400 [0.348, 0.444] and 0.416 [0.368, 0.466]). Per-language BPB loses only 1–5% (13% at 600M on single-axis pairs, whose depth pairs are not size-matched).
- **Large reversals are rare.** Reversals on pairs the 1.7B run separates by more than two noise units are 2.9–4.9% of accuracy decisions and 2.5–3.2% of bBPB decisions. So 88–93% of wrong (reversed) accuracy decisions (93–94% on bBPB) fall on pairs the 1.7B run cannot separate from seed noise, above, in every proxy size and pair set, the 85–90% (88–90%) share of such pairs among all decisions. A wrong decision costs 1.1–1.3 seed SDs (bBPB 1.0–1.1). Weighting decisions by the 1.7B gap raises accuracy DA by only 2.6–5.5 points in point estimate, to 0.53–0.61 (the single-axis intervals at 350M and 1B include 0, and the weighted score counts a proxy tie as half where plain DA counts a miss), and bBPB DA not detectably (every interval includes 0).
- **A same-size rerun of the reference recipe loses almost as much.** Scored against the seed-1904 1B run, a 1B rerun of the same recipe with another seed loses 0.365 [0.180, 0.624] on accuracy and 0.394 [0.253, 0.584] on bBPB (4 configurations, 6 pairs). On those decisions the 1B proxy, scored against 1.7B, minus the rerun is −0.011 [−0.255, +0.247] (accuracy) and +0.090 [−0.235, +0.360] (bBPB): no detectable difference, though gaps up to about 0.25 (accuracy) and 0.36 (bBPB) cannot be excluded.
- **Averaging accuracy recovers most of the gain.** Choosing by mean accuracy over the suite, with tasks picked at the proxy, cuts the loss to 0.06–0.16 from 175M up (1B, all pairs: 0.075 [0.039, 0.263]), with DA 0.69–0.82 over both pair sets. It fails at 90M (all pairs 0.599 [0.226, 0.742]) and for bBPB (0.33–0.53, 1B 0.459 [0.271, 0.623]).

**In compute.** Each doubling of reference compute, measured from 1B to 1.7B, buys 1.70–1.78 accuracy points [1.53, 1.93] and 3.3% [2.6, 3.8] of bBPB. At that slope a wrong single-task decision costs 487–651 node-hours or 1.4e21–1.9e21 FLOPs on accuracy, about one 1.7B run (1B single-axis: 568 [439, 758] node-hours), and 1,550–2,450 node-hours on bBPB. Over all decisions, right and wrong, a single-task choice costs 181–206 node-hours on accuracy (1B single-axis: 196 [157, 248]) and 427–544 on bBPB (1B single-axis: 453 [299, 848]). On the suite mean (175M–1B, all pairs) the accuracy cost falls to +2–4% of a run, 12–23 node-hours per decision (1B, all pairs: 13.1 [7.1, 46.6]).

A 90M–1B proxy costs 6.4–236 node-hours (1.1–41% of a 1.7B run's node-hours, 5.0e18–5.66e20 FLOPs), so reading a two-way decision at the proxy saves 682–1,141 node-hours (2.3e21–3.4e21 FLOPs). Read on mean accuracy at 175M–1B (all pairs), the proxy pays until the target run is 46–81 times a 1.7B run, 26,400–46,700 node-hours (1B: 52 [15, 96] runs). Read per task, it pays only up to 3.5–6.3 runs (2,000–3,640 node-hours). For bBPB the break-even is 3.4–7.0 runs on the suite mean (90M–1B, all pairs) and 1.3–2.6 per task. These targets assume that the regret and slope measured at 1.7B carry to the target size.

**Changes.** We will add an appendix on the cost of wrong decisions (with figures of weighted against plain DA and of cost against regret), report normalised regret and its compute cost beside DA in §5, and replace "our study does not … quantify its impact" with these numbers.

## W2. Larger models and other recipes

We make no claim beyond 3B for controlled decisions. But inside the ladder, from 350M to 1.7B references, accuracy agreement over all gated or fixed decisions rises by at most about 2–3 points per doubling of model size, and public models up to 70B agree only modestly, so nothing suggests that the limits we report disappear at scale.

- **Reference size.** On all gated decisions, accuracy DA is 0.50–0.56 for every proxy and every reference from 350M to 1.7B (bBPB 0.55–0.64). At a fixed proxy-to-reference ratio, each doubling of the reference's model size changes accuracy DA by +0.002 [−0.010, +0.012] (single-axis) and +0.006 [−0.003, +0.014] (all pairs), so any rise is at most 1.2–1.4 points per doubling over all gated tasks (2.2–2.3 when fitted on consecutive rungs only). On the fixed decisions present at every reference, the multi-axis rise is +0.010 [+0.001, +0.020] per doubling, not significant after Holm (p = 0.69). bBPB DA falls by 0.018–0.021 per doubling in that fit (significant after Holm).
- **Clearly separated decisions.** On decisions the 1.7B run separates by more than two noise units, smaller proxies agree with the 350M–1B references at 0.60–0.70 on accuracy and 0.65–0.77 on bBPB. The stratum is selected by the 1.7B run, so this is partly built in.
- **3B.** On identical decisions of the six 3B configurations (five for bBPB), DA against 3B minus DA against 1.7B is −0.036 to +0.021 (accuracy) and −0.049 to +0.037 (bBPB) over both pair sets, every interval including 0. Changes below 0.11–0.15 (accuracy) and 0.12–0.22 (bBPB) could go undetected. Design effects do not detectably outgrow seed noise either: on the single-axis decisions (accuracy gated at both sizes), 8.0% [3.9, 12.1] of accuracy decisions exceed two noise units at 3B against 8.5% at 1.7B (change −0.5 points [−4.3, +4.4], bBPB −0.3 points [−4.1, +3.5]).

**Public models above 3B.** Do the 4–8B members of four lines (gemma-3, OLMo-2, Olmo-3, Apertus) order the six line pairs like the 27–70B members? (128 tasks, accuracy only, intervals over task families and line pairs.) Between-lab decisions have large effects, so this is an upper bound for our one-axis decisions. DA is 0.712:

| baseline | what it uses | DA minus baseline |
|---|---|---|
| independence (the honest null) | reference outcomes shuffled across tasks | +0.089 [0.035, 0.148], κ ≈ 0.24 |
| proxy-only majority | each line pair's most frequent small-model order across tasks | +0.053 [−0.073, +0.182] |
| coin flip | nothing | +0.21 [0.011, 0.377] |
| oracle majority | the reference outcomes | −0.12 [−0.338, +0.042] |

Agreement beats independence but is modest, and its margin over independence falls by 0.10 [0.06, 0.13] per tenfold size ratio across all public line pairs (benchmark families resampled). Over the proxy-only majority the gain is not detectable, also from 1–1.7B to 12–14B, where DA beats independence by +0.14 [0.079, 0.201]. What improves with scale is measurability: the share of tasks above chance rises from the smallest to the largest member of each public line (gemma-3 60% at 270M to 96% at 27B, OLMo-2 67% at 1B to 93% at 32B), and models of 7B and above reach 88–99% of the 40–72 shared tasks they were scored on, against 64% of 74 for our 1.7B, which saw far fewer tokens.

[OPTIONAL, pending compute decision: For the camera-ready we will add four 7B models trained compute-optimally (20 tokens per parameter) on the same four language settings as our 3B scheme-A runs, about 7,700 node-hours (on nodes of four GH200 GPUs, scaled from our measured 3B step time) including evaluation, and report decision accuracy to that 7B reference against the 1.7B and 3B references on identical decisions with bootstrap intervals, together with the public-model analysis re-run on our full benchmark suite (with bBPB and late checkpoints of the 32–70B models, under 1,000 node-hours). We will state its power: this design can rule out changes larger than about 0.15 directly, or about 0.05 under a log-linear trend, but not detect a 0.05 change directly.]

**Other recipes.** The ladder varies six design axes: language count (1–50), sampling temperature, depth, language-selection scheme, activation and optimizer. On one task, DA per axis is 0.47–0.54 on accuracy and 0.51–0.65 on bBPB.

**English share.** The ladder fixes it at 50% for K > 1 and 100% at K = 1. Our earlier 36-model sweep varies it (30, 60, 90%) with three seeds (175M–600M against 1B, accuracy, another harness, never pooled). The English-share decision is read above its seed null at every size:

| proxy | DA, three seeds | above seed null | two seeds: DA, above null |
|---|---|---|---|
| 175M | 0.660 [0.491, 0.810] | +0.219 [0.068, 0.352] | 0.671, +0.181 |
| 350M | 0.722 [0.578, 0.843] | +0.270 [0.101, 0.407] | 0.718, +0.250 |
| 600M | 0.711 [0.565, 0.837] | +0.225 [0.111, 0.316] | 0.726, +0.259 |

**English-only models.** The paper covers their scaling (App. D.4), and App. E.5, on HellaSwag, how the English task predicts other languages' rankings on multilingual runs. New: on the one decision both regimes share (deep against shallow), English-only models do not rank English tasks detectably better than multilingual ones (+0.022 [−0.103, +0.130] accuracy, +0.041 [−0.018, +0.108] bBPB). On DataDecide (Magnusson et al., 2025, English, 25 recipes), our own analysis, to be added to the paper, reproduces the strong SNR–DA relation (ρ = 0.89 [0.44, 0.96], 8 task families). Cut to 4 recipes, the median ρ falls from 0.86 (all 25 recipes, on the checkpoints the subsets use) to 0.56 (95% of subsets 0.21–0.79), so few configurations weaken the relation in English too.

**Changes.** We will add an appendix on scale (reference-size trend, 3B, public models) and one on the English control (language split, K = 1 control, DataDecide, English-share sweep). Limitations will state: "Controlled decisions are tested up to 3B only. From 350M to 1.7B references, at a fixed proxy-to-reference ratio, accuracy agreement rises by at most about 2 points per doubling of model size over all gated or fixed decisions (3 when fitted on consecutive rungs only), so at that rate reaching DA 0.75 would take more than 5 more doublings of proxy and reference. Public lines up to 70B agree modestly (κ ≈ 0.24) on decisions with larger effects."

## W3. The 3B configurations

Appendix E.6 is correct and Table 3 was wrong. The six 3B runs are deep, seed 1904: scheme A at K ∈ {8, 15, 30, 50} and scheme B at K ∈ {8, 15}. Every 3B result uses these six (239–938 scored accuracy tasks each, before the above-chance gate), and bBPB five (209–816 tasks, A at K = 30 has no bBPB evaluation). In Table 3 the scheme-A deep row becomes "90M–1.7B and 3B at K ∈ {8, 15, 30, 50}, 58 runs" and the scheme-B deep row "90M–1.7B and 3B at K ∈ {8, 15}, 22 runs".

## Comment. Does the reformulation preserve meaning?

We added the systematic check the reviewer suggests, over all 59 Belebele and 36 INCLUDE languages. It compares each LLM rewrite with its verbatim programmatic twin on item difficulty from the 1B and 1.7B runs: rank agreement (corrected for split-half reliability), cross-lingual agreement on Belebele, and answer flips net of a noise floor.

- Belebele, 57 languages above chance: median agreement 0.731 [0.716, 0.745], excess flips 2.7% [2.4, 2.9], cross-lingual difference +0.003 [−0.006, +0.008] (32 parallel languages).
- INCLUDE, the 21 of the 23 above-chance languages with a sound item alignment (Japanese and Korean have an uncertain alignment): agreement 0.834 [0.794, 0.855], excess flips 2.0% [1.5, 2.2].
- After Holm correction, three languages are flagged for manual review. Thai (Belebele) fails only the cross-lingual check (−4.1 SE). Azerbaijani (INCLUDE) has agreement 0.549 [0.470, 0.631] and 6.0% [4.1, 7.7] excess flips, likely a heavier rewrite. Arabic (INCLUDE) is flagged on agreement only. Azerbaijani is also flagged on Belebele, by the robust cross-lingual test only.

These flip rates are shares of all items. A flip can only show on an item the programmatic version answers confidently, and per such item the median excess is 9.3% (Belebele) and 8.0% (INCLUDE), an upper bound on the defect rate if defects do not depend on difficulty, consistent with the 5–7% of our manual review (230 items over 23 tasks). The check detects language-specific degradation but cannot prove that meaning is preserved. We will add an appendix on reformulation consistency with the per-language table.

## Reproducibility, datasets and software

The training corpora (DCLM, FineWeb, FineWeb-2) and the original benchmarks are public, and Appendices A–C give every size's hyperparameters, the language list of every data build and the evaluation protocol. We will release the models and all checkpoints under Apache 2.0, the reformulated benchmarks as freely as each original benchmark's licence allows, the data mixtures under [TBD with co-authors: data-mixture licence], and the evaluation results. We will release the code. The revision adds every task's evaluation settings (prompt format, few-shot examples, metric).
