# Response to reviewer z9kP

Thank you for the careful review. You note that small-to-large decision transfer is an important and underexplored problem, that 218 controlled models make the evaluation thorough, and that the negative findings are valuable. That ladder lets us answer your three questions with measurements, and public models extend the scale question to 70B.

DA (decision accuracy) is the share of design pairs a proxy orders like the 1.7B reference. Mono-axis pairs change one design choice (77 pairs), multi-axis pairs are all 496. Unless stated, proxies are 90M–1B, accuracy is gated above chance (368–555 tasks) and bBPB, which has no chance level, uses all 906 tasks. Intervals are 95% two-way cluster bootstraps over tasks and configuration families.

## W1 and Q1. Do the findings hold beyond 3B?

We claim nothing beyond 3B, but every test we can run agrees: agreement does not rise detectably with reference size inside the ladder, does not change detectably at 3B, and stays modest among public models up to 70B. The reason is measured too: design effects barely exceed seed noise.

- **Reference size, 350M–1.7B.** Accuracy DA is 0.50–0.56 for every proxy and every reference (every interval inside [0.471, 0.597]), bBPB 0.55–0.64. At a fixed proxy-to-reference ratio, accuracy DA changes per doubling of the reference by +0.002 [−0.010, +0.012] (mono) and +0.006 [−0.003, +0.014] (multi), so any rise is at most 1.2–1.4 points. bBPB DA falls by 0.021 [0.012, 0.031] and 0.018 [0.011, 0.025] (significant after Holm). Per-language BPB (15–20 languages) shows no trend (mono −0.016 [−0.059, +0.023], DA 0.63–0.93).
- **Clearly separated decisions transfer better.** On decisions the 1.7B run separates by more than two noise units, 350M–1B references agree with it at 0.60–0.70 on accuracy and 0.65–0.77 on bBPB. The stratum is selected by the 1.7B run, so this is partly built in, but it points at small design effects as the problem.
- **Effects against noise.** The median accuracy gap between two configurations is 1.27–1.41 same-size seed SDs at 175M, 600M and 1B (1B mono 1.27 [1.18, 1.41]). Rankings would stabilise at scale only if effects outgrew seed noise, and up to 3B they do not. On the same decisions of the six 3B configurations, 8.5% [4.9, 12.5] of accuracy decisions exceed two noise units at 1.7B and 8.0% [3.9, 12.1] at 3B (change −0.005 [−0.043, +0.044]), bBPB 7.1% and 6.7% (−0.003 [−0.041, +0.035]). So 92–93% of 3B decisions stay within seed noise.
- **The 3B rung.** Over six 3B configurations, 1.7B orders 3B decisions with accuracy DA 0.523 [0.427, 0.600] (mono) and 0.527 [0.436, 0.589] (multi), bBPB 0.499 and 0.504, and per-language BPB 0.942 [0.750, 1.000] (15 languages). On identical decisions, DA against 3B minus DA against 1.7B is −0.036 to +0.021 (accuracy) and −0.049 to +0.037 (bBPB), every interval including 0. Changes below 0.11–0.15 (accuracy) and 0.12–0.22 (bBPB) would go undetected: no detectable change, not equality.
- **Public base models up to 70B** (accuracy only, 128 gated tasks). The 4–8B members of four lines (gemma-3, OLMo-2, Olmo-3, Apertus) order the six line pairs like the 27–70B members with DA 0.712. Intervals resample task families and line pairs:

  | baseline | what it uses | DA minus baseline |
  |---|---|---|
  | independence (the honest null) | reference outcomes shuffled across tasks | +0.089 [0.035, 0.148], κ ≈ 0.24 |
  | proxy-only majority | each task's most frequent small-model order | +0.053 [−0.073, +0.182] |
  | coin flip | nothing | +0.21 [0.011, 0.377] |
  | oracle majority | the reference outcomes | −0.12 [−0.338, +0.042] |

  DA beats independence (permutation p < 0.001), but not detectably the proxy-only majority, also from 1B to 12–14B (three lines, +0.14 [0.079, 0.201] over independence). These between-lab decisions have large effects, an upper bound for controlled one-axis decisions. Agreement falls by 0.10 [0.06, 0.13] per tenfold size gap. Public models of 7B and above clear chance on 85–99% of 74 shared tasks, against 64% for our 1.7B: measurability improves with scale, ranking agreement does not.

Proxy decisions are made at small scale by design. Our proxy-to-reference ratios (1.7× to 33×) cover that use, and our 1.7B and 3B references are larger than the 1B reference of DataDecide (Magnusson et al., 2025).

[OPTIONAL, pending compute decision: For the camera-ready we will add four 7B models trained compute-optimally (20 tokens per parameter) on the same four language settings as our 3B scheme-A runs, about 7,700 node-hours (4 GH200 GPUs each, scaled from our measured 3B step time) including evaluation, and report decision accuracy to that 7B reference against the 1.7B and 3B references on identical decisions with bootstrap intervals, together with the public-model analysis re-run on our full benchmark suite (with bBPB and late checkpoints of the 32–70B models, under 1,000 node-hours). We will state its power: this design can rule out changes larger than about 0.15 directly, or about 0.05 under a log-linear trend, but not detect a 0.05 change directly.]

We will add an appendix on scale (reference-size trend, 3B, public models), and Limitations will state: "Controlled decisions are tested up to 3B only. From 350M to 3B references, accuracy agreement does not rise detectably with reference size (at most 1.2–1.4 points per doubling up to 1.7B). Public lines up to 70B agree modestly (κ ≈ 0.24) on decisions with larger effects."

## Q2. What does a wrong proxy decision cost?

A single-task decision loses close to half the attainable gain, and a wrong accuracy call costs about one 1.7B run of compute. From 175M up, averaging accuracy over the suite recovers most of it. Normalised regret is the share of the 1.7B gain lost (oracle 0, coin flip 0.5). Compute converts it with the measured gain per doubling from 1B to 1.7B (1.70–1.78 accuracy points [1.53, 1.93], 3.3% of the bBPB [2.6, 3.8]). One 1.7B run costs 577 node-hours on CSCS nodes of four GH200 GPUs, or 1.71e21 FLOPs.

| reading | accuracy | bBPB |
|---|---|---|
| single task, regret (1B, mono) | 0.453 [0.395, 0.501], 90M–1B 0.445–0.470 | 0.438 [0.366, 0.505], 90M–1B 0.418–0.454 |
| expected loss per decision (90M–1B) | 0.68–0.76 points, 1B multi 0.74 [0.63, 0.89] | 2.6–3.1% of the 1.7B bBPB |
| compute lost per decision (1B, mono) | 196 [157, 248] node-h, 5.8e20 FLOPs | 453 [299, 848] node-h |
| compute lost per wrong decision (1B, mono) | 568 [439, 758] node-h, 1.68e21 FLOPs | 1,590 [927, 3,760] node-h |
| costly reversals (>2 noise units at 1.7B) | 2.9–4.9% of decisions, 7–12% of wrong ones | 2.5–3.2%, 6.1–7.5% of wrong ones |
| suite mean, regret (175M–1B, multi) | 0.07–0.14, 1B 0.075 [0.039, 0.263] | 0.35–0.46, 1B 0.459 [0.268, 0.624] |
| suite mean, compute lost per decision (1B, multi) | 13.1 [7.1, 46.6] node-h, 3.9e19 FLOPs | 201 [102, 455] node-h |

88–93% of wrong accuracy decisions fall on pairs the 1.7B run cannot separate from seed noise, more than the 85–89% share of such pairs among all decisions, and a wrong accuracy decision costs 1.1–1.3 seed SDs. The suite mean, with tasks selected at the proxy only, reaches DA 0.69–0.82 from 175M up, but not at 90M (regret 0.599 [0.226, 0.742]). Per-language BPB, which needs no benchmark, loses 1–5% per task (1B mono 0.028 [0.007, 0.078], 600M mono 0.130 [0.030, 0.308], whose depth pairs are not size-matched).

Part of this regret is noise any reference shares: a same-size rerun of the reference recipe (1B, six pairs) loses 0.365 [0.180, 0.624] (accuracy) and 0.394 [0.253, 0.584] (bBPB), and on those decisions the 1B proxy is indistinguishable from it (−0.011 [−0.255, +0.247] and +0.090 [−0.235, +0.360], so gaps up to about 0.25 cannot be excluded).

A 175M run costs 16.1 node-hours (2.8% of a 1.7B run) and a 1B run 236 (41%), so a proxy saves 682–1,140 node-hours (2.3e21–3.4e21 FLOPs) on one two-way decision. Read on the suite mean, a 175M–1B accuracy proxy pays for itself until the target run is 46–81 times a 1.7B run, 26,400–46,700 node-hours or 8.2e22–1.5e23 FLOPs (1B: 52 [15, 96] runs). On bBPB the multi-axis suite mean breaks even at 3.4–7.0 runs (1B 3.39 [1.50, 6.67]), 1,960–4,050 node-hours. A single-task read breaks even at 3.5–6.3 runs (2,000–3,640 node-hours) on accuracy and 1.3–2.6 runs (752–1,520 node-hours, 2.5e21–4.5e21 FLOPs) on bBPB, less than the 5.4e21 FLOPs of one 3B run. These targets assume the 1.7B regret and slope carry to the target.

We will add an appendix on the cost of wrong decisions (with figures of weighted against plain DA and of cost against regret), report normalised regret and its compute cost beside DA in §5, and replace "our study does not … quantify its impact" with these numbers.

## Q3. Benchmark coverage and low-resource languages

Coverage is very uneven, yet we find no tier dependence that generalises beyond our benchmark families, and per-language BPB, which needs no benchmark, agrees with the reference in every tier. Power is low for the lowest-resource tier. A language's tier is the smallest language count that trains it, and DA here is the mean over tasks, as in Figure 3.

- **Coverage.** The 20 lowest-tier languages average 10.9 accuracy tasks [9.1, 12.5] from about 7 benchmarks, the eight highest-tier languages 40.8 [20.8, 66.5] from 17.6. After the gate they keep 4.6–7.2 tasks against 15.6–22.6 (90M–1.7B). Bosnian, with one task, keeps none at 90M and 175M.
- **DA by tier.** At 1B (mono), accuracy DA is 0.522 [0.474, 0.586] in the highest tier and 0.550 [0.312, 0.706] in the lowest, bBPB 0.552 and 0.689 [0.417, 0.860]. The gaps, −0.028 [−0.197, +0.209] (accuracy) and −0.137 [−0.302, +0.139] (bBPB), include 0, and with four pairs per lowest-tier task a gap below about 0.3 would go undetected. Per-language DA does not track benchmark count (Spearman 0.14 [−0.17, +0.44], 49 languages).
- **Within one benchmark** at 90M (10 accuracy, 14 bBPB families), high-resource tasks agree more on accuracy (+0.175 [−0.175, +0.386]) and less on bBPB (−0.099 [−0.292, +0.202]), both intervals including 0, and at 1B the accuracy gap is −0.06 to +0.04. The higher lowest-tier bBPB points (+0.05 to +0.11, not significant) come from the design: temperature T = 3 moves those languages by 2.8 seed SDs, against 0.9–1.4 elsewhere.
- **Robustness.** Leaving out English or any one benchmark family moves the headline DA by at most 0.018 [0.004, 0.036] (accuracy) and 0.019 [0.008, 0.032] (bBPB).
- **Coverage-free reading.** Per-language BPB covers all 50 languages and at 1B has DA 0.83–0.95 in every tier (lowest tier 0.912 [0.359, 1.000]). We will recommend it for languages with few gated tasks.
- **English, the best-covered language, is not detectably easier to read.** On 14 parallel families, ρ(SNR, DA) is 0.615 on English tasks and 0.621 on the others (difference −0.006 [−0.196, +0.156]). On the one decision both regimes share (deep against shallow), English-only models do not rank English tasks detectably better than multilingual ones (+0.022 [−0.103, +0.130] accuracy, +0.041 [−0.018, +0.108] bBPB). A separate 36-model sweep with another harness (175M–600M proxies against 1B, three seeds, 30/60/90% English) replicates this: English tasks are not detectably easier than FineWeb-2 tasks (175M +0.173 [−0.066, +0.429], 600M +0.102 [−0.087, +0.320], two seeds +0.093 and +0.062). On DataDecide (Magnusson et al., 2025, English, 25 recipes), our own analysis, to be added to the paper, reproduces the strong SNR–DA relation (ρ = 0.89 [0.44, 0.96], 8 task families).

We will add an appendix on coverage with these analyses, and state the detectable gap in Limitations.

## Reproducibility, datasets and software

We will release the models and all checkpoints under Apache 2.0, the reformulated benchmarks as freely as each original benchmark's licence allows, the data mixtures under [TBD with co-authors: data-mixture licence], and the evaluation results. We will release the code. The training corpora (DCLM, FineWeb, FineWeb-2) and the benchmarks are public, and Appendices A–C give every size's hyperparameters, the language list of every data build and the evaluation protocol. The revision adds every task's evaluation settings (prompt format, few-shot examples, metric).
