# ARR review: verification, fixes and open questions

Response work for the ARR review in [arr_review.md](arr_review.md) of the submitted paper
([arr_submission.pdf](arr_submission.pdf)). The Overleaf source of the submission is committed as
`568d0b93` ("overleaf source submission arr"). Everything below is uncommitted on top of it.

All numbers come from the local `src/signal-and-noise/data/ladder-report/ladder_report.csv` (2026-10-11), which is the report the
submission used. Every new script was reviewed line by line by an independent reviewer. The fixes from that review were applied
and the scripts re-run. The paper compiles cleanly (50 pages, no undefined references).

## 1. Where things are

### Paper (`documents/paper/`)

| File | Change |
|---|---|
| `sections/app_04_arr_measurability.tex` (new) | W5 no-exposure baseline and its table, LLM-RF manual review, W4e permutation null for the scaling fits |
| `sections/app_05_arr_agreement.tex` (new) | W1/W3 DA-size table with cluster-bootstrap intervals, permutation null, design-axis pair counts; W7 per-benchmark guide (62 rows), decay split, English vs non-English, language averages, low-resource languages; W2 seed-noise section; note on Table 9 |
| `sections/app_06_arr_surrogates.tex` (new) | W3/W4f/W7.3: noise definition, split-half SNR selection, per-scoring and per-benchmark correlations |
| `tables/app_arr_decision_guide.tex` (new) | Rows of the guide table (also inlined in `app_05_arr_agreement.tex`) |
| `sections/main.tex` | `\input`s for the three new files; `\usepackage{multirow}` |
| Other `sections/*.tex`, `tables/*.tex`, `custom.bib` | Text fixes listed in §3 |

### Analysis (`src/signal-and-noise/analysis/`)

Each script writes into `<rq>/pretraining/predictivity/arr/`.

| Script | Answers | Figure |
|---|---|---|
| `rq00_gate_and_curves/arr_accounting.py` | W6 counts, W4d token ratios | – |
| `rq00_task_reformulation/arr_reformulation_validity.py` | W5, W4b, permutation null, Belebele/INCLUDE counts | `no_exposure_pass_rate.png` |
| `rq01_scaling_predictability/arr_fit_null.py` | W4e | `fit_null.png` |
| `rq02_decision_accuracy/arr_da_size_table.py` | W1, W3 | `da_size_table_figure.png` |
| `rq02_decision_accuracy/arr_decision_guide.py` | W7, W4c, Limitations 1 | `decision_guide_decay_curves.png`, `decision_guide_guide.png` |
| `rq02_decisive_pairs/arr_reference_noise.py` | W2, W3.5, Table 9 | `da_size_by_ref_gap_mono_axis.png` (its outputs sit in rq02_decision_accuracy's `arr/`) |
| `rq04_surrogates/arr_surrogates.py` | W3, W4f, W7.3 | `arr_surrogates.png` |

Re-running needs `HF_HUB_OFFLINE=1` and a thread cap. Most scripts take `--cache`/`--frame` to reuse a pickled ladder frame; loading the pool takes about 20 min.

The scripts are **not** in `run_all_predictivity.sh`. Under RULES rules 16/17 their outputs are orphans, and `check_rules.py` will flag them. See open question O1.

## 2. Weakness by weakness

### W1. Task selection and pooled scoring rules: **reviewer correct**

The four quoted numbers come from four combinations of population, pair set and average, and the text never names them:

| Quoted number | What it actually is |
|---|---|
| "59–61%" (§5.2) | Pair-weighted ratio over Figure 3's own population: single-axis pairs, accuracy and bBPB pooled, median-DA ≥ 0.66 selection, 705–734 tasks. The figure itself draws the task mean (0.64/0.61/0.63/0.60/0.64). |
| Box "0.51–0.56" | Multi-axis, accuracy only, gated tasks: 0.503–0.557 in Figure 16. Gated also at 1.7B it is 0.51–0.56. |
| App. E.3 "0.58" | Multi-axis pooled ratio, accuracy and bBPB, unselected. |
| BPB "0.74–0.94" | Task mean, whereas E.3 quotes the pooled ratio for benchmarks in the same sentence. |

- **Figure 3 is mostly bBPB.** 88% of its tasks are bBPB: 624 bBPB tasks against 81–110 accuracy tasks.
- **New table (`tab:arr_da_size`).** Without the selection, accuracy DA-size is 0.49–0.52 on single-axis pairs and 0.51–0.56 on multi-axis pairs. On a fixed set of 361 tasks:
  - Accuracy rises +0.06 [0.01, 0.11] on multi-axis pairs. Resampling whole benchmarks gives [−0.00, 0.12], so the rise is at most modest.
  - bBPB is flat: −0.04 [−0.09, 0.01].
- **bBPB vs accuracy on the same 353 tasks.** bBPB leads by 0.20 at 90M and 0.10 at 1B.
- **The 0.56 → 0.69 rise in Figure 17 is mostly the selection.**
- **Fixed-population figure.** One exists (`figures/app_rq02_fixed_rq2.png`) but it is not in the submitted paper.
- **Paper:** `app_05_da_analyses.tex` gets a paragraph naming the population of every quoted number, and `app_05_arr_agreement.tex` holds the table.

### W2. Reference noise: **reviewer correct; the suggested ceiling formula is not**

- **The "two seed SDs → 0.69–0.73" box** comes from `rq02_decisive_pairs/decisive_pairs.py`, whose appendix page is commented out of `main.tex`. It uses:
  - multi-axis pairs, accuracy and bBPB pooled;
  - s = the median 3-seed SD over the replicated configurations, reused unchanged at 1.7B;
  - a pair is kept if |Δ| > 2√2 s.

  The method is now described in the appendix.
- **Seed SD.** Pooled within configuration from the replicate seeds only: median 1.06 accuracy points, ×1.24 from 175M to 1B.
- **Seed-1904 BPB offset.** The seed-1904 runs sit off their replicates on per-language BPB:

  | Configuration | Offset (replicate SDs) | Direction |
  |---|---|---|
  | 600M K=50 | +4.4 | worse, 50/50 languages |
  | 600M K=2 | +2.2 | worse |
  | 1B L30-A | −1.5 | better |

  There is no such offset on accuracy or bBPB. The cause was not found locally; see O3.
- **Test-retest.** Two seeds of the same designs agree on 0.63–0.64 of accuracy pairs and 0.57–0.62 of bBPB pairs.
- **Proxies against the 1.7B reference (single-axis):**

  | Scoring | Proxies (90M–1B) | Between two seeds |
  |---|---|---|
  | Accuracy | 0.50–0.52 | 0.63–0.64 |
  | bBPB | 0.55–0.59 | 0.57–0.62 |

  - 84% of accuracy pairs and 88% of bBPB pairs are within 2 noise units at the reference.
  - Above 3 units, proxies agree on 0.62–0.70 (accuracy) and 0.75–0.80 (bBPB).
- **The reviewer's arcsin ceiling overpredicts the observed test-retest by 0.10–0.24**, because effect sizes are heavy-tailed. The paper uses a per-pair seed-to-seed expectation Φ(m)²+Φ(−m)², which overpredicts by 0.04–0.11, plus an oracle bound Φ(m). The observed test-retest is reported beside both.
- **Averaging the 95% and 100% reference checkpoints** changes DA by ≤ 0.01.
- **3B check.** 87% of the 1.7B and 3B accuracy gaps are within 2 noise units. Agreement is 0.52, against a seed-to-seed expectation of 0.62.
- **Table 9 (near-ties) has no generator** and no current population reproduces it. A sentence says so; see O4.
- **App. F's claim** "§6 reports every intervention's effect against the seed noise" was false and is corrected.

### W3. No intervals, few pairs: **reviewer correct**

- **Pairs per proxy size:**
  - single-axis: temperature 4, optimizer 3, activation 3, depth 10, scheme 12, language count 45 (77 in all);
  - multi-axis: 496.
- **Optimizer and activation** are read only on the K=8 languages.
- **Temperature's "72–75%"** comes from bBPB and the selection:
  - on all tasks above chance it is 0.60–0.63;
  - on accuracy alone, 0.51–0.56.
- **Individual pairs.**
  - No temperature, optimizer or activation pair is ordered like the reference on more than 61% of accuracy tasks.
  - On BPB the proxies order Muon vs AdEMAMix *opposite* to 1.7B on 62–100% of languages. This is a genuine cross-scale reversal; see O5.
- **Axis effect.** A logistic model with z bins plus a permutation test over the 77 design pairs leaves the axis differences in place (accuracy p = 0.004, adjusted DA 0.47–0.54).
- **SNR selection.** In a split-half over languages (1,000 splits), rel-std is chosen 89% of the time. Held-out r is 0.53, equal to in-sample, so selection does not inflate the correlation.
- **Pooled correlations (Simpson effect): reviewer correct.** Figure 4 pools accuracy and bBPB:
  - Within scoring, ρ = 0.44–0.51, against 0.53–0.60 pooled.
  - Per-scoring intervals all exclude 0.
  - Table `tab:arr-sur-scoring`.

### W4. Overclaims

| Point | Verdict | What was done |
|---|---|---|
| (a) tokens/format/scoring "more than" size (intro) | Overclaimed | Main text not changed (O6). The data now show: scoring matters (bBPB > acc by 0.10–0.20 on the same tasks); accuracy DA rises at most modestly with size; no DA analysis by tokens exists for accuracy. |
| (b) "reformulating improves decision reliability" (conclusion) | Not supported: only one task (INCLUDE Urdu) has original and reformulations above chance | **Conclusion reworded**: "makes evaluations measurable at small scales, a precondition for decision reliability". |
| (c) monolingual statistics "do not transfer" (intro) | Not supported as stated | English vs non-English DA computed: no English advantage on accuracy (all intervals include 0); English *lower* on bBPB (−0.09 to −0.11). Appendix paragraph added; intro sentence left (O6). |
| (d) "ten times fewer tokens" | Overclaimed | Appendix D.3 rewritten: holds 8–10× for the INCLUDE variants, reverses for MMLU (Okapi) RF (16M vs 1M) and MMMLU RF (93M vs 30M). |
| (e) compute recommendation from R² | Partly | Permutation null: 9% (size) and 0% (training) of tasks reach R² ≥ 0.5 by chance, against 88% and 74% observed. With matched point counts: training 85% vs size 88%; 12 tasks trend on training only. Appendix added; the main-text recommendation (p. 5) should be softened (O6). |
| (f) "ρ = 0.93 for HellaSwag" | Not supported: it was a maximum over 211 catalogue statistics in an excluded table | Main text now says 0.80 (reproducible with the Figure 4 surrogate, [0.52, 0.91]); per-benchmark table added. |
| (g) conclusion scope | Fair | Not changed (O6). |

Also fixed in the main text, each a few words:
- "86 of 105 languages" now says "tasks";
- "431 tasks" is now 419;
- the TruthfulQA variant is named: TruthfulQA-Multi MC1, Spanish;
- "decrease in predictability" is now "decrease in accuracy";
- "No metrics … predicts" is now "No metric … predicts";
- Chen et al. (2025) is replaced by Schaeffer et al. (2024) in Related Work.

### W5. Validity of the reformulated tasks: **reviewer correct; important**

- **No-exposure baseline.** English-only (K=1) models pass LLM-RF Belebele in 57/58 non-English languages at 90M and 58/58 above, including non-Latin scripts. RF Belebele, HellaSwag (Okapi) and MultiBLiMP have the same floor.
- **Training on the language adds signal only with size.** On LLM-RF Belebele at 1.7B, accuracy above chance is 0.18 with the language trained against 0.08 without.
- **INCLUDE and Global-MMLU rewrites** pass mostly with exposure: INCLUDE LLM-RF passes 32/36 with exposure, 11 without.
- **The "≤440K" thresholds in Table 7** are the token floor, not a measured threshold.
- **Lexical overlap**, on the 70 local pilot items (Chinese excluded): picking the option that overlaps most with the passage is right for 36% of rewritten items, 32% of originals, against 25% by chance. Indicative only.
- **Manual review:** 230 pilot items over 23 tasks, read in es, eu, zh, el, tr, ar (most in fa, hi); estimated 5–7% defect rate. Now in the appendix.
- **Partial-input baselines** (options only, no passage) need new evaluations (O2).
- **INCLUDE v2** is the unreleased `include-128` set (128 language–country pairs). We registered its 77 pairs in 42 trained languages. Documented in the Table 6 caption without identifying the source (O7).
- **Machine-translated benchmarks** (ARC (MT), the Okapi sets, LAMBADA fr/de/it/es) are now named in the Table 6 caption.

### W6. Contradictory counts: **reviewer correct; every one reconciled**

- **New accounting table** in App. C (`tab:app_accounting`): 95 benchmarks / 1,488 tasks considered → 229 discarded + 321 not adopted (292 screened, all passing at 1B or 1.7B; 29 never screened) → 52 / 938 analysed → 933 with a chance level → passing per size → the population of each figure.
- **Screening rule.** The rule actually applied: at chance (fewer than half of the trained seed-1904 runs above chance) at both 1B and 1.7B. The contradicting p. 19 sentence is fixed.
- **Table 6:**
  - The header said 40 benchmarks / 695 tasks; it now says 34 benchmarks / 695 item sets / 938 tasks with variants.
  - "Trained > Langs" came from rows merged by hand; ACP-Bench, BBH and CulturalBench are restored to 1/1, 1/1, 8/8.
- **Table 3 3B rows.** These were wrong in the submission. The code grid has A at K ∈ {8,15,30,50} and B at {8,15}: 58 and 22 runs, total unchanged.
- **Table 1** now lists seeds 28 and 1797.
- **Belebele "of 105".** 105 counts tasks (language-script), including untrained languages. The appendix now says so.
- **App. E.6's "933"** is 938 minus the 5 LAMBADA tasks, which have no chance level.
- **"Ten of the 30 formats".** The pooled fit covers 30 formats; Table 7 shows 28. Now stated.
- **DA-goal** is renamed DA-target in the appendix text. The labels inside the figure images still say DA-goal (O8).

### W7. Decision guide and decay phase: **reviewer correct**

- **Per-benchmark guide** (62 rows, `tab:arr_guide`). Without the selection, only HellaSwag (accuracy and bBPB) and XStoryCloze bBPB reach DA-size 0.75, all at 1B. 22/35 bBPB rows and 6/27 accuracy rows have their interval above 0.5.
- **Decay phase.** DA-ckpt jumps +0.07–0.10 between 80% and 90%, larger than any earlier step (≤ 0.05). DA-target does not move there (0.00 to +0.02), so the jump is self-agreement with the end of the decay.
- **Checkpoint noise.** The code already uses the residual SD around a linear trend over the decay window (`utils.NOISE_DETREND`, rule 4); App. F wrongly said "population SD", now fixed. The raw SD gives much weaker correlations (0.19–0.48 instead of 0.53–0.60).
- **Language-averaged decisions** raise accuracy DA by 0.05–0.08. bBPB is unchanged. No benchmark average reaches 0.75.

### W8. Positioning: **reviewer correct; fixed in the appendix**

- bBPB is now credited to Heineman et al. (2025) in App. C ("Following …").
- RF is presented as the cloze formulation of OLMES.
- A "Relation to prior work" paragraph opens App. D, saying what confirms OLMES, FineTasks, DataDecide, SNR and Bhagia et al., and what is new.
- The Related Work section (main text) is unchanged apart from the Chen → Schaeffer 2024 swap (O6).

### Comments section

- **Citations added:**
  - Chinchilla, FineWeb, ARC, HellaSwag, AdamW and Llama 3 (new bib entries where missing);
  - LAMBADA → Paperno et al. 2016;
  - WSD → MiniCPM and Hägele;
  - Wilson and McNemar;
  - Global PIQA → arXiv v2.
- **Licences paragraph** in App. B: corpora ODC-By / CC BY 4.0; RF and LLM-RF versions inherit their source's licence, e.g. Belebele CC BY-SA 4.0.
- **Typos and punctuation** fixed: "(Figure 8.)", "predictably .", "(Figure 19).", "checkpoint..". The D.3 text and the Figure 8 caption now agree on "from 10M on".
- **"Full results are in Figure 7 and"** and **"models rarely exceeds"**: neither is in the submitted text. The reviewer misread.
- **Permutation null.** A no-signal proxy reaches DA 0.47, not 0.5. Accuracy DA is 0.50–0.56 multi-axis and 0.49–0.52 single-axis, i.e. 0.03–0.09 above the null. Now in the appendix.
- **600M dips.** On BPB these come mostly from the seed-1904 offset and from the 600M depth pairs, which are not size-matched (already in `plan/600m-depth-pair-mismatch.md`).

### Limitations items

- **Languages lost by the filter.** From 350M, every trained language keeps at least one accuracy task above chance; Bosnian has none at 90M and 175M. The K=50-only languages keep 4.6–7.2 tasks, against 15.6–22.6 for the K=8 languages, at similar DA. The appendix now recommends per-language BPB for these languages.
- **CO2 estimate:** not added (O9).

## 3. Open questions (need your decision)

- **O1. Orphan outputs.** The seven `arr_*.py` scripts and their `arr/` folders are not in `run_all_predictivity.sh`. Their names do not follow rule 16, so `check_rules.py` will fail on commit. Options:
  - wire them into the driver;
  - list them as a one-off ARR exemption;
  - keep the results only in the paper.

  The outputs are also git-LFS paths. A stale `run.log` from an aborted run sits in `rq00_task_reformulation/pretraining/predictivity/arr/`; I did not delete it.
- **O2. Partial-input baselines** (options only, no passage) and overlap on the full LLM-RF item set need new evaluations and the full `rf-data/rfgm` items on the cluster.
- **O3. Seed-1904 BPB offset** (600M K=2/50 worse, 1B L30-A better than both replicates). `models.json` shows no config difference. Data order under `--seed` is unverified, and the cluster logs are needed. This bears on the 600M BPB dip.
- **O4. Table 9.** Drop it, or replace it with the DA-by-z table (`da_by_z.csv`).
- **O5. Muon reversal.** Proxies order Muon vs AdEMAMix opposite to 1.7B on BPB at every size. Worth a sentence in the main text?
- **O6. Main-text rewording beyond a few words.** Proposed, not applied:
  - intro (W4a, W4c);
  - §4.3 compute recommendation (W4e). Suggested text: "With equal numbers of points, size and training fits are about equally often predictable (88% and 81–85%), so adding sizes is only a weak preference";
  - §5.2 "no consistent improvement with model size" plus the summary box, to cite `tab:arr_da_size` and the seed ceiling;
  - conclusion scope (W4g);
  - the §6 HellaSwag sentence;
  - a positioning paragraph in Related Work (W8);
  - abstract "218 multilingual models" (30 are English-only);
  - basing Figure 3 on the unselected or fixed population (W1 fix 5).
- **O7. INCLUDE v2 citation and licence.** The source (`epfl-nlp/include-2.0`, an EMNLP 2026 paper) is author-identifying. Use an anonymised `@misc` during review? Licence not found.
- **O8. Figure labels.** Some figure PNGs still say "DA-goal". Regenerate them with "DA-target"?
- **O9. Harness version and few-shot counts** (`harness_src_commit` in the cluster `job.json`), the Gemini prompt and its settings, and a CO2 estimate for the 199,200 GPU hours all need cluster information.
- **O10. Paper vs disk counts.** The gate mask on disk gives 4 / 85 / 2 / 31 where the paper says 5 / 86 / 3 / 32 (Belebele original/RF, INCLUDE original/LLM-RF). Which snapshot did the paper use? Should §4.2 switch to trained-only denominators (59 / 29 / 36)?
- **O11. Gate gap.** K=1 models pass the letter-format Global-MMLU original in 67% of languages at 90M, likely answer-letter bias. Add a constant-answer check to the gate?
- **O12. Main-text headline numbers.** Several (59–61%, 72–75%, "close to chance 0.51–0.56", "two seed SDs 0.69–0.73") should be re-quoted from `tab:arr_da_size` and `tab:seed_ceiling` with their populations named. Not done, since that means main-text edits.
- **O13. Staged files.** Some paper and script files are staged in git, not just modified. I did not stage them; check before committing.
