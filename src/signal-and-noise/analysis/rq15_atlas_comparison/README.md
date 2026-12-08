# RQ15 — Do our ladder's loss trends match ATLAS?

Every number in this README is read from the CSVs in [`pretraining/predictivity_seeds/`](pretraining/predictivity_seeds/)
(README rule 7). The tables and number lists sit in blocks that `atlas.py` writes; the prose numbers around them are
not checked by the script and are re-read against the CSVs whenever the blocks change (rule 8). The snapshot date is
the first line of the setup block below.

## Question

ATLAS (Longpre et al., arXiv 2510.22037v2) fits multilingual scaling laws on 774 runs: 10M–8B parameters, MADLAD-400,
languages sampled evenly, and a loss that does not depend on the vocabulary. We ask whether our ladder, measured in bits
per byte per language, reproduces the ATLAS findings that its design can test:

1. **The curse of multilinguality** (Eq. 7, App. B.7.1): L = L∞ + A·K^φ/N^α + B·K^ψ/D^β. More languages K raise the
   capacity term (φ = 0.11) and help the data term slightly (ψ = −0.04). The penalty shrinks for larger models, and model
   size gives larger marginal gains than data.
2. **Per-language scaling** (Fig. 1, Table C.1): multilingual training lowers the scaling exponent (0.26–0.64 for
   monolingual runs against 0.16–0.21 for Unimax runs). ATLAS calls the upward shift of the compute frontier (Unimax
   against monolingual at equal compute) a compute-efficiency tax and finds it most pronounced for English. Two
   readings follow: a level tax (higher loss at equal compute) and an exponent effect. Table C.1's English exponent
   falls from 0.41 to 0.16 (offset fits, E = 0.67 and E = 0.00), but that contrast also changes the vocabulary: 0.41 is
   the monolingual-vocabulary run. Its mixture-only contrast, monolingual training on the multilingual vocabulary against
   Unimax, is 0.63 (E = 0.83) to 0.16, the analogue of our fixed-tokenizer L1 → L2.
3. **Transfer** (§4): languages gain more from data that shares their script and family, and larger models transfer more.
4. **The fit itself** (Table 1): the full ATLAS law (Eq. 1–3, with an effective-data term for transfer and repetition)
   beats the Chinchilla-style and multilingual-scaling-law (MSL) baselines. The "> 0.3" of its text is the in-sample
   R² (0.98 against 0.64 and 0.67). On held-out sizes, R²(N), the gain is +1.88 and +1.54 (0.89 against −0.99 and
   −0.65); on held-out mixtures, R²(M), it is +0.21 and +0.12 (0.82 against 0.61 and 0.70).
   We cannot fit that law (no bilingual grid for its τ), so we ask a narrower question: do Eq. 7's K terms help out of
   sample?

## Bottom line (2026-12-08)

Deep ladder, 90M–1.7B, seed 1904; 95 % intervals are the ones the synthesis reads (wide for A2).

- **Curse on capacity (φ = 0.11): inconclusive alone, ATLAS's pair rejected jointly.** Eq. 7 (AIC-preferred
  language-scale form) gives φ = 0.044 [−0.002, 0.124] and ψ = −0.059 [−0.144, 0.020]; each holds 0 and ATLAS's
  value, but (0.11, −0.04) together sits at Mahalanobis² 58 against a cut of 5.99. The 0.116 of ATLAS's printed form
  comes from a form the data reject (RMSE 4.55 % against 1.56 %).
- **No curse on English at fixed English data: inconclusive, bounded.** The K elasticity of English BPB is 0.0014
  [−0.0016, 0.0042], at most about 1.4 % BPB from K = 2 to 50. The penalty's trend with size, −0.32 % per decade of N
  [−0.64, +0.01], points ATLAS's way (shrinks with size) but reaches 0: inconclusive.
- **Level tax on English: consistent.** L1 → L2 costs English +4.3 % BPB (3.8 to 4.6 over the six sizes, 11–44 √2·seed
  SDs). ATLAS's exponent drop is not the same comparison: our English local slope rises by +0.0040 [+0.0006, +0.0072].
- **Model size beats data at the margin: inconclusive.** Reduced-form a − b = 0.0136 [−0.014, 0.041]; the net K effect
  at fixed own data, κ = −0.0038 [−0.011, +0.004], is indistinguishable from 0.
- **Transfer by script and family: direction as ATLAS, no verdict.** Same-script share against L1 is −19.7 % per unit
  share [−26.3, −13.2] over languages, but the script jackknife [−52.4, +13.1] reaches 0 and Cyrillic carries most of
  it; same-genus given script (B vs A) is −32.6 [−50.0, −8.6] with both intervals below 0, but Holm p 0.14. Larger
  models transferring more: −3.5 [−8.7, +2.2], inconclusive.
- **Fit quality (Table 1): not the same comparison.** Eq. 7's K terms beat its Chinchilla form by 0.05 pp
  [0.002, 0.105] of log-BPB RMSE on held-out 1.7B and lose by 4.0 pp [3.3, 4.7] on held-out builds.
- **For the paper.** The fixed 50 % English design holds up: at that share English BPB does not move with the number of
  languages beyond about 1.4 %, so per-L contrasts are not confounded by a curse on English, and the one large English
  effect is halving its tokens (L1 → L2). This supports reading language effects through token share rather than
  language count: at fixed own tokens K has no measurable net effect on a language's loss. It is a statement about BPB,
  not about benchmark reliability, and it does not exclude an ATLAS-sized φ on the non-English capacity term.

## What differs from ATLAS

- **Sizes**: 90M–1.7B non-embedding (rule 10). The 3B rung is a flagged second version, described below. ATLAS spans 10M–8B.
- **Data**: D(N) = 100·N tokens. English (DCLM) is fixed at 50 % for L ≥ 2, and L1 is 100 % English. The other half is
  FineWeb-2, split by temperature over estimated tokens (T = 1 proportional, T = 3 for AT3). ATLAS samples languages
  evenly. So at L ≥ 2 **English gets 50·N tokens at every K**, which makes English the cleanest test of the capacity
  term. A non-English language's own D falls as K grows.
- **K = L ∈ {1, 2, 8, 15, 30, 50}**, English counted. The lists are nested and resource-ranked (scheme A) or
  diversity-first (scheme B). L2 swaps Russian for Chinese (ZH) or Spanish (ES).
- **Metric**: per-language BPB at the final checkpoint (`bpb_<FineWeb-2 subset>`, and `bpb_dclm` for English). Like
  ATLAS's loss it does not depend on the tokenizer, but it is a different quantity, so levels are not comparable. Signs,
  ratios and exponents are what we compare.
- **ATLAS's α and β are not printed.** We quote them only as the values implied by its r = 4 rule (model ×1.4, total data
  ×2.74), which gives φ/α ≈ 0.24 and ψ/β ≈ −0.27, so α ≈ 0.45 and β ≈ 0.15.

## Methodology

- **Population.** Pool `predictivity_seeds`, final checkpoints, seed 1904 for every fit. The primary ladder is deep
  (`ladder == "deep"`), so architecture is held fixed. Trained languages only (rule 2), except in A4. The replicate seeds
  give the seed-noise yardstick and nothing else.
- **Seed yardstick.** Replicate seeds exist only at 175M and 600M (A-L1, L2, L50; seeds 64, 313, 1904) and at 1B (A-L1,
  L2, L30 and B-L30; seeds 28, 1797, 1904). The English BPB seed SD is pooled per size as the RMS over those cells. At
  90M, 350M, 1.7B and 3B, which have no replicates, the RMS pooled over the three replicated sizes stands in (labelled
  `pooled` in `a1_english_penalty.csv` and in the table below). A difference between two cells is read against √2·SD;
  the A1 band and counts use ±2·√2·SD. A mean over m cells against one shared baseline is read against
  SD·√(1 + 1/m). A per-size SD rests on three seeds × three or four cells (six to eight degrees of freedom), and 175M's
  is 2.8–3.9 times smaller than 1B's and 600M's, so the A1 count is also given with the pooled SD.
- **Run-level seed noise.** A seed moves every language of a run together. From the replicated cells with two or more
  trained languages, the script splits a seed's deviation into that common shift and a per-language rest
  (`seed_noise_run_level.csv`, setup block).
- **Two versions of every fit** (user decision 2026-12-07). (i) 90M–1.7B is primary. (ii) 90M–3B adds the 3B cells an
  analysis reads (deep, seed 1904: A-L8/L15/L30/L50, plus B-L8/L15 where scheme B is in the population), loaded through
  `above_reference=True`. This is an explicit exception to rule 10, whose other reader is
  [rq10](../rq10_size_generalisation/README.md); RULES.md rule 10 names it. It is flagged in the code, in the script's
  `!!! RULE 10` line, in the `version` / `with_3b` columns and in the captions.
- **(ii) − (i) differences** are paired bootstraps. One draw resamples the 90M–1.7B units, and (ii) adds the 3B units
  (always the 3B point, for a single-series slope; a draw without it would be an exact zero). Each 3B cell is one run,
  so every draw adds its seed noise: the English seed SD for English, the common shift plus the per-language rest for
  the other languages. The 90M–1.7B fits are also scored on the held-out 3B cells. The 3B table carries a nominal p
  and a Holm-adjusted p within each estimate family; a nominal p near 0.04 is read as nominal, not as a finding. The
  two jackknives (over sizes in A2, over scripts in A4) refit the observed data and carry no 3B seed-noise draw, so
  the A2 and A4 rows of the 3B table take the larger p of their two estimators and count only when both intervals
  exclude 0.
- **The 3B rung is one realisation.** Seed noise is resampled, but the rung's own offset is not: the A2 residuals
  share a component per rung several times the seed noise (+2.5 % at 350M, A2 block), and 3B has only one. Every
  (ii) − (i) claim is therefore conditional on the realised 3B rung.
- **Architecture populations** (addendum 3). Deep is primary. The robustness rows are deep+shallow, deep+swiglu,
  deep+muon, deep+swiglu+muon (all of arch deep, differing in activation or optimizer) and all four ladders. A
  multi-ladder population gets one log-BPB offset per extra ladder. E pins at 0 on this ladder (below), so an offset in E
  could not absorb an architecture difference, and the offset goes on the level instead.
- **Sizes are present, not parameter-matched.** Every ladder has the six sizes 90M–1.7B, but each cell's N is its own
  non-embedding count from `configs/models.json` (the coverage table lists them), not the size label. The 600M depth
  pair is the flagged case (`utils.UNMATCHED_PAIRS`, RULES.md "Size matching"), and 90M shallow is about 5 % smaller
  than 90M deep. The populations are not design-matched either: swiglu and muon exist at A-L8/L15/L30 only, shallow has
  no ZH, ES or AT3-L15/L30, and 3B is deep only.
- **N and D** come from one source: N is the cell's `n_non_emb`, and D is a language's share of the cell's budget
  (`utils.train_tokens`, 100 × that same N).
- **Token shares** (`token_shares.csv`; section "Token shares" below). `utils.language_token_share` reads the builders'
  plan files, which live on capstor. Off the cluster, the shares are rebuilt the way the builder computes them: ∝ p^(1/T)
  over each subset's estimated tokens, with rq02's exact scheme-A L50 shares as the weights.
  - The L50 match is **by construction**, not a check: the weights *are* `share_L50` (Bosnian, which rq02 leaves out, gets
    the remainder of the 50 % half).
  - The AT3 (T = 3), sub-list (L8–L30) and scheme-B shares built from those weights are an **unvalidated
    reconstruction** off the cluster: no builder caps or plan files were checked. Every scheme-B L8–L30 language is in
    A-L50, so no byte fallback is used. The `source` column records where each share came from. On the cluster it is `plan`, or
    `plan (per language; subsets split by estimate)` where a language has several FineWeb-2 subsets:
    `language_token_share` folds the builder's per-subset tokens into one share per language, and the script splits it
    back by estimated tokens, so that within-language split is reconstructed, not exact.
- **Uncertainty.** Percentile bootstraps with a fixed seed. The resampling unit is stated with each estimate:
  - sizes, for single-series slopes and the A3 per-language tests. Six (or seven) units make these intervals
    approximate, so each slope also carries its seed-noise SD (`seed_sd_slope`: the seed SD of a point over
    √Σ(x − x̄)²);
  - cells, for the A1 English fit and the per-language Eq. 7;
  - languages, for medians over languages and the pooled A2 fits. The seven L8 languages' paired differences (exponent
    at L minus at L8) all come from the same two runs per size, so they are not independent: their median is
    bootstrapped over languages with the two runs' seed noise (one common shift per run and size, plus one per
    language, through the slope weights) added to every draw, and read against its seed-noise SD. A (ii) − (i) median
    over seven languages has its p floored at 2/2⁷ = 0.016, the smallest an exact sign test allows;
  - sizes again, by a jackknife, beside the language bootstrap of the deep A2 fits and the A3 English contrast. The A2
    residuals share a component per rung that a language bootstrap cannot see, so the language-only intervals are too
    narrow for the exponents. Every jackknife interval uses the t quantile with n − 1 degrees of freedom (2.57 for six
    sizes), not 1.96;
  - cells, by a cluster bootstrap beside both of those, for the A2 reduced form (1000 draws, every population) and the
    deep Eq. 7 (200 draws). Nearly all of the A2 residual is shared by the languages of a cell, and the cells' K, T and
    lists are what identify φ, ψ and κ, so neither the language bootstrap nor the size jackknife (which drops whole
    rungs) sees that variation. A draw resamples the 90M–1.7B cells and keeps the 3B cells with a seed-noise draw. The
    A2 verdicts read the *wide* interval, the widest of the three, and the joint check of ATLAS's (φ, ψ) pair reads
    the cell-bootstrap covariance. The robustness populations' Eq. 7 has no size jackknife or cell bootstrap, so
    the population table compares A2 on the language bootstrap in every population and cannot change a wide-interval
    verdict;
  - series, for the A3 English population slope (five per ladder: descriptive), and languages for the non-English
    one; both add each run's seed noise to every slope in every draw, (i) and (ii) alike;
  - for A4, target languages (iso2, so the dialect and script variants of one language are one cluster), and scripts
    by a leave-one-script-out jackknife. The script share is constant within a script in a pair and varies in only five
    scripts, so a percentile bootstrap over scripts rests on one or two clusters and gives degenerate intervals (it
    stays in the CSV, with its degenerate draws dropped and counted). The jackknife's interval and t degrees of freedom
    count only the scripts in which the term's share varies (`n_scripts_jk`: five for the script terms, more for genus
    and family): a script without variation barely moves the estimate but would inflate n and the df. A verdict needs *both* the language-clustered
    interval and the script jackknife to exclude 0 on the same side, an unbroken leave-one-script-out range, and Holm
    across the seven A4 synthesis claims; it names a script whose removal leaves less than half the estimate. For the
    family terms the language is the natural unit, which the language-clustered interval covers;
  - test languages, with both fits held fixed, for every held-out RMSE difference. These intervals carry no fit
    uncertainty and see one realisation of the held-out rung, so they are labelled test-sample-only and are not counted
    when the populations are compared.

  The draws are 1000 everywhere except Eq. 7 on the five robustness populations (200 draws) and Eq. 7 per language
  (100 draws, for its intervals; its tests are profile likelihood ratios). A p of 0 is printed as < 0.001 (below one
  in 1000 draws).
- **Runtime: a deviation from the spec.** About 30–50 minutes end to end on a laptop, depending on its load, against
  the spec's 15-minute target (loading 1.5 minutes; Eq. 7 over the six populations most of the rest). `--cache` skips
  the load when iterating.
- **Fits.** Bounded least squares on log BPB with an analytic Jacobian and a multi-start grid (Hoffmann-style).
  Bootstrap refits start from the point fit; every tenth Eq. 7 draw is refitted from one alternative (grid) start too,
  as a check on that warm start. Every Eq. 7 fit records convergence (least_squares' success at the best start) and
  counts the starts whose exact trust-region step failed, in the fit and bootstrap tables. Bound flags cover the
  exponents only; E is reported on its own. Huber estimates sit beside OLS in A4, and a synthesis verdict that rests on
  both takes the weaker. Holm corrects the per-language tests of A2, A3 and A4. The per-language Eq. 7 tests φ = 0 and
  ψ = 0 by a profile likelihood ratio (pinned at 0, the rest refitted, χ²₁), since 100 bootstrap draws floor a p at
  0.01; its rows share a rung residual, so those p are approximate.
- **What has no (ii) version, and why.** The per-language Eq. 7 and the vs-L8 per-language tests stay on 90M–1.7B: 3B
  adds one cell per series at A-L8–L50, the per-language fits are already weakly identified, and each series' (ii) − (i)
  exponent shift is in `a3_exponents_3b_diff.csv`. The collinearity table has both versions.
- **Figures** carry their how-computed line at the top, above the panel titles (rule 12).
- **E sits at its lower bound 0 in the single-series offset fits.** This holds for every A1 fit and draw, every deep,
  shallow and swiglu A3 series (only ten muon series keep E > 0, A3 block), and every per-language Eq. 7 fit. On 90M–1.7B (an 18× span in non-embedding N) the curves show no asymptote, so every
  exponent from those fits is **a local log-log slope**, not an asymptotic exponent comparable with ATLAS's α. The
  pooled Eq. 7 is the exception: with language-specific E it keeps E > 0 for most languages.

<!-- BEGIN auto:atlas-setup (atlas.py --pool predictivity_seeds) -->
Snapshot: ladder report of 2026-10-11 (local cache; the date the fetch stamped on `ladder_report.md`), 218 cells read, 6 of them at 3B.

**Seed yardstick** (`seed_noise_yardstick.csv`, pooled from the per-cell SDs in `seed_noise_bpb.csv`; English BPB seed SD; deep cells with replicate seeds):

| size | replicated cells | seeds | English seed SD | source |
|---|---|---|---|---|
| 90M | none | 1 | 0.00187 | pooled over 175M, 600M, 1B |
| 175M | A-L1, A-L2, A-L50 | 3 | 0.00066 | this size |
| 350M | none | 1 | 0.00187 | pooled over 175M, 600M, 1B |
| 600M | A-L1, A-L2, A-L50 | 3 | 0.00256 | this size |
| 1B | A-L1, A-L2, A-L30, B-L30 | 3 | 0.00186 | this size |
| 1.7B | none | 1 | 0.00187 | pooled over 175M, 600M, 1B |
| 3B | none | 1 | 0.00187 | pooled over 175M, 600M, 1B |

**Run-level seed noise** (`seed_noise_run_level.csv`; log BPB, trained languages, 7 replicated deep cells with two or more languages): the shift a seed gives every language of a run has SD 0.0035 (per cell 0.0004 to 0.0059), the rest 0.0010 per language. Every (ii) draw adds this noise to the single 3B runs.

**Population coverage** (`populations_coverage.csv`; seed 1904; non-embedding parameters per size from `configs/models.json`, the N every fit uses; 3B is deep only):

| ladder | sizes | N (M) | L | builds | cells |
|---|---|---|---|---|---|
| deep | 90M 175M 350M 600M 1B 1.7B 3B | 92.9 176.2 344.1 594.5 944.1 1672.2 2997.5 | 1 2 8 15 30 50 | A AT3 B DCLMP ES FWEB ZH | 102 |
| muon | 90M 175M 350M 600M 1B 1.7B | 92.9 176.2 344.1 594.5 944.1 1672.2 | 8 15 30 | A | 18 |
| shallow | 90M 175M 350M 600M 1B 1.7B | 88.1 172.0 346.8 616.6 947.6 1665.3 | 1 2 8 15 30 50 | A AT3 B | 60 |
| swiglu | 90M 175M 350M 600M 1B 1.7B | 92.9 177.2 342.4 594.5 947.3 1672.2 | 8 15 30 | A | 18 |

Not parameter-matched: 600M shallow is not size-matched to 600M deep: +3.7 % non-embedding parameters (616.6M vs 594.5M), width 2048 vs 1536 and about +15 % compute (`utils.UNMATCHED_PAIRS`).
<!-- END auto:atlas-setup -->

## Token shares

A2 and A4 need each language's share of a cell's tokens. Off the cluster they are rebuilt from rq02's scheme-A L50
shares (Methodology).

![token shares](pretraining/predictivity_seeds/token_share_validation.png)

[PNG](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq15_atlas_comparison/pretraining/predictivity_seeds/token_share_validation.png) ·
[CSV](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq15_atlas_comparison/pretraining/predictivity_seeds/token_share_validation.csv) ·
`token_shares.csv`

Population: the 49 FineWeb-2 subsets of scheme A at L50 (no gate: shares, not scores). Bosnian, which rq02 does not
list, is drawn hollow.

Key findings
- **A share proportional to train-split bytes would be off by a median of 25 %**, and by up to 71 % for one language
  (the script prints both; `rel_err_bytes` in the CSV). Estimated tokens, not bytes, are the builder's allocation base.
- **The L50 weights equal rq02's shares by construction.** The figure checks the bytes shortcut, not the reconstruction.
- **Three parts stay unvalidated off the cluster**: the T = 3 shares, Bosnian's remainder share and the scheme-B lists.
  The builders' plan files (`source = plan` in `token_shares.csv`) are the real check.

Follow-ups
- On the cluster, compare `token_shares.csv` with `utils.language_token_share` for AT3 and scheme B, the shares no
  local table can check.

Next: [A1](#a1--is-there-a-curse-on-english-at-fixed-english-data) uses these shares' one fixed point, English's 50 %.

## A1 — Is there a curse on English at fixed English data?

English is the one language whose own data does not change with K (50·N tokens at every L ≥ 2). A capacity curse
(φ > 0) would show as English BPB rising with L at a fixed size.

![A1](pretraining/predictivity_seeds/a1_english_penalty.png)

[PNG](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq15_atlas_comparison/pretraining/predictivity_seeds/a1_english_penalty.png) ·
[CSV](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq15_atlas_comparison/pretraining/predictivity_seeds/a1_english_penalty.csv) ·
`a1_english_penalty_trend.csv`, `a1_english_fit.csv`, `a1_english_fit_ci.csv`, `a1_english_fit_3b_extrapolation.csv`

Population: pool `predictivity_seeds`, deep, seed 1904, scheme A (T = 1), with AT3 and B as robustness rows; English =
`bpb_dclm`, sizes 90M–1.7B plus 3B in version (ii). No benchmark gate (BPB has no chance level).

There is no 3B L2 cell, so panel (b) and the (ii) penalty trends measure the penalty against L8 instead of L2.

<!-- BEGIN auto:atlas-a1 (atlas.py --pool predictivity_seeds) -->
- Penalty vs L2 (scheme A, 90M-1.7B, L8-L50): -0.30 % to +0.78 % (largest at 600M L50); 5 of 24 cells beyond 2 √2-SDs of seed noise with each size's own SD, 5 with the pooled SD (the per-size SDs rest on about six degrees of freedom; 175M's is the smallest). At 1.7B: L8 -0.29 %, L15 -0.30 %, L30 +0.01 %, L50 -0.03 %.
- Trend of the mean penalty, % per decade of N, (i), case bootstrap over six sizes (approximate), seed-noise SD of the slope in brackets: A -0.32 [-0.64, 0.01] (SD 0.22); AT3 -0.48 [-0.70, -0.23] (SD 0.23); B -0.28 [-0.56, 0.08] (SD 0.23).
- L1 → L2 (half the English tokens, K 1 → 2): +3.76 % to +4.64 % (11-44 √2-SDs); trend -0.69 [-1.42, -0.08] pp per decade.
- Fit E + A·K^φ·N^−α (deep, L ≥ 2, scheme A, 30 cells): φ = 0.0014 [-0.0016, 0.0042], α = 0.0845 [0.0819, 0.0879]; with AT3 and B (66 cells) φ = 0.0017 [-0.0007, 0.0041]. E is at its lower bound 0 in the point fit and in 100 % of the draws, so φ is d log BPB / d log K of the total English loss and α a local log-log slope; an exponent sits on its bound in 0 % of the draws.
- AIC / BIC: with K -279.3 / -273.7, without K -280.3 / -276.1, six-parameter form -275.5 / -267.1.
- 3B: the 90M-1.7B fit's error on the 4 scheme-A 3B cells is +0.32 % to +0.50 % (positive = over-predicts BPB). (ii) φ = 0.0012 [-0.0016, 0.0039].
<!-- END auto:atlas-a1 -->

Key findings
- **Model-free, the curse on English is under 1 % and mostly inside seed noise.** It is largest below 1B (+0.78 % at
  600M L50) and gone by 1.7B, so the direction matches ATLAS (the penalty shrinks with size). The scheme-A trend's
  interval reaches 0, and the trend is about 1.5 seed-noise SDs of a six-size slope. Five of the 24 cells exceed
  2·√2 seed SDs with each size's own SD and five with the pooled SD, so the few-degrees-of-freedom 175M SD does not
  drive the count.
- **Parametric, English BPB does not move with K at fixed English data.** The interval of the K elasticity includes 0,
  and AIC/BIC do not prefer the K term; adding AT3 and B does not change it. The
  six-parameter form (+ C·N^−γ) is not identified.
- **This φ is not ATLAS's φ.** E pins at 0, so the fit is log-linear and its φ is the elasticity of the *total* English
  loss in K (the analogue of A2's κ). ATLAS's φ multiplies only the capacity term, and A2 finds that term's K effect
  offset by the data term. The synthesis therefore reads A1 as a sign test of a net curse (inconclusive), not as a
  value comparison.
- **Halving English data (L1 → L2) is the large effect.** It costs English several percent of BPB, tens of seed SDs,
  and the cost shrinks with size. This step changes English data and K together, so it is a data effect, not φ.
- **That step is ATLAS's level tax.** ATLAS's frontier shift compares a multilingual with a monolingual run at equal
  compute, where English also gets fewer tokens, and so does L1 → L2. The synthesis reads it as consistent; only the
  slope disagrees ([A3](#a3--does-multilingual-training-lower-the-scaling-exponent)).
- **Read against ATLAS's ψ, the sign of that step is what Eq. 7 predicts.** Doubling K multiplies the data term by
  2^ψ ≈ 0.97 at ψ = −0.04, a 3 % relief. Halving D multiplies it by 2^β ≈ 1.11 at ATLAS's implied β ≈ 0.15. The net is a
  cost, as observed; one step cannot separate ψ's small relief from the data effect.
- **What (i) can claim.** A bound, not an absence. At a fixed 50 % English share the K elasticity of English BPB is
  below about 0.004 (upper end of its interval), at most about 1.4 % BPB from K = 2 to K = 50. Model-free, a few
  sub-1B cells show a penalty beyond seed noise (up to +0.78 %) and none does at 1.7B. So a net curse on English is
  neither shown nor excluded below that bound (the synthesis reads it as inconclusive). It does not test the value of
  ATLAS's φ.
- **What (ii) can claim, and what changes.** With 3B, φ stays at zero and neither φ nor α moves significantly (3B table).
  The 90M–1.7B law over-predicts 3B English BPB by under 1 %, so the 3B rung does slightly better than the
  extrapolation. The verdict does not change.

Follow-ups
- A1 on non-English languages at a fixed own share, where the design allows it (A vs AT3 at one L), to test φ outside
  English without Eq. 7's coupling. [A2](#a2--atlas-eq-7-on-the-trained-non-english-languages) does this jointly.

Next: [A2](#a2--atlas-eq-7-on-the-trained-non-english-languages) fits Eq. 7 on the languages whose own data moves with K.

## A2 — ATLAS Eq. 7 on the trained non-English languages

A1 tests the capacity term on the one language whose data is fixed. The non-English languages carry both terms, because
their own D falls as K grows.

Eq. 7 separates the terms through their different N and D dependence (α vs β), and through the variation in D that T
(A vs AT3) and the lists (A vs B, L2 swaps) give at fixed N and K.

![A2](pretraining/predictivity_seeds/a2_eq7_fit.png)

[PNG](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq15_atlas_comparison/pretraining/predictivity_seeds/a2_eq7_fit.png) ·
[CSV](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq15_atlas_comparison/pretraining/predictivity_seeds/a2_eq7_fit.csv) ·
`a2_eq7_fits.csv`, `a2_eq7_bootstrap.csv`, `a2_eq7_cell_bootstrap.csv`, `a2_eq7_size_jackknife.csv`, `a2_eq7_profile.csv`, `a2_eq7_eval.csv`, `a2_iso_loss.csv`,
`a2_eq7_per_language.csv`, `a2_reduced_form.csv`, `a2_reduced_form_eval.csv`, `a2_design_collinearity.csv`, `a2_repetition.csv`

Population: pool `predictivity_seeds`, deep, seed 1904, L ≥ 2, every build (A, AT3, B, ZH, ES), sizes 90M–1.7B in
(i), plus the deep 3B A-L8–L50 and B-L8/L15 cells in (ii); no gate (BPB). The rows are the trained non-English
(language, cell) pairs, and D is the language's own training tokens (share × budget).

- **Preferred model.** Each language gets its own E, A and B, with a shared A:B ratio and shared exponents:
  BPB = s_lang·(e_lang + K^φ/N^α + B·K^ψ/D^β), fitted by least squares on log BPB.
- **Sensitivity column.** ATLAS's printed form has one E per language and a shared A and B. Language BPB levels differ
  2–3×, and a shared A and B cannot scale the N and D terms per language.
- **Baseline and intervals.** The baseline is the Chinchilla form (φ = ψ = 0) of the same form. Intervals come from a
  bootstrap over languages; the verdicts read the wide interval, the widest of that, a jackknife over the six sizes and
  a cell-cluster bootstrap (Methodology).

<!-- BEGIN auto:atlas-a2 (atlas.py --pool predictivity_seeds) -->
**Eq. 7, deep: (i) 90M-1.7B with language scale (preferred), (ii) with 3B, (i) without the L2 cells over one epoch, and (i) in ATLAS's printed form with shared A, B** (`a2_eq7_fit.csv`; bootstrap over languages, and for (i) the wide interval: the widest of that, a jackknife over the six sizes (`a2_eq7_size_jackknife.csv`) and a cell-cluster bootstrap (200 draws, `a2_eq7_cell_bootstrap.csv`); the (ii) − (i) column's second interval is the wide one; the scale form pins logA = 0):

| param | i | i, wide | ii | i (L2 <= 1 epoch) | i (shared A, B) | (ii) − (i) | wide | p (larger of languages, cells) | (L2 ≤ 1 ep.) − (i) | p |
|---|---|---|---|---|---|---|---|---|---|---|
| logA | 0 (pinned) | 0 (pinned) | 0 (pinned) | 0 (pinned) | -2.035 [-2.490, -1.758] |  |  |  |  |  |
| phi | 0.044 [0.025, 0.065] | 0.044 [-0.002, 0.124] | 0.046 [0.028, 0.069] | 0.044 [0.025, 0.066] | 0.116 [0.057, 0.203] | 0.002 [-0.001, 0.006] | [-0.013, 0.030] | 0.640 | -0.000 [-0.002, 0.001] | 0.552 |
| alpha | 0.151 [0.141, 0.163] | 0.151 [0.112, 0.190] | 0.151 [0.142, 0.165] | 0.151 [0.141, 0.163] | 0.267 [0.245, 0.294] | 0.000 [-0.001, 0.003] | [-0.014, 0.014] | 0.830 | 0.000 [-0.000, 0.000] | 0.956 |
| logB | -0.009 [-0.224, 0.212] | -0.009 [-0.507, 0.682] | -0.079 [-0.317, 0.166] | -0.012 [-0.241, 0.222] | -1.352 [-1.622, -1.044] | -0.070 [-0.121, -0.011] | [-0.558, 0.418] | 0.230 | -0.003 [-0.017, 0.017] | 0.624 |
| psi | -0.059 [-0.094, -0.028] | -0.059 [-0.144, 0.020] | -0.067 [-0.106, -0.034] | -0.058 [-0.093, -0.028] | -0.100 [-0.166, -0.036] | -0.009 [-0.016, -0.003] | [-0.048, 0.011] | 0.380 | 0.000 [-0.001, 0.002] | 0.534 |
| beta | 0.151 [0.142, 0.163] | 0.151 [0.125, 0.176] | 0.155 [0.146, 0.170] | 0.151 [0.142, 0.163] | 0.128 [0.109, 0.163] | 0.005 [0.003, 0.008] | [-0.015, 0.025] | 0.080 | 0.000 [-0.000, 0.000] | 0.752 |
| phi/alpha | 0.292 [0.169, 0.435] | 0.292 [-0.013, 0.703] | 0.307 [0.179, 0.450] | 0.290 [0.163, 0.435] | 0.436 [0.216, 0.715] | 0.015 [-0.004, 0.038] | [-0.071, 0.202] | 0.660 | -0.002 [-0.009, 0.009] | 0.530 |
| psi/beta | -0.389 [-0.623, -0.184] | -0.389 [-1.098, 0.127] | -0.434 [-0.672, -0.214] | -0.386 [-0.624, -0.177] | -0.781 [-1.162, -0.290] | -0.046 [-0.084, -0.011] | [-0.312, 0.086] | 0.500 | 0.003 [-0.011, 0.013] | 0.540 |

**Which form fits** (deep, in sample, log BPB; mean residual by size in % — positive = the fit under-predicts):

| version | form | params | RMSE % | AIC | BIC | Chinchilla AIC | E at 0 | starts at min | resid 90M | resid 175M | resid 350M | resid 600M | resid 1B | resid 1.7B | resid 3B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i | language scale | 103 | 1.56 | -11981 | -11436 | -11931 | 7 / 49 | 1.00 | -1.33 | -0.26 | +2.54 | +0.86 | -0.62 | -1.18 |  |
| ii | language scale | 103 | 1.55 | -12990 | -12437 | -12920 | 6 / 49 | 1.00 | -1.45 | -0.30 | +2.58 | +0.96 | -0.48 | -0.99 | -0.64 |
| i (L2 <= 1 epoch) | language scale | 103 | 1.56 | -11934 | -11390 | -11890 | 7 / 49 | 1.00 | -1.33 | -0.26 | +2.54 | +0.86 | -0.63 | -1.19 |  |
| i (shared A, B) | shared A, B | 55 | 4.55 | -8939 | -8648 | -8905 | 3 / 49 | 1.00 | -0.06 | +0.90 | +3.18 | +0.78 | -1.51 | -3.30 |  |

- Identifiability (preferred form): corr(φ̂, ψ̂) over the bootstrap draws = -0.98; within a language log N and log D correlate at r = 0.87; 11.6 % of the ψ draws lie above ATLAS's −0.04; one alternative (grid) start improved 0 % of 100 checked draws over the warm start. Jackknife over sizes, (i): phi 0.041 to 0.049, alpha 0.148 to 0.167, psi -0.068 to -0.048, beta 0.143 to 0.157 across the six leave-one-size-out fits. Profile (LR < 3.84 set; 0.025 grid, 0.005 near the estimate; `a2_eq7_profile.csv`): phi 0.029 to 0.059 (bounded inside the grid: yes); psi -0.084 to -0.039 (bounded inside the grid: yes).

**Iso-loss multipliers from K to rK languages** (`a2_iso_loss.csv`, (i), preferred form; ATLAS from φ/α and ψ/β implied by its r = 4 rule; the total-data and compute rows apply ATLAS's even-sampling rule D_tot = K·D_t to our exponents, not our mixture's budget):

| r | quantity | ours [languages] | ours, wide | ATLAS |
|---|---|---|---|---|
| 2 | model size N'/N | 1.22 [1.12, 1.35] | [0.99, 1.63] | 1.18 |
| 2 | per-language data D_t'/D_t | 0.76 [0.65, 0.88] | [0.47, 1.09] | 0.83 |
| 2 | total data D_tot'/D_tot | 1.53 [1.30, 1.76] | [0.93, 2.18] | 1.66 |
| 2 | compute C'/C | 1.87 [1.76, 1.97] | [1.56, 2.20] | 1.96 |
| 4 | model size N'/N | 1.50 [1.26, 1.83] | [0.98, 2.65] | 1.40 |
| 4 | per-language data D_t'/D_t | 0.58 [0.42, 0.78] | [0.22, 1.19] | 0.69 |
| 4 | total data D_tot'/D_tot | 2.33 [1.69, 3.10] | [0.87, 4.77] | 2.74 |
| 4 | compute C'/C | 3.50 [3.08, 3.90] | [2.42, 4.84] | 3.84 |

**Held-out evaluation** (`a2_eq7_eval.csv`, `a2_reduced_form_eval.csv`; deep; RMSE of log BPB in %; differences with a test-sample bootstrap over languages, both fits held fixed):

| evaluation | Eq. 7 | Chinchilla | Eq. 7 − Chinchilla | R² Eq. 7 | training-fit φ, ψ | Eq. 7 shared A, B | shared − its Chinchilla | reduced form | reduced, K − no K | R² reduced | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R2 in-sample | 1.56 | 1.59 | -0.03 [-0.05, -0.01] | 0.9974 | 0.044, -0.059 | 4.55 | -0.06 [-0.10, -0.02] | 2.05 | -0.008 [-0.019, 0.003] | 0.9956 | 1464 |
| R2(N): hold out 1.7B | 2.65 | 2.70 | -0.05 [-0.11, -0.00] | 0.9910 | 0.043, -0.048 | 8.03 | -0.08 [-0.13, -0.04] | 3.43 | -0.008 [-0.018, 0.000] | 0.9849 | 244 |
| R2(M): fit A, predict AT3+B+ZH+ES | 6.68 | 2.68 | 4.00 [3.32, 4.74] | 0.9543 | -0.952, -0.013 | 5.90 | 0.40 [0.22, 0.60] | 2.11 | -0.019 [-0.102, 0.063] | 0.9954 | 864 |
| 3B from the 90M-1.7B fit | 1.71 | 1.87 | -0.16 [-0.23, -0.10] | 0.9963 | 0.044, -0.059 | 7.62 | -0.11 [-0.19, -0.03] | 3.47 | 0.021 [0.001, 0.043] | 0.9848 | 120 |

**Reduced form** log BPB = c_lang + κ log K − a log N − b log D (deep, (i); `a2_reduced_form.csv`; language bootstrap, then size jackknife, then cell bootstrap): kappa (log K) -0.0038 [-0.0064, -0.0011], jackknife [-0.0061, -0.0015], cells [-0.0109, 0.0040]; a (log N) 0.0705 [0.0669, 0.0743], jackknife [0.0465, 0.0945], cells [0.0595, 0.0804]; b (log D) 0.0569 [0.0539, 0.0607], jackknife [0.0529, 0.0609], cells [0.0473, 0.0656]; a - b 0.0136 [0.0074, 0.0187], jackknife [-0.0140, 0.0412], cells [-0.0056, 0.0326]. (ii), with 3B: kappa (log K) -0.0031, wide [-0.0097, 0.0042]; a (log N) 0.0733, wide [0.0582, 0.0883]; b (log D) 0.0544, wide [0.0447, 0.0626]; a - b 0.0188, wide [0.0025, 0.0375].
- φ along the β ridge (deep, (i), β pinned, the rest refitted; `a2_eq7_profile.csv`): β 0.08 → φ 0.103 (LR 479.6); β 0.12 → φ 0.066 (LR 49.2); β 0.14 → φ 0.049 (LR 4.8); β 0.16 → φ 0.041 (LR 3.1); β 0.20 → φ 0.034 (LR 66.1); the free fit has β 0.151.
- Repetition: 5 deep L2 cells exceed one epoch (1.7B-L2-ES 3.50, 1.7B-L2-ZH 1.61, 1.7B-L2 1.15, 1B-L2-ES 1.98, 600M-L2-ES 1.24); the `i (L2 <= 1 epoch)` column drops them.
- Per-language Eq. 7 (23 languages trained at three or more L, 100 draws each over cells): φ median 0.013 (IQR -0.022 to 0.032), bootstrap interval excludes 0 in 1; ψ median -0.015, interval excludes 0 in 2. Profile-LR test of 0 per language (approximate), Holm over 23: φ nominal p < 0.05 in 0, after Holm 0 (0 positive); ψ nominal 0, after Holm 0 (0 negative). E at 0 in 23 of 23; an exponent on a bound in 0 point fits; 0 point fits not converged.
- ATLAS's pair jointly (deep, (i)): bootstrap Mahalanobis² of (φ, ψ) = (0.11, −0.04) from our estimate, with the cell-bootstrap covariance (the widest; the one the synthesis reads) 58.2 (corr(φ̂, ψ̂) -0.94), with the language-bootstrap covariance 1561; of (φ/α, ψ/β) = (0.243, -0.273) 0.3 (cells), 5.0 (languages); profile LR with φ and ψ both pinned at ATLAS's values 339.5 (refitted β 0.101; residuals correlate within a language, so it overstates the distance); 95 % cut for two parameters 5.99.
- Convergence (least_squares success at the best start): point fits i yes, ii yes, i (L2 <= 1 epoch) yes, i (shared A, B) yes; deep draws not converged i 0.0 %, ii 0.0 %, i (L2 <= 1 epoch) 0.0 %, i (shared A, B) 0.0 %; draws with a failed start (exact trust-region SVD error, skipped) i 0, ii 0, i (L2 <= 1 epoch) 0, i (shared A, B) 0.
<!-- END auto:atlas-a2 -->

Key findings
- **ATLAS's printed form misfits our data.** With shared A and B its in-sample RMSE is about three times the
  language-scale form's, for 48 fewer parameters (AIC strongly prefers the scale form). Its residuals run from about +3 %
  at 350M to −3 % at 1.7B, the size curvature the shared terms cannot scale per language. Its φ ≈ 0.11 matched ATLAS,
  but as a parameter of a misfitting form.
- **Neither sign is established on the wide interval.** φ is 0.044 and ψ −0.059 in the preferred form. The language
  bootstrap and the size jackknife put φ above 0 and ψ below 0, but the cell bootstrap, which resamples whole cells and
  so carries the within-cell correlation of the languages, is far wider: φ [−0.002, 0.124], ψ [−0.144, 0.020]. Each
  wide interval holds both 0 and ATLAS's value, so φ is inconclusive and ψ's sign is inconclusive (synthesis). ATLAS's
  printed form gives φ 0.116, wide [0.029, 0.213], which excludes 0 and holds 0.11, and ψ −0.100, wide [−0.177, 0.019];
  that form misfits (above), so it is a caveat, not a second verdict.
- **φ trades off against β along a ridge.** With β pinned, φ runs from 0.103 at β 0.08 to 0.034 at β 0.20; β 0.14
  (φ 0.049, LR 4.8) lies just outside the LR set and β 0.16 (LR 3.1) inside it (block). The magnitude of φ is therefore
  not pinned down independently of β.
- **ATLAS's pair (0.11, −0.04) is rejected jointly; that is the robust statement.** φ̂ and ψ̂ correlate at −0.94 over
  the cell draws (−0.98 over language draws), so ψ holds −0.04 only where φ is far below 0.11. With the cell-bootstrap
  covariance, the widest, ATLAS's pair sits at a Mahalanobis² of 58 against a cut of 5.99 (block). The language
  bootstrap (1561) and the profile LR with both pinned (340) give larger numbers, but they ignore the within-language
  correlation and overstate the distance.
- **The cell bootstrap is the binding interval.** It is the widest for φ, ψ, φ/α and ψ/β; the size jackknife (t
  quantile, five degrees of freedom) binds for α, β and the reduced form's a and a − b. The jackknife interval is about three and a half times
  (3.5×) as wide as the language bootstrap's for α and six and a half times (6.5×) for the reduced form's a, because of the
  shared rung residuals. The profile LR sets are narrow for the same reason the language bootstrap is: residuals
  correlate within a language and within a cell.
- **A size pattern remains in every form.** Even the scale form leaves a mean of about +2.5 % at 350M, −1.3 % at 90M
  and −1.2 % at 1.7B. The shared form has the same 350M excess, so it reads as a rung effect (350M sits above the fitted
  surface), not as a missing K term. It is also why a bootstrap over languages alone is too narrow for the exponents.
- **The net K effect at fixed N and D is not distinguishable from 0.** The reduced form folds both K terms into one κ:
  −0.0038, with language and jackknife intervals below 0 but a cell-bootstrap (wide) interval of [−0.0109, 0.0040]
  (p 0.33). So there is no measurable net curse or benefit from K at fixed own data; A1's English bound is the same
  kind of statement.
- **The iso-loss multipliers cannot tell ATLAS's values from no change.** From K to 4K our model needs ×1.50 model growth
  and ×0.58 per-language data, but the wide intervals, [0.98, 2.65] and [0.22, 1.19], hold both ATLAS's ×1.40 and ×0.69
  and 1 (no change); at r = 2 the same holds ([0.99, 1.63], [0.47, 1.09]). ATLAS's pair of ratios (φ/α, ψ/β) lies
  inside our joint uncertainty (Mahalanobis² 0.3 with the cell covariance, 5.0 with the language one, cut 5.99), but
  on intervals this wide that is uninformative, not a confirmation. The total-data and compute rows apply ATLAS's
  even-sampling rule to our exponents, so they do not describe our mixture, whose English half is fixed.
- **K buys no consistent held-out skill.** Eq. 7 beats its own Chinchilla baseline on held-out 1.7B and 3B by under
  0.2 percentage points. Fitted on scheme A alone it predicts the other builds far *worse*. The likely reason is that on
  A alone K and D move together: that training fit drives φ to −0.95, near its bound of −1 (block). That direction is
  unidentified, so φ and ψ are not pinned down. In the reduced form K changes held-out 1.7B, 3B and the other builds by under 0.03 pp; the 1.7B and
  other-build intervals reach 0, and on 3B K makes the prediction slightly worse (+0.02 pp, interval just above 0). ATLAS's R² gain is about its full law, so none of this tests it.
- **The scale form beats the log-linear reduced form** in sample and on 3B (where it halves the error), so its
  curvature is real; the reduced form is a summary of the net effect, not the better model.
- **Repetition does not drive the Eq. 7 fit.** Dropping the five deep L2 cells over one epoch (ES at 600M–1.7B, ZH and
  Russian at 1.7B) moves no Eq. 7 parameter (paired p ≥ 0.5). In the reduced form it moves κ by +0.0009 (about a
  quarter of κ) and a, b and a − b by under 0.0013; the cell bootstrap puts each shift away from 0 (p ≈ 0.01), the
  language bootstrap (p 0.10) and the size jackknife do not (`a2_reduced_form.csv`).
- **Model size beating data at the margin is not shown on 90M–1.7B.** In the reduced form a − b is 0.0136 and the
  language bootstrap excludes 0, but the size jackknife [−0.0140, 0.0412] and the cell bootstrap [−0.0056, 0.0326] do
  not, so the verdict is inconclusive. It would also not be ATLAS's quantity: ours compares loss elasticities in N and
  in the language's own D, ATLAS's the penalty's derivatives in N and total D.
- **Per language, the fit is weakly identified.** With one E, A and B and four exponents on 24–66 cells, nearly every
  per-language φ and ψ interval includes 0 (one exclusion for φ and two for ψ, near the 1.2 expected by chance), no profile-LR test of
  φ = 0 or ψ = 0 reaches a nominal p < 0.05, none survives Holm, and E falls to 0 everywhere (block). Only the pooled
  fit is informative.
- **What (i) can claim.** On non-English BPB, ATLAS's (φ, ψ) pair is rejected jointly. One at a time, neither φ > 0
  nor ψ < 0 is established on the wide interval (both hold on the language bootstrap and the size jackknife, not on the
  cell bootstrap), the net effect of K at fixed own data is not distinguishable from 0, and the K terms buy no
  consistent predictive skill. The size exponents are uncertain to about ±0.04 once the rung residuals count.
- **What (ii) can claim, and what changes.** No Eq. 7 (ii) − (i) shift survives Holm (smallest Holm p 0.56, β), and
  every wide interval of a shift spans 0 (3B table). In the reduced form a rises by 0.003, b falls by 0.003 and a − b
  rises by 0.005, all three Holm-significant on the language and cell bootstraps, but none on its wide interval (the
  size jackknife). The (ii) a − b of 0.019 has a wide interval [0.0025, 0.0375] that excludes 0, so with 3B "model size
  beats data" would read consistent; the (ii) κ's wide interval still spans 0. That rests on one realised rung and on
  our own-D elasticity, so (i) stays the verdict of record; no verdict changes. The same holds for the Eq. 7 levels: with
  3B the wide intervals of φ, [0.013, 0.116], and ψ, [−0.140, −0.0004], exclude 0 (population table; the synthesis
  caveat reads ψ's (ii) sign as consistent), ψ's by 0.0004, so (ii) would read φ > 0 and ψ < 0, on one realised rung.

Follow-ups
- A per-build E (or an E per language × scheme) to test whether the R²(M) failure is a list effect rather than a K effect.
- Fit Eq. 7 with K counting only FineWeb-2 languages (L − 1), since English's fixed half is not part of ATLAS's even sampling.
- Check whether the 350M excess is a rung property (its batch or schedule) by fitting with a 350M offset.

Next: [A3](#a3--does-multilingual-training-lower-the-scaling-exponent) drops the shared exponent and asks whether each
language's own exponent falls with multilinguality.

## A3 — Does multilingual training lower the scaling exponent?

A2 fits one shared α, β. A3 asks the per-series question ATLAS asks in Fig. 1: does a language's exponent fall when the
mixture is more multilingual?

Here D ∝ N within a series, so the exponent is joint in N and D. It has the same no-offset log-log form as
[rq06](../rq06_language_transfer/README.md)'s BPB exponent, but it is not the same estimate.

rq06 fits the proxy rungs only (no 1.7B) and pools over languages, untrained ones included (its L1 0.090 to L50 0.117).
Here each (language, L, build) series is fitted on 90M–1.7B and trained languages only, so the two are not compared.

The offset form E + A·N^−γ reduces to it, since E = 0 in every deep, shallow and swiglu series; only ten muon series
keep E > 0 (block below).

![A3](pretraining/predictivity_seeds/a3_exponents_summary.png)

[PNG](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq15_atlas_comparison/pretraining/predictivity_seeds/a3_exponents_summary.png) ·
[CSV](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq15_atlas_comparison/pretraining/predictivity_seeds/a3_exponents_summary.csv) ·
`a3_exponents.csv`, `a3_english_exponent_vs_L1.csv`, `a3_non_english_exponent_vs_L8.csv`,
`a3_non_english_exponent_vs_L8_per_language.csv`, `a3_exponents_3b_diff.csv`

Population: pool `predictivity_seeds`, deep, seed 1904; no gate (BPB). Trained languages per (language, L, data build),
90M–1.7B, plus 3B for A-L8–L50 and B-L8/L15 in version (ii).

<!-- BEGIN auto:atlas-a3 (atlas.py --pool predictivity_seeds) -->
- Offset fits E + A·N^−γ: E at its lower bound 0 in 689 of 699 series (every language × L × build × ladder, versions (i) and (ii); 258 are deep (i)); by ladder deep 384 of 384, muon 43 of 53, shallow 209 of 209, swiglu 53 of 53; γ on its bound in 0. So every exponent below is the local log-log slope.
- English, scheme A (i): L1 0.0805, L2 0.0833, L8 0.0844, L15 0.0847, L30 0.0848, L50 0.0850.
- English exponent at L minus L1 (paired bootstrap over six sizes, approximate; seed-noise SD of a difference 0.0012): L2 +0.0029 [+0.0003, +0.0056]; L8 +0.0040 [+0.0011, +0.0079]; L15 +0.0043 [-0.0002, +0.0088]; L30 +0.0043 [+0.0015, +0.0060]; L50 +0.0045 [-0.0003, +0.0081]; mean L>=2 +0.0040 [+0.0006, +0.0072]; jackknife over sizes for the mean: [+0.0003, +0.0077].
- Median non-English exponent, scheme A (i): L8 0.112 [0.107, 0.113], L15 0.113 [0.111, 0.117], L30 0.126 [0.119, 0.137], L50 0.136 [0.127, 0.142].
- Same L8 languages, exponent at L minus L8 (median; bootstrap over languages plus the two runs' seed noise in every draw, descriptive at n = 7; the seed-noise SD of the median is the yardstick, since every difference comes from the same two runs per size): L15 +0.0002 [-0.0037, +0.0043] (n = 7, 5 of one sign, p 0.892, 0.1 seed SDs of the median 0.0020); L30 +0.0031 [-0.0012, +0.0069] (n = 7, 7 of one sign, p 0.188, 1.5 seed SDs of the median 0.0021); L50 +0.0028 [-0.0016, +0.0068] (n = 7, 7 of one sign, p 0.246, 1.4 seed SDs of the median 0.0020). Per language, Holm over 21 tests: 0 significant (0 steeper, 0 shallower).
- (ii) − (i), English (paired bootstrap: the 90M-1.7B sizes resampled, the 3B point always kept with a seed-noise draw): A-L8 +0.0004 [-0.0061, +0.0103]; A-L15 +0.0005 [-0.0071, +0.0094]; A-L30 +0.0008 [-0.0049, +0.0089]; A-L50 +0.0009 [-0.0053, +0.0106]; B-L8 +0.0004 [-0.0064, +0.0100]; B-L15 +0.0004 [-0.0056, +0.0077]. Median non-English (bootstrap over languages plus the 3B run's seed noise; the interval is descriptive below ten languages): A-L8 -0.0006 [-0.0020, +0.0008] (n = 7, descriptive, p 0.414); A-L15 -0.0009 [-0.0022, +0.0005] (n = 14, 95 %, p 0.226); A-L30 +0.0005 [-0.0007, +0.0019] (n = 29, 95 %, p 0.384); A-L50 +0.0001 [-0.0011, +0.0016] (n = 49, 95 %, p 0.758); B-L8 -0.0005 [-0.0020, +0.0007] (n = 7, descriptive, p 0.324); B-L15 +0.0002 [-0.0014, +0.0023] (n = 14, 95 %, p 0.770).
- 3B extrapolation of the (i) log-log fits (`a3_exponents_3b_extrapolation.csv`; positive = over-predicts BPB): English A-L8 +0.24 %, A-L15 +0.30 %, A-L30 +0.41 %, A-L50 +0.47 %, B-L8 +0.22 %, B-L15 +0.21 %; non-English, median (range) per series: A-L8 -0.31 % (-0.73 to +0.04), A-L15 -0.46 % (-0.88 to +0.61), A-L30 +0.27 % (-0.68 to +1.56), A-L50 +0.05 % (-0.78 to +5.06), B-L8 -0.26 % (-0.68 to -0.05), B-L15 +0.11 % (-0.61 to +2.97).
<!-- END auto:atlas-a3 -->

Key findings
- **English pays ATLAS's level tax; its exponent claim is not testable here.** The level tax is present: L1 → L2 costs
  English about 4 % BPB ([A1](#a1--is-there-a-curse-on-english-at-fixed-english-data)). ATLAS's 0.41 → 0.16 are
  reducible-loss exponents from offset fits (E = 0.67 for the monolingual run), ours local total-loss slopes (E = 0),
  and the sign of a total-slope contrast does not follow from a reducible-exponent one. The synthesis therefore marks
  the English exponent row "not the same comparison".
- **Descriptively, our English local slope rises slightly from L1 to L ≥ 2**, by about three seed-noise SDs of a
  difference, and the jackknife over sizes agrees: our English gap shrinks with size. Six sizes make this approximate,
  and L1 has twice the English tokens per parameter.
- **Non-English languages scale faster than English, and the median exponent is higher at high L** (0.112 at L8 to
  0.136 at L50, scheme A). Most of that is composition, since low-resource languages enter at high L. Within language,
  the deep population's slope per doubling of L is 0.0014 [−0.0002, 0.0028], an interval that reaches 0;
  every pooled robustness population (deep with shallow, swiglu or muon cells) puts it at 0.0014–0.0017 with an
  interval above 0 (population table), so a small within-language rise is borderline: present in the larger
  populations, not resolved on deep alone.
- **Paired on the same seven L8 languages, the exponent does not rise beyond seed noise.** At L30 and L50 all seven
  differences have the same sign (+), but the median rise, +0.0031 and +0.0028, is about 1.5 seed-noise SDs of the
  median, and its interval includes 0 (p 0.19 and 0.25). The seven differences come from the same two runs per size,
  so they are not independent and a sign or Wilcoxon test over them would overstate the evidence. At L15 the median is
  +0.0002. No single language's rise survives Holm. So this is a consistent direction, not a shown rise.
- These languages lose token share as L grows, so a steeper slope at a smaller share would read as a data effect. It
  is not ATLAS's tax.
- **What (i) can claim.** Multilingual training costs English a level (L1 → L2), and its local total-loss slope does
  not fall (it rises slightly), which says nothing about ATLAS's reducible-loss exponent. A within-language rise of
  the non-English exponent with L is not shown on deep (the seven L8 languages, and the deep population slope, reach
  0); the pooled populations put a small one (about 0.0015 per doubling of L) above 0. We have no monolingual non-English runs, so ATLAS's main contrast
  (monolingual against Unimax) cannot be tested for non-English languages.
- **What (ii) can claim, and what changes.** 3B moves the English slopes by under 0.001, none significant. The median
  non-English shifts are under 0.001 and go both ways; with the 3B run's seed noise in every draw none reaches a
  nominal p < 0.05. The population slopes per doubling of L (paired draw, 3B seed noise through each extended slope's
  leverage) move by under 0.0002 for English and non-English alike, p ≥ 0.2 (3B table). The ordering and the verdict do
  not change.
- **The 90M–1.7B log-log lines extrapolate to 3B within about half a percent.** English is over-predicted by 0.2–0.5 %,
  and the median non-English series misses by under 0.5 % either way. Single languages miss by up to 5 % (the 3B
  extrapolation line in the block), so the median is the claim, not each language.

Follow-ups
- Monolingual non-English runs at two sizes would give ATLAS's actual contrast. This ladder cannot.

Next: [A4](#a4--does-transfer-follow-script-and-family) turns from the trained languages to the untrained ones.

## A4 — Does transfer follow script and family?

A1–A3 read the trained languages. A4 reads the languages a cell does *not* train: does their BPB fall more when the
cell's FineWeb-2 half holds more data in their script or family?

![A4](pretraining/predictivity_seeds/a4_transfer_fit.png)

[PNG](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq15_atlas_comparison/pretraining/predictivity_seeds/a4_transfer_fit.png) ·
[CSV](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq15_atlas_comparison/pretraining/predictivity_seeds/a4_transfer_fit.csv) ·
`a4_transfer.csv`, `a4_per_target_tests.csv`

Population: **rule 2 exception**: untrained languages, the transfer question, as in [rq06](../rq06_language_transfer/README.md)
(declared in `check_rules.EXEMPT[2]` for `a4_transfer.csv`). Pool `predictivity_seeds`, deep, seed 1904; no gate (BPB).
There are three contrasts, each a pair of cells of one size:
- **vs L1**: scheme A at L ≥ 2 against the English-only cell (90M–1.7B only, since there is no 3B L1 cell);
- **B vs A**: same L ∈ {8, 15, 30} and size, where only the list changes;
- **vs L8**: A-L15/L30/L50 against A-L8.

The last two include 3B in version (ii). A target counts when its language (iso2) is trained in neither cell, so dialects
of a trained language are left out.

y = 100·Δ log BPB, and x = the change of the share of the FineWeb-2 half in the target's script (the ISO 15924 suffix),
top-level family, or genus (`languages.json`'s second family level; targets without one leave the genus specs).

The models have one intercept per cell pair plus Latin-script and Indo-European target controls, fitted by OLS and by
Huber.

Intervals come from a cluster bootstrap over target languages (iso2) and a leave-one-script-out jackknife (its interval
and degrees of freedom over the scripts in which the term's share varies); the verdicts read both and the range of the
leave-one-script-out estimates (Methodology).

<!-- BEGIN auto:atlas-a4 (atlas.py --pool predictivity_seeds) -->
Rows per contrast (`a4_transfer.csv`): L vs L1 (A) 2310 (93 target languages in 98 FineWeb-2 subsets, 30 pairs, 0 at 3B), B vs A 1512 (84 target languages in 89 FineWeb-2 subsets, 20 pairs, 162 at 3B), L vs L8 (A) 1365 (80 target languages in 82 FineWeb-2 subsets, 21 pairs, 195 at 3B). y ranges from -112.5 (div_Thaa, 1B A-L15 vs A-L8; BPB ×0.32) to +128.4 (bod_Tibt, 90M A-L2 vs A-L1; BPB ×3.61). Against L1 the script share varies only in Arab (5), Beng (1), Cyrl (11), Deva (2), Latn (46) (target languages per script).

| contrast | version | spec | estimator | term | % per unit share [95 %, languages] | p | script jackknife [95 %] | p (script jk) | leave one script out | target languages |
|---|---|---|---|---|---|---|---|---|---|---|
| L vs L1 (A) | i | script | OLS | script | -19.7 [-26.3, -13.2] | < 0.001 | [-52.4, +13.1] | 0.170 | -26.6 to -8.3 (Cyrl out: -8.3) | 93 |
| L vs L1 (A) | i | script | Huber | script | -16.5 [-22.6, -10.9] | < 0.001 | [-53.9, +20.8] | 0.287 | -25.6 to -4.6 (Cyrl out: -4.6) | 93 |
| L vs L1 (A) | i | family | OLS | family | +6.3 [-3.4, +15.0] | 0.228 | [-1.0, +13.5] | 0.086 | +3.3 to +7.1 (Tibt out: +3.3) | 93 |
| L vs L1 (A) | i | genus | OLS | genus | -18.9 [-29.8, -10.2] | < 0.001 | [-52.8, +15.0] | 0.242 | -31.3 to -8.9 (Latn out: -31.3) | 67 |
| L vs L1 (A) | i | script+genus | OLS | script | -13.1 [-20.9, -5.1] | < 0.001 | [-29.6, +3.3] | 0.091 | -13.9 to -6.0 (Cyrl out: -6.0) | 67 |
| L vs L1 (A) | i | script+genus | OLS | genus | -13.4 [-21.8, -8.0] | < 0.001 | [-29.0, +2.3] | 0.086 | -19.4 to -9.2 (Latn out: -19.4) | 67 |
| L vs L1 (A) | i | script+genus | Huber | script | -9.5 [-16.5, -2.5] | 0.004 | [-30.6, +11.7] | 0.281 | -14.3 to -2.6 (Cyrl out: -2.6) | 67 |
| L vs L1 (A) | i | script+genus | Huber | genus | -11.1 [-23.1, -7.3] | < 0.001 | [-25.3, +3.0] | 0.110 | -17.3 to -8.5 (Latn out: -17.3) | 67 |
| L vs L1 (A) | i | script x size | OLS | script | -19.7 [-26.3, -13.2] | < 0.001 | [-52.4, +13.1] | 0.170 | -26.6 to -8.3 (Cyrl out: -8.3) | 93 |
| L vs L1 (A) | i | script x size | OLS | script_x_logN | -3.5 [-8.7, +2.2] | 0.212 | [-12.2, +5.2] | 0.329 | -5.6 to -0.7 (Cyrl out: -0.7) | 93 |
| B vs A | i | script | OLS | script | -8.2 [-17.3, +2.4] | 0.120 | [-46.2, +29.8] | 0.582 | -10.0 to +8.4 (Latn out: +8.4) | 84 |
| B vs A | ii | script | OLS | script | -8.6 [-17.5, +1.7] | 0.104 | [-44.2, +27.0] | 0.539 | -10.5 to +6.9 (Latn out: +6.9) | 84 |
| B vs A | ii-i | script | OLS | script | -0.4 [-1.1, +0.2] | 0.160 | [-2.9, +2.0] | 0.655 | -1.5 to -0.4 (Latn out: -1.5) |  |
| B vs A | i | script | Huber | script | -4.8 [-7.8, -2.6] | < 0.001 | [-13.2, +3.5] | 0.185 | -5.2 to -1.2 (Latn out: -1.2) | 84 |
| B vs A | ii | script | Huber | script | -5.3 [-8.3, -3.0] | < 0.001 | [-13.3, +2.7] | 0.140 | -5.7 to -1.8 (Latn out: -1.8) | 84 |
| B vs A | ii-i | script | Huber | script | -0.5 [-0.9, -0.2] | 0.004 | [-0.9, -0.1] | 0.023 | -0.6 to -0.5 (Latn out: -0.6) |  |
| B vs A | i | family | OLS | family | +17.2 [-5.4, +43.6] | 0.152 | [+1.4, +33.0] | 0.035 | +13.6 to +21.1 (Latn out: +21.1) | 84 |
| B vs A | ii | family | OLS | family | +14.7 [-7.3, +40.6] | 0.218 | [-1.4, +30.9] | 0.072 | +11.6 to +18.8 (Mymr out: +18.8) | 84 |
| B vs A | ii-i | family | OLS | family | -2.5 [-4.5, -0.7] | 0.004 | [-4.3, -0.7] | 0.011 | -2.9 to -1.9 (Thaa out: -1.9) |  |
| B vs A | i | genus | OLS | genus | -32.9 [-49.9, -10.0] | 0.004 | [-90.1, +24.2] | 0.225 | -34.6 to -5.1 (Latn out: -5.1) | 61 |
| B vs A | ii | genus | OLS | genus | -33.7 [-50.0, -9.9] | 0.004 | [-90.6, +23.1] | 0.212 | -35.4 to -6.0 (Latn out: -6.0) | 61 |
| B vs A | ii-i | genus | OLS | genus | -0.8 [-1.8, +1.3] | 0.264 | [-1.2, -0.4] | < 0.001 | -1.0 to -0.7 (Latn out: -1.0) |  |
| B vs A | i | script+genus | OLS | script | -2.2 [-13.2, +11.5] | 0.698 | [-43.1, +38.7] | 0.889 | -3.8 to +15.9 (Latn out: +15.9) | 61 |
| B vs A | ii | script+genus | OLS | script | -2.8 [-13.7, +10.5] | 0.610 | [-46.8, +41.1] | 0.867 | -4.5 to +16.5 (Latn out: +16.5) | 61 |
| B vs A | ii-i | script+genus | OLS | script | -0.6 [-1.4, -0.1] | 0.016 | [-3.9, +2.6] | 0.610 | -1.1 to +0.6 (Latn out: +0.6) |  |
| B vs A | i | script+genus | OLS | genus | -32.6 [-50.0, -8.6] | 0.004 | [-50.6, -14.5] | 0.003 | -34.5 to -24.1 (Latn out: -24.1) | 61 |
| B vs A | ii | script+genus | OLS | genus | -33.3 [-50.1, -9.1] | 0.004 | [-49.2, -17.3] | 0.001 | -35.2 to -25.9 (Latn out: -25.9) | 61 |
| B vs A | ii-i | script+genus | OLS | genus | -0.7 [-1.7, +1.6] | 0.318 | [-2.9, +1.4] | 0.476 | -1.8 to -0.7 (Latn out: -1.8) |  |
| B vs A | i | script+genus | Huber | script | -2.3 [-6.5, +1.0] | 0.136 | [-37.6, +32.9] | 0.862 | -4.3 to +12.7 (Latn out: +12.7) | 61 |
| B vs A | ii | script+genus | Huber | script | -2.8 [-7.1, +0.3] | 0.078 | [-40.2, +34.6] | 0.846 | -4.9 to +13.2 (Latn out: +13.2) | 61 |
| B vs A | ii-i | script+genus | Huber | script | -0.5 [-1.0, -0.0] | 0.046 | [-2.6, +1.7] | 0.590 | -0.6 to +0.5 (Latn out: +0.5) |  |
| B vs A | i | script+genus | Huber | genus | -28.5 [-44.9, -3.4] | 0.020 | [-47.1, -9.8] | 0.007 | -33.2 to -21.2 (Latn out: -21.2) | 61 |
| B vs A | ii | script+genus | Huber | genus | -28.8 [-46.2, -3.7] | 0.022 | [-45.7, -11.9] | 0.004 | -33.2 to -22.4 (Latn out: -22.4) | 61 |
| B vs A | ii-i | script+genus | Huber | genus | -0.3 [-2.4, +0.8] | 0.314 | [-2.3, +1.6] | 0.692 | -1.2 to -0.1 (Latn out: -1.2) |  |
| B vs A | i | script x size | OLS | script | -8.2 [-17.3, +2.4] | 0.120 | [-46.2, +29.8] | 0.582 | -10.0 to +8.4 (Latn out: +8.4) | 84 |
| B vs A | ii | script x size | OLS | script | -8.4 [-17.4, +1.9] | 0.116 | [-46.5, +29.8] | 0.576 | -10.5 to +8.2 (Latn out: +8.2) | 84 |
| B vs A | ii-i | script x size | OLS | script | -0.2 [-0.7, +0.4] | 0.454 | [-1.0, +0.7] | 0.581 | -0.5 to -0.0 (Cyrl out: -0.5) |  |
| B vs A | i | script x size | OLS | script_x_logN | -1.9 [-5.4, +1.5] | 0.232 | [-22.1, +18.4] | 0.812 | -10.3 to +0.4 (Latn out: -10.3) | 84 |
| B vs A | ii | script x size | OLS | script_x_logN | -1.9 [-4.6, +1.2] | 0.180 | [-23.6, +19.8] | 0.823 | -11.1 to +0.1 (Latn out: -11.1) | 84 |
| B vs A | ii-i | script x size | OLS | script_x_logN | -0.0 [-1.6, +2.3] | 0.958 | [-2.3, +2.3] | 0.987 | -0.8 to +0.3 (Latn out: -0.8) |  |
| L vs L8 (A) | i | script | OLS | script | -25.6 [-59.8, +16.7] | 0.184 | [-64.1, +12.9] | 0.139 | -41.6 to -21.3 (Cyrl out: -41.6) | 80 |
| L vs L8 (A) | ii | script | OLS | script | -27.0 [-61.6, +15.0] | 0.160 | [-76.7, +22.7] | 0.206 | -47.5 to -21.7 (Cyrl out: -47.5) | 80 |
| L vs L8 (A) | ii-i | script | OLS | script | -1.4 [-4.7, +2.1] | 0.350 | [-12.6, +9.8] | 0.748 | -5.9 to +0.1 (Cyrl out: -5.9) |  |
| L vs L8 (A) | i | script | Huber | script | -17.1 [-35.1, +2.7] | 0.074 | [-65.3, +31.0] | 0.379 | -33.3 to -7.4 (Cyrl out: -33.3) | 80 |
| L vs L8 (A) | ii | script | Huber | script | -19.7 [-37.8, +0.8] | 0.062 | [-68.4, +29.0] | 0.324 | -35.1 to -9.1 (Cyrl out: -35.1) | 80 |
| L vs L8 (A) | ii-i | script | Huber | script | -2.6 [-4.8, -0.4] | 0.024 | [-6.3, +1.1] | 0.123 | -3.5 to -1.7 (Latn out: -3.5) |  |
| L vs L8 (A) | i | family | OLS | family | +56.0 [-116.3, +149.5] | 0.418 | [-102.6, +214.5] | 0.469 | -4.9 to +93.8 (Tibt out: -4.9) | 80 |
| L vs L8 (A) | ii | family | OLS | family | +52.3 [-110.0, +131.7] | 0.344 | [-70.1, +174.7] | 0.382 | +6.0 to +78.8 (Tibt out: +6.0) | 80 |
| L vs L8 (A) | ii-i | family | OLS | family | -3.6 [-21.1, +14.3] | 0.878 | [-41.8, +34.5] | 0.844 | -15.0 to +10.9 (Tibt out: +10.9) |  |
| L vs L8 (A) | i | genus | OLS | genus | -30.8 [-186.8, +120.9] | 0.750 | [-155.5, +93.9] | 0.594 | -53.4 to +22.2 (Latn out: +22.2) | 56 |
| L vs L8 (A) | ii | genus | OLS | genus | -31.9 [-188.6, +119.8] | 0.724 | [-145.9, +82.0] | 0.546 | -54.7 to +14.6 (Latn out: +14.6) | 56 |
| L vs L8 (A) | ii-i | genus | OLS | genus | -1.1 [-11.7, +9.2] | 0.840 | [-15.4, +13.1] | 0.862 | -7.6 to +2.2 (Latn out: -7.6) |  |
| L vs L8 (A) | i | script+genus | OLS | script | -12.5 [-74.6, +63.8] | 0.636 | [-134.1, +109.1] | 0.789 | -59.7 to +1.8 (Cyrl out: -59.7) | 56 |
| L vs L8 (A) | ii | script+genus | OLS | script | -14.7 [-78.4, +59.7] | 0.600 | [-137.9, +108.4] | 0.756 | -62.4 to +0.4 (Cyrl out: -62.4) | 56 |
| L vs L8 (A) | ii-i | script+genus | OLS | script | -2.2 [-7.1, +2.6] | 0.384 | [-5.0, +0.5] | 0.087 | -3.2 to -1.4 (Tibt out: -3.2) |  |
| L vs L8 (A) | i | script+genus | OLS | genus | -23.0 [-187.4, +135.4] | 0.810 | [-269.9, +223.8] | 0.839 | -50.0 to +92.2 (Latn out: +92.2) | 56 |
| L vs L8 (A) | ii | script+genus | OLS | genus | -22.8 [-188.2, +138.0] | 0.790 | [-260.9, +215.3] | 0.835 | -51.1 to +87.7 (Latn out: +87.7) | 56 |
| L vs L8 (A) | ii-i | script+genus | OLS | genus | +0.2 [-12.0, +11.0] | 0.978 | [-10.4, +10.9] | 0.961 | -4.5 to +4.3 (Latn out: -4.5) |  |
| L vs L8 (A) | i | script+genus | Huber | script | -22.5 [-48.7, +47.6] | 0.258 | [-88.2, +43.3] | 0.397 | -40.5 to -6.2 (Latn out: -40.5) | 56 |
| L vs L8 (A) | ii | script+genus | Huber | script | -23.9 [-49.1, +47.7] | 0.252 | [-92.4, +44.7] | 0.389 | -44.2 to -7.0 (Latn out: -44.2) | 56 |
| L vs L8 (A) | ii-i | script+genus | Huber | script | -1.4 [-4.5, +3.5] | 0.588 | [-9.4, +6.6] | 0.655 | -3.7 to +0.7 (Latn out: -3.7) |  |
| L vs L8 (A) | i | script+genus | Huber | genus | +5.3 [-67.6, +46.9] | 0.870 | [-19.2, +29.9] | 0.638 | +2.8 to +15.5 (Arab out: +15.5) | 56 |
| L vs L8 (A) | ii | script+genus | Huber | genus | +5.1 [-69.7, +50.0] | 0.910 | [-25.6, +35.9] | 0.718 | +1.6 to +16.2 (Arab out: +16.2) | 56 |
| L vs L8 (A) | ii-i | script+genus | Huber | genus | -0.2 [-6.9, +5.7] | 0.944 | [-12.7, +12.2] | 0.969 | -1.6 to +5.6 (Latn out: +5.6) |  |
| L vs L8 (A) | i | script x size | OLS | script | -25.6 [-59.8, +16.7] | 0.184 | [-64.1, +12.9] | 0.139 | -41.6 to -21.3 (Cyrl out: -41.6) | 80 |
| L vs L8 (A) | ii | script x size | OLS | script | -26.0 [-59.9, +16.6] | 0.174 | [-73.0, +21.1] | 0.200 | -45.5 to -20.7 (Cyrl out: -45.5) | 80 |
| L vs L8 (A) | ii-i | script x size | OLS | script | -0.4 [-4.0, +4.0] | 0.748 | [-10.8, +10.0] | 0.923 | -3.9 to +1.0 (Cyrl out: -3.9) |  |
| L vs L8 (A) | i | script x size | OLS | script_x_logN | -11.1 [-37.5, +10.7] | 0.376 | [-112.3, +90.0] | 0.775 | -23.8 to +29.8 (Latn out: +29.8) | 80 |
| L vs L8 (A) | ii | script x size | OLS | script_x_logN | -8.2 [-27.0, +6.4] | 0.316 | [-64.4, +48.0] | 0.705 | -16.4 to +13.9 (Latn out: +13.9) | 80 |
| L vs L8 (A) | ii-i | script x size | OLS | script_x_logN | +2.9 [-7.0, +12.3] | 0.536 | [-42.1, +48.0] | 0.866 | -15.9 to +7.4 (Latn out: -15.9) |  |

- Script-cluster percentile bootstrap (`lo_script`/`hi_script` in the CSV, not used for verdicts): 15 of 1000 draws per contrast at most held no non-Latin script whose share varies and are dropped; the remaining draws still give intervals hundreds of percent wide, because one or two varying scripts carry the slope.
- Per target (vs L1, (i), averaged over sizes to one row per L; 58 targets whose same-script share takes three or more values, 3-5 L values each): 0 significant after Holm (0 negative = transfer, 0 positive); 27 of 58 slopes are negative.
<!-- END auto:atlas-a4 -->

Key findings
- **Same-script data goes with lower BPB against L1, but the script jackknife does not exclude 0.** The coefficient is
  negative under OLS and Huber, and its interval over target languages excludes 0. The script share varies in only five
  scripts, and leaving one out gives −26.6 to −8.3: dropping Cyrillic removes more than half the effect (block).
- **So the vs-L1 script verdict is inconclusive, and Cyrillic carries most of it.** Among the four varying non-Latin
  scripts most targets are Cyrillic, whose share moves with Russian's place in the list. A percentile bootstrap over
  scripts is not used: with one or two informative clusters its intervals run to hundreds of percent (CSV).
- **The estimate is not an outlier artefact.** Huber agrees with OLS, although a few targets (Tibetan, Dhivehi) move by
  more than ±100 % in log BPB (the range is in the block).
- **Genus given script points ATLAS's way in the paired contrast, but does not survive the multiple-testing rule.** In
  scheme B vs A, where only the list changes, same-genus share given script lowers BPB: under OLS and Huber both the
  language-clustered interval and the script jackknife exclude 0, and every leave-one-script-out fit is negative. Each
  A4 claim is tested in several specs, so the synthesis takes the largest p over both intervals and both estimators
  and applies Holm across its seven A4 claims. Here that p is Huber's language-clustered 0.020, which Holm lifts to
  0.14: inconclusive. Against L1 the same term is negative in every leave-one-script-out fit, but its jackknife reaches 0.
- **The top-level family gives no verdict.** In B vs A more same-family share goes with *higher* BPB of untrained
  targets; the script jackknife excludes 0, but the interval over target languages, the natural unit of a family share,
  includes it (p 0.15). Against L1 it is positive too, and both intervals reach 0. Top-level families are coarse
  (Indo-European holds most rows) and collinear with Latin script.
- **The paired contrast does not resolve the script effect.** In B vs A the script coefficient spans 0 on the script
  jackknife under both estimators (Huber's language interval excludes it, OLS's does not), and so does the genus-only
  term on the jackknife. The vs-L8 contrast has too little share variation to resolve anything.
- **Larger models transfer more, in direction only.** The script × log N interaction is negative in every contrast, and
  its interval includes 0 in all of them.
- **No single target resolves a slope.** Averaged over sizes, a target has three to five L values, and no per-target
  slope survives Holm; about half are negative. The pooled coefficient is a regularity across targets, not a rule every
  language is shown to follow.
- **What (i) can claim.** Over target languages, same-script and same-genus data go with lower BPB of untrained
  languages, the direction ATLAS reports, but no A4 claim passes the synthesis rule: against L1 the script effect is
  mostly Cyrillic and the jackknifes reach 0, and in the list-only contrast the genus-given-script effect, the one with
  both intervals clear of 0, does not survive Holm across the seven A4 claims. The top-level family and the size
  interaction are inconclusive.
- **What (ii) can claim, and what changes.** Adding the 3B pairs moves the B-vs-A and vs-L8 coefficients by a fraction
  of their intervals, and no verdict changes: every A4 synthesis row with 3B pairs is inconclusive in (ii) too (its caveat). No A4
  (ii) − (i) difference survives Holm (3B table). The B-vs-A top-level-family jackknife, which excludes 0 in (i),
  reaches 0 in (ii) ([−1.4, +30.9], p 0.072). None changes a sign, and all are conditional on
  the realised 3B rung.
- **Asymmetry cannot be read here.** ATLAS's A→B vs B→A comparison needs bilingual runs in both directions; our L2 cells
  pair English with one language only.

Follow-ups
- A target × script-family random-effects model to report how much of the per-target spread is the script.

Next: [3B](#3b-every-ii--i-difference-in-one-table) collects every (ii) − (i) difference, and the
[synthesis](#synthesis) puts each ATLAS claim beside its verdict.

## 3B: every (ii) − (i) difference in one table

Each analysis above states what changes with 3B, and this table lists every paired difference behind those statements.

The 3B rung is read here as a flagged exception to rule 10; the question of ranking past the reference belongs to
[rq10](../rq10_size_generalisation/README.md).

Every bootstrap interval below includes the 3B runs' seed noise, but not the 3B rung's own offset, which has one
realisation. A significant (ii) − (i) therefore says that the realised 3B rung moves the estimate, not that a 3B rung
would. The jackknives (over sizes in A2, over scripts in A4) refit the observed data and carry no seed-noise draw, so
an A2 or A4 row takes the larger p of its two estimators and counts only when both intervals exclude 0, the rule its
verdicts use.

Where the wide interval of an A2 row (language bootstrap, size jackknife and cell bootstrap) spans 0, the shift is
within the rung-to-rung and cell-to-cell spread of the ladder, so the block counts the A2 rows both ways.

<!-- BEGIN auto:atlas-3b (atlas.py --pool predictivity_seeds) -->
Every (ii) − (i) difference. The interval in the third column is a bootstrap with the 3B runs' seed noise in every draw: A1-A3 a paired bootstrap, A2 and A4 the cluster bootstrap over languages. The last column holds the second interval the verdicts read, which carries no 3B seed noise as a separate draw: for A2 the widest of the language bootstrap, a jackknife over the six 90M-1.7B sizes and a cell-cluster bootstrap (that one does add the 3B seed noise); for A4 the jackknife over the scripts whose share varies. The p of an A2 row is the larger of the language- and cell-bootstrap p, of an A4 row the larger of the language-bootstrap and script-jackknife p. 5 of 53 have a nominal p < 0.05 and 3 survive Holm within each estimate family (the rows sharing a label in the first column). Counting an A2 or A4 row only when its second interval (and, for A4, the language interval) also excludes 0 leaves 0 A2 rows, 0 A4 rows and 0 row(s) in all (none). The robustness populations' (ii) − (i) rows are in the population table below.

| estimate | term | (ii) − (i) [95 %] | p | p Holm (family) | second interval (A2 wide; A4 script jackknife) |
|---|---|---|---|---|---|
| A1 fit (deep) | phi | -0.0002 [-0.0008, +0.0003] | 0.490 | 0.490 |  |
| A1 fit (deep) | alpha | +0.0007 [-0.0003, +0.0023] | 0.208 | 0.416 |  |
| A1 penalty trend vs L8 | A-L15 | -0.026 [-0.474, +0.356] | 0.843 | 1.000 |  |
| A1 penalty trend vs L8 | A-L30 | -0.076 [-0.605, +0.378] | 0.644 | 1.000 |  |
| A1 penalty trend vs L8 | A-L50 | -0.100 [-0.694, +0.293] | 0.531 | 1.000 |  |
| A1 penalty trend vs L8 | A, mean over L | -0.067 [-0.526, +0.261] | 0.635 | 1.000 |  |
| A1 penalty trend vs L8 | B-L8 | +0.009 [-0.356, +0.450] | 0.954 | 1.000 |  |
| A1 penalty trend vs L8 | B-L15 | +0.009 [-0.326, +0.421] | 0.928 | 1.000 |  |
| A2 Eq. 7 | phi | +0.0023 [-0.0008, +0.0062] | 0.640 | 1.000 | [-0.0132, +0.0295] |
| A2 Eq. 7 | alpha | +0.0003 [-0.0014, +0.0029] | 0.830 | 1.000 | [-0.0137, +0.0142] |
| A2 Eq. 7 | logB | -0.0703 [-0.1211, -0.0109] | 0.230 | 1.000 | [-0.5582, +0.4176] |
| A2 Eq. 7 | psi | -0.0089 [-0.0156, -0.0033] | 0.380 | 1.000 | [-0.0477, +0.0111] |
| A2 Eq. 7 | beta | +0.0047 [+0.0026, +0.0077] | 0.080 | 0.560 | [-0.0153, +0.0247] |
| A2 Eq. 7 | phi/alpha | +0.0149 [-0.0045, +0.0378] | 0.660 | 1.000 | [-0.0715, +0.2020] |
| A2 Eq. 7 | psi/beta | -0.0457 [-0.0841, -0.0114] | 0.500 | 1.000 | [-0.3116, +0.0857] |
| A2 reduced form | kappa (log K) | +0.0007 [-0.0003, +0.0015] | 0.246 | 0.246 | [-0.0009, +0.0023] |
| A2 reduced form | a (log N) | +0.0028 [+0.0018, +0.0037] | 0.002 | 0.006 | [-0.0072, +0.0128] |
| A2 reduced form | b (log D) | -0.0025 [-0.0033, -0.0017] | 0.002 | 0.006 | [-0.0058, +0.0008] |
| A2 reduced form | a - b | +0.0053 [+0.0036, +0.0069] | < 0.001 | 0.004 | [-0.0080, +0.0185] |
| A3 exponent (English) | A-L8 | +0.0004 [-0.0061, +0.0103] | 0.826 | 1.000 |  |
| A3 exponent (English) | A-L15 | +0.0005 [-0.0071, +0.0094] | 0.753 | 1.000 |  |
| A3 exponent (English) | A-L30 | +0.0008 [-0.0049, +0.0089] | 0.579 | 1.000 |  |
| A3 exponent (English) | A-L50 | +0.0009 [-0.0053, +0.0106] | 0.602 | 1.000 |  |
| A3 exponent (English) | B-L8 | +0.0004 [-0.0064, +0.0100] | 0.885 | 1.000 |  |
| A3 exponent (English) | B-L15 | +0.0004 [-0.0056, +0.0077] | 0.813 | 1.000 |  |
| A3 exponent (median non-English) | A-L8 | -0.0006 [-0.0020, +0.0008] | 0.414 | 1.000 |  |
| A3 exponent (median non-English) | A-L15 | -0.0009 [-0.0022, +0.0005] | 0.226 | 1.000 |  |
| A3 exponent (median non-English) | A-L30 | +0.0005 [-0.0007, +0.0019] | 0.384 | 1.000 |  |
| A3 exponent (median non-English) | A-L50 | +0.0001 [-0.0011, +0.0016] | 0.758 | 1.000 |  |
| A3 exponent (median non-English) | B-L8 | -0.0005 [-0.0020, +0.0007] | 0.324 | 1.000 |  |
| A3 exponent (median non-English) | B-L15 | +0.0002 [-0.0014, +0.0023] | 0.770 | 1.000 |  |
| A3 population (deep) | English exponent per doubling of L | +0.00019 [-0.00038, +0.00071] | 0.240 | 0.480 |  |
| A3 population (deep) | non-English exponent per doubling of L | +0.00017 [-0.00067, +0.00106] | 0.744 | 0.744 |  |
| A4 B vs A | script · OLS · script | -0.43 [-1.06, +0.21] | 0.655 | 1.000 | [-2.89, +2.04] |
| A4 B vs A | script · Huber · script | -0.49 [-0.87, -0.16] | 0.023 | 0.205 | [-0.86, -0.11] |
| A4 B vs A | family · OLS · family | -2.49 [-4.49, -0.67] | 0.011 | 0.107 | [-4.32, -0.66] |
| A4 B vs A | genus · OLS · genus | -0.79 [-1.79, +1.26] | 0.264 | 1.000 | [-1.16, -0.43] |
| A4 B vs A | script+genus · OLS · script | -0.64 [-1.37, -0.13] | 0.610 | 1.000 | [-3.85, +2.57] |
| A4 B vs A | script+genus · OLS · genus | -0.71 [-1.69, +1.57] | 0.476 | 1.000 | [-2.86, +1.44] |
| A4 B vs A | script+genus · Huber · script | -0.45 [-1.01, -0.00] | 0.590 | 1.000 | [-2.59, +1.69] |
| A4 B vs A | script+genus · Huber · genus | -0.35 [-2.42, +0.77] | 0.692 | 1.000 | [-2.27, +1.58] |
| A4 B vs A | script x size · OLS · script | -0.19 [-0.67, +0.36] | 0.581 | 1.000 | [-1.04, +0.67] |
| A4 B vs A | script x size · OLS · script_x_logN | -0.01 [-1.64, +2.26] | 0.987 | 1.000 | [-2.33, +2.30] |
| A4 L vs L8 (A) | script · OLS · script | -1.39 [-4.73, +2.09] | 0.748 | 1.000 | [-12.59, +9.81] |
| A4 L vs L8 (A) | script · Huber · script | -2.58 [-4.85, -0.35] | 0.123 | 1.000 | [-6.26, +1.10] |
| A4 L vs L8 (A) | family · OLS · family | -3.64 [-21.05, +14.25] | 0.878 | 1.000 | [-41.82, +34.53] |
| A4 L vs L8 (A) | genus · OLS · genus | -1.14 [-11.74, +9.19] | 0.862 | 1.000 | [-15.39, +13.10] |
| A4 L vs L8 (A) | script+genus · OLS · script | -2.23 [-7.08, +2.57] | 0.384 | 1.000 | [-4.97, +0.51] |
| A4 L vs L8 (A) | script+genus · OLS · genus | +0.24 [-12.00, +11.00] | 0.978 | 1.000 | [-10.41, +10.89] |
| A4 L vs L8 (A) | script+genus · Huber · script | -1.39 [-4.55, +3.48] | 0.655 | 1.000 | [-9.37, +6.60] |
| A4 L vs L8 (A) | script+genus · Huber · genus | -0.22 [-6.93, +5.70] | 0.969 | 1.000 | [-12.68, +12.24] |
| A4 L vs L8 (A) | script x size · OLS · script | -0.39 [-4.05, +3.97] | 0.923 | 1.000 | [-10.78, +10.01] |
| A4 L vs L8 (A) | script x size · OLS · script_x_logN | +2.92 [-7.03, +12.30] | 0.866 | 1.000 | [-42.12, +47.96] |
<!-- END auto:atlas-3b -->

## Architecture populations (robustness)

![populations](pretraining/predictivity_seeds/populations_summary.png)

[PNG](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq15_atlas_comparison/pretraining/predictivity_seeds/populations_summary.png) ·
[CSV](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq15_atlas_comparison/pretraining/predictivity_seeds/populations_summary.csv)

Population: pool `predictivity_seeds`, seed 1904, 90M–1.7B, no gate (BPB); each population is described in Methodology. Version (ii) adds the
deep 3B cells to A1, A2 (Eq. 7 and the reduced form) and A3 in every population (each holds deep).

The `ii-i` rows give the paired difference. The held-out Eq. 7 rows (preferred form) run in every population: the R²
rows are point estimates, and the RMSE differences carry a test-sample-only bootstrap (Methodology).

A conclusion "changes" when the interval moves across 0 or flips side relative to the deep row; the held-out RMSE rows
are listed but not counted.

<!-- BEGIN auto:atlas-populations (atlas.py --pool predictivity_seeds) -->
9 of 195 rows of the five other-ladder populations with a fit-level interval change the conclusion of the deep row (whether the interval excludes 0, and on which side): A1 alpha in deep+muon (ii-i); A1 phi in all ladders (i); A1 phi in all ladders (ii); A2 Eq7 psi in deep+shallow (ii-i); A3 non-English exponent per doubling of L in deep+shallow (i); A3 non-English exponent per doubling of L in deep+swiglu (i); A3 non-English exponent per doubling of L in deep+muon (i); A3 non-English exponent per doubling of L in deep+swiglu+muon (i); A3 non-English exponent per doubling of L in all ladders (i); 0 of them are descriptive English A3 rows (five series per ladder). The deep rows are the reference and are not counted. The data-build check deep (A+AT3+B), A1 only: 0 of 6 rows change the conclusion. Not counted: the 30 held-out RMSE differences, whose intervals resample test languages with both fits held fixed (no fit uncertainty, one realisation of the held-out rung); 8 of them move across 0 relative to deep, the nearer end at most 0.009 pp from 0.

The A2 rows compare every population on the language bootstrap, the one interval they all have (narrow; Eq. 7 has no size jackknife or cell bootstrap off deep, the reduced form has both in every population and shows its wide interval), so the conclusion column cannot change a verdict that reads the wide interval. On deep, 10 of 21 A2 rows whose language interval excludes 0 include it on the wide interval (last column but one): A2 Eq7 phi (i); A2 Eq7 psi (i); A2 Eq7 psi (ii-i); A2 Eq7 beta (ii-i); A2 reduced kappa (log K) (i); A2 reduced a - b (i); A2 reduced kappa (log K) (ii); A2 reduced a (log N) (ii-i); A2 reduced b (log D) (ii-i); A2 reduced a - b (ii-i).

| analysis | estimate | population | version | value [95 %] | bootstrap unit | wide [95 %] (A2) | same conclusion as deep |
|---|---|---|---|---|---|---|---|
| A1 | phi | deep | i | 0.0014 [-0.0016, 0.0042] | cells |  | True |
| A1 | phi | deep | ii | 0.0012 [-0.0016, 0.0039] | cells |  | True |
| A1 | phi | deep | ii-i | -0.0002 [-0.0008, 0.0003] | cells |  | True |
| A1 | alpha | deep | i | 0.0845 [0.0819, 0.0879] | cells |  | True |
| A1 | alpha | deep | ii | 0.0851 [0.0836, 0.0879] | cells |  | True |
| A1 | alpha | deep | ii-i | 0.0007 [-0.0003, 0.0023] | cells |  | True |
| A1 | phi | deep+shallow | i | 0.0016 [-0.0001, 0.0033] | cells |  | True |
| A1 | phi | deep+shallow | ii | 0.0015 [-0.0002, 0.0032] | cells |  | True |
| A1 | phi | deep+shallow | ii-i | -0.0001 [-0.0004, 0.0001] | cells |  | True |
| A1 | alpha | deep+shallow | i | 0.0846 [0.0829, 0.0865] | cells |  | True |
| A1 | alpha | deep+shallow | ii | 0.0849 [0.0837, 0.0867] | cells |  | True |
| A1 | alpha | deep+shallow | ii-i | 0.0004 [-0.0001, 0.0011] | cells |  | True |
| A1 | phi | deep+swiglu | i | 0.0013 [-0.0013, 0.0038] | cells |  | True |
| A1 | phi | deep+swiglu | ii | 0.0012 [-0.0014, 0.0037] | cells |  | True |
| A1 | phi | deep+swiglu | ii-i | -0.0001 [-0.0006, 0.0002] | cells |  | True |
| A1 | alpha | deep+swiglu | i | 0.0847 [0.0829, 0.0871] | cells |  | True |
| A1 | alpha | deep+swiglu | ii | 0.0851 [0.0838, 0.0873] | cells |  | True |
| A1 | alpha | deep+swiglu | ii-i | 0.0004 [-0.0002, 0.0013] | cells |  | True |
| A1 | phi | deep+muon | i | 0.0015 [-0.0012, 0.0039] | cells |  | True |
| A1 | phi | deep+muon | ii | 0.0013 [-0.0012, 0.0035] | cells |  | True |
| A1 | phi | deep+muon | ii-i | -0.0002 [-0.0008, 0.0002] | cells |  | True |
| A1 | alpha | deep+muon | i | 0.0840 [0.0823, 0.0860] | cells |  | True |
| A1 | alpha | deep+muon | ii | 0.0846 [0.0835, 0.0864] | cells |  | True |
| A1 | alpha | deep+muon | ii-i | 0.0006 [0.0000, 0.0015] | cells |  | False |
| A1 | phi | deep+swiglu+muon | i | 0.0014 [-0.0011, 0.0037] | cells |  | True |
| A1 | phi | deep+swiglu+muon | ii | 0.0013 [-0.0011, 0.0034] | cells |  | True |
| A1 | phi | deep+swiglu+muon | ii-i | -0.0002 [-0.0006, 0.0001] | cells |  | True |
| A1 | alpha | deep+swiglu+muon | i | 0.0843 [0.0829, 0.0860] | cells |  | True |
| A1 | alpha | deep+swiglu+muon | ii | 0.0847 [0.0835, 0.0862] | cells |  | True |
| A1 | alpha | deep+swiglu+muon | ii-i | 0.0004 [-0.0000, 0.0011] | cells |  | True |
| A1 | phi | all ladders | i | 0.0016 [0.0001, 0.0032] | cells |  | False |
| A1 | phi | all ladders | ii | 0.0015 [0.0000, 0.0030] | cells |  | False |
| A1 | phi | all ladders | ii-i | -0.0001 [-0.0003, 0.0001] | cells |  | True |
| A1 | alpha | all ladders | i | 0.0844 [0.0833, 0.0856] | cells |  | True |
| A1 | alpha | all ladders | ii | 0.0847 [0.0837, 0.0858] | cells |  | True |
| A1 | alpha | all ladders | ii-i | 0.0003 [-0.0000, 0.0007] | cells |  | True |
| A1 | phi | deep (A+AT3+B) | i | 0.0017 [-0.0007, 0.0041] | cells |  | True |
| A1 | phi | deep (A+AT3+B) | ii | 0.0016 [-0.0007, 0.0039] | cells |  | True |
| A1 | phi | deep (A+AT3+B) | ii-i | -0.0001 [-0.0004, 0.0002] | cells |  | True |
| A1 | alpha | deep (A+AT3+B) | i | 0.0848 [0.0831, 0.0865] | cells |  | True |
| A1 | alpha | deep (A+AT3+B) | ii | 0.0852 [0.0839, 0.0867] | cells |  | True |
| A1 | alpha | deep (A+AT3+B) | ii-i | 0.0004 [-0.0001, 0.0011] | cells |  | True |
| A2 Eq7 | phi | deep | i | 0.0442 [0.0254, 0.0654] | languages (narrow) | [-0.0018, 0.1242] | True |
| A2 Eq7 | alpha | deep | i | 0.1510 [0.1408, 0.1630] | languages (narrow) | [0.1123, 0.1897] | True |
| A2 Eq7 | psi | deep | i | -0.0586 [-0.0936, -0.0285] | languages (narrow) | [-0.1444, 0.0199] | True |
| A2 Eq7 | beta | deep | i | 0.1506 [0.1418, 0.1631] | languages (narrow) | [0.1252, 0.1761] | True |
| A2 Eq7 | phi | deep | ii | 0.0465 [0.0278, 0.0686] | languages (narrow) | [0.0132, 0.1157] | True |
| A2 Eq7 | phi | deep | ii-i | 0.0023 [-0.0008, 0.0062] | languages (narrow) | [-0.0132, 0.0295] | True |
| A2 Eq7 | alpha | deep | ii | 0.1513 [0.1420, 0.1647] | languages (narrow) | [0.1024, 0.2002] | True |
| A2 Eq7 | alpha | deep | ii-i | 0.0003 [-0.0014, 0.0029] | languages (narrow) | [-0.0137, 0.0142] | True |
| A2 Eq7 | psi | deep | ii | -0.0675 [-0.1064, -0.0342] | languages (narrow) | [-0.1397, -0.0004] | True |
| A2 Eq7 | psi | deep | ii-i | -0.0089 [-0.0156, -0.0033] | languages (narrow) | [-0.0477, 0.0111] | True |
| A2 Eq7 | beta | deep | ii | 0.1553 [0.1460, 0.1698] | languages (narrow) | [0.1384, 0.1752] | True |
| A2 Eq7 | beta | deep | ii-i | 0.0047 [0.0026, 0.0077] | languages (narrow) | [-0.0153, 0.0247] | True |
| A2 Eq7 | phi | deep+shallow | i | 0.0438 [0.0219, 0.0642] | languages (narrow) |  | True |
| A2 Eq7 | alpha | deep+shallow | i | 0.1527 [0.1448, 0.1626] | languages (narrow) |  | True |
| A2 Eq7 | psi | deep+shallow | i | -0.0588 [-0.0974, -0.0278] | languages (narrow) |  | True |
| A2 Eq7 | beta | deep+shallow | i | 0.1499 [0.1419, 0.1612] | languages (narrow) |  | True |
| A2 Eq7 | phi | deep+shallow | ii | 0.0440 [0.0209, 0.0652] | languages (narrow) |  | True |
| A2 Eq7 | phi | deep+shallow | ii-i | 0.0002 [-0.0023, 0.0022] | languages (narrow) |  | True |
| A2 Eq7 | alpha | deep+shallow | ii | 0.1522 [0.1444, 0.1618] | languages (narrow) |  | True |
| A2 Eq7 | alpha | deep+shallow | ii-i | -0.0005 [-0.0015, 0.0011] | languages (narrow) |  | True |
| A2 Eq7 | psi | deep+shallow | ii | -0.0629 [-0.1032, -0.0292] | languages (narrow) |  | True |
| A2 Eq7 | psi | deep+shallow | ii-i | -0.0041 [-0.0073, 0.0001] | languages (narrow) |  | False |
| A2 Eq7 | beta | deep+shallow | ii | 0.1531 [0.1446, 0.1669] | languages (narrow) |  | True |
| A2 Eq7 | beta | deep+shallow | ii-i | 0.0032 [0.0016, 0.0048] | languages (narrow) |  | True |
| A2 Eq7 | phi | deep+swiglu | i | 0.0422 [0.0237, 0.0615] | languages (narrow) |  | True |
| A2 Eq7 | alpha | deep+swiglu | i | 0.1496 [0.1402, 0.1594] | languages (narrow) |  | True |
| A2 Eq7 | psi | deep+swiglu | i | -0.0556 [-0.0861, -0.0283] | languages (narrow) |  | True |
| A2 Eq7 | beta | deep+swiglu | i | 0.1499 [0.1405, 0.1605] | languages (narrow) |  | True |
| A2 Eq7 | phi | deep+swiglu | ii | 0.0450 [0.0279, 0.0651] | languages (narrow) |  | True |
| A2 Eq7 | phi | deep+swiglu | ii-i | 0.0027 [-0.0005, 0.0075] | languages (narrow) |  | True |
| A2 Eq7 | alpha | deep+swiglu | ii | 0.1501 [0.1409, 0.1606] | languages (narrow) |  | True |
| A2 Eq7 | alpha | deep+swiglu | ii-i | 0.0005 [-0.0008, 0.0033] | languages (narrow) |  | True |
| A2 Eq7 | psi | deep+swiglu | ii | -0.0646 [-0.0978, -0.0337] | languages (narrow) |  | True |
| A2 Eq7 | psi | deep+swiglu | ii-i | -0.0090 [-0.0157, -0.0030] | languages (narrow) |  | True |
| A2 Eq7 | beta | deep+swiglu | ii | 0.1541 [0.1436, 0.1655] | languages (narrow) |  | True |
| A2 Eq7 | beta | deep+swiglu | ii-i | 0.0042 [0.0022, 0.0068] | languages (narrow) |  | True |
| A2 Eq7 | phi | deep+muon | i | 0.0437 [0.0266, 0.0624] | languages (narrow) |  | True |
| A2 Eq7 | alpha | deep+muon | i | 0.1510 [0.1416, 0.1612] | languages (narrow) |  | True |
| A2 Eq7 | psi | deep+muon | i | -0.0560 [-0.0864, -0.0292] | languages (narrow) |  | True |
| A2 Eq7 | beta | deep+muon | i | 0.1499 [0.1424, 0.1606] | languages (narrow) |  | True |
| A2 Eq7 | phi | deep+muon | ii | 0.0460 [0.0289, 0.0660] | languages (narrow) |  | True |
| A2 Eq7 | phi | deep+muon | ii-i | 0.0024 [-0.0008, 0.0064] | languages (narrow) |  | True |
| A2 Eq7 | alpha | deep+muon | ii | 0.1510 [0.1429, 0.1612] | languages (narrow) |  | True |
| A2 Eq7 | alpha | deep+muon | ii-i | 0.0000 [-0.0014, 0.0030] | languages (narrow) |  | True |
| A2 Eq7 | psi | deep+muon | ii | -0.0648 [-0.0976, -0.0344] | languages (narrow) |  | True |
| A2 Eq7 | psi | deep+muon | ii-i | -0.0087 [-0.0158, -0.0031] | languages (narrow) |  | True |
| A2 Eq7 | beta | deep+muon | ii | 0.1542 [0.1458, 0.1652] | languages (narrow) |  | True |
| A2 Eq7 | beta | deep+muon | ii-i | 0.0043 [0.0023, 0.0069] | languages (narrow) |  | True |
| A2 Eq7 | phi | deep+swiglu+muon | i | 0.0415 [0.0248, 0.0592] | languages (narrow) |  | True |
| A2 Eq7 | alpha | deep+swiglu+muon | i | 0.1495 [0.1402, 0.1579] | languages (narrow) |  | True |
| A2 Eq7 | psi | deep+swiglu+muon | i | -0.0530 [-0.0804, -0.0270] | languages (narrow) |  | True |
| A2 Eq7 | beta | deep+swiglu+muon | i | 0.1494 [0.1405, 0.1595] | languages (narrow) |  | True |
| A2 Eq7 | phi | deep+swiglu+muon | ii | 0.0444 [0.0265, 0.0618] | languages (narrow) |  | True |
| A2 Eq7 | phi | deep+swiglu+muon | ii-i | 0.0029 [-0.0004, 0.0064] | languages (narrow) |  | True |
| A2 Eq7 | alpha | deep+swiglu+muon | ii | 0.1500 [0.1408, 0.1590] | languages (narrow) |  | True |
| A2 Eq7 | alpha | deep+swiglu+muon | ii-i | 0.0005 [-0.0009, 0.0028] | languages (narrow) |  | True |
| A2 Eq7 | psi | deep+swiglu+muon | ii | -0.0620 [-0.0952, -0.0330] | languages (narrow) |  | True |
| A2 Eq7 | psi | deep+swiglu+muon | ii-i | -0.0090 [-0.0161, -0.0033] | languages (narrow) |  | True |
| A2 Eq7 | beta | deep+swiglu+muon | ii | 0.1534 [0.1432, 0.1640] | languages (narrow) |  | True |
| A2 Eq7 | beta | deep+swiglu+muon | ii-i | 0.0040 [0.0020, 0.0066] | languages (narrow) |  | True |
| A2 Eq7 | phi | all ladders | i | 0.0425 [0.0266, 0.0627] | languages (narrow) |  | True |
| A2 Eq7 | alpha | all ladders | i | 0.1518 [0.1434, 0.1611] | languages (narrow) |  | True |
| A2 Eq7 | psi | all ladders | i | -0.0558 [-0.0876, -0.0338] | languages (narrow) |  | True |
| A2 Eq7 | beta | all ladders | i | 0.1493 [0.1406, 0.1607] | languages (narrow) |  | True |
| A2 Eq7 | phi | all ladders | ii | 0.0429 [0.0268, 0.0619] | languages (narrow) |  | True |
| A2 Eq7 | phi | all ladders | ii-i | 0.0004 [-0.0017, 0.0022] | languages (narrow) |  | True |
| A2 Eq7 | alpha | all ladders | ii | 0.1514 [0.1434, 0.1605] | languages (narrow) |  | True |
| A2 Eq7 | alpha | all ladders | ii-i | -0.0004 [-0.0013, 0.0011] | languages (narrow) |  | True |
| A2 Eq7 | psi | all ladders | ii | -0.0598 [-0.0922, -0.0354] | languages (narrow) |  | True |
| A2 Eq7 | psi | all ladders | ii-i | -0.0041 [-0.0069, -0.0005] | languages (narrow) |  | True |
| A2 Eq7 | beta | all ladders | ii | 0.1523 [0.1440, 0.1638] | languages (narrow) |  | True |
| A2 Eq7 | beta | all ladders | ii-i | 0.0030 [0.0014, 0.0049] | languages (narrow) |  | True |
| A2 Eq7 | R2(N): hold out 1.7B: held-out R2 | deep | i | 0.9910 | point estimate |  | True |
| A2 Eq7 | R2(N): hold out 1.7B: RMSE Eq. 7 minus Chinchilla (pp) | deep | i | -0.0531 [-0.1051, -0.0021] | test languages (fits fixed) |  | True |
| A2 Eq7 | R2(M): fit A, predict AT3+B+ZH+ES: held-out R2 | deep | i | 0.9543 | point estimate |  | True |
| A2 Eq7 | R2(M): fit A, predict AT3+B+ZH+ES: RMSE Eq. 7 minus Chinchilla (pp) | deep | i | 4.0008 [3.3178, 4.7374] | test languages (fits fixed) |  | True |
| A2 Eq7 | 3B from the 90M-1.7B fit: held-out R2 | deep | i | 0.9963 | point estimate |  | True |
| A2 Eq7 | 3B from the 90M-1.7B fit: RMSE Eq. 7 minus Chinchilla (pp) | deep | i | -0.1621 [-0.2282, -0.1047] | test languages (fits fixed) |  | True |
| A2 Eq7 | R2(N): hold out 1.7B: held-out R2 | deep+shallow | i | 0.9924 | point estimate |  | True |
| A2 Eq7 | R2(N): hold out 1.7B: RMSE Eq. 7 minus Chinchilla (pp) | deep+shallow | i | -0.0479 [-0.0920, -0.0052] | test languages (fits fixed) |  | True |
| A2 Eq7 | R2(M): fit A, predict AT3+B+ZH+ES: held-out R2 | deep+shallow | i | 0.9538 | point estimate |  | True |
| A2 Eq7 | R2(M): fit A, predict AT3+B+ZH+ES: RMSE Eq. 7 minus Chinchilla (pp) | deep+shallow | i | 4.0841 [3.3688, 4.9060] | test languages (fits fixed) |  | True |
| A2 Eq7 | 3B from the 90M-1.7B fit: held-out R2 | deep+shallow | i | 0.9963 | point estimate |  | True |
| A2 Eq7 | 3B from the 90M-1.7B fit: RMSE Eq. 7 minus Chinchilla (pp) | deep+shallow | i | -0.1196 [-0.1769, -0.0666] | test languages (fits fixed) |  | True |
| A2 Eq7 | R2(N): hold out 1.7B: held-out R2 | deep+swiglu | i | 0.9915 | point estimate |  | True |
| A2 Eq7 | R2(N): hold out 1.7B: RMSE Eq. 7 minus Chinchilla (pp) | deep+swiglu | i | -0.0464 [-0.0948, 0.0003] | test languages (fits fixed) |  | False |
| A2 Eq7 | R2(M): fit A, predict AT3+B+ZH+ES: held-out R2 | deep+swiglu | i | 0.9551 | point estimate |  | True |
| A2 Eq7 | R2(M): fit A, predict AT3+B+ZH+ES: RMSE Eq. 7 minus Chinchilla (pp) | deep+swiglu | i | 4.0099 [3.3284, 4.7275] | test languages (fits fixed) |  | True |
| A2 Eq7 | 3B from the 90M-1.7B fit: held-out R2 | deep+swiglu | i | 0.9962 | point estimate |  | True |
| A2 Eq7 | 3B from the 90M-1.7B fit: RMSE Eq. 7 minus Chinchilla (pp) | deep+swiglu | i | -0.1610 [-0.2290, -0.0970] | test languages (fits fixed) |  | True |
| A2 Eq7 | R2(N): hold out 1.7B: held-out R2 | deep+muon | i | 0.9921 | point estimate |  | True |
| A2 Eq7 | R2(N): hold out 1.7B: RMSE Eq. 7 minus Chinchilla (pp) | deep+muon | i | -0.0555 [-0.1043, -0.0107] | test languages (fits fixed) |  | True |
| A2 Eq7 | R2(M): fit A, predict AT3+B+ZH+ES: held-out R2 | deep+muon | i | 0.9547 | point estimate |  | True |
| A2 Eq7 | R2(M): fit A, predict AT3+B+ZH+ES: RMSE Eq. 7 minus Chinchilla (pp) | deep+muon | i | 3.8965 [3.2721, 4.6189] | test languages (fits fixed) |  | True |
| A2 Eq7 | 3B from the 90M-1.7B fit: held-out R2 | deep+muon | i | 0.9962 | point estimate |  | True |
| A2 Eq7 | 3B from the 90M-1.7B fit: RMSE Eq. 7 minus Chinchilla (pp) | deep+muon | i | -0.1653 [-0.2333, -0.0938] | test languages (fits fixed) |  | True |
| A2 Eq7 | R2(N): hold out 1.7B: held-out R2 | deep+swiglu+muon | i | 0.9924 | point estimate |  | True |
| A2 Eq7 | R2(N): hold out 1.7B: RMSE Eq. 7 minus Chinchilla (pp) | deep+swiglu+muon | i | -0.0479 [-0.0974, -0.0051] | test languages (fits fixed) |  | True |
| A2 Eq7 | R2(M): fit A, predict AT3+B+ZH+ES: held-out R2 | deep+swiglu+muon | i | 0.9553 | point estimate |  | True |
| A2 Eq7 | R2(M): fit A, predict AT3+B+ZH+ES: RMSE Eq. 7 minus Chinchilla (pp) | deep+swiglu+muon | i | 3.9335 [3.2905, 4.6407] | test languages (fits fixed) |  | True |
| A2 Eq7 | 3B from the 90M-1.7B fit: held-out R2 | deep+swiglu+muon | i | 0.9961 | point estimate |  | True |
| A2 Eq7 | 3B from the 90M-1.7B fit: RMSE Eq. 7 minus Chinchilla (pp) | deep+swiglu+muon | i | -0.1657 [-0.2361, -0.1003] | test languages (fits fixed) |  | True |
| A2 Eq7 | R2(N): hold out 1.7B: held-out R2 | all ladders | i | 0.9930 | point estimate |  | True |
| A2 Eq7 | R2(N): hold out 1.7B: RMSE Eq. 7 minus Chinchilla (pp) | all ladders | i | -0.0460 [-0.0903, -0.0041] | test languages (fits fixed) |  | True |
| A2 Eq7 | R2(M): fit A, predict AT3+B+ZH+ES: held-out R2 | all ladders | i | 0.9543 | point estimate |  | True |
| A2 Eq7 | R2(M): fit A, predict AT3+B+ZH+ES: RMSE Eq. 7 minus Chinchilla (pp) | all ladders | i | 4.0449 [3.3379, 4.7911] | test languages (fits fixed) |  | True |
| A2 Eq7 | 3B from the 90M-1.7B fit: held-out R2 | all ladders | i | 0.9962 | point estimate |  | True |
| A2 Eq7 | 3B from the 90M-1.7B fit: RMSE Eq. 7 minus Chinchilla (pp) | all ladders | i | -0.1258 [-0.1793, -0.0720] | test languages (fits fixed) |  | True |
| A2 reduced | kappa (log K) | deep | i | -0.0038 [-0.0064, -0.0011] | languages (narrow) | [-0.0109, 0.0040] | True |
| A2 reduced | a (log N) | deep | i | 0.0705 [0.0669, 0.0743] | languages (narrow) | [0.0465, 0.0945] | True |
| A2 reduced | b (log D) | deep | i | 0.0569 [0.0539, 0.0607] | languages (narrow) | [0.0473, 0.0656] | True |
| A2 reduced | a - b | deep | i | 0.0136 [0.0074, 0.0187] | languages (narrow) | [-0.0140, 0.0412] | True |
| A2 reduced | kappa (log K) | deep | ii | -0.0031 [-0.0055, -0.0010] | languages (narrow) | [-0.0097, 0.0042] | True |
| A2 reduced | a (log N) | deep | ii | 0.0733 [0.0697, 0.0771] | languages (narrow) | [0.0582, 0.0883] | True |
| A2 reduced | b (log D) | deep | ii | 0.0544 [0.0517, 0.0579] | languages (narrow) | [0.0447, 0.0626] | True |
| A2 reduced | a - b | deep | ii | 0.0188 [0.0131, 0.0236] | languages (narrow) | [0.0025, 0.0375] | True |
| A2 reduced | kappa (log K) | deep | ii-i | 0.0007 [-0.0003, 0.0015] | languages (narrow) | [-0.0009, 0.0023] | True |
| A2 reduced | a (log N) | deep | ii-i | 0.0028 [0.0018, 0.0037] | languages (narrow) | [-0.0072, 0.0128] | True |
| A2 reduced | b (log D) | deep | ii-i | -0.0025 [-0.0033, -0.0017] | languages (narrow) | [-0.0058, 0.0008] | True |
| A2 reduced | a - b | deep | ii-i | 0.0053 [0.0036, 0.0069] | languages (narrow) | [-0.0080, 0.0185] | True |
| A2 reduced | kappa (log K) | deep+shallow | i | -0.0031 [-0.0055, -0.0007] | languages (narrow) | [-0.0078, 0.0022] | True |
| A2 reduced | a (log N) | deep+shallow | i | 0.0710 [0.0673, 0.0751] | languages (narrow) | [0.0486, 0.0934] | True |
| A2 reduced | b (log D) | deep+shallow | i | 0.0567 [0.0537, 0.0604] | languages (narrow) | [0.0497, 0.0632] | True |
| A2 reduced | a - b | deep+shallow | i | 0.0143 [0.0082, 0.0203] | languages (narrow) | [-0.0113, 0.0399] | True |
| A2 reduced | kappa (log K) | deep+shallow | ii | -0.0029 [-0.0051, -0.0008] | languages (narrow) | [-0.0076, 0.0021] | True |
| A2 reduced | a (log N) | deep+shallow | ii | 0.0726 [0.0689, 0.0767] | languages (narrow) | [0.0556, 0.0895] | True |
| A2 reduced | b (log D) | deep+shallow | ii | 0.0552 [0.0523, 0.0586] | languages (narrow) | [0.0483, 0.0615] | True |
| A2 reduced | a - b | deep+shallow | ii | 0.0174 [0.0115, 0.0229] | languages (narrow) | [-0.0009, 0.0356] | True |
| A2 reduced | kappa (log K) | deep+shallow | ii-i | 0.0002 [-0.0003, 0.0006] | languages (narrow) | [-0.0006, 0.0011] | True |
| A2 reduced | a (log N) | deep+shallow | ii-i | 0.0016 [0.0010, 0.0022] | languages (narrow) | [-0.0044, 0.0076] | True |
| A2 reduced | b (log D) | deep+shallow | ii-i | -0.0014 [-0.0019, -0.0011] | languages (narrow) | [-0.0035, 0.0006] | True |
| A2 reduced | a - b | deep+shallow | ii-i | 0.0030 [0.0022, 0.0039] | languages (narrow) | [-0.0050, 0.0110] | True |
| A2 reduced | kappa (log K) | deep+swiglu | i | -0.0033 [-0.0057, -0.0008] | languages (narrow) | [-0.0097, 0.0037] | True |
| A2 reduced | a (log N) | deep+swiglu | i | 0.0696 [0.0664, 0.0736] | languages (narrow) | [0.0465, 0.0928] | True |
| A2 reduced | b (log D) | deep+swiglu | i | 0.0568 [0.0538, 0.0603] | languages (narrow) | [0.0474, 0.0659] | True |
| A2 reduced | a - b | deep+swiglu | i | 0.0128 [0.0075, 0.0183] | languages (narrow) | [-0.0138, 0.0395] | True |
| A2 reduced | kappa (log K) | deep+swiglu | ii | -0.0027 [-0.0047, -0.0006] | languages (narrow) | [-0.0086, 0.0039] | True |
| A2 reduced | a (log N) | deep+swiglu | ii | 0.0725 [0.0692, 0.0765] | languages (narrow) | [0.0574, 0.0876] | True |
| A2 reduced | b (log D) | deep+swiglu | ii | 0.0544 [0.0516, 0.0579] | languages (narrow) | [0.0451, 0.0626] | True |
| A2 reduced | a - b | deep+swiglu | ii | 0.0180 [0.0128, 0.0229] | languages (narrow) | [0.0017, 0.0357] | True |
| A2 reduced | kappa (log K) | deep+swiglu | ii-i | 0.0007 [-0.0001, 0.0013] | languages (narrow) | [-0.0009, 0.0022] | True |
| A2 reduced | a (log N) | deep+swiglu | ii-i | 0.0028 [0.0019, 0.0038] | languages (narrow) | [-0.0062, 0.0119] | True |
| A2 reduced | b (log D) | deep+swiglu | ii-i | -0.0024 [-0.0031, -0.0017] | languages (narrow) | [-0.0056, 0.0008] | True |
| A2 reduced | a - b | deep+swiglu | ii-i | 0.0052 [0.0036, 0.0068] | languages (narrow) | [-0.0070, 0.0174] | True |
| A2 reduced | kappa (log K) | deep+muon | i | -0.0031 [-0.0055, -0.0004] | languages (narrow) | [-0.0096, 0.0039] | True |
| A2 reduced | a (log N) | deep+muon | i | 0.0694 [0.0654, 0.0735] | languages (narrow) | [0.0483, 0.0905] | True |
| A2 reduced | b (log D) | deep+muon | i | 0.0568 [0.0539, 0.0605] | languages (narrow) | [0.0475, 0.0652] | True |
| A2 reduced | a - b | deep+muon | i | 0.0126 [0.0065, 0.0179] | languages (narrow) | [-0.0122, 0.0373] | True |
| A2 reduced | kappa (log K) | deep+muon | ii | -0.0024 [-0.0045, -0.0002] | languages (narrow) | [-0.0085, 0.0040] | True |
| A2 reduced | a (log N) | deep+muon | ii | 0.0723 [0.0685, 0.0763] | languages (narrow) | [0.0585, 0.0861] | True |
| A2 reduced | b (log D) | deep+muon | ii | 0.0544 [0.0516, 0.0577] | languages (narrow) | [0.0453, 0.0621] | True |
| A2 reduced | a - b | deep+muon | ii | 0.0179 [0.0124, 0.0229] | languages (narrow) | [0.0023, 0.0351] | True |
| A2 reduced | kappa (log K) | deep+muon | ii-i | 0.0007 [-0.0002, 0.0013] | languages (narrow) | [-0.0008, 0.0021] | True |
| A2 reduced | a (log N) | deep+muon | ii-i | 0.0029 [0.0020, 0.0038] | languages (narrow) | [-0.0055, 0.0113] | True |
| A2 reduced | b (log D) | deep+muon | ii-i | -0.0024 [-0.0031, -0.0017] | languages (narrow) | [-0.0054, 0.0006] | True |
| A2 reduced | a - b | deep+muon | ii-i | 0.0053 [0.0037, 0.0069] | languages (narrow) | [-0.0061, 0.0167] | True |
| A2 reduced | kappa (log K) | deep+swiglu+muon | i | -0.0028 [-0.0049, -0.0002] | languages (narrow) | [-0.0085, 0.0038] | True |
| A2 reduced | a (log N) | deep+swiglu+muon | i | 0.0688 [0.0650, 0.0729] | languages (narrow) | [0.0481, 0.0896] | True |
| A2 reduced | b (log D) | deep+swiglu+muon | i | 0.0567 [0.0539, 0.0602] | languages (narrow) | [0.0476, 0.0652] | True |
| A2 reduced | a - b | deep+swiglu+muon | i | 0.0121 [0.0063, 0.0172] | languages (narrow) | [-0.0122, 0.0364] | True |
| A2 reduced | kappa (log K) | deep+swiglu+muon | ii | -0.0021 [-0.0040, -0.0000] | languages (narrow) | [-0.0075, 0.0042] | True |
| A2 reduced | a (log N) | deep+swiglu+muon | ii | 0.0717 [0.0682, 0.0758] | languages (narrow) | [0.0577, 0.0857] | True |
| A2 reduced | b (log D) | deep+swiglu+muon | ii | 0.0544 [0.0517, 0.0578] | languages (narrow) | [0.0455, 0.0622] | True |
| A2 reduced | a - b | deep+swiglu+muon | ii | 0.0173 [0.0118, 0.0224] | languages (narrow) | [0.0010, 0.0344] | True |
| A2 reduced | kappa (log K) | deep+swiglu+muon | ii-i | 0.0007 [-0.0002, 0.0012] | languages (narrow) | [-0.0007, 0.0021] | True |
| A2 reduced | a (log N) | deep+swiglu+muon | ii-i | 0.0029 [0.0020, 0.0039] | languages (narrow) | [-0.0050, 0.0107] | True |
| A2 reduced | b (log D) | deep+swiglu+muon | ii-i | -0.0023 [-0.0031, -0.0016] | languages (narrow) | [-0.0053, 0.0006] | True |
| A2 reduced | a - b | deep+swiglu+muon | ii-i | 0.0052 [0.0037, 0.0070] | languages (narrow) | [-0.0056, 0.0160] | True |
| A2 reduced | kappa (log K) | all ladders | i | -0.0026 [-0.0048, -0.0001] | languages (narrow) | [-0.0070, 0.0023] | True |
| A2 reduced | a (log N) | all ladders | i | 0.0698 [0.0659, 0.0744] | languages (narrow) | [0.0493, 0.0904] | True |
| A2 reduced | b (log D) | all ladders | i | 0.0566 [0.0535, 0.0599] | languages (narrow) | [0.0494, 0.0636] | True |
| A2 reduced | a - b | all ladders | i | 0.0132 [0.0072, 0.0195] | languages (narrow) | [-0.0106, 0.0370] | True |
| A2 reduced | kappa (log K) | all ladders | ii | -0.0023 [-0.0045, -0.0002] | languages (narrow) | [-0.0067, 0.0024] | True |
| A2 reduced | a (log N) | all ladders | ii | 0.0715 [0.0676, 0.0760] | languages (narrow) | [0.0555, 0.0875] | True |
| A2 reduced | b (log D) | all ladders | ii | 0.0552 [0.0522, 0.0583] | languages (narrow) | [0.0479, 0.0618] | True |
| A2 reduced | a - b | all ladders | ii | 0.0163 [0.0106, 0.0222] | languages (narrow) | [-0.0011, 0.0337] | True |
| A2 reduced | kappa (log K) | all ladders | ii-i | 0.0002 [-0.0002, 0.0006] | languages (narrow) | [-0.0005, 0.0010] | True |
| A2 reduced | a (log N) | all ladders | ii-i | 0.0017 [0.0011, 0.0022] | languages (narrow) | [-0.0035, 0.0069] | True |
| A2 reduced | b (log D) | all ladders | ii-i | -0.0014 [-0.0018, -0.0010] | languages (narrow) | [-0.0033, 0.0005] | True |
| A2 reduced | a - b | all ladders | ii-i | 0.0031 [0.0022, 0.0040] | languages (narrow) | [-0.0040, 0.0102] | True |
| A2 reduced | R2(N): hold out 1.7B: RMSE with K minus without (pp) | deep | i | -0.0081 [-0.0178, 0.0004] | test languages (fits fixed) |  | True |
| A2 reduced | R2(M): fit A, predict the other builds: RMSE with K minus without (pp) | deep | i | -0.0187 [-0.1023, 0.0627] | test languages (fits fixed) |  | True |
| A2 reduced | 3B from the 90M-1.7B fit: RMSE with K minus without (pp) | deep | i | 0.0208 [0.0009, 0.0434] | test languages (fits fixed) |  | True |
| A2 reduced | R2(N): hold out 1.7B: RMSE with K minus without (pp) | deep+shallow | i | -0.0064 [-0.0133, -0.0001] | test languages (fits fixed) |  | False |
| A2 reduced | R2(M): fit A, predict the other builds: RMSE with K minus without (pp) | deep+shallow | i | 0.0223 [-0.1111, 0.1255] | test languages (fits fixed) |  | True |
| A2 reduced | 3B from the 90M-1.7B fit: RMSE with K minus without (pp) | deep+shallow | i | 0.0073 [-0.0093, 0.0258] | test languages (fits fixed) |  | False |
| A2 reduced | R2(N): hold out 1.7B: RMSE with K minus without (pp) | deep+swiglu | i | -0.0067 [-0.0142, -0.0003] | test languages (fits fixed) |  | False |
| A2 reduced | R2(M): fit A, predict the other builds: RMSE with K minus without (pp) | deep+swiglu | i | -0.0083 [-0.0828, 0.0690] | test languages (fits fixed) |  | True |
| A2 reduced | 3B from the 90M-1.7B fit: RMSE with K minus without (pp) | deep+swiglu | i | 0.0207 [0.0000, 0.0418] | test languages (fits fixed) |  | True |
| A2 reduced | R2(N): hold out 1.7B: RMSE with K minus without (pp) | deep+muon | i | -0.0059 [-0.0124, -0.0004] | test languages (fits fixed) |  | False |
| A2 reduced | R2(M): fit A, predict the other builds: RMSE with K minus without (pp) | deep+muon | i | 0.0009 [-0.0636, 0.0589] | test languages (fits fixed) |  | True |
| A2 reduced | 3B from the 90M-1.7B fit: RMSE with K minus without (pp) | deep+muon | i | 0.0195 [0.0033, 0.0387] | test languages (fits fixed) |  | True |
| A2 reduced | R2(N): hold out 1.7B: RMSE with K minus without (pp) | deep+swiglu+muon | i | -0.0051 [-0.0100, -0.0006] | test languages (fits fixed) |  | False |
| A2 reduced | R2(M): fit A, predict the other builds: RMSE with K minus without (pp) | deep+swiglu+muon | i | 0.0063 [-0.0619, 0.0635] | test languages (fits fixed) |  | True |
| A2 reduced | 3B from the 90M-1.7B fit: RMSE with K minus without (pp) | deep+swiglu+muon | i | 0.0194 [0.0030, 0.0367] | test languages (fits fixed) |  | True |
| A2 reduced | R2(N): hold out 1.7B: RMSE with K minus without (pp) | all ladders | i | -0.0048 [-0.0097, -0.0002] | test languages (fits fixed) |  | False |
| A2 reduced | R2(M): fit A, predict the other builds: RMSE with K minus without (pp) | all ladders | i | 0.0288 [-0.0727, 0.1330] | test languages (fits fixed) |  | True |
| A2 reduced | 3B from the 90M-1.7B fit: RMSE with K minus without (pp) | all ladders | i | 0.0095 [-0.0038, 0.0236] | test languages (fits fixed) |  | False |
| A3 | English exponent per doubling of L | deep | i | 0.0003 [-0.0007, 0.0012] | series + seed noise (descriptive) |  | True |
| A3 | English exponent per doubling of L | deep | ii | 0.0005 [-0.0003, 0.0012] | series + seed noise (descriptive) |  | True |
| A3 | English exponent per doubling of L | deep | ii-i | 0.0002 [-0.0004, 0.0007] | series + seed noise (descriptive) |  | True |
| A3 | non-English exponent per doubling of L | deep | i | 0.0014 [-0.0002, 0.0028] | languages + seed noise |  | True |
| A3 | non-English exponent per doubling of L | deep | ii | 0.0016 [0.0003, 0.0027] | languages + seed noise |  | True |
| A3 | non-English exponent per doubling of L | deep | ii-i | 0.0002 [-0.0007, 0.0011] | languages + seed noise |  | True |
| A3 | English exponent per doubling of L | deep+shallow | i | 0.0002 [-0.0003, 0.0008] | series + seed noise (descriptive) |  | True |
| A3 | English exponent per doubling of L | deep+shallow | ii | 0.0003 [-0.0003, 0.0009] | series + seed noise (descriptive) |  | True |
| A3 | English exponent per doubling of L | deep+shallow | ii-i | 0.0001 [-0.0001, 0.0004] | series + seed noise (descriptive) |  | True |
| A3 | non-English exponent per doubling of L | deep+shallow | i | 0.0014 [0.0002, 0.0025] | languages + seed noise |  | False |
| A3 | non-English exponent per doubling of L | deep+shallow | ii | 0.0015 [0.0004, 0.0024] | languages + seed noise |  | True |
| A3 | non-English exponent per doubling of L | deep+shallow | ii-i | 0.0001 [-0.0004, 0.0005] | languages + seed noise |  | True |
| A3 | English exponent per doubling of L | deep+swiglu | i | 0.0004 [-0.0004, 0.0014] | series + seed noise (descriptive) |  | True |
| A3 | English exponent per doubling of L | deep+swiglu | ii | 0.0006 [-0.0002, 0.0014] | series + seed noise (descriptive) |  | True |
| A3 | English exponent per doubling of L | deep+swiglu | ii-i | 0.0002 [-0.0002, 0.0005] | series + seed noise (descriptive) |  | True |
| A3 | non-English exponent per doubling of L | deep+swiglu | i | 0.0017 [0.0003, 0.0030] | languages + seed noise |  | False |
| A3 | non-English exponent per doubling of L | deep+swiglu | ii | 0.0018 [0.0007, 0.0029] | languages + seed noise |  | True |
| A3 | non-English exponent per doubling of L | deep+swiglu | ii-i | 0.0001 [-0.0006, 0.0008] | languages + seed noise |  | True |
| A3 | English exponent per doubling of L | deep+muon | i | 0.0003 [-0.0006, 0.0011] | series + seed noise (descriptive) |  | True |
| A3 | English exponent per doubling of L | deep+muon | ii | 0.0005 [-0.0004, 0.0012] | series + seed noise (descriptive) |  | True |
| A3 | English exponent per doubling of L | deep+muon | ii-i | 0.0002 [-0.0002, 0.0005] | series + seed noise (descriptive) |  | True |
| A3 | non-English exponent per doubling of L | deep+muon | i | 0.0015 [0.0001, 0.0027] | languages + seed noise |  | False |
| A3 | non-English exponent per doubling of L | deep+muon | ii | 0.0016 [0.0004, 0.0026] | languages + seed noise |  | True |
| A3 | non-English exponent per doubling of L | deep+muon | ii-i | 0.0001 [-0.0005, 0.0009] | languages + seed noise |  | True |
| A3 | English exponent per doubling of L | deep+swiglu+muon | i | 0.0004 [-0.0003, 0.0010] | series + seed noise (descriptive) |  | True |
| A3 | English exponent per doubling of L | deep+swiglu+muon | ii | 0.0005 [-0.0003, 0.0011] | series + seed noise (descriptive) |  | True |
| A3 | English exponent per doubling of L | deep+swiglu+muon | ii-i | 0.0001 [-0.0002, 0.0004] | series + seed noise (descriptive) |  | True |
| A3 | non-English exponent per doubling of L | deep+swiglu+muon | i | 0.0017 [0.0005, 0.0028] | languages + seed noise |  | False |
| A3 | non-English exponent per doubling of L | deep+swiglu+muon | ii | 0.0018 [0.0007, 0.0028] | languages + seed noise |  | True |
| A3 | non-English exponent per doubling of L | deep+swiglu+muon | ii-i | 0.0001 [-0.0004, 0.0006] | languages + seed noise |  | True |
| A3 | English exponent per doubling of L | all ladders | i | 0.0002 [-0.0003, 0.0008] | series + seed noise (descriptive) |  | True |
| A3 | English exponent per doubling of L | all ladders | ii | 0.0003 [-0.0003, 0.0008] | series + seed noise (descriptive) |  | True |
| A3 | English exponent per doubling of L | all ladders | ii-i | 0.0001 [-0.0001, 0.0003] | series + seed noise (descriptive) |  | True |
| A3 | non-English exponent per doubling of L | all ladders | i | 0.0016 [0.0006, 0.0025] | languages + seed noise |  | False |
| A3 | non-English exponent per doubling of L | all ladders | ii | 0.0017 [0.0008, 0.0025] | languages + seed noise |  | True |
| A3 | non-English exponent per doubling of L | all ladders | ii-i | 0.0001 [-0.0003, 0.0004] | languages + seed noise |  | True |
<!-- END auto:atlas-populations -->

Key findings
- **Adding shallow, swiglu or muon cells changes no synthesis verdict.** English's K elasticity stays near zero. On the
  language bootstrap, the one interval every population has, Eq. 7's φ stays positive and ψ negative in (i) and (ii)
  in every population, and κ stays slightly negative. Those language intervals are narrow: on deep, 10 of the 21 A2
  rows whose language interval excludes 0 include it on the wide interval (φ, ψ and κ in (i) among them), so agreement
  across populations on the language bootstrap does not make φ > 0 or ψ < 0 robust. Eq. 7's held-out R² stays close to
  deep's on every test (table).
- **The nine rows that move are borderline calls, not reversals.** Five are the non-English A3 slope per doubling of L
  in (i): deep's interval reaches 0 by 0.0002, while every pooled population, with more series, sits above 0. Two are
  A1's φ in all ladders, whose lower end clears 0 by under 0.0001. One is a (ii) − (i) shift of A1's α with muon, whose
  lower end clears 0 by 0.000003, and one a (ii) − (i) shift of ψ in deep+shallow, whose upper end reaches 0 by 0.0001.
  None changes a sign.
- **The held-out K effects are listed but not counted.** Their intervals hold both fits fixed, and every one that moves
  across 0 ends within 0.01 of a point of it (block).

Follow-ups
- A size jackknife and a cell bootstrap on the robustness populations' Eq. 7, as on deep (the deep run shows the
  language intervals are too narrow for every exponent and the a − b contrast).

Next: the [synthesis](#synthesis) reads every ATLAS claim off the deep rows.

## Synthesis

One row per ATLAS claim (`a5_synthesis.csv`). The verdict follows a stated rule (`atlas.py::verdict`):
- a value claim is *consistent* if our interval holds ATLAS's value and excludes 0, *inconclusive* if it holds both
  (it cannot tell ATLAS's value from no effect), *same sign, other magnitude* if it excludes the value on the same side
  of 0, and *inconsistent* otherwise;
- a sign claim is *consistent* or *inconsistent* when the interval excludes 0 on that side or on the other, and
  *inconclusive* otherwise;
- an A4 sign claim needs the language-clustered interval and the leave-one-script-out jackknife to exclude 0 on the
  same side, a leave-one-script-out range that does not cross 0, and a Holm-adjusted p < 0.05 across the seven A4
  claims (each claim's p is the largest over both intervals and both estimators); a script whose removal leaves less
  than half the estimate is named ("driven by"). The caveat gives the (ii) verdict on the same rule (Bonferroni);
- where OLS and Huber both test a claim (A4), the weaker of the two verdicts stands;
- φ is read in the AIC-preferred language-scale form; ATLAS's printed form, which the data reject, is in the caveat;
- ψ's value is not separately identified (φ̂ and ψ̂ correlate at about −0.94 over cell draws), so its row gives the
  sign verdict and the joint check of ATLAS's (φ, ψ) pair (Mahalanobis² with the cell-bootstrap covariance, the
  widest, cut 5.99; the language-bootstrap distance and the profile LR are in the A2 block);
- *not testable (different contrast)* and *not the same comparison* mark rows where our number answers a different
  question than ATLAS's claim: a within-multilingual contrast for a monolingual one, a local total-loss slope for a
  reducible-loss exponent, or Eq. 7 against its K-free form for ATLAS's full law against its baselines.

<!-- BEGIN auto:atlas-synthesis (atlas.py --pool predictivity_seeds) -->
| ATLAS claim | ATLAS | our test | ours [95 %] (range in parentheses) | verdict | caveat |
|---|---|---|---|---|---|
| curse: more languages raise the loss at fixed own data | Eq. 7 with phi = 0.11 > 0 | A1: d log BPB / d log K of English at fixed English tokens (deep, A); sign only | 0.001386 [-0.001648, 0.004194] | inconclusive | E pins at 0 in 100 % of the draws, so this is the elasticity of the total English loss in K (comparable with the reduced form's kappa), not ATLAS's phi on the capacity term; our English share is fixed at 50 % |
| curse: capacity term grows with K | phi = 0.11 | A2: phi in Eq. 7 with language scale (AIC-preferred), non-English (deep); wide interval | 0.04416 [-0.001783, 0.1242] | inconclusive (holds 0 and ATLAS's value) | language bootstrap [0.025, 0.065], size jackknife [0.030, 0.058], cell bootstrap [-0.002, 0.124]; ATLAS's printed form (shared A, B), which the data reject (in-sample RMSE 4.55 % against 1.56 %), gives 0.116 [0.029, 0.213] (consistent); phi > 0 holds on the language bootstrap [0.025, 0.065] but not on the wide interval. phi trades off against beta along a ridge (a2_eq7_profile.csv, beta pinned); jointly, ATLAS's (phi, psi) = (0.11, -0.04) is outside our uncertainty (Mahalanobis^2 58 with the cell-bootstrap covariance, the widest; 95 % cut 5.99; the language bootstrap and the profile LR with both pinned, 340, ignore the within-language correlation and overstate it): phi and psi correlate at -0.94 over cell draws, so psi holds -0.04 only where phi is far below 0.11; the net K effect at fixed N and D is the reduced form's kappa |
| extra languages help the data term | psi = -0.04 | A2: psi in Eq. 7 with language scale, non-English (deep); wide interval | -0.05856 [-0.1444, 0.01987] | sign inconclusive (ATLAS: psi < 0); the value is not separately identified, and the joint (phi, psi) is inconsistent | language bootstrap [-0.094, -0.028], size jackknife [-0.095, -0.022], cell bootstrap [-0.144, 0.020]; the interval alone holds -0.04 (11.6 % of language draws lie above it), but jointly, ATLAS's (phi, psi) = (0.11, -0.04) is outside our uncertainty (Mahalanobis^2 58 with the cell-bootstrap covariance, the widest; 95 % cut 5.99; the language bootstrap and the profile LR with both pinned, 340, ignore the within-language correlation and overstate it): phi and psi correlate at -0.94 over cell draws, so psi holds -0.04 only where phi is far below 0.11; ii: consistent sign (-0.067, wide [-0.140, -0.000]); i (L2 <= 1 epoch): inconclusive sign (-0.058, wide [-0.146, 0.022]); i (shared A, B): inconclusive sign (-0.100, wide [-0.177, 0.019]); per-language D falls as K grows by design, so psi is read off the T and list variation |
| the K penalty declines for larger models | Fig. 4 | A1: English penalty vs L2, % per decade of N | -0.3208 [-0.6449, 0.00603] | inconclusive | six sizes (case bootstrap, approximate); seed-noise SD of this slope 0.22 |
| model size beats data at the margin | |dS/dlog N| > |dS/dlog D| | A2 reduced form: a - b (deep); wide interval | 0.01358 [-0.01403, 0.04119] | inconclusive | language bootstrap [0.007, 0.019], size jackknife [-0.014, 0.041], cell bootstrap [-0.006, 0.033]; our a - b compares loss elasticities in N and in the language's own D, not ATLAS's derivative of the multilinguality penalty in total data; log N and log D correlate strongly within a language |
| multilingual training taxes English at equal compute (level) | Unimax frontier above monolingual (Sec. 3, Fig. 1); its 'most pronounced for English' is not tested (English only here) | A1: English BPB at L2 vs L1, same size and budget (mean; min to max over the six sizes, not an interval) | 4.277 (3.759 to 4.642) | consistent | 11-44 sqrt2 seed SDs at every size; like ATLAS's contrast it halves English's tokens; the gap shrinks with size (-0.69 [-1.42, -0.08] pp per decade) |
| multilingual training lowers the exponent (English) | 0.41 mono vs 0.16 Unimax for English (Table C.1; 0.41 is the monolingual-vocab run, the same-vocab contrast is 0.63, E 0.83, to 0.16) | A3: English local log-log slope, mean over L >= 2 minus L1 (descriptive) | 0.003999 [0.0005803, 0.007189] | not the same comparison | ATLAS's exponents are reducible-loss exponents of offset fits (E 0.67 mono, 0.83 mono on the multilingual vocab, 0.00 Unimax); ours are local total-loss slopes (E = 0), and the sign of a total-slope contrast does not follow from a reducible-exponent contrast. Observed: our English slope rises slightly from L1 to L >= 2 (3.2 seed-noise SDs of the difference; size jackknife [0.0003, 0.0077]), so our English gap shrinks with size; L1 also doubles English tokens; six sizes |
| multilingual training lowers the exponent | Table C.1 | A3: non-English exponent per doubling of L (deep) | 0.001417 [-0.0001967, 0.002779] | not testable (different contrast) | ATLAS contrasts monolingual with multilingual runs and we have no monolingual non-English runs; ours is within multilingual runs, within language, and a language's own share falls as L grows |
| same-script data transfers more | -0.23 vs -0.39 (shared vs not) | A4: same-script share, vs L1, OLS; language-clustered interval shown (Huber beside it) | -19.69 [-26.33, -13.25] | inconclusive | needs the language-clustered interval and the leave-one-script-out jackknife [-52.4, 13.1] to agree, and Holm over the 7 A4 claims (p 0.912); leaving one script out gives -26.6 to -8.3 (Cyrl out: -8.3); Huber -16.5, language-clustered [-22.6, -10.9], script jackknife [-53.9, 20.8]; the script share varies in 5 scripts; cell fixed effects; Latin targets also share English's script |
| same-script data transfers more | -0.23 vs -0.39 | A4: same-script share, scheme B vs A (paired), OLS; language-clustered interval shown (Huber beside it) | -8.184 [-17.26, 2.385] | inconclusive | needs the language-clustered interval and the leave-one-script-out jackknife [-46.2, 29.8] to agree, and Holm over the 7 A4 claims (p 0.912); leaving one script out gives -10.0 to 8.4 (Latn out: 8.4); Huber -4.8, language-clustered [-7.8, -2.6], script jackknife [-13.2, 3.5]; the script share varies in 5 scripts; (ii) with 3B: -8.6, language-clustered [-17.5, 1.7], script jackknife [-44.2, 27.0], Bonferroni p 1.000: inconclusive; only the list changes between the two cells |
| same-family data transfers more | Sec. 4 | A4: same top-level-family share, vs L1, OLS; language-clustered interval shown | 6.251 [-3.412, 15] | inconclusive | needs the language-clustered interval and the leave-one-script-out jackknife [-1.0, 13.5] to agree, and Holm over the 7 A4 claims (p 0.912); leaving one script out gives 3.3 to 7.1 (Tibt out: 3.3); the script share varies in 5 scripts; top-level family is coarse (Indo-European holds most rows) and collinear with Latin script |
| same-family data transfers more | Sec. 4 | A4: same top-level-family share, scheme B vs A (paired), OLS; language-clustered interval shown | 17.21 [-5.416, 43.65] | inconclusive | needs the language-clustered interval and the leave-one-script-out jackknife [1.4, 33.0] to agree, and Holm over the 7 A4 claims (p 0.760); leaving one script out gives 13.6 to 21.1 (Latn out: 21.1); the script share varies in 5 scripts; (ii) with 3B: 14.7, language-clustered [-7.3, 40.6], script jackknife [-1.4, 30.9], Bonferroni p 1.000: inconclusive; top-level family is coarse (Indo-European holds most rows) and collinear with Latin script |
| same-family data transfers more | Sec. 4 | A4: same-genus share given script, vs L1, OLS; language-clustered interval shown (Huber beside it) | -13.36 [-21.84, -7.966] | inconclusive | needs the language-clustered interval and the leave-one-script-out jackknife [-29.0, 2.3] to agree, and Holm over the 7 A4 claims (p 0.662); leaving one script out gives -19.4 to -9.2 (Latn out: -19.4); Huber -11.1, language-clustered [-23.1, -7.3], script jackknife [-25.3, 3.0]; the script share varies in 5 scripts; genus from languages.json; targets without one are left out |
| same-family data transfers more | Sec. 4 | A4: same-genus share given script, scheme B vs A (paired), OLS; language-clustered interval shown (Huber beside it) | -32.56 [-49.96, -8.581] | inconclusive | needs the language-clustered interval and the leave-one-script-out jackknife [-50.6, -14.5] to agree, and Holm over the 7 A4 claims (p 0.140); leaving one script out gives -34.5 to -24.1 (Latn out: -24.1); Huber -28.5, language-clustered [-44.9, -3.4], script jackknife [-47.1, -9.8]; the script share varies in 5 scripts; (ii) with 3B: -33.3, language-clustered [-50.1, -9.1], script jackknife [-49.2, -17.3], Bonferroni p 0.154: inconclusive; genus from languages.json; targets without one are left out |
| larger models transfer more | App. C.2 | A4: same-script share x log10 N, vs L1, OLS; language-clustered interval shown | -3.488 [-8.731, 2.197] | inconclusive | needs the language-clustered interval and the leave-one-script-out jackknife [-12.2, 5.2] to agree, and Holm over the 7 A4 claims (p 0.912); leaving one script out gives -5.6 to -0.7 (Cyrl out: -0.7); the script share varies in 5 scripts; six sizes, 18x span |
| English is the most frequent top-5 transfer source (19 of 30 targets, Sec. 4) |  |  |  | not testable | English is half of every cell's data, so it is never absent to measure its transfer |
| monolingual scaling curves are nearly parallel across languages (Fig. 1) |  |  |  | not testable | no monolingual non-English runs |
| the ATLAS law predicts held-out sizes better than baselines (Table 1) | R2(N) -0.99 (Chinchilla), -0.65 (MSL) vs 0.89: gain +1.88 / +1.54 (the > 0.3 of the text is in-sample R2, 0.98 vs 0.64 / 0.67) | A2: Eq. 7 minus Chinchilla (phi = psi = 0), held-out sizes, RMSE of log BPB (pp) | -0.05312 [-0.1051, -0.002119] | not the same comparison | R2 gain +0.0004; ATLAS's gain is its full law (Eq. 1-3, with D_eff and transfer) against Chinchilla and MSL baselines, not Eq. 7 against phi = psi = 0; interval: test-sample bootstrap over languages with both fits held fixed (no fit uncertainty, one realisation of the held-out rung) |
| the ATLAS law predicts held-out mixtures better than baselines (Table 1) | R2(M) 0.61 (Chinchilla), 0.70 (MSL) vs 0.82: gain +0.21 / +0.12 | A2: Eq. 7 minus Chinchilla (phi = psi = 0), held-out mixtures, RMSE of log BPB (pp) | 4.001 [3.318, 4.737] | not the same comparison | R2 gain -0.0383; ATLAS's gain is its full law (Eq. 1-3, with D_eff and transfer) against Chinchilla and MSL baselines, not Eq. 7 against phi = psi = 0; interval: test-sample bootstrap over languages with both fits held fixed (no fit uncertainty, one realisation of the held-out rung) |
| pretrain-vs-finetune crossover (Sec. 6) |  |  |  | not testable | no finetuning runs |
| fitted tau-weighted D_eff (Eq. 1-3) |  |  |  | not testable | no bilingual co-training grid to fit tau on |
| repetition saturation after many epochs (Eq. 3; Fig. 1, Hindi and Swahili) |  |  |  | not testable | our maximum is ES at 1.7B, 3.50 epochs |
| transfer asymmetry (r = -0.11) |  |  |  | not testable | needs A->B and B->A runs; no language pair is trained alone in both directions |
<!-- END auto:atlas-synthesis -->

## Limitations

- Six sizes and an 18× span in non-embedding N (32× with 3B; deep, from `configs/models.json`).
  Single-series offsets are not identified, so those exponents are local slopes.
- K and the per-language data are coupled by design: a fixed English share, and a temperature over a nested list. Eq. 7
  separates φ and ψ only through the T and list variation, and they remain strongly anti-correlated.
- English BPB is measured on DCLM text, so the FWEB and DCLMP L1 builds (other English data) are left out of A3's
  English series, and they enter no other analysis.
- The robustness populations draw 200 Eq. 7 bootstrap samples, and the per-language fits draw 100 (their Holm tests
  are approximate profile likelihood ratios instead). The size jackknife runs on deep only.
- The A4 script effect rests on five scripts whose share varies; the leave-one-script-out jackknife is itself an
  approximation with so few informative clusters.
- The A2 residuals carry a shared component per rung (350M sits above the fitted surface) and, larger still, one per
  cell, so language-only intervals are anti-conservative; the wide interval (with the size jackknife and the cell
  bootstrap) is the correction, an approximation with six rungs and 78 deep 90M–1.7B cells. The cell bootstrap of the
  deep Eq. 7 draws 200 samples.
- The 3B rung is one realisation; the (ii) − (i) claims are conditional on it (3B section).
- **Not testable here**: the pretrain-vs-finetune crossover (no finetuning runs), ATLAS's fitted τ-weighted D_eff (no
  bilingual co-training grid), the repetition saturation ATLAS sees after many epochs (Eq. 3; the Hindi and Swahili
  curves of its Fig. 1; it prints no epoch threshold; our maximum is ES at 1.7B, synthesis table), and transfer
  asymmetry.
- The local token shares for AT3 and scheme B are an unvalidated reconstruction (Methodology).
- The snapshot date is the file time the fetch stamps on `ladder_report.md`; the report's files carry no date in their
  contents, so a copied cache would show the copy's date.

Regenerate: `python analysis/rq15_atlas_comparison/atlas.py --pool predictivity_seeds` from `src/signal-and-noise`
(run by `run_all_predictivity.sh` after rq06; `--out-dir` and `--cache` are for iteration and leave this README alone).
