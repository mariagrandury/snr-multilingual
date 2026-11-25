# Plan: answering the three ARR reviews

Reviews: [arr-review-01.md](arr-review-01.md) (Uas1), [arr-review-02.md](arr-review-02.md) (LHi5),
[arr-review-03.md](arr-review-03.md) (z9kP). Answers go to `arr-review-0i-answer.md`.

Starting point: the auto-review work of [arr_review_auto_fixes.md](arr_review_auto_fixes.md) (commit `04c05c24`),
whose scripts (`auto_*.py`) and outputs (`<rq>/pretraining/predictivity/arr/`) are reused, not redone.
All numbers come from the local ladder report the submission used (`data/ladder-report/ladder_report.csv`).

New scripts are named `review_*.py` and write to `<rq>/pretraining/predictivity/review/`, so they cannot be
confused with the auto-review outputs. Each reuses the shared layer (`analysis/utils.py`: `ladder_frame`, `finals`,
`design_axes`, `pair_sets`, `pair_agreement`, `bootstrap_band`; `grids.base` clusters; the committed gate mask) and
follows `analysis/RULES.md`: trained languages only, the above-chance gate at the proxy and at 1.7B, ≥ 3 pairs per
decision, seed 1904 for decisions (replicate seeds only for noise), proxies 90M–1B against the 1.7B reference.

## 1. The points, grouped

| # | Point | Reviewers | Type |
|---|---|---|---|
| A | DA counts a near-tie and a large reversal the same; how much performance does a wrong proxy decision cost (regret)? | Uas1 W1, z9kP Q2 | new analysis |
| B | How much of the low agreement is noise in the single-seed reference? | LHi5 W1 | extend the auto-review analysis |
| C | English-only control: do the surrogates fail on English too, on the same ladder? | LHi5 W2 | new analysis |
| D | Do the patterns hold beyond 1.7B/3B and under other recipes (fixed 50 % English, shared recipe)? | Uas1 W2, z9kP main + Q1 | new analysis + argument |
| E | Which 3B configurations were trained (Table 3 vs App. E.6)? | Uas1 W3 | check + text fix (already fixed in Table 3) |
| F | A systematic check that the LLM reformulation preserves meaning across languages | Uas1 comment | new analysis on the per-item store |
| G | Sensitivity to benchmark coverage, in particular for low-resource languages | z9kP Q3 | new analysis, extends `auto_decision_guide` tiers |
| H | "Full results are in Figure 7 and" unfinished (L381–382) | LHi5 | check: the submitted PDF reads "Full results are in Figure 7." |
| I | Reproducibility / datasets / software scores (Uas1 2/1/2, z9kP 3/1/1) | Uas1, z9kP | text: what is released, when, where |

## 2. Analyses

### A. Regret of proxy decisions — `rq02_decision_accuracy/review_regret.py`

Question: when the proxy picks the wrong side of a design pair, how much does the reference lose?

- **Per decision.** For each task, design pair and proxy size: the proxy picks the variant with the better
  score; regret = |Δ_ref| if the reference prefers the other one, else 0, in the reference's own units
  (accuracy points; bBPB and BPB in % of the mean).
- **Normalised.** Regret / mean |Δ_ref| over the same decisions = the share of the available gain lost.
  Random choice loses 0.5 of it, an oracle 0. Equivalent: |Δ_ref|-weighted DA (= 1 − share lost), which
  answers "minor vs major reversals" directly. Report beside plain DA.
- **In noise units.** Regret divided by the reference seed SD (from the auto-review seed table); share of
  decisions that are *costly reversals* (wrong and |Δ_ref| > 2√2 s) vs wrong but within seed noise.
- **What a developer does.** (i) choose between two configurations by the *mean over all tasks* of a
  benchmark (and over the whole suite), and read the regret on the reference's mean; (ii) choose the best of a
  decision set (configurations that differ only along one axis at fixed other axes, e.g. depth × activation ×
  optimizer at L8), regret = best reference score − reference score of the proxy's pick.
- **Readings.** Accuracy (gated), bBPB, per-language BPB; single-axis and multi-axis pairs; per proxy size; per
  design axis. 95 % cluster bootstrap over (benchmark, language) clusters and over design pairs.
- **Expected use.** Answers Uas1 W1 and z9kP Q2 with numbers ("choosing with a 350M proxy loses x % of the
  attainable gain, y accuracy points on average; z % of wrong decisions are within seed noise").

### B. Reference noise — `rq02_decisive_pairs/review_reference_noise.py`

Reuse `auto_reference_noise.py` (seed SD from replicate seeds, z per pair, test-retest, Φ(m) bounds, DA by z bin)
and `rq10_size_generalisation/reference_choice.py` (1B seeds as references). Add:

- **Decomposition of the shortfall.** 1 − DA_observed = (1 − oracle bound) [reference noise alone] +
  (oracle bound − DA_observed) [everything else: scale change, proxy noise]. Per scoring and proxy size, with
  intervals.
- **Direct test with a three-seed reference.** Where the 1B has three seeds: DA of the 90M–600M proxies
  against (i) one 1B seed and (ii) the mean of the three 1B seeds (noise ÷ √3). If reference noise drove the
  low DA, (ii) should be markedly higher. Same with three-seed proxies where they exist (175M, 600M).
- **DA restricted to decisive pairs** (|Δ_ref| > k·√2 s, k = 1, 2, 3) with the number of pairs kept, and the
  same for the regret of A (a reversal on a decisive pair is what costs).
- **Expected use.** States how much of the gap noise explains, and that the conclusion (accuracy far below
  BPB; no size trend) survives on decisive pairs.

### C. English-only control for the surrogates — `rq04_surrogates/review_english_surrogates.py`

Reuse the surrogate tables of Figure 4 (`rq04_surrogates/analyze.py` outputs; `auto_surrogates.long_frame`,
`boot_rho`) and `rq13_english_only` (English cells, `allenai_snr.py`, DataDecide comparison).

- **English tasks on the same ladder.** Spearman ρ of each surrogate (relative-std SNR, early-checkpoint
  agreement, scaling-fit R², signal, margin) with DA-size, on English tasks only vs non-English tasks only,
  per proxy size, per scoring, with a cluster bootstrap and a size-matched subsample of non-English tasks
  (equal n) so the comparison is not about sample size.
- **English-only models.** The same on the K = 1 configurations alone (deep, shallow, DCLM, FineWeb), where
  the pairs allow (≥ 3 pairs), as the closest analogue of a monolingual ladder.
- **Against the monolingual literature.** Where `rq13`/`rq07` hold Heineman et al.'s English numbers, put ours
  next to them.
- **Expected use.** If English correlations are as weak as non-English ones, the cause is the setup (single
  seeds, few pairs, small reference), not multilinguality, and the claim "do not transfer to our multilingual
  ladder" must be narrowed; say so in the answer. If English is clearly stronger, the claim is supported.

### D. Beyond the reference scale — `rq10_size_generalisation/review_scale_trend.py`

Nothing can be measured above 3B; the answer is the trend inside the ladder plus the 3B check.

- **DA for every proxy → reference size pair** (proxy p < reference r, r ∈ {350M, 600M, 1B, 1.7B} on all
  configurations, and r = 3B on the six 3B configurations). Does DA at a fixed size ratio rise when the
  reference grows (rankings stabilising with scale), or stay flat? Fit DA ~ log(r/p) + log r with a cluster
  bootstrap. Adjacent-rung agreement (p, r consecutive) as a function of size.
- **Effect size vs seed noise across size.** Median |Δ| of the design pairs divided by the seed SD at each
  size: are decisions becoming more separable as models grow?
- **3B.** Reuse `rq10` (gate gains, DA against 3B vs 1.7B on the same decisions).
- **Recipe breadth.** Count which axes we vary (depth, activation, optimizer, language count, scheme,
  temperature, English corpus: DCLM-Edu / DCLM / FineWeb; the K = 1 runs are 100 % English) and how DA differs
  across them; the fixed 50 % English share is a stated limitation.
- **Expected use.** A bounded, data-backed statement: within 90M–3B agreement does (or does not) improve as
  the reference grows; we do not claim beyond 3B.

### E. 3B configurations

Check in the ladder report which 3B finals exist; expected: deep, seed 1904, scheme A at K ∈ {8, 15, 30, 50},
scheme B at K ∈ {8, 15} (six runs). Table 3 of the submission was wrong and is already corrected in the source
(`app_01_model_ladder.tex`).

### F. Does the LLM reformulation preserve meaning? — `rq00_task_reformulation/review_reformulation_consistency.py`

Systematic, every language, from the per-item store (`rq08_subset_selection/per_item_store/predictivity_schemes`:
`belebele`, `rf_belebele`, `rfgm_belebele`, `include_base_44`, `rf_include_base_44`, `rfgm_include_base_44`).

- **Item-level agreement with the programmatic version.** RF keeps the question and options verbatim, so it is
  the meaning-preserving reference. Per language, correlate item difficulty (mean correctness over the larger
  models) between RF and LLM-RF on the same `doc_id`; flag languages whose correlation is far below the others.
- **Cross-lingual consistency (Belebele is parallel).** For each item, its difficulty in one language against
  its mean difficulty in the other languages; compare this agreement for RF and LLM-RF. A rewrite that changed
  meaning in a language shows up as items whose difficulty departs from the item's cross-lingual mean.
- **Answer-key check.** Items that the strongest models answer right in RF but systematically wrong in LLM-RF
  (and the reverse), per language, as an upper bound on items whose rewrite changed the answer; compare with
  the 5–7 % estimated in the manual review.
- **Expected use.** Turns the six-language manual check into an every-language measurement.

### G. Benchmark coverage and low-resource languages — `rq02_decision_accuracy/review_coverage.py`

Reuse `auto_decision_guide` (tiers, dropouts, language averages).

- DA-size (accuracy, bBPB, BPB) by language resource tier (FineWeb-2 size) and by number of available tasks per
  language.
- Headline numbers recomputed on (i) high-resource languages only, (ii) low-resource only, (iii) leaving out one
  benchmark family at a time; how much they move.
- Per-language BPB covers all 50 languages regardless of benchmarks: its DA per tier is the coverage-free reading.

## 3. Process

1. Build shared caches of the ladder frame (`predictivity`, `predictivity_seeds` with the 3B rung) once.
2. Implement A, B, C, D (+E), F, G in parallel, one agent each, reusing the shared layer.
3. Review the code in a loop: independent reviewers read every new script for logic errors, population
   mismatches, leakage and RULES violations; fixes are applied and the scripts re-run until a round finds no
   substantive issue.
4. Write the three answers (`arr-review-01-answer.md`, `-02-`, `-03-`), straight to the point, every claim
   with its number, following `.claude-shared/skills/draft/AGENTS.md`; then independent agents check every
   number against the CSVs and the prose against the guidelines.
5. Nothing is committed.
