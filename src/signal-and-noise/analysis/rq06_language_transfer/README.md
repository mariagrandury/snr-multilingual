# Language transfer: does it generalize to languages we have not measured?

## Research question

> If a language's BPB is measured on only one or two small rungs, can the
> exponent pooled over the other languages predict its BPB at the reference
> size, also for languages the model never trained on? Does a design decision
> a proxy reads on its trained languages carry over to untrained ones? Which
> languages must a developer evaluate to recover the multilingual decision? This is the paper's language-transfer
> analysis
> ([`documents/paper/sections/04_analysis.tex`](../../../../documents/paper/sections/04_analysis.tex)).
> The folder also holds the detailed per-language BPB curves of every cell.

<!-- BEGIN auto:highlight (analyze.py --pool predictivity_seeds) -->
## Highlighted result

- **Trained languages (106 (L, language) cases).** One 90M rung plus the pooled exponent predicts the reference within 6.2 % (median). With every proxy rung, the median error is 4.9 % for the transferred exponent, 2.3 % for the language's own fit and 7.6 % for the largest proxy's BPB taken as is.
- **Never-trained languages (494 (L, language) cases).** One 90M rung plus the pooled exponent predicts the reference within 6.0 % (median). With every proxy rung, the median error is 3.8 % for the transferred exponent, 3.5 % for the language's own fit and 6.6 % for the largest proxy's BPB taken as is.
- **Pooled exponent α by L.** L1 0.087, L2 0.096, L8 0.090, L15 0.091, L30 0.102, L50 0.110.
<!-- END auto:highlight -->

## Experimental setup

**Setup.**
- **Measured.** We test whether the language-list decision, read on a language's BPB, carries over to languages the lists do not train.
- **Models and pairs.** We read the scheme A versus B decision at L ∈ {8, 15, 30} on single-axis pairs, on the seed-1904 runs and sizes 90M–1.7B.
- **Tasks.** The tasks are the per-language BPB of the 100 evaluation languages, grouped by whether both lists, one or neither trains them, and the untrained ones by whether a list trains their script. BPB has no chance level, so nothing is gated.
- **How.** DA-size compares the final checkpoint of each proxy (90M–1B) with that of the 1.7B run, and DA-ckpt the 1.7B run's checkpoints with its final one. Both are averaged over the three L.
- **Untrained relatives.** Per language family, we also measure how often tasks in untrained languages clear chance, against the English-only cell on the same tasks (figures: app_rq06_family_transfer, app_rq06_family_lift).

**Exponent transfer.** Per-language BPB of the plan grid (pool
`predictivity_seeds` cut to deep, data A, seed 1904) at the final checkpoint,
with proxies 90M–1B and reference 1.7B, at all
six L (1, 2, 8, 15, 30, 50). Each of the 100 validation languages is a series,
which gives 600 (L, language) cases: 106 trained (the language is in the
cell's FineWeb-2 list at that L, `launch_trainings.cell_fineweb_subsets`) and
494 never trained.

**Decision transfer.** The mono-axis interventions of the design-decisions
analysis (pool `predictivity_seeds`, reference 1.7B), read on the per-language
BPB of the 100 languages. Depth (deep vs shallow) is read at all six L. Scheme
A vs B is read at L1 (A vs DCLMP), L2 (A vs ZH) and L8–L30 (the list decision),
scheme A vs C at L1 (A vs FWEB) and L2 (A vs ES), temperature (T=1 vs T=3) at
L15–L50, and activation (xIELU vs SwiGLU) at L8–L30. The optimizer has no 1.7B
evaluation yet, so it has no row.

**Language panel.** Pool `predictivity`, seed 1904, 15–17 design variants of
every data build (105–136 multi-axis pairs per benchmark), gate `predictivity`,
no filter, reference 1.7B, and the eight L8 languages. The bBPB twins exist at
every checkpoint of every size since the 2026-10-07 refresh.

## Key figure

![The list decision by language group, by proxy size and by the reference's checkpoints](pretraining/predictivity_seeds/transfer_da_all_lines_mono_axis_paper.png)

Population: pool `predictivity_seeds`, the list decision (scheme A vs B on the L8, L15 and L30 lists, mono-axis pairs, reference 1.7B). Left: DA-size of the proxies 90M–1B at their final checkpoint. Right: DA-ckpt of the reference's own checkpoints at 10–90 % of its run. No gate or task filter (per-language BPB has no chance level), mean over the three L. The items are the 100 evaluation languages, grouped by what the two lists do with each. Per L there are 5–26 languages trained by both lists, 6–18 trained by one, 53–66 untrained with a trained script and 13–23 with an untrained script. Dotted line: 0.75.

**Key finding.** **The list decision does not transfer to untrained languages at a proxy's scale.** Languages whose script a list trains are read at 0.63 at 90M and at 0.72–0.73 at 175M–600M, and reach 0.81 only at 1B. Languages in unseen scripts are read at 0.42–0.73 and never reach 0.75. By contrast, the languages that the lists train are read at 0.77–1.00 (both lists) and 1.00 (one list).

GitHub: [transfer_da_all_lines_mono_axis_paper.png](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/transfer_da_all_lines_mono_axis_paper.png) · [transfer_da_all_lines_mono_axis_paper.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/transfer_da_all_lines_mono_axis_paper.csv). Every intervention by language count: [Per benchmark and per language](#per-benchmark-and-per-language).

<!-- BEGIN auto:cross-task-transfer (cross_task_transfer.py --pool predictivity) -->
## Cross-task transfer of the ranking

Pool `predictivity` (seed 1904, every data build), mono-axis pairs, ≥ 3 pairs per (task pair, size), each side gated (proxy task at the proxy size, target task at 1.7B), accuracy-scored parent tasks. Each cell is the DA-size of the proxy task's final ranking at a proxy size (y) against the target task's final ranking at 1.7B (x), averaged over 90M–1B. `trained` reads each family only on the languages it trains (rule 2). `all_languages` adds the scores of the scheme-A deep seed-1904 cells on every other language (and those of the scheme-B L8 deep cells at 350M–1B), rq06's one exception to rule 2. Regenerate with `python analysis/rq06_language_transfer/cross_task_transfer.py --pool predictivity`.

| population | filter | tasks | cells | diagonal | same benchmark, other language | other benchmark, same language | other benchmark and language | off-diagonal share ≥ 0.75 |
|---|---|---|---|---|---|---|---|---|
| trained | `above_chance` | 555 | 308025 | 0.51 | 0.48 | 0.48 | 0.47 | 0.04 |
| trained | `above_66_either` | 111 | 12321 | 0.63 | 0.60 | 0.59 | 0.53 | 0.15 |
| trained | `L8` | 175 | 30625 | 0.51 | 0.50 | 0.48 | 0.48 | 0.00 |
| trained | `hellaswag` | 26 | 676 | 0.68 | 0.61 | – | – | 0.23 |
| all_languages | `above_chance` | 873 | 762129 | 0.56 | 0.51 | 0.50 | 0.47 | 0.01 |
| all_languages | `above_66_either` | 111 | 12321 | 0.65 | 0.58 | 0.58 | 0.52 | 0.02 |
| all_languages | `L8` | 301 | 90601 | 0.55 | 0.52 | 0.49 | 0.45 | 0.00 |
| all_languages | `hellaswag` | 31 | 961 | 0.69 | 0.56 | – | – | 0.03 |

![HellaSwag, language against language](pretraining/predictivity/cross_task_da_size_by_language_hellaswag_all_languages_mono_axis.png)

![By benchmark, the rq2 tasks](pretraining/predictivity/cross_task_da_size_by_benchmark_above_66_either_mono_axis.png)

![By language, the rq2 tasks](pretraining/predictivity/cross_task_da_size_by_language_above_66_either_mono_axis.png)

The other maps (every filter, per task, per benchmark and per language, both populations) sit beside them as `cross_task_da_size_by_<task|benchmark|language>_<filter>[_all_languages]_mono_axis.png`.
<!-- END auto:cross-task-transfer -->

The earlier version of this reading is the decision-accuracy analysis's
[cross-task maps](../rq02_decision_accuracy/README.md#cross-task-predictability)
(`rq02_decision_accuracy/cross_task.py`, 2026-09-18), which draw the smallest
safe proxy size. This script reuses their pair-sign kernel but draws the DA
value, with the proxy on y and the target on x. Snapshot: the ladder report of
2026-10-10 04:31 (the `above_66_either` task list is rq02's table of the same
day).

Key findings (`cross_task_da_size_summary_mono_axis.csv`, the HellaSwag map's CSV):

- **Within one benchmark, the languages that a mixture trains together predict
  each other.** On HellaSwag (all languages), German, Spanish, French and Italian,
  the four European languages of the L8 list, predict each other's 1.7B ranking at
  0.81 on average (figure: app_rq06_cross_task_hellaswag), almost as well as each predicts itself (0.82).
- **English is a poor proxy for the other languages.** English HellaSwag ranks
  itself at 0.78 but the other languages at only 0.43 on average, and they rank
  it at 0.50. No other language predicts Basque, which no list trains (its
  column averages 0.46, at most 0.61).
- **Across benchmarks the transfer is weak.** On every task above chance (trained
  languages), the own-task diagonal averages 0.51 and the three off-diagonal kinds
  0.47–0.49. Only 4 % of the off-diagonal cells reach 0.75. On the rq2 tasks
  (`above_66_either`), the diagonal is 0.63, the same benchmark in another
  language 0.60, another benchmark in the same language 0.58, and a different
  benchmark in a different language 0.52.
- **A cell reads only the pairs that both tasks have.** Two cells can therefore
  average different decisions. In the all-languages maps, a language that no list
  trains is read on the scheme-A cells alone (pairs that move L). The trained
  HellaSwag map is noisier for the L30 and L50 languages, which few families
  train (few pairs, quantized values).

Follow-ups:

- The same HellaSwag map per proxy size, to see whether the L8 block already
  forms at 90M or only at 1B.
- The language map ordered by language family instead of resource rank, to test
  the block structure against the family reading below.

<!-- BEGIN auto:family-transfer (family_transfer.py --pool predictivity) -->
## Above chance on untrained languages, by language family

Pool `predictivity`, the gate's run-level verdicts (rule 1) at the final checkpoint, deep seed-1904 cells at L1, L2 and L8, accuracy-scored parent tasks of `auto` benchmarks (no probe candidates, `utils.auto_tasks`) in languages the cell does not train. Same family means that the language shares the top-level family or the subfamily (`configs/languages.json` `family`) of a trained non-English language. Untrained-language results exist for L1 A every size, L2 A every size, L8 A every size, L8 B every size, L2 ZH every size, L2 ES every size, and for none of L1 DCLMP, L1 FWEB. Left out: 0 languages without a family in languages.json. Regenerate with `python analysis/rq06_language_transfer/family_transfer.py --pool predictivity`.

![Above chance on untrained languages by family](pretraining/predictivity/above_chance_untrained_by_family.png)

![Lift over English only by subfamily](pretraining/predictivity/above_chance_untrained_lift_by_subfamily.png)

Numbers (generated):

- **L2 A, subfamily.** Share above chance, same family 90M 0.36, 175M 0.39, 350M 0.40, 600M 0.38, 1B 0.46, 1.7B 0.49. Other family 90M 0.36, 175M 0.38, 350M 0.39, 600M 0.41, 1B 0.45, 1.7B 0.49. Lift over L1 A on the same tasks: same family -0.01, +0.05, +0.03, -0.01, +0.08, +0.07, other family -0.03, -0.02, -0.01, -0.01, -0.01, -0.04.
- **L2 A, top-level family.** Share above chance, same family 90M 0.39, 175M 0.41, 350M 0.42, 600M 0.43, 1B 0.49, 1.7B 0.54. Other family 90M 0.31, 175M 0.33, 350M 0.35, 600M 0.37, 1B 0.40, 1.7B 0.42. Lift over L1 A on the same tasks: same family -0.01, +0.01, +0.01, -0.01, +0.00, -0.03, other family -0.05, -0.04, -0.03, -0.01, -0.00, -0.03.
- **L2 ES, subfamily.** Share above chance, same family 90M 0.43, 175M 0.46, 350M 0.48, 600M 0.60, 1B 0.63, 1.7B 0.74. Other family 90M 0.35, 175M 0.35, 350M 0.36, 600M 0.40, 1B 0.41, 1.7B 0.45. Lift over L1 A on the same tasks: same family +0.01, -0.01, +0.03, +0.12, +0.06, +0.07, other family -0.03, -0.03, -0.02, +0.01, -0.01, -0.04.
- **L2 ES, top-level family.** Share above chance, same family 90M 0.39, 175M 0.39, 350M 0.41, 600M 0.46, 1B 0.47, 1.7B 0.52. Other family 90M 0.32, 175M 0.32, 350M 0.33, 600M 0.38, 1B 0.40, 1.7B 0.42. Lift over L1 A on the same tasks: same family -0.01, -0.01, +0.01, +0.03, +0.01, -0.03, other family -0.04, -0.05, -0.04, +0.00, -0.01, -0.03.
- **L2 ZH, subfamily.** Share above chance, same family 90M 0.00, 175M 0.00, 350M 0.00, 600M 1.00, 1B 0.00, 1.7B 0.00. Other family 90M 0.34, 175M 0.35, 350M 0.37, 600M 0.40, 1B 0.44, 1.7B 0.47. Lift over L1 A on the same tasks: same family +0.00, -1.00, +0.00, +1.00, +0.00, +0.00, other family -0.04, -0.04, -0.03, -0.01, -0.01, -0.05.
- **L2 ZH, top-level family.** Share above chance, same family 90M 0.00, 175M 0.00, 350M 0.00, 600M 0.17, 1B 0.17, 1.7B 0.00. Other family 90M 0.34, 175M 0.36, 350M 0.37, 600M 0.40, 1B 0.44, 1.7B 0.47. Lift over L1 A on the same tasks: same family +0.00, -0.17, +0.00, +0.00, +0.00, -0.33, other family -0.04, -0.04, -0.03, -0.01, -0.01, -0.05.
- **L8 A, subfamily.** Share above chance, same family 90M 0.39, 175M 0.43, 350M 0.41, 600M 0.48, 1B 0.54, 1.7B 0.60. Other family 90M 0.33, 175M 0.38, 350M 0.38, 600M 0.35, 1B 0.41, 1.7B 0.43. Lift over L1 A on the same tasks: same family -0.04, +0.01, -0.02, +0.04, +0.04, +0.04, other family -0.03, +0.01, +0.01, -0.03, +0.02, -0.02.
- **L8 A, top-level family.** Share above chance, same family 90M 0.37, 175M 0.41, 350M 0.39, 600M 0.41, 1B 0.48, 1.7B 0.53. Other family 90M 0.32, 175M 0.38, 350M 0.39, 600M 0.36, 1B 0.43, 1.7B 0.43. Lift over L1 A on the same tasks: same family -0.02, +0.02, -0.00, +0.00, +0.03, -0.00, other family -0.05, -0.01, +0.01, -0.03, +0.03, -0.01.
- **L8 B, subfamily.** Share above chance, same family 90M 0.43, 175M 0.37, 350M 0.40, 600M 0.47, 1B 0.56, 1.7B 0.59. Other family 90M 0.34, 175M 0.35, 350M 0.37, 600M 0.42, 1B 0.45, 1.7B 0.50. Lift over L1 A on the same tasks: same family +0.00, -0.03, -0.02, +0.03, +0.09, +0.05, other family -0.03, -0.04, -0.02, +0.01, +0.00, -0.01.
- **L8 B, top-level family.** Share above chance, same family 90M 0.39, 175M 0.37, 350M 0.39, 600M 0.47, 1B 0.51, 1.7B 0.56. Other family 90M 0.32, 175M 0.35, 350M 0.35, 600M 0.37, 1B 0.42, 1.7B 0.47. Lift over L1 A on the same tasks: same family +0.00, -0.04, -0.02, +0.03, +0.02, -0.01, other family -0.05, -0.04, -0.03, -0.02, +0.02, +0.03.

GitHub: [above_chance_untrained_by_family.png](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity/above_chance_untrained_by_family.png) · [above_chance_untrained_by_family.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity/above_chance_untrained_by_family.csv) · [above_chance_untrained_lift_by_subfamily.png](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity/above_chance_untrained_lift_by_subfamily.png) · [above_chance_untrained_lift_by_subfamily.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity/above_chance_untrained_lift_by_subfamily.csv) · [above_chance_untrained_by_family_per_task.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity/above_chance_untrained_by_family_per_task.csv)
<!-- END auto:family-transfer -->

Key findings (2026-10-10 snapshot, `above_chance_untrained_by_family.csv`, `above_chance_untrained_lift_by_subfamily.csv`). Every evaluated language has a family in `languages.json` since 2026-10-08, and the figures draw a lift only on ≥ 20 verdicts. They read the `auto` benchmarks only (`utils.auto_tasks`, RULES.md, "The probe candidates are not in the populations"): 1,027 tasks of 34 benchmarks and 22,074 verdicts. On 2026-10-08 there were 941 tasks of 27 benchmarks and 15,898 verdicts. The all-languages backlog has since brought in L2 ZH, L2 ES and the other sizes of L8 B, and it is still landing. L8 B has 373 of its 824 tasks at 1.7B, L2 ZH has 67–327 per size, and L2 ES has 131 at 90M–350M only. Their 1.7B points (and ZH's 1B point) therefore rest on a subset, and the dips there are not yet a finding:

- **Most subfamilies that a cell trains are lifted, and the others are not.** Five of the seven (cell, trained subfamily) lifts over English only are positive, +0.03 to +0.11 (the +0.11 is L8 B's Iranian, on 37 verdicts). L8 B's Germanic is at 0.00 and L8 A's Germanic at −0.02 (450 verdicts). Weighted by verdicts, the mean lift is +0.02. The 83 (cell, other subfamily) lifts centre on zero (median 0.00, 37 % positive, −0.01 weighted, range −0.12 to +0.12).
- **Romance is lifted only where it is trained, but untrained Bantu is lifted as much.** L8 A (Spanish, French, Italian) puts 0.58 of the Catalan, Galician, Portuguese and Romanian tasks above chance, against 0.53 for English only (+0.05). L2 A, L2 ZH and L8 B, whose lists have no Romance language, sit at −0.03 to −0.02 on Romance. L8 A also lifts Bantu, which it does not train, by as much (+0.06), so the lift of one subfamily alone is within the scatter. L2 ES, the direct test of Spanish alone, has 3 untrained Romance tasks per size (French, Italian, Portuguese) at three sizes. That gives 9 verdicts, under the 20 that the figure needs.
- **Slavic is lifted by Russian, not by Chinese.** Over the eleven untrained Slavic languages, the lift is +0.04 for L2 A (Russian alone), +0.04 for L8 A and +0.03 for L8 B. L2 ZH, which swaps Russian for Chinese, is at −0.01 on the same subfamily (131 verdicts).
- **The effect is small but present from 600M.** L8 A's lift on its own subfamilies is −0.04 at 90M, +0.01 at 175M, and +0.04 at 600M, 1B and 1.7B. There is no 350M point, because the L1 cell's evaluation is incomplete there. On the other subfamilies the lift is −0.03 to +0.02. The raw same-family share sits above the other-family share in most panels. However, English only shows most of that gap too, so the gap mostly reflects which languages and benchmarks fall in each group.
- **ZH cannot test its own subfamily.** `languages.json` gives Chinese the family "Sino-Tibetan" with no subfamily, so no untrained language shares it. At the top level its relatives are Tibetan and Burmese (2 tasks at 90M and 175M, none above chance for either cell). DCLMP and FWEB are still evaluated on their own languages only.

Follow-ups:

- Re-read L2 ZH, L2 ES and L8 B at 1.7B once the all-languages backlog finishes.
  L2 ES at 600M–1.7B would put the Spanish-alone Romance test over the
  20-verdict bar.

## Methodology

- **Own exponent.** log BPB = a − α log N per language over the proxy rungs.
- **Leave-one-language-out.** For each language, the exponent is the median
  of the other languages' α at that L. The intercept comes from the held-out
  language's k smallest rungs (k = 1 … all). The prediction at the reference
  is compared with the language's own fit (k ≥ 3) and with the largest proxy's
  BPB taken as is. Errors are relative, with medians per (trained, k).
- **Decision transfer.** The interventions of the design-decisions analysis
  (its `intervention_da`: depth, scheme A vs B, scheme A vs C, temperature and
  activation), read on the BPB of every evaluation language. This is the one
  population that rule 2 lets this folder use. Per (intervention, L, proxy size,
  checkpoint), it is the share of a language group's languages on which the
  proxy ranks the two levels as the reference does at its final checkpoint.
  `analyze.py` writes it (`transfer_da_all_by_group_mono_axis.csv`) and
  `panels.py` draws it.
- **BPB curves.** One panel per cell of the pool, with per-language BPB against
  the fraction of the run: trained languages in blue, unseen ones in grey, and
  macro BPB dashed (the progress report's `plot_bpb` on the analysis' cells).

Hand-written numbers in this README come from the ladder report of
**2026-10-10 04:31** and the outputs regenerated from it on 2026-10-10 (the
2026-10-08 refresh brought acc_norm on the cloze-format originals and the
detrended checkpoint noise). The bBPB twins are scored at every checkpoint of
every size and seed in this report.

<!-- BEGIN auto:results (analyze.py --pool predictivity_seeds) -->
## Results

Numbers from the `predictivity_seeds` pool. Regenerate with `python analysis/rq06_language_transfer/analyze.py --pool predictivity_seeds`.

**Median |relative error| of the reference's BPB** (k = rungs measured for the held-out language):

| languages | k | transferred α | own fit | largest proxy | n |
|---|---|---|---|---|---|
| never trained | 1 | 0.060 |  | 0.324 | 494 |
| never trained | 2 | 0.054 |  | 0.248 | 494 |
| never trained | 3 | 0.049 | 0.078 | 0.188 | 494 |
| never trained | 4 | 0.043 | 0.054 | 0.121 | 494 |
| never trained | 5 | 0.038 | 0.035 | 0.066 | 494 |
| trained | 1 | 0.062 |  | 0.419 | 106 |
| trained | 2 | 0.058 |  | 0.326 | 106 |
| trained | 3 | 0.063 | 0.077 | 0.257 | 106 |
| trained | 4 | 0.058 | 0.044 | 0.161 | 106 |
| trained | 5 | 0.049 | 0.023 | 0.076 | 106 |

![Transfer](pretraining/predictivity_seeds/rq5_transfer.png)

**Decision transfer** (DA-size of rq05's interventions on per-language BPB: the share of a group's languages on which the proxy's final ranking of the two levels matches the reference's, mean over interventions and L. The group says what the two levels' lists do with the language):

| language group | proxy | DA-size | cells |
|---|---|---|---|
| trained by both levels | 90M | 0.86 | 22 |
| trained by both levels | 175M | 0.85 | 22 |
| trained by both levels | 350M | 0.76 | 22 |
| trained by both levels | 600M | 0.59 | 22 |
| trained by both levels | 1B | 0.82 | 22 |
| trained by one level | 90M | 1.00 | 5 |
| trained by one level | 175M | 1.00 | 5 |
| trained by one level | 350M | 1.00 | 5 |
| trained by one level | 600M | 1.00 | 5 |
| trained by one level | 1B | 1.00 | 5 |
| script trained | 90M | 0.66 | 22 |
| script trained | 175M | 0.71 | 22 |
| script trained | 350M | 0.70 | 22 |
| script trained | 600M | 0.62 | 22 |
| script trained | 1B | 0.70 | 22 |
| script not trained | 90M | 0.52 | 22 |
| script not trained | 175M | 0.58 | 22 |
| script not trained | 350M | 0.63 | 22 |
| script not trained | 600M | 0.63 | 22 |
| script not trained | 1B | 0.68 | 22 |

![BPB curves](pretraining/predictivity_seeds/bpb_curves.png)
<!-- END auto:results -->

GitHub: [rq5_transfer.png](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/rq5_transfer.png) · [rq5_transfer.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/rq5_transfer.csv) ·
[rq5_transfer_summary.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/rq5_transfer_summary.csv) ·
GitHub: [bpb_curves.png](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/bpb_curves.png) · [bpb_curves.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/bpb_curves.csv) ·
[facts.json](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/facts.json)

**Key findings** (`rq5_transfer`: deep, data A, seed 1904, proxies 90M–1B,
reference 1.7B, six L, 106 trained and 494 never-trained (L, language) cases)

- **One small rung plus the pooled exponent beats the largest proxy read as
  is.** With the 90M rung alone, the median error on the 1.7B BPB is 6.2 %
  (trained) and 6.0 % (never trained). Taking the 1B proxy's own BPB as the
  reference's misses by 7.6 % and 6.6 %.
- **The pooled exponent serves untrained languages better than trained ones.**
  With all five proxies, on never-trained languages the transferred exponent
  errs by 3.8 % against 3.5 % for the language's own fit (it wins on 48 % of
  cases). On trained languages it errs by 4.9 % against 2.3 % (it wins on 15 %).
  Trained languages scale more steeply (median own α 0.11 against 0.09 for
  never-trained ones). The pooled α (0.087–0.110 by L) is set mostly by the
  untrained languages, which are 70–99 of the 100 at L1–L30. At L50 the split
  is even (50/50) and the pooled α is highest (0.110).
- **The error grows with L.** From one 90M rung, never-trained languages are
  predicted within 4.8 % at L1 and 9.4 % at L50, and trained ones within 2.5 %
  (English alone, L1) to 7.2 % (L50).

**Follow-ups**

- For a trained held-out language, pool the exponent over the trained
  languages only, to test whether the gap of 4.9 % against 2.3 % comes from
  the exponent mismatch above.

<!-- BEGIN auto:panels (panels.py --pool predictivity_seeds) -->
## Per benchmark and per language

The summary above, per language (`predictivity_seeds` pool). Regenerate with `python analysis/rq06_language_transfer/panels.py --pool predictivity_seeds`. In every grid, white means "no value" and grey "filtered out by the gate". Each figure's table sits next to it under the same name.

![rq06 in one figure](pretraining/predictivity_seeds/highlights.png)

![Transfer error per language and L](pretraining/predictivity_seeds/transfer_error_by_L.png)

![The list decision (scheme A vs B at L8–L30) on untrained languages, by proxy size and checkpoint](pretraining/predictivity_seeds/transfer_da_all_lines_mono_axis.png)

![The decisions on untrained languages, by language count](pretraining/predictivity_seeds/transfer_da_all_by_L_mono_axis.png)
<!-- END auto:panels -->

The two decision figures read the mono-axis interventions of the
design-decisions analysis (pool `predictivity_seeds`, reference 1.7B). The
lines figure shows the list decision (scheme A vs B at L8–L30) alone, and the
by-L figure every intervention at every L it has. Scheme B is DCLMP at L1, ZH
at L2 and the B lists at L8–L30. Scheme C is FWEB at L1 and ES at L2.

**Key findings** (`transfer_da_all_lines_mono_axis`, `transfer_da_all_by_L_mono_axis`: the per-item
agreement of the design decisions on the per-language BPB of every evaluation
language. Per (intervention, L), the languages are grouped by what the two
levels' lists do with them: both train the language, only one does, neither
does but one trains its script, or neither trains even the script. The last
two groups are the transfer test.)

- **The list decision (A vs B) transfers only partly.** On languages whose
  script a list trains, DA-size is 0.63 at 90M and 0.72–0.73 from 175M to
  600M, and clears 0.75 only at 1B (0.81). On unseen scripts it is 0.42–0.73
  and never clears 0.75.
- **The reference's own early checkpoints do better.** DA-ckpt on
  script-trained languages rises from 0.65 at 10 % of the run to 0.90 at
  90 %. On unseen scripts it goes from 0.50 at 10 % to 0.85 at 90 %, but not
  steadily (0.77 at 50 %, back to 0.63 at 80 %).
- **Per language count, script-trained languages read most data decisions but
  never depth or activation.** At the final checkpoint (DA-size, mean over
  proxy sizes), they read scheme A vs B at L1 (0.84), L2 (0.96), L8 (0.82) and
  L15 (0.77) but not at L30 (0.58). They also read scheme A vs C at L1 (0.98)
  and L2 (0.90), and temperature at L15–L50 (0.78–0.79). Depth is not read on
  untrained languages at any L (0.41–0.72), and neither is activation
  (0.40–0.72 at L8–L30).
- **Unseen scripts read only the L1 English-source swap.** Scheme A vs C at
  L1 (A vs FWEB, where both levels train English alone) reads 0.99 on unseen
  scripts. Every other (intervention, L) reads them at 0.40–0.71.
- **The 1.00 on trained languages is the inclusion decision, not transfer.**
  It comes from the languages that only one list trains (1.00 wherever the
  group exists), where the model that saw the language wins.
- **Script is a coarse proxy for relatedness.** The Latin script covers Welsh
  and Vietnamese alike. At L1 only English is trained, so "script trained"
  means every other Latin-script language (50 at L1).

**Follow-ups**

- Group the untrained languages by the trained tokens of their language
  family or genus (from the data manifest), or by tokenizer overlap with the
  trained languages, and plot DA against that exposure instead of three bins.
- Scheme A vs C and temperature have only two and three L's (A vs C: FWEB at
  L1, ES at L2), so fold them into a table. The "mean over proxy sizes" of
  `transfer_da_all_by_L_mono_axis` averages a proxy that flips with one that
  agrees into 0.5. For the paper version, draw one line per proxy size, or
  only the largest proxy below the reference.
- The same caveats as in the design-decisions analysis apply. Items are
  correlated, so bootstrap over L. The reference is 1.7B for every intervention.

GitHub: [highlights.png](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/highlights.png) · [highlights.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/highlights.csv) ·
GitHub: [transfer_error_by_L.png](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/transfer_error_by_L.png) · [transfer_error_by_L.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/transfer_error_by_L.csv) ·
GitHub: [transfer_da_all_lines_mono_axis.png](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/transfer_da_all_lines_mono_axis.png) · [transfer_da_all_lines_mono_axis.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/transfer_da_all_lines_mono_axis.csv) ·
GitHub: [transfer_da_all_by_L_mono_axis.png](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/transfer_da_all_by_L_mono_axis.png) · [transfer_da_all_by_L_mono_axis.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/transfer_da_all_by_L_mono_axis.csv)

**The minimal language panel · DA-size against the 1.7B MACRO ranking
(mean score over the L8 panel languages above chance at 1.7B) · no filter ·
multi-axis pairs from `predictivity` at seed 1904 · gate
`predictivity`.** Which languages must a developer evaluate to recover the
multilingual decision? We compare three options: one language at a time,
English alone, and the proxy's own macro over the languages it can read at
its size.

Population: 15–17 design variants (105–136 pairs per benchmark) and the eight
L8 languages (en, ru, zh, de, ja, es, fr, it). The pooled row covers 18
benchmarks plus 19 bBPB twins at 600M and 1B (37 tasks), and one task fewer at
90M–350M, which lack `global_piqa_parallel_cloze`. Its populations therefore
differ by one task across sizes.

<!-- BEGIN auto:language-panel (language_panel.py --pool predictivity) -->
## The minimal language panel

Per benchmark family, decision accuracy of a proxy size against the 1.7B MACRO ranking of the design variants (mean over the L8 panel languages above chance at 1.7B), when the proxy reads one language, English, or its own macro over the languages readable at that size. Grid-seed pairs of every data build (multi-axis), ≥ 3 pairs, gate `predictivity`. A macro above every single language says that the languages' errors are independent and that the panel is worth evaluating. A single language as good as the macro says that this language suffices. Regenerate with `python analysis/rq06_language_transfer/language_panel.py --pool predictivity`.

| benchmark | languages readable at 1.7B | 90M | 175M | 350M | 600M | 1B |
|---|---|---|---|---|---|---|
| arc | 7 | macro 0.59 / en 0.59 / best lang 0.59 (en) | macro 0.48 / en 0.48 / best lang 0.48 (en) | macro 0.64 / en 0.59 / best lang 0.63 (fr) | macro 0.72 / en 0.59 / best lang 0.72 (zh) | macro 0.69 / en 0.62 / best lang 0.75 (ru) |
| bbpb_arc | 7 | macro 0.51 / en 0.61 / best lang 0.61 (en) | macro 0.68 / en 0.63 / best lang 0.71 (ru) | macro 0.67 / en 0.55 / best lang 0.72 (fr) | macro 0.63 / en 0.60 / best lang 0.69 (de) | macro 0.53 / en 0.41 / best lang 0.59 (zh) |
| bbpb_belebele | 8 | macro 0.59 / en 0.47 / best lang 0.64 (it) | macro 0.56 / en 0.54 / best lang 0.66 (ru) | macro 0.59 / en 0.53 / best lang 0.63 (ja) | macro 0.65 / en 0.57 / best lang 0.66 (ru) | macro 0.59 / en 0.59 / best lang 0.62 (de) |
| bbpb_cultural_bench_easy | 5 | macro 0.61 / en 0.62 / best lang 0.66 (zh) | macro 0.54 / en 0.57 / best lang 0.57 (en) | macro 0.52 / en 0.51 / best lang 0.56 (zh) | macro 0.42 / en 0.41 / best lang 0.49 (zh) | macro 0.53 / en 0.52 / best lang 0.56 (ru) |
| bbpb_global_mmlu_full | 8 | macro 0.61 / en 0.59 / best lang 0.64 (es) | macro 0.64 / en 0.63 / best lang 0.71 (ru) | macro 0.65 / en 0.62 / best lang 0.72 (es) | macro 0.63 / en 0.61 / best lang 0.66 (fr) | macro 0.72 / en 0.68 / best lang 0.74 (it) |
| bbpb_global_piqa_parallel_cloze | 8 | macro 0.71 / en 0.49 / best lang 0.73 (de) | macro 0.66 / en 0.49 / best lang 0.69 (de) | macro 0.67 / en 0.62 / best lang 0.70 (de) | macro 0.63 / en 0.54 / best lang 0.66 (fr) | macro 0.65 / en 0.45 / best lang 0.67 (es) |
| bbpb_hellaswag | 6 | macro 0.83 / en 0.76 / best lang 0.84 (es) | macro 0.81 / en 0.75 / best lang 0.82 (es) | macro 0.80 / en 0.64 / best lang 0.81 (es) | macro 0.76 / en 0.61 / best lang 0.78 (es) | macro 0.81 / en 0.73 / best lang 0.81 (es) |
| bbpb_include_base_44 | 7 | macro 0.62 / best lang 0.67 (de) | macro 0.58 / best lang 0.59 (ja) | macro 0.62 / best lang 0.64 (es) | macro 0.61 / best lang 0.65 (fr) | macro 0.63 / best lang 0.68 (zh) |
| bbpb_include_v2_en | 7 | macro 0.72 / best lang 0.76 (es) | macro 0.41 / best lang 0.54 (ja) | macro 0.58 / best lang 0.68 (de) | macro 0.53 / best lang 0.63 (ja) | macro 0.61 / best lang 0.67 (ja) |
| bbpb_include_v2_og | 7 | macro 0.63 / best lang 0.65 (ru) | macro 0.57 / best lang 0.61 (de) | macro 0.65 / best lang 0.68 (ru) | macro 0.68 / best lang 0.69 (de) | macro 0.61 / best lang 0.66 (ru) |
| bbpb_multiblimp | 6 | macro 0.74 / en 0.70 / best lang 0.75 (fr) | macro 0.60 / en 0.29 / best lang 0.64 (fr) | macro 0.71 / en 0.56 / best lang 0.73 (fr) | macro 0.76 / en 0.71 / best lang 0.78 (it) | macro 0.61 / en 0.57 / best lang 0.66 (fr) |
| bbpb_paws | 6 | macro 0.72 / en 0.56 / best lang 0.74 (zh) | macro 0.74 / en 0.45 / best lang 0.77 (zh) | macro 0.73 / en 0.51 / best lang 0.77 (de) | macro 0.73 / en 0.57 / best lang 0.71 (zh) | macro 0.68 / en 0.67 / best lang 0.73 (zh) |
| bbpb_rf_belebele | 8 | macro 0.63 / en 0.59 / best lang 0.71 (it) | macro 0.61 / en 0.56 / best lang 0.66 (ja) | macro 0.67 / en 0.61 / best lang 0.68 (it) | macro 0.65 / en 0.63 / best lang 0.66 (de) | macro 0.67 / en 0.57 / best lang 0.65 (it) |
| bbpb_rf_cultural_bench_easy | 5 | macro 0.59 / en 0.62 / best lang 0.62 (en) | macro 0.55 / en 0.59 / best lang 0.59 (en) | macro 0.64 / en 0.63 / best lang 0.68 (ja) | macro 0.55 / en 0.38 / best lang 0.58 (ru) | macro 0.71 / en 0.67 / best lang 0.72 (es) |
| bbpb_rf_global_mmlu_full | 8 | macro 0.76 / en 0.56 / best lang 0.79 (de) | macro 0.66 / en 0.56 / best lang 0.70 (de) | macro 0.65 / en 0.60 / best lang 0.66 (ja) | macro 0.75 / en 0.55 / best lang 0.73 (ja) | macro 0.66 / en 0.57 / best lang 0.67 (ja) |
| bbpb_rf_include_base_44 | 7 | macro 0.56 / best lang 0.62 (zh) | macro 0.74 / best lang 0.74 (ja) | macro 0.64 / best lang 0.68 (de) | macro 0.76 / best lang 0.76 (fr) | macro 0.64 / best lang 0.68 (zh) |
| bbpb_rf_m_mmlu | 6 | macro 0.58 / best lang 0.65 (zh) | macro 0.53 / best lang 0.57 (zh) | macro 0.66 / best lang 0.76 (zh) | macro 0.68 / best lang 0.71 (zh) | macro 0.63 / best lang 0.75 (ru) |
| bbpb_rf_mmmlu | 6 | macro 0.62 / best lang 0.68 (zh) | macro 0.61 / best lang 0.64 (zh) | macro 0.69 / best lang 0.77 (zh) | macro 0.72 / best lang 0.77 (zh) | macro 0.69 / best lang 0.68 (fr) |
| bbpb_rfgm_belebele | 8 | macro 0.75 / en 0.76 / best lang 0.77 (es) | macro 0.71 / en 0.62 / best lang 0.74 (fr) | macro 0.77 / en 0.72 / best lang 0.81 (it) | macro 0.69 / en 0.54 / best lang 0.72 (ru) | macro 0.71 / en 0.47 / best lang 0.73 (ru) |
| bbpb_rfgm_include_base_44 | 7 | macro 0.81 / best lang 0.80 (zh) | macro 0.78 / best lang 0.82 (es) | macro 0.84 / best lang 0.86 (ja) | macro 0.81 / best lang 0.80 (es) | macro 0.83 / best lang 0.83 (de) |
| bbpb_xnli | 6 | macro 0.66 / en 0.52 / best lang 0.71 (ru) | macro 0.70 / en 0.46 / best lang 0.77 (zh) | macro 0.73 / en 0.49 / best lang 0.78 (ru) | macro 0.77 / en 0.69 / best lang 0.77 (ru) | macro 0.70 / en 0.55 / best lang 0.72 (ru) |
| bbpb_xstorycloze | 4 | macro 0.87 / en 0.63 / best lang 0.91 (es) | macro 0.89 / en 0.64 / best lang 0.90 (es) | macro 0.79 / en 0.56 / best lang 0.81 (zh) | macro 0.81 / en 0.63 / best lang 0.86 (ru) | macro 0.86 / en 0.71 / best lang 0.89 (es) |
| global_piqa_parallel_cloze | 6 | — | — | — | macro 0.53 / en 0.44 / best lang 0.52 (ja) | macro 0.54 / en 0.49 / best lang 0.63 (ja) |
| hellaswag | 6 | macro 0.82 / en 0.68 / best lang 0.81 (es) | macro 0.82 / en 0.79 / best lang 0.82 (it) | macro 0.76 / en 0.69 / best lang 0.79 (it) | macro 0.75 / en 0.69 / best lang 0.77 (de) | macro 0.86 / en 0.84 / best lang 0.87 (es) |
| include_v2_en | 7 | macro 0.62 / best lang 0.66 (ja) | macro 0.60 / best lang 0.58 (fr) | macro 0.53 / best lang 0.54 (ru) | macro 0.56 / best lang 0.66 (zh) | macro 0.63 / best lang 0.63 (ru) |
| include_v2_og | 7 | macro 0.57 / best lang 0.62 (ru) | macro 0.60 / best lang 0.65 (zh) | macro 0.73 / best lang 0.67 (ru) | macro 0.72 / best lang 0.69 (it) | macro 0.75 / best lang 0.72 (ru) |
| lambada_openai_mt | 5 | macro 0.67 / en 0.54 / best lang 0.77 (de) | macro 0.68 / en 0.62 / best lang 0.71 (de) | macro 0.60 / en 0.52 / best lang 0.62 (es) | macro 0.66 / en 0.66 / best lang 0.70 (it) | macro 0.86 / en 0.80 / best lang 0.83 (de) |
| multiblimp | 6 | macro 0.73 / en 0.42 / best lang 0.73 (ru) | macro 0.68 / en 0.40 / best lang 0.72 (fr) | macro 0.78 / en 0.57 / best lang 0.76 (de) | macro 0.71 / en 0.48 / best lang 0.74 (ru) | macro 0.70 / en 0.52 / best lang 0.68 (es) |
| paws | 4 | macro 0.46 / best lang 0.46 (es) | macro 0.63 / en 0.63 / best lang 0.63 (en) | macro 0.62 / en 0.62 / best lang 0.62 (en) | macro 0.45 / en 0.55 / best lang 0.55 (en) | macro 0.51 / en 0.45 / best lang 0.59 (es) |
| rf_belebele | 8 | macro 0.66 / en 0.45 / best lang 0.66 (ru) | macro 0.68 / en 0.65 / best lang 0.65 (en) | macro 0.57 / en 0.56 / best lang 0.64 (fr) | macro 0.61 / en 0.48 / best lang 0.67 (zh) | macro 0.61 / en 0.53 / best lang 0.63 (ru) |
| rf_global_mmlu_full | 8 | macro 0.48 / en 0.40 / best lang 0.59 (es) | macro 0.71 / en 0.62 / best lang 0.75 (de) | macro 0.69 / en 0.56 / best lang 0.75 (it) | macro 0.72 / en 0.62 / best lang 0.76 (ja) | macro 0.79 / en 0.65 / best lang 0.80 (de) |
| rf_include_base_44 | 6 | macro 0.71 / best lang 0.64 (fr) | macro 0.66 / best lang 0.65 (fr) | macro 0.65 / best lang 0.59 (zh) | macro 0.72 / best lang 0.65 (es) | macro 0.65 / best lang 0.65 (ru) |
| rf_m_mmlu | 6 | macro 0.52 / best lang 0.57 (fr) | macro 0.61 / best lang 0.63 (fr) | macro 0.64 / best lang 0.71 (fr) | macro 0.82 / best lang 0.79 (de) | macro 0.75 / best lang 0.77 (ru) |
| rf_mmmlu | 6 | macro 0.54 / best lang 0.59 (es) | macro 0.69 / best lang 0.76 (es) | macro 0.72 / best lang 0.69 (it) | macro 0.72 / best lang 0.69 (de) | macro 0.83 / best lang 0.79 (de) |
| rfgm_belebele | 8 | macro 0.80 / en 0.59 / best lang 0.75 (zh) | macro 0.75 / en 0.55 / best lang 0.68 (ru) | macro 0.66 / en 0.54 / best lang 0.64 (ru) | macro 0.68 / en 0.42 / best lang 0.77 (fr) | macro 0.75 / en 0.58 / best lang 0.69 (de) |
| rfgm_include_base_44 | 6 | macro 0.69 / best lang 0.61 (zh) | macro 0.73 / best lang 0.69 (es) | macro 0.65 / best lang 0.71 (zh) | macro 0.80 / best lang 0.73 (fr) | macro 0.86 / best lang 0.70 (zh) |
| xnli | 6 | macro 0.53 / en 0.62 / best lang 0.62 (en) | macro 0.59 / en 0.41 / best lang 0.63 (fr) | macro 0.52 / en 0.44 / best lang 0.61 (de) | macro 0.59 / en 0.56 / best lang 0.62 (ru) | macro 0.43 / en 0.48 / best lang 0.54 (de) |
| xstorycloze | 4 | macro 0.76 / en 0.65 / best lang 0.68 (es) | macro 0.73 / en 0.69 / best lang 0.69 (en) | macro 0.79 / en 0.65 / best lang 0.74 (ru) | macro 0.73 / en 0.69 / best lang 0.75 (es) | macro 0.71 / en 0.59 / best lang 0.70 (es) |
| xwinograd | 5 | macro 0.44 / en 0.64 / best lang 0.64 (en) | macro 0.53 / en 0.35 / best lang 0.60 (zh) | macro 0.65 / en 0.63 / best lang 0.63 (en) | macro 0.65 / en 0.57 / best lang 0.62 (ja) | macro 0.52 / en 0.63 / best lang 0.63 (en) |
| all benchmarks | 8 | macro 0.65 / en 0.59 / one lang 0.59 | macro 0.65 / en 0.56 / one lang 0.56 | macro 0.67 / en 0.58 / one lang 0.58 | macro 0.68 / en 0.57 / one lang 0.57 | macro 0.68 / en 0.59 / one lang 0.59 |

![The minimal language panel](pretraining/predictivity/language_panel.png)
<!-- END auto:language-panel -->

**Key findings**

- **English alone is the weakest single-language proxy at 1B.** Pooled over
  the panel's benchmarks, English reads 0.58, against 0.60–0.66 for the other
  seven languages (de 0.66, zh 0.65, ru 0.64, it 0.64, es 0.63, fr 0.62,
  ja 0.60) and 0.67 for the panel macro. At 600M English (0.55) is again the
  lowest, below Japanese (0.60) and the macro (0.66).
- **English is the lowest single language at every size, and Japanese the
  second lowest from 175M up.** English reads 0.54–0.58 and Japanese 0.57–0.62:
  90M (en 0.57, ja 0.62, with Chinese second lowest at 0.61), 175M (en 0.55,
  ja 0.58), 350M (en 0.54, ja 0.57), 600M (en 0.55, ja 0.60) and 1B (en 0.58,
  ja 0.60).
- **Per benchmark, the macro beats English where it matters.** At 1B the
  proxy's macro reaches 0.88 on hellaswag and LAMBADA, 0.87 on INCLUDE-rfgm
  and 0.76 on Global-MMLU-rf. English alone reads 0.84, 0.80 and 0.65 on
  hellaswag, LAMBADA and Global-MMLU-rf (INCLUDE-rfgm has no English cell). On
  `multiblimp` English reads 0.50 against 0.68 for the macro.
- **Where the panel is worth evaluating.** At 1B the macro lies above every
  single language on 4 of the 18 benchmarks (INCLUDE-og, multiblimp,
  Belebele-rfgm, INCLUDE-rfgm) and ties the best one on hellaswag, LAMBADA
  and `paws`. There the languages' errors are partly independent. INCLUDE-rf
  trails Russian, 0.62 to 0.67. On `xnli` (macro 0.36) and `xwinograd` (0.40)
  no single language reads the reference above 0.59.
- **The macro is a safe proxy but not always the best one.** Pooled, it
  reads 0.66 at 600M and 0.67 at 1B, above every single language (French
  0.66 at 600M, German 0.66 and Chinese 0.65 at 1B). German beats it at 90M
  (0.672 against 0.657), 175M (0.653 against 0.650) and 350M (0.657 against
  0.654), and so does Italian at 90M (0.663).

**Follow-ups** (`plan/next_analyses.md` §6)

- Greedy k-language panels: which two or three languages recover the macro.
- The same against the macro over ALL trained languages per L (requires
  per-L pairs, rule 2).
- The seed null of the decision-accuracy analysis ([its seed-uncertainty figure](../rq02_decision_accuracy/README.md#7-seed-uncertainty-and-the-da-ckpt-null))
  as the floor of every panel.
- Drop `global_piqa_parallel_cloze` from the pooled row at 600M and 1B
  (90M–350M have no cell for it), so that the five sizes pool exactly the
  same 36 tasks.

GitHub: [language_panel.png](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity/language_panel.png) · [language_panel.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity/language_panel.csv)

## Which languages help or hurt which: score effects of the language mix

The sections above read rankings. This one reads the scores themselves: how a language's accuracy and BPB move when
the mixture adds languages (L1 → L2 → L8 → L15 → L30 → L50) or swaps one partner language for another, at a fixed
size. It extends the paper's one example (HellaSwag, [cross-task transfer](#cross-task-transfer-of-the-ranking)) to
a systematic view and a ranked list of examples. Snapshot: the ladder report of 2026-10-11 04:43 (local cache).

**Setup.**
- **Models.** Pool `predictivity_seeds`, final checkpoints, seed 1904 for every effect, sizes 90M–1.7B (rule 10).
  Every effect is the difference between two cells of one size, architecture and seed, so each size is an
  independent replicate of it. Deep for every reading; shallow as a replication where the design has it.
- **Scores, three scorings side by side.** Accuracy (points) on the accuracy-scored parent tasks of `auto`
  benchmarks, gated per size (rule 1); bBPB, the `bbpb_` twin of each task, as −100 ln bBPB (never gated; the twins
  exist for trained tasks only, so partner effects on untrained targets have no bBPB); per-language BPB as
  −100 ln BPB (a difference is the % gain). A language's value at a size
  is the median over its tasks (a few CulturalBench country tasks move by tens of points between two cells).
- **Adding languages.** Scheme A, T = 1, on the languages both cells train (rule 2 holds). A language's entry is the
  first L that trains it; English's is L2, where its share is fixed at 50 %, and L1 → L2 (half the English data) is
  its own step.
- **The token-share confound.** A language's share falls as L grows. The own-share elasticity is read from A vs AT3
  at L15/30/50, where the languages and partners are the same and only the shares move. The share-adjusted change
  removes the part that elasticity predicts. The shares are rq15's reconstruction
  ([`token_shares.csv`](../rq15_atlas_comparison/README.md#token-shares)), so this section runs after rq15.
- **Partner swaps** (rq06's rule-2 exception: untrained targets). L2 ES vs A (Spanish vs Russian), ZH vs A, ES vs ZH,
  and scheme B vs A at L8/15/30. A target is related to a side when a language only that side trains shares its
  subfamily, else its top-level family, else its script (`configs/languages.json`). The effect is oriented toward the
  related side and taken relative to the swap's unrelated targets.
- **Script.** Every relation, group and sign-agreement table is also written for Latin and non-Latin targets apart
  (Latin groups many unrelated languages). A row on fewer than five languages is flagged `readable = False` and is
  not read below (Cyrillic has three trained languages).
- **Count vs share.** Score per (language, size, cell) on ln L, on ln share, and on both, with a fixed effect per
  (language, size), on scheme A at every L plus AT3 at L15/30/50 (the A vs AT3 pairs move the share at a fixed L,
  the L-steps move both). ln L and ln share correlate at −0.61 raw and −0.36 within (language, size), so the joint
  fit can separate them.
- **Intervals (95 %).** One language or one (benchmark, language): t interval over the six sizes. A mean over
  languages: bootstrap over languages (targets). Sign agreement: bootstrap over benchmark families (accuracy) or
  languages (BPB). Seed noise: SD over the replicate seeds (deep A L1/L2/L50 at 175M/600M, L1/L2/L30 and B L30 at
  1B), per benchmark family or per BPB language.

<!-- BEGIN auto:review3-language-effects (review3_language_effects.py --finals FINALS) -->
Pool `predictivity_seeds` finals with untrained languages (rq06's rule-2 exception for the swap targets only), seed 1904, sizes 90M-1.7B, accuracy-scored `auto` parent tasks gated per size, per-language BPB as -100 ln BPB. Regenerate with `python analysis/rq06_language_transfer/review3_language_effects.py --finals FINALS` (FINALS: `finals(ladder_frame('predictivity_seeds', untrained=True))`, built by the driver).

**Own-share elasticity (A vs AT3, L15/30/50, deep; bootstrap over (language, L) rows).** accuracy (points): +0.39 [+0.27, +0.52] per unit ln share (49 languages), English at a fixed share -0.08; bBPB gain (%): +3.53 [+3.01, +4.08] per unit ln share (49 languages), English at a fixed share +0.34; BPB gain (%): +5.69 [+5.41, +6.02] per unit ln share (49 languages), English at a fixed share -0.10.

**Adding languages, per step** (mean over languages of the per-language mean over sizes of the median over its tasks; 95 % bootstrap over languages; adjusted = minus the own-share part):

| metric | ladder | step | languages | n | change | share-adjusted |
|---|---|---|---|---|---|---|
| acc | deep | L1->L2 | English | 1 | -1.35 [-1.79, -0.91] | -1.08 [-1.52, -0.64] |
| bbpb | deep | L1->L2 | English | 1 | -3.50 [-5.28, -1.72] | -1.06 [-2.84, +0.72] |
| bpb | deep | L1->L2 | English | 1 | -4.19 [-4.58, -3.79] | -0.25 [-0.64, +0.15] |
| acc | deep | L2->L8 | English | 1 | -0.01 [-0.35, +0.33] | -0.01 [-0.35, +0.33] |
| acc | deep | L2->L8 | non-English | 1 | -1.37 [-1.94, -0.79] | -0.90 [-1.48, -0.32] |
| bbpb | deep | L2->L8 | English | 1 | -1.01 [-2.64, +0.61] | -1.01 [-2.64, +0.61] |
| bbpb | deep | L2->L8 | non-English | 1 | -4.58 [-5.57, -3.59] | -0.33 [-1.32, +0.67] |
| bpb | deep | L2->L8 | English | 1 | -0.04 [-0.24, +0.15] | -0.04 [-0.24, +0.15] |
| bpb | deep | L2->L8 | non-English | 1 | -6.74 [-7.61, -5.87] | +0.12 [-0.76, +0.99] |
| acc | deep | L8->L15 | English | 1 | -0.30 [-0.86, +0.26] | -0.30 [-0.86, +0.26] |
| acc | deep | L8->L15 | non-English | 7 | -0.19 [-0.24, -0.14] | -0.12 [-0.18, -0.07] |
| bbpb | deep | L8->L15 | English | 1 | -0.00 [-1.39, +1.38] | -0.00 [-1.39, +1.38] |
| bbpb | deep | L8->L15 | non-English | 7 | -1.56 [-1.85, -1.29] | -0.93 [-1.22, -0.66] |
| bpb | deep | L8->L15 | English | 1 | -0.12 [-0.31, +0.07] | -0.12 [-0.31, +0.07] |
| bpb | deep | L8->L15 | non-English | 7 | -0.45 [-0.63, -0.25] | +0.56 [+0.38, +0.75] |
| acc | deep | L15->L30 | English | 1 | -0.09 [-0.45, +0.27] | -0.09 [-0.45, +0.27] |
| acc | deep | L15->L30 | non-English | 14 | -0.21 [-0.29, -0.13] | -0.13 [-0.21, -0.05] |
| bbpb | deep | L15->L30 | English | 1 | +0.37 [-0.62, +1.35] | +0.37 [-0.62, +1.35] |
| bbpb | deep | L15->L30 | non-English | 14 | -0.60 [-0.72, -0.47] | +0.14 [+0.02, +0.28] |
| bpb | deep | L15->L30 | English | 1 | -0.15 [-0.34, +0.05] | -0.15 [-0.34, +0.05] |
| bpb | deep | L15->L30 | non-English | 14 | -1.66 [-1.72, -1.59] | -0.46 [-0.52, -0.40] |
| acc | deep | L30->L50 | English | 1 | -0.24 [-0.45, -0.03] | -0.24 [-0.45, -0.03] |
| acc | deep | L30->L50 | non-English | 29 | -0.10 [-0.16, -0.04] | -0.08 [-0.14, -0.02] |
| bbpb | deep | L30->L50 | English | 1 | -1.06 [-2.16, +0.03] | -1.06 [-2.16, +0.03] |
| bbpb | deep | L30->L50 | non-English | 29 | -0.15 [-0.27, -0.02] | +0.05 [-0.07, +0.17] |
| bpb | deep | L30->L50 | English | 1 | -0.14 [-0.30, +0.03] | -0.14 [-0.30, +0.03] |
| bpb | deep | L30->L50 | non-English | 29 | +0.08 [-0.06, +0.23] | +0.39 [+0.26, +0.53] |
| acc | shallow | L1->L2 | English | 1 | -1.09 [-1.54, -0.64] | -0.82 [-1.27, -0.37] |
| bbpb | shallow | L1->L2 | English | 1 | -3.41 [-5.52, -1.31] | -0.97 [-3.07, +1.13] |
| bpb | shallow | L1->L2 | English | 1 | -3.84 [-4.24, -3.43] | +0.10 [-0.30, +0.51] |
| acc | shallow | L2->L8 | English | 1 | -0.15 [-0.43, +0.13] | -0.15 [-0.43, +0.13] |
| acc | shallow | L2->L8 | non-English | 1 | -1.08 [-1.47, -0.68] | -0.61 [-1.01, -0.21] |
| bbpb | shallow | L2->L8 | English | 1 | +0.52 [-1.11, +2.15] | +0.52 [-1.11, +2.15] |
| bbpb | shallow | L2->L8 | non-English | 1 | -3.94 [-4.84, -3.04] | +0.31 [-0.59, +1.21] |
| bpb | shallow | L2->L8 | English | 1 | -0.25 [-0.36, -0.14] | -0.25 [-0.36, -0.14] |
| bpb | shallow | L2->L8 | non-English | 1 | -6.95 [-7.63, -6.27] | -0.10 [-0.77, +0.58] |
| acc | shallow | L8->L15 | English | 1 | -0.24 [-0.80, +0.32] | -0.24 [-0.80, +0.32] |
| acc | shallow | L8->L15 | non-English | 7 | -0.14 [-0.21, -0.08] | -0.07 [-0.14, -0.01] |
| bbpb | shallow | L8->L15 | English | 1 | -0.80 [-2.62, +1.02] | -0.80 [-2.62, +1.02] |
| bbpb | shallow | L8->L15 | non-English | 7 | -0.58 [-0.91, -0.20] | +0.05 [-0.27, +0.41] |
| bpb | shallow | L8->L15 | English | 1 | -0.02 [-0.09, +0.05] | -0.02 [-0.09, +0.05] |
| bpb | shallow | L8->L15 | non-English | 7 | -0.30 [-0.48, -0.12] | +0.71 [+0.54, +0.89] |
| acc | shallow | L15->L30 | English | 1 | -0.16 [-0.39, +0.06] | -0.16 [-0.39, +0.06] |
| acc | shallow | L15->L30 | non-English | 14 | -0.31 [-0.39, -0.22] | -0.23 [-0.31, -0.14] |
| bbpb | shallow | L15->L30 | English | 1 | +0.33 [-0.79, +1.45] | +0.33 [-0.79, +1.45] |
| bbpb | shallow | L15->L30 | non-English | 14 | -1.54 [-1.74, -1.33] | -0.80 [-1.00, -0.59] |
| bpb | shallow | L15->L30 | English | 1 | -0.24 [-0.36, -0.13] | -0.24 [-0.36, -0.13] |
| bpb | shallow | L15->L30 | non-English | 14 | -1.78 [-1.84, -1.72] | -0.59 [-0.65, -0.52] |
| acc | shallow | L30->L50 | English | 1 | -0.02 [-0.22, +0.19] | -0.02 [-0.22, +0.19] |
| acc | shallow | L30->L50 | non-English | 29 | -0.03 [-0.10, +0.03] | -0.01 [-0.09, +0.05] |
| bbpb | shallow | L30->L50 | English | 1 | -0.71 [-2.36, +0.94] | -0.71 [-2.36, +0.94] |
| bbpb | shallow | L30->L50 | non-English | 29 | -0.37 [-0.54, -0.23] | -0.18 [-0.34, -0.03] |
| bpb | shallow | L30->L50 | English | 1 | -0.06 [-0.22, +0.10] | -0.06 [-0.22, +0.10] |
| bpb | shallow | L30->L50 | non-English | 29 | +0.22 [+0.09, +0.37] | +0.54 [+0.41, +0.68] |

**Entry to L50 by group (deep, non-English, bootstrap over languages).** acc L15 -0.23 [-0.37, -0.07] (n=7); acc L2 -2.00 [+nan, +nan] (n=1, too few to read); acc L30 -0.11 [-0.20, -0.02] (n=15); acc L8 -0.59 [-0.74, -0.43] (n=6); acc Cyrillic -0.84 [-2.00, -0.24] (n=3, too few to read); acc Latin -0.29 [-0.42, -0.16] (n=17); acc other -0.15 [-0.32, +0.03] (n=9); acc Indo-European -0.32 [-0.58, -0.12] (n=19); acc other -0.27 [-0.36, -0.19] (n=10); acc non-Latin -0.32 [-0.67, -0.06] (n=12); bbpb L15 -0.77 [-0.98, -0.59] (n=7); bbpb L2 -6.50 [+nan, +nan] (n=1, too few to read); bbpb L30 -0.09 [-0.29, +0.09] (n=15); bbpb L8 -2.54 [-2.87, -1.99] (n=6); bbpb Cyrillic -2.32 [-6.50, -0.05] (n=3, too few to read); bbpb Latin -0.85 [-1.34, -0.41] (n=17); bbpb other -0.78 [-1.61, -0.03] (n=9); bbpb Indo-European -1.12 [-1.92, -0.50] (n=19); bbpb other -0.72 [-1.49, -0.08] (n=10); bbpb non-Latin -1.16 [-2.46, -0.16] (n=12); bpb L15 -1.57 [-1.68, -1.44] (n=7); bpb L2 -8.72 [+nan, +nan] (n=1, too few to read); bpb L30 +0.03 [-0.20, +0.29] (n=15); bpb L8 -1.95 [-2.17, -1.71] (n=6); bpb Cyrillic -3.06 [-8.72, -0.17] (n=3, too few to read); bpb Latin -0.78 [-1.29, -0.23] (n=17); bpb other -0.93 [-1.46, -0.38] (n=9); bpb Indo-European -1.17 [-2.27, -0.41] (n=19); bpb other -0.87 [-1.45, -0.30] (n=10); bpb non-Latin -1.46 [-2.95, -0.45] (n=12).

**Partner swaps, every swap pooled** (oriented toward the related side, minus the swap's unrelated targets of the same script group; one value per target language; 95 % bootstrap over targets; targets Latin, non-Latin or all; fewer than 5 targets is flagged):

| population | metric | relation | targets | n | effect | share > 0 | note |
|---|---|---|---|---|---|---|---|
| trained by both | acc | same family | Latin | 6 | -0.09 [-0.16, +0.00] | 0.17 |  |
| trained by both | acc | same family | all | 10 | -0.20 [-0.26, -0.12] | 0.10 |  |
| trained by both | acc | same family | non-Latin | 4 | -0.14 [-0.21, -0.00] | 0.25 | too few to read |
| trained by both | acc | same script only | Latin | 3 | +0.08 [+0.05, +0.10] | 1.00 | too few to read |
| trained by both | acc | same script only | all | 3 | -0.07 [-0.09, -0.05] | 0.00 | too few to read |
| trained by both | acc | same subfamily | Latin | 5 | -0.08 [-0.22, +0.02] | 0.40 |  |
| trained by both | acc | same subfamily | all | 8 | -0.13 [-0.26, -0.01] | 0.12 |  |
| trained by both | acc | same subfamily | non-Latin | 3 | +0.01 [-0.12, +0.18] | 0.33 | too few to read |
| trained by both | bbpb | same family | Latin | 6 | +0.12 [-0.10, +0.34] | 0.67 |  |
| trained by both | bbpb | same family | all | 10 | +0.42 [+0.28, +0.56] | 1.00 |  |
| trained by both | bbpb | same family | non-Latin | 4 | +0.37 [+0.31, +0.44] | 1.00 | too few to read |
| trained by both | bbpb | same script only | Latin | 3 | -0.14 [-0.47, +0.10] | 0.33 | too few to read |
| trained by both | bbpb | same script only | all | 3 | +0.20 [-0.14, +0.43] | 0.67 | too few to read |
| trained by both | bbpb | same subfamily | Latin | 5 | +0.06 [-0.39, +0.74] | 0.20 |  |
| trained by both | bbpb | same subfamily | all | 8 | +0.22 [-0.18, +0.71] | 0.50 |  |
| trained by both | bbpb | same subfamily | non-Latin | 3 | +0.03 [-0.32, +0.55] | 0.33 | too few to read |
| trained by both | bpb | same family | Latin | 6 | -0.10 [-0.12, -0.08] | 0.00 |  |
| trained by both | bpb | same family | all | 10 | +0.04 [+0.01, +0.08] | 0.70 |  |
| trained by both | bpb | same family | non-Latin | 4 | +0.06 [-0.02, +0.14] | 0.50 | too few to read |
| trained by both | bpb | same script only | Latin | 3 | -0.14 [-0.15, -0.10] | 0.00 | too few to read |
| trained by both | bpb | same script only | all | 3 | -0.01 [-0.03, +0.03] | 0.33 | too few to read |
| trained by both | bpb | same subfamily | Latin | 5 | +0.38 [-0.07, +1.07] | 0.40 |  |
| trained by both | bpb | same subfamily | all | 8 | +0.31 [+0.03, +0.76] | 0.88 |  |
| trained by both | bpb | same subfamily | non-Latin | 3 | +0.05 [-0.07, +0.19] | 0.67 | too few to read |
| untrained | acc | same family | Latin | 29 | +0.42 [+0.15, +0.79] | 0.86 |  |
| untrained | acc | same family | all | 52 | +0.44 [+0.25, +0.68] | 0.81 |  |
| untrained | acc | same family | non-Latin | 23 | +0.44 [+0.21, +0.71] | 0.74 |  |
| untrained | acc | same script only | Latin | 20 | +0.04 [-0.04, +0.13] | 0.60 |  |
| untrained | acc | same script only | all | 26 | -0.04 [-0.34, +0.20] | 0.54 |  |
| untrained | acc | same script only | non-Latin | 6 | -0.19 [-1.50, +0.81] | 0.67 |  |
| untrained | acc | same subfamily | Latin | 13 | +1.27 [+0.62, +2.03] | 0.92 |  |
| untrained | acc | same subfamily | all | 20 | +1.93 [+0.91, +3.53] | 0.95 |  |
| untrained | acc | same subfamily | non-Latin | 7 | +3.17 [+0.78, +7.34] | 1.00 |  |
| untrained | bpb | same family | Latin | 29 | +0.44 [-0.04, +0.95] | 0.62 |  |
| untrained | bpb | same family | all | 55 | +0.82 [+0.02, +1.80] | 0.56 |  |
| untrained | bpb | same family | non-Latin | 26 | +1.08 [-0.42, +3.24] | 0.46 |  |
| untrained | bpb | same script only | Latin | 15 | -0.67 [-1.86, +0.75] | 0.13 |  |
| untrained | bpb | same script only | all | 20 | +1.41 [-0.44, +3.59] | 0.65 |  |
| untrained | bpb | same script only | non-Latin | 5 | +5.07 [-0.77, +11.32] | 0.60 |  |
| untrained | bpb | same subfamily | Latin | 24 | +6.57 [+3.87, +9.69] | 0.96 |  |
| untrained | bpb | same subfamily | all | 45 | +6.16 [+4.19, +8.59] | 0.80 |  |
| untrained | bpb | same subfamily | non-Latin | 21 | +6.25 [+3.34, +9.58] | 0.86 |  |

**Language count vs own token share** (deep, scheme A at every L plus AT3 at L15/30/50, trained languages; score per (language, size, cell) = median over the scope's tasks present in every cell; fixed effect per (language, size); coefficient per unit ln L or ln share, accuracy points or % BPB gain; 95 % bootstrap over languages; corr = correlation of ln L and ln share, raw and within (language, size)):

| scope | population | model | term | coefficient | languages | corr raw | corr within | within R2 |
|---|---|---|---|---|---|---|---|---|
| every benchmark | all languages | count only | ln_L | -0.55 [-0.80, -0.37] | 50 | -0.61 | -0.36 | 0.09 |
| every benchmark | all languages | share only | ln_share | +0.49 [+0.31, +0.68] | 50 | -0.61 | -0.36 | 0.08 |
| every benchmark | all languages | joint | ln_L | -0.42 [-0.62, -0.28] | 50 | -0.61 | -0.36 | 0.12 |
| every benchmark | all languages | joint | ln_share | +0.34 [+0.20, +0.48] | 50 | -0.61 | -0.36 | 0.12 |
| every benchmark | all languages | count only | ln_L | -2.14 [-2.88, -1.48] | 50 | -0.61 | -0.36 | 0.14 |
| every benchmark | all languages | share only | ln_share | +3.81 [+3.29, +4.34] | 50 | -0.61 | -0.36 | 0.49 |
| every benchmark | all languages | joint | ln_L | -0.81 [-1.32, -0.49] | 50 | -0.61 | -0.36 | 0.50 |
| every benchmark | all languages | joint | ln_share | +3.54 [+3.00, +4.12] | 50 | -0.61 | -0.36 | 0.50 |
| every benchmark | non-English | count only | ln_L | -0.67 [-0.85, -0.48] | 49 | -0.61 | -0.39 | 0.12 |
| every benchmark | non-English | share only | ln_share | +0.49 [+0.30, +0.69] | 49 | -0.61 | -0.39 | 0.09 |
| every benchmark | non-English | joint | ln_L | -0.52 [-0.66, -0.34] | 49 | -0.61 | -0.39 | 0.15 |
| every benchmark | non-English | joint | ln_share | +0.32 [+0.20, +0.46] | 49 | -0.61 | -0.39 | 0.15 |
| every benchmark | non-English | count only | ln_L | -2.66 [-2.96, -2.26] | 49 | -0.61 | -0.39 | 0.16 |
| every benchmark | non-English | share only | ln_share | +3.81 [+3.26, +4.35] | 49 | -0.61 | -0.39 | 0.50 |
| every benchmark | non-English | joint | ln_L | -0.98 [-1.42, -0.56] | 49 | -0.61 | -0.39 | 0.52 |
| every benchmark | non-English | joint | ln_share | +3.50 [+2.95, +4.06] | 49 | -0.61 | -0.39 | 0.52 |
| every benchmark | tier L8 | count only | ln_L | -0.54 [-0.88, -0.31] | 8 | -0.49 | -0.67 | 0.18 |
| every benchmark | tier L8 | share only | ln_share | +1.03 [+0.63, +1.25] | 8 | -0.49 | -0.67 | 0.19 |
| every benchmark | tier L8 | joint | ln_L | -0.31 [-0.58, -0.23] | 8 | -0.49 | -0.67 | 0.22 |
| every benchmark | tier L8 | joint | ln_share | +0.64 [+0.09, +0.86] | 8 | -0.49 | -0.67 | 0.22 |
| every benchmark | tier L8 | count only | ln_L | -2.06 [-3.12, -1.27] | 8 | -0.49 | -0.67 | 0.30 |
| every benchmark | tier L8 | share only | ln_share | +5.09 [+4.26, +6.68] | 8 | -0.49 | -0.67 | 0.54 |
| every benchmark | tier L8 | joint | ln_L | -0.39 [-0.94, -0.12] | 8 | -0.49 | -0.67 | 0.54 |
| every benchmark | tier L8 | joint | ln_share | +4.60 [+3.42, +6.16] | 8 | -0.49 | -0.67 | 0.54 |
| every benchmark | tier L15 | count only | ln_L | -0.61 [-0.82, -0.37] | 7 | -0.47 | -0.54 | 0.09 |
| every benchmark | tier L15 | share only | ln_share | +0.83 [+0.28, +1.26] | 7 | -0.47 | -0.54 | 0.12 |
| every benchmark | tier L15 | joint | ln_L | -0.33 [-0.52, -0.20] | 7 | -0.47 | -0.54 | 0.14 |
| every benchmark | tier L15 | joint | ln_share | +0.61 [+0.03, +1.05] | 7 | -0.47 | -0.54 | 0.14 |
| every benchmark | tier L15 | count only | ln_L | -2.63 [-3.07, -2.17] | 7 | -0.47 | -0.54 | 0.25 |
| every benchmark | tier L15 | share only | ln_share | +4.32 [+3.84, +5.12] | 7 | -0.47 | -0.54 | 0.46 |
| every benchmark | tier L15 | joint | ln_L | -0.98 [-1.39, -0.56] | 7 | -0.47 | -0.54 | 0.48 |
| every benchmark | tier L15 | joint | ln_share | +3.67 [+3.37, +4.17] | 7 | -0.47 | -0.54 | 0.48 |
| every benchmark | tier L30 | count only | ln_L | -0.46 [-0.80, -0.13] | 15 | -0.16 | -0.20 | 0.01 |
| every benchmark | tier L30 | share only | ln_share | +0.39 [+0.20, +0.67] | 15 | -0.16 | -0.20 | 0.03 |
| every benchmark | tier L30 | joint | ln_L | -0.34 [-0.71, +0.03] | 15 | -0.16 | -0.20 | 0.04 |
| every benchmark | tier L30 | joint | ln_share | +0.34 [+0.14, +0.64] | 15 | -0.16 | -0.20 | 0.04 |
| every benchmark | tier L30 | count only | ln_L | -1.66 [-2.62, -0.81] | 15 | -0.16 | -0.20 | 0.03 |
| every benchmark | tier L30 | share only | ln_share | +3.73 [+3.03, +4.71] | 15 | -0.16 | -0.20 | 0.38 |
| every benchmark | tier L30 | joint | ln_L | -0.46 [-1.42, +0.41] | 15 | -0.16 | -0.20 | 0.38 |
| every benchmark | tier L30 | joint | ln_share | +3.67 [+2.94, +4.62] | 15 | -0.16 | -0.20 | 0.38 |
| every benchmark | tier L50 | share only | ln_share | +0.23 [+0.11, +0.39] | 20 | -0.00 |  | 0.09 |
| every benchmark | tier L50 | share only | ln_share | +3.24 [+2.49, +4.05] | 20 |  |  | 0.58 |
| common benchmarks | all languages | count only | ln_L | -0.59 [-0.72, -0.41] | 49 | -0.61 | -0.36 | 0.18 |
| common benchmarks | all languages | share only | ln_share | +0.50 [+0.31, +0.71] | 49 | -0.61 | -0.36 | 0.14 |
| common benchmarks | all languages | joint | ln_L | -0.46 [-0.56, -0.28] | 49 | -0.61 | -0.36 | 0.24 |
| common benchmarks | all languages | joint | ln_share | +0.34 [+0.23, +0.46] | 49 | -0.61 | -0.36 | 0.24 |
| common benchmarks | all languages | count only | ln_L | -3.09 [-4.23, -2.38] | 49 | -0.61 | -0.36 | 0.16 |
| common benchmarks | all languages | share only | ln_share | +3.17 [+1.69, +4.40] | 49 | -0.61 | -0.36 | 0.18 |
| common benchmarks | all languages | joint | ln_L | -2.19 [-3.37, -1.38] | 49 | -0.61 | -0.36 | 0.25 |
| common benchmarks | all languages | joint | ln_share | +2.40 [+0.69, +3.67] | 49 | -0.61 | -0.36 | 0.25 |
| common benchmarks | non-English | count only | ln_L | -0.58 [-0.74, -0.36] | 48 | -0.60 | -0.39 | 0.14 |
| common benchmarks | non-English | share only | ln_share | +0.47 [+0.30, +0.67] | 48 | -0.60 | -0.39 | 0.14 |
| common benchmarks | non-English | joint | ln_L | -0.41 [-0.55, -0.23] | 48 | -0.60 | -0.39 | 0.21 |
| common benchmarks | non-English | joint | ln_share | +0.34 [+0.23, +0.47] | 48 | -0.60 | -0.39 | 0.21 |
| common benchmarks | non-English | count only | ln_L | -3.62 [-4.41, -2.86] | 48 | -0.60 | -0.39 | 0.16 |
| common benchmarks | non-English | share only | ln_share | +3.12 [+1.65, +4.32] | 48 | -0.60 | -0.39 | 0.18 |
| common benchmarks | non-English | joint | ln_L | -2.52 [-3.65, -1.32] | 48 | -0.60 | -0.39 | 0.25 |
| common benchmarks | non-English | joint | ln_share | +2.31 [+0.71, +3.52] | 48 | -0.60 | -0.39 | 0.25 |
| common benchmarks | tier L8 | count only | ln_L | -0.65 [-0.81, -0.46] | 8 | -0.49 | -0.67 | 0.33 |
| common benchmarks | tier L8 | share only | ln_share | +1.20 [+0.77, +1.77] | 8 | -0.49 | -0.67 | 0.33 |
| common benchmarks | tier L8 | joint | ln_L | -0.39 [-0.48, -0.12] | 8 | -0.49 | -0.67 | 0.40 |
| common benchmarks | tier L8 | joint | ln_share | +0.71 [+0.36, +1.07] | 8 | -0.49 | -0.67 | 0.40 |
| common benchmarks | tier L8 | count only | ln_L | -3.12 [-4.95, -2.28] | 8 | -0.49 | -0.67 | 0.31 |
| common benchmarks | tier L8 | share only | ln_share | +6.23 [+4.17, +10.02] | 8 | -0.49 | -0.67 | 0.36 |
| common benchmarks | tier L8 | joint | ln_L | -1.57 [-2.97, -0.98] | 8 | -0.49 | -0.67 | 0.41 |
| common benchmarks | tier L8 | joint | ln_share | +4.26 [+2.07, +7.85] | 8 | -0.49 | -0.67 | 0.41 |
| common benchmarks | tier L15 | count only | ln_L | -0.49 [-0.75, -0.18] | 7 | -0.47 | -0.54 | 0.14 |
| common benchmarks | tier L15 | share only | ln_share | +0.62 [+0.19, +1.14] | 7 | -0.47 | -0.54 | 0.15 |
| common benchmarks | tier L15 | joint | ln_L | -0.31 [-0.50, -0.07] | 7 | -0.47 | -0.54 | 0.19 |
| common benchmarks | tier L15 | joint | ln_share | +0.42 [+0.05, +0.86] | 7 | -0.47 | -0.54 | 0.19 |
| common benchmarks | tier L15 | count only | ln_L | -3.73 [-4.81, -2.57] | 7 | -0.47 | -0.54 | 0.22 |
| common benchmarks | tier L15 | share only | ln_share | +4.11 [+3.40, +5.36] | 7 | -0.47 | -0.54 | 0.18 |
| common benchmarks | tier L15 | joint | ln_L | -2.66 [-4.00, -1.33] | 7 | -0.47 | -0.54 | 0.26 |
| common benchmarks | tier L15 | joint | ln_share | +2.36 [+1.50, +2.92] | 7 | -0.47 | -0.54 | 0.26 |
| common benchmarks | tier L30 | count only | ln_L | -0.23 [-0.49, +0.08] | 15 | -0.16 | -0.20 | 0.01 |
| common benchmarks | tier L30 | share only | ln_share | +0.50 [+0.28, +0.83] | 15 | -0.16 | -0.20 | 0.11 |
| common benchmarks | tier L30 | joint | ln_L | -0.06 [-0.36, +0.27] | 15 | -0.16 | -0.20 | 0.11 |
| common benchmarks | tier L30 | joint | ln_share | +0.50 [+0.27, +0.82] | 15 | -0.16 | -0.20 | 0.11 |
| common benchmarks | tier L30 | count only | ln_L | -1.13 [-1.98, -0.28] | 15 | -0.16 | -0.20 | 0.01 |
| common benchmarks | tier L30 | share only | ln_share | +2.33 [+1.03, +3.69] | 15 | -0.16 | -0.20 | 0.13 |
| common benchmarks | tier L30 | joint | ln_L | -0.38 [-1.37, +0.47] | 15 | -0.16 | -0.20 | 0.13 |
| common benchmarks | tier L30 | joint | ln_share | +2.28 [+0.98, +3.71] | 15 | -0.16 | -0.20 | 0.13 |
| common benchmarks | tier L50 | share only | ln_share | +0.19 [+0.13, +0.30] | 19 | 0.00 |  | 0.09 |
| common benchmarks | tier L50 | share only | ln_share | +2.03 [-0.41, +3.93] | 19 | 0.00 |  | 0.14 |
| BPB | all languages | count only | ln_L | -2.02 [-2.81, -1.38] | 50 | -0.61 | -0.36 | 0.11 |
| BPB | all languages | share only | ln_share | +5.74 [+5.48, +6.06] | 50 | -0.61 | -0.36 | 0.95 |
| BPB | all languages | joint | ln_L | +0.17 [-0.02, +0.47] | 50 | -0.61 | -0.36 | 0.95 |
| BPB | all languages | joint | ln_share | +5.80 [+5.51, +6.13] | 50 | -0.61 | -0.36 | 0.95 |
| BPB | non-English | count only | ln_L | -2.48 [-2.94, -2.04] | 49 | -0.61 | -0.39 | 0.12 |
| BPB | non-English | share only | ln_share | +5.73 [+5.46, +6.06] | 49 | -0.61 | -0.39 | 0.95 |
| BPB | non-English | joint | ln_L | +0.32 [+0.13, +0.52] | 49 | -0.61 | -0.39 | 0.95 |
| BPB | non-English | joint | ln_share | +5.84 [+5.52, +6.17] | 49 | -0.61 | -0.39 | 0.95 |
| BPB | tier L8 | count only | ln_L | -1.94 [-3.07, -1.14] | 8 | -0.49 | -0.67 | 0.49 |
| BPB | tier L8 | share only | ln_share | +5.06 [+4.76, +5.33] | 8 | -0.49 | -0.67 | 0.96 |
| BPB | tier L8 | joint | ln_L | -0.19 [-0.25, -0.01] | 8 | -0.49 | -0.67 | 0.96 |
| BPB | tier L8 | joint | ln_share | +4.82 [+4.53, +5.09] | 8 | -0.49 | -0.67 | 0.96 |
| BPB | tier L15 | count only | ln_L | -2.61 [-2.70, -2.51] | 7 | -0.47 | -0.54 | 0.32 |
| BPB | tier L15 | share only | ln_share | +5.50 [+5.26, +5.68] | 7 | -0.47 | -0.54 | 0.97 |
| BPB | tier L15 | joint | ln_L | -0.19 [-0.37, -0.06] | 7 | -0.47 | -0.54 | 0.98 |
| BPB | tier L15 | joint | ln_share | +5.37 [+5.01, +5.63] | 7 | -0.47 | -0.54 | 0.98 |
| BPB | tier L30 | count only | ln_L | -1.24 [-1.60, -0.86] | 15 | -0.16 | -0.20 | 0.01 |
| BPB | tier L30 | share only | ln_share | +6.10 [+5.57, +6.56] | 15 | -0.16 | -0.20 | 0.95 |
| BPB | tier L30 | joint | ln_L | +0.80 [+0.36, +1.24] | 15 | -0.16 | -0.20 | 0.95 |
| BPB | tier L30 | joint | ln_share | +6.20 [+5.66, +6.66] | 15 | -0.16 | -0.20 | 0.95 |
| BPB | tier L50 | share only | ln_share | +5.93 [+5.49, +6.45] | 20 |  |  | 0.95 |

**How much of the entry to L50 change each term explains** (joint fit, every benchmark / BPB, applied to each non-English language's ln L and ln share change; mean over languages): acc: observed -0.30, count part -0.44, share part -0.08 (29 languages); bbpb: observed -0.98, count part -0.84, share part -0.85 (29 languages); bpb: observed -1.06, count part +0.18, share part -1.40 (29 languages).

**Clearest single partner examples** (accuracy points, X minus Y, mean over the six sizes with its 95 % t interval, every size the same sign, ranked by z against seed noise; one row per task):

| swap | benchmark | target | relation to X or Y | X - Y | at 1.7B | z |
|---|---|---|---|---|---|---|
| L2 ZH vs A | MultiBLiMP | uk | same subfamily | -18.84 [-26.55, -11.13] | -25.66 | -24.8 |
| L2 ES vs ZH | HellaSwag (Okapi) | pt | same subfamily | +5.47 [+1.25, +9.70] | 11.08 | 23.0 |
| L2 ZH vs A | MultiBLiMP | be | same subfamily | -15.32 [-20.61, -10.02] | -21.67 | -20.2 |
| L2 ES vs ZH | MultiBLiMP | gl | same subfamily | +11.07 [+9.53, +12.61] | 11.42 | 14.6 |
| L2 ES vs ZH | HellaSwag (Okapi) | fr | same subfamily | +3.06 [+0.53, +5.58] | 6.21 | 12.8 |
| L2 ES vs ZH | Global-MMLU | pt | same subfamily | +1.75 [+0.42, +3.07] | 3.93 | 12.1 |
| L2 ZH vs A | MultiBLiMP | bg | same subfamily | -8.94 [-12.79, -5.09] | -13.79 | -11.8 |
| L2 ES vs ZH | MultiBLiMP | ca | same subfamily | +8.87 [+3.45, +14.29] | 16.73 | 11.7 |
| L2 ES vs ZH | MultiBLiMP | pt | same subfamily | +8.33 [+7.09, +9.58] | 9.71 | 11.0 |
| L2 ES vs ZH | LAMBADA | it | same subfamily | +4.31 [+3.49, +5.13] | 3.90 | 10.8 |

**Clearest single adding-languages examples, non-English** (same reading):

| step | benchmark | language | change | at 1.7B | z |
|---|---|---|---|---|---|
| L2->L50 (entry) | HellaSwag (Okapi) | ru | -7.68 [-10.28, -5.07] | -3.61 | -24.8 |
| L2->L50 (entry) | XStoryCloze | ru | -8.31 [-10.47, -6.15] | -5.34 | -22.9 |
| L2->L50 (entry) | HellaSwag (Okapi) | ru | -3.88 [-4.95, -2.81] | -2.89 | -16.3 |
| L8->L50 (entry) | HellaSwag (Okapi) | de | -4.84 [-6.61, -3.08] | -2.22 | -15.7 |
| L8->L50 (entry) | HellaSwag (Okapi) | fr | -4.63 [-6.29, -2.98] | -1.81 | -15.0 |
| L8->L50 (entry) | HellaSwag (Okapi) | it | -3.32 [-4.80, -1.84] | -0.94 | -10.7 |
| L8->L50 (entry) | HellaSwag (Okapi) | es | -3.19 [-4.70, -1.68] | -0.95 | -10.3 |
| L2->L50 (entry) | Global PIQA (parallel) | ru | -8.24 [-12.93, -3.54] | -9.15 | -9.7 |

**Small vs large (sign agreement with 1.7B, every effect).** adding languages acc 90M 0.50 [0.45, 0.55]; adding languages bbpb 90M 0.49 [0.46, 0.53]; adding languages bpb 90M 0.71 [0.61, 0.82]; partner swap acc 90M 0.52 [0.50, 0.54]; partner swap bbpb 90M 0.51 [0.43, 0.56]; partner swap bpb 90M 0.69 [0.65, 0.74]; adding languages acc 175M 0.48 [0.45, 0.52]; adding languages bbpb 175M 0.51 [0.46, 0.56]; adding languages bpb 175M 0.70 [0.59, 0.80]; partner swap acc 175M 0.52 [0.48, 0.58]; partner swap bbpb 175M 0.41 [0.35, 0.47]; partner swap bpb 175M 0.76 [0.72, 0.79]; adding languages acc 350M 0.49 [0.45, 0.56]; adding languages bbpb 350M 0.54 [0.50, 0.59]; adding languages bpb 350M 0.70 [0.59, 0.82]; partner swap acc 350M 0.52 [0.50, 0.55]; partner swap bbpb 350M 0.40 [0.35, 0.45]; partner swap bpb 350M 0.74 [0.69, 0.78]; adding languages acc 600M 0.49 [0.45, 0.53]; adding languages bbpb 600M 0.54 [0.51, 0.58]; adding languages bpb 600M 0.75 [0.63, 0.86]; partner swap acc 600M 0.53 [0.50, 0.57]; partner swap bbpb 600M 0.48 [0.44, 0.51]; partner swap bpb 600M 0.78 [0.75, 0.82]; adding languages acc 1B 0.48 [0.45, 0.51]; adding languages bbpb 1B 0.49 [0.44, 0.53]; adding languages bpb 1B 0.64 [0.54, 0.76]; partner swap acc 1B 0.55 [0.52, 0.59]; partner swap bbpb 1B 0.54 [0.48, 0.59]; partner swap bpb 1B 0.77 [0.73, 0.81].

**Small vs large, 1.7B effect beyond seed noise.** adding languages acc 90M 0.64 [0.45, 0.84] (n=36); adding languages bbpb 90M 0.57 [0.43, 0.69] (n=115); adding languages bpb 90M 1.00 [1.00, 1.00] (n=12); partner swap acc 90M 0.58 [0.53, 0.65] (n=206); partner swap bbpb 90M 0.49 [0.37, 0.64] (n=59); partner swap bpb 90M 0.90 [0.86, 0.95] (n=208); adding languages acc 175M 0.65 [0.51, 0.78] (n=51); adding languages bbpb 175M 0.67 [0.57, 0.79] (n=115); adding languages bpb 175M 1.00 [1.00, 1.00] (n=12); partner swap acc 175M 0.76 [0.72, 0.82] (n=228); partner swap bbpb 175M 0.32 [0.17, 0.58] (n=59); partner swap bpb 175M 0.93 [0.89, 0.97] (n=208); adding languages acc 350M 0.63 [0.50, 0.73] (n=54); adding languages bbpb 350M 0.63 [0.54, 0.74] (n=115); adding languages bpb 350M 1.00 [1.00, 1.00] (n=12); partner swap acc 350M 0.68 [0.63, 0.74] (n=240); partner swap bbpb 350M 0.29 [0.16, 0.58] (n=59); partner swap bpb 350M 0.96 [0.92, 0.98] (n=208); adding languages acc 600M 0.58 [0.49, 0.72] (n=60); adding languages bbpb 600M 0.56 [0.46, 0.67] (n=115); adding languages bpb 600M 1.00 [1.00, 1.00] (n=12); partner swap acc 600M 0.71 [0.59, 0.79] (n=260); partner swap bbpb 600M 0.49 [0.37, 0.71] (n=59); partner swap bpb 600M 0.97 [0.94, 0.99] (n=208); adding languages acc 1B 0.51 [0.35, 0.65] (n=67); adding languages bbpb 1B 0.50 [0.42, 0.60] (n=115); adding languages bpb 1B 1.00 [1.00, 1.00] (n=12); partner swap acc 1B 0.83 [0.76, 0.87] (n=275); partner swap bbpb 1B 0.42 [0.32, 0.60] (n=59); partner swap bpb 1B 0.99 [0.98, 1.00] (n=208).

**Small vs large by target script (partner swaps, beyond seed noise).** Latin acc 90M 0.59 [0.51, 0.67] (n=142, 25 languages); Latin bbpb 90M 0.52 [0.33, 0.83] (n=29, 14 languages); Latin bpb 90M 0.91 [0.86, 0.96] (n=116, 39 languages); non-Latin acc 90M 0.56 [0.42, 0.76] (n=64, 24 languages); non-Latin bbpb 90M 0.47 [0.28, 0.61] (n=30, 10 languages); non-Latin bpb 90M 0.89 [0.82, 0.96] (n=92, 29 languages); Latin acc 175M 0.80 [0.73, 0.86] (n=161, 25 languages); Latin bbpb 175M 0.28 [0.11, 0.62] (n=29, 14 languages); Latin bpb 175M 0.91 [0.85, 0.97] (n=116, 39 languages); non-Latin acc 175M 0.67 [0.63, 0.75] (n=67, 23 languages); non-Latin bbpb 175M 0.37 [0.19, 0.60] (n=30, 10 languages); non-Latin bpb 175M 0.95 [0.89, 0.99] (n=92, 29 languages); Latin acc 350M 0.69 [0.64, 0.76] (n=165, 26 languages); Latin bbpb 350M 0.24 [0.11, 0.56] (n=29, 14 languages); Latin bpb 350M 0.97 [0.94, 1.00] (n=116, 39 languages); non-Latin acc 350M 0.65 [0.48, 0.75] (n=75, 23 languages); non-Latin bbpb 350M 0.33 [0.15, 0.61] (n=30, 10 languages); non-Latin bpb 350M 0.93 [0.87, 0.99] (n=92, 29 languages); Latin acc 600M 0.74 [0.58, 0.84] (n=174, 28 languages); Latin bbpb 600M 0.45 [0.27, 0.80] (n=29, 14 languages); Latin bpb 600M 0.97 [0.93, 0.99] (n=116, 39 languages); non-Latin acc 600M 0.66 [0.55, 0.77] (n=86, 25 languages); non-Latin bbpb 600M 0.53 [0.41, 0.71] (n=30, 10 languages); non-Latin bpb 600M 0.98 [0.93, 1.00] (n=92, 29 languages); Latin acc 1B 0.87 [0.79, 0.93] (n=187, 29 languages); Latin bbpb 1B 0.48 [0.29, 0.76] (n=29, 14 languages); Latin bpb 1B 1.00 [1.00, 1.00] (n=116, 39 languages); non-Latin acc 1B 0.73 [0.59, 0.82] (n=88, 26 languages); non-Latin bbpb 1B 0.37 [0.21, 0.57] (n=30, 10 languages); non-Latin bpb 1B 0.98 [0.94, 1.00] (n=92, 29 languages).

Figures: [by language](pretraining/predictivity_seeds/review3/review3_add_languages_by_language.png) · [partner effects](pretraining/predictivity_seeds/review3/review3_partner_effects.png) · [small vs large](pretraining/predictivity_seeds/review3/review3_small_vs_large.png); per benchmark: `review3_by_benchmark.csv` (175 rows), every example: `review3_examples.csv`.
<!-- END auto:review3-language-effects -->

![Partner effects by relation](pretraining/predictivity_seeds/review3/review3_partner_effects.png)

Population: deep, seed 1904, untrained targets (rule-2 exception), mean over 90M–1.7B, one value per target language;
accuracy tasks gated per size. The L15 and L30 B vs A swaps have no accuracy marker because their untrained
evaluations cover fewer than four sizes.

GitHub: [review3_partner_effects.png](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_partner_effects.png) · [review3_partner_effects.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_partner_effects.csv) · [review3_partner_by_target.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_partner_by_target.csv) · [review3_examples.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_examples.csv) · [review3_by_benchmark.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_by_benchmark.csv)

**Key findings (partners).**
- **A partner language helps untrained languages of its own subfamily, and little else.** Pooled over the six swaps,
  a same-subfamily partner lifts accuracy by +1.9 points [+0.9, +3.5] (20 targets, 95 % positive) and BPB by +6.2 %
  [+4.2, +8.6] (45 targets). The same top-level family alone gives +0.4 points [+0.2, +0.7] and +0.8 % [+0.0, +1.8].
  A shared script alone gives nothing on accuracy (−0.04 [−0.34, +0.20]) and an interval through 0 on BPB.
- **Spanish lifts Romance.** L2 ES vs A on Portuguese HellaSwag: +4.8 points [+1.8, +7.8], every size positive and
  +8.3 at 1.7B. French HellaSwag +2.2 [+0.6, +3.8], Italian +2.0 [+0.5, +3.5]. Portuguese BPB +17.8 % [+16.5, +19.1].
  The list swap at L8 says the same: scheme A (Spanish, French, Italian) beats B (Greek, Persian, Thai) on Portuguese
  HellaSwag by 2.5 points [0.8, 4.2] and on Catalan by 1.6 [0.2, 3.1].
- **Russian lifts East Slavic, the largest effects in the grid.** Swapping Russian for Chinese costs Ukrainian
  MultiBLiMP 18.8 points [11.1, 26.6] (25.7 at 1.7B) and Belarusian 15.3 [10.0, 20.6]; Ukrainian BPB moves by 51 %.
- **Script without family can matter (Cyrillic, through Russian).** Russian (vs Chinese) lifts Kazakh, a Turkic
  language in Cyrillic script, by 1.3 accuracy points [0.7, 1.9] over eight tasks and 26 % BPB [23, 29], and Kyrgyz
  BPB by 20 % [18, 23]. Pooled over every script-only target the accuracy effect is zero, so this is a Cyrillic
  (and possibly loanword) effect, not a general script effect.
- **Partners do not help languages the model already trains.** For targets trained by both lists (B vs A at
  L15/L30, own-share adjusted), a related partner moves accuracy by −0.13 [−0.26, −0.01] and BPB by +0.3 %
  [+0.0, +0.8] (8 targets): transfer shows up where a language has no data of its own.
- **Per benchmark** (`review3_by_benchmark.csv`, same-subfamily partner on untrained targets, bootstrap over
  languages): MultiBLiMP +2.1 [+0.5, +3.8], XNLI +1.8 [+0.1, +3.7], ARC (Okapi) +1.1 [+0.4, +1.9], HellaSwag
  +1.0 [+0.4, +1.7], INCLUDE +1.0 [+0.1, +1.8], Belebele +0.7 [+0.2, +1.2], Global-MMLU +0.6 [+0.4, +0.8]. Knowledge
  benchmarks move least, grammar and commonsense completion most.

**Key findings (adding languages).**
- **The BPB curse is the token share.** Per unit ln share, BPB moves by 5.7 % [5.4, 6.0] and accuracy by 0.39
  points [0.27, 0.52] (A vs AT3, 49 languages; English, whose share AT3 does not change, moves by −0.1). That one
  elasticity, estimated on non-English languages, predicts English's L1 → L2 BPB loss out of sample: −4.2 % observed,
  −0.25 % [−0.64, +0.15] left after the adjustment. Likewise for Russian at L2 → L8 (−6.7 % observed, +0.1 % left).
  After the adjustment, adding languages slightly helps non-English BPB (+0.6 % at L8 → L15, +0.4 % at L30 → L50) and
  slightly hurts it at L15 → L30 (−0.5 %).
- **The accuracy curse is small and only partly share.** Non-English accuracy falls by 0.1–0.2 points per step
  (L8 → L15 −0.19 [−0.24, −0.14], L30 → L50 −0.10 [−0.16, −0.04]), and about 0.1 point per step remains after the
  share adjustment. From entry to L50, the L8 languages lose 0.6 points [0.4, 0.7], the L15 ones 0.2 [0.1, 0.4], the
  L30 ones 0.1 [0.0, 0.2]: the languages that lose most share lose most. Russian, from 50 % at L2 to 10 % at L50,
  loses 2.0 points (HellaSwag 3.9 [2.8, 4.9], INCLUDE 4.1 [2.6, 5.6]).
- **English at a fixed 50 % share pays a small curse.** From L2 to L50 English loses 0.6 accuracy points
  [0.5, 0.8] and 0.45 % BPB [0.1, 0.8] (deep; shallow 0.4 points and 0.6 %), in line with rq15's under-1 % BPB bound.
  Halving its data (L1 → L2) costs 1.35 points [0.9, 1.8], HellaSwag 4.5.
- **Tier, not script or family, orders the loss.** By script, Cyrillic languages lose most (−0.8 points, 3
  languages, interval [−2.0, −0.2] driven by Russian), Latin −0.3, other scripts −0.15; Indo-European −0.3 against
  −0.3 for other families. With three Cyrillic languages and one of them Russian, the script split is not a finding.

**Key findings (small vs large).**
- **BPB effects keep their sign; single-task accuracy effects mostly do not.** For partner swaps, the sign at a proxy
  matches 1.7B on 69–78 % of (contrast, task) BPB effects and on 90–99 % of those whose 1.7B effect clears seed noise.
  For accuracy it is 52–55 % on every effect and 58–83 % on the ones that clear seed noise (0.83 [0.76, 0.87] at 1B,
  0.58 [0.53, 0.65] at 90M). The adding-languages accuracy effects are a coin flip per task at every size (0.48–0.50):
  the curse is a small average over tasks, not a reproducible per-task effect.
- **So read the direction from BPB at a proxy, and from the language mean, not the single task, on accuracy.** The
  Romance and Slavic examples above have the same sign at every size, which is what the size interval encodes.

**Key findings (script without Latin).**
- **The subfamily effect holds on both sides of the Latin split.** Same-subfamily partner on untrained targets:
  Latin +1.3 accuracy points [+0.6, +2.0] (13 targets) and +6.6 % BPB [+3.9, +9.7] (24); non-Latin +3.2
  [+0.8, +7.3] (7) and +6.3 % [+3.3, +9.6] (21). The family-only effect is +0.4 on both sides (Latin [+0.2, +0.8],
  non-Latin [+0.2, +0.7]).
- **A shared Latin script alone does nothing; a shared non-Latin script alone is Cyrillic and reaches BPB only.**
  Latin script-only: +0.04 points [−0.04, +0.13] (20 targets), −0.7 % BPB [−1.9, +0.8] (15). Non-Latin script-only:
  −0.2 points [−1.5, +0.8] (6 targets) and +5.1 % BPB [−0.8, +11.3] (5, at the readability floor). In the two L2
  swaps that drop Russian it is +15 % and +14 % BPB (Kazakh, Kyrgyz, Mongolian): Russian lifts Cyrillic Turkic and
  Mongolic BPB but not their accuracy.
- **Adding languages, by script.** Entry to L50 on non-Latin languages −0.3 points [−0.7, −0.1] (12), Latin −0.3
  [−0.4, −0.2] (17): no script difference. Cyrillic alone (3 languages) is too few to read.
- **Small vs large does not depend on the script either.** Partner swaps, effects beyond seed noise at 1.7B: BPB sign
  agreement 0.91–1.00 (Latin) and 0.89–0.98 (non-Latin); accuracy 0.59–0.87 and 0.56–0.73.

**Key findings (language count vs own token share).**
- **BPB follows the share alone.** Jointly, BPB moves +5.8 % [+5.5, +6.1] per unit ln share and +0.2 % [−0.0, +0.5]
  per unit ln L (all languages; within R² 0.95). Alone, ln L reads −2.0 % [−2.8, −1.4], which is the share it
  stands in for. Per language (15 languages with AT3 and three L, bootstrap over sizes): the share coefficient
  is positive beyond its interval in all 15; the count coefficient is small (median −0.12), negative beyond its
  interval in 6 and positive in none. In accuracy, 4 of 15 languages have a count coefficient below 0 and 4 a share
  coefficient above 0 beyond their intervals (medians −0.33 and +0.45).
- **Accuracy and bBPB carry a count effect at a fixed share.** Jointly, accuracy moves −0.42 points [−0.62, −0.28]
  per unit ln L and +0.34 [+0.20, +0.48] per unit ln share; bBPB −0.8 % [−1.3, −0.5] and +3.5 % [+3.0, +4.1]. On the
  common benchmarks the count term is larger for bBPB (−2.2 % [−3.4, −1.4]) and the same for accuracy (−0.46
  [−0.56, −0.28]). Per doubling of L at a fixed share: −0.29 accuracy points, −0.6 % bBPB, +0.1 % BPB.
- **How much of the entry to L50 change each explains** (joint fit applied to each non-English language's own ln L
  and ln share change, mean over 29 languages): accuracy −0.30 observed, −0.44 count, −0.08 share; bBPB −0.98,
  −0.84, −0.85; BPB −1.06, +0.18, −1.40. The accuracy "curse" is the count, the BPB one is the share, bBPB is half
  each.
- **By tier**, accuracy: L8 languages count −0.31 [−0.58, −0.23] and share +0.64 [+0.09, +0.86]; L15 −0.33
  [−0.52, −0.20] and +0.61 [+0.03, +1.05]; L30 −0.34 [−0.71, +0.03] and +0.34 [+0.14, +0.64]. L50 languages have
  one L, so share only (+0.23 [+0.11, +0.39]).

**Key findings (task level and three scorings).**
- **Task-level distribution** (`review3_task_level_summary.csv`, one benchmark in one language per row). Same-subfamily
  partner, accuracy: median +0.6 points (IQR +0.0 to +1.7) over 346 tasks of 25 languages, 25 % with a size interval
  above 0 and 2 % below. Unrelated targets: median 0.0, 5 % above and 3 % below (the false-positive floor). Adding
  languages, entry to L50, accuracy: median −0.3 (IQR −0.9 to +0.0), 16 % below 0 and none above; bBPB median −1.1 %,
  19 % below.
- **The three scorings agree on the examples.** On the clearest accuracy examples the language's BPB moves the same
  way and more (Portuguese +21.9 % with Spanish instead of Chinese, Ukrainian −50.7 % with Chinese instead of
  Russian); where a bBPB twin exists (English L1 → L2) it moves the same way (HellaSwag −3.8 %, ARC −11.9 %, Global-MMLU −6.1 %).
- **bBPB small vs large is at or below chance for partner swaps** (0.29–0.49 on effects beyond seed noise): its swap rows are
  trained-by-both targets only, where the partner effect itself is near zero.

![Partner effects as a heatmap](pretraining/predictivity_seeds/review3/review3_partner_effects_heatmap.png)

GitHub: [review3_partner_effects_heatmap.png](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_partner_effects_heatmap.png) · [CSV](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_partner_effects_heatmap.csv) · paper version `review3_partner_effects_heatmap_paper.png`

![The clearest examples, per size and in three scorings](pretraining/predictivity_seeds/review3/review3_examples_heatmap.png)

GitHub: [review3_examples_heatmap.png](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_examples_heatmap.png) · [CSV](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_examples_heatmap.csv) · paper version `review3_examples_heatmap_paper.png`

![Count vs share](pretraining/predictivity_seeds/review3/review3_count_vs_share_heatmap.png)

GitHub: [review3_count_vs_share_heatmap.png](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_count_vs_share_heatmap.png) · [CSV](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_count_vs_share_heatmap.csv) · [review3_count_vs_share.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_count_vs_share.csv) · [by language](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_count_vs_share_by_language.csv) · paper version `review3_count_vs_share_heatmap_paper.png`

![Per benchmark](pretraining/predictivity_seeds/review3/review3_by_benchmark_heatmap.png)

GitHub: [review3_by_benchmark_heatmap.png](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_by_benchmark_heatmap.png) · [CSV](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_by_benchmark_heatmap.csv) · [review3_task_level_summary.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_task_level_summary.csv)

Population for the four heatmaps: deep, seed 1904, 90M–1.7B; * marks a 95 % interval excluding 0 (bootstrap over
target languages for the partner and benchmark maps, over languages for count vs share, t over sizes for the
examples); colour scaled per panel, per scoring, per column or per row as each caption says; white = no value.

**Limitations.**
- **Language count is confounded with token share.** The adjustment rests on one elasticity estimated across
  languages from the temperature contrast, which also moves the partners' shares; it is a linear approximation in ln
  share. English is the only language whose share does not move with L. The joint fit separates the two only as
  far as the AT3 contrast moves the share at a fixed L (within correlation −0.36), and it is linear in ln L and
  ln share.
- **One seed per effect.** Every effect is read on seed 1904; replicate seeds give the noise yardstick only (three
  seeds at 175M/600M/1B, a handful of cells), and their RMS is pooled per benchmark family.
- **The swaps are few and confounded with data.** Three L2 partners and three B vs A list swaps. ES repeats Spanish
  3.5 times at 1.7B (RULES.md, "Second-language repetition"), which the unrelated-target baseline absorbs only if it
  is a uniform shift. Untrained-language evaluations cover the deep L1/L2/L8 cells fully and L15/L30 B partly.
- **Relatedness labels are coarse.** `languages.json` gives Chinese no subfamily and labels Japanese's script
  "Kanji and Kana", not Han, so the Chinese partner's +7.4 % BPB [5.9, 8.9] on Japanese counts as unrelated. Close
  varieties (Nynorsk with Norwegian, Galician with Spanish) inflate the subfamily effect.
- **Per-benchmark and per-language intervals are over six sizes** (five degrees of freedom), and the population of
  gated tasks changes across sizes (rule 13); the tables carry the task counts.

**Follow-ups.**
- The share-adjustment with the elasticity estimated per resource tier, to test whether the BPB residual (help at
  L8 → L15 and L30 → L50, hurt at L15 → L30) survives a non-linear share response.
- The Japanese–Chinese and Cyrillic-Turkic cases with a script label on characters rather than on writing systems.
- Re-read the L15/L30 B vs A accuracy swaps once their untrained evaluations reach four sizes.

![Each language from its first L to L50](pretraining/predictivity_seeds/review3/review3_add_languages_by_language.png)

GitHub: [review3_add_languages_by_language.png](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_add_languages_by_language.png) · [review3_add_languages_by_language.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_add_languages_by_language.csv) · [review3_add_languages_by_step.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_add_languages_by_step.csv) · [review3_own_share_elasticity.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_own_share_elasticity.csv)

![Small vs large](pretraining/predictivity_seeds/review3/review3_small_vs_large.png)

GitHub: [review3_small_vs_large.png](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_small_vs_large.png) · [review3_small_vs_large.csv](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq06_language_transfer/pretraining/predictivity_seeds/review3/review3_small_vs_large.csv)

## Extensions from other sweeps

None. The language-transfer analysis exists on the ladder only (`predictivity_seeds`, `predictivity`).
The 36-model sweep evaluated 12 languages, with no per-language BPB and no
never-trained language, so neither the leave-one-language-out fit nor the panel
question could be asked of it. Its numbers would not be pooled with the
ladder's in any case (a different harness, task set and reference size).

## Files

- `pretraining/<pool>/rq5_transfer.csv`, `rq5_transfer_summary.csv`,
  `rq5_transfer.png`: the paper's language-transfer table and figure.
- `…/bpb_curves.png`: per-cell per-language BPB curves.
- `…/facts.json`: the numbers the paper quotes.
- `pretraining/predictivity/language_panel.{png,csv}`: the minimal language
  panel (`language_panel.py`).
- `pretraining/predictivity_seeds/review3/review3_*`: the score effects of the
  language mix (`review3_language_effects.py`): adding languages, partner swaps,
  per benchmark, examples, small vs large.
