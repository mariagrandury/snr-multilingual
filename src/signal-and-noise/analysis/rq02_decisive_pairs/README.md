# Decision accuracy on the decisions the reference makes

**Question.** Does a proxy rank the design decisions better once the pairs the 1.7B reference itself cannot separate from seed noise are left out?

[DA-size](../rq02_decision_accuracy/README.md) counts every pair of design variants, including pairs whose 1.7B scores differ by less than seed noise. On those pairs the reference's order is random. A proxy that "misses" it has missed nothing, yet these pairs pull every DA toward 0.5. The [permutation null](../rq02_permutation_null/README.md) asks how far DA lies from chance. This analysis asks how much of the gap to 1 comes from the reference's own noise.

## Setup

**Setup.**
- **Measured.** We measure DA-size on the pairs that the 1.7B reference separates by more than seed noise.
- **Models and pairs.** We use the seed-1904 runs of every language setting, ladder and data build. The proxies (90M–1B) are compared against the final 1.7B checkpoint, on pairs that differ on any number of design axes.
- **Decisive pairs.** A pair is decisive for a task when its 1.7B gap exceeds k √2 times the task's seed standard deviation, for k ∈ {1, 2}. The factor √2 turns the noise of one run into the noise of a difference of two runs. A task's seed standard deviation is the standard deviation of its final score across seeds, from the replicate seeds only, with the variance pooled over the replicated cells (175M, 600M and 1B). Seed 1904 is left out because on some cells it sits off its two replicates on BPB. The reference-noise tables (`auto_reference_noise.py`) use the same definition.
- **Assumption.** There are no replicates at 1.7B, so the threshold assumes that seed noise does not grow with size.
- **Tasks.** Every line reads the same tasks: the benchmark tasks and their bBPB twins with a seed standard deviation and at least three decisive pairs at k = 2, above chance at the proxy and at 1.7B, and the per-language BPB of the 50 trained languages. Each line divides the matching pairs by the comparable pairs, summed over tasks, so a task weighs by its pairs: on BPB English holds 9 % of the decisive pairs at k = 2, and the mean over the 50 languages is lower at 600M (0.88 against 0.95, `da_cell_mean` in the CSV, as in the definition table of the DA appendix).

- **Snapshot.** The 2026-10-11 report (detrended checkpoint noise), tables regenerated with the replicate seed sd on 2026-12-10 and the prose re-read against them, pool `predictivity` (seed 1904, every ladder and data build), proxies 90M–1B against the 1.7B final.
- **Decision accuracy.** DA-size, no reliability filter, multi-axis and mono-axis pairs (rule 15), pooled as matching over comparable pairs. Gate `predictivity` at the proxy and at 1.7B (rule 1). A cell needs 3 kept pairs (rule 5).
- **Decisive pairs.** A pair is kept when its 1.7B gap exceeds K × √2 × the task's seed sd, K ∈ {1, 2} (√2: the sd of a difference of two runs). The seed sd is `utils.replicate_seed_sd`, which `decisive_pairs.py` and `auto_reference_noise.py` both read: per task, the square root of the within-cell variance of the final score pooled over the replicated cells (175M and 600M deep A L1/L2/L50, 1B deep L1/L2/L30-A/L30-B in `predictivity_seeds`), from the two replicate seeds only. Seed 1904 is left out because on some cells it sits off its replicates on BPB (600M L2/L50, `seed_offset.csv`). It is not the [design-decisions analysis](../rq05_design_decisions/README.md)' seed sd (the median over the deep data-A cells, seed 1904 included), which these tables used until 2026-12-10; `auto_reference_noise.py`'s `decisive_check.csv` reads both. There are no replicates at 1.7B, so the threshold assumes the seed noise does not grow with size (the [noise analysis](../rq03_noise_and_snr/README.md) finds it near size-invariant).
- **Population.** Every line reads the same tasks: those with a seed sd and at least 3 decisive pairs at K = 2, so the lines differ by their pairs alone (rule 13). The bBPB twins now have replicates (their store holds the seed runs), so "Benchmarks" here includes them, as in the rq02 figures.

## Decisive pairs

![DA-size on decisive pairs, multi-axis](pretraining/predictivity/decisive_pairs_da_size_paper.png)

DA-size (no filter, multi-axis pairs, gate `predictivity`) on every pair and on the decisive pairs, and the share of pairs kept. [PNG](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq02_decisive_pairs/pretraining/predictivity/decisive_pairs_da_size_paper.png) · [CSV](https://github.com/mariagrandury/snr-multilingual/blob/main/src/signal-and-noise/analysis/rq02_decisive_pairs/pretraining/predictivity/decisive_pairs_da_size_paper.csv)

Key findings:

- **Benchmark DA rises on decisive pairs.** On the same 846–978 tasks, multi-axis DA-size goes from 0.58–0.59 on every pair to 0.65–0.67 above one seed sd and 0.72–0.75 above two, so part of the gap to 1 is the reference's own noise and not the proxy's.
- **Most benchmark pairs are not decisive.** One seed sd keeps 46 % of the comparable pairs and two keep 19 %, so on a single benchmark task the reference separates few of the design pairs.
- **BPB is near perfect on decisive pairs.** It reads 0.86–0.98 above one seed sd and 0.95–0.99 above two, with 79 % and 59 % of the pairs kept. Its dip at 600M shrinks, from 0.79 on every pair to 0.86 and 0.95.
- **Mono-axis decisions gain less.** On 496–588 tasks, benchmark DA goes from 0.55–0.58 on every pair to 0.60–0.63 above one seed sd and 0.64–0.68 above two, on 49 % and 21 % of the pairs.

Follow-ups:

- **A seed sd measured at 1.7B.** Replicates at the reference would remove the size-invariance assumption.
- **Decisive pairs inside the reliable-task verdict.** Reading `above_66_either` on decisive pairs would separate tasks that rank badly from tasks whose reference cannot rank.

<!-- BEGIN auto:decisive-pairs (decisive_pairs.py --pool predictivity) -->
## Results

Pool `predictivity`, seed sd from `predictivity_seeds`. A pair counts when both proxies and both reference runs have a score. A cell is gated at the proxy and at 1.7B (rule 1). Every line reads the tasks with 3 decisive pairs at the largest K (rule 5), so the lines differ by their pairs alone. Regenerate with `python analysis/rq02_decisive_pairs/decisive_pairs.py --pool predictivity`.

![DA-size on decisive pairs](pretraining/predictivity/decisive_pairs_da_size_both_axes.png)

Pooled DA-size, followed by the number of tasks and the share of the comparable pairs kept:

| pairs | population | pairs kept | 90M | 175M | 350M | 600M | 1B |
|---|---|---|---|---|---|---|---|
| multi-axis | Benchmarks | every pair | 0.587 (846; 100%) | 0.579 (876; 100%) | 0.591 (897; 100%) | 0.585 (936; 100%) | 0.588 (978; 100%) |
| multi-axis | BPB | every pair | 0.926 (50; 100%) | 0.916 (50; 100%) | 0.848 (50; 100%) | 0.789 (50; 100%) | 0.899 (50; 100%) |
| multi-axis | Benchmarks | reference gap > 1 x sqrt(2) seed sd | 0.659 (846; 46%) | 0.648 (876; 46%) | 0.668 (897; 46%) | 0.658 (936; 46%) | 0.663 (978; 46%) |
| multi-axis | BPB | reference gap > 1 x sqrt(2) seed sd | 0.981 (50; 79%) | 0.976 (50; 79%) | 0.915 (50; 79%) | 0.860 (50; 79%) | 0.967 (50; 79%) |
| multi-axis | Benchmarks | reference gap > 2 x sqrt(2) seed sd | 0.733 (846; 19%) | 0.722 (876; 19%) | 0.747 (897; 19%) | 0.734 (936; 19%) | 0.747 (978; 19%) |
| multi-axis | BPB | reference gap > 2 x sqrt(2) seed sd | 0.994 (50; 59%) | 0.993 (50; 59%) | 0.953 (50; 59%) | 0.947 (50; 59%) | 0.990 (50; 59%) |
| mono-axis | Benchmarks | every pair | 0.577 (496; 100%) | 0.557 (515; 100%) | 0.567 (529; 100%) | 0.550 (557; 100%) | 0.553 (588; 100%) |
| mono-axis | BPB | every pair | 0.892 (48; 100%) | 0.891 (48; 100%) | 0.824 (48; 100%) | 0.630 (48; 100%) | 0.843 (48; 100%) |
| mono-axis | Benchmarks | reference gap > 1 x sqrt(2) seed sd | 0.631 (496; 49%) | 0.601 (515; 49%) | 0.623 (529; 49%) | 0.603 (557; 49%) | 0.604 (588; 49%) |
| mono-axis | BPB | reference gap > 1 x sqrt(2) seed sd | 0.991 (48; 73%) | 0.989 (48; 73%) | 0.913 (48; 73%) | 0.679 (48; 73%) | 0.963 (48; 73%) |
| mono-axis | Benchmarks | reference gap > 2 x sqrt(2) seed sd | 0.674 (496; 21%) | 0.642 (515; 21%) | 0.677 (529; 21%) | 0.659 (557; 21%) | 0.659 (588; 21%) |
| mono-axis | BPB | reference gap > 2 x sqrt(2) seed sd | 0.995 (48; 46%) | 0.998 (48; 46%) | 0.983 (48; 46%) | 0.904 (48; 46%) | 0.988 (48; 46%) |

Table: `decisive_pairs_da_size_both_axes.csv`.
<!-- END auto:decisive-pairs -->
