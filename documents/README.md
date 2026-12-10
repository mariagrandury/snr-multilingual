# Documents

Static documents:

- snr_allenai_pretraining_english_paper.pdf: Paper presenting the original Signal-to-Noise framework that inspired this project, it is only focused on English and we want to extend it to multilingual benchmarks.
- snr_multilingual_preliminary.pdf: Thesis of one member of the team with preliminary results about this project, the code used for this report is under "preliminary_analysis/".
- research_proposal_{detailed,high_level}.pdf: Motivation and research plan for the project.
- paper_submission_arr.pdf: The paper as submitted to ARR.
- snr_predictivity_report.pdf: The predictivity-sweep report, rebuilt by `scripts/refresh_analysis.sh`.
- slides_pitch_rqs_202609.pdf: The September 2026 pitch of the research questions.

Slides (Work in progress):

- slides.md: Source to generate slides using slidev with the scholarly theme.
- slides_paper.md: The paper's talk, same theme.

## Research-question compendium

[research-questions.html](research-questions.html) is the single reference for
every RQ: the seven of the original programme, the seven asked of the
instruments, and five proposals. Each entry carries the question, a one-line
answer, the setup and formulas with links to the script that produced them, the
detailed numbers, and follow-ups. The source loads its figures from `public/`
by relative path; `python3 scripts/inline_artifact.py` (from the repo root) writes a copy with them
inlined as data URIs to `documents/build/research-questions.html` (gitignored).

It is also published as an artifact:
<https://claude.ai/code/artifact/b8dbd107-ef4f-4f57-852b-84ab7e011419>.
Publish that inlined copy; re-publishing the same file path updates that URL.
The file has no `<html>`/`<body>` wrapper because the artifact host supplies one; browsers
supply it too, so opening the file directly works.

## Keeping all of it current

`bash scripts/refresh_analysis.sh` (from the repo root) is the one command to
run after new eval results land. It fetches the ladder report, re-runs the
analysis, regenerates every figure below, rebuilds the report PDF and the
compendium, refuses to finish if a slide points at a missing or stale figure,
and builds the deck. Its last step, `figures/facts.py`, writes the headline
numbers to `ladder-facts.json` and prints every one that moved since the
previous run, which is how the hand-written prose gets found and fixed.

Four figures the deck shows are drawn on the cluster from the training logs
and cannot refresh here: `ladder_report_loss.png` and the three
`pretrain_progress_*.png`. The check names them separately so they are not
mistaken for a pipeline failure.

## Deck figures

`figures/` regenerates every PNG under `public/ladder/` from the published
ladder report. `data.py` resolves that report exactly as the analysis does
(`snr.download.ladder.ladder_dir`: an explicit path, then `$SNR_LADDER_DIR`,
then a download from the Hub), `style.py` holds the one palette all of them
share, and `predictivity.py` holds the RQ6 measurements.

```bash
cd documents/figures
for f in fig_setup fig_languages fig_benchmarks fig_predictivity fig_rq6_sketch \
         fig_benchmark_predictivity fig_rqs fig_appendix; do
  python3 $f.py
done
python3 fig_from_analysis.py    # after src/signal-and-noise/analysis/report_figures/make_figures.py
```

- `fig_setup.py`: the planned grid and what happened in each cell, the 90M
  optimizer timescale, the seed holdout, and each design axis' effect on final
  loss in units of the seed noise.
- `fig_languages.py`: bits per byte gained per language, English against the rest.
- `fig_benchmarks.py`: the smallest size at which each benchmark family clears
  chance in each language, and bits per byte against the surviving benchmarks.
- `fig_predictivity.py`: smallest predictive proxy size, overall and per language.
- `fig_rq6_sketch.py`: RQ6 in the shape the team sketched, plus the measurement
  behind it.
- `fig_benchmark_predictivity.py`: the benchmark suite against per-language bits
  per byte on the proxy question, once both have shared tasks to score.
- `fig_rqs.py`: the seven instrument questions, `rq_a1`…`rq_b3` — which
  benchmarks scale, which are stable, which languages gain from scale, which
  separate the models, how early the ranking settles, how small a suite can be,
  and which surrogate carries the decision.
- `fig_appendix.py`: the appendix heatmaps under `public/ladder/appendix/` — two
  overviews (benchmark by size pair, language by size pair) plus one per
  language. `da_per_benchmark.py` writes the slides that reference them, so run
  this whenever that appendix is regenerated.
- `fig_from_analysis.py`: rasterises the report figures the deck reuses
  (`fig1_gate`, `fig3_reliability_map`, `fig4_subset_sweep`), which
  `make_figures.py` writes as PDFs.

Per-language figures cover `configs/languages.json` `groups.trained`, the 50
languages of the L50 mixture. `groups.main` is the older 12-language set the
earlier decks used.
