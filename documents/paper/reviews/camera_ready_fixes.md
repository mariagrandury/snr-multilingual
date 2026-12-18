# Camera-ready fixes

Fixes left for the camera-ready. Each says what is wrong, what it moves and how to fix it.

## Code

### `utils.finals` returns non-final bBPB rows

- **What:** `src/signal-and-noise/analysis/utils.py`, `finals`, returns 71 bBPB rows from 11 cells that are not at the end of training (frac 0.1 to 0.7, for example 1.7B L2-ZH at 10%). The ARR review scripts filter `frac > 0.99` themselves. The paper's own figures and tables do not.
- **Effect (measured in the round-4 audit):**
  - bBPB "all (906)": at most 0.0002
  - bBPB "paired fixed (353)": at most 0.0005 (multi-axis 90M: 0.7028 → 0.7024)
  - accuracy: 0
  - Task counts do not change, and no two-decimal number in the paper changes.
- **Fix:** filter `frac > 0.99` (or `FRAC_TOL`) inside `finals`. Then drop the local filters in the `review_*.py` scripts, regenerate with `FORCE=1 bash scripts/refresh_analysis.sh` and check `documents/figures/facts.py`.
- **Script and table:** ported to `src/signal-and-noise/analysis/rq02_decision_accuracy/review_finals_effect.py` → `pretraining/predictivity/review/finals_effect.csv`, `finals_effect_nonfinal_rows.csv` (2026-12-08; the scratch originals are lost). Reproduces the numbers above.

### `check_rules.py` rule 18 false positive on `review_english_reading.py`

- **What:** rule 18 flags any file that has both a string literal containing `_paper` and a `save(` call. `rq13_english_only/review_english_reading.py` only reads `snr_apertus_vs_snr_allenai_paper.csv` (line 114) and writes no `_paper` artifact.
- **Fix:** in `check_paper_writers`, flag only files whose `_paper` literal is passed to a save call. Alternatively, have `rq07_external_frameworks/analyze.py` export the path as a constant that the review script imports.

### 3B node-hours undercounted in the cost accounting

- **What:** `compute_cost.py` gives 1,216 node-hours per 3B run (7,330 for six). That is below the physical floor of about 1,537 node-hours from the fastest logged 3B step (145,200 iterations × 1.814 s × 21 nodes). The iteration-time estimate is 1,630.
- **Likely cause:** `sacct -X` without `-D` keeps only the latest instance of a requeued job, and the 3B runs were requeued around 2026-09-20.
- **Fix:** rerun the query with `-D` (read-only, on the cluster), then update `plan/compute-costs.{md,json}`, row L7 of `details/arr-review-numbers.md` and `details/arr-beyond-3b-plan.md`.
- **Already changed since the submission:** the camera-ready prints 42,900 pretraining and 11,000 other node-hours, 215,600 GPU-hours (`verify_paper_results.py` from `plan/compute-costs.json`, 2026-12-09), against the submission's hand-set 40,500 / 9,300 / 199,200, which the reviews quote. Even 215,600 is a lower bound until the `-D` rerun.

### Re-evaluate checkpoints scored before the 2026-09-04 pipeline switch

- **What:** checkpoints evaluated before the worker pool (2026-09-04, deployed by 2026-09-07) still carry the old batched `lm_eval` scores, because the per-task gate (`src/evals/scripts/_eval_status.py`) never re-runs a task that has results. Old against new moves 3.4–3.5 % of metrics (max 0.0200), against a same-settings floor of 0.5 % (max 0.0020) (`src/evals/scripts/evaluate.sbatch`, prefix-caching comment). The offset is time-correlated, so the noise window can read it as checkpoint noise. The decision has been open since `plan/todos/status-09-08.md`.
- **Which (estimated offline):** the first ladder-report snapshot (`origin/data/ladder-report` at `cfbe4e01`, 2026-09-07 23:11) has benchmark scores for 353 checkpoints of 36 cells. Its per-size counts match the 364 batched jobs `eval_timing.py` listed on 2026-09-06 (`plan/todos/status-09-06.md`). The 170 at 90M and 175M are the retired batch-504 cells, which are not in the analysis. The 183 that the current report still reads are in 19 deep cells:
  - 350M: 60 checkpoints, L ∈ {1, 2, 8, 15, 30, 50}, seed 1904. All ten tenths, final included.
  - 600M: 79 checkpoints. The same six L at seed 1904, plus L1 seeds 313 and 64. All ten tenths, final included.
  - 1B: 20 checkpoints, L8 and L50. All ten tenths, final included.
  - 1.7B: 24 checkpoints, L1, L8 and L30. 5–40 % only, so no window point and no final.
  - **Noise window and finals:** the 80, 90 and 100 % points of 16 cells (350M, 600M, 1B) are batched, while 85 and 95 % were added by the worker pool after 2026-09-22. So every noise window of those cells mixes the two pipelines. Their finals are also batched, and all 16 are among the finals the paper reads (they match `finals(ladder_frame('predictivity_seeds', above_reference=True))`), the L axis at 350M and 600M included.
- **Selector:** an eval dir is batched exactly when it has no `job.json`, a file `evaluate.sbatch` only writes since the switch (`eval_timing.py` classifies by the same test). Only the tasks those dirs hold need re-running, because every task added later was scored by the worker pool. Hiding the batched dirs from the gate (a rename inside `harness/` that drops the `eval_` prefix) makes the watcher re-submit exactly those tasks on the due grid. `results_io.collect`, `ladder_report.py` and `diff_scores.py` glob `eval_*` too, so they stop reading the old scores. Batched-only tasks at off-grid iterations or tasks since dropped from `auto` disappear from the report. The analysis reads neither.
- **Cost (estimated):** per size, the 2026-09-06 batched tasks (350M 5,600 / 59 jobs, 600M 5,871 / 79, 1B 2,790 / 20, 1.7B 1,864 / 24) priced with the worker-pool fit in `plan/compute-budget.md` (`a + b × ⌈tasks/4⌉`). That gives about 40 node-hours burned, or about 160 GPU-hours at 4 GPUs per node, and about 80 node-hours requested by `eval_minutes` (10 min overhead, × 1.15). The ~19 node-hours in the 09-08 status note predates the fit. BPB is scored separately and is not affected.
- **Commands** (login node, `snr` env, after the author approves; step 3 renames files and steps 5–6 submit jobs):
  ```bash
  cd /iopsstor/scratch/cscs/mariagrandury/Projects/snr-multilingual/src/evals/scripts
  # 1. confirm the count (read-only): batched dirs that hold results, sizes the analysis reads
  python3.11 - > ~/batched_eval_dirs.txt <<'PY'
  import sys; from collections import Counter; from pathlib import Path
  from eval_timing import scan, DEFAULT_LOGS_ROOT, DEFAULT_ENTITY, DEFAULT_PROJECT
  rs = [r for r in scan(Path(DEFAULT_LOGS_ROOT) / DEFAULT_ENTITY / DEFAULT_PROJECT, None)
        if r["pipeline"] == "batched" and r["tasks"] and r["size"] not in ("90M", "175M")]
  print(len(rs), "dirs,", len({r["name"] for r in rs}), "checkpoints,",
        len({r["name"].rsplit("-iter", 1)[0] for r in rs}), "cells,", sum(r["tasks"] for r in rs), "tasks",
        sorted(Counter(r["size"] for r in rs).items()), file=sys.stderr)
  print("\n".join(str(r["dir"]) for r in rs))
  PY
  # expect ~183 checkpoints in 19 cells; stop here if it differs much
  cd ../../pretrain
  python3.11 auto_evals_cscs.py --stop                  # 2. no pass while dirs are renamed
  while read d; do echo mv "$d" "$(dirname "$d")/batched_$(basename "$d")"; done < ~/batched_eval_dirs.txt | head   # 3a. dry-run
  while read d; do mv "$d" "$(dirname "$d")/batched_$(basename "$d")"; done < ~/batched_eval_dirs.txt               # 3b. hide (undo: same loop reversed)
  python3.11 auto_evals_cscs.py --size 350M,600M,1B,1.7B --dry-run        # 4. expect ~183 checkpoint jobs, batched tasks only
  python3.11 auto_evals_cscs.py --size 350M,600M,1B,1.7B --max-submit 5   # 5. a first few, then check them
  python3.11 -u auto_evals_cscs.py --watch 1800                           # 6. the watcher submits the rest
  ```
  When they land: `python3.11 ladder_report.py --plot --publish --push-hf --push-git`, then, from the repo root, `FORCE=1 bash scripts/refresh_analysis.sh` and `documents/figures/facts.py` for the numbers that moved.

### Repo items left open by the 2026-12 branch reviews (decide, then fix)

None of these changes the compiled paper's text.

- **One list of "English text" benchmarks.** Some benchmarks are tagged with a country or language in the harness but their questions are in English. Four copies of the list exist and disagree:
  - `documents/paper/figures/make_appendix_tables.py:130` (appendix tables) and `scripts/site_data/gate.py:27` (site gate view): CulturalBench easy and hard, INCLUDE v2 EN;
  - `src/signal-and-noise/analysis/rq04_surrogates/review_english_surrogates.py:123` and `rq09_benchmark_design/review3_benchmark_agreement.py:104`: the same plus `blend_sample` (BLEnD, tagged `ar`, `zh`, …).
  - **Decide:** is the BLEnD sample English text? Then add it to the first two (the appendix tables change) or drop it from the last two (their outputs change), and replace the four copies with one constant in `analysis/utils.py`.
- **`agreement.py`'s seed noise.** `rq02_decisive_pairs` now reads `utils.replicate_seed_sd` (replicate seeds only, seed 1904 left out). `rq02_decision_accuracy/agreement.py:301` still reads rq05's `seed_sd` (median over the deep data-A cells, seed 1904 included), so its "reference gap > K seed SD" rows use a different threshold. Switching makes them consistent; those rows move. The compiled paper does not read them.
- **Deletions waiting for approval** (tracked files; `git rm` once approved):
  - the retired pool's outputs, `src/signal-and-noise/analysis/*/pretraining/predictivity_all/` (rq00_chance_vs_train_tokens, rq00_gate_and_curves, rq01, rq02_da_vs_train_tokens, rq03, rq05, rq06; about 150 files, each with a twin under `predictivity_seeds`, nothing reads them);
  - `esprima-4.0.1.tar.gz` at the repo root (a stray `pip download`, committed 2026-10-11, nothing references it);
  - `documents/public/ladder/bpb_vs_languages.png` and `fig2_snr_vs_da.png` (no slide references them, no generator writes them);
  - `documents/public/tables/table01`–`table20` PNGs (replaced by the label-named PNGs of `make_slide_tables.py`);
  - `documents/paper/sections/citations.md` (a pasted chat transcript; its to-do list is done in `custom.bib`);
  - lines 48–143 of `documents/overleaf/README.md` (personal working notes and an agent transcript after the documentation).
- **Three review scripts the driver never runs**, so their outputs never refresh: `rq06_language_transfer/review2_coverage.py`, `rq10_size_generalisation/review2_scale_trend.py`, `rq13_english_only/review2_english_control.py`. **Decide:** retire them (and their outputs) or add them to `run_all_predictivity.sh`.
- **Nightly timer unit files are not in the repo.** CLAUDE.md and `scripts/nightly.sh` say `systemctl --user enable --now nightly-evals.timer nightly-ladder.timer`, but the `.service`/`.timer` files live only in the cluster's `~/.config/systemd/user/`, so a fresh account cannot follow the setup. **Fix:** copy them (`cat ~/.config/systemd/user/nightly-*`) into the repo (e.g. `scripts/systemd/`) and add the install step to CLAUDE.md.

## Paper

- **Data-mixture licence:** decide with the co-authors under which licence the data mixtures are released. The rebuttal answers carry a TBD note for this.
- **Licences to state:** models and checkpoints are Apache 2.0. Reformulated benchmarks are released as freely as each original benchmark's licence allows.
- **§4.2: Belebele's cloze rewrites pass the gate without the language.** The paper says every model size passes the above-chance filter on Belebele after reformulation. Part of that pass needs no exposure to the language:
  - An English-only 1.7B model scores 9.1 points [8.2, 10.4] above chance on the LLM rewrite of Belebele, in 48 languages it never saw.
  - On never-trained runs, the cloze versions are above chance on 0.98–1.00 (LLM rewrite) and 0.71–0.89 (programmatic) of runs, at every size.
  - Of the +6.1 to +6.4 point LLM-minus-programmatic gain, +4.3 [3.7, 4.9] also appears on the English-only run.
  - INCLUDE does not show this: its floor is +1.4 points [0.5, 2.3], and its gain on the English-only run is −0.1 [−0.6, +0.4].
  - **Fix:** qualify the §4.2 sentence (and Figure 7's reading) and read Belebele's cloze versions against the never-trained floor instead of chance.
  - **Caveat:** these numbers come from the FRESH pipeline (`details/arr-review-numbers2.md`, rows G4, G6, G7 and G12–G15, `rq00_task_reformulation/.../review2/reformulation_no_exposure_summary.csv`). The senior audit did not check them, so re-verify before quoting.
- **Appendix keep / clarify / move / remove review (2026-12-11, to decide):** [`appendix_keep_remove.md`](appendix_keep_remove.md) rates every compiled appendix unit (≈98: 48 keep, 43 keep with clearer wording, 1 move, 6 remove) and lists cross-cutting issues. Apply first the leftovers that print or read unfinished (App. G's "[TODO: confirm upload]", the `app_06_snr` definition cut mid-sentence by a commented-out formula, the undefined names: the 22 SNR definitions, Fig. 3's "noise alone" row, "INCLUDE v2 RF (EN)/(OG)"), then the counts that disagree across the paper (benchmarks 20/34/40/52, Belebele languages, 595/933 vs 600/938 above chance at 1.7B), with `tab:app_accounting` as the one source.
- **Already applied (2026-12-11, uncommitted until 2026-12-18):** an independent ARR-style review found three weaknesses: Fig. 2 selects tasks on DA; single-seed reference noise bounds every DA; the token and format results concern measurability, not decision reliability. The paper now gives the unselected value next to each selected one, adds `tab:da_populations` (App. D), states the noise ceiling (0.68–0.76) in the §5 summary and scopes the conclusion to it, and separates measurability from agreement in the abstract, intro and §4. A copy-edit of the compiled appendices followed (wording only; numbers, refs and source comments unchanged). Main text +14 lines: page 9 is full, Limitations starts on page 10. Not done: reconciling the abstract/intro/§4 counts (20 / 52 / 1,488 / 938), a note that §6's ρ is not §4.3's.
- **Promises in the rebuttal:** check every "we will add … to the paper/appendix" in `details/arr-review-0{1,2,3}-answer.md` against the camera-ready before submitting it.
- **Decisions from the 2026-12-18 review of the 19 unpushed commits** (three independent reviewers; about 190 paper numbers matched their CSVs; the fixes that needed no decision are committed). Each needs an approval before it changes the paper:
  1. **Reformulation counts do not match the CSV the paper's own figure is drawn from** (older than these commits). App. C ("Without the answer letters", "With the LLM rewrite") and §4.2 (`04_analysis.tex` ≈ l.92) against `src/signal-and-noise/analysis/rq00_task_reformulation/pretraining/predictivity/reformulations_gate_mcnemar.csv` (= `reformulations_gate_paper.csv`, committed 2026-10-11), at 1.7B: Belebele RF / original 86 / 5 in the text against 85 / 4 (0.8095 and 0.038 of 105); INCLUDE original 3 against 2 (0.0465 of 43); LLM-RF INCLUDE 32 of 43 against 31 (0.7209); largest McNemar p ≤ 5.8×10⁻⁸ against 2.98×10⁻⁸. The text fits an older run. **Proposed:** update the text to the committed CSV (or rerun `reformulations_gate.py` on the current report first, then update both).
  2. **The paper's rq0 figure changes at the next refresh.** `rq01_scaling_predictability/tokens_seen.py` (`plot_pass_include_rf`, ≈ l.401) now writes the title "INCLUDE REFORMULATED" and the y label "Share of lang.-# langs.-ckpt above chance", and the committed PNG it writes (`rq00_chance_vs_train_tokens/pretraining/predictivity_seeds/pass_prob_vs_train_tokens_by_benchmark_1904_ckpts_include_rf_paper_vertical.png`) differs in data from `documents/paper/figures/rq0.png`, which `make_rq_figures.py` copies from it. **Decide:** paper on current data, or keep the submitted figure (add `rq0` to `make_rq_figures.KEPT`, as rq1). **Proposed label:** "Share of (language, language count, checkpoint) above chance".
  3. **Two figures do not match their code** (changed in b7901715, never redrawn): the rq3 surrogate heatmap (`rq04_surrogates/analyze.py` `plot_heatmap`, PNG `rq04_surrogates/pretraining/predictivity/rq3_surrogates_heatmap_paper.png`) and `rq04_surrogates/.../finetasks_criteria.png` (panel (f) title, `finetasks_criteria.py:324`). The new heatmap draws no-value cells grey `#EFEFEF`, against rule 12 (white = no value, grey = gated). **Proposed:** white with the dash, then redraw both (loads the analysis data, about 3 GB; run alone) and recheck the paper copies.
  4. **"Pooled" BPB values that are means over languages.** `app_05_da_analyses.tex:49` calls 0.94, 0.94, 0.89, 0.74, 0.92 pooled, but they are means over the 50 languages (`rq02_decision_accuracy/README.md`); the pooled values (`scale_convergence_da_size_transformation_multi_axes.csv`, population bpb, all pairs) are 0.93, 0.92, 0.85, 0.79, 0.90, the 0.79–0.93 that §4 and `tab:da_populations` quote, so 600M reads 0.74 in one place and 0.79 in the other. **Proposed:** "Averaged over languages" instead of "Pooled over pairs".
  5. **Two intro citation figures not found in the cited abstracts** (`01_introduction.tex:6`): RegMix "up to 14.6 percentage points" for a 1B model (arXiv 2407.01492) and Wang et al. "more than 0.25 in validation loss" (arXiv 2512.24503). **Check** them in the paper bodies (never from memory); reword or drop if absent.
  6. **App. G prints a bold "[TODO: confirm upload]"** (`app_07_generalisation.tex:49`). Resolve it, or point to `tab:app-languages`.
  7. **"English holds 9 % of the decisive BPB pairs at k = 2"** (`rq02_decisive_pairs/README.md`, setup bullet, and its appendix page) came from a one-off computation on 2026-12-10, not a committed table. **Decide:** add it to `decisive_pairs.py`'s output or drop the number.
  8. **`rq10_size_generalisation/review_full_grid.py` does not apply rule 5** (three pairs per (task, proxy, reference) cell) and does not report it; its siblings get it from `review_scale_trend.decisions`. Effect small (six families, ≈ 9 single-axis pairs per task), but adding it reruns the script and moves App. G's 3B rows slightly. **Proposed:** add it, rerun, approve the moved numbers.
  9. **Deck figure `documents/public/ladder/effect_vs_seed_noise.png`** still carries the old title ("…clears the seed noise floor"); the slides and `fig_setup.py` now say "…by a wide margin". Redraw with `documents/figures/fig_setup.py` on the cluster (needs the analysis data).
- **(Optional) Figure 2 (rq1) on current data.** The paper keeps the October figure (decided 2026-12-09). The generator now redraws the same design, from Angelika's commit 0b5aae33 merged into `regimes.py` (`figure_rq1_paper`), but on today's table panel (a) shows about 25 benchmark families instead of 11 and is crowded. Panel (b) matches. If it is rechecked, decide whether (a) keeps the submission's 11 families as a fixed list or shows every original benchmark, then point `make_rq_figures.py`'s `rq1` entry at `scaling_regimes_rq1_paper`. Compare:
  - in the paper: `documents/paper/figures/rq1.png`
  - regenerated: `src/signal-and-noise/analysis/rq01_scaling_predictability/pretraining/predictivity_seeds/scaling_regimes_rq1_paper.png`
  - the two halves as Angelika committed them, only in that commit (branch `origin/feat/rq1-angelika`): `scaling_regimes_size_paper.png` (a) and `scaling_regimes_by_family_spread_paper.png` (b) in the same folder; fetch with `git show 0b5aae33:<path> | git lfs smudge > <file>`

## Site

### The site mirrors the ARR submission

- **What:** every paper reference on the site follows the ARR submission (`568d0b93`, 2026-11-18): the `data-paper` attributes, the "Table N of the paper" sentences, the copied main text and its counts. Since then the paper has gained `tab:app_accounting`, `tab:llm_judge`, `fig:llm_judge_prompt` and `tab:da_ref_noise`, which shifts the numbering. `docs/CLAUDE.md` records the pin.
- **Fix, once the camera-ready is final** (numbers as of HEAD on 2026-12-09; recount the floats of `sections/main.tex` with every `\input` expanded):
  - `findings/measurability.md`: reformulation Figure 7 → 8; "Figures 1 and 8" → 1 and 9; "Figures 9 and 10" → 10 and 11; Figure 11 → 12; Table 7 → 9; "431 tasks" → 419 (`04_analysis.tex`).
  - `findings/agreement.md`: Figure 16 → 17 (`daChannels`), Figure 15 → 16 (`ltCross`).
  - `findings/anticipation.md`: Figure 19 → 20, Figure 20 → 21 (surrogate figures).
  - `ladder.md`: "Figures 9 and 10" → 10 and 11; Table 6 → 7. `benchmarks.md`: Table 6 → 7 (three places). `recommend.md`: Table 7 → 9.
  - `docs/CLAUDE.md`: the paper-figure list (`reformulation` Fig. 7, `englishRegimes` Fig. 11, `daChannels` Fig. 16, Fig. 19/20, "Table 7", "Table 9" for the near ties, "Table 6") and the pin sentence.
  - The copied text of `index.md` and the Findings pages: diff it against the camera-ready prose, and add the confidence intervals the paper now carries.

## Open items from the 2026-12 appendix review

Left open by the agent review of the new appendices (reference noise, cost, English control, LLM judge, generalisation). Each item: the problem, why it matters, the options.

### 1. Belebele LLM-RF passes without the language (decide before submitting)

- **Problem:** this extends the §4.2 item above. App. B now says "The LLM rewrite raises Belebele further, partly without the language". English-only runs pass LLM-RF Belebele in nearly every non-English language, 7–9 pp above chance on average, against 3–4 pp for RF. The main text (§4.2) still says the model-based reformulation "yields further improvements" with no caveat.
- **Is LLM-RF simply too easy?** Not in the sense of trivially solvable: trained-language runs still score well above the English-only floor. But part of what it measures does not need the language. Of the +6.1 to +6.4 pp gain of LLM-RF over RF, +4.3 [3.7, 4.9] also appears on English-only runs. INCLUDE shows no such effect (gain −0.1 [−0.6, +0.4]). So the cue is specific to the Belebele rewrite. Belebele is passage-based. INCLUDE is knowledge-based and has no passage.
- **Untested hypotheses:**
  - The rewritten correct option copies surface material from the passage (named entities, numbers, dates, Latin-script cognates) more than the distractors do. A model can then match strings without reading the language. Gemini saw the correct answer when rewriting, which could create this asymmetry without revealing the answer explicitly.
  - Scoring each option as a continuation of a passage favours copying (induction).
  - A length cue is already ruled out: the correct option is the longest in 21.9% of rewritten items, against 22.2% of originals.
- **Checks (cheap, no new training):**
  - (a) Passage–option token overlap of the correct option against the distractors, RF vs LLM-RF.
  - (b) Score LLM-RF with the passage removed or shuffled across items, on English-only and trained runs.
  - (c) Split the English-only floor by script, Latin vs non-Latin. If the floor concentrates in Latin script, cognates and entities are the cue.
  - (d) Drop or rewrite the items where the correct option has the highest overlap, then recompute the floor.
- **Options:**
  - A. Qualify the §4.2 sentence and read Belebele LLM-RF against the English-only floor instead of chance. One sentence. Recommended at minimum.
  - B. A + run checks (a)–(c) and report the mechanism in App. B.
  - C. Stop relying on Belebele LLM-RF: report RF as the main reformulation for Belebele, and keep LLM-RF for INCLUDE only.

### 2. Rule 5 is applied after pooling in the reference-noise table (`tab:da_ref_noise`)

- **Problem:** `rq02_decisive_pairs/review_reference_kfold.py` copies every row with `size='all'` (about line 125) before it applies `rule5` per (noise, gap bin) (about line 173). `min_pairs` groups by (task, size), so in the pooled rows a task with one or two pairs at each of several sizes passes rule 5 as a whole. The per-size rows and RULES.md exclude such tasks.
- **Effect:** conservative. The reviewer's own per-size recomputation gives about 0.80/0.84 in the >3 row, against the printed 0.77/0.83. Single-axis seed 2–3: 0.646 against 0.628. So the text's "reaches 0.74–0.83" understates.
- **Options:**
  - A. Fix: bin and `rule5` the per-size frame, then concatenate its `size='all'` copy. Re-run with the finals pickle (heavy loader, cluster or a long local run) and update the table's >3 row and the "0.74–0.83" sentence. Expected new range: about 0.76–0.84.
  - B. Leave the numbers and add nothing. The bias runs against the paper's claim.
  - C. Add a caption clause. Not recommended: it adds jargon to a short caption for a conservative bias.

### 3. Citations (resolved 2026-12-08)

- All new entries verified on the web: Gemma 3 (arXiv 2503.19786), Qwen3 (2505.09388), OLMo 2 "2 OLMo 2 Furious" (2501.00656, Team OLMo, submitted 31 Dec 2024), Olmo 3 (2512.13961), Claude Sonnet 5.5 (anthropic.com/claude-sonnet-5-5, released 28 Sep 2026). The Sonnet 5.5 system card PDF could not be located by search; swap the URL for it if preferred.

### 4. Per-language benchmark counts (App. G, coverage paragraph)

- **Problem:** the coverage paragraph still says "Per-language benchmark counts are on the project page [TODO: confirm upload]".
- **Options:**
  - A. A one-column appendix table of the 50 trained languages with their benchmark counts, about a third of a page.
  - B. Name the 11 + 11 languages of the two groups in the text, two lines.
  - C. Upload the counts to the website and keep the pointer.

### 5. Page budget

- **Problem:** the main text grew by about 8 lines. The Conclusion now starts on page 9 (the submission had it on page 8). This is within a 9-page camera-ready, but any further main-text addition (e.g. item 1A) should be offset by a cut.

### 6. Generalisation numbers produced outside the regeneration

- **Problem:** the App. G coverage split (11 trained languages with at most six benchmarks against the 11 with at least 13: 0.49 [0.40, 0.64], 0.58 [0.49, 0.70], -0.02 [-0.14, +0.10], +0.07 [-0.06, +0.17], table row +0.09 [-0.08, +0.23]) and the 3B rows (matched ratio +0.00 [-0.02, +0.02], DA-target -0.01 [-0.03, +0.00], reliable families +0.12 [0.08, 0.16]) come from scratch scripts (ledger L22-L24: median/full_grid.py, matched_ratio.py, best_benchmarks.py), not from committed review_* functions. RULES.md: nothing generated outside the regeneration.
- **Fix before camera-ready:** port the coverage split into review_coverage.py and the matched-ratio, full-grid and reliable-family selection into rq10 review scripts, with their CSVs, and check that the regenerated values match the paper.
- **Status (2026-12-08):** ported: the coverage split to `rq02_decision_accuracy/review_coverage_split.py` (every value reproduces), the 3B rows to `rq10_size_generalisation/review_full_grid.py`, `review_gap_scale.py` and `review_reliable_families.py`. What did not reproduce is listed under "App. G numbers after the 2026-12-08 port of the scratch scripts" below.

## Proposals for the camera-ready (9th page and appendix)

Basis: the three reviews, the AC assessment of the rebuttal (`arr-ac-review.md`), the auto review, both rebuttal drafts (`arr-review-full-answer.md`, 29 Nov, and the later `google_docs_simpler.md`, 1 Dec), the current `sections/`, and the analysis READMEs (snapshot 2026-10-10). Numbers are copied from those sources, not recomputed. Camera-ready is not re-reviewed, so the order is: (1) keep the rebuttal's promises, (2) fix claims a careful reader can disprove from the appendix, (3) add only what a reader or SAC would otherwise ask for.

**Budget.** The Conclusion starts at the top of p. 9. Limitations, Ethics and AI Use do not count toward the limit, so about 1.5 columns (~90 lines) of p. 9 are free. Options A–C fit together (~60 lines). Add D only if space remains.

### Promise gaps found while preparing this (fix whatever else is decided)

- **§5 has no reference-noise result.** Both drafts promise "§5: DA by reference gap". The full draft also promises "the ceiling, the share of the gap it explains". §5's box still quotes the older decisive-pairs value (">2 seed SDs: 0.69–0.73", multi-axis, accuracy and bBPB pooled, a different seed-SD estimate). Option A fixes this.
- **Per-language benchmark counts:** still marked `[TODO: confirm upload]` in App. G (open item 4). Both drafts promise them for R3.
- **The App. B paragraph title "The rewrite preserves meaning."** contradicts ledger L17 ("Never say the judge proves meaning is preserved") and AC R2 #10. Retitle it, e.g. "The judge finds a meaning change in 1.3% of the rewrites." Done: it now reads "An LLM judge finds few meaning changes." (App. D.2 in the current build).
- **Promised only in the full draft (29 Nov). Not owed: the author posted the 1 Dec simpler draft (confirmed 2026-12-08). Optional additions, judged on merit only:**
  - Public-model DA against independence and the fixed-ratio result (D10, L25). Absent from App. G, which reports only measurability for public models. This is shortlist item 3.
  - DataDecide reproduction and subsampling (C1, C3): ρ = 0.89 [0.44, 0.96], falling to a median 0.56 with 4 of 25 recipes (95% of subsets in [0.21, 0.79]). Absent from App. F. This is the explanation the English control is missing: what weakens SNR–DA is the number of configurations, not multilinguality. Add 2 sentences. Do **not** re-enable `app_07_snr_monolingual.tex` for this. Its headline ("SNR … stops [predicting DA] as the models become multilingual") is the claim the English control overturned.
  - Compute break-even (682–1,140 node-hours saved per decision; the proxy pays off up to final models of ~12–16B on the suite mean). Absent from App. E. If it is added, state both assumptions: the 1B → 1.7B accuracy slope, and 100 tokens per parameter.

### 1. Use of the 9th page (ranked)

**A. Reference noise in §5 (recommended; ~22 lines).**
- *What goes in:*
  - `tab:da_ref_noise` moves from App. E to §5.4 as a single-column table of 4 rows × 4 columns, ~14 lines.
  - A 6–8-line paragraph replaces the sentence "Accounting for near-tied scores as expected increases DA…".
  - The paragraph says: below one seed SD or item SE, DA is at chance (0.46–0.51). Above three, it reaches 0.74–0.83 (0.80/0.84 after open item 2's fix). Half of the accuracy decisions fall under one item SE. Item noise alone accounts for 60–70% of the distance between DA and 1. Averaging three seeds raises DA by 0.07 [0.03, 0.12] at 175M and 0.11 [0.04, 0.19] at 600M, but not detectably at 350M (+0.02 [−0.07, +0.10]).
  - Update the §5 box to the same table, so the main text has one set of reference-noise numbers.
- *Answers:*
  - R2 W1, the most positive reviewer (Soundness 4).
  - Both rebuttal drafts' §5 promise.
  - AC top-5 #2 and cross-cutting #1: near-chance DA should read as "effects below seed noise", not "proxies fail".
  - Auto review W2 [*].
- *Cost if left in the appendix:* a broken explicit promise. The main text's headline "0.51–0.56, close to chance" then stands without the explanation the paper now has.

**B. Cost of wrong decisions and a recommendations block (recommended; ~20 lines).**
- *What goes in:*
  - Expand the one cost sentence in §5.4 into 4–5 lines, all from App. E:
    - Single task: 39–42% of the attainable gain lost, 0.72–0.76 pp per decision.
    - Suite mean: 7–14% from 175M on (95% upper bounds up to 37%). 90M loses 60% (23–74%), so recommend deciding at 175M or above (AC cross-cutting #4).
    - Large decisions are rare: only 10–15% of pairs exceed two seed SDs, and proxies reverse 22–35% of these, which is 2.9–4.9% of all decisions.
  - Restore the recommendations paragraph commented out of `05_conclusions.tex`, updated as 4–5 one-line items:
    - Check the above-chance filter at the per-language budget.
    - Score the answer text, not the letter.
    - Prefer bBPB or BPB at small proxies.
    - Decide on suite means at 175M or above, not on single tasks.
    - Treat reference gaps below one seed SD as ties, or average seeds.
- *Answers:*
  - R1 W1 and R3 Q2.
  - The full draft's "costs beside DA in §5".
  - R2 S3, which values the practical findings.
  - Auto review on excitement: "a clear and practical result".
- *Cost if left in the appendix:* the paper's most usable result stays one clause in §5. The Conclusion only says "we measure the cost … (Appendix)".

**C. A compact generalisation table in §5.3 (recommended; ~18 lines).**
- *What goes in:* a single-column 4–5-row extract of `tab:generalisation`:
  - 3B tasks above chance: 66% → 83%.
  - DA-size, 3B − 1.7B at a matched ratio: +0.00 [−0.02, +0.02], captioned "changes below ~0.15 cannot be ruled out", per AC General #5 and R1 #2.
  - Reliable families against 3B: +0.12 [0.08, 0.16].
  - English-share ladder: families rank alike by DA, ρ = 0.70 [0.53, 0.88].
  - Optional: public models, DA +0.09 [0.035, 0.148] above independence (κ ≈ 0.24).

  It replaces about 3 of the current 6 lines on 3B.
- *Answers:*
  - R3 W1/Q1, the borderline reviewer's only concern.
  - R1 W2.
  - Both drafts' general response, "Do the findings hold at larger scale?".
- *Cost if left in the appendix:* R3's only concern is answered in 3 lines of main text.
- *Risk:* the 3B rows come from scratch scripts (open item 6). Port them before printing them in the main text.

**D. A Related Work paragraph, "Proxies for pretraining decisions" (optional; ~10 lines).**
- *What goes in:*
  - DataDecide, DoReMi, RegMix and Wang et al. 2026 (all already in the bib for the intro and rebuttal).
  - OLMES and FineTasks for cloze against letter formats, and ATLAS for multilingual scaling.
  - One sentence separating what confirms prior work (cloze measurability; bBPB from Heineman et al.) from what is new (multilingual, per-language tokens, decision reliability).
  - The commented-out efficiency and scaling-law sentences in `02_related_work.tex` can be restored.
- *Answers:* auto review W8. Related Work is two paragraphs, and DataDecide appears only in the introduction.
- *Cost if left out:* low. No ARR reviewer raised it.

**Not recommended for the 9th page:**
- ATLAS (rq15): off the decision question, README in progress, most verdicts "inconclusive" or "not the same comparison" (see below).
- The LLM judge: already summarised in Limitations.
- Fig. `rq2_3b_compare`: full-page, and C carries its message.

### 2. Implemented analyses worth adding to the appendix (ranked, max 5)

1. **DA per scoring rule and population, unselected, with intervals and the no-signal null.** Source: `app_05_auto_agreement.tex`, `app:arr_da_size` plus its null paragraph; table `tab:arr_da_size`.
   - *Finding:*
     - On a fixed set of 361 accuracy tasks, DA-size rises from 90M to 1B by +0.06 [0.01, 0.11] (multi-axis). Resampling benchmarks widens this to [−0.00, 0.12]. Single-axis: +0.04 [−0.02, 0.09].
     - bBPB beats accuracy by 0.20 [0.10, 0.26] at 90M and 0.10 [0.03, 0.14] at 1B, and does not improve with size (−0.04 [−0.09, 0.01]).
     - The Fig. 3 selection (median DA ≥ 0.66; 88% of its tasks are bBPB) sits 0.07–0.17 above the unfiltered tasks.
     - Null: 0.47 (95% band 0.45–0.49), against 0.50–0.56 observed over all pairs. 7–12% of tasks beat their own null (BH q < 0.05).
   - *Answers:* auto review W1 and W3 (both [*]: selection on the outcome, no CIs on DA). This is the first soundness objection a new reader raises against Fig. 3. It also backs the §5 box's "0.51–0.56".
   - *Length:* one `table*` (~1/3 page) and 2 paragraphs.
   - *Risks:*
     - The +0.06 [0.01, 0.11] rise qualifies §5.2's "no consistent improvement with increasing model size". Reword it to "at most a modest rise".
     - It conflicts with the commented-out claim "Selecting the reliable tasks inflates DA-size by 0.01–0.02" in `app_05_da_analyses.tex`. Keep that claim out.
     - Regenerate on the current pipeline. The `finals` fix moves values by ≤ 0.0005.
2. **The rise in within-model agreement falls in the learning-rate decay, and language averages help accuracy.** Source: `app_05_auto_agreement.tex`, table `tab:arr_decay`.
   - *Finding:*
     - DA-ckpt rises by 0.07–0.10 between the 80% and 90% checkpoints, with 95% intervals excluding zero at every size. No earlier step moves it by more than 0.05.
     - DA-target does not rise in that step (0.00 to +0.02).
     - Averaging a benchmark over languages raises accuracy DA by 0.05–0.08 (all intervals above zero). bBPB moves by at most 0.02.
   - *Answers:* auto review W7 (the "how early" results are confounded by the schedule). The finding also supports the main message: late-run agreement tracks the run's own decay, not the reference.
   - *Length:* 1 paragraph and a ~9-row table (half a column).
   - *Risks:*
     - It qualifies §5.1 ("rising from 62–68% to 83–93%"). Add one clause there.
     - The finding is specific to the schedule.
3. **Public-model agreement and the fixed-ratio result.** Sources: rq02 "public lines" and ledger D10 and L25.
   - *Finding:*
     - Four families, 4–8B → 27–70B, six pairs: DA 0.712, only +0.089 [0.035, 0.148] above the 0.623 expected under independence (κ ≈ 0.24).
     - At a fixed size ratio, agreement does not change with size: slope per tenfold proxy size −0.015 [−0.071, +0.054].
     - Agreement falls as the size gap grows: −0.103 [−0.132, −0.060] per tenfold ratio.
   - *Answers:*
     - R3 Q1 ("how confident beyond 3B").
     - AC General #2, which calls the fixed-ratio result "the most direct evidence the rebuttal has for R3 Q1 … currently unused anywhere".
   - *Length:* 2 rows in `tab:generalisation` and 3 sentences in App. G.
   - *Risks:*
     - It measures between-lab differences, not one controlled choice. Ledger: "upper bound, never the same quantity".
     - Six pairs.
     - The fixed-ratio slope comes from a scratch script (`median/matched_bench.py`), so port it first (rule: nothing generated outside the regeneration).
     - Never write "rises" or "holds" (ledger L25/L26). The benchmark selection does **not** transfer to public models: −0.009 [−0.101, +0.099].
4. **A per-benchmark decision guide, compressed.** Source: `tables/app_arr_decision_guide.tex`, `app:arr_guide`.
   - *Finding:*
     - Without the selection, only HellaSwag (accuracy and bBPB) and XStoryCloze bBPB reach DA-size τ = 0.75, all at 1B.
     - A weaker level (95% interval above 0.5, at least three tasks) is reached by 22 of 35 bBPB rows, most from 90M, and by 6 of 27 accuracy rows.
     - The table gives ± half of the 95% task-bootstrap interval for each entry.
   - *Answers:*
     - Contribution bullet 2 of the introduction, which promises per-benchmark "counts at which we observe decision reliability" but delivers them only on the website.
     - Auto review W7 ("the guide delivers only half").
     - R2 S3.
   - *Length:* the full table is a page. Restricting it to benchmarks with ≥ 5 tasks and dropping the "(extra)" and "v2" variants gives ~25 rows, about half a page.
   - *Risks:*
     - Most rows read "never".
     - Rows with few tasks have wide intervals.
     - It overlaps rq11 (keep one).
     - It needs regeneration.
5. **Language transfer (rq06), replacing the current HellaSwag example.**
   - *Finding:*
     - The leave-one-language-out exponent predicts the 1.7B BPB from the 175M rung alone with a median error of 4.4% on trained and 5.0% on never-trained languages. Taking the 1B proxy's BPB as the reference's gives 7.6% and 6.6%.
     - The language-list decision transfers only partly. On untrained languages whose script a list trains, DA-size reaches 0.81 only at 1B. On unseen scripts it never reaches 0.75.
     - The README headline gives no interval.
   - *Answers:*
     - R3 Q3 (low-resource languages and coverage): per-language BPB works where no benchmark exists.
     - The objection that would follow R2 W2 ("what is still specific to multilinguality?").
   - *Length:* half a page with one figure. It absorbs the current "Language Transfer Example" paragraph and figure.
   - *Risks:*
     - BPB only, and there is no CI in the README. Add a bootstrap before quoting.
     - The leave-one-language-out result is a scaling claim, not a decision claim.

**Considered and rejected:**
- *rq02 decisive pairs:* superseded by `tab:da_ref_noise`. Only its §5 box number needs reconciling (Option A).
- *Auto seed-ceiling section (`tab:seed_ceiling`):* superseded by App. E's reference-noise paragraph. Its plug-in seed-to-seed numbers (0.63–0.64 against proxies at 0.50–0.52) read against the new "proxies reach the ceiling" result. Do not print both.
- *rq02 permutation null as a separate section:* folded into item 1.
- *rq05 design decisions:* duplicates the per-axis lines of Fig. 3a. Its depth BPB value (0.00 at 600M) comes from the size-mismatched pair, and the axes rest on 3–4 pairs.
- *rq11 evaluation recipe:* overlaps item 4. Its best mean is 0.63, below τ.
- *rq07 DataDecide SNR agreement:* ρ = 0.77 on 9 tasks, "indicative". Pipeline validity is better shown by the C1/C3 reproduction (promise gaps).
- *rq13 English only:* its DA comparison is confounded (decisions differ by L). The English control in App. F already answers R2 W2.
- *rq09 benchmark design:* only option count reaches p < 0.05 (p = 0.003), and it is collinear with format over 29 families.
- *rq12 above-chance items:* the selection reads the reference by design, and DA barely moves (+0.003 to +0.041).
- *rq14 proxy item selection:* a clean negative result (0.490–0.554 against 0.528–0.571 for the full task; at most +0.017 over random items, no CI). It is worth one sentence in App. F, because Related Work cites IRT subsets that "recover the ranking". It needs the cluster's per-item store.
- *rq08 subset selection:* overlaps rq14. SNR-picked items lose the reference (0.32–0.37 against 0.53–0.57). One clause at most.
- *rq03 noise and SNR:* fold in one sentence (seed noise is 1.75× the detrended checkpoint noise, and no axis clears 2× seed noise in half its cells). Not a section.
- *Auto surrogate robustness:* add one sentence each. The held-out choice of SNR definition gives r 0.53 [0.50, 0.57], equal to in-sample. The raw (not detrended) noise drops ρ to 0.19–0.48, a disclosure the main text's "depends strongly on how noise is defined" invites.
- *Auto scaling fits against a permutation null:* measurability is the uncontested part (R2 S3, auto review S3). Skip.
- *rq01 scaling-law error:* the proxy power law over-predicts the 1.7B BPB in all 318 fits (7.7% / 4.4% / 2.3%). Off the decision story.
- *rq15 ATLAS:*
  - It tests loss scaling, not decisions.
  - The README is still in progress, uses an off-cluster reconstruction of token shares, and makes a 3B exception to rule 10.
  - Most verdicts are "inconclusive" or "not the same comparison".
  - The robust results: the English tax from L1 to L2 is consistent with ATLAS (+3.8 to +4.6%), and φ has the same sign but a smaller magnitude (0.044 [0.024, 0.064]).
  - The only part relevant to reviewers: at fixed English tokens, English BPB does not detectably rise with K (φ = 0.0014 [−0.0016, 0.0042]). That supports the fixed 50% English design (R1 W2) and is at most one sentence in App. A, after the README settles.

### 3. Candidate cuts

- **The near-tie sensitivity block of App. E:** `tab:da_tolerance`, `fig:da_tolerance`, the "Categorizing changes" paragraph and `fig:effect_categories`.
  - No generator or CSV exists in the repo (`plan/paper-review-1310/changes.md` #21; `app_05_auto_agreement.tex`: "could not be regenerated").
  - ε in pp has no meaning for bBPB, and `tab:da_ref_noise` supersedes the block.
  - The categories claim ("larger proxies are better at identifying whether an intervention matters") is unsupported.
  - Replace it with one sentence. **Saves ~1 page**, and removes material that breaks RULES.md.
- **The two curve grids of App. B:** `fig:app_rq01_size_scaling` and `fig:app_rq01_training_scaling`, both full-page `[p]`.
  - Merge them into one half-page figure of the letter-format trio and its reformulations (the claim they support).
  - Move the full grids to the project page, and update the references in Fig. 2's caption and §4.3. **Saves ~1.5 pages.**
- **One of the two full-page bBPB figures of App. E** (`fig:app_rq02_bbpb_acc_gate`, `fig:app_rq02_bbpb`). If item 1 is added, `fig:app_rq02_bbpb` plots the selected population that item 1 shows is inflated. Drop it and keep the table. **Saves 1 page.**
- **"Language Transfer Example" and its figure** (App. E): drop it, unless item 5 is added and absorbs it. On its own it is tangential to the RQs. **Saves ~1/3 page.**
- **The English scaling-regimes figure** (`fig:app_rq01_english_scaling`, full page at 0.8 width): shrink it to a column. It supports one sentence.

Net: the cuts free ~4 pages. Items 1–3 add ~1.2 pages, and items 4–5 ~1. The appendix ends shorter than now (~45 pp) even with all five.

## App. G numbers after the 2026-12-08 port of the scratch scripts

The scratch originals were lost; the port rewrote them from the ledger (`details/arr-review-numbers.md` rows L20–L31, sources updated there). Decide before the camera-ready:

- **DA-target 1.7B vs 3B:** point −0.01 reproduces; the interval now rounds to [−0.02, −0.00] instead of [−0.03, +0.00] (`rq10_size_generalisation/review_full_grid.py`).
- **Matched size ratio:** the 3B lower bound rounds to 0.49 (0.486), not 0.48.
- **Gap ratio 3B/1.7B:** 0.944, printed 0.95. The quoted intervals [0.74, 1.35] come from a tasks-and-configurations bootstrap ([0.72, 1.37] now), but the App. G caption says tasks only (tasks-only: [0.85, 1.09]). Fix the caption or the numbers (`review_gap_scale.py`).
- **Reliable families out of sample (L23):** single-axis accuracy reproduces (+0.12; the 3B interval becomes [0.09, 0.15], printed [0.08, 0.16]). Not reproduced (port, quoted): all pairs vs 1.7B (+0.122, quoted +0.091), bBPB vs 3B (+0.111, quoted +0.077), per-family rows (HellaSwag +0.268 → +0.169, quoted +0.251 → +0.143). Quote only the reproduced values (`review_reliable_families.py`).
- **Fixed-ratio rows (L25):** +0.124 → +0.138 (change +0.014 [−0.028, +0.054]), quoted +0.122 → +0.132 (+0.010).
- **Public reliable families (L26):** points reproduce; for 1B–1.7B → 12–14B the task interval is [−0.078, +0.081] and the family interval [−0.300, +0.136] (quoted [−0.091, +0.096], which matches neither; check which bootstrap it was).
- **`review_full_grid.py` no longer needs the gitignored `data/rq2_3b/frame6.pkl`:** the driver builds the same 3B frame from the report (`REVIEW_FRAME`).
- **Not portable:** the App. E near-tie block (no generator; cut candidate) and the 3B node-hours (needs `sacct -D` on the cluster).

## Which confidence intervals belong in the main text

Planner pass of 2026-12-08 over the main text as it stands (§§1–6, comments ignored). It lists every reported 95% interval and every `[TODO: CI]` placeholder (each will become one), and says which should stay in the 9-page main text at camera-ready. The paper is not edited here. Section names: §4 Measurability (`04_analysis.tex` l.1–120), §5 Agreement, §6 Anticipation; line numbers are those of `04_analysis.tex` with comment lines kept.

**Rule used.** KEEP when the interval carries a claim the reader needs: a headline number, a comparison the interval decides, or a null result. MOVE when the value is supporting detail that a figure or an appendix table already shows. A moved value keeps its point estimate in the main text, plus a pointer to the appendix that holds the interval.

| # | Location | Value | Keep / move | Why | Target appendix (holds it?) |
|---|---|---|---|---|---|
| 1 | §4.1 tokens ¶ | 42% (≤100M tokens) vs 64% (10B–100B) `[TODO: CI]` | KEEP, as one interval on the difference (+22 pp [a, b]) | It carries the Summary's "depends on target-language tokens". Two intervals would cost more than one difference | App. B `app:rq00_chance_vs_train_tokens` (no, add it to `tab:app_rq0_thresholds` or its text) |
| 2 | §4.1 tokens ¶ | 43% at 90M vs 62% at 1.7B (100M–1B tokens) `[TODO: CI]` | KEEP, as one difference interval | It carries the Summary's "and its model size" | same (no) |
| 3 | §4.3 ¶1 | median R² 0.87; 1.00 for BPB `[TODO: CI]` ×2 | MOVE | Descriptive; Fig. 2a shows it, and the claim ("scales predictably") does not rest on the second decimal. Main: "the median R² of the model-size fits is 0.87 (BPB: 1.00; App. B)" | App. B `app:rq01_scaling_predictability` (no, add) |
| 4 | §4.3 ¶1 | reformulated letter-format median R² 0.84–0.92 `[TODO: CI]` | MOVE | Supporting detail of the reformulation story. Main keeps "0.84–0.92 (App. B)" | App. B `app:rq01_scaling_predictability` (no, add) |
| 5 | §4.3 ¶2 | 74% (311 tasks) with R² ≥ 0.5 on both `[TODO: CI]` | MOVE, or drop the TODO | A share of the full analysed set with its count is an exact quantity, not an estimate; if an interval is wanted, it goes in App. B | App. B (no) |
| 6 | §5.1 | within-model DA 62–68% early → 83–93% late `[TODO: CI]` | MOVE | Fig. 2b shows the rise; the interval does not decide it. Main keeps the ranges | App. C `app:rq02_decision_accuracy` (no, add) |
| 7 | §5.2 | scale agreement 59–61% on all pairs `[TODO: CI]` | MOVE | On the DA ≥ 0.66 selected tasks; the unselected headline with its interval is in the §5 Summary (#14). Main keeps "59–61%" | App. C `app:rq02_decision_accuracy` (no, add) |
| 8 | §5.2 | sampling temperature 72–75% vs other axes `[TODO: CI]` | KEEP, as one difference interval (temperature minus the rest) | "Consistently higher" is a comparison the interval decides; it carries "depends more on the intervention type" | App. C (no; put the per-axis intervals there) |
| 9 | §5.3 | target agreement 58–64% for smaller models `[TODO: CI]` | MOVE | Fig. 2c shows it; supporting | App. C (no, add) |
| 10 | §5.3 3B ¶ | DA 0.50 [0.48, 0.52] against 1.7B and 3B | KEEP | Null result answering the "bigger proxy / bigger reference" concern. Check: App. G says "on identical single-axis decisions"; the main text omits "single-axis" | App. G `app:rq10_size_generalisation` (yes) |
| 11 | §5.3 3B ¶ | matched size ratio: +0.00 [−0.02, +0.02] | KEEP | Null result answering the size-ratio concern. Can shorten the lead-in: "…and at matched size ratios (+0.00 [−0.02, +0.02])" | App. G (yes, `tab` row l.16) |
| 12 | §5.3 last sentence | English-share ladder: +0.05 [−0.01, +0.12] from 175M to 600M | MOVE | Replication on a second ladder; the sentence keeps "does not detectably raise scale agreement either (App. G)" | App. G (yes, row l.23) |
| 13a | §5.4 | single task loses 39–42% of the gain (within [35, 47]) vs random 50% | KEEP | The interval decides the reading (it excludes 50%): the new cost result, answering the "what is at stake" concern | App. E `app:da-sensitivity` (yes) |
| 13b | §5.4 | mean accuracy loses 7–14% from 175M (within [4, 37]) and 60% [23, 74] at 90M | MOVE the intervals | Supporting. Main: "7–14% from 175M up, but no better than random at 90M (App. E)", since [23, 74] covers 50% | App. E (yes, l.84) |
| 14 | §5 Summary | accuracy DA 0.50–0.56 (within [0.47, 0.60]) | KEEP | Headline of the paper (near pairwise chance) | App. C/E |
| 15 | §5 Summary | per-language BPB 0.74–0.94 `[TODO: CI]` | KEEP | Headline contrast with #14 | App. C (no; add the interval with the source CSV) |
| 16 | §5 Summary | above 3 seed SDs: 0.77 [0.62, 0.88] single-axis, 0.83 [0.75, 0.90] all pairs | KEEP both | Answers the reference-noise concern; the single-axis interval is the conservative one | App. E `tab:da_ref_noise` (yes) |
| 17 | §6 ¶3 | early-checkpoint ρ 0.54–0.62 (within [0.49, 0.65]); RSD-SNR ρ 0.53–0.60 (within [0.48, 0.63]) | MOVE out of this ¶ | Verbatim repeat of the §6 Summary (#20). Keep them once, in the Summary; this ¶ keeps the ρ ranges and points to Fig. 3 | — (in the Summary) |
| 18 | §6 ¶3 | scaling-fit R² ρ 0.45–0.49 (within [0.40, 0.53]) | MOVE | Third-ranked surrogate, supporting | App. F `app:rq04_surrogates` (no, add the per-size ρ intervals there) |
| 19 | §6 ¶4 | ρ 0.62 [0.58, 0.65] at 175M; 0.56 [0.52, 0.59] at 350M; R² 0.45–0.49 (within [0.40, 0.53]) | MOVE all three | Fig. 3 shows ρ per size. The R² range repeats #18 verbatim in the same section | App. F (no, add) |
| 20 | §6 Summary | early-checkpoint ρ 0.54–0.62 [0.49, 0.65]; RSD-SNR ρ 0.53–0.60 [0.48, 0.63] | KEEP | Headline of §6 | App. F |
| 21 | §6 ¶4 | 600M per-language BPB DA 0.70–0.74 `[TODO: CI]` | MOVE | Illustrative example | App. C or E (no, add) |
| 22 | Limitations | LLM judge: meaning change 1.3% [0.9, 1.8]; option refers to others 1.2% [0.6, 1.9] | KEEP | Limitations does not count toward the 9 pages, and it answers the reformulation-validity concern | App. B `app:rq00_task_reformulation` (yes, `tab:llm_judge`) |

Values with no interval by design: the intro's 14.6 pp and 0.25 loss (cited from other papers), the 38% / 34% task shares and 5→86, 1→35, 3→31 language counts in §4 (exact counts over the full analysed set), the TruthfulQA example R² 0.97, ρ = −0.75 (a single fit), and the 3–6% share of decisions in #16 (an exact count).

**Lines saved.** In characters, the moves remove about 330: #17–#19 about 150 (§6 is where the intervals pile up), #12 about 45, #13b about 35, and the five moved `[TODO: CI]` (#3–#7, #9, #21) about 80. At ~60 characters per column line that is ~5–6 lines; after paragraph line breaks, about 3–5 lines, under a tenth of a page. Keeping #1, #2, #8 as single difference intervals instead of two ranges with intervals avoids ~2 lines more than a literal fill. Filling the four kept `[TODO: CI]` (#1, #2, #8, #15) adds ≈ +0.5 line net. **Conclusion:** where the intervals sit does not decide whether the main text fits the 9 pages. The draft's Conclusion starts near the top of page 9, so the main text fits now. The plan above keeps it that way while the TODOs are filled and holds each interval once.

**Port check for #10.** The 2026-12-08 port (above, "Matched size ratio") puts the 3B lower bound at 0.486. Check that the quoted [0.48, 0.52] is the either-reference figure and not the matched-ratio one before the camera-ready.
