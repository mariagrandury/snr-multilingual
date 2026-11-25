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
- **Script and table:** `/private/tmp/claude-501/-Users-mariagrandury-Projects-epfl-snr-multilingual/3d30f03a-ef4e-4eee-927f-b56f25f593af/scratchpad/r4/finals_effect.py` and `finals_effect.csv`. These are in the session scratchpad, so copy them here if they are needed later.

### `check_rules.py` rule 18 false positive on `review_english_reading.py`

- **What:** rule 18 flags any file that has both a string literal containing `_paper` and a `save(` call. `rq13_english_only/review_english_reading.py` only reads `snr_apertus_vs_snr_allenai_paper.csv` (line 114) and writes no `_paper` artifact.
- **Fix:** in `check_paper_writers`, flag only files whose `_paper` literal is passed to a save call. Alternatively, have `rq07_external_frameworks/analyze.py` export the path as a constant that the review script imports.

### 3B node-hours undercounted in the cost accounting

- **What:** `compute_cost.py` gives 1,216 node-hours per 3B run (7,330 for six). That is below the physical floor of about 1,537 node-hours from the fastest logged 3B step (145,200 iterations × 1.814 s × 21 nodes). The iteration-time estimate is 1,630.
- **Likely cause:** `sacct -X` without `-D` keeps only the latest instance of a requeued job, and the 3B runs were requeued around 2026-09-20.
- **Fix:** rerun the query with `-D` (read-only, on the cluster), then update `plan/compute-costs.{md,json}`, row L7 of `arr-review-numbers.md` and `arr-beyond-3b-plan.md`.

## Paper

- **Data-mixture licence:** decide with the co-authors under which licence the data mixtures are released. The rebuttal answers carry a TBD note for this.
- **Licences to state:** models and checkpoints are Apache 2.0. Reformulated benchmarks are released as freely as each original benchmark's licence allows.
- **§4.2: Belebele's cloze rewrites pass the gate without the language.** The paper says every model size passes the above-chance filter on Belebele after reformulation. Part of that pass needs no exposure to the language:
  - An English-only 1.7B model scores 9.1 points [8.2, 10.4] above chance on the LLM rewrite of Belebele, in 48 languages it never saw.
  - On never-trained runs, the cloze versions are above chance on 0.98–1.00 (LLM rewrite) and 0.71–0.89 (programmatic) of runs, at every size.
  - Of the +6.1 to +6.4 point LLM-minus-programmatic gain, +4.3 [3.7, 4.9] also appears on the English-only run.
  - INCLUDE does not show this: its floor is +1.4 points [0.5, 2.3], and its gain on the English-only run is −0.1 [−0.6, +0.4].
  - **Fix:** qualify the §4.2 sentence (and Figure 7's reading) and read Belebele's cloze versions against the never-trained floor instead of chance.
  - **Caveat:** these numbers come from the FRESH pipeline (`arr-review-numbers2.md`, rows G4, G6, G7 and G12–G15, `rq00_task_reformulation/.../review2/reformulation_no_exposure_summary.csv`). The senior audit did not check them, so re-verify before quoting.
- **Promises in the rebuttal:** check every "we will add … to the paper/appendix" in `arr-review-0{1,2,3}-answer.md` against the camera-ready before submitting it.
