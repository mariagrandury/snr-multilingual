"""Per-research-question output roots — the one place that knows the rqNN_
directory names.

Each analysis script writes its artifacts under ``<its RQ dir>/<stage>/<pool>/``
and reads sibling RQs' artifacts via these constants, so the numbered directory
names live in exactly one module.

The numbering follows the four themes of the study: A, is the evaluation
predictable (rq00–rq02); B, can it be measured cheaply (rq03–rq04); C, does the
framework generalise (rq05–rq07); D, can the benchmarks be improved (rq08–rq09);
and the one question that looks past the reference, size generalisation (rq10).
"""

from pathlib import Path

_ANALYSIS = Path(__file__).resolve().parent

# A. predictivity and patterns in the evaluations
GATE_AND_CURVES = _ANALYSIS / "rq00_gate_and_curves"            # the above-random gate; score vs compute and vs training
CHANCE_VS_TRAIN_TOKENS = _ANALYSIS / "rq00_chance_vs_train_tokens"   # the share of cells above chance against the tokens of the language seen
SCALING_PREDICTABILITY = _ANALYSIS / "rq01_scaling_predictability"  # what moves with size; power-law prediction of the reference
DECISION_ACCURACY = _ANALYSIS / "rq02_decision_accuracy"        # does a small size / early checkpoint rank like the reference
DA_VS_TRAIN_TOKENS = _ANALYSIS / "rq02_da_vs_train_tokens"      # DA of a language's BPB against the tokens of the language seen
PERMUTATION_NULL = _ANALYSIS / "rq02_permutation_null"          # each DA-size cell against its own no-signal null (proxy scores shuffled)
DECISIVE_PAIRS = _ANALYSIS / "rq02_decisive_pairs"              # DA-size on the pairs the reference separates by more than seed noise
# B. cheap measurements
NOISE_AND_SNR = _ANALYSIS / "rq03_noise_and_snr"                # seed vs checkpoint noise; the 22 SNR definitions; the seed holdout
SURROGATES = _ANALYSIS / "rq04_surrogates"                      # which cheap statistic predicts decision accuracy
# C. generalisation of the framework
DESIGN_DECISIONS = _ANALYSIS / "rq05_design_decisions"          # the four interventions; how small and how early
LANGUAGE_TRANSFER = _ANALYSIS / "rq06_language_transfer"        # unmeasured and never-trained languages
EXTERNAL_FRAMEWORKS = _ANALYSIS / "rq07_external_frameworks"    # agreement with AllenAI DataDecide
ATLAS_COMPARISON = _ANALYSIS / "rq15_atlas_comparison"         # do the per-language loss trends match ATLAS (Longpre et al.)
# D. benchmark improvement
SUBSET_SELECTION = _ANALYSIS / "rq08_subset_selection"          # can a subset beat the full set
BENCHMARK_DESIGN = _ANALYSIS / "rq09_benchmark_design"          # which design features predict reliability
ABOVE_CHANCE_ITEMS = _ANALYSIS / "rq12_above_chance_items"      # how much DA and SNR rise on the items the reference answers above chance
PROXY_ITEM_SELECTION = _ANALYSIS / "rq14_proxy_item_selection"  # items chosen from the proxies alone, scored against the full-task reference
# E. past the reference
SIZE_GENERALISATION = _ANALYSIS / "rq10_size_generalisation"    # the 3B rung as the reference: the reader of above_reference=True (rq15 also, as a flagged version ii)
# F. the recommendation
EVALUATION_RECIPE = _ANALYSIS / "rq11_evaluation_recipe"        # which benchmark, posed and scored how, to evaluate
# checks on the ladder itself
ENGLISH_ONLY = _ANALYSIS / "rq13_english_only"                  # do the English-only (L1) cells read the English benchmarks better
