"""Copy the paper's figures and generated tables from the analysis.

Every figure the paper embeds is produced by an rqNN script under
src/signal-and-noise/analysis/ (run_all_predictivity.sh runs them all); this
step only copies the selected files here, so no analysis code lives in the
paper folder and a figure can never be newer than the table it came from.

The copy renames the analysis's descriptive stem to the paper's name (rqN for
the main text, app_rqNN_* for the appendix, NN the analysis folder the figure
comes from). The .tex carries the source path as a comment next to the
\\includegraphics. A figure is copied here, a table (TeX) into ../tables/.

    rq0  INCLUDE vs its RF twin <- rq01_scaling_predictability/tokens_seen.py --paper (pool predictivity_seeds,
                             written to rq00_chance_vs_train_tokens/)
                             pass_prob_vs_train_tokens_by_benchmark_1904_ckpts_include_rf_paper_vertical
    app_rq00_thresholds  token thresholds per benchmark and format <- the same tokens_seen.py (a LaTeX table,
                             the extra float of the rq00_chance_vs_train_tokens appendix page)
                             pass_threshold_tokens_by_benchmark_1904_ckpts
    rq1  scaling regimes  not copied: the October figure is kept (KEPT)
    rq2  decision accuracy<- rq2_font.png, make_font_figures.py's twin of rq02_decision_accuracy/paper_rq2.py's
                             rq2_da_all_above_66_either_transformation_mono_axis.png (pool predictivity, --axes mono-axis)
    rq3  surrogates       <- rq04_surrogates/analyze.py              (pool predictivity)
                             rq3_surrogates_heatmap_paper.png
    app_rq00_chance_share      <- rq00_gate_and_curves/panels.py --paper    first_size_share_paper
    app_rq00_chance_share_horizontal <- the same, first_size_share_paper_horizontal (its bars along the x axis)
    app_rq00_chance_full       <- the same                                  first_size_above_random_paper
    app_rq00_chance_considered <- the same                                  first_size_share_all_considered_paper
                             (the analysed benchmarks beside the screened and discarded ones, 600M, 1B and 1.7B, and 3B once the 3B probe results land)
    app_rq00_chance_reformulation <- rq00_task_reformulation/reformulations_gate.py --paper  reformulations_gate_paper
    app_rq00_majority_chance <- rq00_gate_and_curves/majority_chance.py  majority_chance/majority_chance_paper
                             (the majority-class chance sensitivity, a float page of its own: make_rq_appendix FIGURE_PAGES)
    app_rq02_da_goal_multi_axes_bpb <- rq01_scaling_predictability/tokens_seen.py --paper  da_goal_multi_axes_across_langs_bpb_paper
                             (written to rq02_da_vs_train_tokens/)
    app_rq00_chance_vs_train_tokens <- the same, rq00_chance_vs_train_tokens/      pass_prob_vs_train_tokens_by_benchmark_1904_ckpts_paper
    app_rq00_benchmark_curves  <- rq00_gate_and_curves/curves.py --paper (pool predictivity_seeds)  benchmark_curves_paper
    app_rq00_benchmark_size_curves <- the same                                  benchmark_size_curves_paper
                             (these two: the extra figures of the scaling-predictability appendix page)
    app_rq00_above_random_external <- rq00_gate_and_curves/above_random_external.py  above_random_external_paper
    app_external_models   <- the same                                  above_random_external_models.tex (a LaTeX table)
    app_rq05_design_decisions  <- rq05_design_decisions/panels.py --paper (pool predictivity_seeds)  da_all_lines_mono_axis_paper
    app_rq06_language_transfer <- rq06_language_transfer/panels.py --paper (pool predictivity_seeds)  transfer_da_all_lines_mono_axis_paper
    app_rq06_cross_task_hellaswag <- rq06_language_transfer/cross_task_transfer.py  cross_task_da_size_by_language_hellaswag_all_languages_mono_axis_paper
    app_rq06_family_transfer   <- rq06_language_transfer/family_transfer.py  above_chance_untrained_by_family_paper
    app_rq06_family_lift       <- the same                                 above_chance_untrained_lift_by_subfamily_paper
                             (these three: the extra float pages of the language-transfer appendix page)
    app_rq07_external_frameworks <- rq07_external_frameworks/analyze.py --pool predictivity --paper  snr_apertus_vs_snr_allenai_paper
    app_rq08_subset_selection  <- rq08_subset_selection/panels.py --paper                gain_over_null_paper
    app_rq09_benchmark_design  <- rq09_benchmark_design/analyze.py --pool predictivity --paper  snr_per_family_ranked_paper_horizontal
                             (the families along x; the vertical snr_per_family_ranked_paper stays in the analysis)
    app_rq09_design_da_correlation <- rq09_benchmark_design/design_da.py  design_da_size_correlation_above_66_either_mono_axis_paper
    app_rq09_design_da_by_level    <- the same                       design_da_size_by_level_per_task_above_66_either_mono_axis_paper
    app_rq09_design_da_quadrant    <- the same                       design_da_size_quadrant_per_task_mono_axis_paper (every task above chance)
                             (these two: one dot per (benchmark, language) task; the per-benchmark twins stay in the analysis)
    app_rq09_benchmark_characteristics <- the same                   benchmark_characteristics.tex (a LaTeX table)
    app_rq09_item_count            <- the same                       item_count_da_all_mono_axis.tex (a LaTeX table)
    app_rq09_wave_robustness       <- the same                       wave_robustness_da_size_mono_axis.tex (a LaTeX table)
                             (these six: the extra float pages of the benchmark-design appendix page)
    app_rq00_token_exclusion <- rq00_chance_vs_train_tokens/token_exclusion.py  token_exclusion_da_size_mono_axis.tex
    app_rq00_early_passes      <- rq00_gate_and_curves/early_passes.py           early_passes.tex
    app_rq00_pass_counts_considered <- rq00_gate_and_curves/panels.py --paper  gate_pass_counts_all_considered.tex
    app_rq10_reference_choice  <- rq10_size_generalisation/reference_choice.py   reference_choice_da_size_both_axes.tex
                             (these three: LaTeX tables, extra floats of their folders' appendix pages)
    english_control_22         <- rq04_surrogates/review_english_surrogates.py
                             review_english_surrogates_da_size_en_minus_non_en_22_definitions_multi_axes.tex (a LaTeX table)
    app_rq10_size_generalisation <- rq10_size_generalisation/reference_consistency.py --paper
                             gate_share_and_da_size_mono_axis_paper
    app_rq11_evaluation_recipe <- rq11_evaluation_recipe/recipe.py --paper               recipe_da_size_variants_multi_axes_paper
    app_rq11_recipe_by_benchmark <- the same                                    recipe_da_all_by_benchmark_multi_axes_paper
                             (the extra full-page figure of the evaluation-recipe appendix page)

    app_rq02_decision_accuracy <- rq02_decision_accuracy/scale_convergence.py --paper  scale_convergence_da_size_multi_axes_paper
    app_rq02_bbpb               <- rq02_decision_accuracy/paper_rq2.py --axes mono-axis  rq2_da_all_above_66_either_transformation_by_scoring_mono_axis
                             (rq2 in two rows: accuracy above, the bBPB twins below)
    app_rq02_da_by_language     <- the same                    rq2_da_all_by_benchmark_and_language_above_66_either_mono_axis
    app_rq02_da_size_by_language_per_proxy <- the same         rq2_da_size_by_benchmark_and_language_per_proxy_above_66_either_mono_axis
    app_rq02_bbpb_acc_gate     <- rq02_decision_accuracy/bench_bpb_da.py  bench_bpb_da_size_by_acc_gate_multi_axes_paper
                             (these three: extra full-page figures of the decision-accuracy appendix page)
    app_rq03_noise_and_snr     <- rq03_noise_and_snr/effect_vs_noise.py --paper (pool predictivity_seeds)  effect_vs_noise_paper
    app_rq03_flip_attribution  <- rq03_noise_and_snr/flip_attribution.py  flip_attribution_da_size_by_axis_both_axes.tex
                             (a LaTeX table, the extra float of the noise-and-SNR appendix page)
    app_rq04_surrogates        <- rq04_surrogates/snr_definition_postprocess.py --pool predictivity --paper  top_variants_overall_paper
    app_rq04_surrogates_by_scoring <- rq04_surrogates/analyze.py (pool predictivity)  rq3_surrogates_by_scoring_paper
                             (rq3 split into accuracy, the bBPB twins and the per-language bits per byte: the extra
                             figure of the surrogates appendix page)
    app_rq04_surrogates_mono_axis <- rq04_surrogates/analyze.py --axes mono-axis (pool predictivity)
                             mono_axis/rq3_surrogates_heatmap_paper (rq3 on the single-axis pairs: the second extra
                             figure of the surrogates appendix page)
    app_rq12_above_chance_items <- rq12_above_chance_items/above_chance_items.py --paper  above_chance_items_snr_paper
    app_rq13_english_only      <- rq13_english_only/english_only.py --paper      english_only_scores_paper
                             (these five: the main figure of an appendix page of make_rq_appendix.py)
    app_rq13_english_scaling_regimes <- rq13_english_only/english_regimes.py   english_only_scaling_regimes_paper
    app_rq13_english_scaling_regimes_l1_accuracy <- the same   english_only_scaling_regimes_l1_accuracy_paper
    app_rq13_english_scaling_regimes_l1_accuracy_tagged <- the same   english_only_scaling_regimes_l1_accuracy_tagged_paper
    app_snr_monolingual        <- rq13_english_only/allenai_snr.py    english_only_allenai_snr_da_paper
    app_snr_monolingual_table  <- the same (a LaTeX table)             english_only_allenai_snr_da
                             (these three: the extra figures of the English-only appendix page)
    app_rq02_permutation_null  <- rq02_permutation_null/permutation_null.py       permutation_null_da_size_paper
    app_rq02_decisive_pairs    <- rq02_decisive_pairs/decisive_pairs.py           decisive_pairs_da_size_paper
    app_rq14_proxy_item_selection <- rq14_proxy_item_selection/proxy_item_selection.py  proxy_item_selection_da_size_multi_axes_paper
                             (these three: the main figure of an appendix page; the last needs the
                             cluster-only per-item store and is PENDING, not MISSING, until it is drawn)
    app_rq02_definition_sensitivity <- rq02_decision_accuracy/agreement.py  da_size_definition_sensitivity_multi_axes.tex (a LaTeX table)
    app_rq02_agreement_measures <- the same                         agreement_da_size_equivalence_multi_axes.tex (a LaTeX table)
    app_rq02_agreement_correlation <- the same                      agreement_da_size_correlation_multi_axes_paper (the table as a figure)
    app_rq02_seed_uncertainty  <- rq02_decision_accuracy/seed_uncertainty.py  seed_uncertainty_da_all_seed_null_paper
                             (these two: extra floats of the decision-accuracy appendix page)
    app_rq02_rq2_crossfit      <- rq02_decision_accuracy/crossfit_reliable.py  rq2_da_all_above_66_either_crossfit_transformation_mono_axis
    app_rq02_decision_accuracy_crossfit <- the same    scale_convergence_da_size_above_66_either_crossfit_multi_axes_paper
                             (these two: extra figures of the decision-accuracy appendix page)
    app_rqNN_fixed_<name>      <- the `_fixed_tasks_paper` twin of the paper figure <name> (rq2 and the app_rqNN_*
                             figures whose task set moves along x), written by the script that writes <name>
                             (rq02's by fixed_tasks.py); make_rq_appendix.py puts them in app_fixed_populations.tex

The copies are PNG, the tables TeX (in ../tables/). The SVG and PDF of every figure here are not copied:
`style.save` writes them under the paper name straight into ../figures_svg/ and ../figures_pdf/
(it reads FIGURES to know which analysis figures the paper embeds). Every
figure is a bare paper figure written through `style.save_paper` (RULES.md rule 18): a `_paper`
stem, or an rq2 stem, whose writers (paper_rq2.py, crossfit_reliable.py) draw only paper figures.

A file whose bytes did not change is not rewritten; its mtime is set to its
source's, as a copy would, so the refresh's orphan scan does not list it.

    python make_rq_figures.py
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / "tables"
REPO = HERE.parents[2]
ANALYSIS = REPO / "src" / "signal-and-noise" / "analysis"

GATE = ANALYSIS / "rq00_gate_and_curves" / "pretraining" / "predictivity"
CHANCE_TOKENS = ANALYSIS / "rq00_chance_vs_train_tokens" / "pretraining" / "predictivity_seeds"
DA_TOKENS = ANALYSIS / "rq02_da_vs_train_tokens" / "pretraining" / "predictivity_seeds"
CURVES = ANALYSIS / "rq00_gate_and_curves" / "pretraining" / "predictivity_seeds"
PRED, SEEDS = ("pretraining", "predictivity"), ("pretraining", "predictivity_seeds")
# paper figures kept as they are, not copied: paper stem -> the analysis figure it stands for (make_rq_appendix
# reads its README entry). rq1: the paper keeps its October figure (camera_ready_fixes.md, "Figure 2 (rq1) on
# current data"); regimes.figure_rq1_paper redraws its design as scaling_regimes_rq1_paper, and the refresh lists
# rq1.png as an orphan until that is decided
KEPT = {"rq1": ANALYSIS / "rq01_scaling_predictability" / "pretraining" / "predictivity_seeds" / "scaling_regimes_outliers_paper"}
# the analysis figure rq2_font is drawn from (make_font_figures.py maps it to "rq2": paper_names() no longer does)
RQ2_SOURCE = ANALYSIS.joinpath("rq02_decision_accuracy", *PRED, "rq2_da_all_above_66_either_transformation_mono_axis")
# paper stem -> (the analysis stem it is a copy of, the formats copied)
FIGURES = {
    "rq0": (CHANCE_TOKENS / "pass_prob_vs_train_tokens_by_benchmark_1904_ckpts_include_rf_paper_vertical", ("png",)),
    "app_rq00_thresholds": (CHANCE_TOKENS / "pass_threshold_tokens_by_benchmark_1904_ckpts", ("tex",)),
    "app_rq00_token_exclusion": (ANALYSIS.joinpath("rq00_chance_vs_train_tokens", *PRED, "token_exclusion_da_size_mono_axis"),
                                 ("tex",)),
    "app_rq00_early_passes": (GATE / "early_passes", ("tex",)),
    "app_rq00_pass_counts_considered": (GATE / "gate_pass_counts_all_considered", ("tex",)),
    "app_rq10_reference_choice": (ANALYSIS.joinpath("rq10_size_generalisation", *PRED, "reference_choice_da_size_both_axes"),
                                  ("tex",)),
    "english_control_22": (ANALYSIS.joinpath("rq04_surrogates", *PRED, "review",
                                             "review_english_surrogates_da_size_en_minus_non_en_22_definitions_multi_axes"),
                           ("tex",)),
    # rq2 is its `_font` twin (make_font_figures.py: the paper's font sizes, DA-target, legends inside the panels),
    # drawn from paper_rq2.py's rq2_da_all_above_66_either_transformation_mono_axis; rerun that script after paper_rq2.py
    "rq2": (HERE / "rq2_font", ("png",)),
    "rq3": (ANALYSIS.joinpath("rq04_surrogates", *PRED, "rq3_surrogates_heatmap_paper"), ("png",)),
    "app_rq00_chance_share": (GATE / "first_size_share_paper", ("png",)),
    "app_rq00_chance_share_horizontal": (GATE / "first_size_share_paper_horizontal", ("png",)),
    "app_rq00_chance_full": (GATE / "first_size_above_random_paper", ("png",)),
    "app_rq00_chance_considered": (GATE / "first_size_share_all_considered_paper", ("png",)),
    "app_rq00_chance_reformulation": (ANALYSIS / "rq00_task_reformulation" / "reformulations_gate_paper", ("png",)),
    "app_rq00_majority_chance": (ANALYSIS / "rq00_gate_and_curves" / "majority_chance" / "majority_chance_paper", ("png",)),
    "app_rq02_da_goal_multi_axes_bpb": (DA_TOKENS / "da_goal_multi_axes_across_langs_bpb_paper", ("png",)),
    "app_rq00_chance_vs_train_tokens": (CHANCE_TOKENS / "pass_prob_vs_train_tokens_by_benchmark_1904_ckpts_paper", ("png",)),
    "app_rq00_benchmark_curves": (CURVES / "benchmark_curves_paper", ("png",)),
    "app_rq00_benchmark_size_curves": (CURVES / "benchmark_size_curves_paper", ("png",)),
    "app_rq00_above_random_external": (GATE / "above_random_external_paper", ("png",)),
    "app_external_models": (GATE / "above_random_external_models", ("tex",)),
    "app_rq05_design_decisions": (ANALYSIS.joinpath("rq05_design_decisions", *SEEDS, "da_all_lines_mono_axis_paper"), ("png",)),
    "app_rq06_language_transfer": (ANALYSIS.joinpath("rq06_language_transfer", *SEEDS, "transfer_da_all_lines_mono_axis_paper"),
                              ("png",)),
    "app_rq06_cross_task_hellaswag": (ANALYSIS.joinpath("rq06_language_transfer", *PRED,
                                                         "cross_task_da_size_by_language_hellaswag_all_languages_mono_axis_paper"),
                                      ("png",)),
    "app_rq06_family_transfer": (ANALYSIS.joinpath("rq06_language_transfer", *PRED, "above_chance_untrained_by_family_paper"),
                                 ("png",)),
    "app_rq06_family_lift": (ANALYSIS.joinpath("rq06_language_transfer", *PRED, "above_chance_untrained_lift_by_subfamily_paper"),
                             ("png",)),
    "app_rq07_external_frameworks": (ANALYSIS.joinpath("rq07_external_frameworks", *PRED, "snr_apertus_vs_snr_allenai_paper"),
                                ("png",)),
    "app_rq08_subset_selection": (ANALYSIS.joinpath("rq08_subset_selection", *PRED, "gain_over_null_paper"), ("png",)),
    "app_rq09_benchmark_design": (ANALYSIS.joinpath("rq09_benchmark_design", *PRED, "snr_per_family_ranked_paper_horizontal"),
                                  ("png",)),
    "app_rq09_design_da_correlation": (ANALYSIS.joinpath("rq09_benchmark_design", *PRED,
                                                          "design_da_size_correlation_above_66_either_mono_axis_paper"), ("png",)),
    "app_rq09_design_da_by_level": (ANALYSIS.joinpath("rq09_benchmark_design", *PRED,
                                                       "design_da_size_by_level_per_task_above_66_either_mono_axis_paper"), ("png",)),
    "app_rq09_design_da_quadrant": (ANALYSIS.joinpath("rq09_benchmark_design", *PRED,
                                                       "design_da_size_quadrant_per_task_mono_axis_paper"), ("png",)),
    "app_rq09_benchmark_characteristics": (ANALYSIS.joinpath("rq09_benchmark_design", *PRED, "benchmark_characteristics"),
                                           ("tex",)),
    "app_rq09_item_count": (ANALYSIS.joinpath("rq09_benchmark_design", *PRED, "item_count_da_all_mono_axis"), ("tex",)),
    "app_rq09_wave_robustness": (ANALYSIS.joinpath("rq09_benchmark_design", *PRED, "wave_robustness_da_size_mono_axis"),
                                 ("tex",)),
    "app_rq10_size_generalisation": (ANALYSIS.joinpath("rq10_size_generalisation", *PRED, "gate_share_and_da_size_mono_axis_paper"),
                                ("png",)),
    "app_rq11_evaluation_recipe": (ANALYSIS.joinpath("rq11_evaluation_recipe", *PRED, "recipe_da_size_variants_multi_axes_paper"),
                              ("png",)),
    "app_rq11_recipe_by_benchmark": (ANALYSIS.joinpath("rq11_evaluation_recipe", *PRED, "recipe_da_all_by_benchmark_multi_axes_paper"),
                                     ("png",)),
    # the main figures of the per-analysis appendix pages (make_rq_appendix.py)
    "app_rq02_bbpb": (ANALYSIS / "rq02_decision_accuracy" / "pretraining" / "predictivity"
                      / "rq2_da_all_above_66_either_transformation_by_scoring_mono_axis", ("png",)),
    "app_rq02_decision_accuracy": (ANALYSIS.joinpath("rq02_decision_accuracy", *PRED, "scale_convergence_da_size_multi_axes_paper"),
                              ("png",)),
    "app_rq02_da_by_language": (ANALYSIS.joinpath("rq02_decision_accuracy", *PRED, "rq2_da_all_by_benchmark_and_language_above_66_either_mono_axis"),
                                ("png",)),
    "app_rq02_da_size_by_language_per_proxy": (ANALYSIS.joinpath("rq02_decision_accuracy", *PRED,
                                                                 "rq2_da_size_by_benchmark_and_language_per_proxy_above_66_either_mono_axis"),
                                               ("png",)),
    "app_rq02_bbpb_acc_gate": (ANALYSIS.joinpath("rq02_decision_accuracy", *PRED, "bench_bpb_da_size_by_acc_gate_multi_axes_paper"),
                               ("png",)),
    "app_rq03_noise_and_snr": (ANALYSIS.joinpath("rq03_noise_and_snr", *SEEDS, "effect_vs_noise_paper"), ("png",)),
    "app_rq03_flip_attribution": (ANALYSIS.joinpath("rq03_noise_and_snr", *PRED, "flip_attribution_da_size_by_axis_both_axes"),
                                  ("tex",)),
    "app_rq04_surrogates": (ANALYSIS.joinpath("rq04_surrogates", *PRED, "top_variants_overall_paper"), ("png",)),
    "app_rq04_surrogates_by_scoring": (ANALYSIS.joinpath("rq04_surrogates", *PRED, "rq3_surrogates_by_scoring_paper"),
                                       ("png",)),
    "app_rq04_surrogates_mono_axis": (ANALYSIS.joinpath("rq04_surrogates", *PRED, "mono_axis", "rq3_surrogates_heatmap_paper"),
                                      ("png",)),
    "app_rq12_above_chance_items": (ANALYSIS.joinpath("rq12_above_chance_items", *PRED, "above_chance_items_snr_paper"),
                               ("png",)),
    "app_rq13_english_only": (ANALYSIS.joinpath("rq13_english_only", *PRED, "english_only_scores_paper"), ("png",)),
    "app_rq13_english_scaling_regimes": (ANALYSIS.joinpath("rq13_english_only", *PRED, "english_only_scaling_regimes_paper"),
                                         ("png",)),
    "app_rq13_english_scaling_regimes_l1_accuracy": (ANALYSIS.joinpath(
        "rq13_english_only", *PRED, "english_only_scaling_regimes_l1_accuracy_paper"), ("png",)),
    "app_rq13_english_scaling_regimes_l1_accuracy_tagged": (ANALYSIS.joinpath(
        "rq13_english_only", *PRED, "english_only_scaling_regimes_l1_accuracy_tagged_paper"), ("png",)),
    "app_snr_monolingual": (ANALYSIS.joinpath("rq13_english_only", *PRED, "english_only_allenai_snr_da_paper"), ("png",)),
    "app_snr_monolingual_table": (ANALYSIS.joinpath("rq13_english_only", *PRED, "english_only_allenai_snr_da"), ("tex",)),
    "app_rq02_definition_sensitivity": (ANALYSIS.joinpath("rq02_decision_accuracy", *PRED,
                                                          "da_size_definition_sensitivity_multi_axes"), ("tex",)),
    "app_rq02_agreement_measures": (ANALYSIS.joinpath("rq02_decision_accuracy", *PRED,
                                                      "agreement_da_size_equivalence_multi_axes"), ("tex",)),
    "app_rq02_agreement_correlation": (ANALYSIS.joinpath("rq02_decision_accuracy", *PRED,
                                                         "agreement_da_size_correlation_multi_axes_paper"), ("png",)),
    "app_rq02_seed_uncertainty": (ANALYSIS.joinpath("rq02_decision_accuracy", *PRED, "seed_uncertainty_da_all_seed_null_paper"),
                                  ("png",)),
    "app_rq02_permutation_null": (ANALYSIS.joinpath("rq02_permutation_null", *PRED, "permutation_null_da_size_paper"), ("png",)),
    "app_rq02_decisive_pairs": (ANALYSIS.joinpath("rq02_decisive_pairs", *PRED, "decisive_pairs_da_size_paper"), ("png",)),
    "app_rq14_proxy_item_selection": (ANALYSIS.joinpath("rq14_proxy_item_selection", *PRED,
                                                        "proxy_item_selection_da_size_multi_axes_paper"), ("png",)),
    # extra figures of an appendix page
    "app_rq02_rq2_crossfit": (ANALYSIS.joinpath("rq02_decision_accuracy", *PRED,
                                                "rq2_da_all_above_66_either_crossfit_transformation_mono_axis"), ("png",)),
    "app_rq02_decision_accuracy_crossfit": (ANALYSIS.joinpath(
        "rq02_decision_accuracy", *PRED, "scale_convergence_da_size_above_66_either_crossfit_multi_axes_paper"), ("png",)),
    # the fixed-task twins (one task set per line, rule 13) of the appendix "Fixed task sets"
    "app_rq02_fixed_rq2": (ANALYSIS.joinpath("rq02_decision_accuracy", *PRED,
                                             "rq2_da_all_above_66_either_transformation_mono_axis_fixed_tasks_paper"), ("png",)),
    "app_rq02_fixed_decision_accuracy": (ANALYSIS.joinpath("rq02_decision_accuracy", *PRED,
                                                           "scale_convergence_da_size_multi_axes_fixed_tasks_paper"), ("png",)),
    "app_rq05_fixed_design_decisions": (ANALYSIS.joinpath("rq05_design_decisions", *SEEDS,
                                                          "da_all_lines_mono_axis_fixed_tasks_paper"), ("png",)),
    "app_rq10_fixed_size_generalisation": (ANALYSIS.joinpath("rq10_size_generalisation", *PRED,
                                                             "gate_share_and_da_size_mono_axis_fixed_tasks_paper"), ("png",)),
    "app_rq11_fixed_evaluation_recipe": (ANALYSIS.joinpath("rq11_evaluation_recipe", *PRED,
                                                           "recipe_da_size_variants_multi_axes_fixed_tasks_paper"), ("png",)),
    "app_rq12_fixed_above_chance_items": (ANALYSIS.joinpath("rq12_above_chance_items", *PRED,
                                                            "above_chance_items_snr_fixed_tasks_paper"), ("png",)),
    "app_rq13_fixed_english_only": (ANALYSIS.joinpath("rq13_english_only", *PRED, "english_only_scores_fixed_tasks_paper"),
                                    ("png",)),
}
# drawn only from the cluster-only per-item store: absent until that run, not an error
PENDING = {"app_rq14_proxy_item_selection"}


def main() -> int:
    missing, copied = [], 0
    for stem, (src, exts) in FIGURES.items():
        for ext in exts:
            path = src.with_suffix(f".{ext}")
            if not path.is_file():
                if stem in PENDING:
                    print(f"  PENDING {path.relative_to(REPO)} (needs the per-item store)")
                else:
                    missing.append(str(path.relative_to(REPO)))
                continue
            dst = (TABLES if ext == "tex" else HERE) / f"{stem}.{ext}"
            if dst.is_file() and dst.read_bytes() == path.read_bytes():
                shutil.copystat(path, dst)        # unchanged bytes: not rewritten, but its mtime follows the source's
                continue                          # (as copy2 sets it), so the refresh's orphan scan sees it as written
            shutil.copy2(path, dst)
            copied += 1
    print(f"copied {copied} changed files into {HERE.relative_to(REPO)} and {TABLES.relative_to(REPO)}")
    for m in missing:
        print(f"  MISSING {m}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
