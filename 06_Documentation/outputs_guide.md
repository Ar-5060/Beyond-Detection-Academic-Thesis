# Outputs guide: which table / figure answers which question

All files are in `04_Results/` and are re-created by `python 02_Code/run_all.py`.

| File | Content | Thesis use |
|---|---|---|
| T00_cleaning_log.csv | Every cleaning rule, number of values changed, reason | Appendix (O1) |
| T00_yes_no_coding_evidence.csv | Skip-logic evidence that yes/no variables are 1 = Yes | Appendix |
| T00_score_recomputation_check.csv | Recomputed vs original scale scores | Appendix |
| T01_descriptives.csv | Sample characteristics | Table 1 (Ch. 4) |
| T02_reliability.csv | Cronbach alpha, McDonald omega | Ch. 4 |
| T03_bfas_cfa_fit.csv, T03b, T03c | BFAS CFA fit, loadings, factor correlations | Ch. 4 |
| T04_prevalence.csv, T04b, T04c | Prevalence under 3 rules (95% CI), agreement with original labels, by sex | RQ1, H1 |
| F01_prevalence_by_rule.png, F02_bfas_component_endorsement.png | Prevalence and component endorsement | RQ1 |
| T05_lpa_fit.csv, F03_lpa_fit_indices.png | LPA fit for k = 1-6, BLRT, chosen k | RQ4 |
| T06_profile_means.csv, F04_profile_plot.png | Profile patterns (z and raw means) | RQ4, H4 |
| T07_profile_comparison.csv, F05_profile_distress.png | Profiles vs mental health, sleep, usage, demographics | RQ4 |
| T08_clustering_robustness.csv, T08b, T08c, F06 | k-means / Ward / bootstrap stability, k = 3 sensitivity | RQ4 robustness |
| T09_model_performance.csv, F07_roc_curves.png, F08_calibration.png | Nested-CV performance of 4 models | RQ2, H2 |
| T10_shap_global_importance.csv, F09_shap_bar.png, F10_shap_beeswarm.png, F11_shap_dependence.png | Global SHAP | RQ3, H3 |
| T11_shap_top_interactions.csv | SHAP interaction pairs | RQ3 |
| T12_shap_stability.csv | Stability of SHAP ranking across folds | RQ3 robustness |
| T13_logistic_coefficients.csv | L1 logistic odds ratios (transparent baseline) | RQ3 |
| T14_profile_shap_means.csv, T15_profile_top_drivers.csv, F12_profile_shap_heatmap.png | Profile-level SHAP | Link RQ3-RQ4 |
| T16_intervention_matrix.csv, T16b, intervention_matrix.md | Phenotype x intervention matrix | RQ5 (Ch. 7) |
| T17_sensitivity_analyses.csv | Alternative labels / features | G5, robustness |
| T18_external_harmonisation.csv, T19_external_regression.csv, F13_external_consistency.png | Karim vs Mosharrafa | O6 |
| T20_trained_models_summary.csv, `07_Trained_Models/` | Final models fitted on all data (saved for re-use; report T09, not these) | Reuse / deployment |

`03_Experiments/` holds the raw experiment records: fold-level metrics
(`nested_cv_fold_results.csv`), chosen hyper-parameters per fold
(`nested_cv_best_params.csv`), out-of-fold predicted probabilities
(`oof_predictions.csv`), sensitivity results and the full run log.
