# Results summary (auto-generated)

Generated 2026-11-30 19:56 | Python 3.13.18 | seed 2026

## 1. Data cleaning (step 1)
- 720 students x 202 raw variables. 73 cleaning rules changed 6475 values (see T00_cleaning_log.csv).
- Yes/No columns are stored as 1 = Yes (codebook says 0 = Yes); verified with skip-logic (T00_yes_no_coding_evidence.csv).
- PSS-10 total in the original file was not reverse-scored; recomputed correctly. PSQI Q7-Q9 were stored 1-4 and recoded to 0-3.

## 2. Measurement and prevalence (step 2, RQ1)
- Cronbach alpha: BFAS-18 0.91, PHQ-9 0.79, GAD-7 0.81, PSS-10 0.58 (helplessness sub-scale 0.81), CIAS-26 0.91.
- BFAS 6-factor CFA (ML): CFI 0.921, TLI 0.899, RMSEA 0.071, SRMR 0.049 (1-factor: CFI 0.738, RMSEA 0.122).
- Polythetic: >=3 on >=4 of 6 component items (PRIMARY): 212/720 = 29.4% (95% CI 26.2-32.9).
- Component-mean: >=4 of 6 component means >=3 (18 items): 100/720 = 13.9% (95% CI 11.6-16.6).
- Monothetic: >=3 on all 6 component items: 50/720 = 6.9% (95% CI 5.3-9.0).

## 3. Phenotypes (step 3, RQ4)
- LPA (equal variances, k = 1-6). Chosen k = 5: BIC 10726.1, entropy 0.783, smallest profile 7.4%, BLRT p = 0.010.
  - P1 Low-risk casual users: n = 133 (18.5%); z: SA -0.86, TOL -1.14, MOOD -0.86, RELA -1.02, WIT -0.88, CON -1.06
  - P2 Moderate users: n = 302 (41.9%); z: SA -0.27, TOL -0.20, MOOD -0.17, RELA -0.37, WIT -0.34, CON -0.29
  - P3 Preoccupied users (high salience, low conflict): n = 53 (7.4%); z: SA +1.26, TOL +0.55, MOOD +0.28, RELA +0.13, WIT +0.37, CON -0.19
  - P4 Compulsive-conflict users (relapse and conflict): n = 162 (22.5%); z: SA +0.04, TOL +0.53, MOOD +0.43, RELA +0.88, WIT +0.47, CON +0.93
  - P5 Pervasive high-risk users: n = 70 (9.7%); z: SA +1.62, TOL +1.39, MOOD +1.17, RELA +1.42, WIT +1.75, CON +1.32
- Robustness: ARI with k-means 0.69, with Ward 0.63; bootstrap stability mean ARI 0.77.

## 4. Explainable ML (step 4, RQ2-RQ3)
- Random forest: ROC-AUC 0.804 (0.014) [95% CI 0.777-0.845], PR-AUC 0.627 (0.025), Brier 0.160 (0.004); dAUC vs LR 0.027 (+0.007 to +0.047).
- SVM (RBF): ROC-AUC 0.792 (0.007) [95% CI 0.762-0.830], PR-AUC 0.595 (0.006), Brier 0.161 (0.002); dAUC vs LR 0.011 (-0.003 to +0.026).
- XGBoost: ROC-AUC 0.787 (0.009) [95% CI 0.763-0.832], PR-AUC 0.611 (0.002), Brier 0.177 (0.001); dAUC vs LR 0.012 (-0.007 to +0.031).
- L1 logistic regression: ROC-AUC 0.782 (0.006) [95% CI 0.749-0.821], PR-AUC 0.565 (0.009), Brier 0.190 (0.002); dAUC vs LR 0.0 (+0.000 to +0.000).
- SHAP model: Random forest. Top 10 features: pss_helplessness, gad7_total, phq9_total, reason_overcome_loneliness, psqi_global, log_fb_friends, daily_internet_hours, log_reactions_per_day, bedtime_hours_after_9pm, years_on_social_media.
- SHAP stability across folds: mean Spearman rho 0.90; always in top 10: pss_helplessness, gad7_total, phq9_total, reason_overcome_loneliness, log_fb_friends, psqi_global, bedtime_hours_after_9pm.
- Strongest interactions: gad7_total x pss_helplessness; phq9_total x pss_helplessness; phq9_total x gad7_total.

## 5. Profile-level SHAP (step 4 end)
- P1 Low-risk casual users: (none: no modifiable driver elevated in this profile)
- P2 Moderate users: (none: no modifiable driver elevated in this profile)
- P3 Preoccupied users (high salience, low conflict): reason_overcome_loneliness, log_fb_friends, peak_use_all_day, log_reactions_per_day, bedtime_hours_after_9pm
- P4 Compulsive-conflict users (relapse and conflict): pss_helplessness, gad7_total, phq9_total, reason_overcome_loneliness
- P5 Pervasive high-risk users: pss_helplessness, gad7_total, phq9_total, reason_overcome_loneliness, log_fb_friends

## 6. Sensitivity analyses
- S0 primary (reference) | L1 logistic regression: AUC 0.782
- S0 primary (reference) | Random forest: AUC 0.810
- S1 monothetic label | L1 logistic regression: AUC 0.770
- S1 monothetic label | Random forest: AUC 0.775
- S2 component-mean label | L1 logistic regression: AUC 0.795
- S2 component-mean label | Random forest: AUC 0.829
- S3 + CIAS-26 total | L1 logistic regression: AUC 0.848
- S3 + CIAS-26 total | Random forest: AUC 0.866
- S4 + perceived impact items | L1 logistic regression: AUC 0.797
- S4 + perceived impact items | Random forest: AUC 0.826
- S5 PSS-10 total instead of helplessness | L1 logistic regression: AUC 0.775
- S5 PSS-10 total instead of helplessness | Random forest: AUC 0.807
- S6 continuous BFAS-18 total | Ridge regression: R2 0.346
- S6 continuous BFAS-18 total | Random forest regressor: R2 0.360

## 7. External consistency check (step 5)
- Karim 2022: PHQ-9 -> addiction beta 0.40 (95% CI 0.33-0.48), n = 713
- Mosharrafa: PHQ-9 -> addiction beta 0.71 (95% CI 0.64-0.78), n = 380

## 8. Intervention mapping (step 6)
- See 04_Results/intervention_matrix.md and T16_intervention_matrix.csv.