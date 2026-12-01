# Methodology (draft text for Chapter 3)

This document describes exactly what the code in `02_Code/` does, so it can be
adapted into the methods chapter. Numbers in brackets refer to the literature
review matrix (`literature_review_matrix.xlsx`).

## 3.1 Data source

Secondary analysis of the Karim (2022) dataset: 720 students from eight
Bangladeshi medical colleges, 202 variables, including the 18-item Bergen
Facebook Addiction Scale (BFAS), the Chen Internet Addiction Scale (CIAS-26),
PHQ-9, GAD-7, PSS-10, the Pittsburgh Sleep Quality Index (PSQI), internet and
Facebook usage habits and demographics. The BFAS measures *Facebook* addiction,
which is used here as a proxy for problematic social media use (PSMU).

A second dataset (Mosharrafa; 380 university students; PHQ-9, a BSMAS-type
scale, demographics) is used only for an external consistency check.

## 3.2 Data cleaning (`01_data_cleaning.py`)

* The code 999 (missing / not applicable) was set to missing in all variables.
* Likert responses outside the valid range of their scale were set to missing
  (e.g. BFAS = 11, 12, 13; CIAS = 0, 8, 32, 43; PSS = 5, 8, 11; GAD = 4, 10; PHQ = 4).
* Impossible values were set to missing: daily internet use > 24 h, > 20 social
  media accounts, > 50 posts per day; unlabelled codes in yes/no variables.
* **Yes/No coding.** The codebook labels many binary variables "0 = Yes, 1 = No",
  but skip-logic shows the stored data use 1 = Yes (e.g. 95% of students with
  `fake_ID = 0` have "not applicable" for the number of fake IDs; 98% with
  `Personal_Income = 0` have "no income" for the amount earned; 95% are coded 1
  for "uses the internet on a mobile phone"). Values were therefore kept as
  1 = Yes (evidence table: `T00_yes_no_coding_evidence.csv`).
* **PSS-10.** The original total was a plain sum without reverse-scoring items
  4, 5, 7 and 8. The total was recomputed with reverse scoring. Because the four
  positively worded items were internally inconsistent in this sample (see 3.3),
  the six-item *perceived helplessness* sub-scale is used as the stress measure
  in the models; the PSS-10 total is used in a sensitivity analysis.
* **PSQI.** Items Q7-Q9 were stored on a 1-4 scale instead of 0-3 (with 0-3
  coding only 4.6% of students would never have used sleep medication). They
  were recoded (value - 1). The seven PSQI components and the global score were
  recomputed from the items following Buysse et al. (1989); bed and wake times
  were read as hours.minutes on a 12-hour clock.
* All other scale totals (BFAS, CIAS, PHQ-9, GAD-7) were recomputed from items
  (person-mean prorating when at most 20% of items were missing) and compared
  with the dataset's own totals (`T00_score_recomputation_check.csv`).
* Every change is listed in `T00_cleaning_log.csv`.

## 3.3 Measurement (`02_measurement_labels.py`)

Internal consistency was assessed with Cronbach's alpha and McDonald's omega
(one-factor model). The six-factor structure of the BFAS was tested with a
maximum-likelihood confirmatory factor analysis (correlated factors, factor
variances fixed to 1; own implementation, items treated as continuous) and
compared with a one-factor model, reporting chi-square, CFI, TLI, RMSEA and SRMR.
An ordinal (WLSMV) CFA in R/lavaan is a possible robustness check.

## 3.4 Outcome definitions

Following Andreassen et al. (2012), one representative item per BFAS component
(items 1, 4, 9, 10, 13, 16 - the items the original dataset uses for its
component flags) was considered endorsed when scored 3 ("sometimes") or higher.

* **Primary label - polythetic:** at least 4 of the 6 components endorsed.
  (Reproduces the dataset's `FA_4_CFA` column exactly.)
* **Sensitivity 1 - monothetic:** all 6 components endorsed.
* **Sensitivity 2 - component-mean:** at least 4 of the 6 component means
  (3 items each) >= 3. (Reproduces `Bergen_avg_addiction_4` exactly.)
* **Sensitivity 3 - continuous:** BFAS-18 total score.

The original columns `Facebook_4addiction` and `Facebook_6_addiction` could not
be reproduced from the items with any standard rule (agreement 86% and 96%),
so they were not used. Prevalence is reported with Wilson 95% confidence intervals.

## 3.5 Behavioural phenotyping (`03_phenotyping.py`, `lpa.py`)

Indicators were the six BFAS component means, z-standardised. Mental-health
scores were deliberately *not* indicators, so they can validate the profiles
without circularity. Latent profile analysis with equal variances and zero
covariances across profiles (tidyLPA model 1 / mclust EEI) was fitted with the
EM algorithm (30 random starts) for 1-6 profiles. Class-specific variances were
not used because floor effects (11-24% of students scored the minimum on a
component) made those likelihoods degenerate.

Model selection rule (fixed before inspecting profile content): admissible
solutions had a smallest profile >= 5%, mean posterior probability >= .80 for
every profile, and a significant bootstrap likelihood-ratio test (BLRT, 99
parametric bootstrap samples) against k-1 profiles; among these the lowest BIC
was chosen. Entropy was reported but not used as a hard criterion (Nylund-Gibson
& Choi, 2018). Robustness: k-means and Ward clustering on the same indicators
(silhouette, adjusted Rand index with the LPA solution), bootstrap stability of
the chosen solution (100 resamples, ARI), and the 3-profile solution as a
sensitivity analysis. Profiles were compared on variables not used to form them
(PHQ-9, GAD-7, PSS, PSQI, usage, demographics) with Kruskal-Wallis tests
(epsilon squared) and chi-square tests (Cramer's V), Benjamini-Hochberg corrected.
Profile names are assigned by explicit rules on the z-score pattern (see code).

## 3.6 Explainable machine learning (`04_explainable_ml.py`)

* **Features (54):** demographics (12), usage behaviour and motives (36),
  PHQ-9, GAD-7, PSS helplessness, PSQI global, sleep duration, bedtime.
  BFAS items/components were excluded (they define the label); CIAS-26 and
  perceived-impact items were only used in sensitivity models.
* **Models:** L1-penalised logistic regression (baseline), random forest,
  XGBoost and an RBF support vector machine (sigmoid-calibrated).
* **Validation:** nested cross-validation - outer 5-fold stratified CV repeated
  3 times, inner 5-fold grid search on ROC-AUC. Median imputation and
  standardisation were fitted inside each training fold. Class imbalance was
  handled with class weights (`scale_pos_weight` for XGBoost).
* **Metrics:** ROC-AUC, PR-AUC, Brier score, F1, sensitivity, specificity and
  balanced accuracy at thresholds 0.5 and the sample prevalence; calibration
  curves; bootstrap 95% CIs (2,000 resamples) and paired bootstrap differences
  against the logistic baseline.
* **SHAP:** TreeSHAP for the best tree model. (a) Out-of-fold SHAP values (each
  student explained by a model that never saw them) - used for profile-level
  analysis and stability; (b) a final model tuned with 5-fold CV on all data -
  used for global bar, beeswarm, dependence and interaction plots. Stability:
  Spearman correlation of feature importance across outer folds and how often
  each feature is in the top 10.

## 3.7 Linking ML and phenotypes (`05_profile_shap.py`)

Out-of-fold SHAP values were averaged within each profile. For each profile,
modifiable features were ranked by mean |SHAP| inside the profile and kept as
"drivers" when they raised predicted risk on average or were shifted by more
than 0.2 SD in the risk direction relative to the whole sample.

## 3.8 External consistency check (`06_external_check.py`)

The Mosharrafa "BSMAS1" column is the PHQ-9 functional-difficulty question
(confirmed from the questionnaire) and the conflict item is missing, so a
five-item addiction score (salience, tolerance, mood modification, relapse,
withdrawal) was harmonised with the matching BFAS items (1, 5, 7, 11, 13) in
Karim 2022. In each sample the z-scored addiction score was regressed on
z-scored PHQ-9, sex, age (21+) and urban residence (OLS, HC3 errors). The aim is
to compare direction and size of the depression association, not to validate
the ML model (Mosharrafa has no usage variables).

## 3.9 Intervention Mapping (`07_intervention_mapping.py`)

IM steps 1-3 (Fernandez et al., 2019 [26]): (1) needs assessment = profile
pattern, distress and profile-level SHAP drivers; (2) performance objectives x
determinants for each elevated BFAS component and each driver; (3) theory-based
change methods from the Kok et al. (2016) taxonomy [25] with practical
applications, supported by [27]-[30]. The mapping rules are written as editable
dictionaries in the script. Prevention level (universal / selective / indicated)
follows the share of problematic users in each profile. The matrix is a proposal
and was not tested.

## 3.10 Sensitivity analyses (`08_sensitivity_analyses.py`)

With fixed hyper-parameters and repeated 5-fold CV: monothetic and
component-mean labels, adding CIAS-26, adding perceived-impact items, PSS-10
total instead of the helplessness sub-scale, and BFAS-18 total as a continuous
outcome (ridge and random-forest regression).

## 3.11 Software

Python 3.13; pandas, numpy, scipy, scikit-learn 1.9, xgboost 3.4, shap 0.54,
statsmodels, matplotlib. Seed 2026. Full log: `03_Experiments/run_log.txt`.

## References used in the code comments

* Andreassen, C. S., et al. (2012). Development of a Facebook Addiction Scale. *Psychological Reports, 110*(2), 501-517.
* Buysse, D. J., et al. (1989). The Pittsburgh Sleep Quality Index. *Psychiatry Research, 28*(2), 193-213.
* Nylund-Gibson, K., & Choi, A. Y. (2018). Ten frequently asked questions about latent class analysis. *Translational Issues in Psychological Science, 4*(4), 440-461.
* Kok, G., et al. (2016) [25]; Fernandez, M. E., et al. (2019) [26]; Lundberg & Lee (2017) [17].
