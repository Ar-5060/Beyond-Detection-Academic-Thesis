"""
09_results_summary.py
---------------------
Collects the key numbers from 04_Results/tables into one readable file:
05_Notes/results_summary.md (English, auto-generated - do not edit by hand;
re-run the pipeline instead).
"""
import datetime as dt
import platform

import pandas as pd

import config as C
from utils import StepLogger

L = StepLogger("09_results_summary")
T = lambda name: pd.read_csv(C.TAB_DIR / f"{name}.csv")

clean_log = T("T00_cleaning_log")
rel = T("T02_reliability").set_index("scale")
cfa = T("T03_bfas_cfa_fit")
prev = T("T04_prevalence").set_index("label")
fit = T("T05_lpa_fit")
pm = T("T06_profile_means")
rob = T("T08_clustering_robustness")
perf = T("T09_model_performance")
glob = T("T10_shap_global_importance")
inter = T("T11_shap_top_interactions")
stab = T("T12_shap_stability")
drv = T("T15_profile_top_drivers")
sens = T("T17_sensitivity_analyses")
k = int(fit.loc[fit.chosen, "k"].iloc[0])
chosen = fit[fit.chosen].iloc[0]
c6 = cfa.iloc[0]

out = []
w = out.append
w("# Results summary (auto-generated)")
w("")
w(f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} | Python {platform.python_version()} | seed {C.SEED}")
w("")
w("## 1. Data cleaning (step 1)")
w(f"- 720 students x 202 raw variables. {len(clean_log)} cleaning rules changed "
  f"{int(clean_log.n_values_changed.sum())} values (see T00_cleaning_log.csv).")
w("- Yes/No columns are stored as 1 = Yes (codebook says 0 = Yes); verified with skip-logic (T00_yes_no_coding_evidence.csv).")
w("- PSS-10 total in the original file was not reverse-scored; recomputed correctly. PSQI Q7-Q9 were stored 1-4 and recoded to 0-3.")
w("")
w("## 2. Measurement and prevalence (step 2, RQ1)")
w(f"- Cronbach alpha: BFAS-18 {rel.loc['BFAS-18 (total)', 'cronbach_alpha']:.2f}, PHQ-9 {rel.loc['PHQ-9', 'cronbach_alpha']:.2f}, "
  f"GAD-7 {rel.loc['GAD-7', 'cronbach_alpha']:.2f}, PSS-10 {rel.loc['PSS-10 (reverse-scored)', 'cronbach_alpha']:.2f} "
  f"(helplessness sub-scale {rel.loc['PSS helplessness (6 negative items)', 'cronbach_alpha']:.2f}), CIAS-26 {rel.loc['CIAS-26', 'cronbach_alpha']:.2f}.")
w(f"- BFAS 6-factor CFA (ML): CFI {c6.CFI:.3f}, TLI {c6.TLI:.3f}, RMSEA {c6.RMSEA:.3f}, SRMR {c6.SRMR:.3f} "
  f"(1-factor: CFI {cfa.iloc[1].CFI:.3f}, RMSEA {cfa.iloc[1].RMSEA:.3f}).")
for lab in ["label_polythetic", "label_component_mean", "label_monothetic"]:
    r = prev.loc[lab]
    w(f"- {r.rule}: {r.n_positive}/{r.n} = {r.prevalence_pct}% (95% CI {r.ci95_low}-{r.ci95_high}).")
w("")
w("## 3. Phenotypes (step 3, RQ4)")
w(f"- LPA (equal variances, k = 1-6). Chosen k = {k}: BIC {chosen.BIC:.1f}, entropy {chosen.entropy:.3f}, "
  f"smallest profile {100 * chosen.smallest_class_share:.1f}%, BLRT p = {chosen.BLRT_p:.3f}.")
for _, r in pm.iterrows():
    w(f"  - P{r.profile_id} {r.profile_name}: n = {r.n} ({r.share_pct}%); z: SA {r.SA_z:+.2f}, TOL {r.TOL_z:+.2f}, "
      f"MOOD {r.MOOD_z:+.2f}, RELA {r.RELA_z:+.2f}, WIT {r.WIT_z:+.2f}, CON {r.CON_z:+.2f}")
rk = rob[rob.k == k].iloc[0]
w(f"- Robustness: ARI with k-means {rk.ARI_LPA_vs_kmeans:.2f}, with Ward {rk.ARI_LPA_vs_ward:.2f}; "
  f"bootstrap stability mean ARI {rk.bootstrap_ARI_mean_chosen_k:.2f}.")
w("")
w("## 4. Explainable ML (step 4, RQ2-RQ3)")
for _, r in perf.iterrows():
    w(f"- {r.model}: ROC-AUC {r.ROC_AUC} [95% CI {r.ROC_AUC_95CI}], PR-AUC {r.PR_AUC}, Brier {r.Brier}; "
      f"dAUC vs LR {r.dAUC_vs_LR} ({r.dAUC_vs_LR_95CI}).")
sm = perf[perf.used_for_SHAP].model.iloc[0]
w(f"- SHAP model: {sm}. Top 10 features: " + ", ".join(glob.feature.head(10)) + ".")
w(f"- SHAP stability across folds: mean Spearman rho {stab.mean_pairwise_spearman_rho_all_features.iloc[0]:.2f}; "
  "always in top 10: " + ", ".join(stab.loc[stab.folds_in_top10 == 5, "feature"]) + ".")
w("- Strongest interactions: " + "; ".join(f"{a} x {b}" for a, b in zip(inter.feature_1.head(3), inter.feature_2.head(3))) + ".")
w("")
w("## 5. Profile-level SHAP (step 4 end)")
for pid, g in drv.groupby("profile_id"):
    w(f"- P{pid} {g.profile_name.iloc[0]}: " + ", ".join(g.feature))
w("")
w("## 6. Sensitivity analyses")
for _, r in sens.iterrows():
    metric = f"AUC {r.ROC_AUC:.3f}" if pd.notna(r.get("ROC_AUC")) else f"R2 {r.R2:.3f}"
    w(f"- {r.scenario} | {r.model}: {metric}")
w("")
ext = C.TAB_DIR / "T19_external_regression.csv"
if ext.exists():
    e = pd.read_csv(ext)
    e = e[e.predictor == "phq9_total"]
    w("## 7. External consistency check (step 5)")
    for _, r in e.iterrows():
        w(f"- {r.dataset}: PHQ-9 -> addiction beta {r.beta:.2f} (95% CI {r.ci_low:.2f}-{r.ci_high:.2f}), n = {r.n}")
    w("")
w("## 8. Intervention mapping (step 6)")
w("- See 04_Results/intervention_matrix.md and T16_intervention_matrix.csv.")
(C.NOTES_DIR / "results_summary.md").write_text("\n".join(out), encoding="utf-8")
L.log("Wrote 05_Notes/results_summary.md")
L.log("Step 9 finished.")
