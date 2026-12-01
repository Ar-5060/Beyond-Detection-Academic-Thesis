"""
04_explainable_ml.py  (Thesis plan step 4: Explainable ML, RQ2 + RQ3)
---------------------------------------------------------------------
Input : 01_Data/processed/karim2022_with_profiles.csv
Output: 04_Results/tables/T09_model_performance.csv
        04_Results/tables/T10_shap_global_importance.csv
        04_Results/tables/T11_shap_top_interactions.csv
        04_Results/tables/T12_shap_stability.csv
        04_Results/tables/T13_logistic_coefficients.csv
        04_Results/figures/F07_roc_curves.png, F08_calibration.png,
                           F09_shap_bar.png, F10_shap_beeswarm.png,
                           F11_shap_dependence.png
        03_Experiments/nested_cv_fold_results.csv, nested_cv_best_params.csv,
                       oof_predictions.csv
        01_Data/processed/oof_shap_values.csv  (out-of-fold SHAP, used in step 5)

Design (no data leakage):
  * Label: label_polythetic (primary). Features: demographics, usage behaviour,
    PHQ-9, GAD-7, PSS helplessness, PSQI, sleep timing. NO BFAS items/components,
    NO CIAS (sensitivity only, see 08_sensitivity_analyses.py).
  * Nested CV: outer 5-fold stratified (repeated 3x with different seeds),
    inner 5-fold grid search on ROC-AUC. Imputation and scaling are fitted inside
    each training fold (sklearn Pipeline). Class imbalance: class weights.
  * Models: L1 logistic regression (baseline), random forest, XGBoost, SVM (RBF,
    sigmoid-calibrated).
  * SHAP: TreeSHAP on the better tree model. (a) out-of-fold SHAP values - each
    student explained by a model that never saw them; (b) a final model tuned
    and fitted on all data for the global plots.
"""
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

import config as C
from utils import StepLogger, save_fig, save_table, set_plot_style

C.set_seeds()
set_plot_style()
L = StepLogger("04_explainable_ml")

df = pd.read_csv(C.PROFILE_FILE)
df = df[df[C.PRIMARY_LABEL].notna()].reset_index(drop=True)
FEATS = C.FEATURES_MAIN
X = df[FEATS].astype(float)
y = df[C.PRIMARY_LABEL].astype(int).values
ids = df["respondent_id"].values
L.log(f"n = {len(y)}, positives = {y.sum()} ({100 * y.mean():.1f}%), features = {len(FEATS)}")
L.log(f"Missing values in feature matrix: {int(X.isna().sum().sum())} cells (imputed inside folds)")


from model_zoo import make_models  # noqa: E402  (model definitions shared with step 10)


MODEL_NAMES = list(make_models(1.0).keys())
TREE_MODELS = ["Random forest", "XGBoost"]


def metrics(y_true, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return {"ROC_AUC": roc_auc_score(y_true, p), "PR_AUC": average_precision_score(y_true, p),
            "Brier": brier_score_loss(y_true, p), "F1": f1_score(y_true, pred),
            "Sensitivity": recall_score(y_true, pred), "Specificity": recall_score(1 - y_true, 1 - pred),
            "Balanced_accuracy": balanced_accuracy_score(y_true, pred)}


def tree_shap(pipe, X_part):
    """SHAP values (log-odds for XGBoost, probability for RF) on imputed data."""
    Xi = pd.DataFrame(pipe.named_steps["imp"].transform(X_part), columns=FEATS, index=X_part.index)
    est = pipe.named_steps["clf"]
    sv = shap.TreeExplainer(est).shap_values(Xi)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv, Xi


# ----------------------------------------------------------------------------
# 1. Nested cross-validation
# ----------------------------------------------------------------------------
oof = {r: {m: np.full(len(y), np.nan) for m in MODEL_NAMES} for r in range(C.OUTER_REPEATS)}
oof_shap = {m: np.full((len(y), len(FEATS)), np.nan) for m in TREE_MODELS}
fold_rows, param_rows, fold_importance = [], [], {m: [] for m in TREE_MODELS}

for r in range(C.OUTER_REPEATS):
    outer = StratifiedKFold(C.OUTER_FOLDS, shuffle=True, random_state=C.SEED + r)
    for f, (tr, te) in enumerate(outer.split(X, y)):
        pos_w = (y[tr] == 0).sum() / (y[tr] == 1).sum()
        inner = StratifiedKFold(C.INNER_FOLDS, shuffle=True, random_state=C.SEED + 100 + r * 10 + f)
        for name, (pipe, grid) in make_models(pos_w).items():
            gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=-1, refit=True)
            gs.fit(X.iloc[tr], y[tr])
            p = gs.predict_proba(X.iloc[te])[:, 1]
            oof[r][name][te] = p
            fold_rows.append({"repeat": r + 1, "fold": f + 1, "model": name,
                              "inner_cv_auc": gs.best_score_, **metrics(y[te], p)})
            param_rows.append({"repeat": r + 1, "fold": f + 1, "model": name, **gs.best_params_})
            if r == 0 and name in TREE_MODELS:
                sv, _ = tree_shap(gs.best_estimator_, X.iloc[te])
                oof_shap[name][te] = sv
                fold_importance[name].append(np.abs(sv).mean(axis=0))
        L.log(f"  repeat {r+1} fold {f+1} done: " +
              ", ".join(f"{m.split()[0]} AUC={fold_rows[-4 + i]['ROC_AUC']:.3f}" for i, m in enumerate(MODEL_NAMES)))

fold_df = pd.DataFrame(fold_rows)
save_table(fold_df.round(4), "nested_cv_fold_results", folder=C.EXP_DIR)
save_table(pd.DataFrame(param_rows), "nested_cv_best_params", folder=C.EXP_DIR)

# ----------------------------------------------------------------------------
# 2. Performance summary (+ bootstrap CI and paired difference vs baseline)
# ----------------------------------------------------------------------------
rng = np.random.default_rng(C.SEED)
p_avg = {m: np.mean([oof[r][m] for r in range(C.OUTER_REPEATS)], axis=0) for m in MODEL_NAMES}
boot_idx = [rng.integers(0, len(y), len(y)) for _ in range(C.N_BOOT_CI)]
boot_idx = [b for b in boot_idx if 0 < y[b].sum() < len(b)]
boot_auc = {m: np.array([roc_auc_score(y[b], p_avg[m][b]) for b in boot_idx]) for m in MODEL_NAMES}

perf = []
for m in MODEL_NAMES:
    per_rep = pd.DataFrame([metrics(y, oof[r][m]) for r in range(C.OUTER_REPEATS)])
    row = {"model": m}
    for k in per_rep.columns:
        row[k] = f"{per_rep[k].mean():.3f} ({per_rep[k].std(ddof=1):.3f})"
    row["ROC_AUC_mean"] = per_rep.ROC_AUC.mean()
    row["ROC_AUC_95CI"] = f"{np.percentile(boot_auc[m], 2.5):.3f}-{np.percentile(boot_auc[m], 97.5):.3f}"
    diff = boot_auc[m] - boot_auc["L1 logistic regression"]
    row["dAUC_vs_LR"] = f"{np.mean(diff):+.3f}"
    row["dAUC_vs_LR_95CI"] = f"{np.percentile(diff, 2.5):+.3f} to {np.percentile(diff, 97.5):+.3f}"
    # second operating point: threshold = sample prevalence (folds are stratified,
    # so this equals the training-fold prevalence to within 0.2 percentage points)
    thr = y.mean()
    per_rep2 = pd.DataFrame([metrics(y, oof[r][m], thr) for r in range(C.OUTER_REPEATS)])
    for k in ["F1", "Sensitivity", "Specificity", "Balanced_accuracy"]:
        row[f"{k}_at_prevalence_thr"] = f"{per_rep2[k].mean():.3f} ({per_rep2[k].std(ddof=1):.3f})"
    perf.append(row)
perf = pd.DataFrame(perf).sort_values("ROC_AUC_mean", ascending=False)
best_model = perf.iloc[0].model
shap_model = max(TREE_MODELS, key=lambda m: perf.set_index("model").loc[m, "ROC_AUC_mean"])
perf["best_overall"] = perf.model == best_model
perf["used_for_SHAP"] = perf.model == shap_model
save_table(perf.drop(columns="ROC_AUC_mean"), "T09_model_performance")
L.log("Model performance, mean (SD) over 3 repeats of nested 5x5 CV (thresholds 0.5 and prevalence):\n" +
      perf.drop(columns=["ROC_AUC_mean"]).to_string(index=False))
L.log(f"Best model (ROC-AUC): {best_model}; SHAP explained model: {shap_model}")

pd.DataFrame({"respondent_id": ids, "y_true": y, **{f"p_{m}": p_avg[m] for m in MODEL_NAMES}}) \
    .to_csv(C.EXP_DIR / "oof_predictions.csv", index=False)

# F07 ROC curves ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.4, 5))
for i, m in enumerate(MODEL_NAMES):
    fpr, tpr, _ = roc_curve(y, p_avg[m])
    ax.plot(fpr, tpr, lw=2, color=C.PALETTE[i], label=f"{m} (AUC {roc_auc_score(y, p_avg[m]):.3f})")
ax.plot([0, 1], [0, 1], color=C.TEXT2, lw=1, ls="--")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC curves (out-of-fold, nested CV)")
ax.legend(loc="lower right", fontsize=8.5)
save_fig(fig, "F07_roc_curves")

# F08 calibration ----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.4, 5))
for i, m in enumerate(MODEL_NAMES):
    fy, fx = calibration_curve(y, p_avg[m], n_bins=8, strategy="quantile")
    ax.plot(fx, fy, marker="o", lw=2, ms=6, color=C.PALETTE[i], label=m,
            markeredgecolor="white", markeredgewidth=1)
ax.plot([0, 1], [0, 1], color=C.TEXT2, lw=1, ls="--", label="Perfect calibration")
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed proportion")
ax.set_title("Calibration (out-of-fold)")
ax.legend(fontsize=8.5)
save_fig(fig, "F08_calibration")

# ----------------------------------------------------------------------------
# 3. SHAP stability across outer folds (repeat 1)
# ----------------------------------------------------------------------------
imp_mat = np.vstack(fold_importance[shap_model])
rhos = [spearmanr(imp_mat[a], imp_mat[b])[0] for a in range(len(imp_mat)) for b in range(a + 1, len(imp_mat))]
top10_sets = [set(np.argsort(-row)[:10]) for row in imp_mat]
freq = pd.Series(0, index=FEATS)
for s in top10_sets:
    for j in s:
        freq.iloc[j] += 1
stab = pd.DataFrame({"feature": FEATS, "mean_abs_shap_across_folds": imp_mat.mean(0),
                     "sd_across_folds": imp_mat.std(0), "folds_in_top10": freq.values}) \
    .sort_values("mean_abs_shap_across_folds", ascending=False)
stab["mean_pairwise_spearman_rho_all_features"] = round(float(np.mean(rhos)), 3)
save_table(stab.round(4), "T12_shap_stability")
L.log(f"SHAP stability ({shap_model}): mean pairwise Spearman rho of feature importance across "
      f"folds = {np.mean(rhos):.3f}; features in top-10 of all 5 folds: "
      f"{', '.join(stab.loc[stab.folds_in_top10 == 5, 'feature'])}")

# OOF SHAP file for step 5 (profile-level SHAP)
oofs = pd.DataFrame(oof_shap[shap_model], columns=FEATS)
oofs.insert(0, "respondent_id", ids)
oofs.insert(1, "shap_model", shap_model)
oofs.to_csv(C.OOF_SHAP_FILE, index=False)

# ----------------------------------------------------------------------------
# 4. Final models fitted on all data (for global SHAP plots and LR coefficients)
# ----------------------------------------------------------------------------
pos_w = (y == 0).sum() / (y == 1).sum()
cv_full = StratifiedKFold(C.INNER_FOLDS, shuffle=True, random_state=C.SEED + 999)
models_full = make_models(pos_w)
pipe, grid = models_full[shap_model]
gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv_full, n_jobs=-1).fit(X, y)
final = gs.best_estimator_
L.log(f"Final {shap_model} params (tuned on all data): {gs.best_params_}, inner AUC {gs.best_score_:.3f}")
sv, Xi = tree_shap(final, X)
unit = "log-odds" if shap_model == "XGBoost" else "probability"

glob = pd.DataFrame({"feature": FEATS, "mean_abs_shap": np.abs(sv).mean(0),
                     "mean_shap_when_high": [sv[Xi[f] > Xi[f].median(), j].mean() if Xi[f].nunique() > 2
                                             else sv[Xi[f] == 1, j].mean() for j, f in enumerate(FEATS)],
                     "direction_spearman_value_vs_shap": [spearmanr(Xi[f], sv[:, j])[0] if Xi[f].nunique() > 1
                                                          else np.nan for j, f in enumerate(FEATS)],
                     "feature_type": [C.FEATURE_TYPE[f] for f in FEATS]})
glob["direction"] = np.where(glob.direction_spearman_value_vs_shap > 0.1, "higher value -> higher risk",
                             np.where(glob.direction_spearman_value_vs_shap < -0.1, "higher value -> lower risk",
                                      "mixed / weak"))
glob = glob.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
glob.insert(0, "rank", np.arange(1, len(glob) + 1))
glob["shap_unit"] = unit
save_table(glob.round(4), "T10_shap_global_importance")
L.log("Top 15 SHAP features:\n" + glob.head(15)[["rank", "feature", "mean_abs_shap", "direction",
                                                  "feature_type"]].to_string(index=False))

# F09 bar ---------------------------------------------------------------------------
top = glob.head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 6.5))
ax.barh(top.feature, top.mean_abs_shap, color=C.PALETTE[0], height=0.65)
ax.set_xlabel(f"Mean |SHAP value| ({unit})")
ax.set_title(f"Global feature importance ({shap_model}, top 20)")
ax.grid(axis="y", visible=False)
save_fig(fig, "F09_shap_bar")

# F10 beeswarm ------------------------------------------------------------------------
plt.figure()
shap.summary_plot(sv, Xi, max_display=20, show=False, plot_size=(8.5, 7.5))
plt.title(f"SHAP summary ({shap_model}); colour = feature value")
fig = plt.gcf()
save_fig(fig, "F10_shap_beeswarm")

# F11 dependence plots for the 4 most important continuous features -------------------
cont = [f for f in glob.feature if Xi[f].nunique() > 5][:4]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
for ax, f in zip(axes, cont):
    j = FEATS.index(f)
    ax.scatter(Xi[f], sv[:, j], s=10, alpha=0.5, color=C.PALETTE[0], edgecolors="none")
    ax.axhline(0, color=C.TEXT2, lw=0.8)
    ax.set_xlabel(f)
    ax.set_title(f, fontsize=10)
axes[0].set_ylabel(f"SHAP value ({unit})")
fig.suptitle("SHAP dependence plots", fontweight="bold", y=1.03)
save_fig(fig, "F11_shap_dependence")

# Interactions ----------------------------------------------------------------------------
sub = Xi if shap_model == "XGBoost" else Xi.sample(200, random_state=C.SEED)
inter = shap.TreeExplainer(final.named_steps["clf"]).shap_interaction_values(sub)
if isinstance(inter, list):
    inter = inter[1]
inter = np.asarray(inter)
if inter.ndim == 4:
    inter = inter[..., 1]
mi = np.abs(inter).mean(0)
pairs = [(FEATS[a], FEATS[b], 2 * mi[a, b]) for a in range(len(FEATS)) for b in range(a + 1, len(FEATS))]
pairs = pd.DataFrame(pairs, columns=["feature_1", "feature_2", "mean_abs_interaction"]) \
    .sort_values("mean_abs_interaction", ascending=False).head(15)
save_table(pairs.round(5), "T11_shap_top_interactions")
L.log("Top SHAP interactions:\n" + pairs.head(8).to_string(index=False))

# Logistic regression coefficients (transparent baseline) ---------------------------------
pipe, grid = models_full["L1 logistic regression"]
gs_lr = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv_full, n_jobs=-1).fit(X, y)
coef = gs_lr.best_estimator_.named_steps["clf"].coef_[0]
lr_tab = pd.DataFrame({"feature": FEATS, "std_coefficient": coef, "odds_ratio_per_SD": np.exp(coef),
                       "feature_type": [C.FEATURE_TYPE[f] for f in FEATS]})
lr_tab = lr_tab.reindex(lr_tab.std_coefficient.abs().sort_values(ascending=False).index)
lr_tab["selected_by_L1"] = lr_tab.std_coefficient != 0
save_table(lr_tab.round(4), "T13_logistic_coefficients")
L.log(f"L1 logistic regression (C={gs_lr.best_params_['clf__C']}): "
      f"{int(lr_tab.selected_by_L1.sum())} of {len(FEATS)} features kept")
L.log("Step 4 finished.")
