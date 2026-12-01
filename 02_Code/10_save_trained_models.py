"""
10_save_trained_models.py
-------------------------
Fits the final models on ALL 720 students and saves them to 07_Trained_Models/,
so they can be re-used without re-running the whole pipeline.

Saved:
  * <model>.joblib       - the four classifiers (full sklearn Pipeline: median
                           imputation [+ scaling] + model). Hyper-parameters are
                           tuned with the same 5-fold CV as the final model in
                           step 4 (same seed), so the random forest here is the
                           model behind the global SHAP plots.
  * lpa_phenotype_model.json - the 5-profile LPA (EEI) model: standardisation
                           constants, profile means, shared variances, weights,
                           profile ids and names. Reproduces the profile labels
                           of step 3.
  * model_card.json      - features (in order), label, thresholds, chosen
                           hyper-parameters, CV AUC, nested-CV AUC from T09,
                           library versions.
  * T20_trained_models_summary.csv (in 04_Results/tables)

Important: the nested-CV results (Table T09) are the honest performance
estimates. These final models are fitted on all data, so their performance on
these same 720 students is optimistic and must not be reported as test results.
"""
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

import config as C
from lpa import LPA_EEI
from model_zoo import make_models
from utils import StepLogger, save_table

C.set_seeds()
L = StepLogger("10_save_trained_models")
MODEL_DIR = C.ROOT / "07_Trained_Models"
MODEL_DIR.mkdir(exist_ok=True)

df = pd.read_csv(C.PROFILE_FILE)
df = df[df[C.PRIMARY_LABEL].notna()].reset_index(drop=True)
FEATS = C.FEATURES_MAIN
X = df[FEATS].astype(float)
y = df[C.PRIMARY_LABEL].astype(int).values
pos_w = (y == 0).sum() / (y == 1).sum()
prevalence = float(y.mean())

FILES = {"L1 logistic regression": "l1_logistic_regression.joblib",
         "Random forest": "random_forest.joblib",
         "XGBoost": "xgboost.joblib",
         "SVM (RBF)": "svm_rbf_calibrated.joblib"}

# nested-CV estimates from step 4 (the numbers to report)
t09 = pd.read_csv(C.TAB_DIR / "T09_model_performance.csv").set_index("model")

# ----------------------------------------------------------------------------
# 1. Classifiers
# ----------------------------------------------------------------------------
cv_full = StratifiedKFold(C.INNER_FOLDS, shuffle=True, random_state=C.SEED + 999)  # same as step 4
rows, card_models = [], {}
for name, (pipe, grid) in make_models(pos_w).items():
    gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv_full, n_jobs=-1).fit(X, y)
    path = MODEL_DIR / FILES[name]
    joblib.dump(gs.best_estimator_, path, compress=3)
    params = {k.replace("clf__estimator__", "").replace("clf__", ""): v for k, v in gs.best_params_.items()}
    train_auc = roc_auc_score(y, gs.best_estimator_.predict_proba(X)[:, 1])
    nested = t09.loc[name, "ROC_AUC"] if name in t09.index else ""
    rows.append({"model": name, "file": f"07_Trained_Models/{FILES[name]}",
                 "best_params": json.dumps(params, default=str),
                 "cv5_ROC_AUC_tuning": round(gs.best_score_, 3),
                 "nested_cv_ROC_AUC_report_this": nested,
                 "apparent_ROC_AUC_on_training_data_do_not_report": round(train_auc, 3),
                 "recommended": name == "Random forest"})
    card_models[name] = {"file": FILES[name], "best_params": params,
                         "cv5_roc_auc_used_for_tuning": round(gs.best_score_, 4),
                         "nested_cv_roc_auc (report this)": nested}
    L.log(f"{name}: params {params}, 5-fold CV AUC {gs.best_score_:.3f} -> saved {path.name}")

summary = pd.DataFrame(rows)
save_table(summary, "T20_trained_models_summary")

# ----------------------------------------------------------------------------
# 2. LPA phenotype model (same settings and seed as step 3)
# ----------------------------------------------------------------------------
ind = C.PROFILE_INDICATORS
ok = df[ind].notna().all(axis=1)
Xi = df.loc[ok, ind]
mean, sd = Xi.mean(), Xi.std(ddof=0)
Z = ((Xi - mean) / sd).values
k = int(df["profile_id"].max())
lpa = LPA_EEI(k, n_starts=30, random_state=C.SEED + k).fit(Z)
order = np.argsort(lpa.means_.mean(axis=1))            # profile 1 = lowest severity (as in step 3)
lab = np.argsort(order)[lpa.predict(Z)] + 1
agree = float((lab == df.loc[ok, "profile_id"].astype(int).values).mean())
L.log(f"LPA k = {k} refitted; agreement with step-3 profile labels = {agree:.3f}")
names = (df.dropna(subset=["profile_id"]).groupby("profile_id")["profile_name"].first()
         .rename(index=int).to_dict())
lpa_json = {
    "model": "Latent profile analysis, EEI (equal variances, zero covariances)",
    "indicators_in_order": ind,
    "standardise_with": {"mean": mean.round(6).tolist(), "sd": sd.round(6).tolist()},
    "profile_ids_in_order": list(range(1, k + 1)),
    "profile_names": {str(i): names.get(i, "") for i in range(1, k + 1)},
    "means_z": lpa.means_[order].round(6).tolist(),
    "shared_variances_z": lpa.var_.round(6).tolist(),
    "weights": lpa.weights_[order].round(6).tolist(),
    "agreement_with_thesis_labels": round(agree, 4),
    "how_to_assign": "z = (x - mean) / sd; log p_k = log w_k + sum_j log N(z_j | mu_kj, var_j); "
                     "profile = argmax_k p_k (see 02_Code/predict_new_students.py)",
}
json.dump(lpa_json, open(MODEL_DIR / "lpa_phenotype_model.json", "w"), indent=2)

# ----------------------------------------------------------------------------
# 3. Model card
# ----------------------------------------------------------------------------
card = {
    "thesis": "Beyond Detection: Behavioral Phenotyping of Problematic Social Media Use Among "
              "Bangladeshi Students Using Explainable ML and Intervention Mapping",
    "training_data": "Karim et al. (2023), n = 720 medical students (01_Data/processed/karim2022_with_profiles.csv)",
    "target": f"{C.PRIMARY_LABEL}: BFAS score >= 3 on at least 4 of the 6 component items (1 = problematic)",
    "n_train": int(len(y)), "n_positive": int(y.sum()), "prevalence": round(prevalence, 4),
    "features_in_order": FEATS,
    "missing_values": "allowed (median imputation is inside every pipeline)",
    "recommended_model": "Random forest",
    "thresholds": {"default": 0.5, "screening (= training prevalence)": round(prevalence, 3),
                   "note": "At 0.294 the random forest had sensitivity 0.805 / specificity 0.663 in nested CV."},
    "models": card_models,
    "warning": "Report the nested-CV performance (Table T09). Research model, not a diagnostic test.",
    "seed": C.SEED,
    "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                 "xgboost": xgboost.__version__, "joblib": joblib.__version__,
                 "numpy": np.__version__, "pandas": pd.__version__},
}
json.dump(card, open(MODEL_DIR / "model_card.json", "w"), indent=2, default=str)
L.log(f"Saved {len(FILES)} classifiers, LPA model and model card to {MODEL_DIR}")
