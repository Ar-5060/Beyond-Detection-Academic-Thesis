"""
08_sensitivity_analyses.py  (robustness of the ML findings)
-----------------------------------------------------------
Input : 01_Data/processed/karim2022_with_profiles.csv
Output: 03_Experiments/sensitivity_results.csv
        04_Results/tables/T17_sensitivity_analyses.csv (same content)

Scenarios (hyper-parameters fixed in advance, so plain repeated CV is unbiased):
  S0  primary label (polythetic) + main features            [reference]
  S1  monothetic label (all 6 components)                    [label definition, G5]
  S2  component-mean label (18-item component means)         [label definition]
  S3  primary label + CIAS-26 total                          [internet addiction as feature]
  S4  primary label + perceived negative impact items        [outcome-adjacent features]
  S5  primary label, PSS-10 total instead of helplessness    [stress measure choice]
  S6  continuous BFAS-18 total (regression)                  [no cut-off at all]
For each scenario: L1 logistic regression and random forest, repeated stratified
5-fold CV (3 repeats), plus the top-5 random-forest SHAP features (fit on all data).
"""
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import average_precision_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config as C
from utils import StepLogger, save_table

C.set_seeds()
L = StepLogger("08_sensitivity_analyses")
df = pd.read_csv(C.PROFILE_FILE)

main = C.FEATURES_MAIN
pss_swap = [("pss10_total" if f == "pss_helplessness" else f) for f in main]
SCEN = [
    ("S0 primary (reference)", "label_polythetic", main, "clf"),
    ("S1 monothetic label", "label_monothetic", main, "clf"),
    ("S2 component-mean label", "label_component_mean", main, "clf"),
    ("S3 + CIAS-26 total", "label_polythetic", main + ["cias_total"], "clf"),
    ("S4 + perceived impact items", "label_polythetic", main + C.FEATURES_IMPACT, "clf"),
    ("S5 PSS-10 total instead of helplessness", "label_polythetic", pss_swap, "clf"),
    ("S6 continuous BFAS-18 total", "bfas_total", main, "reg"),
]


def lr():
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("clf", LogisticRegression(l1_ratio=1.0, solver="saga", C=0.1, class_weight="balanced",
                                                max_iter=20000, random_state=C.SEED))])


def rf():
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                    random_state=C.SEED, n_jobs=-1))])


def ridge():
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("clf", RidgeCV(alphas=np.logspace(-2, 3, 20)))])


def rfr():
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("clf", RandomForestRegressor(n_estimators=300, random_state=C.SEED, n_jobs=-1,
                                                   min_samples_leaf=3))])


rows = []
for name, target, feats, kind in SCEN:
    d = df[df[target].notna()]
    X, y = d[feats].astype(float), d[target].values
    for mname, make in ([("L1 logistic regression", lr), ("Random forest", rf)] if kind == "clf"
                        else [("Ridge regression", ridge), ("Random forest regressor", rfr)]):
        scores = []
        for r in range(C.OUTER_REPEATS):
            cv = (StratifiedKFold(5, shuffle=True, random_state=C.SEED + r) if kind == "clf"
                  else KFold(5, shuffle=True, random_state=C.SEED + r))
            pred = np.zeros(len(y))
            for tr, te in cv.split(X, y if kind == "clf" else None):
                mdl = make().fit(X.iloc[tr], y[tr])
                pred[te] = mdl.predict_proba(X.iloc[te])[:, 1] if kind == "clf" else mdl.predict(X.iloc[te])
            if kind == "clf":
                scores.append({"ROC_AUC": roc_auc_score(y, pred), "PR_AUC": average_precision_score(y, pred)})
            else:
                scores.append({"R2": r2_score(y, pred), "MAE": mean_absolute_error(y, pred)})
        s = pd.DataFrame(scores)
        row = {"scenario": name, "target": target, "n": len(y),
               "n_positive": int(y.sum()) if kind == "clf" else np.nan, "model": mname}
        for k in s.columns:
            row[k] = round(s[k].mean(), 3)
            row[k + "_sd"] = round(s[k].std(ddof=1), 3)
        if mname.startswith("Random forest"):
            full = make().fit(X, y)
            Xi = pd.DataFrame(full.named_steps["imp"].transform(X), columns=feats)
            sv = shap.TreeExplainer(full.named_steps["clf"]).shap_values(Xi)
            sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
            if sv.ndim == 3:
                sv = sv[:, :, 1]
            imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
            row["top5_shap_features"] = ", ".join(imp.index[:5])
        rows.append(row)
        L.log(f"  {name} | {mname}: " + ", ".join(f"{k}={row[k]}" for k in s.columns))

res = pd.DataFrame(rows)
save_table(res, "sensitivity_results", folder=C.EXP_DIR)
save_table(res, "T17_sensitivity_analyses")
L.log("Step 8 finished.")
