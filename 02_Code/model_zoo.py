"""
model_zoo.py
------------
The four classifiers and their hyper-parameter grids. Shared by
04_explainable_ml.py (nested CV) and 10_save_trained_models.py (final models),
so both always use exactly the same model definitions.
"""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

import config as C


def make_models(pos_weight: float):
    imp = ("imp", SimpleImputer(strategy="median"))
    return {
        "L1 logistic regression": (
            Pipeline([imp, ("sc", StandardScaler()),
                      ("clf", LogisticRegression(l1_ratio=1.0, solver="saga", class_weight="balanced",
                                                 max_iter=20000, tol=1e-4, random_state=C.SEED))]),
            {"clf__C": [0.01, 0.03, 0.1, 0.3, 1.0]}),
        "Random forest": (
            Pipeline([imp, ("clf", RandomForestClassifier(n_estimators=300, max_features="sqrt",
                                                          class_weight="balanced_subsample",
                                                          random_state=C.SEED, n_jobs=1))]),
            {"clf__max_depth": [None, 6], "clf__min_samples_leaf": [1, 5]}),
        "XGBoost": (
            Pipeline([imp, ("clf", XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                                 scale_pos_weight=pos_weight, eval_metric="logloss",
                                                 tree_method="hist", random_state=C.SEED, n_jobs=1))]),
            {"clf__max_depth": [2, 3], "clf__n_estimators": [100, 300], "clf__min_child_weight": [1, 5]}),
        "SVM (RBF)": (
            Pipeline([imp, ("sc", StandardScaler()),
                      ("clf", CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced",
                                                         random_state=C.SEED),
                                                     method="sigmoid", cv=3, ensemble=False))]),
            {"clf__estimator__C": [0.3, 1.0, 3.0], "clf__estimator__gamma": ["scale", 0.01]}),
    }
