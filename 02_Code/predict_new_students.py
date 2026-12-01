"""
predict_new_students.py
-----------------------
Uses the saved models in 07_Trained_Models/ on new data (no re-training).

    python 02_Code/predict_new_students.py                      # demo: first 10 students
    python 02_Code/predict_new_students.py my_students.csv      # your own file
    python 02_Code/predict_new_students.py my_students.csv --model "XGBoost"

Input CSV:
  * the 54 feature columns listed in 07_Trained_Models/model_card.json
    (same names and coding as 01_Data/processed/karim2022_with_profiles.csv;
    missing values are allowed and are median-imputed by the model), and
  * optionally the six BFAS component means (bfas_salience_mean, ...,
    bfas_conflict_mean) or the 18 items BFAS_1 ... BFAS_18 -> then the
    phenotype (P1-P5) is also assigned with the saved LPA model.

Output: 04_Results/predictions_new_students.csv with the predicted probability
of problematic use, a screening flag (threshold = training prevalence 0.294)
and, if possible, the phenotype and its posterior probability.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "07_Trained_Models"


def assign_phenotype(df, lpa):
    ind = lpa["indicators_in_order"]
    if not set(ind).issubset(df.columns) and {f"BFAS_{i}" for i in range(1, 19)}.issubset(df.columns):
        comps = ["salience", "tolerance", "mood_modification", "relapse", "withdrawal", "conflict"]
        for j, c in enumerate(comps):        # items 1-3 = salience, 4-6 = tolerance, ... (as in config.py)
            df[f"bfas_{c}_mean"] = df[[f"BFAS_{3 * j + i}" for i in (1, 2, 3)]].mean(axis=1)
    if not set(ind).issubset(df.columns):
        return None
    z = (df[ind].values - np.array(lpa["standardise_with"]["mean"])) / np.array(lpa["standardise_with"]["sd"])
    mu, var, w = np.array(lpa["means_z"]), np.array(lpa["shared_variances_z"]), np.array(lpa["weights"])
    ld = (np.log(w)[None] - 0.5 * (np.log(2 * np.pi * var).sum()
          + (((z[:, None, :] - mu[None]) ** 2) / var).sum(2)))
    post = np.exp(ld - logsumexp(ld, axis=1, keepdims=True))
    out = pd.DataFrame(index=df.index)
    ok = ~np.isnan(z).any(axis=1)
    out["phenotype_id"] = np.where(ok, post.argmax(1) + 1, np.nan)
    out["phenotype_name"] = out["phenotype_id"].map(lambda v: lpa["profile_names"].get(str(int(v)), "") if v == v else "")
    out["phenotype_posterior"] = np.where(ok, post.max(1).round(3), np.nan)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=None)
    ap.add_argument("--model", default=None, help="model name as in model_card.json (default: recommended)")
    a = ap.parse_args()

    card = json.load(open(MODEL_DIR / "model_card.json"))
    lpa = json.load(open(MODEL_DIR / "lpa_phenotype_model.json"))
    name = a.model or card["recommended_model"]
    model = joblib.load(MODEL_DIR / card["models"][name]["file"])
    feats = card["features_in_order"]
    thr = card["thresholds"]["screening (= training prevalence)"]

    if a.csv:
        df = pd.read_csv(a.csv)
    else:
        df = pd.read_csv(ROOT / "01_Data/processed/karim2022_with_profiles.csv").head(10)
        print("Demo on the first 10 students of the training data (not a test of the model).")
    missing = [f for f in feats if f not in df.columns]
    if missing:
        raise SystemExit(f"Missing feature columns: {missing}")

    res = pd.DataFrame(index=df.index)
    if "respondent_id" in df.columns:
        res["respondent_id"] = df["respondent_id"]
    res["model"] = name
    res["prob_problematic_use"] = model.predict_proba(df[feats].astype(float))[:, 1].round(3)
    res[f"screen_positive_thr_{thr}"] = (res["prob_problematic_use"] >= thr).astype(int)
    ph = assign_phenotype(df.copy(), lpa)
    if ph is not None:
        res = pd.concat([res, ph], axis=1)
    out = ROOT / "04_Results" / "predictions_new_students.csv"
    res.to_csv(out, index=False)
    print(res.to_string(index=False))
    print(f"\nSaved to {out}")
