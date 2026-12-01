"""
06_external_check.py  (Thesis plan step 5: External consistency check, O6)
--------------------------------------------------------------------------
Input : 01_Data/processed/karim2022_clean.csv
        01_Data/raw/mosharrafa/mosharrafa_raw_responses.xlsx (+ coded file for a check)
Output: 04_Results/tables/T18_external_harmonisation.csv
        04_Results/tables/T19_external_regression.csv
        04_Results/figures/F13_external_consistency.png

Mosharrafa dataset: 380 Bangladeshi university students, PHQ-9, Rosenberg
self-esteem, 'BSMAS' and demographics. It has NO usage-behaviour variables, so
the ML model cannot be transferred. We only check whether the association
between depression (PHQ-9) and addictive social media use has the same
direction and similar size in both samples.

Important data issue (from the questionnaire PDF): the column 'BSMAS1' is the
PHQ-9 'functional difficulty' question, not a BSMAS item, and the BSMAS
'conflict' item is missing. BSMAS2-6 are the remaining five components
(salience, tolerance, mood modification, relapse, withdrawal).

Harmonisation: a 5-item addiction score built from the matching BFAS items in
Karim 2022 (one per component, same 1-5 response scale):
  salience  BFAS_1  <-> BSMAS2 | tolerance  BFAS_5  <-> BSMAS3
  mood      BFAS_7  <-> BSMAS4 | relapse    BFAS_11 <-> BSMAS5
  withdrawal BFAS_13 <-> BSMAS6
Outcome scales still differ (Facebook vs all social media), so this is a
consistency check, not an external validation.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import matplotlib.pyplot as plt

import config as C
from utils import StepLogger, cronbach_alpha, save_fig, save_table, set_plot_style

C.set_seeds()
set_plot_style()
L = StepLogger("06_external_check")

if not C.MOSH_RAW.exists():
    L.log("Mosharrafa data not found - external check skipped (documented in 05_Notes).")
    raise SystemExit(0)

# ---------------------------------------------------------------- Mosharrafa
raw = pd.read_excel(C.MOSH_RAW)
raw.columns = [c.strip() for c in raw.columns]
txt = raw.apply(lambda s: s if pd.api.types.is_numeric_dtype(s) else s.astype(str).str.strip().str.lower())
freq5 = {"very rarely": 1, "rarely": 2, "sometimes": 3, "often": 4, "very often": 5}
phq4 = {"not at all": 0, "several days": 1, "half day": 2, "every day": 3}
m = pd.DataFrame()
m["female"] = txt["Gender"].map({"male": 0, "female": 1})
m["age_21_plus"] = txt["Age"].map(lambda v: 0 if "below" in v else 1)
m["urban"] = txt["Residence"].map({"urban": 1, "rural": 0})
for i in range(1, 10):
    m[f"PHQ_{i}"] = txt[f"PHQ{i}"].map(phq4)
for i in range(2, 7):
    m[f"SMA_{i - 1}"] = txt[f"BSMAS{i}"].map(freq5)
unmapped = int(m.isna().sum().sum())

# cross-check our text mapping against the researcher's coded file
coded = pd.read_excel(C.MOSH_CODED)
agree_phq = float((coded[[f"PHQ{i}" for i in range(1, 10)]].values ==
                   m[[f"PHQ_{i}" for i in range(1, 10)]].values).mean())
agree_sma = float((coded[[f"BSMAS{i}" for i in range(2, 7)]].values ==
                   m[[f"SMA_{i}" for i in range(1, 6)]].values).mean())
L.log(f"Mosharrafa: n = {len(m)}, unmapped cells = {unmapped}, agreement with coded file: "
      f"PHQ {agree_phq:.3f}, BSMAS {agree_sma:.3f}")
m["phq9_total"] = m[[f"PHQ_{i}" for i in range(1, 10)]].sum(axis=1)
m["addiction5"] = m[[f"SMA_{i}" for i in range(1, 6)]].sum(axis=1)
m["dataset"] = "Mosharrafa (all social media, BSMAS)"

# ---------------------------------------------------------------- Karim
k = pd.read_csv(C.CLEAN_FILE)
kk = pd.DataFrame()
kk["female"] = k["sex_female"]
kk["age_21_plus"] = (k["age"] >= 21).astype(float).where(k["age"].notna())
kk["urban"] = k["residence_urban"]
for j, item in enumerate([1, 5, 7, 11, 13], start=1):
    kk[f"SMA_{j}"] = k[f"BFAS_{item}"]
kk["phq9_total"] = k["phq9_total"]
kk["addiction5"] = kk[[f"SMA_{j}" for j in range(1, 6)]].sum(axis=1, min_count=5)
kk["dataset"] = "Karim 2022 (Facebook, BFAS)"

# ---------------------------------------------------------------- comparison
harm = []
for name, g in [("Karim 2022", kk), ("Mosharrafa", m)]:
    harm.append({"dataset": name, "n": len(g), "female_pct": round(100 * g.female.mean(), 1),
                 "age_21_plus_pct": round(100 * g.age_21_plus.mean(), 1),
                 "urban_pct": round(100 * g.urban.mean(), 1),
                 "phq9_mean": round(g.phq9_total.mean(), 2),
                 "phq9_ge10_pct": round(100 * (g.phq9_total >= 10).mean(), 1),
                 "addiction5_mean": round(g.addiction5.mean(), 2),
                 "addiction5_alpha": round(cronbach_alpha(g[[f"SMA_{j}" for j in range(1, 6)]]), 3),
                 "phq9_alpha": round(cronbach_alpha(
                     (k[C.PHQ_ITEMS] if name == "Karim 2022" else m[[f"PHQ_{i}" for i in range(1, 10)]])), 3),
                 "spearman_phq9_addiction": round(stats.spearmanr(g.phq9_total, g.addiction5,
                                                                  nan_policy="omit")[0], 3)})
harm = pd.DataFrame(harm)
save_table(harm, "T18_external_harmonisation")
L.log("Harmonised samples:\n" + harm.to_string(index=False))

reg_rows = []
preds = ["phq9_total", "female", "age_21_plus", "urban"]
for name, g in [("Karim 2022", kk), ("Mosharrafa", m)]:
    g = g.dropna(subset=preds + ["addiction5"])
    Z = g[preds + ["addiction5"]].copy()
    for c in ["phq9_total", "addiction5"]:
        Z[c] = (Z[c] - Z[c].mean()) / Z[c].std()
    fit = sm.OLS(Z["addiction5"], sm.add_constant(Z[preds])).fit(cov_type="HC3")
    ci = fit.conf_int()
    for pnm in preds:
        reg_rows.append({"dataset": name, "n": int(fit.nobs), "predictor": pnm,
                         "beta": fit.params[pnm], "ci_low": ci.loc[pnm, 0], "ci_high": ci.loc[pnm, 1],
                         "p": fit.pvalues[pnm], "R2": fit.rsquared})
reg = pd.DataFrame(reg_rows)
save_table(reg.round(4), "T19_external_regression")
L.log("OLS (z-scored outcome; PHQ-9 z-scored; HC3 SE):\n" + reg.round(3).to_string(index=False))

b = reg[reg.predictor == "phq9_total"].set_index("dataset")
same_dir = np.sign(b.loc["Karim 2022", "beta"]) == np.sign(b.loc["Mosharrafa", "beta"])
L.log(f"PHQ-9 -> addiction: beta Karim = {b.loc['Karim 2022', 'beta']:.3f}, "
      f"Mosharrafa = {b.loc['Mosharrafa', 'beta']:.3f}; same direction: {bool(same_dir)}")

# figure: coefficient comparison
fig, ax = plt.subplots(figsize=(7, 3.6))
labels = {"phq9_total": "Depression (PHQ-9, per SD)", "female": "Female", "age_21_plus": "Age 21+",
          "urban": "Urban residence"}
for i, (name, off) in enumerate([("Karim 2022", -0.12), ("Mosharrafa", 0.12)]):
    r = reg[reg.dataset == name].set_index("predictor").loc[preds]
    yy = np.arange(len(preds))[::-1] + off
    ax.errorbar(r.beta, yy, xerr=[r.beta - r.ci_low, r.ci_high - r.beta], fmt="o", ms=7,
                color=C.PALETTE[i], ecolor=C.PALETTE[i], capsize=3, lw=1.5, label=name,
                markeredgecolor="white")
ax.axvline(0, color=C.TEXT2, lw=0.8)
ax.set_yticks(np.arange(len(preds))[::-1], [labels[p] for p in preds])
ax.set_xlabel("Standardised association with 5-item addiction score (95% CI)")
ax.set_title("External consistency check: same direction in both samples?")
ax.legend(loc="lower right")
ax.grid(axis="y", visible=False)
save_fig(fig, "F13_external_consistency")
L.log("Step 6 finished.")
