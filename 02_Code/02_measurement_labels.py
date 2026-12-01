"""
02_measurement_labels.py  (Thesis plan step 2: Measurement and label)
---------------------------------------------------------------------
Input : 01_Data/processed/karim2022_clean.csv
Output: 01_Data/processed/karim2022_analytic.csv (clean data + labels)
        04_Results/tables/T02_reliability.csv
        04_Results/tables/T03_bfas_cfa_fit.csv, T03b_bfas_cfa_loadings.csv
        04_Results/tables/T04_prevalence.csv
        04_Results/tables/T04b_label_agreement_with_original.csv
        04_Results/figures/F01_prevalence_by_rule.png
        04_Results/figures/F02_bfas_component_endorsement.png

Label rules (Andreassen et al., 2012, applied to the six component items the
dataset itself uses: BFAS 1, 4, 9, 10, 13, 16; an item is 'endorsed' if >= 3,
'sometimes' or more):
  * label_polythetic   (PRIMARY)   : >= 4 of the 6 components endorsed
  * label_monothetic   (sensitivity): all 6 components endorsed
  * label_component_mean (sensitivity): >= 4 of 6 component means (3 items each) >= 3
  * bfas_total (continuous)          : used as a regression sensitivity in step 4
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import config as C
from utils import (StepLogger, cronbach_alpha, mcdonald_omega, save_fig,
                   save_table, set_plot_style, wilson_ci)
import matplotlib.pyplot as plt

C.set_seeds()
set_plot_style()
L = StepLogger("02_measurement_labels")
df = pd.read_csv(C.CLEAN_FILE)
n = len(df)

# ----------------------------------------------------------------------------
# 1. Reliability
# ----------------------------------------------------------------------------
pss_rev = df[C.PSS_ITEMS].copy()
for c in C.PSS_REVERSED:
    pss_rev[c] = 4 - pss_rev[c]
psqi_comp = [c for c in df.columns if c.startswith("psqi_c")]
scales = {"BFAS-18 (total)": df[C.BFAS_ITEMS],
          "BFAS-6 (component items)": df[[f"BFAS_{i}" for i in C.BFAS_SIX_ITEMS.values()]]}
for comp, items in C.BFAS_COMPONENTS.items():
    scales[f"BFAS {comp} (3 items)"] = df[[f"BFAS_{i}" for i in items]]
scales.update({"CIAS-26": df[C.CIAS_ITEMS], "PHQ-9": df[C.PHQ_ITEMS], "GAD-7": df[C.GAD_ITEMS],
               "PSS-10 (reverse-scored)": pss_rev,
               "PSS helplessness (6 negative items)": pss_rev[["PSS_1", "PSS_2", "PSS_3", "PSS_6", "PSS_9", "PSS_10"]],
               "PSS self-efficacy (4 positive items)": pss_rev[C.PSS_REVERSED],
               "PSQI (7 components)": df[psqi_comp]})
rel = []
for name, items in scales.items():
    rel.append({"scale": name, "n_items": items.shape[1], "n_complete": int(items.dropna().shape[0]),
                "cronbach_alpha": round(cronbach_alpha(items), 3),
                "mcdonald_omega": round(mcdonald_omega(items), 3)})
rel = pd.DataFrame(rel)
save_table(rel, "T02_reliability")
L.log("Reliability:\n" + rel.to_string(index=False))


# ----------------------------------------------------------------------------
# 2. Confirmatory factor analysis of the BFAS (maximum likelihood, own code)
#    Items are treated as continuous (ML). WLSMV in R/lavaan is the ordinal
#    alternative; see 06_Documentation/methodology.md.
# ----------------------------------------------------------------------------
def fit_cfa(X: np.ndarray, assignment: list[int], n_factors: int):
    """assignment[i] = factor index of item i. Factor variances fixed to 1."""
    N, p = X.shape
    S = np.cov(X, rowvar=False, ddof=1)
    logdetS = np.linalg.slogdet(S)[1]
    m = n_factors
    n_tri = m * (m + 1) // 2

    def unpack(theta):
        lam = theta[:p]
        psi = np.exp(theta[p:2 * p])
        Lt = np.zeros((m, m))
        Lt[np.tril_indices(m)] = theta[2 * p:2 * p + n_tri]
        Lt = Lt / np.linalg.norm(Lt, axis=1, keepdims=True)   # unit rows -> correlation matrix
        Phi = Lt @ Lt.T
        Lam = np.zeros((p, m))
        Lam[np.arange(p), assignment] = lam
        return Lam, Phi, psi

    def sigma(theta):
        Lam, Phi, psi = unpack(theta)
        return Lam @ Phi @ Lam.T + np.diag(psi)

    def f_ml(theta):
        Sig = sigma(theta)
        sign, logdet = np.linalg.slogdet(Sig)
        if sign <= 0:
            return 1e10
        return logdet + np.trace(S @ np.linalg.inv(Sig)) - logdetS - p

    sd = np.sqrt(np.diag(S))
    L0 = np.eye(m) + 0.5 * np.tril(np.ones((m, m)), -1)
    theta0 = np.concatenate([0.7 * sd, np.log(0.5 * sd ** 2), L0[np.tril_indices(m)]])
    res = minimize(f_ml, theta0, method="L-BFGS-B", options={"maxiter": 20000, "maxfun": 200000})
    Fmin = res.fun
    q = 2 * p + m * (m - 1) // 2
    dof = p * (p + 1) // 2 - q
    chi2 = (N - 1) * Fmin
    chi2_0 = (N - 1) * (np.sum(np.log(np.diag(S))) - logdetS)
    df0 = p * (p - 1) // 2
    cfi = 1 - max(chi2 - dof, 0) / max(chi2_0 - df0, chi2 - dof, 1e-12)
    tli = ((chi2_0 / df0) - (chi2 / dof)) / ((chi2_0 / df0) - 1)
    rmsea = np.sqrt(max(chi2 - dof, 0) / (dof * (N - 1)))
    Sig = sigma(res.x)
    d = np.sqrt(np.diag(S))
    resid = (S - Sig) / np.outer(d, d)
    srmr = np.sqrt(np.mean(resid[np.tril_indices(p)] ** 2))
    Lam, Phi, psi = unpack(res.x)
    std_load = Lam[np.arange(p), assignment] / np.sqrt(np.diag(Sig))
    from scipy.stats import chi2 as chi2dist
    return {"chi2": chi2, "df": dof, "p": float(chi2dist.sf(chi2, dof)), "CFI": cfi, "TLI": tli,
            "RMSEA": rmsea, "SRMR": srmr, "converged": bool(res.success),
            "aic_like": chi2 + 2 * q}, std_load, Phi


Xb = df[C.BFAS_ITEMS].dropna()
assign6 = [k for k, items in enumerate(C.BFAS_COMPONENTS.values()) for _ in items]
fit6, load6, phi6 = fit_cfa(Xb.values, assign6, 6)
fit1, load1, _ = fit_cfa(Xb.values, [0] * 18, 1)
cfa = pd.DataFrame([{"model": "6 correlated factors (BFAS components)", **fit6},
                    {"model": "1 factor (unidimensional)", **fit1}])
cfa.insert(1, "n", len(Xb))
cfa = cfa.round(3)
save_table(cfa, "T03_bfas_cfa_fit")
loads = pd.DataFrame({"item": C.BFAS_ITEMS,
                      "factor": [list(C.BFAS_COMPONENTS)[k] for k in assign6],
                      "std_loading_6factor": np.round(load6, 3),
                      "std_loading_1factor": np.round(load1, 3)})
save_table(loads, "T03b_bfas_cfa_loadings")
phi = pd.DataFrame(np.round(phi6, 3), index=list(C.BFAS_COMPONENTS), columns=list(C.BFAS_COMPONENTS))
save_table(phi, "T03c_bfas_factor_correlations", index=True)
L.log("BFAS CFA fit:\n" + cfa.to_string(index=False))

# ----------------------------------------------------------------------------
# 3. Labels
# ----------------------------------------------------------------------------
df = df.copy()
six = df[[f"bfas6_{s}" for s in C.BFAS_SIX_ITEMS]]
endorsed = (six >= 3).astype(float).where(six.notna())
df = pd.concat([df, endorsed.rename(columns=lambda c: c.replace("bfas6_", "endorse_"))], axis=1)
n_end = endorsed.sum(axis=1, min_count=6)
df["n_components_endorsed"] = n_end
df["label_polythetic"] = (n_end >= 4).astype(float).where(n_end.notna())
df["label_monothetic"] = (n_end == 6).astype(float).where(n_end.notna())
comp_means = df[C.PROFILE_INDICATORS]
df["label_component_mean"] = ((comp_means >= 3).sum(axis=1) >= 4).astype(float).where(comp_means.notna().all(axis=1))

# agreement with the labels shipped in the original dataset
raw = pd.read_csv(C.KARIM_CODED)
agr = []
for mine in ["label_polythetic", "label_monothetic", "label_component_mean"]:
    for theirs in ["FA_4_CFA", "Facebook_4addiction", "Facebook_6_addiction", "Bergen_avg_addiction_4"]:
        both = df[mine].notna() & raw[theirs].notna()
        agr.append({"recomputed_label": mine, "original_column": theirs,
                    "n_recomputed_pos": int(df[mine].sum()), "n_original_pos": int(raw[theirs].sum()),
                    "agreement": round(float((df.loc[both, mine] == raw.loc[both, theirs]).mean()), 3)})
agr = pd.DataFrame(agr)
save_table(agr, "T04b_label_agreement_with_original")
L.log("Agreement of recomputed labels with original label columns:\n" + agr.to_string(index=False))

# ----------------------------------------------------------------------------
# 4. Prevalence
# ----------------------------------------------------------------------------
rule_text = {"label_polythetic": "Polythetic: >=3 on >=4 of 6 component items (PRIMARY)",
             "label_monothetic": "Monothetic: >=3 on all 6 component items",
             "label_component_mean": "Component-mean: >=4 of 6 component means >=3 (18 items)"}
prev = []
for lab, txt in rule_text.items():
    k, m = int(df[lab].sum()), int(df[lab].notna().sum())
    lo, hi = wilson_ci(k, m)
    prev.append({"label": lab, "rule": txt, "n_positive": k, "n": m,
                 "prevalence_pct": round(100 * k / m, 1),
                 "ci95_low": round(100 * lo, 1), "ci95_high": round(100 * hi, 1)})
prev = pd.DataFrame(prev)
save_table(prev, "T04_prevalence")
L.log("Prevalence:\n" + prev.to_string(index=False))

# by sex
sx = df.groupby("sex_female")[list(rule_text)].mean().mul(100).round(1)
sx.index = sx.index.map({0.0: "male", 1.0: "female"})
save_table(sx.reset_index(), "T04c_prevalence_by_sex")

# Figure 1: prevalence by rule ---------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 3.2))
names = ["Polythetic\n(primary)", "Component-mean", "Monothetic"]
order = ["label_polythetic", "label_component_mean", "label_monothetic"]
p = prev.set_index("label").loc[order]
y = np.arange(len(order))[::-1]
ax.barh(y, p.prevalence_pct, color=C.PALETTE[0], height=0.55)
ax.errorbar(p.prevalence_pct, y, xerr=[p.prevalence_pct - p.ci95_low, p.ci95_high - p.prevalence_pct],
            fmt="none", ecolor=C.TEXT, capsize=3, lw=1)
for yi, (_, r) in zip(y, p.iterrows()):
    ax.text(r.ci95_high + 0.8, yi, f"{r.prevalence_pct:.1f}%  (n = {r.n_positive})", va="center", color=C.TEXT)
ax.set_yticks(y, names)
ax.set_xlabel("Prevalence of problematic Facebook use (%), 95% Wilson CI")
ax.set_xlim(0, max(p.ci95_high) + 14)
ax.set_title("Prevalence depends on the cut-off rule (N = 720)")
ax.grid(axis="y", visible=False)
save_fig(fig, "F01_prevalence_by_rule")

# Figure 2: component endorsement --------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 3.2))
e = endorsed.mean().mul(100)
e.index = [s for s in C.BFAS_SIX_ITEMS]
full = {"SA": "Salience", "TOL": "Tolerance", "MOOD": "Mood modification",
        "RELA": "Relapse", "WIT": "Withdrawal", "CON": "Conflict"}
e = e.sort_values()
ax.barh([full[i] for i in e.index], e.values, color=C.PALETTE[0], height=0.55)
for i, val in enumerate(e.values):
    ax.text(val + 0.8, i, f"{val:.1f}%", va="center", color=C.TEXT)
ax.set_xlabel("Students endorsing component (item >= 3 'sometimes'), %")
ax.set_xlim(0, 100)
ax.set_title("BFAS component endorsement")
ax.grid(axis="y", visible=False)
save_fig(fig, "F02_bfas_component_endorsement")

df.to_csv(C.ANALYTIC_FILE, index=False)
L.log(f"Saved analytic file with labels: {C.ANALYTIC_FILE.name}")
L.log("Step 2 finished.")
