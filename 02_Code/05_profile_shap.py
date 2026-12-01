"""
05_profile_shap.py  (Thesis plan step 4, last part: joining ML and phenotypes)
------------------------------------------------------------------------------
Input : 01_Data/processed/karim2022_with_profiles.csv
        01_Data/processed/oof_shap_values.csv   (out-of-fold SHAP from step 4)
Output: 04_Results/tables/T14_profile_shap_means.csv
        04_Results/tables/T15_profile_top_drivers.csv
        04_Results/figures/F12_profile_shap_heatmap.png

Question: which predictors push risk up in which phenotype?
Each student's SHAP values come from a model that did not see that student
(out-of-fold), so profile-level averages are not inflated by over-fitting.
"""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import config as C
from utils import StepLogger, fdr_bh, save_fig, save_table, set_plot_style

C.set_seeds()
set_plot_style()
L = StepLogger("05_profile_shap")

prof = pd.read_csv(C.PROFILE_FILE)
sh = pd.read_csv(C.OOF_SHAP_FILE)
model_name = sh.shap_model.iloc[0]
FEATS = [c for c in sh.columns if c not in ("respondent_id", "shap_model")]
d = sh.merge(prof[["respondent_id", "profile_id", "profile_name"] + FEATS],
             on="respondent_id", suffixes=("", "_value"))
d = d[d.profile_id.notna()]
pids = sorted(d.profile_id.unique().astype(int))
names = d.groupby("profile_id").profile_name.first().to_dict()
L.log(f"OOF SHAP from {model_name}; n = {len(d)}; profiles = {pids}")

rows = []
for f in FEATS:
    groups = [d.loc[d.profile_id == p, f].values for p in pids]
    h, p = stats.kruskal(*groups)
    row = {"feature": f, "feature_type": C.FEATURE_TYPE[f], "overall_mean_abs_shap": d[f].abs().mean(),
           "KW_H": h, "p": p}
    for pid, g in zip(pids, groups):
        row[f"P{pid}_mean_shap"] = g.mean()
        row[f"P{pid}_mean_value"] = d.loc[d.profile_id == pid, f + "_value"].mean()
    rows.append(row)
tab = pd.DataFrame(rows)
tab["p_fdr"] = fdr_bh(tab.p)
tab = tab.sort_values("overall_mean_abs_shap", ascending=False)
save_table(tab.round(5), "T14_profile_shap_means")

# Key MODIFIABLE drivers per profile ----------------------------------------------
# For each profile, modifiable features are ranked by their mean |SHAP| inside
# the profile (how much they move that profile's predictions). A feature is kept
# as a 'driver' if, in this profile, it either raises predicted risk on average
# (mean SHAP > 0) or its level is shifted in the risk direction by > 0.2 SD.
def _dir(f):
    rho = stats.spearmanr(d[f + "_value"], d[f], nan_policy="omit")[0]
    return 0.0 if (np.isnan(rho) or abs(rho) < 0.1) else float(np.sign(rho))   # weak -> no direction


risk_dir = {f: _dir(f) for f in FEATS}
sd_all = {f: d[f + "_value"].std() for f in FEATS}
mu_all = {f: d[f + "_value"].mean() for f in FEATS}
top_rows = []
for pid in pids:
    g = d[d.profile_id == pid]
    cand = []
    for f in FEATS:
        if not C.FEATURE_TYPE[f].startswith("modifiable"):
            continue
        sdiff = (g[f + "_value"].mean() - mu_all[f]) / sd_all[f] if sd_all[f] > 0 else 0.0
        cand.append({"profile_id": pid, "profile_name": names[pid], "feature": f,
                     "feature_type": C.FEATURE_TYPE[f],
                     "mean_abs_shap_in_profile": g[f].abs().mean(),
                     "mean_shap_in_profile": g[f].mean(),
                     "profile_mean_value": g[f + "_value"].mean(), "sample_mean_value": mu_all[f],
                     "std_diff_vs_sample": sdiff,
                     "risk_direction": {1.0: "higher = more risk", -1.0: "higher = less risk", 0.0: "unclear"}[risk_dir[f]],
                     "elevated_in_risk_direction": bool(sdiff * risk_dir[f] > 0.2),
                     "raises_risk_on_average": bool(g[f].mean() > 0)})
    cand = pd.DataFrame(cand).sort_values("mean_abs_shap_in_profile", ascending=False)
    keep = cand[cand.elevated_in_risk_direction | cand.raises_risk_on_average].head(5).copy()
    if keep.empty:
        keep = pd.DataFrame([{"profile_id": pid, "profile_name": names[pid],
                              "feature": "(none: no modifiable driver elevated in this profile)"}])
    keep.insert(2, "rank", np.arange(1, len(keep) + 1))
    top_rows.append(keep)
top = pd.concat(top_rows, ignore_index=True)
save_table(top.round(4), "T15_profile_top_drivers")
L.log("Key modifiable drivers per profile:\n" +
      top[["profile_id", "rank", "feature", "mean_abs_shap_in_profile", "mean_shap_in_profile",
           "std_diff_vs_sample"]].round(3).to_string(index=False))

# Heatmap (diverging: blue = lowers risk, red = raises risk, grey = 0) ---------
show = tab.head(15)
M = show[[f"P{p}_mean_shap" for p in pids]].values
cmap = LinearSegmentedColormap.from_list("div", ["#1b64be", "#84b9f3", "#efefef", "#f29a9a", "#c42f30"])
lim = np.nanmax(np.abs(M))
fig, ax = plt.subplots(figsize=(1.6 * len(pids) + 4, 7))
im = ax.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
ax.set_yticks(range(len(show)), show.feature)
ax.set_xticks(range(len(pids)), [f"P{p}\n{names[p].split(' (')[0]}" for p in pids], fontsize=8.5)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=7.5,
                color="white" if abs(M[i, j]) > 0.6 * lim else C.TEXT)
ax.grid(False)
cb = fig.colorbar(im, ax=ax, shrink=0.6)
cb.set_label("Mean out-of-fold SHAP value\n(+ raises, - lowers predicted risk)")
ax.set_title(f"Profile-level SHAP: what drives risk in each phenotype ({model_name})")
save_fig(fig, "F12_profile_shap_heatmap")
L.log("Step 5 finished.")
