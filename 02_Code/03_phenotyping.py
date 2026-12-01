"""
03_phenotyping.py  (Thesis plan step 3: Behavioral phenotyping, RQ4)
--------------------------------------------------------------------
Input : 01_Data/processed/karim2022_analytic.csv
Output: 01_Data/processed/karim2022_with_profiles.csv
        04_Results/tables/T05_lpa_fit.csv              (k = 1..6, BIC, aBIC, entropy, BLRT)
        04_Results/tables/T06_profile_means.csv        (indicator means per profile)
        04_Results/tables/T07_profile_comparison.csv   (mental health, usage, demographics)
        04_Results/tables/T08_clustering_robustness.csv
        04_Results/tables/T08b_k3_sensitivity_profiles.csv
        04_Results/figures/F03_lpa_fit_indices.png
        04_Results/figures/F04_profile_plot.png
        04_Results/figures/F05_profile_distress.png
        04_Results/figures/F06_clustering_silhouette.png

Indicators: the six BFAS component means (3 items each), z-standardised.
Mental-health scores are NOT indicators; they are used afterwards to describe
and validate the profiles (avoids circularity).

Model selection rule (decided before looking at profile content):
  admissible k  = smallest profile >= 5% of the sample AND mean posterior
                  probability of every profile >= 0.80 AND BLRT (k vs k-1) p < .05
  chosen k      = admissible k with the lowest BIC
  Entropy is reported (target > 0.80) but not used as a hard filter, following
  Nylund-Gibson & Choi (2018). config.FORCE_K overrides the rule if needed.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
import matplotlib.pyplot as plt

import config as C
from lpa import LPA_EEI
from utils import (StepLogger, cramers_v, epsilon_squared_kw, fdr_bh, save_fig,
                   save_table, set_plot_style)

C.set_seeds()
set_plot_style()
L = StepLogger("03_phenotyping")
FORCE_K = getattr(C, "FORCE_K", None)

df = pd.read_csv(C.ANALYTIC_FILE)
ind = C.PROFILE_INDICATORS
ok = df[ind].notna().all(axis=1)
X = df.loc[ok, ind]
Z = ((X - X.mean()) / X.std(ddof=0)).values
n = len(Z)
L.log(f"Indicators: {ind}; complete cases n = {n}")

# ----------------------------------------------------------------------------
# 1. LPA for k = 1..6 + bootstrap likelihood ratio test
# ----------------------------------------------------------------------------
models, rows = {}, []
for k in C.K_RANGE:
    m = LPA_EEI(k, n_starts=30, random_state=C.SEED + k).fit(Z)
    models[k] = m
    rows.append(m.stats(Z))
fit = pd.DataFrame(rows)

rng = np.random.default_rng(C.SEED)
blrt_p = [np.nan]
for k in list(C.K_RANGE)[1:]:
    obs = 2 * (models[k].loglik_ - models[k - 1].loglik_)
    null = []
    for b in range(C.N_BLRT):
        Xb = models[k - 1].sample(n, rng)
        l0 = LPA_EEI(k - 1, n_starts=4, random_state=b).fit(Xb).loglik_
        l1 = LPA_EEI(k, n_starts=4, random_state=b).fit(Xb).loglik_
        null.append(2 * (l1 - l0))
    p = (1 + np.sum(np.array(null) >= obs)) / (C.N_BLRT + 1)
    blrt_p.append(p)
    L.log(f"  BLRT k={k} vs {k-1}: LR = {obs:.1f}, p = {p:.3f}")
fit["BLRT_p"] = blrt_p
fit["admissible"] = ((fit.smallest_class_share >= C.MIN_CLASS_SHARE) &
                     (fit.min_avg_posterior >= 0.80) &
                     (fit.BLRT_p < 0.05))
if FORCE_K:
    k_best = int(FORCE_K)
    reason = "forced in config.FORCE_K"
elif fit.admissible.any():
    k_best = int(fit.loc[fit.admissible].sort_values("BIC").iloc[0].k)
    reason = "lowest BIC among admissible solutions"
else:
    k_best = int(fit.loc[fit.k > 1].sort_values("BIC").iloc[0].k)
    reason = "no admissible solution - lowest BIC used"
fit["chosen"] = fit.k == k_best
save_table(fit.round(4), "T05_lpa_fit")
L.log("LPA fit:\n" + fit.round(3).to_string(index=False))
L.log(f"Chosen number of profiles: k = {k_best} ({reason})")

# ----------------------------------------------------------------------------
# 2. Final model, profile order and names
# ----------------------------------------------------------------------------
final = models[k_best]
post = final.predict_proba(Z)
raw_lab = post.argmax(1)
level = final.means_.mean(axis=1)
order = np.argsort(level)                       # profile 1 = lowest severity
remap = {old: new for new, old in enumerate(order)}
lab = np.array([remap[v] for v in raw_lab])
means_z = final.means_[order]
post = post[:, order]

short = [C.COMPONENT_SHORT[c.replace("bfas_", "").replace("_mean", "")] for c in ind]


def name_profile(zrow):
    z = dict(zip(short, zrow))
    lvl = np.mean(zrow)
    others_sa = np.mean([z[s] for s in short if s != "SA"])
    harm = np.mean([z["RELA"], z["CON"]])
    engage = np.mean([z["SA"], z["TOL"]])
    if lvl < -0.5:
        return "Low-risk casual users"
    if lvl > 1.0:
        return "Pervasive high-risk users"
    if z["SA"] - others_sa > 0.5:
        return "Preoccupied users (high salience, low conflict)"
    if harm - engage > 0.3:
        return "Compulsive-conflict users (relapse and conflict)"
    if z["MOOD"] - np.mean([z[s] for s in short if s != "MOOD"]) > 0.3:
        return "Mood-regulating users"
    return "Moderate users"


names = [name_profile(r) for r in means_z]
seen = {}
for i, nm in enumerate(names):          # guarantee unique names
    if names.count(nm) > 1:
        seen[nm] = seen.get(nm, 0) + 1
        names[i] = f"{nm} {chr(64 + seen[nm])}"
prof_names = {i + 1: nm for i, nm in enumerate(names)}
L.log(f"Profile names: {prof_names}")

newcols = pd.DataFrame(index=df.index)
newcols["profile_id"] = np.nan
newcols.loc[ok, "profile_id"] = lab + 1
newcols["profile_name"] = newcols["profile_id"].map(prof_names)
for j in range(k_best):
    newcols[f"post_prob_p{j+1}"] = np.nan
    newcols.loc[ok, f"post_prob_p{j+1}"] = post[:, j]
newcols["profile_max_post"] = newcols[[f"post_prob_p{j+1}" for j in range(k_best)]].max(axis=1)
df = pd.concat([df, newcols], axis=1)
df.to_csv(C.PROFILE_FILE, index=False)

# profile means (z and raw 1-5)
pm = []
for j in range(k_best):
    sel = lab == j
    row = {"profile_id": j + 1, "profile_name": prof_names[j + 1], "n": int(sel.sum()),
           "share_pct": round(100 * sel.mean(), 1),
           "avg_posterior": round(post[sel, j].mean(), 3)}
    for s, col, zc in zip(short, ind, range(len(ind))):
        row[f"{s}_z"] = round(means_z[j, zc], 2)
        row[f"{s}_raw_mean"] = round(X.values[sel, zc].mean(), 2)
    pm.append(row)
pm = pd.DataFrame(pm)
save_table(pm, "T06_profile_means")
L.log("Profile means:\n" + pm.to_string(index=False))

# ----------------------------------------------------------------------------
# 3. Robustness: k-means, Ward, bootstrap stability, k = 3 sensitivity
# ----------------------------------------------------------------------------
rob = []
for k in range(2, 7):
    km = KMeans(k, n_init=50, random_state=C.SEED).fit(Z)
    wd = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Z)
    rob.append({"k": k, "silhouette_kmeans": silhouette_score(Z, km.labels_),
                "silhouette_ward": silhouette_score(Z, wd.labels_),
                "ARI_LPA_vs_kmeans": adjusted_rand_score(models[k].predict(Z), km.labels_) if k in models else np.nan,
                "ARI_LPA_vs_ward": adjusted_rand_score(models[k].predict(Z), wd.labels_) if k in models else np.nan})
rob = pd.DataFrame(rob)

boot_ari = []
for b in range(C.N_BOOT_STABILITY):
    idx = rng.integers(0, n, n)
    mb = LPA_EEI(k_best, n_starts=8, random_state=b).fit(Z[idx])
    boot_ari.append(adjusted_rand_score(lab, mb.predict(Z)))
boot_ari = np.array(boot_ari)
rob["bootstrap_ARI_mean_chosen_k"] = np.nan
rob.loc[rob.k == k_best, "bootstrap_ARI_mean_chosen_k"] = boot_ari.mean()
rob["bootstrap_ARI_p5_chosen_k"] = np.nan
rob.loc[rob.k == k_best, "bootstrap_ARI_p5_chosen_k"] = np.percentile(boot_ari, 5)
save_table(rob.round(3), "T08_clustering_robustness")
L.log("Clustering robustness:\n" + rob.round(3).to_string(index=False))
L.log(f"Bootstrap stability (k={k_best}, {C.N_BOOT_STABILITY} resamples): mean ARI = {boot_ari.mean():.3f}, "
      f"5th percentile = {np.percentile(boot_ari, 5):.3f}")

# k = 3 sensitivity (the solution a strict entropy > .80 rule would select)
m3 = models[3]
o3 = np.argsort(m3.means_.mean(axis=1))
l3 = np.array([dict(zip(o3, range(3)))[v] for v in m3.predict(Z)])
k3 = pd.DataFrame(m3.means_[o3].round(2), columns=[f"{s}_z" for s in short])
k3.insert(0, "profile_k3", [1, 2, 3])
k3.insert(1, "n", [int((l3 == j).sum()) for j in range(3)])
k3["ARI_with_chosen_solution"] = round(adjusted_rand_score(lab, l3), 3)
save_table(k3, "T08b_k3_sensitivity_profiles")
xt = pd.crosstab(pd.Series(lab + 1, name="chosen_profile"), pd.Series(l3 + 1, name="k3_profile"))
save_table(xt, "T08c_crosstab_chosen_vs_k3", index=True)

# ----------------------------------------------------------------------------
# 4. Describe / validate profiles (variables NOT used to form them)
# ----------------------------------------------------------------------------
dp = df.loc[ok].copy()
cont_vars = ["phq9_total", "gad7_total", "pss_helplessness", "pss10_total", "psqi_global",
             "sleep_hours", "bedtime_hours_after_9pm", "daily_internet_hours", "n_social_accounts",
             "years_on_social_media", "log_fb_friends", "age", "cias_total", "bfas_total"]
bin_vars = ["label_polythetic", "label_monothetic", "sex_female", "peak_use_deep_night",
            "reason_overcome_loneliness", "tries_to_limit_use", "has_fake_id", "lives_in_hostel",
            "offline_sports_exercise", "impact_academic_negative"]
rows = []
for v in cont_vars:
    groups = [g[v].dropna().values for _, g in dp.groupby("profile_id")]
    h, p = stats.kruskal(*groups)
    row = {"variable": v, "type": "continuous: mean (SD)", "test": "Kruskal-Wallis", "statistic": h, "p": p,
           "effect_size": epsilon_squared_kw(h, sum(len(g) for g in groups)), "effect_measure": "epsilon^2"}
    for pid, g in dp.groupby("profile_id"):
        row[f"P{int(pid)}"] = f"{g[v].mean():.2f} ({g[v].std():.2f})"
    rows.append(row)
for v in bin_vars:
    tab = pd.crosstab(dp["profile_id"], dp[v])
    chi2, p, _, _ = stats.chi2_contingency(tab)
    row = {"variable": v, "type": "binary: % yes", "test": "Chi-square", "statistic": chi2, "p": p,
           "effect_size": cramers_v(tab), "effect_measure": "Cramer's V"}
    for pid, g in dp.groupby("profile_id"):
        row[f"P{int(pid)}"] = f"{100 * g[v].mean():.1f}%"
    rows.append(row)
comp = pd.DataFrame(rows)
comp["p_fdr"] = fdr_bh(comp.p)
comp = comp.round({"statistic": 2, "effect_size": 3})
comp["p"] = comp.p.map(lambda x: f"{x:.3g}")
comp["p_fdr"] = comp.p_fdr.map(lambda x: f"{x:.3g}")
save_table(comp, "T07_profile_comparison")
L.log("Profile comparison:\n" + comp.drop(columns=["type", "effect_measure"]).to_string(index=False))

# ----------------------------------------------------------------------------
# 5. Figures
# ----------------------------------------------------------------------------
# F03 fit indices
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(fit.k, fit.BIC, marker="o", lw=2, ms=6, color=C.PALETTE[0], label="BIC")
ax.plot(fit.k, fit.aBIC, marker="s", lw=2, ms=6, color=C.PALETTE[1], label="Sample-size adjusted BIC")
ax.axvline(k_best, color=C.TEXT2, lw=1, ls="--")
ax.text(k_best + 0.05, ax.get_ylim()[1], f" chosen k = {k_best}", va="top", color=C.TEXT)
ax.set_xlabel("Number of profiles (k)")
ax.set_ylabel("Information criterion (lower = better)")
ax.set_title("Latent profile analysis: model fit")
ax.legend()
save_fig(fig, "F03_lpa_fit_indices")

# F04 profile plot
comp_labels = ["Salience", "Tolerance", "Mood\nmodification", "Relapse", "Withdrawal", "Conflict"]
fig, ax = plt.subplots(figsize=(8.5, 4.4))
xs = np.arange(len(short))
for j in range(k_best):
    ax.plot(xs, means_z[j], marker="o", lw=2, ms=7, color=C.PALETTE[j],
            label=f"P{j+1}: {prof_names[j+1]} ({100 * (lab == j).mean():.0f}%)",
            markeredgecolor="white", markeredgewidth=1.5)
# end labels, nudged apart so they never overlap
ends = sorted([(means_z[j, -1], j) for j in range(k_best)])
ypos, last = {}, -np.inf
for val, j in ends:
    ypos[j] = max(val, last + 0.17)
    last = ypos[j]
for j in range(k_best):
    ax.text(xs[-1] + 0.12, ypos[j], f"P{j+1}", va="center", color=C.TEXT, fontweight="bold")
ax.axhline(0, color=C.TEXT2, lw=0.8)
ax.set_xticks(xs, comp_labels)
ax.set_xlim(-0.3, len(short) - 0.5)
ax.set_ylabel("Mean (z-score)")
ax.set_title(f"BFAS behavioural phenotypes (LPA, k = {k_best}, n = {n})")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=9)
save_fig(fig, "F04_profile_plot")

# F05 distress by profile (small multiples)
panels = [("phq9_total", "Depression (PHQ-9)"), ("gad7_total", "Anxiety (GAD-7)"),
          ("pss_helplessness", "Stress: helplessness (PSS)"), ("psqi_global", "Poor sleep (PSQI)")]
fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
for ax, (v, title) in zip(axes, panels):
    g = dp.groupby("profile_id")[v]
    mu, se = g.mean(), g.sem()
    ax.bar(mu.index, mu.values, color=[C.PALETTE[int(i) - 1] for i in mu.index], width=0.65,
           edgecolor="white", linewidth=2)
    ax.errorbar(mu.index, mu.values, yerr=1.96 * se.values, fmt="none", ecolor=C.TEXT, capsize=3, lw=1)
    ax.set_xticks(mu.index, [f"P{int(i)}" for i in mu.index])
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Mean score (95% CI)")
fig.suptitle("Mental health and sleep differ across phenotypes (not used to form them)", fontweight="bold", y=1.03)
save_fig(fig, "F05_profile_distress")

# F06 silhouette
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.plot(rob.k, rob.silhouette_kmeans, marker="o", lw=2, color=C.PALETTE[0], label="k-means")
ax.plot(rob.k, rob.silhouette_ward, marker="s", lw=2, color=C.PALETTE[1], label="Ward")
ax.set_xlabel("Number of clusters (k)")
ax.set_ylabel("Silhouette")
ax.set_title("Clustering robustness check")
ax.legend()
save_fig(fig, "F06_clustering_silhouette")

L.log("Step 3 finished.")
