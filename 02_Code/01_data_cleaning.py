"""
01_data_cleaning.py  (Thesis plan step 1: Data cleaning)
--------------------------------------------------------
Input : 01_Data/raw/karim2022/karim2022_facebook_addiction_coded.csv (720 x 202)
Output: 01_Data/processed/karim2022_clean.csv
        04_Results/tables/T00_cleaning_log.csv
        04_Results/tables/T00_yes_no_coding_evidence.csv
        04_Results/tables/T00_score_recomputation_check.csv
        04_Results/tables/T01_descriptives.csv   (Table 1)

What it does
1. 999 codes -> missing (NaN), everywhere.
2. Likert items outside their valid range -> NaN (e.g. BFAS_2 = 12, CIAS_5 = 43).
3. Impossible values -> NaN (daily internet use > 24 h, > 20 accounts,
   > 50 posts/day, unlabelled codes in yes/no columns, ...).
4. Checks the direction of yes/no coding with skip-logic evidence.
5. Re-computes every scale score from the items (BFAS, CIAS, PHQ-9, GAD-7,
   PSS-10 with reverse-scored items, PSQI) and compares with the dataset's own.
6. Builds the analysis variables (feature names are readable English).
Every change is written to the cleaning log.
"""
import numpy as np
import pandas as pd

import config as C
from utils import StepLogger, save_table, score_scale

C.set_seeds()
L = StepLogger("01_data_cleaning")
log_rows = []


def log_change(variable, rule, n, reason):
    log_rows.append({"variable": variable, "rule": rule, "n_values_changed": int(n), "reason": reason})


raw = pd.read_csv(C.KARIM_CODED)
df = raw.copy()
L.log(f"Loaded raw coded data: {df.shape[0]} rows x {df.shape[1]} columns")

# ----------------------------------------------------------------------------
# 1. 999 -> NaN (numeric columns)
# ----------------------------------------------------------------------------
num_cols = df.select_dtypes(include="number").columns
for col in num_cols:
    m = df[col] == 999
    if m.sum():
        df.loc[m, col] = np.nan
        log_change(col, "999 -> NaN", m.sum(), "999 = missing / not applicable code")

# Q10e is a free-text 'other' field (contains 'Shouting'); not used
df = df.drop(columns=["Q10e"])
log_change("Q10e", "dropped", 0, "free-text field, not analysable")

# ----------------------------------------------------------------------------
# 2. Out-of-range Likert items -> NaN
# ----------------------------------------------------------------------------
for col, (lo, hi) in C.VALID_RANGE.items():
    m = df[col].notna() & ~df[col].between(lo, hi)
    if m.sum():
        bad = sorted(df.loc[m, col].unique().tolist())
        df.loc[m, col] = np.nan
        log_change(col, f"outside {lo}-{hi} -> NaN", m.sum(), f"invalid response code(s) {bad}")

# PSQI Q7-Q9: stored on a 1-4 scale, not the 0-3 scale in the codebook.
# Evidence: with 0-3 coding only 33/720 (4.6%) students would 'never' have taken
# sleep medication in the past month, which is implausible; with 1-4 coding the
# 'never' share is 395/720 (55%). Q5a-Q5j and Q6 look correctly coded (0-3).
# Decision: Q7-Q9 -> value - 1; stray 0 codes -> NaN. (config.PSQI_Q7_Q9_SHIFTED)
if C.PSQI_Q7_Q9_SHIFTED:
    for col in ["Q7", "Q8", "Q9"]:
        r = raw[col].where(raw[col] != 999)
        m0 = r == 0
        df[col] = (r - 1).where(r.between(1, 4))
        log_change(col, "1-4 coding -> 0-3 (value - 1); 0 -> NaN", int(r.notna().sum()),
                   f"scale stored as 1-4 (see comment); {int(m0.sum())} stray 0 codes set to NaN")

# ----------------------------------------------------------------------------
# 3. Yes/No columns: check coding direction, then drop stray codes
# ----------------------------------------------------------------------------
YES_NO = ["Personal_Income", "Device_Mobile", "Device_Pad_Tablet", "Device_Laptop",
          "Device_Computer", "Source_int_Hotspot", "Source_int_Bought_Wi_Fi",
          "Source_int_Ins_Wi_Fi", "Source_int_Mobile_data", "Purpose_Study",
          "Purpose_Watch_sport", "Purpose_Watch_news", "Purpose_Entertain",
          "Purpose_Social_Connect", "Purpose_Prof_reason", "Reason_No_spe_reason",
          "Reason_Update_news", "Reason_Social_com", "Reason_Shop",
          "Reason_Follow_celebrity", "Reason_Spe_page", "Reason_get_Infor",
          "Reason_Over_loneliness", "fake_ID", "measure_avoid_overuse_FB",
          "Sports_Exercise", "Play_Music", "Take_Pic", "Hobbies", "Travel_adventuring"]

# Evidence: the codebook says '0 = Yes, 1 = No' for most of these columns, but
# skip-logic shows the stored data use 1 = Yes:
#   * fake_ID = 0  -> Num_fake_ID is '999 (not applicable)' in 592/618 rows
#   * Personal_Income = 0 -> Amount_earn is '999 (no income)' in 533/543 rows
#   * Device_Mobile = 1 for 681/720 (almost everyone uses a mobile)
ev = []
ev.append({"check": "fake_ID vs Num_fake_ID",
           "code0_share_not_applicable": float((raw.loc[raw.fake_ID == 0, "Num_fake_ID"] == 999).mean()),
           "code1_share_not_applicable": float((raw.loc[raw.fake_ID == 1, "Num_fake_ID"] == 999).mean())})
ev.append({"check": "Personal_Income vs Amount_earn",
           "code0_share_not_applicable": float((raw.loc[raw.Personal_Income == 0, "Amount_earn"] == 999).mean()),
           "code1_share_not_applicable": float((raw.loc[raw.Personal_Income == 1, "Amount_earn"] == 999).mean())})
ev.append({"check": "Device_Mobile share coded 1 (=Yes if 1=Yes)",
           "code0_share_not_applicable": np.nan,
           "code1_share_not_applicable": float((raw.Device_Mobile == 1).mean())})
ev = pd.DataFrame(ev)
ev["conclusion"] = "stored coding is 1 = Yes, 0 = No (codebook label '0=Yes;1=No' is reversed); values kept, NOT flipped"
save_table(ev, "T00_yes_no_coding_evidence")
L.log("Yes/No coding evidence:\n" + ev.to_string(index=False))

for col in YES_NO:
    m = df[col].notna() & ~df[col].isin([0, 1])
    if m.sum():
        bad = sorted(df.loc[m, col].unique().tolist())
        df.loc[m, col] = np.nan
        log_change(col, "not in {0,1} -> NaN", m.sum(), f"unlabelled code(s) {bad}")
log_change("all yes/no columns", "kept as stored (1 = Yes)", 0,
           "skip-logic evidence in T00_yes_no_coding_evidence.csv")

m = df["Inter_net_type"].notna() & ~df["Inter_net_type"].isin([0, 1])
log_change("Inter_net_type", "not in {0,1} -> NaN", m.sum(), "unlabelled codes (2, 3, 7.9)")
df.loc[m, "Inter_net_type"] = np.nan

# ----------------------------------------------------------------------------
# 4. Impossible / implausible numeric values
# ----------------------------------------------------------------------------
rules = [
    ("Daily_Internet_use", lambda s: s > 24, "> 24 hours per day is impossible"),
    ("Num_account", lambda s: s > 20, "> 20 social media accounts implausible (value 50)"),
    ("Time_post_Day", lambda s: s > 50, "> 50 posts per day implausible (100, 200)"),
    ("Place_living", lambda s: s == 88, "'Others' (n=1) - too rare to model"),
    ("Religion", lambda s: s == 88, "'Others' (n=1)"),
]
for col, f, why in rules:
    m = f(df[col]) & df[col].notna()
    df.loc[m, col] = np.nan
    log_change(col, "implausible -> NaN", m.sum(), why)

# ----------------------------------------------------------------------------
# 5. Scale scores recomputed from items
# ----------------------------------------------------------------------------
out = pd.DataFrame(index=df.index)

# BFAS ----------------------------------------------------------------------
out["bfas_total"] = score_scale(df, C.BFAS_ITEMS)
for comp, items in C.BFAS_COMPONENTS.items():
    cols = [f"BFAS_{i}" for i in items]
    # component mean (1-5) - phenotype indicator; 1 of 3 items may be missing
    out[f"bfas_{comp}_mean"] = df[cols].mean(axis=1).where(df[cols].notna().sum(axis=1) >= 2)
for short, item in C.BFAS_SIX_ITEMS.items():
    out[f"bfas6_{short}"] = df[f"BFAS_{item}"]
out["bfas6_total"] = out[[f"bfas6_{s}" for s in C.BFAS_SIX_ITEMS]].sum(axis=1, min_count=6)

# CIAS-26, PHQ-9, GAD-7 -----------------------------------------------------
out["cias_total"] = score_scale(df, C.CIAS_ITEMS)
out["phq9_total"] = score_scale(df, C.PHQ_ITEMS)
out["gad7_total"] = score_scale(df, C.GAD_ITEMS)

# PSS-10 (items 4, 5, 7, 8 reverse scored) -----------------------------------
pss = df[C.PSS_ITEMS].copy()
for c in C.PSS_REVERSED:
    pss[c] = 4 - pss[c]
out["pss10_total"] = score_scale(pss, C.PSS_ITEMS)
# Sub-scales (two-factor structure of the PSS; positive items correlate only
# weakly with negative items in this sample - see T02_reliability.csv)
out["pss_helplessness"] = score_scale(pss, ["PSS_1", "PSS_2", "PSS_3", "PSS_6", "PSS_9", "PSS_10"])
out["pss_low_self_efficacy"] = score_scale(pss, C.PSS_REVERSED)


# PSQI (Buysse et al., 1989) --------------------------------------------------
def clock_to_hours(x):
    """'10.3' means 10:30 in this dataset (hours.minutes)."""
    if pd.isna(x):
        return np.nan
    h = np.floor(x)
    mins = round((x - h) * 100)
    if mins >= 60:              # e.g. 12.75 written as decimal hours
        return x
    return h + mins / 60


bed = df["Q1"].map(clock_to_hours)
# Bed-time is reported on a 12-hour clock: 7-11.99 = PM, 12.x = around midnight,
# 1-6.99 = after midnight. Expressed as hours after 18:00 of the previous day.
bed_24 = np.where(bed >= 12, bed, np.where(bed >= 7, bed + 12, bed + 24))
bed_24 = np.where(bed >= 12, bed + 12, bed_24)   # 12.x -> 24.x (midnight)
wake = df["Q3"].map(clock_to_hours)
wake_24 = wake + 24                               # next morning
tib = wake_24 - bed_24
sleep_h = df["Q4a"].map(clock_to_hours)            # '5.30' = 5 h 30 min
# if computed time in bed is shorter than reported sleep, assume PM wake-up
tib = np.where((tib < sleep_h) & (wake < 7), tib + 12, tib)
tib = pd.Series(tib, index=df.index)
tib[(tib <= 0) | (tib > 16)] = np.nan
out["bedtime_hours_after_9pm"] = pd.Series(bed_24, index=df.index) - 21
out["sleep_hours"] = sleep_h
out["time_in_bed_hours"] = tib


def cut(x, bins, labels):
    return pd.cut(x, bins=bins, labels=labels, right=True).astype(float)


lat_min = cut(df["Q2"], [-1, 15, 30, 60, 1e9], [0, 1, 2, 3])
c2_raw = lat_min + df["Q5a"]
psqi = pd.DataFrame(index=df.index)
psqi["psqi_c1_quality"] = df["Q6"]
psqi["psqi_c2_latency"] = cut(c2_raw, [-1, 0, 2, 4, 6], [0, 1, 2, 3])
psqi["psqi_c3_duration"] = np.select([sleep_h >= 7, sleep_h >= 6, sleep_h >= 5, sleep_h < 5],
                                     [0, 1, 2, 3], default=np.nan)
psqi.loc[sleep_h.isna(), "psqi_c3_duration"] = np.nan
eff = (sleep_h / tib * 100).clip(upper=100)
psqi["psqi_c4_efficiency"] = np.select([eff >= 85, eff >= 75, eff >= 65, eff < 65],
                                       [0, 1, 2, 3], default=np.nan)
psqi.loc[eff.isna(), "psqi_c4_efficiency"] = np.nan
dist = df[["Q5b", "Q5c", "Q5d", "Q5e", "Q5f", "Q5g", "Q5h", "Q5i", "Q5j"]].sum(axis=1, min_count=7)
psqi["psqi_c5_disturbance"] = cut(dist, [-1, 0, 9, 18, 27], [0, 1, 2, 3])
psqi["psqi_c6_medication"] = df["Q7"]
psqi["psqi_c7_daytime"] = cut(df["Q8"] + df["Q9"], [-1, 0, 2, 4, 6], [0, 1, 2, 3])
out = pd.concat([out, psqi], axis=1)
out["psqi_global"] = psqi.sum(axis=1, min_count=7)
# fall back: if only efficiency is missing (time-in-bed not computable), prorate
miss_one = psqi.isna().sum(axis=1) == 1
out.loc[miss_one, "psqi_global"] = (psqi.loc[miss_one].mean(axis=1) * 7).round()
log_change("psqi_global", "prorated when exactly one component missing", miss_one.sum(),
           "usually sleep efficiency when bed/wake times could not be parsed")

# Agreement check with the dataset's own scores --------------------------------
chk = []
pairs = [("bfas_total", "Bergen_score_18"), ("bfas6_total", "BFAS_sum_six"),
         ("cias_total", "CIAS_Total_Score"), ("phq9_total", "PHQ_9_total_score"),
         ("gad7_total", "GAD_total_score"), ("pss10_total", "PSS_total_score"),
         ("psqi_c3_duration", "PSQIDURAT"), ("psqi_c2_latency", "PSQILATEN_CAT"),
         ("psqi_c5_disturbance", "PSQIDISTB_cat"), ("psqi_c7_daytime", "PSQIDAYDYS"),
         ("psqi_c4_efficiency", "PSQIHSE"), ("psqi_c1_quality", "PSQISLPQUAL"),
         ("psqi_c6_medication", "PSQIMEDS")]
for mine, theirs in pairs:
    a, b = out[mine], raw[theirs]
    both = a.notna() & b.notna()
    chk.append({"recomputed": mine, "dataset_column": theirs,
                "n_compared": int(both.sum()),
                "exact_agreement": round(float((a[both].round(6) == b[both]).mean()), 3),
                "pearson_r": round(float(np.corrcoef(a[both], b[both])[0, 1]), 3),
                "n_missing_recomputed": int(a.isna().sum())})
chk = pd.DataFrame(chk)
chk["note"] = ""
chk.loc[chk.recomputed == "pss10_total", "note"] = (
    "dataset total = plain sum of raw items (100% match) - items 4,5,7,8 were NOT reverse "
    "scored in the original; recomputed score uses correct reverse scoring")
chk.loc[chk.recomputed == "psqi_c6_medication", "note"] = "differs by design: Q7 recoded from 1-4 to 0-3"
chk.loc[chk.recomputed == "psqi_c7_daytime", "note"] = "differs by design: Q8/Q9 recoded from 1-4 to 0-3"
chk.loc[chk.recomputed == "psqi_c3_duration", "note"] = "Q4a read as hours.minutes (5.30 = 5.5 h)"
chk.loc[chk.recomputed == "psqi_c5_disturbance", "note"] = "original PSQIDISTB sum does not match items Q5b-Q5j; recomputed from items"
save_table(chk, "T00_score_recomputation_check")
L.log("Score recomputation check:\n" + chk.to_string(index=False))

# ----------------------------------------------------------------------------
# 6. Analysis variables (readable names)
# ----------------------------------------------------------------------------
v = pd.DataFrame(index=df.index)
v["age"] = df["Age"]
v["sex_female"] = df["Sex"]                        # 1 = Female
session_rank = {2021: 1, 1920: 2, 1819: 3, 1718: 4, 1617: 5, 1516: 6}
v["cohort_seniority"] = df["Session"].map(session_rank)   # 1 = newest cohort
v["religion_islam"] = (df["Religion"] == 1).astype(float).where(df["Religion"].notna())
v["residence_urban"] = (df["Residence"] == 1).astype(float)
v["residence_suburban"] = (df["Residence"] == 2).astype(float)
v["lives_in_hostel"] = (df["Place_living"] == 1).astype(float).where(df["Place_living"].notna())
v["lives_with_parents"] = (df["Place_living"] == 2).astype(float).where(df["Place_living"].notna())
v["lives_alone"] = (df["Present_fami_Status"] == 0).astype(float)
v["log_family_income"] = np.log10(df["Avg_mon_Income"].where(df["Avg_mon_Income"] > 1000))
v["has_personal_income"] = df["Personal_Income"]
v["married"] = (df["Marital_Status"] == 0).astype(float)

v["daily_internet_hours"] = df["Daily_Internet_use"]
v["years_on_social_media"] = df["Duration_use_Social_media"]
v["internet_spend_bdt_month"] = df["Int_use_expenditure"]
v["n_social_accounts"] = df["Num_account"]
v["has_fake_id"] = df["fake_ID"]
v["peak_use_deep_night"] = (df["Time_Int_use"] == 4).astype(float)
v["peak_use_evening"] = (df["Time_Int_use"] == 3).astype(float)
v["peak_use_all_day"] = (df["Time_Int_use"] == 5).astype(float)
v["log_fb_friends"] = np.log10(df["Fri_Soci_Media"] + 1)
v["log_followers"] = np.log10(df["Follow_S_M"] + 1)
v["log_posts_per_day"] = np.log10(df["Time_post_Day"] + 1)
v["log_reactions_per_day"] = np.log10(df["Num_R_P_Day"] + 1)
v["network_4g"] = df["Inter_net_type"]
v["device_laptop"] = df["Device_Laptop"]
v["device_desktop"] = df["Device_Computer"]
v["device_tablet"] = df["Device_Pad_Tablet"]
v["purpose_study"] = df["Purpose_Study"]
v["purpose_sports"] = df["Purpose_Watch_sport"]
v["purpose_news"] = df["Purpose_Watch_news"]
v["purpose_entertainment"] = df["Purpose_Entertain"]
v["purpose_social_connection"] = df["Purpose_Social_Connect"]
v["purpose_professional"] = df["Purpose_Prof_reason"]
v["reason_no_specific"] = df["Reason_No_spe_reason"]
v["reason_news_updates"] = df["Reason_Update_news"]
v["reason_communication"] = df["Reason_Social_com"]
v["reason_shopping"] = df["Reason_Shop"]
v["reason_follow_celebrity"] = df["Reason_Follow_celebrity"]
v["reason_special_pages"] = df["Reason_Spe_page"]
v["reason_information"] = df["Reason_get_Infor"]
v["reason_overcome_loneliness"] = df["Reason_Over_loneliness"]
v["tries_to_limit_use"] = df["measure_avoid_overuse_FB"]
v["offline_sports_exercise"] = df["Sports_Exercise"]
v["offline_music"] = df["Play_Music"]
v["offline_photography"] = df["Take_Pic"]
v["offline_hobbies"] = df["Hobbies"]
v["offline_travel"] = df["Travel_adventuring"]

# perceived impact (used only in a sensitivity model: close to BFAS 'conflict')
for src, name in [("aca_per", "impact_academic"), ("friend_social_relation", "impact_friendship"),
                  ("family_relation", "impact_family"), ("romantic_relation", "impact_romantic"),
                  ("Cost_int_fin_situ", "impact_finances")]:
    v[f"{name}_negative"] = (df[src] == 1).astype(float).where(df[src].notna())

clean = pd.concat([v, out, df[C.BFAS_ITEMS + C.CIAS_ITEMS + C.PHQ_ITEMS + C.GAD_ITEMS + C.PSS_ITEMS]], axis=1)
clean.insert(0, "respondent_id", np.arange(1, len(clean) + 1))
clean.to_csv(C.CLEAN_FILE, index=False)
L.log(f"Saved clean data: {C.CLEAN_FILE.name} ({clean.shape[0]} x {clean.shape[1]})")

logdf = pd.DataFrame(log_rows)
save_table(logdf, "T00_cleaning_log")
L.log(f"Cleaning log: {len(logdf)} rules, {int(logdf.n_values_changed.sum())} values changed")

# ----------------------------------------------------------------------------
# 7. Table 1: descriptives
# ----------------------------------------------------------------------------
cont = ["age", "daily_internet_hours", "years_on_social_media", "n_social_accounts",
        "internet_spend_bdt_month", "sleep_hours", "bfas_total", "cias_total",
        "phq9_total", "gad7_total", "pss10_total", "psqi_global"]
binv = ["sex_female", "residence_urban", "lives_in_hostel", "has_personal_income",
        "has_fake_id", "peak_use_deep_night", "reason_overcome_loneliness", "tries_to_limit_use"]
rows = []
for c in cont:
    s = clean[c]
    rows.append({"variable": c, "type": "continuous", "n": int(s.notna().sum()),
                 "mean_or_n": round(s.mean(), 2), "sd_or_pct": round(s.std(), 2),
                 "median": round(s.median(), 2), "IQR": f"{s.quantile(.25):.1f}-{s.quantile(.75):.1f}",
                 "missing": int(s.isna().sum())})
for c in binv:
    s = clean[c]
    rows.append({"variable": c, "type": "binary (1 = yes)", "n": int(s.notna().sum()),
                 "mean_or_n": int(s.sum()), "sd_or_pct": round(100 * s.mean(), 1),
                 "median": "", "IQR": "", "missing": int(s.isna().sum())})
t1 = pd.DataFrame(rows)
save_table(t1, "T01_descriptives")
L.log("Table 1:\n" + t1.to_string(index=False))
L.log("Step 1 finished.")
