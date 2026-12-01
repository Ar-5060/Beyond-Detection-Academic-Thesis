"""
config.py
---------
Central settings for the thesis pipeline:
"Beyond Detection: Behavioral Phenotyping of Problematic Social Media Use Among
Bangladeshi Students Using Explainable ML and Intervention Mapping"

Every script imports paths, seeds and shared constants from here, so the whole
project can be moved to any folder (Windows or Linux) and still run.
"""
from pathlib import Path
import os
import random

import numpy as np

# ----------------------------------------------------------------------------
# Paths (all relative to the project root, which is the parent of 02_Code)
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "01_Data"
RAW_DIR = DATA_DIR / "raw"
RAW_KARIM = RAW_DIR / "karim2022"
RAW_MOSH = RAW_DIR / "mosharrafa"
PROC_DIR = DATA_DIR / "processed"

CODE_DIR = ROOT / "02_Code"
EXP_DIR = ROOT / "03_Experiments"
RES_DIR = ROOT / "04_Results"
FIG_DIR = RES_DIR / "figures"
TAB_DIR = RES_DIR / "tables"
NOTES_DIR = ROOT / "05_Notes"
DOC_DIR = ROOT / "06_Documentation"

KARIM_CODED = RAW_KARIM / "karim2022_facebook_addiction_coded.csv"
KARIM_CODEBOOK = RAW_KARIM / "karim2022_codebook.csv"
MOSH_CODED = RAW_MOSH / "mosharrafa_coded.xlsx"
MOSH_RAW = RAW_MOSH / "mosharrafa_raw_responses.xlsx"

CLEAN_FILE = PROC_DIR / "karim2022_clean.csv"
ANALYTIC_FILE = PROC_DIR / "karim2022_analytic.csv"      # clean + labels
PROFILE_FILE = PROC_DIR / "karim2022_with_profiles.csv"  # + phenotype
OOF_SHAP_FILE = PROC_DIR / "oof_shap_values.csv"

for _d in [PROC_DIR, EXP_DIR, FIG_DIR, TAB_DIR, NOTES_DIR, DOC_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
SEED = 2026


def set_seeds(seed: int = SEED) -> None:
    """Fix every random number generator we use."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


# ----------------------------------------------------------------------------
# Scale definitions (Karim 2022)
# ----------------------------------------------------------------------------
BFAS_ITEMS = [f"BFAS_{i}" for i in range(1, 19)]
BFAS_COMPONENTS = {           # Andreassen et al. (2012) 18-item BFAS
    "salience": [1, 2, 3],
    "tolerance": [4, 5, 6],
    "mood_modification": [7, 8, 9],
    "relapse": [10, 11, 12],
    "withdrawal": [13, 14, 15],
    "conflict": [16, 17, 18],
}
COMPONENT_SHORT = {
    "salience": "SA", "tolerance": "TOL", "mood_modification": "MOOD",
    "relapse": "RELA", "withdrawal": "WIT", "conflict": "CON",
}
# One representative item per component. These are the six items the original
# dataset uses for its SA/TOL/MOOD/RELA/WIT/CON flags and BFAS_sum_six
# (verified in 01_data_cleaning.py: 100% agreement).
BFAS_SIX_ITEMS = {"SA": 1, "TOL": 4, "MOOD": 9, "RELA": 10, "WIT": 13, "CON": 16}

CIAS_ITEMS = [f"CIAS_{i}" for i in range(1, 27)]
PSS_ITEMS = [f"PSS_{i}" for i in range(1, 11)]
PSS_REVERSED = ["PSS_4", "PSS_5", "PSS_7", "PSS_8"]
GAD_ITEMS = [f"GAD_{i}" for i in range(1, 8)]
PHQ_ITEMS = [f"PHQ_{i}" for i in range(1, 10)]

VALID_RANGE = {}
VALID_RANGE.update({c: (1, 5) for c in BFAS_ITEMS})
VALID_RANGE.update({c: (1, 4) for c in CIAS_ITEMS})
VALID_RANGE.update({c: (0, 4) for c in PSS_ITEMS})
VALID_RANGE.update({c: (0, 3) for c in GAD_ITEMS})
VALID_RANGE.update({c: (0, 3) for c in PHQ_ITEMS})
VALID_RANGE.update({c: (0, 3) for c in
                    ["Q5a", "Q5b", "Q5c", "Q5d", "Q5e", "Q5f", "Q5g", "Q5h",
                     "Q5i", "Q5j", "Q6", "Q7", "Q8", "Q9"]})

# A scale total is computed only if at most this share of items is missing;
# otherwise it is set to missing. Missing items are prorated (person mean).
MAX_MISSING_ITEM_SHARE = 0.20

# PSQI Q7-Q9 appear to be stored on a 1-4 scale (see 01_data_cleaning.py)
PSQI_Q7_Q9_SHIFTED = True

# ----------------------------------------------------------------------------
# Labels
# ----------------------------------------------------------------------------
PRIMARY_LABEL = "label_polythetic"   # >=3 on at least 4 of the 6 component items
SENSITIVITY_LABELS = ["label_monothetic", "label_component_mean"]

# ----------------------------------------------------------------------------
# Phenotyping
# ----------------------------------------------------------------------------
PROFILE_INDICATORS = [f"bfas_{k}_mean" for k in BFAS_COMPONENTS]
K_RANGE = range(1, 7)
MIN_CLASS_SHARE = 0.05
MIN_ENTROPY = 0.80
N_BLRT = 99          # bootstrap replications for the BLRT
N_BOOT_STABILITY = 100

# ----------------------------------------------------------------------------
# Machine learning
# ----------------------------------------------------------------------------
OUTER_FOLDS = 5
INNER_FOLDS = 5
OUTER_REPEATS = 3
N_BOOT_CI = 2000

# Colour palette (validated categorical order, light mode)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

# ----------------------------------------------------------------------------
# Feature sets for explainable ML (NO BFAS items/components: they define the
# label -> leakage. CIAS-26 correlates strongly with BFAS and is only used in a
# sensitivity model.)
# ----------------------------------------------------------------------------
FEATURES_DEMOGRAPHIC = [
    "age", "sex_female", "cohort_seniority", "religion_islam", "residence_urban",
    "residence_suburban", "lives_in_hostel", "lives_with_parents", "lives_alone",
    "log_family_income", "has_personal_income", "married",
]
FEATURES_USAGE = [
    "daily_internet_hours", "years_on_social_media", "internet_spend_bdt_month",
    "n_social_accounts", "has_fake_id", "peak_use_deep_night", "peak_use_evening",
    "peak_use_all_day", "log_fb_friends", "log_followers", "log_posts_per_day",
    "log_reactions_per_day", "network_4g", "device_laptop", "device_desktop", "device_tablet",
    "purpose_study", "purpose_sports", "purpose_news", "purpose_entertainment",
    "purpose_social_connection", "purpose_professional",
    "reason_no_specific", "reason_news_updates", "reason_communication", "reason_shopping",
    "reason_follow_celebrity", "reason_special_pages", "reason_information",
    "reason_overcome_loneliness",
    "tries_to_limit_use", "offline_sports_exercise", "offline_music", "offline_photography",
    "offline_hobbies", "offline_travel",
]
# Stress: the PSS helplessness sub-scale (6 negatively worded items, alpha ~ .81)
# is used instead of the PSS-10 total, whose positively worded items are
# incoherent in this sample (alpha of the 4 items < 0; PSS-10 alpha ~ .58).
FEATURES_MENTAL = [
    "phq9_total", "gad7_total", "pss_helplessness", "psqi_global", "sleep_hours",
    "bedtime_hours_after_9pm",
]
FEATURES_MAIN = FEATURES_DEMOGRAPHIC + FEATURES_USAGE + FEATURES_MENTAL
FEATURES_IMPACT = ["impact_academic_negative", "impact_friendship_negative",
                   "impact_family_negative", "impact_romantic_negative",
                   "impact_finances_negative"]

# Which features can an intervention change? (used in intervention mapping)
FEATURE_TYPE = {f: "non-modifiable (demographic/context)" for f in FEATURES_DEMOGRAPHIC}
FEATURE_TYPE.update({f: "modifiable: usage behaviour" for f in FEATURES_USAGE})
FEATURE_TYPE.update({f: "modifiable: psychological / sleep" for f in FEATURES_MENTAL})
for f in ["years_on_social_media", "network_4g", "device_laptop", "device_desktop", "device_tablet"]:
    FEATURE_TYPE[f] = "non-modifiable (demographic/context)"
for f in [x for x in FEATURES_USAGE if x.startswith(("purpose_", "reason_"))]:
    FEATURE_TYPE[f] = "modifiable: motive for use"

FORCE_K = None   # set e.g. FORCE_K = 3 to override the LPA selection rule
