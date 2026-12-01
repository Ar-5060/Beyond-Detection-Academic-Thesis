"""
run_all.py
----------
Runs the complete thesis pipeline in the correct order.

    python 02_Code/run_all.py            # everything (about 15-20 minutes)
    python 02_Code/run_all.py --from 4   # start at step 4 (earlier outputs must exist)

Every step writes its tables to 04_Results/tables, its figures to
04_Results/figures and appends to 03_Experiments/run_log.txt.
"""
import argparse
import runpy
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

STEPS = [
    (1, "01_data_cleaning.py", "Data cleaning and scale scoring"),
    (2, "02_measurement_labels.py", "Reliability, CFA, labels, prevalence"),
    (3, "03_phenotyping.py", "Latent profile analysis (phenotypes)"),
    (4, "04_explainable_ml.py", "Nested-CV machine learning + SHAP"),
    (5, "05_profile_shap.py", "Profile-level SHAP drivers"),
    (6, "06_external_check.py", "External consistency check (Mosharrafa)"),
    (7, "07_intervention_mapping.py", "Intervention mapping matrix"),
    (8, "08_sensitivity_analyses.py", "Sensitivity analyses"),
    (9, "09_results_summary.py", "Write results summary"),
    (10, "10_save_trained_models.py", "Save final trained models to 07_Trained_Models"),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--only", dest="only", type=int, default=None)
    a = ap.parse_args()
    t0 = time.time()
    for num, script, desc in STEPS:
        if num < a.start or (a.only and num != a.only):
            continue
        print(f"\n######## Step {num}: {desc} ({script}) ########", flush=True)
        t = time.time()
        try:
            runpy.run_path(str(HERE / script), run_name="__main__")
        except SystemExit as e:
            if e.code not in (0, None):
                raise
        print(f"######## Step {num} done in {time.time() - t:.0f} s ########", flush=True)
    print(f"\nAll done in {(time.time() - t0) / 60:.1f} minutes. See 04_Results/ and 05_Notes/results_summary.md")
