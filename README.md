# Beyond Detection: Behavioral Phenotyping of Problematic Social Media Use Among Bangladeshi Students Using Explainable ML and Intervention Mapping

পুরো থিসিসের analysis code, data ও result এই ফোল্ডারে আছে। একটা command দিয়ে সব ধাপ আবার চালানো যায়, আর প্রতিবার একই result আসবে (fixed seed = 2026)।

Pipeline: **clean data → measurement & label → phenotype (LPA) → explainable ML (nested CV + SHAP) → profile-level SHAP → external check → intervention mapping → sensitivity analyses**

---

## ফোল্ডার কাঠামো

| Folder / file | কী আছে |
|---|---|
| `01_Data/raw/karim2022/` | মূল dataset (coded CSV, labelled CSV, codebook, original SPSS .sav)। এগুলো কখনো edit করবেন না। |
| `01_Data/raw/mosharrafa/` | External check-এর dataset (raw ও coded xlsx, questionnaire PDF) |
| `01_Data/processed/` | Code যে clean ও analysis file বানায় (auto-generated) |
| `02_Code/` | সব Python script, ধাপ অনুযায়ী নম্বর দেওয়া (`01_...` থেকে `09_...`), সাথে `config.py`, `utils.py`, `lpa.py`, `run_all.py` |
| `03_Experiments/` | Nested CV-এর প্রতিটি fold-এর result, বাছাই করা hyper-parameter, out-of-fold prediction, sensitivity analysis, `run_log.txt` |
| `04_Results/tables/` | থিসিসের সব table (T00–T19), CSV আকারে (Excel-এ সরাসরি খোলে) |
| `04_Results/figures/` | সব figure (F01–F13), 300 dpi PNG |
| `04_Results/intervention_matrix.md` | Phenotype × intervention matrix (পড়ার উপযোগী রূপে) |
| `05_Notes/` | `results_summary.md` (auto), `data_decisions_bn.md` (ডেটার সমস্যা ও সিদ্ধান্ত), `key_findings_bn.md` (মূল ফলাফল বাংলায়) |
| `06_Documentation/` | `methodology.md` (Chapter 3-এর জন্য), `outputs_guide.md` (কোন table/figure কোন RQ-এর), `data_dictionary.csv`, literature review matrix |
| `07_Trained_Models/` | পুরো data-তে train করা final model (`random_forest.joblib`, `xgboost.joblib`, `svm_rbf_calibrated.joblib`, `l1_logistic_regression.joblib`), phenotype model (`lpa_phenotype_model.json`) ও `model_card.json`। নতুন data-তে ব্যবহার: `python 02_Code/predict_new_students.py` (বিস্তারিত ফোল্ডারের README-তে) |

---

## Windows-এ প্রথমবার সেটআপ (VS Code, PowerShell)

1. Zip-টা খুলে ভেতরের সব কিছু `Thesis Coding workplace` ফোল্ডারে রাখুন, যাতে `01_Data`, `02_Code`, `README.md` ইত্যাদি সরাসরি ওই ফোল্ডারের ভেতরে থাকে (ভেতরে আরেকটা ফোল্ডার নয়)।
2. VS Code-এ `File → Open Folder → Thesis Coding workplace`। "Restricted Mode" দেখালে **Trust** চাপুন।
3. Terminal খুলুন (`Ctrl + ~`), তারপর এক এক করে:

```powershell
python --version                     # Python 3.10-3.13 হওয়া ভালো
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1         # prompt-এর শুরুতে (.venv) দেখাবে
python -m pip install --upgrade pip
pip install -r requirements.txt
```

4. VS Code-এ interpreter বেছে নিন: `Ctrl+Shift+P → Python: Select Interpreter → .venv`।

> `python` command কাজ না করলে `py` লিখে চেষ্টা করুন (যেমন `py -m venv .venv`)।

## পুরো analysis চালানো

```powershell
python 02_Code/run_all.py
```

সময় লাগে প্রায় ১৫–২০ মিনিট (নতুন ল্যাপটপে কম)। সবচেয়ে ধীর ধাপ হলো ৩ (LPA-এর bootstrap test) ও ৪ (nested CV)।

একটি নির্দিষ্ট ধাপ থেকে বা শুধু একটি ধাপ চালাতে:

```powershell
python 02_Code/run_all.py --from 4    # ধাপ ৪ থেকে শেষ পর্যন্ত
python 02_Code/run_all.py --only 7    # শুধু ধাপ ৭
python 02_Code/run_all.py --only 10   # শুধু trained model আবার save (কয়েক সেকেন্ড)
python 02_Code/03_phenotyping.py      # সরাসরি একটা script
```

## Run order

| ধাপ | Script | থিসিস প্ল্যানের ধাপ / RQ | প্রধান output |
|---|---|---|---|
| 1 | `01_data_cleaning.py` | ধাপ ১: Data cleaning (O1) | clean data, cleaning log, Table 1 |
| 2 | `02_measurement_labels.py` | ধাপ ২: Measurement ও label (RQ1) | reliability, CFA, prevalence (৩টি cut-off) |
| 3 | `03_phenotyping.py` | ধাপ ৩: Phenotyping (RQ4) | LPA fit, ৫টি profile, robustness |
| 4 | `04_explainable_ml.py` | ধাপ ৪: Explainable ML (RQ2, RQ3) | ৪টি model-এর nested CV, SHAP |
| 5 | `05_profile_shap.py` | ধাপ ৪-এর শেষ অংশ | profile-ভিত্তিক SHAP driver |
| 6 | `06_external_check.py` | ধাপ ৫: External check (O6) | Karim বনাম Mosharrafa তুলনা |
| 7 | `07_intervention_mapping.py` | ধাপ ৬: Intervention Mapping (RQ5) | phenotype × intervention matrix |
| 8 | `08_sensitivity_analyses.py` | Robustness (G5) | অন্য label, CIAS, continuous score |
| 9 | `09_results_summary.py` | — | `05_Notes/results_summary.md` |
| 10 | `10_save_trained_models.py` | — | `07_Trained_Models/` (final model save) + `T20_trained_models_summary.csv` |

## Reproducibility

* সব random seed `02_Code/config.py`-এ (`SEED = 2026`)।
* Imputation ও scaling প্রতিটি training fold-এর ভেতরে হয় (sklearn Pipeline), তাই data leakage নেই।
* BFAS item বা component কখনো ML feature নয় (label এগুলো থেকে বানানো)।
* যে version-এ test করা হয়েছে তা `requirements.txt`-এ লেখা। একই computer-এ বারবার চালালে হুবহু একই সংখ্যা আসে। ভিন্ন numpy/pandas version-এ কয়েকটি সংখ্যা দ্বিতীয়-তৃতীয় দশমিকে সামান্য বদলাতে পারে (যেমন Ward clustering-এর ARI, কারণ data-তে অনেক সমান value আছে)। মূল ফলাফল বদলায় না।

## সাধারণ সমস্যা

| সমস্যা | সমাধান |
|---|---|
| `Activate.ps1 cannot be loaded` | আগে `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` চালান |
| `ModuleNotFoundError` | `.venv` activate আছে কিনা দেখুন, তারপর আবার `pip install -r requirements.txt` |
| `No module named 'config'` | Project root থেকে চালান: `python 02_Code/run_all.py` |
| CSV-তে বাংলা/চিহ্ন ভাঙা দেখায় | Table-গুলো UTF-8-BOM-এ save করা; Excel-এ সরাসরি খুললেই ঠিক দেখাবে |
