# 07_Trained_Models

এই ফোল্ডারে পুরো 720 জন ছাত্রছাত্রীর data-তে train করা final model গুলো আছে। এগুলো `02_Code/10_save_trained_models.py` বানায় (`python 02_Code/run_all.py --only 10`, কয়েক সেকেন্ড লাগে)।

| File | কী |
|---|---|
| `random_forest.joblib` | **মূল (recommended) model.** Nested CV-তে সবচেয়ে ভালো (ROC-AUC 0.804)। Global SHAP plot (F09–F11) এই model থেকেই। |
| `xgboost.joblib` | XGBoost (nested CV ROC-AUC 0.787) |
| `svm_rbf_calibrated.joblib` | RBF SVM + sigmoid calibration (0.792) |
| `l1_logistic_regression.joblib` | L1 logistic regression, baseline (0.782) |
| `lpa_phenotype_model.json` | 5-profile LPA (EEI) model: standardisation-এর mean/SD, প্রতিটি profile-এর mean, variance, weight ও নাম। Thesis-এর P1–P5 label 100% মেলে। |
| `model_card.json` | Feature-এর তালিকা (ক্রমসহ), label-এর সংজ্ঞা, threshold, বাছাই করা hyper-parameter, library version |

প্রতিটি `.joblib` একটা পুরো sklearn Pipeline: median imputation (+ scaling) + model। তাই missing value থাকলেও চলে, আলাদা preprocessing লাগে না।

## ব্যবহার

```powershell
python 02_Code/predict_new_students.py                     # demo: প্রথম ১০ জন
python 02_Code/predict_new_students.py my_students.csv     # নিজের CSV
python 02_Code/predict_new_students.py my_students.csv --model "XGBoost"
```

CSV-তে `model_card.json`-এর 54টা feature column লাগবে (একই নাম ও coding, যেমন `01_Data/processed/karim2022_with_profiles.csv`)। যদি ছয়টা BFAS component mean বা `BFAS_1`–`BFAS_18` item থাকে, তাহলে phenotype (P1–P5)-ও বের করে দেয়। Result যায় `04_Results/predictions_new_students.csv`-এ।

Python-এ সরাসরি:

```python
import joblib, json, pandas as pd
card = json.load(open("07_Trained_Models/model_card.json"))
rf = joblib.load("07_Trained_Models/random_forest.joblib")
X = pd.read_csv("01_Data/processed/karim2022_with_profiles.csv")[card["features_in_order"]]
prob = rf.predict_proba(X)[:, 1]
```

## জরুরি কথা

* Thesis-এ **nested CV-এর result (Table T09)** report করবেন। এই final model গুলো সব data দিয়ে train করা, তাই একই 720 জনের উপর এদের performance বেশি দেখাবে (`T20_trained_models_summary.csv`-এর "apparent" column) – ওটা report করবেন না।
* Screening threshold = 0.294 (training prevalence)। Nested CV-তে random forest এই threshold-এ sensitivity 0.805, specificity 0.663।
* `.joblib` file একই (বা কাছাকাছি) scikit-learn ও xgboost version-এ খুলতে হয় (`model_card.json`-এ লেখা আছে)। Version আলাদা হলে warning আসতে পারে; তখন `run_all.py --only 10` চালিয়ে নতুন করে save করে নিন।
* এটা research model, রোগ নির্ণয়ের (diagnostic) tool নয়।
