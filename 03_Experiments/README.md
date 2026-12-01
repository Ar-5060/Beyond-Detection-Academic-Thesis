# 03_Experiments

Raw experiment records written by the pipeline (re-created on every run):

| File | Content |
|---|---|
| run_log.txt | Full console log of every step (appended on each run; delete it to start fresh) |
| nested_cv_fold_results.csv | Metrics of every model in every outer fold (3 repeats x 5 folds) |
| nested_cv_best_params.csv | Hyper-parameters chosen by the inner grid search in each outer fold |
| oof_predictions.csv | Out-of-fold predicted probabilities (averaged over repeats) per student |
| sensitivity_results.csv | Alternative labels / feature sets (step 8) |

To try a new experiment, change a setting in `02_Code/config.py` (e.g.
`FORCE_K = 3`, `OUTER_REPEATS`, `PRIMARY_LABEL`) and re-run
`python 02_Code/run_all.py`. Copy this folder first if you want to keep the
previous results.
