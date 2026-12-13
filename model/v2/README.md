# Lendisi v2 models

Retrained models, built alongside v1. **The app does not use anything in this folder yet**; v1 stays live
until each v2 model has passed review and the app has been updated and tested.

## Business (MSME) v2: locked candidate, integrated behind a switch, not deployed

The app uses v1 unless `LENDISI_MSME_MODEL=v2` is set (environment variable or a top-level key in
`.streamlit/secrets.toml`). Tests: `python -m unittest tests.test_msme_v2 -v`,
`python -m tests.run_msme_ui_check`, `python -m tests.compare_msme_v1_v2`.

Read `msme_v2_report.md` first: data, decisions with their evidence, results, limitations and what is left.

| File | What it is |
|---|---|
| `msme_features.py` | Shared code for training and (later) the app: ratios, direction constraints, loading and de-duplication, clipping step, pipeline, `prepare()`, `EXPLANATION_GROUPS`, `group_contributions()` |
| `train_business_v2.ipynb` | 1st: audit, fixed split, 18-configuration grid, random search, threshold, SHAP, fairness, first test evaluation |
| `review_business_v2.ipynb` | 2nd (train/validation): paired 12 vs 6 PR-AUC, SHAP redundancy, 40/50/60% recall lines, calibration |
| `ablation_business_v2.ipynb` | 3rd (train/validation): 12 vs 11 (no inventory days) vs 6, inventory-days direction, grouped explanations |
| `final_business_v2.ipynb` | 4th: candidate fixed, single exploratory test evaluation with disclosure, candidate saved |
| `msme_v2_candidate_model.json`, `msme_v2_candidate_info.json` | **The candidate**: 12 ratios, line 0.0775, groups, development and exploratory test results |
| `msme_v1_v2_comparison.csv` | v1 vs v2 on 60 identical synthetic businesses (regression check) |
| `msme_v2_candidate_X_test.csv`, `msme_v2_final_test_table.csv` | Test sample with candidate probabilities; all test comparison rows |
| `msme_v2_model.json`, `msme_v2_info.json` | First run's 6-ratio model (kept unchanged for the record) |
| `msme_v2_split.json` | Row positions of the fixed 60/20/20 split (seed 42, after de-duplication) |
| `msme_v2_experiments.csv`, `msme_v2_review*.json/csv`, `msme_v2_ablation*.json/csv` | Results behind each notebook |
| `figures/msme_v2_*.png` | All figures |

Run the notebooks from this folder in the order above; together they take about 5 minutes.

## Repayment v2: preprocessing done, awaiting review (no model trained)

Specification: `repay_feature_dictionary.md` (revision 3). Run `preprocess_repayment.ipynb` from this folder
(about 15 seconds; needs `data/application_train.csv` and the two cleaned files in `data/processed/` from
`clean_repayment_history.ipynb`). Tests: `python -m unittest tests.test_repay_features -v`.

| File | What it is |
|---|---|
| `repay_features.py` | Shared code for training and (later) the app: groupings, D1 and research columns, `FEATURE_SETS` (D1 deployable; R0–R4 research), `MONOTONE`, `QuantileClipper`, live `prepare()` |
| `preprocess_repayment.ipynb` | Builds the inputs and runs 38 checks (split coverage, folds, NaN rules, leakage, training/live parity) |
| `repay_v2_cv_folds.json` | The 5 training folds every feature set is tuned on |
| `repay_preprocessing_report.json` | Counts, missing values per feature set, every check passed |
| `data/processed/repay_v2_features.parquet`, `repay_v2_groups.parquet` | Inputs for every set (+ partition, fold, target); fairness and subgroup labels |

## Still to do

- Repayment v2: training plan (decision 8 first), then training and the D1 vs research comparison
- Approval v2 (combined model, and separate cash and card models)
- App integration, tests and documentation updates
