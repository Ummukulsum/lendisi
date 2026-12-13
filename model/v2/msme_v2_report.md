# Business (MSME) model v2: development report

Status: **locked development candidate (2026-12-11), not deployed.** The app still uses the v1 business
model. Experimental development is closed; further changes only for an implementation defect.

## 1. Data

- Polish Companies Bankruptcy, `3year.arff` (UCI #365, CC BY 4.0): financial ratios from one year's accounts, with
  the label showing bankruptcy within three years.
- 10,503 rows; 87 exact duplicates removed, leaving **10,416 unique observations** (company-years). The file has
  no company identifier, so these are not confirmed to be unique companies.
- 493 bankrupt (4.73%).
- Bankrupt firms come from 2000–2012 and operating firms from 2007–2013.
- One fixed stratified 60/20/20 split (seed 42) is used for every experiment: 6,249 / 2,083 / 2,084 rows, with
  296 / 98 / 99 bankruptcies.
- Roles of the splits:
  - **Training:** cross-validation and tuning.
  - **Validation:** choosing between models and setting the line.
  - **Test:** scored once.

## 2. Process

| Notebook | Data used | What it decided |
|---|---|---|
| `train_business_v2.ipynb` | train, validation, test (once) | 18-configuration grid (12 vs reduced ratios × clipping × class weighting), random search, first test evaluation |
| `review_business_v2.ipynb` | train, validation | 12 vs 6 ratios on PR-AUC; recall-targeted lines; calibration |
| `ablation_business_v2.ipynb` | train, validation | inventory days kept (11-ratio ablation); grouped explanations |
| `final_business_v2.ipynb` | train, validation, test (exploratory) | candidate fixed; exploratory test evaluation; artefacts saved |

## 3. Decisions and the evidence for each

| Decision | Evidence |
|---|---|
| No clipping | CV ROC-AUC 0.7193 unclipped vs 0.7199 / 0.7194 clipped; no difference |
| No class weighting | CV ROC-AUC 0.7226 → 0.7201 (sqrt weight) → 0.7158 (full weight); validation Brier score 0.043 → 0.064 → 0.197 |
| v1 parameters (111 trees, depth 4, learning rate 0.03), not tuned | 40-iteration random search: +0.003 CV ROC-AUC (inside 1 SE of 0.0135), −0.002 on validation |
| **12 ratios** (6 kept as benchmark) | Paired 5×5 CV PR-AUC +0.013 (corrected CI −0.005 to +0.032; better in 18 of 25 folds); validation +0.019 (CI +0.003 to +0.042). ROC-AUC level. At 50% recall on validation, 299 vs 367 false alarms |
| **Inventory days kept, unconstrained** | Removing it: CV PR-AUC −0.014, worse in 23 of 25 folds; up to 7 fewer validation failures caught at the same flagged share. Its effect is U-shaped (bankruptcy rate 6.7% at zero days, 3.4% at about 3 weeks, 6.7% in the top decile), so a direction constraint would remove the signal |
| **Line 0.0775** (provisional) | Highest line reaching 50% recall on validation. F1 0.228 vs the maximum of 0.232. Most stable rule under 2,000 bootstraps (re-chosen line 0.065–0.088, against 0.075–0.153 for max F1). 5.9 false alarms per failure caught |
| No recalibration | Validation intercept −0.03, slope 0.89; training out-of-fold slope 0.82 (CI 0.71–0.94). The average level is right; not enough evidence for a correction |
| No size-specific thresholds; fairness limitation accepted | Separate lines for smaller and larger firms cut validation EOD to 0.066 but cost 0.030 F1, above the pre-set 0.02 allowance. The EOD evidence is inconclusive (section 5), so no further mitigation experiment was run |
| Grouped explanations | 46% of firms had two ratios from the same group in their top three. The groups are profitability, liquidity, leverage, and the other two ratios on their own (`EXPLANATION_GROUPS`) |

## 4. Results for the candidate (12 ratios, line 0.0775)

| Measure | CV, 25 folds | Validation | Test (exploratory) |
|---|---|---|---|
| ROC-AUC | 0.724 ± 0.035 | 0.734 | 0.762 (0.720–0.803) |
| PR-AUC (base rate 0.047) | 0.145 ± 0.028 | 0.145 | 0.125 (0.095–0.182) |
| Recall | — | 0.52 (51 / 98) | 0.43 (43 / 99; 0.35–0.53) |
| Precision | — | 0.146 | 0.132 (0.100–0.171) |
| Specificity | — | 0.849 | 0.858 |
| Share of firms flagged | — | 16.8% | 15.6% |
| False alarms per failure caught | — | 5.9 | 6.6 (4.8–9.0) |
| Brier skill score | — | 0.043 | 0.035 (0.009–0.063) |
| Calibration intercept / slope | — | −0.03 / 0.89 | 0.02 / 1.00 |
| DIR, smaller vs larger firms | — | 0.954 (0.917–0.990) | 0.973 (0.939–0.998) |
| EOD, smaller vs larger firms | — | 0.161 (0.026–0.359) | 0.025 (0.014–0.234) |

Comparison lines on the test split (exploratory):

| Line rule | Line | Failures caught | False alarms | Share flagged |
|---|---|---|---|---|
| Max F1 | 0.075 | 44 | 302 | 16.6% |
| 40% recall | 0.0875 | 36 | 224 | 12.5% |
| **50% recall (provisional)** | **0.0775** | **43** | **282** | **15.6%** |
| 60% recall | 0.065 | 49 | 402 | 21.6% |

**Disclosure.** The ranking performance of this 12-ratio model on the test split was seen before it became the
candidate. In the first notebook it appeared as the "v1 settings, same split" comparison: ROC-AUC 0.762, PR-AUC
0.125. The test results are therefore a secondary, exploratory evaluation. The 0.0775 line had not been applied to
the test split before, and nothing was changed because of the test results.

## 5. Limitations

- **Weak signal.** Ratios alone, three years ahead, separate failing from healthy firms only moderately
  (ROC-AUC about 0.72–0.76). With a 4.7% base rate, precision stays low (about 0.13–0.15) at any useful recall.
  The model should screen and explain, not decide alone.
- **Small samples.** About 100 failures in each of the validation and test splits make every
  threshold-dependent number uncertain. The recall interval on test is 0.35–0.53.
- **Fairness was evaluated, with unresolved uncertainty in equalised odds.**
  - No substantial disparity was observed in flag rates between smaller and larger firms (DIR 0.954 on
    validation, 0.973 on test).
  - Equalised odds results were inconsistent between validation (0.161, 95% CI 0.026–0.359) and test (0.025,
    95% CI 0.014–0.234).
  - The number of bankruptcies per size group (40–58) was insufficient to establish that the model meets the
    0.10 EOD tolerance.
  - No group-specific threshold mitigation was adopted.

  The model must not be described as having passed fairness testing.
- **Probabilities are close to the base rate** for most firms (Brier skill score 0.035–0.043). The health-score
  mapping in the app should not suggest more precision than this.
- **Data limits.** The data has no industry, year or company identifier. The bankrupt and operating firms come
  from different periods, and the data is from Poland, not Malaysia.

## 6. Integration (behind a switch; v1 stays live)

The app reads `LENDISI_MSME_MODEL` (environment variable, or a top-level key in `.streamlit/secrets.toml`).
It is `v1` unless set to `v2`.

| Checklist item | Where | State |
|---|---|---|
| Fairness limitation accepted and documented | this report §5; `msme_v2_candidate_info.json` → `fairness`; model card; result screen; analyst view; `lendisi_core.md` | Done |
| Final model and preprocessing configuration saved | `msme_v2_candidate_model.json`, `msme_v2_candidate_info.json` (locked 2026-12-11) | Done |
| Shared `prepare()` used by the app | `model/predict_msme.py` → `_ratio_frame()` | Done |
| Grouped SHAP explanations | `predict_msme._grouped()`; chart and "The ratios inside each group" in `ui/msme_view.py`; plain-words box; advisor prompt | Done |
| Recourse | The business model never used DiCE: its paths re-score single changes with the selected model (`_health_options`). They now use v2 when it is switched on; a test re-applies each option and checks it clears the 7.75% line | Done |
| Health-score mapping and threshold | Shown as failure risk against the limit; v2 limit 7.75% (displayed as 7.75, not rounded to 7.8) | Done |
| Model card and `lendisi_core.md` | v2 row with status "development candidate"; fairness wording; DSCR interest wording corrected | Done |
| Application and prediction tests | `tests/test_msme_v2.py` (14 tests); `tests/run_msme_ui_check.py` (result screen and analyst view, both versions) | Passing in the development copy; run them on your machine too |
| v1 vs v2 regression check (not a performance evaluation) | `tests/compare_msme_v1_v2.py` → `msme_v1_v2_comparison.csv` | Done |

**v1 vs v2 on identical cases:**
- 60 synthetic businesses: the same outcome in 60 of 60, risk correlation 0.97 and median difference 0.7
  points. v2's top reasons: profitability (45), liquidity (13), inventory days (2).
- 2,084 test-split rows: the same decision for 96.2%, and ranking correlation 0.98. v2 flags 15.6% of these
  rows, against 13.4% for v1.

Some of these rows were in v1's training data, so this checks consistency only, not accuracy.

**Before switching v2 on:** run the tests on your own machine, look at the result screen with
`LENDISI_MSME_MODEL=v2`, and record the approval in `model/model_card.json`.
