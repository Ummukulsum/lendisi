# Repayment v2 · fairness experiment: D1_AgeRemoved vs D1 (validation)

Date: 11 Dec 2026. **Status: experimental candidate.** It is not approved, not deployed and not a replacement
for D1. No recommendation is made here; this report sets out the evidence for your D1 closure decision.

**Run.** `train_d1_age_removed.ipynb`, run on your laptop from 22:47 to 23:05. All **30 checks passed**:
- same machine, package versions, `n_jobs`, data fingerprints, folds and 30 configurations as T2;
- T2's D1 fold-0 result was reproduced exactly (0.687028), which shows the procedure is identical;
- the test partition was not loaded, and nothing outside this folder was written.

**Supplement.** `supplement_calibration_by_group.ipynb` (saved predictions only) adds calibration by group
(`T10`, `F6`).

**The one change.** `AGE_YEARS` is removed; the other 15 D1 inputs are unchanged. Age is used only for fairness
evaluation.

## 1. Model and threshold

| | D1 (approved) | D1_AgeRemoved (experimental) |
|---|---|---|
| Inputs | 16 | 15 (no `AGE_YEARS`) |
| Chosen configuration (same rule) | #21 | #21 (the same one) |
| Trees (median best iteration) | 561 | 442 |
| Threshold (highest distinct validation probability with recall ≥ 50%) | 0.098710 (`6928ca3d`) | **0.098075** (`b9dbc83d`) |
| Recall at the next higher distinct value | 0.4999 | 0.4999 |

D1_AgeRemoved's threshold is documented as **experimental**. It follows the approved rule but is not an approved
threshold.

## 2. Predictive performance: essentially unchanged

Table T2. Intervals are paired bootstrap intervals (2,000 resamples).

| Measure | D1 | D1_AgeRemoved | Difference (AR − D1) |
|---|---|---|---|
| CV ROC-AUC | 0.6849 ± 0.0040 | 0.6830 ± 0.0041 | −0.0019; AR better in 1 of 5 folds |
| CV PR-AUC | 0.1679 ± 0.0039 | 0.1667 ± 0.0037 | −0.0013; AR better in 1 of 5 folds |
| Validation ROC-AUC | 0.6915 (0.6840–0.6993) | 0.6896 (0.6823–0.6974) | −0.0019 (−0.0039 to +0.0001) |
| Validation PR-AUC | 0.1651 (0.1580–0.1728) | 0.1635 (0.1563–0.1712) | −0.0016 (−0.0037 to +0.0005) |
| Precision / recall / F1 | 0.156 / 0.500 / 0.238 | 0.156 / 0.500 / 0.238 | all within ±0.0001 |
| Specificity / share flagged | 0.7625 / 25.9% | 0.7624 / 25.9% | ±0.0001 |
| Brier score | 0.07132 | 0.07140 | +0.0001 (interval 0.0000 to 0.0001; negligible) |
| Calibration slope / intercept (validation) | 1.036 / −0.001 | 1.054 / −0.002 | both well calibrated overall |

**Reading.**
- The loss in ranking performance is very small: about 0.002 AUC, with an interval that just reaches zero.
- At the 50%-recall threshold, the two models flag the same number of people with the same precision.
- Overall calibration is equally good.
- **Most of what the age input contributed can be rebuilt from the other inputs.**

## 3. Fairness: the age disparity shrinks, but stays well outside the reference points

Tables T4–T5; figures F1–F2. Each model is at its own threshold. A change is reported only where the paired 95%
interval excludes 0.

| Attribute | Measure | D1 | D1_AgeRemoved | Change | Reading |
|---|---|---|---|---|---|
| Age band | DIR | 0.413 | **0.578** (0.556–0.600) | +0.165 (0.147 to 0.182) | smaller disparity; still outside ≥ 0.80 |
| Age band | EOD | 0.634 | **0.429** (0.396–0.477) | −0.205 (−0.247 to −0.146) | smaller disparity; still outside ≤ 0.10 |
| Gender | DIR | 0.867 | 0.864 | −0.003 (−0.008 to 0.002) | no clear change |
| Gender | EOD | 0.099 | 0.117 (0.095–0.143) | +0.017 (−0.001 to 0.030) | no clear change; point estimate now above 0.10 |
| Income type | DIR | 0.683 | 0.676 | −0.007 (−0.011 to −0.004) | slightly larger disparity |
| Income type | EOD | 0.424 | 0.435 | +0.010 (−0.007 to 0.028) | no clear change |

**Who gains and who loses** (validation; counts derived from the group rates in T5):

| Age band | Repayers flagged: D1 → AR | Repayers flagged, change | Defaulters caught: D1 → AR | Defaulters caught, change |
|---|---|---|---|---|
| <25 | 58.6% → 44.9% | about 295 fewer | 78.1% → 61.1% | about 49 fewer |
| 25–34 | 41.2% → 36.9% | about 560 fewer | 66.5% → 62.8% | about 58 fewer |
| 35–44 | 26.0% → 26.2% | no clear change | 53.1% → 53.8% | no clear change |
| 45–54 | 16.7% → 20.7% | about 530 more | 36.4% → 42.5% | about 60 more |
| 55+ | 4.9% → 7.2% | about 300 more | 14.8% → 20.0% | about 37 more |

Overall recall and the share flagged do not change. **The model redistributes errors across age bands rather than
reducing them.**
- Younger applicants who repay are flagged less often, but younger defaulters are missed more often.
- Older repayers are flagged more often, and older defaulters are caught more often.

## 4. Correlated features keep most of the age signal

Tables T6–T9; figures F3 and F5.

- **77% of D1's under-25 vs 55+ score gap remains** without the age input: 0.73 log-odds, against 0.95 for D1.
  The score still correlates with age: Spearman −0.33, against −0.43 for D1.
- **Years employed takes over most of the age effect.** In the exact SHAP decomposition of the under-25 vs 55+ gap:
  - years employed rises from 0.27 to 0.44 log-odds;
  - employment type rises from 0.01 to 0.05;
  - instalment ÷ loan stays similar (0.33 to 0.35).
- **Years employed is the strongest proxy because it moves with age.** Median tenure is 2.0 years under 25 against
  7.3 at 55+. Pensioners, 88% of whom are 55+, have no tenure at all. Its overall importance rises from 0.18 to
  0.23 mean |SHAP|.
- **Removing age moved the age signal into other inputs; it did not remove it.** This is association in Home
  Credit data, not a claim that tenure or age causes default.

## 5. Calibration within age bands is lost

Supplement table T10; figure F6.

| Age band | Observed default rate | D1: observed ÷ predicted (95% CI) | D1_AgeRemoved: observed ÷ predicted (95% CI) |
|---|---|---|---|
| <25 | 11.9% | 0.944 (0.843–1.045) | 1.067 (0.952–1.181) |
| 25–34 | 10.8% | 1.015 (0.969–1.063) | **1.091 (1.041–1.142)** under-predicted |
| 35–44 | 8.4% | 0.999 (0.952–1.049) | 1.000 (0.953–1.050) |
| 45–54 | 6.9% | 0.991 (0.932–1.050) | **0.911 (0.857–0.965)** over-predicted |
| 55+ | 5.2% | 1.001 (0.931–1.073) | **0.921 (0.857–0.989)** over-predicted |

**Calibration within age bands has broken.**
- D1 is calibrated within every age band.
- D1_AgeRemoved **under-states the risk of younger applicants** (25–34 clearly; under-25 in the same direction)
  and **over-states the risk of older applicants**.
- Calibration by gender and income type is unchanged (T10).

This is the trade-off described in the fairness investigation (Kleinberg et al., 2017). When base rates differ,
error-rate gaps can only narrow by giving up calibration within groups, or accuracy. Here the accuracy cost is
negligible, and **the price is paid in within-group calibration**.

## 6. What this means for the D1 closure decision (no recommendation)

**For D1_AgeRemoved**
- Its age disparity is clearly smaller: DIR 0.41 → 0.58, EOD 0.63 → 0.43, and under-25 repayers flagged 59% → 45%.
- Its predictive cost is negligible: about 0.002 AUC, with no change at the threshold.
- It no longer uses age directly, which is simpler to justify under the AICB fairness principle, and simpler to
  explain to applicants.
- Explanations still show the remaining inputs; none of them is age.

**Against, or cautions**
- **Still outside the reference points.** Age DIR and EOD remain far outside the reference points; this is a
  reduction, not a solution.
- **Errors move rather than shrink.** About 107 more younger defaulters are missed. About 830 more older repayers
  are flagged, and about 855 fewer younger repayers.
- **Within-age calibration is lost.** A displayed risk of, say, 10% means something different for a 28-year-old
  than for a 50-year-old. That matters if Lendisi shows probabilities to applicants.
- **The age signal is still there, under another name.** Most of it now runs through years employed. A reviewer
  could reasonably call this "fairness through unawareness" with a strong proxy.
- **Gender and income type do not improve:** gender EOD has no clear change, and the point estimate is now above
  0.10; income-type DIR is slightly worse.

**If adopted:**
- feature dictionary revision 3.2 (D1 inputs);
- a training-plan note (section 14);
- a decision on whether it replaces D1 in the single test run or is reported alongside it;
- all of this before T4.

Because it was chosen after viewing validation results, its validation figures carry selection optimism; only the
test run gives an unbiased check.

**If not adopted:** it remains documented evidence for Chapter 4. Removing age is not enough on its own, because
correlated inputs carry most of the signal, and it trades error-rate parity for calibration.

## Files (all in this folder)

| File | Content |
|---|---|
| `train_d1_age_removed.ipynb` | The experiment: search, final fit, threshold, comparison (30 checks) |
| `supplement_calibration_by_group.ipynb` | Calibration within groups, from saved predictions |
| `repay_v2_D1_AgeRemoved_model.json`, `repay_v2_D1_AgeRemoved_info.json` | Experimental model, settings, threshold and results |
| `ar_tuning.csv`, `ar_validation_predictions.parquet` | 150 search fits; validation predictions |
| `tables/T0`–`T10` | Tuning summary; thresholds; performance; calibration; fairness; group rates; score by age; SHAP gap decomposition; importance; SHAP by age; calibration by group |
| `figures/F1`–`F6` | Age-group rates; DIR/EOD; SHAP importance and age gap; calibration; score by age; calibration by age |
