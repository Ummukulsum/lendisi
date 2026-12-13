# Repayment model v2: development report (working draft)

**Working draft (12 Dec 2026).** This report is to be consolidated with the business and approval reports once all
three v2 models are complete. The figures are final; the wording and structure are not.

Status: **D1 closed on 12 Dec 2026, and tested once (T4, 12 Dec 2026). Not deployed.**
- The app still uses the v1 repayment model.
- D1 will be integrated with v2 as an **advisory** assessment, never an automatic decline (design spec;
  training plan revision 4).
- Experimental development is closed. Further changes are allowed only for an implementation defect, and nothing
  has been changed because of the test results.

**Reading this report.** Validation and test findings are reported **separately**, under their own labels.
- The validation findings are the ones on which D1 was chosen and closed. They stand as they were recorded.
- The test findings are the single, unbiased check that followed. Where the two differ, both are given.

## 1. Data

- **Source.** Home Credit Default Risk, `application_train.csv` (Kaggle, 2018), with bureau and instalment
  history for the research set-ups only. There are **307,511 applicants**, labelled 1 if they had payment
  difficulties on a loan that was granted.
- **Split.** One fixed stratified 60/20/20 split (seed 42), `repay_v2_split.json`:

  | Partition | Applicants | Defaulters | Default rate |
  |---|---|---|---|
  | Training | 184,506 | 14,895 | 8.07% |
  | Validation | 61,502 | 4,965 | 8.07% |
  | Test | 61,503 | 4,965 | 8.07% |

- **Roles of the partitions:**
  - training: 5-fold cross-validation and tuning;
  - validation: choosing between set-ups, the threshold, the category lines and the closure decision;
  - test: **scored once**, in T4, with frozen models.
- **Only granted loans** carry a repayment label, so the model learns from applicants a lender has already
  accepted (section 7).

## 2. Process

| Notebook | Data used | What it decided or showed | Checks |
|---|---|---|---|
| `preprocess_repayment.ipynb` | all (feature building only) | Feature table, groups, split and folds | 38 |
| `time_repay_v2.ipynb` (T1a) | train (fold 0) | Run time projected at 2.22 h, so all 30 configurations kept | — |
| `train_repayment_v2.ipynb` (T1b + T2) | train, validation | Search, selection, final fits, validation thresholds, calibration, fairness, SHAP | 80 |
| `fairness/fairness_investigation_repay_d1.ipynb` | validation | Where D1's fairness gaps come from | — |
| `threshold_analysis/threshold_analysis_repay_v2.ipynb` | validation | Approved thresholds kept for all six set-ups | — |
| `fairness/age_removed_experiment/train_d1_age_removed.ipynb` | train, validation | D1_AgeRemoved, a controlled mitigation experiment | 30 |
| `categories/repay_v2_categories.ipynb` (T2b) | train labels, validation | Advisory categories and reference distributions | 45 |
| `repay_v2_D1_closure_record.md` (T3) | — | D1 closed; artefacts frozen (SHA-256) | — |
| `test_repayment_v2.ipynb` (T4) | test (once) | Single test evaluation | **139** |

**Set-ups.**
- **D1** has 16 inputs that the Lendisi form can collect: age, years employed, children, loan type, three
  affordability ratios, employment type and education.
- Five research set-ups are never deployed:

  | Set-up | Inputs | Adds to D1 |
  |---|---|---|
  | R0 | 19 | External bureau scores EXT_SOURCE_1–3 (not available live) |
  | R1 | 29 | Bureau history |
  | R2 | 28 | Home Credit instalment history |
  | R3 | 41 | Both |
  | R4 | 21 | A bureau proxy for a self-reported question |

- **D1_AgeRemoved** is D1 without age. It is a separately labelled sensitivity analysis, not a seventh set-up.

## 3. Decisions and the evidence for each

All decision rules were written into the training plan **before** the results they apply to.

| Decision | Evidence |
|---|---|
| XGBoost; 30 configurations; 5 folds; early stopping on an applicant-level 10% | Training plan revision 3. T1a projected 2.22 h for all six set-ups |
| **D1: configuration 21, 561 trees** (depth 3, learning rate 0.08, column sample 0.7, λ 10) | Highest mean CV ROC-AUC, 0.6849 ± 0.0040; only the chosen configuration fell within the 0.0005 tie band |
| No monotone constraints on age, tenure or ratios | Decision of 11 Dec. The fitted shapes are plausible: risk falls steadily with age, and falls with tenure apart from a +0.03 log-odds step between the first two deciles |
| **Threshold 0.098710** (float32 `6928ca3d`) | Highest distinct validation probability with recall ≥ 50%. The re-chosen threshold ranged 0.0963–0.1014 across 2,000 bootstraps |
| **No recalibration** | Validation slope 1.036, intercept −0.0007; out-of-fold slope 1.006. The pre-stated step 2 rule was not met |
| **Advisory role, not a veto** (11 Dec) | The repayment model informs the applicant. The headline comes from the approval model, the DSR check and BNM card rules |
| **Categories Lower / Moderate / Elevated** (revision 4) | Lower/Moderate line *m* = training default rate, 8.073%. Elevated line = the threshold. Percentile ranks are research outputs only |
| **D1 primary; D1_AgeRemoved a sensitivity analysis** (closure, 12 Dec) | Decided on the first-priority criterion, calibration within age bands (section 6). The 0.002 AUC difference was not the basis |
| **No fairness mitigation applied** | Removing age narrowed the age gaps but did not close them, and it cost within-age calibration (section 6) |

## 4. Results for D1 (threshold 0.098710)

| Measure | CV, 5 folds | Validation | Test |
|---|---|---|---|
| ROC-AUC | 0.6849 ± 0.0040 | 0.6915 (0.6840–0.6993) | 0.6934 (0.6853–0.7012) |
| PR-AUC (base rate 0.081) | 0.1679 ± 0.0039 | 0.1651 (0.1580–0.1728) | 0.1693 (0.1619–0.1774) |
| Recall | — | 0.500 (by construction) | 0.507 (0.493–0.521) |
| Precision | — | 0.156 (0.151–0.161) | 0.160 (0.154–0.165) |
| F1 | — | 0.238 (0.230–0.245) | 0.243 (0.236–0.250) |
| Specificity | — | 0.763 | 0.766 |
| Share flagged (Elevated) | — | 25.9% | 25.6% |
| False alarms per default caught | — | 5.4 | 5.3 |
| Brier score (skill) | — | 0.0713 (0.039) | 0.0712 (0.041) |
| Calibration slope / intercept | — | 1.036 / −0.0007 | 1.051 / 0.004 |
| Observed ÷ predicted, overall | — | 1.00 | 1.004 (0.977–1.031) |

**Reading.** The test results confirm validation. Ranking and threshold metrics are equal to or slightly better
than on validation, and calibration remains close to ideal. The frozen threshold reached 50.7% recall on unseen data. Ranking performance is modest, and
precision is low at any useful recall. D1 should inform, not decide.

**All set-ups at their own frozen thresholds:**

| Model | Role | Validation ROC-AUC | Test ROC-AUC (95% CI) | Test Δ vs D1 (95% CI) | Test recall / precision |
|---|---|---|---|---|---|
| D1 | primary (closed) | 0.6915 | 0.6934 (0.6853–0.7012) | — | 0.507 / 0.160 |
| R0 | research | 0.7570 | 0.7608 (0.7536–0.7676) | +0.067 (+0.061 to +0.074) | 0.512 / 0.220 |
| R1 | research | 0.6950 | 0.6936 (0.6860–0.7011) | +0.000 (−0.002 to +0.002) | 0.494 / 0.160 |
| R2 | research | 0.7016 | 0.7009 (0.6933–0.7085) | +0.008 (+0.004 to +0.011) | 0.505 / 0.165 |
| R3 | research | 0.7050 | 0.7029 (0.6956–0.7104) | +0.009 (+0.006 to +0.013) | 0.494 / 0.166 |
| R4 | research | 0.6957 | 0.6949 (0.6873–0.7025) | +0.001 (−0.000 to +0.003) | 0.500 / 0.160 |
| D1_AgeRemoved | sensitivity (experimental) | 0.6896 | 0.6915 (0.6839–0.6992) | −0.002 (−0.004 to +0.000) | 0.504 / 0.159 |

**What the research set-ups show.**
- The external bureau scores (R0) are the only addition that changes performance materially.
- Bureau and instalment history (R1–R3) add little, at most +0.009.
- D1 deliberately excludes R0's scores because Lendisi applicants cannot supply them.

**v1's reported test results** (`model/training_report.txt`) are ROC-AUC 0.750, precision 0.236, recall 0.382,
F1 0.291 and 13.1% flagged at threshold 0.16. This is **not a paired comparison**: v1 differs from D1 in three
ways.
- It used a different test set.
- It used the external bureau scores. Its ROC-AUC is close to R0's, not D1's.
- It set its threshold by a different rule (max F1).

**Subgroups (test).**

| Subgroup | Applicants | Defaulters | ROC-AUC | Recall | Reading |
|---|---|---|---|---|---|
| Under 25 | 2,392 | 280 | 0.650 | 0.775 | |
| No bureau record | 8,776 | 890 | 0.705 | 0.598 | |
| Thin file | 478 | 37 | 0.686 | 0.378 (0.229–0.538) | Indicative only |

## 5. Fairness: validation and test

**Method.**
- The tool is fairlearn 0.14.
- "Not flagged" (not Elevated) is the favourable outcome within the repayment model only. In Lendisi, Elevated is
  a caution, not a decline.
- The reference points are DIR ≥ 0.80 (four-fifths rule) and EOD ≤ 0.10 (AIF360 tolerance). They are reference
  points, not proof of fairness.

| Attribute | Validation DIR (95% CI) | Validation EOD (95% CI) | Test DIR (95% CI) | Test EOD (95% CI) |
|---|---|---|---|---|
| Gender | 0.867 (0.858–0.876), within | 0.099 (0.090–0.126): **inconclusive**, the interval crosses 0.10 | 0.860 (0.851–0.869), within | **0.126 (0.100–0.154): outside** |
| Age band | 0.413 (0.393–0.433), outside | 0.634 (0.579–0.685), outside | 0.417 (0.396–0.437), outside | 0.654 (0.600–0.710), outside |
| Income type | 0.683 (0.677–0.689), outside | 0.424 (0.388–0.459), outside | 0.678 (0.672–0.684), outside | 0.474 (0.442–0.506), outside |

**Gender.** On validation, the gender EOD was inconclusive. On test, it is outside the reference point. Its
interval reaches the 0.10 boundary only at its lower edge. The validation finding is not withdrawn; the test
finding is added to it. Together they show that D1's error rates differ between women and men by about 0.10–0.13.

**Age and income type.** The disparities are substantial, and they appear on both partitions.

**Who is cautioned.** Elevated is the caution; Lower is the most reassuring category.

| Group | Validation | Test |
|---|---|---|
| Under-25s in Elevated | 61% | 60% |
| 55+ in Elevated | 5.4% | 5.0% |
| Under-25 **repayers** in Elevated | 58.6% | 58.0% |
| 55+ **defaulters** in Lower | 78.3% | 80.6% |
| Working / pensioners in Elevated | 35.6% / 5.7% | 35.6% / 5.0% |

Inputs exclude gender, but **men are placed in Elevated more often**: 32.8% against 21.9% for women on test.

## 6. Calibration within groups: validation and test

This was the first-priority criterion at closure. The figure shown is observed ÷ predicted default rate, where 1
means calibrated; 95% intervals are in brackets.

| Group | D1 validation | D1 test | D1_AgeRemoved validation | D1_AgeRemoved test |
|---|---|---|---|---|
| <25 | 0.944 (0.843–1.045) | 0.934 (0.837–1.033) | 1.067 (0.952–1.181) | 1.057 (0.947–1.171) |
| 25–34 | 1.015 (0.969–1.063) | 0.990 (0.945–1.036) | **1.091 (1.041–1.142)** | **1.066 (1.017–1.115)** |
| 35–44 | 0.999 (0.952–1.049) | 0.982 (0.932–1.029) | 1.000 (0.953–1.050) | 0.984 (0.934–1.031) |
| 45–54 | 0.991 (0.932–1.050) | 1.052 (0.990–1.117) | **0.911 (0.857–0.965)** | 0.968 (0.911–1.028) |
| 55+ | 1.001 (0.931–1.073) | 1.039 (0.967–1.111) | **0.921 (0.857–0.989)** | 0.955 (0.890–1.023) |
| Women | **0.922 (0.890–0.954)** | **0.926 (0.894–0.959)** | **0.919 (0.887–0.951)** | **0.924 (0.892–0.957)** |
| Men | **1.127 (1.080–1.169)** | **1.130 (1.085–1.174)** | **1.129 (1.084–1.172)** | **1.133 (1.088–1.176)** |
| Commercial associate / self-employed | 0.995 (0.940–1.049) | **0.930 (0.878–0.988)** | — | 0.932 (0.879–0.989) |
| Working | 1.002 | 1.030 (0.997–1.064) | — | 1.028 |
| State servant | 1.063 | 0.930 (0.816–1.043) | — | 0.931 |
| Pensioner | 0.963 | 1.030 (0.953–1.109) | — | 1.030 |

Bold marks an interval that excludes 1.

**Age.**
- D1 is calibrated within every age band on both partitions.
- D1_AgeRemoved under-predicts risk for 25–34-year-olds on both partitions.
- Its over-prediction for older applicants, clear on validation, is weaker on test, where those intervals
  include 1.

**Gender.** Both models over-predict women's risk and under-predict men's, consistently. The same displayed risk
therefore means more observed risk for a man.

**Commercial associates / self-employed (new on test).** D1 over-predicts their risk on test: 0.93, interval
0.88–0.99. On validation it was calibrated (0.995). This is disclosed as a test finding.

**How this fits with section 5.** Calibration within a group and equal error rates across groups are **different
properties**.
- D1 has the first for age: a category means a similar observed risk at every age.
- D1 does not have the second: who receives an Elevated caution differs greatly by age.
- When base rates differ, both cannot hold at once (Kleinberg et al., 2017).

## 7. Advisory categories (section 6B): validation and test

The frozen lines are: Lower, *p* < 8.073%; Moderate, 8.073% to 9.871%; Elevated, *p* ≥ 9.871%.

| Category | Validation share | Validation observed default (95% CI) | Test share | Test observed default (95% CI) | Test share of all defaulters |
|---|---|---|---|---|---|
| Lower | 63.8% | 4.8% (4.6–5.0) | 64.2% | 4.9% (4.7–5.1) | 38.9% |
| Moderate | 10.4% | 9.5% (8.8–10.2) | 10.2% | **8.3% (7.7–9.0)** | 10.5% |
| Elevated | 25.9% | 15.6% (15.1–16.1) | 25.6% | 16.0% (15.4–16.5) | 50.7% |

**Moderate.**
- On test, its observed default rate is 8.3%, and the interval dips below the 8.073% Lower/Moderate line.
- The band is under 2 percentage points wide on the probability scale. It does not reliably separate observed
  risk from the line below it.
- This confirms what revision 4 stated in advance: the categories are **descriptive research groupings, not
  reliable standalone risk boundaries**, and no boundary guarantees a default rate.
- Lower and Elevated stay clearly separated on both partitions.

**Within categories, by group (test).**

| Group | D1 Lower | D1 Elevated | D1_AgeRemoved Lower | D1_AgeRemoved Elevated |
|---|---|---|---|---|
| <25 | 5.4% | 15.0% | **7.1%** | 16.9% |
| 25–34 | 5.2% | 16.4% | 5.4% | 17.1% |
| 35–44 | 4.7% | 15.6% | 4.8% | 15.7% |
| 45–54 | 4.9% | 16.8% | 4.6% | 15.3% |
| 55+ | 4.8% | 13.1% | 4.6% | **11.8%** |
| Women / men | 4.5% / 5.7% | 14.5% / 17.9% | 4.5% / 5.6% | 14.4% / 17.9% |

- **D1:** "Lower" carries a similar observed risk at every age, 4.7–5.4% on test and 4.6–5.6% on validation.
- **D1_AgeRemoved:** "Lower" carries 7.1% for under-25s against 4.6% at 55+.
- **Both models:** within each category, men default more often than women.

**Percentile reference (research only; never shown to applicants).** Test predictions fell into each
validation-reference decile within 10% ± 0.22 percentage points for D1 (± 0.42 for D1_AgeRemoved). The frozen
references therefore remained representative on test.

## 8. D1_AgeRemoved: the sensitivity analysis

| | Validation | Test |
|---|---|---|
| ROC-AUC vs D1 | −0.0019 (−0.0039 to +0.0001) | −0.0019 (−0.0039 to +0.0002) |
| Age DIR (D1 → AR) | 0.413 → 0.578 | 0.417 → 0.571 |
| Age EOD (D1 → AR) | 0.634 → 0.429 | 0.654 → 0.515 |
| Under-25 repayers in Elevated (D1 → AR) | 58.6% → 44.9% | 58.0% → 44.5% |
| Gender EOD | 0.117 | 0.132 (0.105–0.160) |
| Income-type DIR change vs D1 | −0.007 (worse) | −0.006 (−0.010 to −0.003; worse) |
| Within-age calibration | Lost: 25–34 under-predicted; 45+ over-predicted | 25–34 still under-predicted; 45+ intervals now include 1 |

**What the sensitivity analysis shows.**
- On both partitions, removing age narrows the age disparities but leaves them far outside the reference points.
- Correlated inputs, mainly years employed, carried 77% of the age-related score gap on validation.
- The test results do not provide a reason to replace D1. Under the plan, they could not have done so in any case.
- D1_AgeRemoved was devised after D1's validation results were seen, so its validation figures carry selection
  optimism.

## 9. Limitations

- **Data population.** Home Credit borrowers from an international lender, not Malaysian applicants. All rates,
  categories and fairness findings describe that population. No real-world validity in Malaysia is claimed.
- **Selection.** Labels exist only for granted loans, so the model has not learned from applicants who were
  refused.
- **Modest signal.** ROC-AUC is about 0.69. At 50% recall, precision is about 0.16: roughly 5 repayers are
  cautioned for every defaulter caught.
- **Fairness is not claimed.** The record is set out in sections 5 and 6:
  - substantial age and income-type disparities in who is cautioned;
  - gender EOD inconclusive on validation and outside the reference point on test;
  - gender miscalibration;
  - over-prediction for commercial associates on test.

  No mitigation was applied. The model must not be described as having passed fairness testing.
- **Advisory only.** The repayment assessment informs the applicant and never declines on its own. It is not a
  lending decision and not a guarantee of repayment.
- **Categories.** These are research-defined relative groupings. Moderate is narrow, and on test it does not
  reliably separate from Lower.
- **Small groups.** Under-25s (about 2,400 per partition) and especially thin-file applicants (478, with 37
  defaulters) give wide intervals.

## 10. Run record and integrity

- **T4:** 12 Dec 2026, 16:19–16:24, on LAPTOP-R3CTUN5K (Python 3.12.4, xgboost 3.3.0, scikit-learn 1.9.0).
  - **139 checks passed.** It was a single run, with no repeat (`test/repay_v2_test_started.json`,
    `test/repay_v2_test_summary.json`).
  - Before the test partition was loaded:
    - the SHA-256 of 26 frozen artefacts and data files matched the closure record;
    - the frozen models reproduced the saved validation predictions **exactly** (difference 0) for all seven
      models, with identical flags and categories.
  - The same fingerprints matched again at the end of the run.
  - **Nothing was fitted, tuned, re-chosen or recalibrated.** No threshold, category line or percentile reference
    was computed from test data. D1 is unchanged, and no change was made because of the test results.
- **Outputs:** `model/v2/test/`, comprising the predictions, tables `T4_1`–`T4_12` and figures `T4_F1`–`T4_F3`.

## 11. Integration (not started)

Following the advisory design spec, integration happens with v2 only. v1 stays live and unmodified until then.

| Item | State |
|---|---|
| Frozen D1 artefacts: model, info, categories, reference | Done (closure record) |
| Live input preparation (`repay_features.prepare`) | Written; instalment calculation still open (decision 9) |
| Advisory result panel, with the category as headline and the score under details | Specified, not built |
| Model card and fairness wording updated with the test findings in this report | To do at integration |
| Approval model v2 (the headline now rests on it) | Not started |
