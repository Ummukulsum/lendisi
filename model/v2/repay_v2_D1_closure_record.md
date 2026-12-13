# Repayment v2 · D1 closure record (T3)

Date drafted: 12 Dec 2026. **Status: ACCEPTED. D1 CLOSED on 12 Dec 2026 (16:09 SGT)**, by your written acceptance (recorded
below).
- D1's model, threshold, categories and reference distribution are now **frozen**, as training plan revision 4,
  section 10, sets out.
- At closure, every artefact in the frozen-artefact table was re-checked on your laptop, and all SHA-256 values
  matched.
- The test run (T4) needs your **separate** approval after closure.

**Evidence base, all validation-only:**
- T2 (run `d3450ef0ae8ea82a`, 80 checks);
- the fairness investigation (`model/v2/fairness/`);
- the threshold analysis (`model/v2/threshold_analysis/`);
- the D1_AgeRemoved experiment (run `86f6dee773c824b7`, 30 checks);
- T2b (run `d001319f1b4848d2`, 45 checks).

The test partition has not been loaded at any point.

---

## Summary of proposed closure decisions

| Decision | Proposed |
|---|---|
| Primary repayment model | **D1** |
| D1_AgeRemoved | Fairness **sensitivity experiment**, not a replacement and not a seventh set-up |
| Recalibration | **Not required**: the step 2 rule was not met |
| Fairness mitigation | **None applied** to D1 |
| Role in Lendisi | **Advisory**, never an automatic decline (v2 integration only) |
| Category labels | **Lower / Moderate / Elevated** predicted risk |
| Applicant-facing headline | The **category**; the repayment score under "details" |
| Percentile ranks | **Research outputs only** |
| T4 scope | All six frozen set-ups, plus D1_AgeRemoved as a separately labelled sensitivity row |
| T4 category tables (section 6B) | **D1:** full. **D1_AgeRemoved:** separately labelled sensitivity evaluation. **R0–R4:** none. They keep their existing predictive, calibration, fairness and subgroup evaluations, with no categories, no reference distributions and no applicant-facing interpretation |

---

## Item 1 · Configuration and number of trees

- **Configuration #21**:
  - max depth 3;
  - learning rate 0.08;
  - min child weight 1;
  - subsample 1.0;
  - column sample 0.7;
  - λ 10;
  - γ 0.
- **561 trees.** This is the median best iteration + 1, following the approved rule.
- **CV ROC-AUC 0.6849 ± 0.0040** and CV PR-AUC 0.1679 ± 0.0039, across 5 saved folds.
- It was chosen by the pre-stated rule: the highest mean CV ROC-AUC, with ties within 0.0005 going to fewer trees.
  Only the chosen configuration was within the tie band.

## Item 2 · Threshold and validation performance

| Measure | Value (95% bootstrap interval) |
|---|---|
| Threshold *t* (float32 `6928ca3d`) | **0.098710**. Re-chosen thresholds across bootstrap resamples range from 0.0963 to 0.1014 |
| Recall | 0.500 (0.486–0.514) |
| Precision | 0.156 (0.151–0.161) |
| F1 | 0.238 (0.230–0.245) |
| Specificity | 0.763 |
| Share flagged (Elevated) | 25.9% |
| False alarms per default caught | 5.4 |
| ROC-AUC / PR-AUC | 0.6915 (0.6840–0.6993) / 0.1651 (0.1580–0.1728) |

**Reading.** Validation recall is 50% by construction. Only the test run gives an unbiased estimate. *t* is the
Elevated line in an advisory role, not a decline.

## Item 3 · Calibration

| | Slope | Intercept | Mean predicted vs observed | Brier (skill) |
|---|---|---|---|---|
| Validation | 1.036 | −0.0007 | 8.08% vs 8.07% | 0.0713 (0.039) |
| Out-of-fold (training) | 1.006 | 0.0004 | 8.07% vs 8.07% | 0.0714 (0.038) |

**Step 2 rule: not met.** No departure was found on validation or out-of-fold, so **no recalibration is proposed**.
D1's probabilities are described as they are: well calibrated overall on Home Credit validation data.

**Calibration within groups** (observed ÷ predicted, with 95% intervals):

| Group | Observed ÷ predicted (95% interval) |
|---|---|
| Age <25 | 0.94 (0.84–1.04) |
| Age 25–34 | 1.02 (0.97–1.06) |
| Age 35–44 | 1.00 (0.95–1.05) |
| Age 45–54 | 0.99 (0.93–1.05) |
| Age 55+ | 1.00 (0.93–1.07) |
| Women | **0.92** (0.89–0.95): risk over-predicted |
| Men | **1.13** (1.08–1.17): risk under-predicted |
| Working | 1.00 |
| Commercial associate / self-employed | 1.00 |
| State servant | 1.06 |
| Pensioner | 0.96 |

- **Age and income type:** every interval includes 1.
- **Gender:** both intervals exclude 1.

## Item 4 · Fairness wording (proposed text for the report and model card)

> D1's fairness was evaluated on validation data with fairlearn 0.14, treating "not flagged" (not Elevated) as the
> favourable outcome. The reference points DIR ≥ 0.80 (four-fifths rule) and EOD ≤ 0.10 (AIF360 tolerance) are
> reported as reference points only; meeting or missing them is not proof of fairness or unfairness.
>
> **Gender** (inputs exclude gender): DIR 0.867 (0.858–0.876), within the reference point; EOD 0.099
> (0.090–0.126), an interval that crosses 0.10, so the result is inconclusive. Predictions are miscalibrated by
> gender: women's risk is over-predicted (observed ÷ predicted 0.92) and men's under-predicted (1.13), so the same
> risk category corresponds to higher observed default for men (Lower: 5.7% vs 4.4%; Elevated: 17.2% vs 14.4%).
>
> **Age**: DIR 0.413 and EOD 0.634, far outside both reference points. 61% of applicants under 25 are placed in
> Elevated against 5% of those 55 and over; 59% of under-25s who repaid were placed in Elevated, while 78% of
> defaulters aged 55 and over were placed in Lower. D1 uses age directly as an input. Its predictions are
> calibrated within every age band, so a category means a similar observed risk at every age; the disparity
> reflects different observed default rates by age in the Home Credit data (11.9% under 25 against 5.2% at 55+).
>
> **Income type**: DIR 0.683 and EOD 0.424, outside both reference points; pensioners are rarely placed in
> Elevated (5.7%) against 35.6% of working applicants.
>
> **No mitigation was applied.** A controlled experiment removing age (D1_AgeRemoved) narrowed the age gaps (DIR
> 0.578, EOD 0.429) but left them well outside the reference points, because correlated inputs, mainly years
> employed, carried 77% of the age-related score gap; it also lost calibration within age bands. These are
> associations in Home Credit data, not causal claims, and the data describe Home Credit borrowers, not Malaysian
> applicants.

The wording never says that fairness "passed".

## Item 5 · Plausibility of the fitted age and tenure shapes

No monotone constraints were applied, following the approved decision. The shapes come from mean SHAP by decile on
validation (log-odds; positive means higher predicted risk).

| Input | Fitted shape | Assessment |
|---|---|---|
| **Age** | Falls steadily: +0.17 (21–28), +0.16, +0.13, +0.06, +0.01, −0.01, −0.08, −0.17, −0.23, −0.27 (60–69) | **Plausible.** Monotone without being constrained, and consistent with the EDA's falling default rate with age |
| **Years employed** | +0.24 (under 0.9 years), **+0.27 (0.9–1.6)**, +0.22, +0.15, +0.09, −0.01, −0.08, −0.16, −0.30, −0.46 (over 14.6). Not applicable (pensioners / not working): −0.08 | **Plausible.** Risk falls with tenure. The small rise from the first to the second bin (+0.03) is minor and not acted on. The not-applicable value sits near the average, as expected for a mostly pensioner group |

**Proposed:** both shapes are accepted as plausible.

## Item 6 · The candidate (revision 4)

**Proposed: D1 is the primary repayment model.** It is judged in your priority order for the advisory role:

| Priority | D1 | D1_AgeRemoved (experimental) |
|---|---|---|
| 1. Calibration within groups | Calibrated in every age band; a category means similar risk at every age | Loses within-age calibration (25–34: 1.09; 45–54: 0.91; 55+: 0.92); "Lower" carries 6.7% observed default under 25 against 4.4% at 55+ |
| 2. Fairness gaps | Age DIR 0.41 / EOD 0.63 | Age DIR 0.58 / EOD 0.43: smaller, still far outside; gender no clearer; income-type DIR slightly worse |
| 3. Explainability | Age shown as a fixed factor | Years employed carries most of the age signal, also as a fixed factor |
| 4. Performance | ROC-AUC 0.6915 | 0.6896 (difference −0.002; interval reaches 0) |

**Basis.** The deciding criterion is priority 1. The difference in performance is within noise and is not the basis
for the choice.

**D1_AgeRemoved** is kept as a fairness sensitivity experiment. It was devised after viewing D1's validation
results, so its validation figures carry selection optimism. This is stated wherever it appears.

## Item 7 · Category results (revision 4, section 6B)

The boundaries are frozen on acceptance.

| Category | Rule | Share of applicants | Observed default rate (95% CI) | Share of all defaulters |
|---|---|---|---|---|
| Lower | *p* < 0.080729 (*m*, training rate; `4a55a53d`) | 63.8% | 4.8% (4.6–5.0) | 37.8% |
| Moderate | 0.080729 ≤ *p* < 0.098710 | 10.4% | 9.5% (8.8–10.2) | 12.2% |
| Elevated | *p* ≥ 0.098710 (*t*; `6928ca3d`) | 25.9% | 15.6% (15.1–16.1) | 50.0% |

**Disclosure wording.** The categories are research-defined relative categories describing Home Credit borrowers.
They are not financial risk standards, and they guarantee no default rate for any applicant. The age and gender
findings in item 4 apply.

**Display.** The category is the headline. The repayment score (100 × predicted probability of repayment) sits under
"details", described as a model estimate, not a guarantee. Percentile ranks are not shown.

---

## Frozen artefacts on acceptance (SHA-256, as on your laptop on 12 Dec 2026)

| File | SHA-256 |
|---|---|
| `repay_v2_D1_model.json` | `9a553809c1d2003ebfacf7383b8ffbaecd4e4495f9d627ac5235080f0576029f` |
| `repay_v2_D1_info.json` | `297ef9faea3c97e05263993eb1dd083a17cc07d5f906d82fe09ea12daca97af7` |
| `categories/repay_v2_D1_categories.json` | `bf1937953b3de9c6822c23d4070841a3d862f901611229b1769736e33f62d78d` |
| `categories/repay_v2_D1_reference.npy` | `14ed4d71996477737aeb5454ae91ca1f8c95f0ca841430e274f00ae98a6a6658` |
| `repay_features.py` | `8fae70792d630d817664f0d213a5b298be4721cb1fbe8a0c450e34434ce67f56` |
| `repay_train_utils.py` | `57a4582501f201584ffaa2ee71c21c2c7e4c4eee487ffe080e5f8a53130b30dd` |
| `repay_feature_dictionary.md` (revision 3.1) | `a7867b4ec779a3dff149efc64f6beeeb8aec9832da18e1ebc2c184bb6a06d523` |
| *Sensitivity row:* `fairness/age_removed_experiment/repay_v2_D1_AgeRemoved_model.json` | `e762c4860cf3660177bfb287c6f7be410438c286a5a84e6282a41417cae58aef` |
| *Sensitivity row:* `fairness/age_removed_experiment/repay_v2_D1_AgeRemoved_info.json` | `e912ba900ad4ac448890173305ef062e990e9fb1e989a91343adbad767e1717d` |
| *Sensitivity row:* `categories/repay_v2_D1_AgeRemoved_categories.json` | `1ae0a9d25e5644700d51d0d3ca398dbcb482d45b19b31f4e925c28ef11915582` |
| *Sensitivity row:* `categories/repay_v2_D1_AgeRemoved_reference.npy` | `528f1aad9b6712cb3b5203660f9701affaa371ea12a7b10207820790fa1a9f69` |

The T4 notebook checks every one of these before scoring. The five research set-ups (R0–R4) are frozen as saved
in T2.

---

## Your acceptance

Your written acceptance, 12 Dec 2026, 16:09 SGT:

> "I give written aceeptance of the closure decision"

It is recorded as acceptance of the closure decision as set out in this record:

- [x] Items 1–5 accepted as written
- [x] Item 6: D1 is the primary model; D1_AgeRemoved is a sensitivity experiment
- [x] Item 7: category boundaries and disclosure wording accepted
- [x] D1 closed on: 12 Dec 2026

**Frozen-artefact check at closure:** all 11 SHA-256 values in the table above matched the files on your laptop.

**From now on:**
- Any change to a frozen artefact reopens closure and needs a written reason.
- No change may be prompted by test results (plan section 11).

**T4 is not approved by this record.** It needs a separate instruction from you.
