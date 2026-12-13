# Approval model v2: development report (working draft)

**Working draft (13 Dec 2026).** This report is to be consolidated with the business and repayment reports once all
three v2 models are complete. The figures are taken from the saved output files (listed in section 10); the
wording and structure are not final and are pending your review. **Revision 2 (13 Dec 2026):** your review
corrections applied (client-weighted AUC wording, card age EOD classification, calibration wording, "deployment
candidate", EOD definition, two neutral restatements, external-validity paragraph). **Revision 3 (13 Dec
2026):** final wording refinements from your second review (age-gap comparison, precision against base rate,
decision-year calibration, three restatements). Three final consistency edits (sections 4.2, 6.3, 10). Card
fairness labels aligned with the consolidated report's interval rule (sections 3, 4.5, 5.4, 6.4). No figure
changed. **Approved for consolidation; approval v2 reporting frozen.**

Status: **cash_D and card_D closed on 13 Dec 2026 (13:37), and tested once (T4, 13 Dec 2026, 13:43–14:04). Not
deployed.**
- The app still uses the v1 approval model.
- Modelling is closed. Further changes are allowed only for an implementation defect. **Nothing has been changed
  because of the test results.**
- Integrating the models into the app is a separate, later stage. It does not reopen or change the frozen models
  (section 11).

**Reading this report.** Validation findings (section 4) and test findings (section 5) are reported **separately**,
under their own labels.
- The validation findings are the ones on which the models were chosen, their lines set and the models closed.
  They stand as recorded.
- The test findings are the single, independent check that followed. Where the two differ, both are given.

**The four findings to read first**
1. **The cash model produces substantially less favourable outcomes for younger applicants, on validation and on
   test.** Under-25s receive a favourable
   result about 54% of the time, against about 73–74% for applicants aged 55 and over. Age DIR is 0.727 on both
   partitions, outside the 0.80 reference point, and age EOD is outside the 0.10 reference point on both (0.209,
   then 0.180). Lendisi targets young adults, so this is the most serious limitation of the approval model
   (section 6.3).
2. **The card model discriminates weakly:** AUC 0.624 on validation, 0.625 on test.
3. **The cash model depends mainly on loan term, not on affordability** (section 4.4).
4. **Neither model is production-ready.** Both reproduce past lender decisions, including any bias in them
   (section 1).

---

## 1. Purpose and scope

- **What the models predict.** Whether **Home Credit's lenders refused or approved** a past application
  (`REFUSED` = 1 / 0), from information similar to what the Lendisi form collects.
- **What they do not predict.**
  - They are not a measure of objective creditworthiness or of real risk.
  - They are not a guarantee, or an estimate, of the applicant's chance of approval at any real lender today.
- **What a good result means.** A high AUC shows that past decisions can be reproduced, including undocumented
  and possibly biased refusal reasons. It does not show that those decisions were appropriate or fair (training
  plan, section 1).
- **Two products, two models.** Cash loans (`cash_D`) and credit cards (`card_D`) are modelled separately
  (specification A1).
- **In Lendisi**, the approval model would set the headline wording: "favourable" or "less likely", never
  "approved" or "declined" (advisory design specification).

## 2. Data

**Source.** Home Credit `previous_application.csv`, joined to the applicant's profile in `application_train.csv`.
The specification (`approval_feature_dictionary.md`, revision 2, approved 12 Dec 2026) defines every step.

| Step | Applications | Clients |
|---|---|---|
| All previous applications | 1,670,214 | 338,857 |
| Decided (Approved / Refused) cash or revolving applications | 625,773 | |
| In scope: a requested amount, instalment and term recorded | 594,626 | 207,775 |
| Excluded: no `application_train` profile (O1) | −90,807 | −30,511 |
| **Modelling population** | **503,819** | **177,264** |

**Datasets:**

| Dataset | Applications | Clients | Refused | Role |
|---|---|---|---|---|
| Cash | 383,431 | 146,953 | 30.5% | primary |
| Card, genuine requested limits | 71,675 | 56,986 | 40.1% | primary (O6 (b)) |
| Card, substituted limits (`AMT_APPLICATION` = 0) | 48,713 | 42,888 | 21.3% | sensitivity and research only |

**Split.** The frozen repayment client-level split (60/20/20, seed 42) and its five folds were reused. All of a
client's applications are in one partition and one fold.

| Partition | Cash applications (clients; refused) | Card applications (clients; refused) |
|---|---|---|
| Train | 229,841 (88,161; 30.46%) | 43,061 (34,254; 40.03%) |
| Validation | 76,667 (29,373; 30.99%) | 14,404 (11,437; 40.27%) |
| Test | 76,923 (29,419; 30.27%) | 14,210 (11,295; 40.20%) |

**Data limitations that shape every result:**
- **Retrospective profile.** Income, employment type, education and children come from the client's *later*
  `application_train` record, not from the time of each past decision. Age and job tenure are wound back to the
  decision date.
- **Decision year.** Refusal rates differ strongly by how long ago the decision was made. Cash refusals spike in
  the most recent year (51.9%, against 22.1% for older years); card refusals rise the further back the decision
  (33% → 47% → 66%). The decision year is never an input.
- **Several applications per client.** Cash averages 2.6 applications per client in training, cards 1.3.
  Everything that resamples or splits does so by client.

## 3. Method

**Feature sets.**

| Set | Cash inputs | Card inputs | Role |
|---|---|---|---|
| **D** | 14: loan ÷ income, loan term, age, years employed, children, employment type (5), education (4) | 13: as cash, without term | **the only candidate for integration into the Lendisi academic prototype** |
| R0 | D + external scores 1–3 | D + external scores 1–3 | research reference (unavailable to Lendisi) |
| DT | term, age, tenure, log requested amount | age, tenure, log requested amount | research reference (decision-time inputs only) |

- Integration into the Lendisi academic prototype is **not** production deployment, and it is not validation for
  real lending decisions.
- Gender is never an input; it is used only for fairness evaluation.
- No monotone constraints.
- Loan ÷ income is clipped at its 1st/99th training percentiles (P5).

**Set-ups** (training plan revision 2.2, approved 12 Dec 2026):

| Set-up | Role |
|---|---|
| cash_D, card_D | primary models |
| cash_D_YB1 | sensitivity: trained without the most recent decision year |
| card_D_SUB | sensitivity: trained with substituted-limit rows added |
| cash_R0, card_R0, cash_DT, card_DT | research references |

A card decision-year model was proposed (P2) and **rejected**.

**Tuning.**
- Random search: 30 configurations, the same for every set-up, × 5 client-level folds, on the training partition
  only.
- Early stopping on a 10% client-level hold-out.
- Selection by mean CV ROC-AUC, then the fewest trees within 0.0005.
- The final fit uses the median best number of trees.

**The approval line (P4).** One line per product. It marks "less likely" for the same share of validation
applications as the product's **training** refusal rate (cash 30.46%, card 40.03%). It is a methodological
convention, not an economically optimised threshold.

**Evaluation.**
- Every interval is a **client-level** bootstrap (2,000 replicates, seed 42).
- Fairness metrics use only groups with at least 1,000 validation applications. That list was frozen for the test
  run.
- **Fairness metrics** (implemented in `repay_train_utils.dir_eod`, shared by all three v2 models). The positive
  class is a refusal, and the prediction is being marked "less likely":
  - **DIR, disparate impact ratio:** the lowest group's favourable rate ÷ the highest group's favourable rate,
    where favourable = not marked "less likely". This equals fairlearn's `demographic_parity_ratio` on the
    favourable outcome. Reference point: ≥ 0.80 (four-fifths rule, 29 CFR 1607.4(D)).
  - **EOD, equalized odds difference:** the larger of two ranges across groups, the range of true-positive rates
    (refusals marked "less likely") and the range of false-positive rates (approved applications marked "less
    likely"). This equals fairlearn's `equalized_odds_difference`. It is **not** the equal opportunity difference,
    which uses true-positive rates only. Reference point: ≤ 0.10, the tolerance used in the AIF360 toolkit's
    guidance for difference metrics, adopted here as an evaluation convention.
  - In this report, EOD always means the equalized odds difference.
- Results are described as "within" or "outside" a reference point, never as "passed" or "fair". When the 95%
  interval crosses the reference point, the result is reported as **inconclusive**, whichever side the point
  estimate falls on.

**Frozen configurations:**

| Set-up | Configuration | Trees | CV ROC-AUC (SD) |
|---|---|---|---|
| **cash_D** | #2 | 126 | 0.6921 (0.0035) |
| **card_D** | #26 | 213 | 0.6211 (0.0081) |
| cash_D_YB1 | #18 | 11 | 0.6839 (0.0040) |
| card_D_SUB | #19 | 97 | 0.5984 (0.0079) |
| cash_R0 / card_R0 | #19 / #27 | 161 / 179 | 0.7149 / 0.6485 |
| cash_DT / card_DT | #15 / #20 | 122 / 133 | 0.7008 / 0.6572 |

Lines frozen at closure: **cash_D 0.338721** (float32 `d86cad3e`); **card_D 0.447147** (`70f0e43e`).

---

## 4. Validation results (T2, 13 Dec 2026: the basis for selection and closure)

### 4.1 Performance

| | ROC-AUC (95% CI) | PR-AUC | Brier skill | Client-weighted ROC-AUC |
|---|---|---|---|---|
| **cash_D** | 0.690 (0.684–0.695) | 0.518 | 0.109 | 0.665 |
| **card_D** | 0.624 (0.615–0.635) | 0.510 | 0.046 | 0.605 |

**At the line:**

| | Share marked "less likely" | Refusals caught | Precision | Specificity | Wrongly marked per refusal caught |
|---|---|---|---|---|---|
| cash_D | 30.46% | 0.501 | 0.510 | 0.784 | 0.96 |
| card_D | 40.03% | 0.500 | 0.503 | 0.667 | 0.99 |

For every refused application the line marks correctly, about **one application the lender approved is also
marked "less likely"**.

Client-weighted AUC is lower than per-application AUC for both products. This indicates that the measured
discrimination is less favourable when clients receive equal weight rather than applications. The difference
suggests that clients with multiple applications influence the application-weighted result more heavily. It does
not, by itself, establish performance differences between repeat and one-time applicants.

### 4.2 Calibration

- **Overall calibration metrics are close to their ideal values on the validation partition:**
  - cash_D intercept 0.030, slope 0.989;
  - card_D intercept 0.008, slope 1.019.
- The recalibration rule was not met, so no recalibration was made.
- **By decision year, calibration diverges:**
  - cash_D under-predicts recent decisions (0.380 predicted vs 0.519 observed) and over-predicts older ones (0.274
    vs 0.227);
  - card_D does the reverse (recent 0.381 vs 0.332; older 0.432 vs 0.515).

### 4.3 Sensitivity and research references

| Set-up | ΔROC-AUC vs D (95% CI) | Folds beating D |
|---|---|---|
| cash_D_YB1 | −0.007 (−0.009 to −0.005) | 0 / 5 |
| card_D_SUB | −0.033 (−0.041 to −0.025) | 0 / 5 |
| cash_R0 | +0.025 (+0.021 to +0.028) | 5 / 5 |
| card_R0 | +0.030 (+0.023 to +0.038) | 5 / 5 |
| cash_DT | +0.011 (+0.009 to +0.013) | 5 / 5 |
| card_DT | +0.035 (+0.027 to +0.042) | 5 / 5 |

- **cash_D_YB1.** Leaving recent-year records out of fitting does not help. On older decisions both models score
  0.636, and over the full population YB1 is worse. Its 11 trees reflect early stopping on all applications, so it
  is not independent of recent-year information.
- **card_D_SUB.** Adding substituted-limit rows makes the model worse on genuine requests, which supports the
  approved decision O6 (b). On the substituted rows themselves, card_D scores 0.518.
- **DT and R0** are discussed in section 6.6.

### 4.4 What the models learned (SHAP, 10,000 validation applications)

| | Mean absolute SHAP |
|---|---|
| cash_D | **loan term 0.576**; age 0.134; tenure 0.089; loan ÷ income 0.049; employment type 0.035; children 0.021; education 0.014 |
| card_D | **loan ÷ income 0.348**; age 0.116; tenure 0.088; children 0.042; employment type 0.041; education 0.019 |

- **cash_D: loan term dominates.**
  - Twelve-month terms push towards "favourable" (mean SHAP about −0.70).
  - Terms of 48–60 months push strongly towards "less likely" (+0.4 to +1.4).
- **cash_D: loan ÷ income is small and not monotone.** Predicted refusal *falls* as the ratio rises from about 1.5
  to 4, and rises only above about 6. That is not a plausible affordability relationship.
- **card_D: loan ÷ income behaves plausibly up to about 1.2.** Refusal rises with the ratio, then flattens.
- **Age, both products:** younger applicants push towards "less likely". For cards, the 55+ group moves back
  towards "less likely".
- The shapes are the same for recent and older decisions.

### 4.5 Fairness (validation)

| | Attribute | DIR (95% CI) | vs 0.80 | EOD (95% CI) | vs 0.10 |
|---|---|---|---|---|---|
| cash_D | Gender | 0.985 (0.969–0.999) | within | 0.008 (0.003–0.030) | within |
| cash_D | **Age** | **0.727 (0.684–0.770)** | **outside** | **0.209 (0.178–0.239)** | **outside** |
| cash_D | Employment | 0.834 (0.821–0.848) | within | 0.130 (0.106–0.155) | outside |
| card_D | Gender | 0.925 (0.897–0.956) | within | 0.074 (0.042–0.109) | inconclusive: interval crosses 0.10 |
| card_D | Age (25+ only) | 0.829 (0.786–0.869) | within | 0.157 (0.109–0.210) | outside |
| card_D | Employment | 0.780 (0.735–0.823) | inconclusive: interval crosses 0.80 | 0.196 (0.146–0.248) | outside |

**Groups behind the gaps** (share favourable, with base refusal rate in brackets):
- **cash_D, age:** <25 53.3% (37.4%) · 25–34 64.5% · 35–44 69.9% · 45–54 70.8% · 55+ 73.4% (28.7%).
- **card_D, employment:** Pensioner 51.2% (37.8%) · Working 59.7% · Commercial associate / self-employed 65.6%
  (40.9%).

**Below the 1,000-application minimum,** reported descriptively and not in DIR or EOD:
- card <25: 792 applications, 46.6% favourable;
- card State servant: 877 applications, 59.3% favourable.

---

## 5. Independent test results (T4, 13 Dec 2026: single run, frozen models and lines)

The run passed 110 checks. Before reading the test partition, it reproduced the saved validation predictions
exactly from the frozen files. It used the frozen lines and the frozen fairness group list. Nothing was fitted or
re-chosen.

### 5.1 Performance

| | Test applications (refused) | ROC-AUC (95% CI) | PR-AUC | Brier skill | Client-weighted ROC-AUC |
|---|---|---|---|---|---|
| **cash_D** | 76,923 (30.3%) | 0.693 (0.687–0.699) | 0.515 | 0.112 | 0.673 |
| **card_D** | 14,210 (40.2%) | 0.625 (0.613–0.635) | 0.509 | 0.045 | 0.612 |

**At the frozen line:**

| | Share marked "less likely" | Refusals caught | Precision | Specificity | Wrongly marked per refusal caught |
|---|---|---|---|---|---|
| cash_D | 30.3% | 0.502 | 0.502 | 0.784 | 0.99 |
| card_D | 40.1% | 0.505 | 0.506 | 0.668 | 0.98 |

### 5.2 Calibration

- **Overall:** cash_D intercept −0.001, slope 1.006; card_D 0.010 / 1.018.
- **By decision year,** the validation pattern repeats:
  - cash_D recent 0.380 predicted vs 0.516 observed; older 0.272 vs 0.218;
  - card_D recent 0.380 vs 0.334; older 0.430 vs 0.504.

### 5.3 Sensitivity and research references

| Set-up | Test ΔROC-AUC vs D (95% CI) | Validation Δ |
|---|---|---|
| cash_D_YB1 | −0.007 (−0.009 to −0.005) | −0.007 |
| card_D_SUB | −0.026 (−0.034 to −0.019) | −0.033 |
| cash_R0 | +0.025 (+0.021 to +0.028) | +0.025 |
| card_R0 | +0.024 (+0.015 to +0.033) | +0.030 |
| cash_DT | +0.010 (+0.008 to +0.012) | +0.011 |
| card_DT | +0.031 (+0.024 to +0.039) | +0.035 |

On the substituted-limit card rows, card_D scores 0.50 on test.

### 5.4 Fairness (test; group list frozen at validation)

| | Attribute | DIR (95% CI) | vs 0.80 | EOD (95% CI) | vs 0.10 |
|---|---|---|---|---|---|
| cash_D | Gender | 0.974 (0.959–0.989) | within | 0.015 (0.009–0.037) | within |
| cash_D | **Age** | **0.727 (0.680–0.772)** | **outside** | **0.180 (0.155–0.221)** | **outside** |
| cash_D | Employment | 0.843 (0.829–0.857) | within | 0.119 (0.101–0.163) | outside |
| card_D | Gender | 0.950 (0.918–0.982) | within | 0.032 (0.018–0.068) | within |
| card_D | Age (25+ only) | 0.867 (0.819–0.903) | within | 0.102 (0.071–0.154) | inconclusive: point estimate just outside; interval crosses 0.10 (section 6.4) |
| card_D | Employment | 0.823 (0.776–0.873) | inconclusive: interval crosses 0.80 | 0.120 (0.089–0.173) | inconclusive: interval crosses 0.10 |

**Groups behind the gaps** (share favourable, with base refusal rate in brackets):
- **cash_D, age:** <25 53.9% (38.0%) · 25–34 64.3% · 35–44 70.0% · 45–54 70.2% · 55+ 74.2% (27.8%).
- **card_D, employment:** Pensioner 53.0% (39.8%) · Working 59.0% · Commercial associate / self-employed 64.4%
  (38.9%).

**Below the minimum,** descriptive only:
- card <25: 719 applications, 48.0% favourable;
- card State servant: 788 applications, 64.7% favourable.

### 5.5 Subgroups

| | Validation ROC-AUC | Test ROC-AUC (95% CI) |
|---|---|---|
| cash_D, age <25 | 0.644 | 0.685 (0.650–0.719) |
| cash_D, most recent decision year / older years | 0.690 / 0.636 | 0.689 / 0.638 |
| card_D, age <25 (indicative, below 1,000) | 0.608 | 0.629 (0.584–0.680) |
| card_D, most recent decision year / older years | 0.601 / 0.612 | 0.595 / 0.624 |

**Blank tenure.** The rows where tenure is blank because the job started after the decision showed no material
issue on either partition. Excluding them: cash 0.693 → 0.699 on test; card 0.625 → 0.620.

---

## 6. Critical interpretation

### 6.1 Validation and test agree

Discrimination, calibration, line behaviour and every sensitivity comparison point the same way on both
partitions. The models demonstrate consistent performance on unseen clients **from the same historical
population**. That says nothing about Lendisi's applicants (section 7).

### 6.2 Weak card discrimination

card_D's AUC of 0.62–0.63 means it separates refused from approved card applications only modestly. Precision at
the selected line is approximately 0.50, compared with a historical refusal prevalence of approximately 0.40.
Although this represents an improvement over the base rate, the model's overall discrimination remains weak, as
reflected by its ROC-AUC of approximately 0.62. The model demonstrates reasonable aggregate
calibration on the historical test population, but its discrimination remains weak. Furthermore, calibration
varies by decision year, so these probabilities should not be interpreted as reliable estimates for present-day
applicants.

### 6.3 The cash age disparity persists on test

This is the most important fairness finding.
- On both partitions, under-25 applicants receive a favourable result in about 54% of cases, against 73–74% for
  applicants aged 55 and over.
- Age DIR is 0.727 on both partitions; EOD is 0.209, then 0.180. All are outside their reference points.
- Historical refusal rates also differ by age: approximately 37–38% for under-25 applicants, compared with 28–29%
  for applicants aged 55 and above. The model's favourable-outcome rates show a larger observed disparity of
  approximately 20 percentage points (validation: 53.3% versus 73.4%; test: 53.9% versus 74.2%). This indicates
  that the model's favourable-outcome rates are substantially uneven across age groups. The EOD results further show
  differences in group error rates.
- Age is an input, and the model learned an association between younger applicant age and a greater likelihood of
  historical refusal.
- **For a product aimed at young adults, this is not resolved and must not be described as resolved.** It mirrors
  the repayment v2 finding.

### 6.4 Borderline and unstable fairness measures

- **Card employment DIR: validation 0.780 (0.735–0.823); test 0.823 (0.776–0.873). Inconclusive on both.**
  - The point estimate crosses the 0.80 reference point between partitions, and both intervals span it.
  - This is the **same disparity measured twice with sampling noise**, not an improvement.
  - Both values are reported. The model did not change between them.
  - Pensioners receive the fewest favourable results on both partitions (51.2%, then 53.0%).
- **Card age EOD: test 0.102 (0.071–0.154).** It is just outside 0.10, and its interval spans both sides of the
  reference point. It is **borderline and uncertain**, and it is neither within nor clearly outside. On
  validation it was 0.157 (0.109–0.210), clearly outside.
- **Card employment EOD: test 0.120 (0.089–0.173), inconclusive;** on validation 0.196 (0.146–0.248), outside.
- **Card gender EOD: validation 0.074 (0.042–0.109), inconclusive;** on test 0.032 (0.018–0.068), within.
- **Card age metrics exclude under-25s** (fewer than 1,000 validation applications). The youngest card applicants
  are reported descriptively only: 46.6% favourable on validation, 48.0% on test.
- More generally, a point estimate on one side of a reference point should not be read as a verdict when the
  interval crosses it.

### 6.5 Cash loan-term dependence

cash_D's predictions are driven mainly by the loan term. Affordability (loan ÷ income) plays a small and
implausible role.
- **In practice:** the predicted result can change substantially with the selected loan term, even when other
  applicant characteristics remain unchanged.
- **Likely cause:** the term may stand in for lender policy by product, or for differences in the past
  applications. It is not evidence about the applicant.
- **The general point:** a reasonable AUC does not mean the learned relationships make practical sense.
  Predictive performance and plausibility are separate questions, and this report answers them separately.

### 6.6 Decision-year calibration

Overall calibration appears good, but this masks differences across decision years. The cash model under-predicts
refusals in recent decisions and over-predicts them in older decisions, while the card model shows the reverse
pattern. Since the decision-year distribution of present-day Lendisi applicants is unknown, overall calibration on
this historical dataset does not establish reliable probability estimates for current applicants.

### 6.7 Why D stays the primary candidate despite higher research AUCs

**R0 (+0.025 cash, +0.024–0.030 card)** uses external bureau-style scores that Lendisi cannot collect.

**DT (+0.010–0.011 cash, +0.031–0.035 card, consistent on test)** is the more interesting comparison. With four
inputs and none of the retrospective profile proxies, it outperforms D. That suggests D's proxies, and the ratio
built on a later-recorded income, add noise. DT is still not a candidate:
- it is a research reference by design (O12 (c));
- its requested amount is in Home Credit's currency and does not transfer to ringgit;
- it ignores income, and with it any notion of affordability.

The finding is reported as an interpretation. No further feature experiment was run, and the D inputs were not
changed (closure record, item 7).

---

## 7. Limitations and conclusion

**Limitations**
1. **Target.** The label is past Home Credit lender decisions. It is not creditworthiness, and it is not approval
   at any lender Lendisi users will apply to.
2. **Population transfer.** Home Credit's applicants and lending policy are not those of Malaysian B40 borrowers.
   None of these results has been validated on Lendisi users.
3. **Retrospective profile.** Income, employment type, education and children were recorded after the decisions
   they are used to explain.
4. **Cash age disparity.** Large, persistent across partitions, and unmitigated.
5. **Weak card discrimination,** with unstable or borderline card fairness measures and no fairness metric for
   under-25s.
6. **Implausible cash relationships.** Term dominance and a non-monotone affordability effect.
7. **Decision-year miscalibration** within an overall good calibration.
8. **Line trade-off.** About one wrongly marked application for every refusal caught.

**Conclusion**
- cash_D and card_D are retained, unchanged, as the frozen research results of this project.
- They reproduce historical decisions with moderate (cash) and weak (card) discrimination, good overall
  calibration, and the limitations above.
- **Neither model is production-ready, and neither is declared fair.**
- Closing them accepts the research result. It does not endorse their use for lending decisions.

Although the independent test results demonstrate consistent performance on unseen clients from the same
historical dataset, this does not establish external validity for Malaysian applicants. Differences in population
characteristics, lending policies, economic conditions and available applicant information may affect model
behaviour. Consequently, the results demonstrate technical feasibility within the selected datasets rather than
validated predictive performance in the Malaysian lending context.

---

## 8. Not done (recorded so it is not assumed)

- No fairness mitigation.
- No recalibration.
- No group-specific lines.
- No monotone constraints.
- No new feature experiment after validation.
- No changes to the frozen models, features, thresholds, calibration, or fairness policies were made following the
  independent test evaluation.

## 9. Decisions log

| Date | Decision |
|---|---|
| 12 Dec 2026, 22:49 | Feature specification revision 2 approved; preprocessing authorised |
| 12 Dec 2026, 23:30 | P1, P3–P6 approved; P2 (card decision-year model) rejected |
| 12 Dec 2026, 23:32 | Training plan revision 2.2 approved |
| 13 Dec 2026, 13:37 | Closure record accepted without changes; T4 authorised |

## 10. Run record and integrity

| Run | When | Checks | Main outputs |
|---|---|---|---|
| Preprocessing | 12 Dec 2026, 22:58 | 68 | `data/processed/approval_v2_*.parquet`, `approval_preprocessing_report.json` |
| T1a timing | 12 Dec 2026, 23:36 | 59 | `approval_v2_timing.json` |
| T1b / T2 | 13 Dec 2026, 00:40–02:07 | 84 | `approval_v2_*` in `model/v2/`; figures in `model/v2/figures/` |
| T4 test | 13 Dec 2026, 13:43–14:04 | 110 | `model/v2/test/approval_v2_test_*` |

- Every run was on LAPTOP-R3CTUN5K (Windows 11, Python 3.12.4, xgboost 3.3.0, scikit-learn 1.9.0, `n_jobs` 6).
- The 19 frozen artefacts and their SHA-256 values are listed in `approval_v2_closure_record.md`. T4 verified them
  before and after scoring.
- The independent test partition was evaluated once, after model closure.

## 11. Integration (not started; separate from modelling)

- Integration will wire the frozen cash_D and card_D, with their frozen lines, into the v2 app, alongside the
  advisory repayment assessment.
- It is an engineering and wording task. **It does not reopen, retrain or change the frozen models.**
- Its open questions are about presentation, not modelling:
  - how to word "favourable" / "less likely" given the line trade-off;
  - how to explain the cash loan-term effect honestly;
  - how to show the age limitation;
  - how the approval headline combines with BNM rules, DSR and the repayment caution.
