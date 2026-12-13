# Approval v2 · closure record for cash D and card D (T3)

Date drafted: 13 Dec 2026. **Status: ACCEPTED. cash_D and card_D CLOSED on 13 Dec 2026 (13:37 SGT)**, by your
written acceptance (recorded below), without changes.
- The decisions below are the ones you recommended on 13 Dec 2026 at 13:33, accepted as drafted.
- At closure, all 19 SHA-256 values in the frozen-artefact table were re-checked on your laptop, and all matched.
- T4 was authorised in the same written acceptance.
- On acceptance:
  - cash_D and card_D, their lines and the fairness group list are **frozen**, as training plan revision 2.2,
    section 10, sets out;
  - the six other set-ups are frozen as sensitivity or research results.
- The test run (T4) needs your **separate** instruction after closure.

**What closing means.** Closing a model accepts it as the frozen **research result** of this project. It does
**not** declare the model:
- fair or unbiased;
- accurate enough for actual lending;
- ready for deployment.

Both models predict **what Home Credit's lenders decided** (training plan section 1). They are not measures of an
applicant's real chance of approval. Integration into Lendisi is a separate, later stage.

**Evidence base, all validation-only:**
- the T2 run on your laptop, 13 Dec 2026, 00:40–02:07 (`train_approval_v2.ipynb`, 84 checks passed, none
  skipped, 0 fits reaching the tree cap);
- the outputs `approval_v2_*` in `model/v2/` and the figures in `model/v2/figures/`.

The test partition has never been loaded into memory (asserted in T2: 76,923 cash, 14,210 card and 9,822
substituted test rows were dropped on reading).

---

## Summary of proposed closure decisions

| Item | Proposed decision |
|---|---|
| **cash_D** | **Close as the primary cash candidate**, with the limitations in items 4–6 |
| **card_D** | **Close as the primary card candidate**, with a stated **weak-discrimination** limitation (validation AUC 0.624) |
| cash_DT, card_DT | Keep as **research references only**. Their higher AUC is not a reason to change the deployable models, and no new feature experiment is run (item 7) |
| cash_R0, card_R0 | Keep as research references (external scores are unavailable to Lendisi) |
| cash_D_YB1 | Keep as a **sensitivity result**. It does not replace cash_D |
| card_D_SUB | Keep as a **sensitivity result**. It never replaces card_D (O6 (b)) |
| Calibration | **No recalibration**: the step 2 rule was not met for either model |
| Fairness | Close with **documented limitations**. No mitigation applied. Wording: within / outside a reference point, never "passed" or "fair" |
| SHAP plausibility | **Record the concerns**, especially cash_D's dependence on loan term rather than affordability |
| Lines | Frozen at the exact float32 values in item 2 |
| Fairness group list for T4 | Frozen as in item 5 |
| Test partition | Untouched until both models are formally closed. Then one T4 run on your separate instruction |

---

## Item 1 · Configuration and number of trees

Selection followed plan section 4: highest mean CV ROC-AUC, then fewest trees among configurations within
0.0005. All 30 configurations ran for every set-up. Every refit of the chosen configuration reproduced the search
AUC exactly, and fold 0 reproduced the T1a timing fits.

| Set-up | Configuration | Trees | CV ROC-AUC (SD) | Configurations within 0.0005 | Training rows |
|---|---|---|---|---|---|
| **cash_D** | #2 | 126 | 0.6921 (0.0035) | 20 | 229,841 |
| cash_D_YB1 | #18 | **11** | 0.6839 (0.0040) | 2 | 164,909 |
| cash_R0 | #19 | 161 | 0.7149 (0.0017) | 6 | 229,841 |
| cash_DT | #15 | 122 | 0.7008 (0.0028) | 19 | 229,841 |
| **card_D** | #26 | 213 | 0.6211 (0.0081) | 2 | 43,061 |
| card_D_SUB | #19 | 97 | 0.5984 (0.0079) | 3 | 72,128 |
| card_R0 | #27 | 179 | 0.6485 (0.0095) | 3 | 43,061 |
| card_DT | #20 | 133 | 0.6572 (0.0076) | 4 | 43,061 |

**Read with care:**
- For cash_D, 20 of 30 configurations are within 0.0005 of the best. The choice among them makes almost no
  difference to discrimination.
- cash_D_YB1 stopped at 11 trees. Its early stopping is scored on **all** applications, including the recent-year
  records it is not fitted on (plan revision 2). This is the remaining recent-year influence the plan states, and
  it is reported, not corrected.

## Item 2 · The approval line (P4) and its trade-off

| | Line *t* (float32 hex) | Target *q* | Share marked "less likely" | Recall of refusals | Precision | Specificity | Wrongly marked per refusal caught |
|---|---|---|---|---|---|---|---|
| **cash_D** | 0.338721 (`d86cad3e`) | 30.46% | 30.46% | 0.501 | 0.510 | 0.784 | 0.96 |
| **card_D** | 0.447147 (`70f0e43e`) | 40.03% | 40.03% | 0.500 | 0.503 | 0.667 | 0.99 |

- Both lines meet the pre-stated rule exactly, with one application tied at *t* each. Share at the next lower value:
  cash 30.463%, card 40.037%.
- Line stability (95% client-level bootstrap): cash 0.3359–0.3419; card 0.4450–0.4492.
- **The trade-off is substantial.** For every refused application the line correctly marks, about one application
  the lender actually approved is also marked "less likely".
- Matching the training refusal rate is a methodological convention, not an economically optimised line
  (plan section 6).

**Context only (not chosen):** at *p* = 0.5, only 13.2% of cash and 15.9% of card applications would be marked,
catching 26% and 21% of refusals.

## Item 3 · Performance and calibration

**Validation performance** (95% client-level bootstrap intervals, 2,000 replicates):

| | ROC-AUC | PR-AUC | Brier skill | Client-weighted ROC-AUC |
|---|---|---|---|---|
| **cash_D** | 0.690 (0.684–0.695) | 0.518 | 0.109 | 0.665 |
| **card_D** | 0.624 (0.615–0.635) | 0.510 | 0.046 | 0.605 |

- **Card discrimination is weak.** Good calibration does not compensate for this.
- **Client-weighted AUC is lower** for both products. The models rank applications better for clients with many
  applications than for clients with one.
- v1's test AUC (0.702) is not comparable: v1 pooled the products, used external scores and was evaluated on
  different rows.

**Calibration** (report only; plan section 6A):

| | Validation intercept / slope | Out-of-fold intercept / slope | Step 2 rule |
|---|---|---|---|
| cash_D | 0.030 / 0.989 | 0.005 / 1.011 | **not met** → no recalibration proposal |
| card_D | 0.008 / 1.019 | 0.010 / 0.973 | **not met** → no recalibration proposal |

**Calibration differs by decision year**, because the year is not an input:

| | Recent year (`YEARS_BACK` = 0): predicted vs observed | Older years: predicted vs observed |
|---|---|---|
| cash_D | 0.380 vs 0.519 (under-predicted) | 0.274 vs 0.227 (over-predicted) |
| card_D | 0.381 vs 0.332 (over-predicted) | 0.432 vs 0.515 (under-predicted) |

Which year-mix resembles today's Lendisi applicants is unknown. This is recorded as a limitation, not corrected.

## Item 4 · Plausibility of what the models learned (SHAP, 10,000 validation applications)

| | Main drivers (mean absolute SHAP) |
|---|---|
| cash_D | **Loan term 0.576**; age 0.134; tenure 0.089; loan ÷ income 0.049; employment type 0.035; children 0.021; education 0.014 |
| card_D | **Loan ÷ income 0.348**; age 0.116; tenure 0.088; children 0.042; employment type 0.041; education 0.019 |

**Concerns recorded (not fixed; O11, no constraints):**
1. **cash_D depends mainly on the loan term, not affordability.**
   - Twelve-month terms push strongly towards "favourable" (mean SHAP about −0.70); 48–60-month terms strongly
     towards "less likely" (+0.4 to +1.4).
   - In practice, an applicant could change their cash result by changing the term alone.
   - This may reflect lender policy by product rather than anything about the applicant.
2. **cash_D's loan ÷ income effect is small and not monotone.** Predicted refusal *falls* as the ratio rises from
   about 1.5 to 4, and rises only above about 6. This does not make sense as affordability.
3. **card_D's loan ÷ income effect is plausible up to about 1.2**: refusal rises with the ratio, then flattens and
   dips slightly at the highest values.
4. **Age:** in both products, younger applicants push towards "less likely". For cards, the oldest group (55+)
   moves back towards "less likely" (favourable 55.3%, against 66.8% at 45–54).

The shapes are the same for recent and older decisions, so they are not an artefact of the decision year.

**Wording for the report.** Predictive performance and the plausibility of the learned relationships are reported
as two separate questions. A reasonable AUC does not mean the relationships make practical sense.

## Item 5 · Fairness (favourable = not marked "less likely", within the approval model only)

Metrics use only groups with at least 1,000 validation applications (R1, P1). **The group list below is frozen
for T4.**

| | Attribute | Groups in DIR / EOD | DIR (95% CI) | vs 0.80 | EOD (95% CI) | vs 0.10 |
|---|---|---|---|---|---|---|
| cash_D | Gender | F, M | 0.985 (0.969–0.999) | within | 0.008 (0.003–0.030) | within |
| cash_D | Age | <25, 25–34, 35–44, 45–54, 55+ | **0.727 (0.684–0.770)** | **outside** | **0.209 (0.178–0.239)** | **outside** |
| cash_D | Employment | Working, Commercial associate / self-employed, State servant, Pensioner | 0.834 (0.821–0.848) | within | **0.130 (0.106–0.155)** | **outside** |
| card_D | Gender | F, M | 0.925 (0.897–0.956) | within | 0.074 (0.042–0.109) | within |
| card_D | Age | 25–34, 35–44, 45–54, 55+ | 0.829 (0.786–0.869) | within | **0.157 (0.109–0.210)** | **outside** |
| card_D | Employment | Working, Commercial associate / self-employed, Pensioner | **0.780 (0.735–0.823)** | **outside** | **0.196 (0.146–0.248)** | **outside** |

**Groups behind the gaps** (share favourable, with base refusal rate):
- **cash_D, age:** <25 53.3% (refusal base 37.4%) against 55+ 73.4% (28.7%).
- **card_D, employment:** Pensioner 51.2% (37.8%) against Commercial associate / self-employed 65.6% (40.9%).

**Below the minimum group size,** reported descriptively and not included in DIR or EOD:

| Group | Applications (clients) | Favourable (95% CI) |
|---|---|---|
| Card <25 | 792 (614) | 46.6% (42.5–50.7%) |
| Card State servant | 877 (684) | 59.3% (55.4–63.0%) |
| Not working | cash 9 (5); card 1 (1) | too few to read |

**Limitations recorded:**
- **Age is a concern for a product aimed at young adults.** This mirrors repayment v2.
- Card age metrics do not cover under-25s.
- The model reproduces the group differences in the historical lender decisions it learned from.
- No mitigation was applied.

## Item 6 · Subgroups and checks

| Check | Result |
|---|---|
| cash_D, age < 25 (2,048 applications) | ROC-AUC 0.644 (0.611–0.675): lower than overall |
| card_D, age < 25 (792, indicative only) | ROC-AUC 0.608 (0.557–0.659) |
| Blank tenure, P3 (two kinds reported apart) | **No material issue.** AUC excluding job-not-started rows: cash 0.690 → 0.695, card 0.624 → 0.616. Cash job-not-started rows are well calibrated (0.273 predicted vs 0.272 observed); card ones slightly under-predicted (0.468 vs 0.500, 1,337 rows). `prepare()` never produces this combination (asserted) |
| Substituted card limits (9,824 validation rows, research) | card_D ROC-AUC 0.518, close to chance |

## Item 7 · Sensitivity and research references

| Set-up | Paired ΔROC-AUC vs D (95% CI) | Folds beating D | Reading |
|---|---|---|---|
| cash_D_YB1 | −0.007 (−0.009 to −0.005) | 0 / 5 | Leaving recent-year records out of **fitting** does not help. On older decisions both score 0.636. It worsens the full population. It is not independent of recent-year information (11 trees, item 1). **cash_D stands.** |
| card_D_SUB | −0.033 (−0.041 to −0.025) | 0 / 5 | Adding substituted-limit rows makes the genuine-request model worse; Brier skill about 0. **Supports O6 (b).** |
| cash_R0 | +0.025 (+0.021 to +0.028) | 5 / 5 | The external scores add information Lendisi cannot collect |
| card_R0 | +0.030 (+0.023 to +0.038) | 5 / 5 | As above |
| cash_DT | **+0.011 (+0.009 to +0.013)** | 5 / 5 | See below |
| card_DT | **+0.035 (+0.027 to +0.042)** | 5 / 5 | See below |

**The DT finding: an interpretation, not a change.**
- DT uses four inputs (term, age, tenure, log requested amount) and none of the retrospective profile proxies
  (income, employment type, education, children).
- Its higher AUC suggests that the deployable feature set may contain noisy or less informative predictors. The
  retrospective proxies, and the ratio built on a later-recorded income, are the likely candidates.
- It does **not** show that a four-input model is appropriate for Lendisi:
  - DT is a research reference by design (O12 (c));
  - its requested amount is an absolute value in Home Credit's currency, which does not transfer to the app;
  - it ignores income and therefore affordability.
- **Decision proposed:** keep D as the deployment candidate and DT as a research comparison. **No further
  feature experiment** at this stage. Changing the deployable inputs would need a specification revision and a
  new run.

---

## Frozen artefacts (SHA-256, laptop, checked 13 Dec 2026 before drafting)

| File | SHA-256 |
|---|---|
| `approval_v2_cash_D_model.json` | `9cd37f423fcf925b6eabadb6d2f608e8347f58ed134f9f2ecffe3661e5a1b322` |
| `approval_v2_cash_D_info.json` | `4755a66dc2613525c56a066559a97dd4222dd04c3ad49a7041e9ab7fd4e367aa` |
| `approval_v2_card_D_model.json` | `84ad3f103266a99f4faf7baf53eb332d6d5cdb18e152f6b38fafc04dfd6a83fa` |
| `approval_v2_card_D_info.json` | `c00f37d083d90948c5dca6be4350b7726bd9b27237f52227708223307e85cc36` |
| `approval_v2_cash_D_YB1_model.json` | `be3cab6449b66f78dbbdf66929b82994ec1f89a10a13abbe195e8e656ba50b24` |
| `approval_v2_cash_R0_model.json` | `3960da199b440c72fb4881ad4d45e8743842b2861018bdd4bff98a60f2b37998` |
| `approval_v2_cash_DT_model.json` | `9f65fb52d2ca2fe2254c7c32f580438b6a6a5682b0130ecf56bd3b1be7704447` |
| `approval_v2_card_D_SUB_model.json` | `f243d6d571ac68e1f2376c1526513441ff5f9db0a15bfb93fe3b402b8c4a53b2` |
| `approval_v2_card_R0_model.json` | `7a9dda9b3981fbb243bd8b7ace920798c6aa69d5099c089f0e42db5bb8599314` |
| `approval_v2_card_DT_model.json` | `627d9e64962d6455836c6952c8f66c1b20ef38e23d93bc16726c857b77d7336d` |
| `approval_v2_lines.csv` | `72d88ee16e8dbf066a91fbf852c592ddf4179b79bdbaa60466050fa12c94a69c` |
| `approval_v2_t2_summary.json` | `a9205a66116ade48622e44eedd908b9c04eab5abac82303f542515fe10044984` |
| `approval_v2_tuning.csv` | `2f465f9802289e5c8ea00a9fb9c1262813d8aca9a5c7571314944eeb5f798c4c` |
| `approval_v2_validation_predictions.parquet` | `6c8dae31351d720f5a089caede02efb64a860911fef17ec82d8fab6fa250ee2d` |
| `approval_v2_search_configs.json` | `5c5e6ea52045f562fb91be028fd582557f43b8bac93b05c1e76e5ea7f0e3ed6c` |
| `approval_features.py` | `ac0c6bb0ba64a3acb0f76f80c86a0cb8f885aea0a29b6d0f3c8a7e0089eaa915` |
| `approval_train_utils.py` | `2d7fa89c169958236b998567b40ff2dece7164371bf89e258570248c88a5fbf1` |
| `repay_features.py` | `8fae70792d630d817664f0d213a5b298be4721cb1fbe8a0c450e34434ce67f56` |
| `repay_train_utils.py` | `57a4582501f201584ffaa2ee71c21c2c7e4c4eee487ffe080e5f8a53130b30dd` |

The other info files (cash_D_YB1, cash_R0, cash_DT, card_D_SUB, card_R0, card_DT) are frozen with their models.
T4 checks every SHA-256 above before scoring anything.

## T4 scope (for your separate instruction after closure)

- All **8 frozen set-ups** are scored once, on the test partition, in one notebook run (plan section 11). card_D
  and card_D_SUB are also scored on the substituted test rows, as research.
- Each set-up uses its frozen line, applied exactly as saved. **Nothing is recomputed from test predictions.**
- The tables are the same as T2: performance, paired differences, client-weighted metrics, calibration by decision
  year, fairness with the frozen group list, subgroups, and blank tenure.
- Test results change nothing. Only an implementation defect could justify a correction, and it would be
  disclosed.

---

## Your acceptance

> "I accept the Approval v2 closure record for cash_D and card_D as drafted, without changes. Both models and
> their associated lines, fairness group lists and artefacts are frozen under the stated conditions. I authorise
> proceeding to T4 test evaluation as specified in the closure record."

**Accepted without changes**, 13 Dec 2026, 13:37 SGT. Frozen artefacts re-verified at acceptance: 19 of 19
SHA-256 values match.
