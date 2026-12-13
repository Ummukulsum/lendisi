# Approval model v2: training plan

Status: **revision 2.2, APPROVED by you on 12 Dec 2026, 23:32** ("yes i approve").
- Decisions P1–P6 made by you at 23:30 (section 15): P1, P3, P4, P5 and P6 approved; **P2 rejected**.
- **Approving the plan does not authorise T1a or any training.** T1a (the 8-fit timing check) needs your separate
  instruction; T1b and T2 follow only after you have reviewed the timing projection.
- Revision 1 drafted 12 Dec 2026 at your request, as **documentation only**. Revision 2 (12 Dec 2026, 23:17
  review) is also documentation only: it aligns YB1 cross-validation scoring with the comparison population
  (section 4), clarifies the blank-tenure reporting (section 8) and the budget rule (section 4), and records the
  review's recommendations on P1–P6 (section 15). Revision 2.1 (23:27 review) adds three clarifications, all
  documentation only: card group client counts (section 7), the three kinds of calibration evidence (section 6A),
  and the YB1 reporting wording (section 4). Revision 2.2 records your decisions on P1–P6 and removes card_D_YB1,
  following the rejection of P2.
- **Training is NOT authorised.** Approving this plan does not authorise training either. T1a (the timing
  check) starts only on your separate instruction (section 12).
- No model has been fitted, tuned or timed. The test partition has not been scored.
- No app or v1 file changes. Business v2 and repayment v2 stay frozen.

**Inputs (built and verified).**
- Data: `data/processed/approval_v2_cash.parquet`, `approval_v2_card.parquet` (genuine requested limits only),
  `approval_v2_card_substituted.parquet` (research) and `approval_v2_groups.parquet`.
- Built by `preprocess_approval.ipynb` on your laptop, 12 Dec 2026, 22:58 (68 checks passed). Record:
  `approval_preprocessing_report.json`.
- Specification: `approval_feature_dictionary.md`, revision 2, approved 12 Dec 2026 at 22:49.
- Shared code: `approval_features.py` (`FEATURE_SETS`, `X_y`, `prepare`), which reuses the `repay_features.py`
  groupings.

**What this plan does not reopen.** All specification decisions stand as approved: O1–O12, R1 and R2, and A1–A5.
P2, which would have amended the card row of O7, was **rejected** (23:30). The approved O7 therefore stands
unchanged: **no card decision-year sensitivity model**; card performance is reported by `YEARS_BACK`.

**Decisions** (section 15): P1–P6, made by you at 23:30.

Everything below is fixed *before* any model is fitted. A change after fitting starts needs a written reason in the
training report, and can never be prompted by test results.

---

## 1. What is being trained, and why

Two products, trained and reported separately (A1).

| Set-up | Product | Role | Question it answers |
|---|---|---|---|
| **cash_D** | Cash | **The only cash deployment candidate** | How well can a lender's decision be predicted from what the Lendisi form collects? |
| cash_D_YB1 | Cash | Sensitivity (O7, approved) | Does the primary model depend on the most recent decision year, where refusals are unusually high? |
| cash_R0 | Cash | Research reference (O2) | How much do the external scores (unavailable to Lendisi) add? |
| cash_DT | Cash | Research reference (O12 (c)) | How much do the retrospective profile proxies contribute? |
| **card_D** | Card | **The only card deployment candidate** | As cash_D, for genuine requested limits |
| card_D_SUB | Card | Sensitivity (O6 (b), approved) | Does adding the substituted-limit rows change the model on genuine-request rows? |
| card_R0 | Card | Research reference | As cash_R0 |
| card_DT | Card | Research reference | As cash_DT |

That is **8 set-ups**. (card_D_YB1 was proposed as P2 and rejected on 12 Dec 2026.)

**Fixed rules for the non-primary set-ups:**
- No sensitivity or research result can change the inputs of cash_D or card_D.
- R0 and DT are never deployment candidates (specification §6.3).
- A sensitivity model **cannot replace** its primary model unless you decide so in writing at closure (section 10),
  from validation evidence, before the test run. card_D_SUB can never replace card_D: that would undo O6 (b).

**What a high accuracy means here** (specification §1, item 6). Every set-up learns **what Home Credit's lenders
decided**, including undocumented and possibly biased refusal reasons. A good AUC shows that past decisions can be
reproduced. It does not show that they were appropriate or fair, or that they reflected real risk.

## 2. Data roles

Partition counts as built and asserted by preprocessing. The split and folds are the frozen repayment ones (A3, O8).

| Partition | Cash applications (clients; refused) | Card applications (clients; refused) | Used for |
|---|---|---|---|
| Train | 229,841 (88,161; 30.46%) | 43,061 (34,254; 40.03%) | Tuning (5 saved folds), early stopping (inner split), the final fit, and the line target (P4) |
| Validation | 76,667 (29,373; 30.99%) | 14,404 (11,437; 40.27%) | The approval line, comparisons between set-ups, calibration, fairness, subgroups. **Never used for tuning or early stopping** |
| Test | 76,923 (29,419; 30.27%) | 14,210 (11,295; 40.20%) | **Untouched until closure (T3).** Then every set-up is scored once, in one run, for reporting only |

**Rows used by each sensitivity set-up.**
- card_D_SUB adds the substituted-limit rows to **training only**: 29,067 rows. Its CV scoring, validation
  evaluation and line use genuine-request rows, like card_D (section 4).
- cash_D_YB1 drops the `YEARS_BACK` = 0 rows from **training only**. Its counts are in section 2A. The card
  counts there are kept as the record behind the P2 decision; no card model uses them.

## 2A. Decision-year counts (verified 12 Dec 2026, read-only)

These were counted from the preprocessed files, as you asked. No model was involved.

**Refusal rate by years back** (all partitions):

| `YEARS_BACK` | 0 | 1 | 2 | 3 | ≥ 4 |
|---|---|---|---|---|---|
| Cash: applications (refused) | 108,642 (51.9%) | 117,168 (26.4%) | 77,203 (14.9%) | 31,264 (18.4%) | 49,154 (17–31% by year) |
| Card (genuine requests): applications (refused) | 43,327 (33.2%) | 22,295 (47.4%) | 5,497 (66.2%) | 114 (75.4%) | 442 (small) |

**Reading.** The two products show different patterns:
- **Cash** has a spike in the most recent year. This matches the EDA explanation: every client was later accepted
  for the current loan, so a refusal shortly before it is common.
- **Cards** have the **opposite** pattern. There is no spike. The refusal rate **rises steadily** the further back
  the decision. The data cannot say why: card policy could have loosened over time, or the data's construction
  could differ for cards.

**Rows kept by a `YEARS_BACK` ≥ 1 sensitivity model:**

| | Cash: applications (clients; refused) | Card: applications (clients; refused) |
|---|---|---|
| Train | 164,909 (70,621; 22.0%), 71.7% of training rows | **17,105 (13,405; 50.6%), 39.7% of training rows** |
| Validation (reported subset; evaluation uses all validation rows) | 54,900 (23,493; 22.7%) | 5,576 (4,344; 51.5%) |
| Test (reported subset) | 54,980 (23,477; 21.8%) | 5,667 (4,460; 50.4%) |

**Fold balance of the kept training rows** (reported, not asserted, as in preprocessing):

| | Rows per fold | Refusal-rate spread across folds | Chi-square p (equal refusal across folds) |
|---|---|---|---|
| Cash `YEARS_BACK` ≥ 1 | 32,678–33,298 | 0.42 pp | 0.64 |
| Card `YEARS_BACK` ≥ 1 | 3,335–3,553 | **3.31 pp** (48.8%–52.1%) | 0.10 |

The card spread is wider because each fold has only about 3,400 rows. It is reported as it is. No fold is redrawn.

## 3. Model and fixed settings (every set-up)

These are the repayment settings, applied unchanged unless stated:
- XGBoost 3.3.0, `objective="binary:logistic"`, `tree_method="hist"`, `random_state=42`, a fixed `n_jobs`.
- No resampling and no class weighting.
- Missing values stay `NaN`; XGBoost learns where to send them. Nothing is imputed.
- **No monotone constraints** in any set-up (O11; `approval_features.MONOTONE = {}`).
- **Clipping (P5, proposed).** `QuantileClipper` on `LOAN_INCOME_RATIO` at the 1st/99th percentiles, inside a
  scikit-learn `Pipeline`. It is fitted on each fold's training rows, then on the whole training partition, and
  stored with the model. This follows the repayment convention for money ratios. Other inputs are not clipped.
- **Per-application training** (O9). Every application is one row, with weight 1.
- Saved as XGBoost JSON, plus an info JSON with the features, parameters, number of trees, clip limits, line and
  results.
- **Never inputs:** gender, `DAYS_DECISION`, `YEARS_BACK`, `AMOUNT_FROM_LIMIT`, `tenure_not_started` and every
  item in specification §6.4. The notebook **asserts** that each set-up's input columns equal
  `FEATURE_SETS[product][set]` exactly. These bookkeeping columns are therefore never in any model.

## 3A. Execution environment

As in repayment section 3A:
- Everything runs on **your laptop**, in the existing `.venv` (Python 3.12.4, versions as pinned). That covers T1a,
  T1b, T2 and T4.
- The cloud workspace is not used for training, timing or evaluation.
- I write the notebooks to your `model/v2` folder; you run them; I read the saved outputs.
- Every results file records the Python and package versions, the CPU, `n_jobs`, the start and end times and the
  seeds. `n_jobs` is fixed in T1a and kept for the whole run.
- **Resumable search.** Each completed set-up × configuration × fold result is written to
  `approval_v2_tuning.csv` as soon as it finishes. Rerunning skips completed fits. Keep the laptop on mains power,
  with sleep disabled, during T1b.

## 4. Tuning (training partition only)

**Search (P6, proposed).** The repayment search space and procedure:
- Random search, **30 configurations**, drawn once with seed 42 and saved.
- **The same configurations are tried for every set-up of both products.**

| Parameter | Values |
|---|---|
| `max_depth` | 3, 4, 5, 6 |
| `learning_rate` | 0.02, 0.03, 0.05, 0.08 |
| `min_child_weight` | 1, 5, 20, 50 |
| `subsample` | 0.7, 0.85, 1.0 |
| `colsample_bytree` | 0.5, 0.7, 0.85, 1.0 |
| `reg_lambda` | 1, 3, 10 |
| `gamma` | 0, 0.5, 2 |

**Folds.** The 5 saved folds (`repay_v2_cv_folds.json`, via `client_folds()`). A fold belongs to a client, so all
of a client's applications are in one fold, for both products (verified in preprocessing).

**Client grouping. This differs from repayment, where every client had exactly one row.**
- Approval has **several applications per client** (cash 2.6 on average in training; card 1.3).
- **Early-stopping set:** within each fold, 10% of the fold's training **clients** are held aside, with **all of
  their applications**. Draw: seed 42, stratified on whether the client has at least one refusal in that set-up's
  rows.
- The notebook **asserts**, for every set-up and fold, that no client is on both sides of:
  - the inner-training / early-stopping split;
  - the fold split;
  - the train / validation / test partitions.
- Growth: up to 3,000 trees, stopping after 100 rounds without AUC improvement on the early-stopping set. The
  held-out fold is scored only after fitting.

**Which rows are trained on and scored, per set-up:**

| Set-up | Fold training and early-stopping rows | Held-out fold rows scored |
|---|---|---|
| cash_D, cash_R0, cash_DT | All cash rows | All cash rows |
| cash_D_YB1 | Cash rows with `YEARS_BACK` ≥ 1 (early-stopping AUC on **all** applications of the held-aside clients) | **All cash rows**, the comparison population. The `YEARS_BACK` ≥ 1 subset is also reported |
| card_D, card_R0, card_DT | Genuine-request card rows | Genuine-request card rows |
| card_D_SUB | Genuine + substituted rows (early-stopping AUC on the genuine rows of the held-aside clients) | **Genuine-request rows only**, the target population |

**Rule (revision 2): every sensitivity set-up is tuned on the population it is compared on.** The training rows
change; the scored rows do not.
- A YB1 model is trained without `YEARS_BACK` = 0, but its early stopping, its CV score and therefore its chosen
  configuration use **all** applications, exactly the rows on which it is compared with the primary model on
  validation (section 5). card_D_SUB already followed this rule (scored on genuine-request rows).
- So the comparison answers one question: what changes when the recent-year records are **removed from
  training**, judged on the same population as the primary model.
- **Stated consequence.** The `YEARS_BACK` = 0 labels never shape the fitted trees of a YB1 model, but they do
  influence its configuration choice and number of trees through early stopping and the CV score. This is accepted:
  the question is about removing them from training, not from evaluation.
- **Reporting wording (revision 2.1).** YB1 is described as a sensitivity analysis of **excluding recent-year
  records from model fitting**. The report never describes it as independent of recent-year information, or as a
  model with no recent-year influence. The influence through early stopping, configuration choice and number of
  trees is stated beside every YB1 result.
- The CV score on the `YEARS_BACK` ≥ 1 subset of each held-out fold is also recorded and reported for YB1 models.
  It does not choose.

**Selection rule** (as repayment):
- For each set-up, the configuration with the **highest mean cross-validated ROC-AUC** is chosen.
- If two are within 0.0005, the one with fewer trees (median best iteration) is chosen.
- PR-AUC is recorded but does not choose.

**Final fit.** The chosen configuration is refitted on the set-up's whole training population, with the number of
trees set to the **median best iteration across the 5 folds**. There is no early stopping in the final fit.

**Runtime: timing check before the search (T1a).**
- There are about 8 × 30 × 5 = 1,200 fold fits, plus the final fits. Cash training is larger than
  repayment's (229,841 rows).
- T1a times fold 0 on your laptop, with early stopping as in the search. It covers each product's largest and
  smallest set-up:
  - cash_R0 (229,841 rows, 17 inputs) and cash_DT (4 inputs);
  - card_D_SUB (72,128 rows, 13 inputs) and card_DT (3 inputs).
- Each is timed with two configurations: the slowest expected (lowest learning rate, then greatest depth) and the
  median-complexity one. That is **8 timing fits**, discarded and not used for any selection.
- Projection: within each product, per-fit time is interpolated linearly on rows × inputs between its two timed
  set-ups. Then total = Σ (per-fit time × configurations × 5) + the final fits.
- **The projection is reported to you before the search starts.**
- Pre-stated rule, as repayment:
  - **≤ 10 hours:** keep 30 configurations.
  - **Otherwise:** use the first 20 for every set-up.
  - **If even 20 exceed 10 hours:** stop and ask.
  - The budget is never changed for one set-up alone.
  - Reducing to 20 is the pre-stated rule above, applied only after the projection has been reported to you. The
    budget is never reduced silently, and the choice is recorded in the training report.

## 5. Metrics (every set-up; validation now, test in T4)

**Evaluation rows.** All set-ups of a product are evaluated on **the same validation rows**:
- all 76,667 cash validation applications;
- all 14,404 genuine-request card validation applications.

Each is also reported on the `YEARS_BACK` = 0 and ≥ 1 subsets (O5, O7). card_D and card_D_SUB are also scored on
the 9,824 substituted-limit validation rows, reported separately. Those rows are never used to choose anything.

| Measure | Where |
|---|---|
| ROC-AUC, PR-AUC | CV mean ± SD; validation |
| Paired difference from the product's D model | CV: mean fold-wise difference, and how many of 5 folds it wins. Validation: paired client-level bootstrap 95% interval (section 7A). Both models are scored on the same resampled clients |
| Brier score, Brier skill score | validation |
| Calibration | reported first, nothing changed (section 6A) |
| At the line (section 6) | share marked "less likely", recall of refusals, precision, F1, specificity, false "less likely" per refusal caught |
| **Client-weighted** versions (O9) | ROC-AUC, Brier score, and the share marked "less likely" at the line. Each application is weighted 1 ÷ (its client's number of applications in that evaluation set). Reported alongside; never used to choose |

**Comparison with v1.** v1's test AUC (0.702) is reported for context only. It is **not comparable**: v1 pooled
cash and cards, used external scores, included substituted card limits and was evaluated on different rows. No
v2 claim is made from the difference.

## 6. The approval line (O10)

**What the line does.** The approval model sets the result headline, worded "favourable" or "less likely", never
"approved" or "declined" (advisory design spec). An application is marked **less likely** when its predicted refusal
probability *p* ≥ the line *t*. Each product has its own line.

**Rule (P4, proposed): one line per product, matched to the training refusal rate.**
> *t* is chosen so that the share of **validation** applications marked "less likely" is as close as possible to,
> without exceeding, the product's **training-partition refusal rate** *q*:
> - cash *q* = 70,014 ÷ 229,841 = 30.46%;
> - card *q* = 17,239 ÷ 43,061 = 40.03%.

**Why this rule:**
- **It has a stated meaning:** Lendisi marks "less likely" for the same share of applications that Home Credit's
  lenders refused. This is the v2 form of v1's choice (the line matching Home Credit's real approval rate), now per
  product and on validation.
- ***q* comes from training labels only**, with no model, like repayment's *m*. Validation is used only to place
  *t*, never to set *q*.
- **It does not depend on calibration.** If the probabilities are recalibrated, *t* moves through the same map
  (section 6A).
- **It does not claim to reflect a cost of errors.** No cost of a wrong "favourable" against a wrong "less likely"
  is known.

**How *t* is found** (exact, with ties):
1. Take the distinct validation predicted probabilities, in float32.
2. *t* is the **lowest** distinct value *v* for which share(*p* ≥ *v*) ≤ *q*.
3. Every application tied at *t* is marked "less likely".

**Checks the notebook asserts for every set-up:**
1. share(*t*) ≤ *q*;
2. at the next **lower** distinct value *t*⁻, share(*t*⁻) > *q*. Both shares are reported;
3. every application with *p* ≥ *t* is marked, and none below it.

*t* is saved as its exact float32 value. The number of applications tied at *t* is reported.

**Per-employment-type lines (v1) are not proposed.**
- A separate line for each employment group is a group-specific threshold. That is a fairness intervention by a
  fairness attribute, and repayment v2 explicitly excluded group-specific lines (repayment plan section 14).
- Employment type is also a retrospective proxy (O4).
- One line per product keeps the rule identical for every applicant of that product.

**Reported for context, not used to choose:**
- the line at *p* = 0.5 ("refusal estimated more likely than not");
- the max-Youden line;
- the bootstrap stability of *t*: the range of re-chosen lines over 2,000 client-level resamples.

**Stated in advance:**
1. The validation share marked "less likely" is about *q* **by construction**. Only the test run gives an unbiased
   share.
2. Card signal is weak (EDA #11). At a 40% line, many cards will be marked on weak evidence. This will be reported,
   not tuned away.

**Alternatives you may prefer instead of P4:**
- (b) the *p* = 0.5 line, which depends on calibration;
- (c) the max-Youden line, which balances recall of refusals against specificity with no reference to the base rate;
- (d) per-employment-type lines, as in v1, which is not recommended (above).

## 6A. Calibration: report first, recalibrate only if justified

This is identical to repayment section 6A, steps 1–4, applied to each product's D model:
- **Step 1, report:** validation intercept and slope, a 10-bin reliability curve, Brier score and skill score.
  Also the same on out-of-fold training predictions. Calibration is reported **separately for `YEARS_BACK` = 0 and
  ≥ 1**, where base rates differ sharply.
- **Step 2, propose only if** the validation slope is outside 0.8–1.2 or the intercept is outside ±0.2, **and**
  the out-of-fold calibration departs in the same direction.
- **Step 3, if you approve a proposal:** Platt recalibration. The evidence comes from 5-part cross-fitting within
  validation, with the parts drawn **by client** (seed 42). The kept map is fitted on all of validation and frozen.
- **Three kinds of calibration result, always labelled and never pooled (revision 2.1):**

  | Label in the report | What it is | What it can show |
  |---|---|---|
  | **Cross-fitted validation evidence** | Each validation part scored by a map fitted on the other four parts | Whether the proposed correction helps. **This is the only validation evidence of improvement** |
  | **In-sample validation fit** | Validation scored by the kept map, which was fitted on all of validation | How well the map fits the rows it was fitted on. **Optimistic; never reported as evidence of improvement** |
  | **Test (T4), independent** | The untouched test partition, with and without the frozen map | The out-of-sample confirmation |

  If no recalibration is approved, only the uncalibrated validation and test results exist, and they are described
  as they are.
- **Step 4, verify before any claim:**
  - the map is increasing;
  - order is preserved, with 0 violations and 0 merged values;
  - AUC is unchanged;
  - *t*_cal = map(*t*) gives identical marks for every application;
  - the live `prepare()` path gives the same marks on 5,000 sampled applications.

## 7. Fairness (every set-up; validation now, test in T4)

**What "favourable" means here.** "Favourable" (*p* < *t*) is the favourable outcome **within the approval model
only**. It does not mean the applicant is approved. Lendisi's result also depends on the BNM card rules, DSR and the
advisory repayment caution.

**Unit (R1 (a), approved).**
- Metrics are computed per application.
- **Distinct client counts are shown beside every group.**
- A group **enters DIR and EOD only if it has at least 1,000 validation applications**, for that product.
- The group list is **frozen on validation in T2** and reused unchanged in T4.

**Groups, from the preprocessing counts (validation):**

| Attribute | Cash: in the metrics | Card: in the metrics | Below the rule: reported, not in the metrics |
|---|---|---|---|
| Gender | F, M | F, M | XNA (cash 3, card 8 applications): left out of gender only (A5). Their client counts were not recorded in preprocessing; T2 reports them |
| Age band (at the decision) | <25, 25–34, 35–44, 45–54, 55+ | 25–34, 35–44, 45–54, 55+ | **Card <25: 792 applications (614 clients)** |
| Employment group | Working, Commercial associate / self-employed, State servant, Pensioner | Working, Commercial associate / self-employed, Pensioner | **Card State servant: 877 applications (684 clients)**; Not working (cash 9 / 5 clients; card 1 / 1) |

Counts are from `approval_preprocessing_report.json` (field `fairness_group_sizes_validation`), as computed on your
laptop. Card groups in the metrics, applications (clients): F 9,561 (7,599); M 4,835 (3,837); 25–34 4,370 (3,370);
35–44 4,068 (3,290); 45–54 3,188 (2,593); 55+ 1,986 (1,647); Working 8,237 (6,473); Commercial associate /
self-employed 3,415 (2,737); Pensioner 1,874 (1,542). Cash counts are in the same report field.

**P1 (proposed, your recommendation): keep the 1,000-application rule for cards.**
- The rule is not lowered for the smaller card dataset, so cash and card fairness results rest on the same
  minimum.
- Card <25 and card State servant are **reported descriptively**: applications, distinct clients, refusal base rate,
  share marked favourable, and recall and false-"less likely" rates, each with a client-level bootstrap 95%
  interval.
- They are labelled "**below the minimum group size; not included in DIR or EOD**".
- They are not presented as meeting the rule, and no DIR or EOD value is computed with them.
- **Consequence, stated now.** The card age DIR and EOD will not cover the youngest applicants, who are Lendisi's
  target group. This is a limitation of the data, and the report says so.

**Measures and wording** (as repayment section 7):
- **DIR** = the lowest group's favourable rate ÷ the highest group's. Reference point ≥ 0.80 (four-fifths rule,
  29 CFR 1607.4(D)).
- **EOD** = fairlearn's equalised-odds difference. Reference point ≤ 0.10 (AIF360 tolerance).
- Both are evaluation conventions, not proof. Results are "within" or "outside" a reference point, with the
  interval and the group sizes. They are **never** described as "passed", "fair" or "unbiased".
- The base refusal rate of each group is shown beside the metrics.
- A model that reproduces historical decisions also reproduces any group differences in those decisions
  (section 1).
- **No mitigation in this run.** Results outside a reference point are reported and discussed at closure.
- **Client-weighted versions** of the favourable rate per group are reported alongside (O9).

## 7A. Bootstrap intervals (R2 (a), approved)

**Every interval resamples clients, not applications.** That covers performance, paired differences, fairness,
calibration, subgroups and line stability.

**Procedure:**
1. Take the population being evaluated, for example cash validation.
2. Draw its *n* distinct clients with replacement (*n* = the number of distinct clients in that population).
3. Include **all applications** of each drawn client, once per draw.
4. Compute the metric on the resampled applications.
5. Use 2,000 replicates, seed 42. The 95% interval is the 2.5th–97.5th percentile.
6. **Paired comparisons** score both models on the same drawn clients in each replicate.

**Asserted:**
1. In replicate 0 of every interval family, each drawn client contributes exactly (times drawn) × (its number of
   applications) rows.
2. No application appears without its client.
3. **Reproducibility.** For one interval family per product, the notebook computes the intervals twice and asserts
   they are identical. Each interval table also records:
   - the seed;
   - the SHA-256 of the sorted client-id list (the population);
   - the procedure name;
   - the number of replicates and the sample size;
   - the SHA-256 of the metric code file (`approval_train_utils.py`).

   A rerun reproduces the intervals only if all five match. The seed alone is not sufficient.

## 8. Subgroups and reported checks (every set-up, validation)

Validation ROC-AUC, PR-AUC, and recall and precision at the line, with client-level 95% intervals:

| Subgroup | Validation applications (clients) | Reading |
|---|---|---|
| Cash, age < 25 | 2,048 (1,171) | main subgroup result |
| Card, age < 25 | 792 | **indicative only** (below 1,000) |
| `YEARS_BACK` = 0 / ≥ 1 | cash 21,767 / 54,900; card 8,828 / 5,576 | recency check (O5) and decision-year diagnostic (O7) |
| Substituted card limits | 9,824 | card_D and card_D_SUB only; **research** (O6 (b)); may look good because the value may reflect the outcome (specification §8) |

**P3 (proposed, your recommendation): working applicants with blank tenure are kept and reported.**

**Handling, which is unchanged from the approved specification:**
- Rows whose current job started after the decision keep `YEARS_EMPLOYED` = `NaN` (A4).
- They are **not removed**, and no tenure value is invented or imputed.
- The bookkeeping flag `tenure_not_started` is **never an input**.
- XGBoost learns one direction for missing tenure. That direction is shared with pensioners and people not working,
  whose tenure is `NaN` by design. The employment one-hot columns let the model tell the groups apart.

**Counts** (verified 12 Dec 2026):

| | Train | Validation | Test | Total (share; refused vs other rows) |
|---|---|---|---|---|
| Cash | 29,343 (14,526 clients) | 9,779 (4,897) | 9,878 (4,855) | 49,000 (12.8%; 27.1% vs 31.0%) |
| Card | 3,860 (3,012) | 1,337 (1,018) | 1,271 (982) | 6,468 (9.0%; 47.9% vs 39.3%) |

**The live app never sends this combination.** `prepare()` sets tenure to `NaN` only for Pensioner and Not working.
For every other employment type it uses the years employed from the form. So the model's learned behaviour for
"working type with missing tenure" is never used live. The training notebook **asserts** this. It runs `prepare()`
for each employment type and checks that `YEARS_EMPLOYED` is `NaN` only for the two no-tenure types.

**Two different kinds of missing tenure, kept apart in every report.**

| Kind | Who | Why tenure is missing | Seen live? |
|---|---|---|---|
| **No tenure by design** | Pensioners, people not working, the 365243 placeholder | Tenure does not apply | **Yes**: `prepare()` sends `NaN` for these types |
| **Historical data condition** | Working-type applicants whose current job started after the past decision | Tenure at the decision cannot be reconstructed from data recorded later (A4) | **No**: the form always sends years employed for working types |

The report never pools the two. Every count, rate, predicted mean and SHAP display below shows them as separate
rows or series.

**Reported in T2:**
- these counts;
- validation AUC and calibration on all rows and **excluding** these rows, which is the population the app
  resembles;
- the mean predicted refusal probability for these rows against other working-type rows;
- in the SHAP tenure dependence, these rows shown separately.

Nothing about the model is changed because of these results.

## 9. Explanations (cash_D and card_D, validation)

- TreeSHAP on a fixed random sample of 10,000 validation applications per product (seed 42).
- Global importance, with the one-hot columns summed into "Employment type" and "Education".
- Dependence plots for:
  - `LOAN_INCOME_RATIO`, with the clip limits marked;
  - `TERM_MONTHS` (cash);
  - `AGE_YEARS`;
  - `YEARS_EMPLOYED` (`NaN` shown separately, split into no-tenure types and job-not-started rows).
- Each plot is shown for `YEARS_BACK` = 0 and ≥ 1 (O5).
- **Plausibility is reported, not fixed.** For example, refusal *falling* as loan ÷ income rises over a wide range
  would be reported at closure. No constraint is added in this run (O11).

## 10. Closing cash_D and card_D (your decision, after the validation results)

Each product is closed separately when you accept, in writing:
1. the chosen configuration and number of trees;
2. the line *t* (under the O10 rule you approve), its share marked "less likely", recall, precision and F1;
3. calibration: the step 1 results; if the step 2 rule is met, the proposal with its cross-fitted evidence;
4. the fairness results and their wording, including the below-threshold groups (P1);
5. the plausibility of the SHAP shapes;
6. the **sensitivity readings**:
   - cash_D_YB1 (cash only; P2 rejected);
   - SUB for cards;
   - the recency check (O5);
   - the blank-tenure check (P3).

   A sensitivity model replaces the primary only by your written decision here, never afterwards. card_D_SUB never
   replaces card_D.

After closure, the model, the line and any calibration map are frozen.

## 11. The single test run (T4)

- After **both** products are closed, every set-up is scored on the test partition **once**, in one notebook run,
  with its own frozen line.
- It applies the frozen *t* (and any frozen map) exactly as saved, after checking their SHA-256. Nothing is
  recomputed from test predictions.
- The same tables as sections 5, 7, 7A and 8 are produced, using the **validation-frozen fairness group list**.
- Test results change nothing. If an implementation defect is found, it is fixed and disclosed, and the run is
  repeated only to correct it.

## 12. Phases and stops

| Phase | Work | Partitions touched | Stop |
|---|---|---|---|
| T0 | Your review and approval of this plan. Decisions P1–P6 made 12 Dec 2026, 23:30; **plan approved 23:32** | — | **Done** |
| T1a | **Starts only on your separate instruction.** Timing check (8 fits, discarded); projection; 30 or 20 configurations | train (fold 0) | **Projection reported before the search** |
| T1b | Tuning for all set-ups (CV) | train | — |
| T2 | Final fits; lines; validation metrics, comparisons, calibration, fairness, subgroups, SHAP; reported checks | train, validation | **Stop for your review** |
| T3 | Closure of cash_D and card_D (section 10) | — | your decision |
| T4 | Single test run; working-draft report `approval_v2_report.md` | test (once) | **Stop for your review** |
| — | Integration with repayment v2 and the app | — | not part of this plan |

## 13. Files the training will produce

| File | Content |
|---|---|
| `model/v2/approval_train_utils.py` | shared metric, line, bootstrap and fairness code. Its SHA-256 is recorded with every interval table |
| `model/v2/train_approval_v2.ipynb` | T1a–T2 |
| `model/v2/test_approval_v2.ipynb` | T4 |
| `model/v2/approval_v2_search_configs.json` | the 30 configurations (seed 42) |
| `model/v2/approval_v2_tuning.csv` | every set-up × configuration × fold |
| `model/v2/approval_v2_<set>_model.json`, `approval_v2_<set>_info.json` | the final models, settings, clip limits, lines and results |
| `model/v2/approval_v2_validation_results.csv`, `approval_v2_fairness.csv`, `approval_v2_subgroups.csv` | T2 tables |
| `model/v2/figures/approval_v2_*.png` | comparison, calibration, SHAP and line figures |
| `model/v2/approval_v2_report.md` | working-draft report (consolidated with the other two at the end) |

## 14. Not in this plan (recorded so they are not added silently)

- Per-employment-type or other group-specific lines, and any fairness mitigation.
- Bureau or instalment history sets (O2).
- Clients without an `application_train` profile (O1).
- Monotone constraints (O11).
- Any change to the deployable inputs: that needs a specification revision and your decision.
- How the approval headline combines with BNM rules, DSR and the repayment caution in the app: integration stage.
- App and v1 changes. Business v2 and repayment v2 stay frozen.

## 15. Decisions for your approval

| # | Decision | Proposed | Notes | Status |
|---|---|---|---|---|
| **P1** | Card fairness groups below 1,000 validation applications (State servant 877; <25 792) | Keep the 1,000-application rule. Report these groups descriptively with intervals, labelled as below the minimum and excluded from DIR and EOD (section 7) | Card age metrics will not cover under-25s; the limitation stays visible in the report | **Approved by you, 12 Dec 2026, 23:30** |
| **P2** | Card decision-year sensitivity model card_D_YB1 (**amends the approved O7 card row**) | Fit card_D_YB1, trained without `YEARS_BACK` = 0, evaluated on the same validation rows as card_D. The primary stays on all years | Your recommendation; counts verified (section 2A). **My critical points:** (1) for cards the recent year is *less* refused, and refusal rises steadily with time, so the cash rationale ("refused just before a later acceptance") does not carry over; (2) the model keeps only 17,105 training rows (40%), at a 50.6% refusal rate, and its fold refusal spread is 3.31 pp (p 0.10); (3) it can show whether card_D depends on the recent rows, but not which period reflects "correct" lender behaviour. Without P2, card performance by `YEARS_BACK` is still reported (approved O7). **Review (23:17):** reject for now; the decision-year breakdown is enough to document the pattern; revisit only if T2 results raise a specific question. If rejected, the approved O7 card row stands unchanged: no card sensitivity model, card performance reported by `YEARS_BACK` | **Rejected by you, 12 Dec 2026, 23:30.** Approved O7 stands; card_D_YB1 is not fitted |
| **P3** | Working-type applications with blank tenure (job not started at the decision) | Keep them, as specified (`NaN`, no imputation). Report counts, performance excluding them, and their SHAP separately. Assert that `prepare()` never produces this combination. Report it apart from no-tenure-by-design (section 8) | | **Approved by you, 12 Dec 2026, 23:30** |
| **P4** | O10: the approval line | One line per product: the validation share marked "less likely" matched to the training refusal rate (cash 30.46%, card 40.03%), exact tie rule (section 6). Alternatives: *p* = 0.5; max-Youden; per-employment lines (not recommended) | A methodological convention, not an economically optimised line (section 6) | **Approved by you, 12 Dec 2026, 23:30** |
| **P5** | Clipping `LOAN_INCOME_RATIO` | 1st/99th training percentiles inside the pipeline, as repayment | Mine. Tree models are barely affected; it bounds extreme app inputs | **Approved by you, 12 Dec 2026, 23:30** |
| **P6** | Search space, budget and selection | Repayment's grid, 30 configurations (seed 42), the same for all set-ups; the ≤10-hour budget rule; selection by mean CV ROC-AUC | The runtime stop rule is kept; no silent reduction (section 4) | **Approved by you, 12 Dec 2026, 23:30** |

Approving this plan and decisions P1–P6 **does not authorise training**. T1a starts only on your separate
instruction.

## Appendix. Revision history

| Revision | Date | Change |
|---|---|---|
| 1 | 12 Dec 2026 | First draft, documentation only. Decision-year subset counts and blank-tenure counts per partition verified read-only from the preprocessed files (sections 2A, 8). No fitting, timing or test-set evaluation |
| 2 | 12 Dec 2026 | Documentation only, after the 23:17 review. Section 4: YB1 set-ups are early-stopped and CV-scored on all applications (the comparison population), with the `YEARS_BACK` ≥ 1 subset reported; the stated consequence is recorded; the budget-reduction rule is made explicit. Section 8: no-tenure-by-design and the historical job-not-started condition are reported separately. Section 15: the review's recommendations recorded (approve P1, P3–P6; reject P2), awaiting your decision; if P2 is rejected, approved O7 stands. No count, set-up definition, split or fold changed. No fitting, timing or test-set evaluation |
| 2.1 | 12 Dec 2026 | Documentation only, after the 23:27 review. Section 7: card <25 distinct clients (614) and all card group client counts added from the preprocessing report; XNA client counts noted as not yet recorded. Section 6A: cross-fitted evidence, in-sample validation fit and independent test calibration are labelled separately and never pooled. Section 4: YB1 is reported as excluding recent-year records from model fitting only, never as independent of recent-year information. No decision, count, set-up, split or fold changed |
| 2.2 | 12 Dec 2026 | Your decisions at 23:30 recorded: P1, P3, P4, P5, P6 approved; P2 rejected. card_D_YB1 removed from the set-ups (sections 1, 2, 4, 10); 8 set-ups, about 1,200 fold fits; approved O7 stands. Approval of the plan as a whole not yet recorded. Training not authorised |
| 2.2 (approved) | 12 Dec 2026 | **Approved by you at 23:32** ("yes i approve"). No content change. T1a not authorised |
