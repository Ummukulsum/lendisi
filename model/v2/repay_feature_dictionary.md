# Repayment model v2: feature dictionary (revision 3.1)

Status: **preprocessing implemented; feature, overlay and threshold decisions approved (11 Dec 2026); training
plan written (`repay_v2_training_plan.md`), awaiting review.** No model has been trained. Code: `model/v2/repay_features.py`; checks: `model/v2/preprocess_repayment.ipynb` and
`tests/test_repay_features.py`. Evidence for section 6 is in `model/v2/repay_history_coverage.ipynb`
(descriptive, training split only).

**Changes in revision 3.1 (decisions of 11 Dec 2026, evening):**
- No monotone constraint on `AGE_YEARS` or `YEARS_EMPLOYED` (decision 8). The EDA trends are recorded; the fitted
  relationships are inspected after training instead.
- Overlay: late-payment answers and current arrears give **caution notes only**. Nothing in the overlay changes
  the outcome or adjusts the score (section 2).
- No optional features are added to D1 (decision 5 closed).
- MSME: personal and business history collected separately, both overlays outside the frozen business model.
- Threshold rule: about 50% recall of defaulters on the validation partition, chosen separately for each
  set-up (section 8.1; exact rule in the training plan).
- Corrections: the clipping explanation (section 4.4) and the `AGE_YEARS` missing note (4.1). The instalment row
  in section 5 now shows that interest alone does not bring terms beyond about 4 years into the training range.

**Changes from revision 2 (decisions of 11 Dec 2026):**
- **No monotone constraint** on `LOAN_INCOME_RATIO`, `ANNUITY_INCOME_RATIO` or `ANNUITY_CREDIT_RATIO`.
- `DAYS_EMPLOYED = 365243` becomes `NaN`; `YEARS_EMPLOYED` is `NaN` for pensioners and people not working, in
  training and live alike.
- **Unknown categories are kept, not deleted.** The 4 `CODE_GENDER = XNA` rows stay in the data; their gender is
  set to missing and they are left out of gender-specific fairness calculations only (section 4.3).
- The exact groupings, missing-value rules and processing order are now fixed (sections 4.1–4.4).
- **The deployable model and the research experiments are kept apart by rule**, and compared under one fixed
  protocol: same split, same folds, same tuning budget, same metrics (section 8).
- A new training-vs-live mismatch is recorded: the app's instalment has no interest (section 5).
- Business v2 stays frozen. Approval decisions are recorded for later in appendix A; approval work has not started.

**Changes from revision 1 (revision 2):**
- The deployable and research sets are now strictly separated.
- The self-reported history question has been redesigned.
- The self-reported answer is proposed to sit **outside** the learned model (section 2).
- `i_avg_days_late` is defined as agreed.
- A consistency check now covers every deployable feature (section 5).
- The representativeness findings are in section 6.

---

## 1. Principles

1. **Deployable set:** only information Lendisi can collect on its form. It never depends on bureau or Home Credit
   records.
2. **Research set:** record-derived bureau and instalment features. Used only for comparison in Chapter 4; never
   deployed.
3. **Limited history is neutral by default.** Having no borrowing history is treated as neither a good nor a bad
   sign. It must not be scored as "clean", and must not be scored as "unknown, so assume the worst".
4. **Not answering is not clean.** "Prefer not to say" is kept apart from "paid on time".
5. **Repayment capacity is assessed from the other application information:** income, commitments, loan size,
   employment and household.
6. **Research counts stay missing (`NaN`) when no usable history exists**, never 0. They come with state and
   availability indicators.

---

## 2. The central methodological problem: the self-reported answer has no training data

`application_train.csv` contains no self-reported repayment answers. Any model input built from the new question can
therefore only be learned through a **proxy**: bureau or instalment records, mapped to the answer categories. That
mapping is weak, for five reasons:

| Problem | Effect |
|---|---|
| Different measurements: a remembered count of late payments vs a bureau month status or a settlement date | The size of any learned effect belongs to the proxy, not to the answer |
| The proxy cannot represent some answers | "Prefer not to say" has no equivalent in the records. "Never borrowed" is only approximated by "no bureau record" (some credits may simply be unreported) |
| 62% of training applicants have bureau records that cannot be used | They have no category at all, so the effect would be learned from the remaining 38% |
| Thin-file applicants are almost absent from the training data | Only 0.8% have neither a bureau record nor Home Credit instalments (section 6) |
| Self-reports cannot be checked, and applicants can choose their answer strategically | Any answer that scores worse than another teaches people to pick the better one |

### Options

| Option | What it means | Assessment |
|---|---|---|
| **A. History as a transparent overlay (recommended)** | The deployable model scores repayment risk from application features only. The self-reported history is a separate, rule-based check shown beside the model result, like the existing debt-service-ratio rule. Its rules are written, not learned, and are informed by the research results. | Honest about the measurement gap; no answer is "learned" from data that does not exist; easy to explain; nobody is penalised for having no history. Cost: the history answer does not change the model's number. |
| B. History as a model input via a proxy | Train the deployable model with a bureau-proxy category standing in for the answer | Learns effect sizes from a different measurement and a different population; cannot represent "prefer not to say"; repeats the v1 problem (an unvalidated mapping) in a new form. **Only as a research sensitivity check.** |
| C. A hand-set mapping into the model (v1 approach) | Set inputs to fixed values per answer | Already shown to be miscalibrated: "No late payments" was placed at about half its measured risk. **Rejected.** |

### Overlay rules (option A; approved 11 Dec 2026)

| Answer | Shown with the result | Effect on the outcome |
|---|---|---|
| Never had a loan, financing or credit card | "No credit history: the result is based on your income, commitments and employment." Plus tips for building a record | none (neutral) |
| Borrowed before; no payments due in the last 12 months | as above | none |
| Paid on time | "A lender will check this on your CCRIS/CTOS report." | none |
| Late 1–2 times in the last 12 months | caution note: lenders see late payments in CCRIS for 12 months | none (caution note only; no score adjustment) |
| Late 3 or more times | stronger caution; advice on settling and building on-time payments | none (caution note only; no score adjustment) |
| A payment is overdue now | Prominent warning, separate from the model result and the DSR rule: current arrears matter to lenders; settle them before applying. Worded as lender practice, not as a universal rule | none: **warning only**. Not an automatic "Not eligible yet": the answer is unverified, and lenders' policies differ |
| Prefer not to say | "The result assumes nothing about your history; a lender will check it." | none (neutral) |

The research comparison (section 8) shows how strongly recorded history relates to default; Chapter 4 can use it
to explain why the caution notes exist. **No self-reported answer changes the outcome or the score**: the answers
cannot be verified, and Lendisi should not present one lender's policy as a universal rule. (Revision 2 proposed
that current arrears would make the outcome "Not eligible yet"; that proposal was rejected on 11 Dec 2026.)

---

## 3. Assessment of the proposed answer categories

| Proposed category | Keep? | Reason | Revision |
|---|---|---|---|
| Never had a loan or credit card | **Keep** | Essential for B40 applicants and young adults; distinct from clean | Define what counts (see the wording below). Without that, a young person with a PTPTN loan or a buy-now-pay-later (BNPL) plan may answer "never" |
| Borrowed before and always paid on time | **Keep** | — | Limit it to **the last 12 months** (as CCRIS shows), and add "no payments due in the last 12 months" for past borrowers |
| Occasionally made late payments | **Keep, but anchor it** | "Occasionally" and "frequently" mean different things to different people, and someone with one loan has little to compare against | "Late 1–2 times in the last 12 months" |
| Frequently made late payments | **Keep, but anchor it** | as above | "Late 3 or more times in the last 12 months" |
| Payments currently overdue | **Separate question** | It is a different dimension: a person can be "late 1–2 times" *and* overdue now. Mixing it into one list forces a wrong choice | Its own yes / no / prefer-not-to-say question |
| Prefer not to say | **Keep** | Needed for consent and honesty | Offered on every history question; never treated as clean |

### Proposed form wording

**Q1. Have you ever had a loan, financing or credit card?**
Include PTPTN or other study loans, buy-now-pay-later (e.g. Atome, SPayLater), phone or motorcycle instalment
plans, car or personal financing, Ar-Rahnu, and credit or charge cards. Do not include money borrowed from family
or friends.
- Yes · No, never · Prefer not to say

**Q2 (if Yes). In the last 12 months, were any of your repayments late?**
- No, all on time · Late 1–2 times · Late 3 or more times · I had no repayments due in the last 12 months · Prefer not to say

**Q3 (if Yes). Is any repayment overdue right now?**
- No · Yes · Prefer not to say

Why counts rather than adjectives: anchored counts are easier to answer consistently. They also line up with how the
research features are banded (0 / 1–2 / 3+), which makes the Chapter 4 comparison clearer, **without claiming the
two are the same measurement**.

### MSME applicants: personal and business history

**Recommend collecting both separately.** For sole proprietors and partnerships, lenders usually look at the owner's
personal record as well as the business's, and an owner's personal arrears matter to a small business loan.
- **Business:** the same three questions about business financing, hire purchase, trade or supplier credit, and
  business credit cards.
- **Owner (personal):** the three questions above.

Caveat: the business model v2 is frozen and its training data (Polish company accounts) has no repayment history.
Both answers can therefore only feed the **overlay** for the business result, never the business model itself.

---

## 4. Deployable feature set (live model inputs)

Source: the Lendisi form. Training column: `application_train.csv`. Every feature exists in both places; problems
with consistency are in section 5.

| Feature | Training calculation | Live calculation (form) | Missing treatment | Interpretation |
|---|---|---|---|---|
| `AGE_YEARS` | −DAYS_BIRTH ÷ 365 | age | required | life stage |
| `employment_status` | NAME_INCOME_TYPE grouped into a form-aligned set | employment type | required | income stability |
| `YEARS_EMPLOYED` | −DAYS_EMPLOYED ÷ 365; **`NaN` for pensioners and the unemployed** (sentinel 365243) | years in current job; **`NaN` when status is pensioner or not working** | `NaN` = not applicable (structural) | job tenure |
| `CNT_CHILDREN` | CNT_CHILDREN | dependants (children) | required | household burden |
| `education` | NAME_EDUCATION_TYPE grouped | education level (Malaysian categories mapped) | required | — |
| `NAME_CONTRACT_TYPE` | cash vs revolving | loan type | required | product |
| `ANNUITY_INCOME_RATIO` | AMT_ANNUITY ÷ AMT_INCOME_TOTAL (this loan only) | this loan's instalment ÷ monthly income | required | affordability of this loan |
| `LOAN_INCOME_RATIO` | AMT_CREDIT ÷ AMT_INCOME_TOTAL | loan ÷ monthly income | required | size of the loan relative to income |
| `ANNUITY_CREDIT_RATIO` | AMT_ANNUITY ÷ AMT_CREDIT | instalment ÷ loan (≈ 1 ÷ term) | required | term |
| *(optional additions, if added to the form)* `NAME_FAMILY_STATUS`, `NAME_HOUSING_TYPE`, `FLAG_OWN_REALTY`, `OCCUPATION_TYPE` | as recorded | new form questions | required if asked | household and stability |

The optional additions are **not** in D1 and will not be added at this stage (decision 5, closed 11 Dec 2026). If one
were added later, an `Unknown` value (e.g. the 2 `NAME_FAMILY_STATUS = Unknown` rows) becomes missing, not a category.

### 4.1 Exact definitions (as implemented in `repay_features.py`)

| Column | Definition | Missing |
|---|---|---|
| `AGE_YEARS` | −DAYS_BIRTH ÷ 365.25 | no missing values in the training data |
| `employment_status` | NAME_INCOME_TYPE → five groups (table 4.2) | never |
| `YEARS_EMPLOYED` | −DAYS_EMPLOYED ÷ 365.25, after 365243 → `NaN`; then `NaN` whenever `employment_status` is `Pensioner` or `Not working` | structural `NaN` (55,407 rows: the 55,374 sentinel rows, i.e. 55,352 pensioners and 22 unemployed, plus 33 applicants with a recorded tenure whose status is pensioner (10), student (18) or maternity leave (5)) |
| `CNT_CHILDREN` | as recorded | never |
| `education` | NAME_EDUCATION_TYPE → four groups (table 4.2) | never |
| `IS_REVOLVING` | 1 if NAME_CONTRACT_TYPE = Revolving loans, else 0 | never |
| `ANNUITY_INCOME_RATIO` | AMT_ANNUITY ÷ AMT_INCOME_TOTAL (this loan only) | `NaN` where AMT_ANNUITY is missing (12 rows): genuinely missing, left for XGBoost |
| `LOAN_INCOME_RATIO` | AMT_CREDIT ÷ AMT_INCOME_TOTAL | never |
| `ANNUITY_CREDIT_RATIO` | AMT_ANNUITY ÷ AMT_CREDIT | as `ANNUITY_INCOME_RATIO` |

Categorical groups enter the model as **one-hot columns with fixed level lists written in the code** (e.g.
`emp_Working`, `edu_Higher education`). No encoder is learned, so training and live use the same columns by
construction. A value outside the lists stops processing with an error instead of being guessed.

### 4.2 Groupings (form-aligned, fixed in code)

| Group | Home Credit values (rows in the whole file) | Form value(s) today |
|---|---|---|
| `Working` | Working (158,774) | Working |
| `Commercial associate / self-employed` | Commercial associate (71,617), Businessman (10) | Commercial associate, Businessman ("Self-employed") |
| `State servant` | State servant (21,703) | State servant |
| `Pensioner` | Pensioner (55,362) | Pensioner |
| `Not working` | Unemployed (22), Student (18), Maternity leave (5) | Unemployed |

`Not working` has only 45 rows, so the model can learn almost nothing specific to it. It is kept as a level so a
live applicant who selects "Unemployed" is represented honestly; Chapter 4 must say that results for this group
rest on very little data.

| Education group | Home Credit values | Form value(s) |
|---|---|---|
| `Lower secondary` | Lower secondary (3,816) | same |
| `Secondary` | Secondary / secondary special (218,391) | Secondary / secondary special |
| `Incomplete higher` | Incomplete higher (10,277) | same |
| `Higher education` | Higher education (74,863), Academic degree (164) | Higher education, Academic degree |

### 4.3 Unknown categories and fairness groups

No row is removed for an unknown category. Fairness and subgroup labels are kept in a **separate table**
(`repay_v2_groups.parquet`), never in the model's inputs:

| Column | Definition | Unknown handling |
|---|---|---|
| `gender` | CODE_GENDER F / M | `XNA` (4 rows) → missing; the row stays in training and in every overall metric, and is left out of gender-specific metrics only |
| `age_band` | <25, 25–34, 35–44, 45–54, 55+ from `AGE_YEARS` | none occur |
| `income_type_group` | `employment_status` | `Not working` (45) is reported but too small for a reliable per-group metric; per-group metrics need at least 1,000 rows in the split being evaluated |
| `under_25` | `AGE_YEARS` < 25 | — |
| `no_bureau_record` | `bureau_state` = `no_bureau_record` | — |
| `thin_file` | no bureau record **and** no Home Credit instalment record | — |

### 4.4 Processing order

1. Read `application_train.csv` (read only) and the history table `data/processed/repay_history_applicants.parquet`.
2. Attach each applicant's partition from `repay_v2_split.json` and check that the split covers every applicant
   exactly once.
3. Build the deterministic columns (4.1, 4.2, sections 7 and 8.2). Nothing here looks at `TARGET` or at other rows.
4. Assign the 5 cross-validation folds inside the training partition (section 8.1) and save them.
5. Save `data/processed/repay_v2_features.parquet` (inputs for every feature set, plus id, partition, fold, target)
   and `data/processed/repay_v2_groups.parquet` (fairness and subgroup labels).
6. **Learned steps happen inside model fitting, not here.** Clipping each ratio to its 1st/99th percentiles is fitted
   on the training rows of each fold (then on the full training partition), stored with the model, and applied
   unchanged to validation, test and live inputs. Clipping **limits extreme values**: it caps live values outside
   the training range and keeps SHAP and what-if values readable. It is not neutral. Every value beyond a limit
   becomes the same value, so the model can no longer tell tail values apart, and its splits and predictions in
   the tails can change. A clipped vs unclipped D1 comparison is a possible later sensitivity check; it is not in
   the first training run.

**Not model inputs, handled by rules:**
- **Existing monthly debts:** used in the debt-service-ratio rule (≤ 60%), as now.
- **Self-reported repayment history:** the overlay (section 2).
- **Gender:** collected optionally for fairness monitoring only, as now.

**Removed from the deployable set:**
- EXT_SOURCE_1/2/3 and their mean.
- Every v1 feature the form does not collect and v1 filled with training averages: DAYS_REGISTRATION,
  DAYS_ID_PUBLISH, REGION_*, social-circle counts, AMT_REQ_CREDIT_BUREAU_* (bureau inquiries),
  HOUR/WEEKDAY_APPR_PROCESS_START, ORGANIZATION_TYPE, FLAG_OWN_CAR and the others listed in section 5.
- A feature that is always the same value at inference cannot help, and it makes explanations misleading.

---

## 5. Consistency check: features that cannot be built the same way in training and live

| Feature | Problem | Proposed resolution |
|---|---|---|
| All research features (section 7) | Not available live | Research only, by design |
| Self-reported history (Q1–Q3) | Not available in training | Overlay, not a model input (option A) |
| EXT_SOURCE_1/2/3 | Not available live; EXT_SOURCE_3 is present for only 3% of applicants with no bureau record, so it is bureau-derived | Excluded from deployable; the v1-style reference model only |
| v1 features filled with training averages (DAYS_REGISTRATION, DAYS_ID_PUBLISH, REGION_RATING_*, REGION_POPULATION_RELATIVE, OBS/DEF_*_SOCIAL_CIRCLE, AMT_REQ_CREDIT_BUREAU_*, HOUR/WEEKDAY_APPR_PROCESS_START, ORGANIZATION_TYPE, OCCUPATION_TYPE, NAME_FAMILY_STATUS, NAME_HOUSING_TYPE, FLAG_OWN_CAR, FLAG_OWN_REALTY) | Every live applicant gets the same constant | Drop, or add a form question and keep only those (decision) |
| `DEBT_INCOME_RATIO` (v1) | **Defect found:** in training it is *this loan's* annuity ÷ income (Home Credit has no other debts). The live app sends (this loan **+ existing debts**) ÷ income. Same name, different quantity. | Rename to `ANNUITY_INCOME_RATIO`, build it from this loan only in both places, and keep existing debts in the debt-service-ratio rule. (v1 is not changed; this is noted for v2.) |
| `YEARS_EMPLOYED` (v1) | Training clips pensioners and the unemployed to 0 (from the 365243 sentinel), while the app sends the years typed in | `NaN` for not-applicable in both training and live |
| `CNT_FAM_MEMBERS` (v1) | The app sets it to dependants + 1, which ignores a spouse | Drop, or ask household size directly |
| `NAME_INCOME_TYPE`, `NAME_EDUCATION_TYPE` | Home Credit categories (e.g. "Commercial associate", "Secondary / secondary special") do not match Malaysian options; gig and informal workers have no clear category | Group into a small form-aligned set in both training and live, with a documented mapping |
| Income period and currency | Ratios avoid currency, but they rely on income being on the same footing as the instalment (as concluded in v1) | Keep ratio-only money inputs; document the assumption |
| **Instalment without interest (new, revision 3)** | Home Credit's `AMT_ANNUITY` includes interest. The form's estimate is loan ÷ (years × 12), with no interest. Cash-loan `ANNUITY_CREDIT_RATIO` in training runs from 0.0221 to 0.1244 (about 8–45 months). The app's flat estimate falls **below every training value for any term of 4 years or more** (5 years: 1 ÷ 60 = 0.0167). It also understates `ANNUITY_INCOME_RATIO`. | Preprocessing takes the instalment as given and does not guess a rate. The live helper `prepare()` reports which inputs fall outside the training range, and the learned clip caps them. **Open decision for app integration:** estimate the instalment with a stated typical rate (as the approval v1 note already says it should), and state in Chapter 4 that Home Credit cash loans are shorter than many Malaysian personal-financing terms. **Clipping is not the fix.** It only stops extreme values reaching the model; it does not make a no-interest estimate represent an interest-bearing loan. **Interest alone is not enough either** (checked 11 Dec): with an amortising instalment at 6–15% a year, 3-year loans fall inside the training range, but 5-year loans are at or below the training minimum (0.0221) except at 15%, and 7- and 10-year loans are below it at every rate tested. Terms beyond about 4 years are outside what Home Credit's data covers, whatever the rate; the app must say so (or limit the term the repayment model scores). |
| `CNT_CHILDREN` vs the form's "dependants" | The training column counts children only; the form's dependants can include parents or other relatives | Kept as is; record the difference in Chapter 4, or reword the form question to children (decision at integration) |

---

## 6. Representativeness: who has usable credit history? (training split, 184,506 applicants)

| | Usable bureau history | Bureau record, unusable | No bureau record | Thin file (no bureau record and no Home Credit instalments) |
|---|---|---|---|---|
| Share of applicants | 23.7% | 62.1% | 14.3% | **0.8%** (1,427) |
| Default rate | 8.5% | 7.4% | 10.1% | 8.1% |
| Median age | 42.4 | 43.5 | 42.1 | 40.7 |
| Under 25 | 3.7% | 3.3% | 7.7% | 11.3% |
| Median income (Home Credit currency) | 157,500 | 144,000 | 135,000 | 157,500 |
| Higher education | 25.6% | 24.8% | 20.2% | 45.7% |
| Median years in job (if employed) | 4.8 | 4.6 | 3.6 | 2.6 |
| Commercial associate | 23.3% | 23.1% | 23.7% | 40.2% |
| EXT_SOURCE_3 present | 96.3% | 91.7% | **3.1%** | 6.2% |
| Credit-score AUC within the group | 0.71 | 0.73 | 0.69 | 0.75 (small n) |

**Findings**
1. Applicants **without** a bureau record are younger (7.7% under 25 against 3.7%), earn less, have less higher
   education and shorter job tenure, and default more (10.1% against 8.5%). Applicants with usable bureau history are
   **not** a random subset.
2. The Home Credit population is overwhelmingly credit-experienced and middle-aged: median age about 43, about 4%
   under 25, and only **0.8% truly thin-file**. Lendisi's target users (B40, young adults, first-time borrowers) are
   barely represented.
3. **This limits both models.**
   - The research model's history effects are learned from people with records and may not transfer to thin-file
     applicants.
   - The deployable model's application-feature effects are learned mostly from credit-experienced applicants too.
   - Chapter 4 should state this as a limitation and report deployable-model performance separately for applicants
     under 25 and for those with no bureau record (validation split).
4. EXT_SOURCE_3 is almost entirely absent without a bureau record, which confirms that the external scores are
   bureau-derived and unavailable to Lendisi.

---

## 7. Research feature set (Chapter 4 comparison only; never deployed)

All research features have **no live equivalent**. Window, state and missing rules are the same as in revision 1
(cleaning notebook policy).

### 7.1 Bureau (external credit; `bureau` + `bureau_balance`; months −12 to −1)

| Feature | Calculation | Missing treatment | Interpretation |
|---|---|---|---|
| `bureau_state` | `no_bureau_record` / `no_monthly_status` / `no_status_in_window` / `unusable_window` / `clean` / `delinquent` | never missing (one-hot) | why history is or isn't usable |
| `bureau_available` | 1 if `clean` or `delinquent` | never missing | usable history exists |
| `b_usable_months` | distinct window months with a status 0–5 | `NaN` if not available | exposure |
| `b_usable_account_months` | (credit, month) pairs with status 0–5, duplicate credits counted once | `NaN` | exposure |
| `b_delinquent_months` | distinct months with any credit at status 1–5 | `NaN` | months with something overdue (**not** a count of payments) |
| `b_delinquent_accounts` | distinct credits with status 1–5 | `NaN` | credits that went overdue |
| `b_delinquent_account_months` | (credit, month) pairs with status 1–5 | `NaN` | breadth × duration |
| `b_worst_status` | highest status 0–5 | `NaN` | severity: 1 = 1–30 days past due (DPD) … 5 = over 120 DPD or written off |
| `b_delinquent_months_band` | no usable history / 0 / 1–2 / 3+ | explicit level | banded months |

### 7.2 Home Credit instalments (internal; `installments_payments`; due −365 to −1)

| Feature | Calculation | Missing treatment | Interpretation |
|---|---|---|---|
| `inst_state` | `no_instalment_record` / `none_due_in_window` / `pending_only` / `clean` / `late` | never missing (one-hot) | why history is or isn't usable |
| `inst_available` | 1 if `clean` or `late` | never missing | usable history exists |
| `i_observed` | observed instalments (excludes pending) | `NaN` if not available | exposure |
| `i_late` | late-settled + unpaid-overdue instalments | `NaN` | count of late instalments |
| `i_late_rate` | `i_late ÷ i_observed` | `NaN` | share late |
| `i_max_days_late` | largest days late; unpaid-overdue counts as days overdue on the application day | `NaN` | worst lateness |
| `i_avg_days_late` | mean days late over **paid** observed instalments: on time = 0, paid late = actual days late; **unpaid-overdue excluded** | `NaN` if not available, or if every observed instalment is unpaid | typical lateness when paying |
| `i_unpaid_overdue` | instalments never settled, due ≥ 31 days before the application | `NaN` if not available | arrears at application |
| `i_late_band` | no usable history / 0 / 1–2 / 3+ from `i_late` | explicit level | banded count |

Sensitivity versions (`*_matured`, instalments due −365..−31 only) are kept for checks, not for the main comparison.

### 7.3 Where each research column comes from (revision 3)

- All bureau columns and `i_observed`, `i_late`, `i_late_rate`, `i_max_days_late`, `i_unpaid_overdue` are taken
  **unchanged** from the reviewed history table (`repay_history_applicants.parquet`).
- `i_avg_days_late` is not in that table. It is computed from `repay_instalments_consolidated.parquet` as
  defined above: instalments in the window with status `on_time` (0 days) or `late_settled` (actual days late),
  averaged per applicant. It is filled only for applicants in `inst_state` `clean` or `late`. As a check, the
  count of instalments it uses plus `i_unpaid_overdue` must equal `i_observed` for every applicant.
- `bureau_available`, `inst_available` and the two bands are derived from the states and counts.
- States enter the model as fixed one-hot columns (`bstate_*`, `istate_*`). Counts stay `NaN` when no usable
  history exists, so the model can tell "no history" apart from "zero late payments".
- The bands (`b_delinquent_months_band`, `i_late_band`) are kept for reporting and for R4. They are **not** added
  to R1–R3, because a tree already finds the same cut points from the counts, and a band would only split the
  explanation credit with its count.

### 7.4 The R4 proxy (sensitivity only, never deployed)

`proxy_history` maps the bureau record onto the form's Q2 answers: `no_bureau_record` → "never borrowed";
`clean` → "on time"; `delinquent` with 1–2 delinquent months → "late 1–2"; 3 or more → "late 3+"; every unusable
bureau state → "no usable record". "No usable record" and "prefer not to say" have no exact counterpart. That gap
is the reason the proxy is research only (section 2, option B).

**Monotone constraints (research models):** risk not lower as `b_delinquent_*`, `b_worst_status`, `i_late`,
`i_late_rate`, `i_max_days_late`, `i_avg_days_late` or `i_unpaid_overdue` rise. No constraints on exposure counts or
states.

---

## 8. Model comparison plan

### 8.0 The deployable model and the research experiments are kept apart by rule

- **D1 is the only candidate for Lendisi.** Its inputs are fixed by what the form collects (section 4), **not**
  by which experiment scores best.
- R0–R4 answer one research question: *how much repayment information does Lendisi give up by not having credit
  records, and what does recorded history say about the self-reported overlay?*
- A research result can never move a feature into D1. It may (a) inform the overlay rules in section 2, and
  (b) be reported in Chapter 4. Adding anything to D1 needs a form-collectable feature, a revision of this
  document and your explicit decision.

| Set-up | Inputs (exact columns in `repay_features.FEATURE_SETS`) | Role |
|---|---|---|
| **D1 deployable** | section 4 features only | **the candidate for Lendisi** |
| R0 reference | D1 + EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3 (missing left as `NaN`) | how much the unavailable scores add |
| R1 | D1 + bureau block (section 7.1, without the band) | research |
| R2 | D1 + instalment block (section 7.2, without the band) | research |
| R3 | D1 + bureau block + instalment block | research |
| R4 (sensitivity) | D1 + `proxy_history` (section 7.4) | how big a proxy effect would be; never deployed |

Every research set is **D1 plus one block**, so each difference measures one block.

### 8.1 One protocol for every set-up (fixed before any model is fitted)

| Item | Rule |
|---|---|
| Split | `repay_v2_split.json` (train 184,506 / validation 61,502 / test 61,503; seed 42). The same applicants in the same partition for every set-up |
| Folds | 5 stratified folds inside the training partition (seed 42), saved once in `repay_v2_cv_folds.json` and in the `cv_fold` column. Every set-up uses these exact folds |
| Model family | XGBoost, `tree_method="hist"`, no resampling, no class weighting (as decided for v1/v2) |
| Tuning | The same search space and the same budget (number of candidate configurations, same random seed) for every set-up, scored by mean cross-validated ROC-AUC on the training partition. Early stopping rounds chosen inside the folds only |
| Learned preprocessing | 1st/99th-percentile clipping of the three money ratios (`repay_features.CLIP_COLUMNS`), fitted inside each fold, then on the full training partition. Research counts are not clipped: they never meet live input |
| Monotone constraints | D1: none on the three ratios (decided). Research blocks: as in section 7.2 (risk not lower as delinquency measures rise). Age and years employed: **none** (decision 8). After training, their SHAP dependence is inspected and reported |
| Threshold | **About 50% recall of defaulters**, chosen separately for each set-up on its validation predictions: the highest threshold at which validation recall is at least 50% (exact rule in the training plan, section 6). The recall actually achieved is reported with precision, F1 and the share of applicants flagged. The same rule for D1 and R0–R4 |
| Metrics, every set-up | ROC-AUC and PR-AUC (cross-validated mean ± SD and validation); Brier score; recall, precision and F1 at the threshold; a paired bootstrap 95% interval (2,000 resamples of validation applicants) for each set-up's AUC difference from D1 |
| Subgroups, every set-up | the same metrics for applicants under 25 (validation: 2,430, 288 defaults), with no bureau record (8,903; 900) and thin-file applicants (475; 29). Thin-file results get bootstrap intervals and are reported as indicative only |
| Fairness, every set-up | DIR and EOD by gender (XNA left out), age band and income-type group, at the threshold |
| Test partition | Untouched until D1 is closed. Then every set-up is scored on it once, in one run, for reporting only. Nothing is changed because of test results |

### 8.2 Reported for D1
- overall, and separately for applicants under 25 and those with no bureau record;
- fairness by gender, age band and income type (as in v1).

---

## 9. Decisions for your approval

**Status on 11 Dec 2026**

| # | Decision | Status |
|---|---|---|
| 1 | Self-reported history as an overlay, not a model input (option A) | **Approved** 11 Dec |
| 2 | Overlay rules | **Approved** 11 Dec: late answers and current arrears give caution notes only; no outcome change, no score adjustment (section 2) |
| 3 | Questions Q1–Q3 | Wording as in section 3, with the borrowing examples kept. Recommended by the review; to be confirmed with the form at app integration |
| 4 | MSME history | **Approved** 11 Dec: personal and business history collected separately, both overlays outside the frozen business model |
| 5 | Deployable features | **Approved**: D1 core only (section 4.1); no optional features added |
| 6 | Fix the two v1 inconsistencies | **Approved**: this-loan-only `ANNUITY_INCOME_RATIO`; `YEARS_EMPLOYED` `NaN` for pensioners and people not working |
| 7 | Comparison plan | **Approved**, with the fixed protocol in section 8.1 |
| 8 | Monotone constraints on `AGE_YEARS` and `YEARS_EMPLOYED` | **Approved: none** in the first v2 run. EDA trends recorded; fitted relationships inspected after training |
| 9 | How the app estimates the instalment (section 5) | **Open, must be settled before app integration**: a stated interest rate, plus handling of terms beyond about 4 years |
| 12 | Threshold rule | **Approved** 11 Dec: about 50% recall per set-up on validation (section 8.1) |
| 10 | No monotone constraint on `LOAN_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `ANNUITY_CREDIT_RATIO` | **Approved** |
| 11 | Unknown categories kept; XNA gender left out of gender metrics only | **Approved** |

The revision 2 list follows for reference.

1. **Option A:** the self-reported history becomes a transparent overlay, not a model input.
2. **The overlay rules** in section 2. In particular: does "overdue now" make the outcome "Not eligible yet"? Should
   the "late" answers have any effect beyond a caution note?
3. **The redesigned questions** Q1–Q3 (anchored counts, a separate current-arrears question, the definition of
   borrowing, prefer-not-to-say on each).
4. **MSME:** collect personal and business history separately, used in the overlay only (the business model stays
   frozen).
5. **Deployable features:**
   - Drop the median-filled v1 features, or add any of family status, housing, property ownership or occupation to
     the form.
   - Group employment and education into form-aligned categories.
6. **Fix the two v1 inconsistencies in v2:** the debt-ratio definition and years-employed for pensioners and the
   unemployed.
7. **The comparison plan** in section 8, including the thin-file subgroup reporting.

## 10. Unresolved methodological issues (to document, not to solve now)

- **The answers cannot be validated against data.** Their accuracy and their relation to default in Lendisi's
  population are unknown. Only real-world data collection could validate them.
- **Population mismatch:** Home Credit's applicants (median age about 43, 0.8% thin-file, non-Malaysian) differ from
  Lendisi's target users. All models inherit this.
- **Strategic answering:** with unverifiable answers, "paid on time" is always the best-scoring choice. The overlay
  limits harm by only acting on current arrears. Lendisi is a guidance tool, and its results must say a lender will
  verify.
- **A deployable model without credit scores will rank risk less well than v1 claimed.** That loss is the honest cost
  of using only information Lendisi can actually collect, and section 8 measures it.

---

## Appendix A. Decisions recorded for the other models (11 Dec 2026; not yet implemented)

**Approval v2: not started.** Recorded here so the decisions are not lost; the approval preprocessing will get its
own specification before any code is written.

1. Separate cash-loan and revolving-card models.
2. `INSTAL_INCOME_RATIO` dropped (Home Credit's instalment vs the app's estimate; it adds little: AUC 0.531 cash,
   0.517 cards).
3. Reuse the client assignments in `repay_v2_split.json`, **after verifying** that they cover the approval
   dataset (clients in the approval data but not in the split need a stated rule).
4. Job tenure `NaN` where the applicant had not yet started that job at the original decision date (13.8% of rows).
5. Unknown categories (XNA gender, unknown family status) are not discarded; unknown gender is left out of
   gender-specific fairness calculations only.

**Business (MSME) v2: frozen.** No further feature engineering.
