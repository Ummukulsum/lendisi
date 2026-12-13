# Approval model v2: feature specification and dictionary

**Revision 2 (third amendment) · APPROVED by you on 12 Dec 2026, 22:49.**
- **Your approval:** "i approve and begin the preprocessing". It covers:
  - the five open decisions as proposed: O12 (c), O6 (b), R1 (a), R2 (a) and O4 (a);
  - the decisions agreed in review: O1–O3, O5 and O7–O11;
  - the specification as a whole.
- **Preprocessing is authorised** (12 Dec 2026, 22:49): building the approval inputs and running the §10
  verifications.
- **Training is NOT authorised.** It needs a training plan and your separate instruction.
- No app or v1 file may change.
- Revision 2 answers your review of revision 1 (appendix B):
  - retrospective profile features are a separate class, with an open decision (O12);
  - the cross-validation fold check is a required verification, and it has been run (§4.2);
  - O4 is proposed as option (a): the recorded employment type is kept for all rows;
  - O7 is defined precisely;
  - a principle on what the model's accuracy does and does not show is added (§1, item 6).
- The second amendment (appendix B) is documentation only:
  - it distinguishes genuine requested card limits from substituted `AMT_CREDIT` values, and reopens O6 as an open
    decision;
  - it clarifies that the recorded instalment is an inclusion criterion, not an input (§2);
  - it clarifies the status of the `A_DT` research reference (§6.3, O12);
  - it checks the employment fairness groups against the repayment specification (§7).

  **No new verification or EDA was performed for this amendment.** Figures needing a data operation are marked
  *requires verification*.
- The third amendment (appendix B) is documentation only, following the review of the second amendment:
  - R1 now has a proposal, (a) applications, with distinct client counts reported alongside;
  - uncertainty estimates are proposed to resample clients, not applications (new decision R2);
  - §2 states that the instalment condition is inherited from the EDA and is not part of the conceptual
    prediction point;
  - recounting under O6 (b) is made explicit;
  - the excluded substituted-limit rows are stated to stay in the research dataset.

  No new verification or EDA was performed.

**Sources used.**
- `eda/02_approval_eda.ipynb` (findings #1–16);
- the v1 approval model (`model/train_approval_model.py`, `model/approval_report.txt`, `model/predict.py`);
- the decisions recorded in appendix A of `repay_feature_dictionary.md` (11 Dec 2026);
- the advisory design spec;
- repayment training plan revision 4, including its section 7 on fairness, and `repay_features.py`;
- two read-only verifications made for revision 2: split coverage (§4.1) and cross-validation fold coverage (§4.2).
  Both streamed the data files with the standard library; nothing was written.

The EDA was not repeated.

---

## 0. What the approval model is for

**Question.** Would a lender accept this application, as the applicant has stated it? That means the product,
the requested amount or limit and, for cash loans, the term, together with the applicant's profile.

**Role in Lendisi.** The approval model now sets the **headline** of the result (advisory design spec):
1. BNM card rules;
2. DSR;
3. the approval model, worded "favourable / less likely", never "approved / declined".

The repayment model is advisory only. So the approval model's quality and fairness carry more weight than they
did in v1.

**What it learns.** It learns past lender behaviour at Home Credit, including any bias in those decisions. It
does not learn creditworthiness, and the refusal reasons are undocumented (EDA #6). How this limits the
interpretation of its accuracy is set out in §1, item 6.

---

## 1. Principles

These follow the repayment specification, applied to approval.

1. **Decision-time availability.** An input must describe something knowable at the original decision date of
   the past application. Where the data records it later, that is stated, and the input is admitted only with
   your approval (section 5). Where a value's decision-time status is **uncertain**, it is labelled as uncertain,
   not as known (§5, card limits).
2. **Deployable inputs** are only what the Lendisi form collects. **Research inputs** are never deployed and are
   used only for comparison.
3. **Recorded decisions are preserved** (appendix A). This specification does not revisit them:
   - separate cash and card models;
   - `INSTAL_INCOME_RATIO` dropped;
   - client-level split reuse;
   - tenure set to `NaN` where the job had not started;
   - unknown categories kept.
4. **No process or post-decision fields.** Home Credit's own process (channel, portfolio, product combination and
   so on) and anything recorded after the decision are never inputs.
5. **Unknown stays unknown.** Missing or not-applicable values stay `NaN` or a named category. They are never
   filled with a value that implies a fact.
6. **Accuracy is not endorsement.** The model reproduces historical lender decisions, including undocumented
   refusal reasons and possibly biased ones.
   - A high AUC shows that the model predicts **what the lender did**. It does not show that the decisions were
     appropriate, fair or about real risk.
   - The report and every applicant-facing message keep this distinction: "lenders with similar past decisions
     would be less likely to accept", never "you should be refused".
7. **Two classes of profile input** (§5.1). *Decision-time* features can be reconstructed at the original decision
   date. *Retrospective proxies* were recorded at a later application and stand in for the historical value.
   Whether proxies may be used at all is open decision O12. Until it is answered, no proxy is part of an approved
   feature set.
   - **Employment type is a retrospective proxy for every row** (O4). The recorded `NAME_INCOME_TYPE` is used as
     is, in the five repayment groups, including the 13.8% of rows where the current job started after the
     decision. It may differ from the applicant's actual employment type at the decision date. This holds even
     where the current job started before the decision.
   - **Tenure is unaffected.** It is reconstructed at the decision date and left `NaN` where the current job had
     not started (A4). The existing treatment of pensioners, people not working and the 365243 placeholder is
     unchanged.

---

## 2. Prediction point and label

| Item | Definition |
|---|---|
| Prediction point | An application that **states a request**: cash loans with a requested amount and a term; cards with a requested limit. Whether card rows whose limit is a substituted `AMT_CREDIT` belong to the primary card population is **open (O6)** |
| Dataset inclusion criteria (historical data only) | The EDA scope rule requires **both products** to have `AMT_ANNUITY` (instalment) and `CNT_PAYMENT` (term) recorded, as well as a requested amount or limit. This removes applications refused at first screening, before any terms existed (EDA #2). **The recorded instalment is an inclusion criterion only. It is not a model input:** `INSTAL_INCOME_RATIO` is dropped (A2) and instalment ÷ amount is excluded (O3). The instalment condition is **inherited from the EDA's historical scope rule. It is not part of the conceptual prediction point**, and Lendisi does not need to collect an instalment for the approval model to operate. For cards, the term is always 0 (no fixed term) |
| Label `REFUSED` | 1 if `NAME_CONTRACT_STATUS` = Refused; 0 if Approved |
| Excluded statuses | Canceled and Unused offer: withdrawn by the client, not decided by the lender (EDA #1) |
| Products | Cash loans → **cash model**; Revolving loans → **card model** (decision A1). Consumer (point-of-sale) loans excluded |
| Grain | One row per past application (`SK_ID_PREV`). Earlier submissions are kept as separate requests (EDA #3) |

---

## 3. Population and scope

| Step | Applications | Clients |
|---|---|---|
| `previous_application.csv` | 1,670,214 | 338,857 |
| Approved or Refused, cash or revolving | 625,773 | — |
| States a request (in scope, EDA rule including substituted card limits) | 594,626 | 207,775 |
| Client has no profile in `application_train.csv` (excluded; see §4) | −90,807 | −30,511 |
| **Modelling population, as verified (§4.1)** | **503,819** (31.0% refused) | **177,264** |
| … cash loans | 383,431 (30.5% refused) | 146,953 |
| … cards, all | 120,388 (32.5% refused) | 96,666 |
| … cards with a recorded requested limit (`AMT_APPLICATION` > 0) | 71,675 (40.1% refused; EDA) | *requires verification* |
| … cards whose limit is a substituted `AMT_CREDIT` | 48,713 (21.3% refused; EDA) | *requires verification* |

**What each O6 option means for the population.** The figures below are arithmetic on the counts above. The
partition-level and client counts need a data operation and are not stated.

| O6 option | Card model population | Total modelling population |
|---|---|---|
| (a) keep substituted rows in the primary card model | 120,388 rows (32.5% refused) | 503,819 rows |
| (b) exclude them from the primary card model's training and evaluation | 71,675 rows (40.1% refused) | 455,106 rows (383,431 + 71,675) |
| Partition and fold counts under (b) | *Requires verification* (train / validation / test card rows, clients, refusal rates; fold balance) | — |

**Excluded and out of scope (stated in the report).** 31,147 decided applications (5.0%) have no recorded request.
95% of them were refused at first screening, and they make up 13.7% of all refusals (EDA #2). The model does not
cover refusals made before terms existed.

**Card rows whose limit is a substituted `AMT_CREDIT`.** There are 48,713 such rows after the join (EDA #4). In
these rows `AMT_APPLICATION` = 0, and `AMT_CREDIT` is used as the requested limit. Whether these values were known
at the original decision is **uncertain** (§5). Whether they are kept in the primary card model is **open (O6)**.
Under O6 (b) they are excluded from the primary model's **training and evaluation** only. They are **not
discarded**: they stay in the research dataset, are reported separately, and are used in the with-them
sensitivity comparison.
The flag `AMOUNT_FROM_LIMIT` is **never an input**, because it is a recording artefact linked to the outcome
(§6.4).

---

## 4. Split and folds

### 4.1 Coverage of the repayment client split (verified 12 Dec 2026)

**Decision A3.** The approval model reuses the client assignments in `repay_v2_split.json`, after coverage is
verified. Verification streamed `previous_application.csv.zip`, `application_train.csv` and the split file,
read-only; nothing was written.

| Check | Result |
|---|---|
| `application_train.csv` clients in the split | 307,511 of 307,511 (100%); the split has no other clients |
| Modelling-population clients (in scope, joined) in the split | **177,264 of 177,264 (100%). Unmatched: 0** |
| In-scope clients with **no** `application_train` profile | **30,511 clients, 90,807 applications** |

The 30,511 clients belong to the competition's unlabelled `application_test.csv`. Their profile exists only
there.

**Partitions of the modelling population** (as verified, with substituted card limits included).

| Partition | Clients | Cash rows (refused) | Card rows (refused) | Share of rows |
|---|---|---|---|---|
| Training | 106,309 | 229,841 (30.5%) | 72,128 (32.3%) | 59.9% |
| Validation | 35,559 | 76,667 (31.0%) | 24,228 (32.7%) | 20.0% |
| Test | 35,396 | 76,923 (30.3%) | 24,032 (32.9%) | 20.0% |

If O6 (b) is chosen, the card rows per partition change. They **require verification**, and are not estimated
here.
- **Assignments do not change.** Excluding rows does not change any client's partition or fold.
- **The card datasets do change**, so these must all be **recalculated** for the O6 (b) population in
  preprocessing, and reported before any training:
  - card row and client counts per partition;
  - refusal rates per partition;
  - fold balance.

**Reading.**
- The split was stratified on repayment default, not refusal. Even so, refusal rates differ by less than 0.7
  percentage points across partitions for each product, so the split is balanced for approval.
- All applications by one client fall in one partition, for both products. This keeps a refusal and its revision
  together (EDA #3).
- No client is in approval training and repayment test, or the reverse.
- The training clients' 5 cross-validation folds can be reused from `repay_v2_cv_folds.json` (decision O8). This
  is a separate check, reported in §4.2.

**The unmatched clients (decision O1, agreed in review).** The 30,511 clients have no `application_train`
profile. The proposal is to **exclude** them and not assign them to any partition: they have no label in the
repayment data and no age, income or employment in the training file. The alternative, joining
`application_test.csv` and assigning them to partitions, would create new assignments outside the frozen split.
It is not proposed.

### 4.2 Cross-validation fold coverage (verified 12 Dec 2026, read-only)

`repay_v2_cv_folds.json` assigns every repayment training client to one of 5 folds (seed 42; stratified on
repayment default). No new folds were generated.

| Required check | Result |
|---|---|
| Every approval training client has a fold | **Yes**: 106,309 of 106,309; none missing |
| No validation or test client appears in the fold file | **Yes**: all 184,506 fold entries are training-partition clients; validation 0, test 0 |
| No client is listed in more than one fold | **Yes**: 0 duplicates |
| All applications of one client fall in one fold | **Yes**: 0 clients span more than one fold |
| Filtering into cash and card datasets preserves the assignment | **Yes**: the fold is a property of the client. The 39,851 training clients with both cash and card applications are in the same fold in both models |

**Balance after filtering** (substituted card limits included):

| Fold | Cash rows (share; refused) | Card rows (share; refused) |
|---|---|---|
| 0 | 45,393 (19.7%; 30.2%) | 14,307 (19.8%; 32.2%) |
| 1 | 45,845 (19.9%; 30.5%) | 14,423 (20.0%; 31.9%) |
| 2 | 45,835 (19.9%; 30.3%) | 14,492 (20.1%; 32.6%) |
| 3 | 46,373 (20.2%; 30.8%) | 14,470 (20.1%; 32.8%) |
| 4 | 46,395 (20.2%; 30.6%) | 14,436 (20.0%; 32.2%) |

Under O6 (b), card fold balance **requires verification**.

**Requirement.** The preprocessing notebook must repeat all five checks as assertions before writing any approval
file, for the card population chosen under O6. If any fails, it stops, and new folds are proposed to you; they are
not generated silently.

---

## 5. Decision-time availability audit

The approval rows are **past** applications. The applicant profile comes from `application_train.csv`, which
describes the client at their **later, current** application: a median of 1.6 years and up to 8 years later
(EDA #7). Every candidate input is classified below.

| Input | Known at the original decision? | Treatment |
|---|---|---|
| Requested amount (`AMT_APPLICATION` > 0) | **Yes**: part of the request | Input (cash and cards) |
| Substituted card limit (`AMT_CREDIT` where `AMT_APPLICATION` = 0) | **Uncertain**: not established (see below) | Used as the request only under O6 (a); **open (O6)** |
| Term (`CNT_PAYMENT`), cash | **Yes**: part of the request | Input (cash) |
| Term, cards | Always 0, meaning no fixed term | Not an input (constant in the card model) |
| Instalment (`AMT_ANNUITY`) | **Yes**, but it is Home Credit's priced instalment; Lendisi only estimates it (repayment decision 9 is open) | **Not an input.** Used only as a dataset inclusion criterion (§2). `INSTAL_INCOME_RATIO` dropped (A2); instalment ÷ amount excluded (O3) |
| Age (`DAYS_BIRTH`) | **Yes, after winding back** by `DAYS_DECISION` | Input, at the decision date |
| Years employed (`DAYS_EMPLOYED`) | **Yes, after winding back.** If the current job started after the decision (13.8% of rows), tenure at the decision is unknown | Input, wound back; `NaN` where the job had not started (A4) or there is no tenure |
| Employment type (`NAME_INCOME_TYPE`) | **No, recorded later.** It may have changed in any row, including the 13.8% where the current job started after the decision | Retrospective proxy (O12). The recorded type is used for all rows (O4, proposed (a)) |
| Education (`NAME_EDUCATION_TYPE`) | **No, recorded later.** It may have risen since | Retrospective proxy (O12) |
| Children (`CNT_CHILDREN`) | **No, recorded later.** It may have changed since | Retrospective proxy (O12) |
| Income (`AMT_INCOME_TOTAL`) | **No, recorded later.** It is likely to overstate income at the time of a refusal (EDA §6) | Retrospective proxy (O12); used only as the denominator of loan ÷ income; recency check (O5) |
| External scores `EXT_SOURCE_1–3` | **No, recorded later**, and not collectable by Lendisi | Research only (O2) |
| Gender (`CODE_GENDER`) | Yes | **Never an input.** Fairness attribute only |
| `DAYS_DECISION` | Yes, but it is relative to the later application and carries a data-construction effect (EDA #8) | **Never an input.** Used only to wind back age and tenure, and for the decision-year diagnostic (O7) |
| Product combination, portfolio, product type, yield group | Set by the lender with or after the offer | Never |
| Channel, client type, seller place, cash purpose, `NAME_TYPE_SUITE`, weekday and hour | Home Credit's process, not the applicant | Never (EDA #16) |
| `AMT_CREDIT` for cash loans | It is the amount **offered**, which differs from the request in 73% of approvals | Never |
| `AMT_GOODS_PRICE`, down payment, interest rates | Not asked by Lendisi; mostly empty or irrelevant for cash and cards | Never |
| `DAYS_FIRST_DRAWING`, `DAYS_FIRST_DUE`, `DAYS_LAST_DUE*`, `DAYS_TERMINATION`, `NFLAG_INSURED_ON_APPROVAL` | **After the decision**: 100% missing if refused | Never: leakage (EDA #5) |
| `CODE_REJECT_REASON` | **Is the decision** | Never |
| `AMOUNT_FROM_LIMIT` | A recording artefact linked to the outcome | Never an input (§6.4) |
| Bureau or instalment history (`bureau*.csv`, `installments_payments.csv`) | Only if dated before the decision; the files would need time-filtering against each row's decision date | Not proposed (O2) |

**Substituted card limits: what the EDA does and does not show (EDA #4, §3.2).**

What the EDA reports:
- **Cards with both values recorded** (87,323 applications before the join):
  - `AMT_CREDIT` equals `AMT_APPLICATION` in 96.4% of them: 98.0% of approved and 94.0% of refused applications.
  - In the 3.6% that differ, approved cards were typically granted less than requested (median `AMT_CREDIT` ÷
    request 0.5 for approved, 0.86 for refused). So for some approved cards, `AMT_CREDIT` is the **granted**
    limit.
- **Cards with `AMT_APPLICATION` = 0** (portfolio "Cards"): `AMT_CREDIT` is recorded for 96.6% of approved and
  99.9% of refused applications.
- **After the join:** substituted rows are refused 21.3% of the time, against 40.1% for cards with a recorded
  request.

What the EDA does not establish:
- **The 96.4% agreement was measured on cards that had a request.** It cannot be checked on the substituted rows,
  which have no request to compare with. It does not show that their `AMT_CREDIT` is a requested limit.
- The EDA does not establish whether, in substituted rows, `AMT_CREDIT` was a limit the applicant requested, a
  limit proposed by the lender before the decision, or a limit granted with or after approval.
- Being recorded for both outcomes argues against the value being filled in **only** after approval. It does not
  show that the value was known before the decision.
- The different refusal rate shows that the substituted rows differ systematically from rows with a recorded
  request. It does not show why.

**Conclusion.** The decision-time status of substituted `AMT_CREDIT` values is **uncertain**. They cannot be
described as valid decision-time inputs. Using them risks a form of outcome leakage: for approved rows, the value
may reflect the decision.

### 5.1 Decision-time features and retrospective proxies

| Class | Inputs | Basis |
|---|---|---|
| **Decision-time** | Requested amount or limit (`AMT_APPLICATION` > 0); term (cash); product (separate models); age at the decision; tenure at the decision | Part of the request, or exactly reconstructable with `DAYS_DECISION` |
| **Uncertain decision-time status** | Substituted card limit (`AMT_CREDIT` where `AMT_APPLICATION` = 0) | Not established (§5); open (O6) |
| **Retrospective proxy** | Income (as the denominator of loan ÷ income); employment type; education; number of children | Recorded at the later application, a median 1.6 years and up to 8 years afterwards. Each may have changed |
| **Research only** | External scores `EXT_SOURCE_1–3` | Recorded later, and not collectable by Lendisi |

**What each proxy can get wrong.**

| Proxy | How it can differ from the value at the decision | Detectable? |
|---|---|---|
| Income | Raised or cut by a job change, promotion or retirement | No |
| Employment type | Changed, even where the current job started before the decision (for example, working then, pensioner now) | Partly: the 13.8% whose current job started after the decision are known to have changed job, but not whether the type changed. The recorded type is used for all rows (O4); the limitation applies to every row, including those whose job started before the decision |
| Education | Higher qualifications gained since | No |
| Children | Births, or children leaving the household | No |

**Why the proxies cannot simply be dropped.**
- Without income there is no affordability ratio. The only remaining measure of the request would be the raw
  amount, which is in Home Credit's currency and has no RM meaning in the app.
- A decision-time-only model would use term, age and tenure only. It is not deployable as a useful approval
  model, but it can be fitted as a **research reference** (`A_DT`, §6.3) to give context for how much the proxies
  contribute (O12, option c).

**The recency check covers every proxy (O5).** Proxies are most likely to be accurate when the decision was close
to the later application. Performance and the main SHAP shapes are reported separately for decisions made within 1
year and those made earlier. This exposes the mismatch; it does not remove it.

---

## 6. Feature dictionary

**Conventions.**
- Money is on Home Credit's monthly footing for instalment and income, as in repayment v2 and v1.
- Ratios are unit-free, so the app's RM values map onto the same scale.
- The groupings reuse `repay_features.py` (`EMPLOYMENT_GROUPS`, `EDUCATION_GROUPS`, `NO_TENURE`), so approval and
  repayment encode the profile identically.

### 6.1 Deployable-equivalent inputs: cash model (proposed: 14 inputs; subject to O12)

| Name | Definition | Missing / special values | App source (form) |
|---|---|---|---|
| `LOAN_INCOME_RATIO` | `AMT_APPLICATION` ÷ `AMT_INCOME_TOTAL` | None in scope | loan amount ÷ monthly income |
| `TERM_MONTHS` | `CNT_PAYMENT` | None in scope (cash) | loan term × 12 |
| `AGE_YEARS` | (−`DAYS_BIRTH` + `DAYS_DECISION`) ÷ 365.25: age **at the decision** | None | age |
| `YEARS_EMPLOYED` | (−`DAYS_EMPLOYED` + `DAYS_DECISION`) ÷ 365.25: tenure **at the decision** | `NaN` if the result is < 0 (job not yet started, A4); `NaN` for Pensioner / Not working and the 365243 placeholder (as repayment) | years employed (`NaN` for pensioner / not working) |
| `CNT_CHILDREN` | As recorded (later) | None | dependants |
| `emp_*` (5 one-hot) | Recorded `NAME_INCOME_TYPE` grouped as in repayment: Working, Commercial associate / self-employed, State servant, Pensioner, Not working. Used for **all** rows, including those whose current job started after the decision (O4). A retrospective proxy: it may differ from the applicant's employment type at the decision date | None | employment type |
| `edu_*` (4 one-hot) | `NAME_EDUCATION_TYPE` grouped as in repayment | None | education |

**Proxy status.** `LOAN_INCOME_RATIO` (through income), `CNT_CHILDREN`, `emp_*` and `edu_*` are retrospective
proxies (§5.1). They enter only if O12 permits them.

Instalment ÷ amount (`ANNUITY_CREDIT_RATIO`) is **not** included unless you decide otherwise (O3). The term
already carries most of its information for cash loans, and Lendisi only estimates the instalment. The recorded
instalment is a dataset inclusion criterion only (§2).

### 6.2 Deployable-equivalent inputs: card model (proposed: 13 inputs; subject to O12)

The inputs are the same as the cash model, **without `TERM_MONTHS`**, which is always 0 for cards. That gives 13:
loan ÷ income, age, tenure, children, the five `emp_*` columns and the four `edu_*` columns. Employment type and
tenure are treated exactly as in §6.1: the recorded type for all rows (O4), and tenure left `NaN` where the job had
not started (A4).

**`LOAN_INCOME_RATIO` for cards depends on O6.** The input count is 13 under either option; only the rows change.

| O6 option | Numerator | Rows in the primary card model |
|---|---|---|
| (a) | `AMT_APPLICATION` where > 0; otherwise the substituted `AMT_CREDIT` (decision-time status uncertain) | 120,388 |
| (b) | `AMT_APPLICATION` only (> 0): a genuine requested limit | 71,675; the 48,713 substituted rows are reported separately |

The app source is the card limit the applicant enters ÷ monthly income. That is always a requested limit,
matching option (b)'s definition.

### 6.3 Research inputs (never deployed)

| Set | Adds | Purpose |
|---|---|---|
| `A_R0` (cash and cards) | `EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3`: recorded later | A ceiling reference, like repayment's R0. It shows how much of v1's performance came from bureau scores Lendisi cannot collect |
| `A_DT` (cash and cards), **only if O12 (c)** | Decision-time inputs only: term (cash), age and tenure at the decision, and log raw requested amount (research only: currency-specific, so never deployable) | Gives context for how much the retrospective proxies contribute |

**Status of `A_DT`.**
- **Not a deployable model.** Lendisi will never use it.
- **Its raw requested amount is in Home Credit's currency.** It has no direct meaning in RM and cannot be supplied
  by the Lendisi form.
- **Its results are a research comparison, not a competing deployment candidate.** They are not used to choose
  between deployable models and cannot replace one.
- **Its only purpose** is to give context for how much the retrospective profile proxies contribute, by comparing
  it with the deployable-equivalent model on the same rows.

Bureau and instalment history sets (like repayment R1–R3) are **not proposed** (O2). They would need every record
filtered to before each past decision date, and repayment showed they add little.

### 6.4 Never inputs

These are listed so that none can be added silently:
- gender;
- `DAYS_DECISION` and decision year;
- `AMOUNT_FROM_LIMIT`. It may be used only to **select or report** rows under O6 (to exclude the substituted rows,
  or to report them separately); never as a model input;
- `CODE_REJECT_REASON`;
- all post-decision columns (§5);
- product combination, portfolio, product type and yield group;
- channel, client type, seller place, purpose, suite, weekday and hour;
- `AMT_CREDIT` for cash;
- goods price, down payment and interest rates;
- `INSTAL_INCOME_RATIO` (A2), and the recorded instalment in any form (§2);
- in the deployable sets, any external score or a proxy for one.

---

## 7. Fairness attributes (evaluation only; never inputs)

| Attribute | Groups | Notes |
|---|---|---|
| Gender | F, M | XNA rows are kept in training. They are left out of the gender metrics only (A5), as in repayment |
| Age band | <25, 25–34, 35–44, 45–54, 55+ | Age **at the decision** (wound back), the same bands as repayment |
| Employment (income) type group | Working, Commercial associate / self-employed, State servant, Pensioner. `Not working` is reported but excluded from the metric if it has fewer than 1,000 in validation | The same groups and rule as repayment (see below). Recorded later: a caveat |

**Consistency check against the repayment fairness specification** (training plan revision 4, section 7, and
`repay_features.py`). This is a document check only; no data was read.

| Item | Repayment | Approval (this specification) | Consistent? |
|---|---|---|---|
| Group source | `employment_status`: `NAME_INCOME_TYPE` mapped by `EMPLOYMENT_GROUPS` into 5 groups (`group_labels()`) | The same mapping and 5 groups (O4) | **Yes** |
| Groups in the metric | Groups with at least 1,000 in validation. Working, Commercial associate / self-employed, State servant and Pensioner qualified; `Not working` (11 in validation) was reported but excluded | The same rule | **Yes**, as a rule |
| Unit for the 1,000 threshold | Applicants: one row per client | Applications: one row per past application, and a client can have several | Not settled by the repayment source. **Proposed (R1 (a)): applications**, the approval evaluation unit, with distinct client counts reported alongside. Pending your decision |
| Approval validation size of `Not working` | — | Not known | **Requires verification**, per product: application **and** distinct-client counts. The four-group list is frozen on validation before test, as repayment froze its list in T2 for T4 |
| Gender exclusion | XNA left out of gender metrics only | The same (A5) | **Yes** |
| Age bands | Age at the current application | Age at the past decision (wound back) | Same bands. The reference date differs by design |

**Unit of evaluation and uncertainty (R1, R2).**
- **Metrics per application** (R1 (a), proposed). Approval predicts a decision for each application, so its
  performance and fairness metrics are computed per application. Repeat applications are part of the historical
  decision behaviour being modelled.
- **Distinct client counts are reported alongside** application counts for every group. This shows whether a group
  of 1,000 applications rests on far fewer people.
- **Intervals resample clients, not applications** (R2, proposed). Applications by the same client are not
  independent: one person applying five times is five observations, not five people.
  - Every bootstrap interval (performance, fairness and calibration) resamples **clients** with replacement and
    keeps all of a resampled client's applications.
  - Repayment's applicant-level bootstrap was already client-level, because it had one row per client. So this
    preserves the same principle for multi-row data.
  - It does not change the point estimates, which stay per application.

The base refusal rates in the EDA are close (women 30.4%, men 32.5%; pensioners 26.9%, working 32.8%; EDA #15).
Those EDA figures use the raw `NAME_INCOME_TYPE` values, not the grouped ones. The same reference points and
wording rules apply as in repayment: DIR ≥ 0.80 and EOD ≤ 0.10 are reference points, never "passed".

v1 used **per-employment-type approval lines**. Whether v2 does the same is a training-plan decision (O10), not a
feature decision.

---

## 8. Recording, time and label-noise effects (inherited from the EDA; addressed in the training plan)

| Effect | Evidence | Proposed handling |
|---|---|---|
| Strong decision-year effect for cash loans | Refused 51.9% in the year before the current application, against 26.4% and 14.9% in the two years before. Every client was later accepted for the current loan (EDA #8) | Never an input. Report performance by decision year. A sensitivity model that excludes the most recent year is defined in §8.1 (O7) |
| Profile measured later | Median gap 1.6 years | Caveat; sensitivity check on decisions made within 1 year (O5) |
| Repeat clients and label noise | 63.1% of clients applied more than once; 25.7% of identical repeat requests were decided both ways (EDA #13) | Per-application training. Client-weighted evaluation reported alongside (O9). Intervals resample clients (R2, proposed; §7) |
| Substituted card limits | 48,713 rows. Refused 21.3%, against 40.1% where a request is recorded. Decision-time status uncertain (§5) | **O6 (b), approved:** excluded from the primary card model's training and evaluation; kept in the research dataset, reported separately, and used in the sensitivity model. Never an input |
| Card signal is weak | Every applicant feature is weaker for cards (EDA #11) | Evaluate and report cards separately; expect a lower AUC |

**What a with-and-without comparison for substituted card limits can and cannot establish.** Under O6 (b):
- **Primary card model:** genuine requested-limit records only.
- **Sensitivity card model:** the same, plus the substituted-limit records.
- **Comparison:** both are compared **on the same genuine-request validation rows**. The substituted validation
  rows are reported separately.

It can show:
- whether including the substituted rows changes performance, calibration or SHAP shapes on genuine-request rows;
- how differently the model scores the substituted rows from genuine-request rows.

It cannot show:
- whether the substituted `AMT_CREDIT` values were known at the decision, or when they became available. A small
  difference does not prove they were known, and does not show they are free of leakage;
- the direction or size of any leakage within the substituted rows themselves. Their own performance may look
  good **because** the value reflects the outcome.

### 8.1 Decision-year sensitivity (O7): definition

| Item | Definition |
|---|---|
| Years back | `YEARS_BACK` = ⌊ −`DAYS_DECISION` ÷ 365.25 ⌋ |
| What it measures | Time before **that client's later application**. The data has no calendar dates, so it is not a calendar year |
| Most recent decision year | `YEARS_BACK` = 0: decisions made within 365.25 days before the client's later application. These are 152,725 rows across both products; the cash share is set in preprocessing |
| Primary cash model | **All eligible decision years** |
| Sensitivity cash model | Identical (same configuration-search rule, folds and inputs), but trained **without** `YEARS_BACK` = 0 |
| Evaluation | Both models are evaluated on the **same** validation rows. They are reported on all of validation, and separately on `YEARS_BACK` = 0 and on `YEARS_BACK` ≥ 1 |
| Status | The sensitivity model is reported separately. It **cannot replace the primary model** unless you decide so in writing at closure, from validation evidence, before any test run |
| Cards | No sensitivity model, because cards show no year spike (EDA #8). Card performance by `YEARS_BACK` is still reported |
| `YEARS_BACK` as an input | Never |

---

## 9. Live-app mapping and gaps (for integration later; no app change now)

- The form already collects every deployable input: amount or limit, term, product, income, age, years employed,
  employment type, education and dependants.
- The card limit entered on the form is always an applicant-requested limit.
- Gender is collected for fairness only.
- The v1 app maps the late-payments answer to external-score percentiles. In v2 the deployable approval sets have
  **no** external scores, so that mapping is not used for approval. This is consistent with repayment v2, where
  the history answer is a caution overlay only.
- Existing debt (`monthly_debt`) is not an approval input, because past applications do not record it. DSR stays
  a separate check.

---

## 10. Decisions for your approval

**Status.**
- "Agreed in review" means you agreed with the proposal in your comments; it is confirmed when you approve
  revision 2.
- All decisions were approved by you on 12 Dec 2026 (header).
- O4 is proposed in this revision.

| # | Decision | Options | Proposed | Status |
|---|---|---|---|---|
| **O12** | **Are retrospective profile proxies (income in loan ÷ income, employment type, education, children) permitted in the deployable-equivalent training sets?** | (a) Permit all four as documented proxies, with the recency check (O5); (b) permit income and employment type only, dropping education and children; (c) as (a), plus the decision-time-only **research** reference `A_DT` (term, age, tenure and, for research only, log raw amount). `A_DT` is not deployable and not a competing candidate; it gives context for the proxies' contribution (§6.3) | **(c)** | **Approved 12 Dec 2026** |
| **O6** | **Card rows whose limit is a substituted `AMT_CREDIT` (48,713 rows; decision-time status uncertain, §5)** | (a) keep them in the primary card model, explicitly acknowledging possible outcome leakage, with a with-and-without comparison; (b) exclude them from the primary card model's training and evaluation (kept in the research dataset, not discarded), report them separately, and fit a with-them comparison as a sensitivity analysis; (c) keep the with-and-without comparison as the only treatment, choosing the primary population afterwards from validation | **(b)**, on methodological validity: the primary model then uses only inputs known at the decision, matching principle 1 and the app, which always sends a requested limit. The cost is fewer card rows (71,675 instead of 120,388) and a higher card refusal base rate (40.1% instead of 32.5%). Option (c) is not recommended because it would choose the population after seeing results. Partition counts under (b) require verification | **Approved 12 Dec 2026: (b)** |
| O1 | Clients in scope with no `application_train` profile (30,511 clients, 90,807 rows) | (a) exclude and assign to no partition; (b) join `application_test.csv` and create new assignments | (a) exclude | Agreed in review; confirmed 12 Dec 2026 |
| O2 | Research sets | (a) `A_R0` (external scores) only; (b) also time-filtered bureau and instalment sets; (c) none | (a); plus `A_DT` if O12 (c) | Agreed in review; confirmed 12 Dec 2026 |
| O3 | Instalment ÷ amount for cash | (a) exclude; (b) include | (a) exclude | Agreed in review; confirmed 12 Dec 2026 |
| O4 | Employment type for all rows, including the 13.8% where the current job started after the decision | (a) keep the recorded employment type for all rows, in the five repayment groups, documented as a retrospective proxy; `YEARS_EMPLOYED` stays `NaN` where the job had not started (A4) | **(a)** | **Approved 12 Dec 2026** |
| O5 | Income and the other proxies recorded later | (a) caveat only; (b) caveat plus the recency check (§5.1) | (b). It exposes the temporal mismatch; it does not remove it | Agreed in review; confirmed 12 Dec 2026 |
| O7 | Decision-year effect (cash) | (a) primary with all years, plus a sensitivity model without `YEARS_BACK` = 0 (§8.1); (b) drop the most recent year in the primary | (a) | Agreed in review, as defined in §8.1; confirmed 12 Dec 2026 |
| O8 | Cross-validation folds | (a) reuse `repay_v2_cv_folds.json`; (b) new folds | (a). Verified in §4.2 for the population including substituted card limits, and re-asserted in preprocessing for the population chosen under O6 | Agreed in review; confirmed 12 Dec 2026 |
| O9 | Repeat clients | (a) per-application; (b) client-weighted training; (c) per-application training, plus client-weighted metrics | (c) | Agreed in review; confirmed 12 Dec 2026 |
| O10 | Approval line(s) | Deferred to the training plan; v1 used per-employment-type lines | — | Agreed in review: deferred; confirmed 12 Dec 2026 |
| O11 | Monotone constraint on loan ÷ income | (a) none; (b) increasing, cash only | (a) none | Agreed in review; confirmed 12 Dec 2026 |
| **R1** | **Unit for the 1,000-in-validation rule for employment fairness groups (§7)** | (a) applications, the approval evaluation unit, with distinct client counts reported alongside; (b) clients, the unit repayment used | **(a)**: it matches the per-application evaluation unit (from the review of the second amendment) | **Approved 12 Dec 2026: (a)** |
| **R2** | **Unit of resampling for bootstrap intervals (§7)** | (a) resample clients, keeping all of a client's applications together; (b) resample applications as if independent | **(a)**: repeated applications by one client are not independent. Point estimates stay per application | **Approved 12 Dec 2026: (a)** |

**Items requiring verification** (data operations, not yet performed). They are to be done in the authorised
preprocessing stage, not estimated now:

| Item | Required check |
|---|---|
| O6 (b) | Card training, validation and test row counts, client counts and refusal rates |
| O6 (b) | Card fold balance after excluding the substituted rows |
| §7 | `Not working` validation application **and** distinct-client counts, separately for cash and cards |
| §8.1 | Cash share of `YEARS_BACK` = 0 |
| R1 | Confirm the 1,000 threshold is applied to applications (if R1 (a) is approved), with client counts reported |
| R2 | Client-level bootstrap (a training-stage check): assert that each replicate keeps all of a sampled client's applications together, for performance, fairness and calibration intervals alike. Assert that rerunning reproduces the intervals exactly. That needs **the same seed, the same client population, the same resampling procedure, the same number of replicates and sample size, and the same metric code**; the seed alone is not sufficient |

## Appendix A. Decisions carried over (recorded 11 Dec 2026; not revisited here)

| # | Decision | Where applied |
|---|---|---|
| A1 | Separate cash-loan and revolving-card models | §2, §6.1–6.2 |
| A2 | `INSTAL_INCOME_RATIO` dropped (AUC 0.531 cash, 0.517 cards) | §2, §5, §6.4 |
| A3 | Reuse the client assignments in `repay_v2_split.json` after verifying coverage | §4 (verified: 100% of the modelling population) |
| A4 | Job tenure `NaN` where the applicant had not started that job at the decision date (13.8% of rows) | §6.1 |
| A5 | Unknown categories kept; unknown gender excluded only from gender metrics | §6, §7 |

## Appendix B. Revision history

| Revision | Date | Change |
|---|---|---|
| 1 | 12 Dec 2026 | First specification: scope, split coverage verification, decision-time audit, feature dictionary, 11 open decisions |
| 2 | 12 Dec 2026 | From your review of revision 1. Added: decision-time vs retrospective-proxy classes (§5.1) and new decision O12; CV fold coverage verified, with the requirement to re-assert it (§4.2); O7 sensitivity defined (§8.1); the accuracy-is-not-endorsement principle (§1, item 6); decision statuses updated |
| 2 (amended) | 12 Dec 2026 | O4 revised, at your direction, to option (a): the recorded employment type for all rows, in the five repayment groups, documented as a retrospective proxy (§1 item 7, §5, §5.1, §6.1, §6.2, §10). The earlier separate employment level and its section (former §6.1a) were removed. Tenure treatment unchanged (A4). Input counts: cash 14, cards 13 (subject to O12). O4 status: proposed, pending approval of revision 2 |
| 2 (second amendment) | 12 Dec 2026 | Documentation only, at your request; **no new verification or EDA**. (1) Substituted card limits: genuine requested limits are distinguished from substituted `AMT_CREDIT` values of uncertain decision-time status. The claim that the 96.4% agreement applies to substituted rows is corrected: it was measured on cards with a request. O6 is reopened as open, with options (a)–(c) and recommendation (b). Card population counts for both options are added (arithmetic on EDA counts); partition counts are marked *requires verification* (§1, §2, §3, §4, §5, §5.1, §6.2, §6.4, §8, §10). (2) §2: the recorded instalment is stated to be a dataset inclusion criterion for both products, not an input. (3) `A_DT` is clarified as research only: not deployable, raw amount in Home Credit currency, not a competing candidate (§5.1, §6.3, O12). (4) The §7 employment fairness groups were checked against repayment section 7; the 1,000-threshold unit is flagged for review (R1), and the `Not working` validation count requires verification. No other definition, decision, input count, split, fold or EDA figure changed. Revision 2 remains proposed, not approved |
| 2 (third amendment) | 12 Dec 2026 | Documentation only, after the review of the second amendment; **no new verification or EDA**. R1 now proposes (a) applications, with distinct client counts (§7, §10). New decision R2 proposes client-level resampling for all bootstrap intervals, with point estimates per application (§7, §8, §10). §2 states that the instalment condition is inherited from the EDA and is not part of the conceptual prediction point. §4.1 makes explicit that card counts, refusal rates and fold balance are recalculated under O6 (b), even though assignments do not change. §3 and O6 state that excluded substituted-limit rows are excluded from the primary model's training and evaluation only, and kept in the research dataset. The verification list is expanded (§10). No other definition, decision, input count, split, fold or EDA figure changed. Revision 2 remains proposed, not approved |
| 2 (third amendment, addendum) | 12 Dec 2026 | Documentation only, after review. §8: the O6 comparison is set out as primary vs sensitivity card model, both compared on the same genuine-request validation rows; it is stated that the comparison does not show when the substituted values became available or that they are free of leakage. §10: a verification item is added for the client-level bootstrap (clients kept together for all interval types; reproducible with the same seed). No decision, definition, count, split or fold changed. Revision 2 remains proposed, not approved |
| 2 (approved) | 12 Dec 2026 | **Approved by you at 22:49**, with all decisions as proposed (O12 (c), O6 (b), R1 (a), R2 (a), O4 (a)) and O1–O3, O5 and O7–O11 confirmed. Preprocessing authorised; training not authorised. R2's reproducibility requirement is made precise: the same seed, client population, procedure, number of replicates and sample size, and metric code |
