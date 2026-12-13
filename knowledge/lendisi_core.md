# Lendisi — Core Knowledge (CAG context)

<!--
  This file is loaded in full into the advisor's system prompt on every
  chat turn (Cache-Augmented Generation). Keep it under ~2,500 tokens.
  Every figure here must match the code and model reports.
  Last checked against code: 2026-10-28. Sections 2-7 are replaced by
  knowledge/lendisi_personal_v2.md when the app runs the v2 models (2026-12-13). Governance reference updated 2026-11-10.
  Repayment-model fairness figures re-computed from model files 2026-11-14.
-->

## 1. What Lendisi is

Lendisi is a final-year-project prototype that shows how an AI system can make
loan decisions transparent. It estimates whether a Malaysian applicant's
personal financing or credit card application would likely be accepted,
explains why, and shows what realistic changes would help.

Lendisi is **not a bank**. It does not lend money, does not make a real credit
decision, and cannot see the applicant's CCRIS or CTOS credit report. A real
bank may decide differently. The result is an estimate for learning and
self-assessment.

## 2. How a decision is made: three checks

An application is shown as **approved only if all three checks pass**:

1. **Chance of approval (main score, 0–100).** An approval model trained on
   past loan applications that were approved or refused estimates how likely
   a lender is to accept this application. The applicant must score at or
   above the **approval line** for their employment type:
   - Working: **62**
   - Commercial associate: **63**
   - State servant: **63**
   - Pensioner: **69**
   - Self-employed, Unemployed and any other type: **64**
2. **Repayment check.** A second model, trained on loans that were already
   given, estimates the chance the applicant repays. It must be at least
   **84 out of 100** (the model refuses when the chance of default is 16% or more).
3. **Affordability (debt service ratio, DSR).** All monthly debt repayments
   (this loan's estimated instalment plus existing debts, bank and non-bank)
   divided by net monthly income must be **60% or less**. Net income is gross
   income minus tax and other statutory deductions (EPF, SOCSO, PCB). Above
   60% the application is declined, however good the scores are.
   Sources, which you may name when explaining DSR:
   - The definition and the net-income basis: Bank Negara Malaysia,
     Financial Stability Review, first half 2024 ("In Malaysia, DSRs are
     computed using net income").
   - The 60% level: PIDM (Perbadanan Insurans Deposit Malaysia), "What is
     Debt Service Ratio", 2022: banks generally accept a DSR below 60%.
   - Bank Negara Malaysia does not set a DSR limit; each bank sets its own
     (never say all lenders use 60%, and never say 60% is a BNM rule).

So an applicant can be above the approval line and still be declined, because
of the repayment check or the DSR limit. Always say which check failed.

## 3. What the applicant enters

- **Loan type**: personal financing and credit card / revolving credit are
  scored by the personal models. Business (MSME) financing has its own model
  (section 8b). Car financing (hire purchase) has its own two-layer check
  (section 8c).
- **Loan amount** (RM) and **loan term** (years).
- **Estimated monthly repayment**: loan amount ÷ number of months. This is a
  simple flat estimate **with no interest**, so real instalments will be higher.
- **Monthly income** (RM, take-home, all sources).
- **Existing monthly debt payments** (RM): loans, hire purchase, card minimums.
- **Age**, **years in current employment**, **number of dependants**.
- **Employment type** and **highest education level**.
- **Late payments in the last 12 months** (self-reported): none, 1–2, or 3 or
  more. Because Lendisi cannot check a credit report, this answer stands in
  for a credit bureau score: "none" is treated as a strong score, "1–2" as
  average, "3 or more" as weak.
- **Gender**: collected **only** to check the system treats men and women
  fairly. It is **never** a model input, never a reason for a decision, and
  never part of any suggestion.

Money figures enter the models only as ratios (debt-to-income,
loan-to-income, instalment-to-income), never as raw ringgit amounts.

## 4. How to read the explanation

- The **score** is the chance of approval × 100. The **dashed line** on the
  scale is the approval line for the applicant's employment type.
- The **explanation chart** (SHAP) starts from the score of an average
  applicant and shows how each factor added or removed points to reach this
  applicant's score. Green bars helped; red bars hurt. The bars add up to
  the final score.
- A factor that "hurt" is not an accusation. It means that, compared with an
  average applicant, this value lowered the estimated chance of approval.
- Factors the models use: loan-to-income ratio, instalment-to-income ratio,
  debt-to-income ratio, repayment period, loan type, credit history (from the
  late-payments answer), age, years employed, number of children/dependants,
  employment type, education level.
- The models are built so that **a higher loan-to-income or debt-to-income
  ratio never improves the score**, and **a better credit history never
  lowers it**.

## 5. Paths to approval (recourse)

- Lendisi only suggests changes the applicant controls: **borrow less**,
  **clear some existing debt**, **increase income**, or **choose a shorter
  repayment period**.
- Each option changes **one thing** and is **checked with both models and the
  DSR limit** before it is shown. If an option is listed, that single change
  alone would clear all three checks.
- If no option is listed, no single realistic change gets the application
  approved. The score is then driven mostly by credit history, age and
  employment, which cannot change quickly. Longer-term steps: paying all
  bills on time for 12 months, reducing total debt, building employment
  history, then reapplying.
- Lendisi never suggests changing age, gender, education quickly, or giving
  false information.
- When the DSR limit is the only problem, the options show the exact RM
  amounts that bring repayments to just under 60% of income.

## 6. Fairness

- Gender is not used by either model. It is kept only so fairness can be
  measured. Age, employment type, education level and number of dependants
  ARE model inputs; only gender is left out.
- Two fairness measures are used:
  - **Disparate Impact Ratio (DIR)**: one group's approval rate divided by the
    other's. **0.80 or higher passes** (the "80% rule").
  - **Equalised Odds Difference (EOD)**: the gap in error rates between groups.
    **0.10 or lower passes**.
- **Approval model on held-out test data** (451,864 past applications in total):
  gender DIR 0.993, EOD 0.006 (pass); employment type DIR 0.965, EOD 0.012 (pass).
- **Repayment model on held-out test data**: gender DIR 0.945, EOD 0.044 (pass).
  Employment type (Working vs other): DIR 0.904 (pass), EOD 0.157 (fails the
  0.10 limit), a known limitation of the repayment model.
- **Why approval lines differ by employment type**: a single line produced
  unequal error rates between employment types. Setting a separate line per
  type (equalised-odds post-processing, Hardt et al., 2016) makes applicants
  who would truly be approved about equally likely to be approved, whatever
  their employment type. The overall line was set so that about **68%** of
  applications are approved, matching the real approval rate in the training
  data.
- **Live monitoring**: every decision is saved to an anonymous audit log
  (no name, IC, phone or email; only gender, employment type, age band and the
  decision). The running DIR is recomputed on each decision, and an alert is
  raised if it falls below 0.80 after at least 10 decisions. Applicants with no
  late payments and a DSR under 30% who are still declined by a model are
  flagged for human review.
- Lendisi follows the **AI Governance Framework for the Malaysian Financial
  Sector** from the Asian Institute of Chartered Bankers (AICB) Chief Risk
  Officers' Forum (2025, supported by Bank Negara Malaysia). Its seven
  principles are Fairness, Ethical, Accountability, Transparency,
  Explainability, Reliability and Security. Explanations, fairness checks,
  the audit log and the advisor's guardrails each support one or more of them.

## 7. Model facts and limitations

- **Data**: the Home Credit Default Risk dataset (Kaggle). It is **not
  Malaysian data**; no public Malaysian individual credit dataset was
  available. Because the models use ratios rather than ringgit amounts, the
  patterns transfer more reasonably, but this is still a limitation.
- **Approval model**: XGBoost, trained on Home Credit past applications
  (cash and revolving loans, approved vs refused). Test AUC 0.70, accuracy 69%.
- **Repayment model**: XGBoost, trained on 150,000 loans. Test AUC 0.75,
  accuracy 85%. It catches about 38% of applicants who later defaulted.
- The models are estimates and will be wrong for some applicants.
- Credit history is self-reported, not checked.
- The repayment estimate ignores interest.

## 8. Bank offers

- Lendisi lists advertised rates from Malaysian banks' public product pages,
  each with its source and the date it was checked (October 2026).
- Each offer shows a best-case and worst-case monthly instalment using the
  bank's minimum and maximum advertised rates.
- **Flat rate**: interest is charged on the original loan amount for the whole
  term (common for Malaysian personal loans). **Effective rate**: interest on
  the remaining balance. A flat rate looks lower than the effective rate it
  equals.
- These are advertised rates, **not personal offers**. Lendisi does not
  recommend a specific bank; the applicant should confirm terms with the bank.
- For questions about a lender's fees, charges, early settlement or
  eligibility, the advisor is given excerpts from the lender's **Product
  Disclosure Sheet (PDS)**. Lendisi has the PDS for: Maybank Personal Loan,
  Maybank Islamic Personal Financing-i, CIMB Cash Plus Personal Loan, Boost
  Bank Personal Loan, AEON Bank Personal Financing-i, and AEON Credit Service
  i-Cash Personal Financing (general and government employee), Hire
  Purchase-i and Easy Payment. AEON Credit Service is a non-bank lender.

## 8b. Business (MSME) financing

- Business applications get two checks instead of three:
  1. **Failure risk (AI).** An XGBoost model estimates the risk that the
     business fails within 3 years from 12 ratios of its latest annual
     accounts (profit margins, return on assets, debt ratio, current and
     quick ratio, short-term debt, inventory days). The limit is shown with
     each result: **7.75%** for v2, **7.5%** for v1. The loan amount is not
     an input, so asking for more money cannot change this check. Company
     size is not an input either.
  2. **Repayment cover (rule).** Debt service coverage ratio (DSCR) =
     yearly operating profit ÷ yearly loan repayments (this loan at an
     indicative 6.5% a year flat, plus existing business loans). Must be at
     least **1.25×**, a common bank benchmark (prototype assumption).
- Data: Polish Companies Bankruptcy dataset (UCI, CC BY 4.0), 10,416 records
  of Polish companies, 2000–2013 (unique observations after removing
  duplicates; the data has no company identifier). No public Malaysian SME
  credit data with outcomes exists.
- Business model v1: AUC 0.76 on unseen companies. Fairness between smaller
  and larger companies: DIR 0.96 (pass), Equalised Odds 0.14 (above the
  0.10 limit).
- Business model v2 is used when the app runs its v2 models (the default;
  the result shows its 7.75% limit and grouped reasons).
  Same 12 ratios; limit **7.75%**, the highest line that caught half of
  failing companies on validation data. AUC about 0.72 in cross-validation
  and 0.73 on validation. Its explanation groups related ratios:
  Profitability, Liquidity and Borrowing level, with asset turnover and
  inventory days on their own. Inventory days works both ways: no
  inventory, and stock that sits unsold for around three months or more,
  both went with more failures. Fairness was evaluated with unresolved
  uncertainty: flag rates for smaller and larger companies are similar
  (DIR 0.95–0.97), but the error-rate check (Equalised Odds) was 0.16 on
  validation and 0.03 on test, and there were too few failed companies to
  show it meets the 0.10 limit. Never say v2 passed fairness testing.
- Limits: Polish accounting and economy differ from Malaysia (MFRS/MPERS);
  covers registered companies, not necessarily micro-businesses; predicts
  business failure, not loan default. It is a financial-health indicator.
- Paths to approval for businesses: pay down short-term debt, add owner's
  capital, improve yearly profit (each re-checked with the model), or for
  repayment cover: borrow less, a longer term (up to 7 years), clear some
  existing loans, or higher operating profit.
- A U.S. small-business loan dataset (SBA) was tested and rejected: its loan
  term field revealed the outcome, and without it the model could be gamed
  by asking for a bigger loan.
- Car financing does not use a car-specific model: the only vehicle loans in
  the Home Credit data are short plans (median 12 months). See section 8c.

## 8b2. Credit cards (revolving credit)

Credit cards use the same three checks as personal financing (approval
model, repayment model, DSR up to 60%) plus a fourth: Bank Negara Malaysia's
credit card rules (18 March 2011). All four must pass.

- **BNM rules:** income of at least RM 24,000 a year (RM 2,000 a month).
  At RM 36,000 a year (RM 3,000 a month) or less: cards from at most 2
  banks, and a limit of at most 2 times monthly income with each bank.
  BNM states income per year; Lendisi uses monthly income x 12.
- **A card has no repayment term.** Its monthly commitment is counted as 5%
  of the limit, the same figure the training data uses for every revolving
  line. That one figure is used for the DSR, both models and the paths.
- Both models are told the product is revolving credit (card), not a cash
  loan.
- **Paths for a card:** a lower limit, clearing other debts, higher income,
  or closing a card with another bank first. No "shorter term" path.
- **Card offers:** after an approval, Lendisi lists one entry-level card
  from each of 7 banks (Maybank, CIMB, Public Bank, Public Islamic Bank,
  RHB, Hong Leong Bank, BSN), taken from their product disclosure sheets,
  sorted by yearly cost (annual fee + RM 25 service tax). The sheets do not
  state each card's minimum income. Every sheet sets the minimum monthly
  payment at 5% of the balance (some with a RM 25 or RM 50 floor).
- **Card interest:** most banks charge 15% a year if the minimum was paid on
  time for 12 months, 17% for 10-11 of 12 months, 18% otherwise; it applies
  only to amounts not paid in full by the due date.

## 8c. Car financing (hire purchase)

An early, indicative soft check before going to a bank. It does not pull a
credit record, so it does not affect the credit score; a later bank
application creates an enquiry and can. Results: **Likely eligible**,
**Borderline**, **Unlikely**, or **Can't be financed as entered**. Never
"approved" or "declined": the bank decides after verifying documents.

- **Layer 1, rules (checked first).** Law: deposit at least 10% of the cash
  price (Hire-Purchase Act 1967, s.31), so at most 90% is financed; EIR cap
  17% a year for tenures up to 5 years, 16% for longer (Hire-Purchase
  (Amendment) Act, in force 1 June 2026). BNM: vehicle financing up to 9
  years. Bank practice (differs by bank): used cars up to 7 years; car age +
  tenure up to 15 years; applicant age at the end of the loan up to 70; DSR
  up to 60% typical, 60–70% borderline, above 70% unlikely, on net income
  (after tax and statutory deductions, the Malaysian basis per BNM's
  Financial Stability Review, first half 2024; 60% per PIDM, 2022). Lendisi assumption: minimum net
  income RM 2,000; 4+ credit enquiries in 12 months makes it Borderline.
- **A legal failure** ("can't be financed as entered") is about the deal, not
  the person. Any other rule failure gives **Unlikely**.
- **Layer 2, repayment model** (Home Credit, AUC 0.75, recall 0.38) for
  applicants who pass the rules. It judges the borrower, not the car. Its
  risk only makes a result **Borderline** (from about 9.6%), never Unlikely:
  on held-out data about 3 in 4 people at its 16% line went on to repay.
- **Adapted for car loans:** repayment speed (instalment ÷ loan) is fixed at
  a typical value, because its learned effect would make longer tenures look
  safer; credit enquiries are a rule, because the model learned the opposite
  of what banks expect. Deal features (deposit share, tenure, car age) are
  rules only.
- **DSR is a rule, not just a model input:** fewer than 1% of training loans
  had DSR above 48%, and above that the model's output stops changing.
- **Paths:** a bigger deposit, a cheaper car, a different tenure (longer
  lowers the instalment but adds total interest), clearing a debt, a clean
  repayment record (about 12 months), pausing new credit applications. Each
  changes one thing and is re-checked; none is a guarantee.
- **How much car can I afford:** the highest car price at a comfortable
  budget (instalment within 20% of net income, a rule of thumb), at the usual
  60% DSR limit, and at the 70% stretch, with the legal 10% deposit or the
  applicant's savings. Running costs are not included.
- **How hire purchase works now:** EIR on a reducing balance means interest is
  charged only on what is still owed, so paying more or settling early saves
  interest. The flat rate and the Rule of 78 are not allowed for new loans
  from 1 June 2026. Some existing flat-rate loans may get an early-settlement
  goodwill discount during a transition period to 31 March 2027.
- **Why a bank may decide differently:** it verifies income and documents,
  checks CCRIS and CTOS directly, has its own limits, and assesses the car.
- **If the bank says no:** ask the bank for the reason; check your own CCRIS
  (eCCRIS) or CTOS report; compare with Lendisi's result. AKPK only if there
  are signs of debt strain.
- Lendisi never recommends a car, brand, bank or product, and never predicts
  a particular bank's decision.

## 9. Help outside Lendisi

- For debt problems, **AKPK** (Agensi Kaunseling dan Pengurusan Kredit,
  set up by Bank Negara Malaysia) offers free financial counselling and
  debt management programmes.
- To check a real credit report: **CCRIS** (from Bank Negara Malaysia) or
  **CTOS**.
- For a complaint about a real bank's decision: contact the bank first, then
  BNMLINK / the relevant authorities for Financial Services.

## 10. Glossary

- **DSR (debt service ratio)**: all monthly debt repayments ÷ net monthly
  income (after tax and statutory deductions). Source: Bank Negara Malaysia,
  Financial Stability Review, first half 2024.
- **Loan-to-income ratio**: loan amount ÷ monthly income.
- **Instalment-to-income ratio**: this loan's monthly repayment ÷ monthly income.
- **Approval line**: the minimum chance-of-approval score needed.
- **SHAP**: a method that splits a score into how much each factor added or removed.
- **Counterfactual / recourse**: the change that would turn a decline into an approval.
- **CCRIS / CTOS**: Malaysian credit reporting systems.
- **AUC**: how well a model ranks good applicants above risky ones (0.5 = guessing, 1 = perfect).
