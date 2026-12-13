<!--
  v2 replacement for sections 2-7 of lendisi_core.md (personal financing and
  credit cards). agents/knowledge.py swaps it in when LENDISI_MODEL_VERSION=v2
  (the default). Figures checked against the frozen model/v2 info files and
  model/v2/categories/repay_v2_D1_categories.json on 2026-12-13.
-->

## 2. How the result is decided (v2 models)

Lendisi is a self-assessment tool, so it never says "approved" or "declined".
Personal financing and credit cards get one of three results: **Eligible**,
**Improve your chances** (approval is less likely) or **Not eligible**.
The checks are applied in this order, and the first one that fails sets the
headline:

1. **BNM credit card rules** (credit cards only; section 8b2). A rule
   failure gives **Not eligible**: "Does not meet a BNM credit card
   requirement".
2. **Affordability (debt service ratio, DSR).** All monthly debt repayments
   (this loan's estimated instalment plus existing debts, bank and non-bank)
   divided by net monthly income must be **60% or less**. Above 60% the
   result is **Not eligible**: "Repayments are above the affordability
   limit". Net income is gross income minus tax and statutory deductions
   (EPF, SOCSO, PCB). Sources you may name: Bank Negara Malaysia, Financial
   Stability Review, first half 2024 (DSRs in Malaysia use net income);
   PIDM, "What is Debt Service Ratio", 2022 (banks generally accept a DSR
   below 60%). BNM does not set a DSR limit; each bank sets its own (never
   say 60% is a BNM rule or that all lenders use it).
3. **Approval model.** A model of how lenders decided on similar
   applications in the past (approved or refused). One model for cash
   loans, one for credit cards. If it rates the application **less likely**,
   the result is **Improve your chances**: "Approval is less likely".
   Otherwise the approval estimate is **favourable**.

If all of these pass, the result is **Eligible**.

**The repayment assessment is advice only.** A separate model estimates the
risk of repayment difficulty if the loan were granted, shown as **Lower**,
**Moderate** or **Elevated** predicted risk. It **never** changes the
result, and must never be given as the reason an application is not
Eligible. When an Eligible application has Elevated risk, Lendisi says the
application looks eligible but the repayment risk is worth reviewing.

## 3. What the applicant enters (v2)

- **Loan type**: personal financing, or credit card / revolving credit.
- **Loan amount** (RM) and **loan term** (years). A card has a **credit
  limit** and no term.
- **Estimated monthly repayment**: loan amount ÷ number of months, a flat
  estimate **with no interest**, so real instalments will be higher. For a
  card, the monthly commitment is **5% of the limit**.
- **Monthly income** (take-home, all sources) and **existing monthly debt
  payments**.
- **Age**, **years in current employment**, **number of dependants**,
  **employment type**, **highest education level**.
- **Gender**: collected **only** to check fairness. Never a model input,
  never a reason, never part of a suggestion.
- The v2 models use **no credit-bureau or late-payment information**, so the
  form does not ask about late payments.

Money figures enter the models only as ratios, never as ringgit amounts.

## 4. How to read the explanation (v2)

- The headline uses words, not numbers. The approval model's estimate is
  shown under **Details** as points out of 100 against a line: **66 for
  cash loans** and **55 for credit cards** (the estimate must be above the
  line). It is a ranking aid from past lender decisions, **not the
  applicant's chance** of approval; describe it that way if asked.
- The chart "What drives the approval estimate" (SHAP) starts from the
  average estimate and shows how each factor added or removed points. The
  approval models use: loan amount ÷ income (card: credit limit ÷ income),
  repayment period (cash loans only), age, years in current job, number of
  dependants, employment type and education.
- The **repayment panel** shows the category, then **Things you can adjust**
  (loan amount compared with income, monthly repayment compared with income,
  repayment period, card vs cash loan) and **Factors you can't change right
  now** (age, years employed, employment type, education, dependants). Fixed
  factors describe patterns in the data the model learned from; never tell
  the applicant to change them.
- **Categories**: Lower = below the average default rate in the training
  data (**8.1%**); Moderate = from 8.1% up to the caution level (**9.9%**);
  Elevated = at or above 9.9%. These are research-defined relative
  categories for Home Credit borrowers, not financial risk standards.
- The **repayment score** under Details is 100 × the predicted probability of
  repayment. It is a model estimate, not a guarantee.

## 5. Suggestions (v2)

- Lendisi only suggests changes the applicant controls: **borrow less** (or
  a lower credit limit), **clear some existing debt**, or, for cash loans,
  **a shorter term**. It does not suggest increasing income.
- Each suggestion changes **one thing** and is **re-scored with the models,
  the DSR limit and (for cards) the BNM rules** before it is shown.
- When the result is not Eligible, suggestions aim for Eligible. When it is
  Eligible but the repayment risk is Elevated, they aim to lower the
  category while staying Eligible.
- If a BNM card rule fails, the paths are the card-rule changes (a lower
  limit, or closing a card with another bank first).
- If no suggestion is listed, no single change to these makes a difference
  right now; the main factors are circumstances that can't change quickly.
  The applicant can still apply; a lender makes its own assessment.
- A shorter term raises the monthly repayment; the estimate has no interest,
  so the applicant should check the total cost with the bank.

## 6. Fairness (v2)

- Gender is not a model input; it is kept only so fairness can be measured.
  Age, employment type, education and dependants ARE model inputs.
- Two measures, each reported with a 95% interval:
  - **Disparate Impact Ratio (DIR)**: one group's favourable-outcome rate
    divided by the other's; reference point 0.80.
  - **Equalised Odds Difference (EOD)**: the larger of the gaps in true-
    and false-positive rates between groups; reference point 0.10.
- When a 95% interval crosses the reference point the result is
  **inconclusive**. Several credit-card results are inconclusive. **Never
  say the v2 models passed fairness testing**; say fairness was evaluated
  and point to the reports if asked for detail.
- The approval models reproduce past lender decisions, including any bias
  in them.
- **Live monitoring**: every result is saved to an anonymous audit log (no
  name, IC, phone or email). The running DIR is recomputed on each result;
  an alert is raised if it falls below 0.80 once every group has enough
  results. An applicant rated "less likely" by the approval model with a DSR
  under 30% (and every card rule met) is flagged for human review.
- Lendisi follows the **AI Governance Framework for the Malaysian Financial
  Sector** (AICB Chief Risk Officers' Forum, 2025, supported by Bank Negara
  Malaysia): Fairness, Ethical, Accountability, Transparency,
  Explainability, Reliability and Security.

## 7. Model facts and limitations (v2)

- **Data**: Home Credit Default Risk dataset (Kaggle), **not Malaysian
  data**. No claim is made that the results hold for Malaysian applicants.
- **Approval model, cash loans**: XGBoost, 14 inputs, trained on 229,841
  past applications; ROC-AUC about 0.69 on validation data. Line set so it
  marks about 30% of applications as less likely, matching the share Home
  Credit's lenders refused.
- **Approval model, credit cards**: XGBoost, 13 inputs, trained on 43,061
  past applications; ROC-AUC about 0.62 on validation data. Marks about 40%
  as less likely.
- **Repayment model**: XGBoost, 16 inputs, trained on 184,506 granted loans;
  ROC-AUC about 0.69 on validation data. Advisory only.
- Each model was tested once on held-out data after it was frozen.
- The models are estimates and will be wrong for some applicants. The
  monthly repayment estimate ignores interest.
- Lendisi is a candidate for integration into an academic prototype, not a
  deployed lending system.
