# Lendisi: dataset understanding and exploratory data analysis

This folder holds the first two steps of retraining all three Lendisi models: understanding the datasets
and a full exploratory data analysis (EDA). Nothing here changes the models in `model/`.

| Notebook | Dataset | Model it feeds |
|---|---|---|
| `01_repayment_eda.ipynb` | Home Credit `application_train.csv` | Repayment model (and the car check, which reuses it) |
| `02_approval_eda.ipynb` | Home Credit `previous_application.csv` joined to `application_train.csv` | Approval model |
| `03_business_eda.ipynb` | Polish Companies Bankruptcy, `3year.arff` (all five files compared) | Business (MSME) model |

**To rerun:** put the data in `data/` (`application_train.csv`, `previous_application.csv` or its `.zip`,
and `polish/1year.arff` … `5year.arff`), open a notebook from this folder and run all cells. They need only
pandas, numpy, matplotlib and scipy, which the project already installs. Every figure is saved to
`eda/figures/` at print resolution for the report. `eda_utils.py` holds the shared chart style and helpers.

## 1. The datasets at a glance

| | Repayment | Approval | Business |
|---|---|---|---|
| Source | Home Credit Default Risk, Kaggle (2018) | Same competition, companion table | Tomczak (2016), UCI #365; data from EMIS |
| Licence | Kaggle competition rules (research, non-commercial) | Same | CC BY 4.0 |
| Grain | One approved loan application per client | One earlier application; clients have many (median 4) | One company-year of financial statements |
| Rows used | 307,511 | 503,819 cash/revolving applications that state a request, from 177,264 clients | 10,416 unique observations (company-years, after 87 duplicates; no company identifier, so not confirmed unique companies) |
| Target | Payment difficulties (`TARGET` = 1) | Refused (vs approved) | Bankrupt within 3 years |
| Positive rate | 8.07% | 31.0% (cash 30.5%, cards 32.5%) | 4.73% |
| Columns | 122 (identifiers, loan, applicant profile, credit scores, bureau enquiries, region, building statistics, documents, process) | 37 (decision, product, terms, process, after-approval) + the profile joined from `application_train` | 64 financial ratios |
| Time | Day counts back from the application; no dates | Decisions 0–8 years before the client's current application | Bankrupt firms 2000–2012; operating firms 2007–2013 |
| Main limits | Only approved loans; unknown currency; not Malaysian | Profile measured after the decision; refusal codes undocumented | Polish accounting; no firm id, year or industry; classes from different periods |

## 2. Cross-cutting findings

1. **All three targets are imbalanced** (8.1%, 31.0%, 4.7%). Accuracy alone misleads: predicting the majority
   class scores 91.9% and 95.3% on the repayment and business data. Use stratified splits, lead with ROC-AUC,
   recall, precision and F1, and choose every decision line on validation data, never on the test set.
2. **Missing values carry information.** Applicants missing a credit score or bureau-enquiry count default
   more (9.3% vs 7.8%; 10.3% vs 7.7%), and companies with two gaps in their accounts fail at 12.7% vs 2.2%
   with none. Plain median filling hides this; missing-value indicators or XGBoost's own handling keep it.
3. **Placeholders and junk values need cleaning first:** `DAYS_EMPLOYED` = 365,243 (18% of applicants,
   all pensioners or unemployed), gender "XNA", income types with under 30 rows, and ratio extremes up to
   1,800 × the 99th percentile in the business data.
4. **Each dataset has a selection effect, and the report should name it.**
   - Repayment: only approved loans, so affordability barely predicts default (AUC 0.52).
   - Approval: every client was later approved, so cash-loan refusals cluster in the year before the
     current application (51.9% refused vs 14.9% two years earlier); cards show no such spike.
   - Business: the two classes were sampled from different periods.
5. **Leakage to avoid.** Six `previous_application` columns exist only for approved loans (first drawing,
   due and termination dates, insurance flag); the refusal code, yield group and product combination are set
   with the decision; and the bare "Cash" combination and "XNA" portfolio are 100% refusals. None may be an input.
6. **Credit scores are the strongest applicant signal.** The mean external score alone reaches AUC 0.717
   (inverted) for default and 0.585 for refusal; age and tenure come next. For businesses, profitability and
   liquidity ratios lead, and the strongest ones need depreciation, which the form does not ask for today.
7. **Fairness base rates differ most for default:**
   - Default: men 10.1% vs women 7.0% (the gap holds within every income type), Working 9.6% vs
     pensioners 5.4%, under-25s 12.3% vs 55+ 5.2%.
   - Refusal: gaps are small (30.9% vs 33.4% by gender).
   - Business size: 5.1% vs 4.4%.

   The trade-off between Disparate Impact and Equalised Odds is therefore sharpest for the repayment model.
8. **Redundant pairs split explanations.** Examples: social-circle counts at 30 and 60 days (ρ 0.997),
   credit amount and goods price (0.985), and three pairs among the 12 business ratios at about 0.92–0.93.
   Keep one of each.

## 3. Decisions to make before retraining

| Model | Decision | Options the EDA supports |
|---|---|---|
| Repayment | How to treat gaps | Missing indicators for the credit scores and bureau counts, or leave NaN for XGBoost |
| Repayment | Feature set | Keep scores, age, tenure, education, income type, ratios; drop building statistics and one of each redundant pair; consider credit ÷ goods price for car financing |
| Approval | Scope | Settled in the EDA: keep applications that state a request (earlier submissions included; the credit limit stands in for a card's missing request); exclude the 31,147 with no recorded request (95% refusals made at first screening) and state the scope |
| Approval | Card rows whose amount came from the limit | Sensitivity test: train with and without them; never use the flag as an input |
| Approval | Loan ÷ income rises for cash but rises then falls for cards | Separate cash and card models, or a monotone constraint only in a cash model |
| Approval | The recent-refusal effect | Check performance by decision year; test weighting or dropping the most recent year |
| Approval | Term for revolving lines (recorded as 0) | Keep the revolving flag so 0 is not read as a very short term |
| Approval | Evaluation | Report cash and cards separately: card features are much weaker |
| Business | Ratio set | Drop or leave unconstrained the two weak ratios (sales ÷ assets, inventory days); consider asking for depreciation |
| Business | Size fairness | Per-size-group lines, as already used for the approval model's employment types |
| All | Evaluation | Validation split for thresholds, cross-validation for stability, test set touched once |

## 4. Figures

| File | Shows |
|---|---|
| `01_target_balance.png` | Repaid vs payment difficulties |
| `01_missing_values.png` | Missing share per column |
| `01_feature_signal.png` | Strongest single features (AUC) |
| `01_default_rate_by_decile.png` | Default rate across six key features |
| `01_default_rate_by_category.png` | Default rate by education, income type, housing |
| `01_feature_correlation.png` | Rank correlation between candidate features |
| `01_default_rate_fairness_groups.png` | Default rate by gender, income type, age band |
| `02_status_by_product.png` | Approved / refused / cancelled by product |
| `02_profile_age_gap.png` | Years between the decision and the joined profile |
| `02_refusal_rate_by_feature.png` | Refusal rate across six key features |
| `02_refusal_rate_over_time.png` | Refusal rate by how long ago the decision was made |
| `02_refusal_rate_fairness_groups.png` | Refusal rate by gender, income type, education |
| `02_refusal_rate_by_product.png` | Refusal rate by amount ÷ income and credit score, cash vs cards |
| `03_ratio_signal.png` | Strongest single ratios (used ones highlighted) |
| `03_bankrupt_rate_by_decile.png` | Bankruptcy rate across six used ratios |
| `03_ratio_correlation.png` | Correlation between the 12 used ratios |
| `03_bankrupt_rate_by_size.png` | Bankruptcy rate by company size quintile |

## Sources

- Home Credit Group (2018). *Home Credit Default Risk*. Kaggle.
- Tomczak, S. (2016). *Polish Companies Bankruptcy* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F600
- Zięba, M., Tomczak, S. K., & Tomczak, J. M. (2016). Ensemble boosted trees with synthetic features generation in application to bankruptcy prediction. *Expert Systems with Applications*, 58, 93–101.
