# Repayment model v2: fairness investigation of D1 (before D1 closure)

Date: 11 Dec 2026. **Status: analysis only.**
- No model was retrained or changed, and no mitigation was applied.
- The test partition was not loaded.
- No T2 output was overwritten, and the app and v1 are untouched.

Notebook: `fairness_investigation_repay_d1.ipynb`, which passes 15 integrity checks. Tables are in `tables/` and
figures in `figures/`; the key numbers are in `fairness_investigation_summary.json`.

**Data.** The validation partition only: 61,502 applicants and 4,965 defaulters. D1 is evaluated at its T2
threshold (P(default) ≥ 0.0987, about 50% recall overall).

**Inputs.** The analysis uses the saved T2 validation predictions. The D1 model was used for inference only, to
compute SHAP values for every validation applicant; re-scoring reproduces the saved predictions to within
1.5 × 10⁻⁸.

**Uncertainty.** 95% intervals are Wilson intervals for single rates, and paired bootstrap intervals (2,000
resamples, seed 42) for metrics and differences between set-ups.

**Terms.** Inside the repayment model, *flagged* means predicted risk at or above the threshold.
- **FPR:** repayers who are flagged.
- **FNR:** defaulters who are missed.
- **Selection rate:** the share of a group that is flagged.

Not being flagged does not mean approval; the approval model and the DSR rule also apply. DIR ≥ 0.80 and
EOD ≤ 0.10 are **reference points, not proof of fairness**.

---

## Summary

1. **Age drives the largest disparity.** One in two non-defaulting applicants under 25 is flagged (FPR 0.586,
   95% CI 0.565–0.607), against 1 in 20 aged 55+ (0.049). Defaulters aged 55+ are mostly missed (FNR 0.852,
   against 0.219 under 25). Age-band DIR is 0.41 and EOD 0.63, both far outside the reference points.
2. **The disparity follows a steady gradient across all five age bands.** It holds within every income type
   that can be estimated reliably, and for both genders.
3. **The income-type disparity largely coincides with age.**
   - Pensioners (88% of them aged 55+) are rarely flagged: FPR 0.051, FNR 0.835.
   - Working applicants have FPR 0.332.
   - Within the 55+ band, the gap between pensioners and working applicants is much smaller (FPR 0.041 against
     0.089).
4. **Base rates set the direction of the gaps, not their size.** D1 is well calibrated within each age band:
   observed ÷ predicted is 0.94–1.02, and every interval includes 1. Its mean score gap between age bands is about
   the size of the gap in observed default rates. But under-25s default 2.3 times as often as over-55s, while
   their repayers are flagged **12 times** as often.

   The amplification comes from two things together:
   - one shared threshold applied to whole score distributions that the model shifts by age;
   - weak ranking *within* groups (within-group ROC-AUC 0.64–0.70).
5. **About half of the under-25 vs 55+ score gap goes through the age input directly; tenure and the
   instalment ratio carry most of the rest.**
   - Direct age: 52%. This is a lower bound on the age-related part: the instalment ratio's contribution itself
     varies with age at the same ratio value.
   - Years employed: 28%.
   - Instalment ÷ loan: 35%.

   These are associations learned from Home Credit data, not causes.
6. **Gender is different.** Men are flagged more (FPR 0.301 against 0.206), roughly in line with their higher
   default rate (10.1% against 7.0%). But D1 is **not equally calibrated by gender**: it under-predicts men's
   risk (observed ÷ predicted 1.13) and over-predicts women's (0.92). Gender EOD is 0.099, with an interval
   (0.090–0.126) that straddles the 0.10 reference point, so the result is **inconclusive**.
7. **Credit-history information reduces the disparities, but by different amounts.**
   - The external scores (R0) cut the age EOD from 0.63 to 0.41, and the under-25 FPR from 0.586 to 0.348.
   - Bureau and instalment records (R1–R3) narrow the FPR gaps only modestly (R3: under-25 FPR 0.522). For age,
     their EOD change is not clearly different from zero.
   - R1 ranks better than D1 overall but shows no clear change in the age disparity. **Better accuracy did not
     imply better fairness.**
   - None of these set-ups is deployable. They show that *individual* credit information can replace part of
     the group-level age signal.
8. **For Lendisi this is a material problem, not a technicality.** Young adults are one of Lendisi's target user
   groups. D1 flags 61% of all validation applicants under 25 at the agreed threshold, including 59% of those who
   repaid. Whether and how to mitigate this is a decision for D1 closure (section 6).

---

## 1. Group-level error analysis (D1)

Tables T1 (per attribute), T2 (extremes), T3–T4 (intersections); figure F1.

| Age band | Applicants | Defaulters | Default rate | Flagged | TPR | **FNR** | **FPR** (95% CI) |
|---|---|---|---|---|---|---|---|
| <25 | 2,430 | 288 | 11.9% | 60.9% | 0.781 | 0.219 | **0.586** (0.565–0.607) |
| 25–34 | 14,536 | 1,572 | 10.8% | 44.0% | 0.665 | 0.335 | 0.412 (0.404–0.421) |
| 35–44 | 16,865 | 1,415 | 8.4% | 28.3% | 0.531 | 0.469 | 0.260 (0.253–0.267) |
| 45–54 | 14,100 | 979 | 6.9% | 18.0% | 0.364 | 0.636 | 0.167 (0.160–0.173) |
| 55+ | 13,571 | 711 | 5.2% | 5.4% | 0.148 | **0.852** | 0.049 (0.045–0.053) |

| Income type | Applicants | Defaulters | Default rate | Flagged | TPR | FNR | FPR |
|---|---|---|---|---|---|---|---|
| Working | 31,761 | 3,026 | 9.5% | 35.6% | 0.590 | 0.410 | **0.332** |
| Commercial associate / self-employed | 14,352 | 1,090 | 7.6% | 23.7% | 0.469 | 0.531 | 0.218 |
| State servant | 4,360 | 271 | 6.2% | 12.8% | 0.339 | 0.661 | 0.114 |
| Pensioner | 11,018 | 575 | 5.2% | 5.7% | 0.165 | **0.835** | 0.051 |
| Not working (unreliable) | 11 | 3 | — | — | — | — | — |

| Gender | Applicants | Defaulters | Default rate | Flagged | TPR | FNR | FPR |
|---|---|---|---|---|---|---|---|
| F | 40,529 | 2,845 | 7.0% | 22.4% | 0.458 | 0.542 | 0.206 |
| M | 20,972 | 2,120 | 10.1% | 32.7% | 0.557 | 0.443 | 0.301 |

**Who bears which error.**
- Younger applicants, working applicants and men carry more **false positives**: they repaid but were flagged.
- Older applicants, pensioners and women carry more **false negatives**: they defaulted but were missed.

For an applicant-facing guidance tool, false positives mean being told you are high risk when you would have
repaid. False negatives mean a reassuring result for someone who will struggle. Both are harms, to different
people.

**Intersections** (T3, T4):
- The age gradient appears **within** each income type that meets the reliability rule. Among working
  applicants, FPR falls from 0.665 (<25) to 0.089 (55+).
- Among 55+ applicants, pensioners (FPR 0.041) and working applicants (0.089) differ much less than the two
  groups overall, so most of the pensioner disparity coincides with age.
- Men have a higher FPR than women in every age band, including under 25 (0.631 against 0.549), where the two
  genders' default rates are almost identical (11.8% against 11.9%).

## 2. Base-rate analysis

Tables T5–T6; figure F2.

| Comparison | Default-rate ratio | Flagged ratio | FPR ratio | TPR ratio | Gap in log-odds of default rate | Gap in repayers' mean score (log-odds) |
|---|---|---|---|---|---|---|
| <25 vs 55+ | 2.26 | 11.3 | 12.0 | 5.29 | 0.89 | 0.93 |
| 25–34 vs 55+ | 2.06 | 8.2 | 8.5 | 4.51 | 0.79 | 0.68 |
| Working vs Pensioner | 1.83 | 6.2 | 6.5 | 3.57 | 0.65 | 0.50 |
| M vs F | 1.44 | 1.46 | 1.46 | 1.22 | 0.40 | 0.16 |

**What coincides with base rates, and what does not**

- **Score levels: largely yes, for age and income type.**
  - D1 is calibrated within each age band (observed ÷ predicted 0.94–1.02, all intervals include 1) and within
    each reliable income type (0.96–1.06).
  - The shift in average score between groups is about the size of the difference in their default rates on the
    log-odds scale (0.93 against 0.89 for <25 vs 55+).
  - So the *direction* and *average size* of the score gap match what the base rates would lead a calibrated
    model to produce.
- **Error rates: no, not in size.** A 2.3-fold difference in default rate becomes a 12-fold difference in FPR,
  for two reasons:
  1. *One shared threshold on shifted, narrow score distributions.* The whole distribution of repayers' scores
     moves with age (figure F2, left). For the 55+ group it is also narrow (SD 0.50 log-odds) and sits almost
     entirely below the threshold, while the under-25 distribution sits mostly above it.
  2. *Weak within-group ranking.* Within-group ROC-AUC is 0.64–0.70 (0.638 for 55+, 0.653 for <25), against
     0.692 overall. Inside a group, the model separates future defaulters from repayers only moderately. Much of
     what the threshold separates is therefore *group membership*, not individual risk.
- **FPR is about repayers only.** The repayers' own default rate is zero by definition. They are flagged more
  often only because the model scores everyone in their group higher: group-level information applied to
  individuals.
- **This is the trade-off proven by Kleinberg et al. (2017).** When base rates differ, calibration within groups
  and equal error rates cannot both hold, except with perfect prediction. D1 is calibrated by age, so its error
  rates *must* differ by age. How *much* they differ depends on the threshold and on the weak within-group
  discrimination, and those are design choices.
- **Gender behaves differently.**
  - The gap in men's and women's repayer scores (0.16 log-odds) is much smaller than the gap in their default
    rates (0.40).
  - D1 is **miscalibrated by gender**: it over-predicts women's risk (observed ÷ predicted 0.92, CI 0.89–0.95)
    and under-predicts men's (1.13, CI 1.08–1.17).
  - Gender is not an input, so the model sees gender only through correlated inputs. The gender error gap is
    therefore *smaller* than the base rates alone would produce.
  - This is not evidence of fairness: at the same score, women default less than men.
- **The base rates are not neutral facts about Lendisi's users.** They are default rates among applicants whom
  Home Credit had already approved, in another country and period (section 5). They cannot by themselves justify
  the disparity for Malaysian young adults.

## 3. Feature contributions (SHAP; association, not causation)

Tables T7–T9; figure F3. TreeSHAP values add up exactly, so the difference in mean score between two groups
splits exactly into per-input parts.

| Gap in mean score (log-odds) | Total | Age | Instalment ÷ loan | Years employed | Employment type | Education | Card (revolving) | Others |
|---|---|---|---|---|---|---|---|---|
| <25 − 55+ | 0.947 | 0.489 (52%) | 0.329 (35%) | 0.269 (28%) | 0.009 | −0.034 | −0.078 | −0.038 |
| 25–34 − 55+ | 0.714 | 0.393 (55%) | 0.281 (39%) | 0.157 (22%) | 0.009 | −0.076 | −0.011 | −0.039 |
| Working − Pensioner | 0.531 | 0.254 (48%) | 0.195 (37%) | 0.075 (14%) | 0.069 | −0.022 | −0.014 | −0.026 |
| M − F | 0.174 | 0.050 (28%) | 0.077 (44%) | 0.046 (26%) | 0.008 | 0.010 | 0.004 | −0.021 |

**Age.**
- It is the largest single contributor to every age and income-type gap.
- Mean age SHAP runs from +0.24 log-odds (<25) to −0.25 (55+).

**Years employed.**
- Young applicants have short tenure: median 2.0 years under 25, against 7.3 years at 55+.
- Short tenure raises the score.
- For 71% of the 55+ group, tenure is not applicable (pensioners), and the model treats that missing value as
  low risk.

**Instalment ÷ loan (a term proxy).**
- Its median hardly differs by age (0.050 against 0.047). Yet it contributes 0.33 of the <25 − 55+ gap.
- SHAP interaction values put the pairwise age × ratio interaction close to zero, at most 0.015 (T7b).
- But **at the same ratio value**, the ratio's SHAP is higher for younger applicants in most value bands. For
  ratios of 0.068–0.095 it is +0.30 under 25 and −0.22 at 55+ (T7d).
- SHAP's split of a score between correlated or interacting inputs is not unique. So part of the ratio's
  contribution is age-related.
- The direct age share (about 52%) is therefore a **lower bound** on how much of the age gap is age-related.
  Age, tenure and the age-dependent part of the ratio contribution together account for most of it.

**Education, card use, children.** Their contributions are small and point the other way for young applicants:
more under-25s hold cards (26.5% against 6.9%), and the model scores card applications slightly lower.

**Employment type.** It adds to the Working − Pensioner gap (0.069) but little to the age gaps.

**Gender (not an input).** The men − women gap passes through the instalment ratio, age and tenure. Men in the
data are younger (median 40.2 against 44.8) and have shorter tenure.

**Causation.** None of this shows that age, tenure or loan term *cause* default. In Home Credit's data these
inputs stand in for unmeasured factors: income stability, life stage, credit experience and the lender's own
product mix. SHAP describes the model's use of these associations. It does not show what would change an
applicant's risk.

## 4. D1 against R0–R3

Tables T10–T12; figures F4–F5. Each set-up is evaluated at its own 50%-recall threshold.

| Set-up | Val. ROC-AUC | Age DIR | Age EOD | Age FPR range | Income DIR | Income EOD | Gender DIR | Gender EOD |
|---|---|---|---|---|---|---|---|---|
| **D1** (deployable) | 0.692 | 0.413 | 0.634 | 0.538 | 0.683 | 0.424 | 0.867 | 0.099 |
| R0 (+ external scores) | 0.757 | **0.662** ↓ | **0.413** ↓ | 0.284 ↓ | 0.815 ↓ | 0.276 ↓ | 0.903 ↓ | 0.100 ~ |
| R1 (+ bureau) | 0.695 | 0.423 ~ | 0.637 ~ | 0.524 ↓ | 0.690 ↓ | 0.434 ~ | 0.873 ↓ | 0.103 ~ |
| R2 (+ instalments) | 0.702 | 0.456 ↓ | 0.604 ~ | 0.490 ↓ | 0.701 ↓ | 0.414 ~ | 0.889 ↓ | 0.082 ↓ |
| R3 (+ both) | 0.705 | 0.477 ↓ | 0.592 ~ | 0.468 ↓ | 0.716 ↓ | 0.370 ↓ | 0.896 ↓ | 0.073 ↓ |

↓ = smaller disparity than D1 (paired 95% interval excludes 0); ~ = no clear change. No set-up shows a clearly
larger disparity than D1 on any measure. Intervals are in T10.

**How the set-ups differ.**
- **Individual information replaces group information.**
  - R0's external scores raise within-group ROC-AUC for every age band (for example, from 0.653 to 0.717 under 25)
    and roughly halve the age FPR range.
  - Record-based history (R1–R3) raises within-group discrimination only slightly (R3: up to +0.03), and narrows
    the disparities only slightly.
- **Accuracy and fairness do not move together one-for-one.**
  - R1 improves ROC-AUC (+0.0035, interval excludes 0) with no clear change in age DIR or EOD.
  - Across R1–R3, the age EOD is dominated by the TPR range: older defaulters are still mostly missed. It does
    not change clearly even where the FPR range narrows.
- **Not every group gains.** The 55+ FPR rises slightly in every research set-up (D1 0.049; R0 0.064; R3
  0.055). Narrowing a gap partly means flagging more older repayers.
- **No research set-up removes the disparity.** Even R0, which uses scores Lendisi can never collect, stays
  outside both age reference points (DIR 0.66, EOD 0.41).
- **None of R0–R4 can be deployed** (dictionary section 8.0). The finding is about what *kind* of information
  would help: individual repayment evidence, not more application fields.

## 5. Limitations

**Home Credit data**
- **Selection.** Every applicant was approved by Home Credit, so these are default rates among approved
  borrowers. The young applicants who were refused are not in the data.
- **Population.** About 4% of applicants are under 25 and 0.8% are thin-file, with a median age of about 43, in
  another country and period. Lendisi targets young, B40 and first-time borrowers, so its users differ from the
  people these error rates were measured on.
- **Categories.** Home Credit's income types (e.g. "Commercial associate") do not map cleanly onto Malaysian
  employment. Gender is recorded as F/M; the 4 XNA records are excluded from gender metrics only.
- **Label.** "Payment difficulties" is Home Credit's definition, not a Malaysian default definition.

**Small groups and unreliable estimates.** Rule applied before reading the results: at least 1,000 applicants and
100 defaulters (T13).
- `Not working`: 11 applicants and 3 defaulters. Excluded from every comparison.
- Most age × income-type cells outside Working and Commercial associate fail the rule, e.g. under-25 State
  servants (156 applicants, 12 defaulters) and 55+ State servants (434, 18). They are reported, not interpreted.
- Under 25 meets the rule (2,430 applicants, 288 defaulters), but its TPR interval is still wide (0.730–0.825).
- Gender EOD straddles the reference point (0.099, CI 0.090–0.126), so no conclusion is possible either way.
- Thin-file applicants (475 in validation, 29 defaulters; reported in T2) are too few for any group-level
  fairness claim.

**Method**
- **Validation only.** The test partition stays untouched until D1 closure, and these figures may differ on test.
- **Many comparisons.** Single "smaller disparity" readings near the boundary (e.g. R1 gender DIR, interval
  starting at 0.0006) should not be over-read.
- **Threshold-specific.** All results hold at the 50%-recall threshold. A different threshold changes every rate,
  though not the direction of the age gradient.
- **No single metric shows fairness.** DIR, EOD, FPR, FNR and within-group calibration measure different things
  and cannot all hold together when base rates differ. Meeting a reference point on one measure (e.g. gender DIR
  0.867) does not make the model fair, and missing one is a signal to investigate, not a verdict.

## 6. Mitigation options (researched, not implemented)

| Approach | How it works | Effect on the disparities | Costs and risks | Practical for Lendisi? |
|---|---|---|---|---|
| **Group-specific thresholds** (post-processing; Hardt et al. 2016; fairlearn `ThresholdOptimizer`) | Separate thresholds per age band (or income type), chosen to equalise TPR/FPR or selection rates | Directly targets EOD/DIR; no retraining; calibration of scores unchanged | Uses age explicitly at decision time (different treatment by age). Raising the line for young applicants catches fewer young defaulters; lowering it for older ones flags more older repayers. Overall precision falls. Exact equalised odds needs randomised decisions. With 288 under-25 defaulters in validation, a group threshold is noisy | Technically simplest, and Lendisi's approval v1 already uses per-employment-type lines. But age-based lines need an explicit justification under the AICB fairness principle and BNM's fair-treatment expectations, and must be disclosed |
| **Reweighting** (pre-processing; Kamiran & Calders 2012) | Re-weight training rows so that outcome and group are independent in the training data, then retrain | Usually moderate; reduces reliance on group differences but does not guarantee any error-rate target | Needs retraining and a new search; can reduce accuracy and calibration; effect on tree models is often small | Feasible within the v2 pipeline; would be a new pre-stated experiment |
| **Fairness-constrained training** (in-processing; Agarwal et al. 2018; fairlearn `ExponentiatedGradient`) | Optimises accuracy subject to a bound on, e.g., equalised-odds difference; age needed at training only | Can reach a chosen disparity bound | Produces a *randomised mixture* of models; per-applicant explanations (SHAP, recourse) become harder, which matters for an XAI system; noticeable accuracy cost; longer training | Weakest fit for Lendisi's explainability goal |
| **Remove or coarsen age** ("fairness through unawareness") | Drop `AGE_YEARS` (or use broad bands) and retrain | Removes the direct path (about half the age gap), but tenure, card use and the ratio carry age information, so much of the gap may remain | Retraining; lower accuracy; may hide rather than remove disparity | Simple to explain; needs measurement, not assumption |
| **Change how the result is used** (no model change) | Show the repayment check as one factor with an age-disparity disclosure; give young applicants guidance rather than an adverse flag alone; human review for flagged young applicants | Does not change error rates; reduces the harm of a false positive | Disparity remains in the numbers | Consistent with Lendisi as a guidance tool; can be combined with any option above |
| **Better individual evidence** (longer term) | Data on young / thin-file borrowers' actual repayment; verified credit information | R0 shows individual information roughly halves the age FPR gap | Not available to Lendisi now | Recommendation for future work |

**Trade-offs common to all options**
- When base rates differ, equalising error rates gives up within-group calibration or accuracy (Kleinberg et al.
  2017).
- Every option changes who bears which error: fewer young repayers flagged usually means more young defaulters
  missed, or more older repayers flagged.
- Any mitigation should be one pre-stated experiment, chosen and evaluated on validation under the training-plan
  rules, before the single test run.

**Legal context (for the report, not legal advice).** Approaches to age in credit scoring differ by jurisdiction.
- **US:** Regulation B allows age in an empirically derived, statistically sound scoring system, but applicants
  aged 62 or older must be treated at least as favourably as younger applicants.
- **Malaysia:** BNM's revised *Fair Treatment of Financial Consumers* policy (March 2024) sets fair-treatment
  outcomes, including for vulnerable consumers. This investigation did not find a Malaysian rule specifically on
  age in credit scoring. Chapter 4 should present the age disparity against the AICB fairness principle and FTFC,
  not as a legal finding.

**Decision needed at D1 closure (yours).**
1. Accept D1 as is, and document the age and income-type disparities as a material limitation, with
   presentation changes in the app.
2. Or pre-state one mitigation experiment, e.g. age-band thresholds, or D1 without `AGE_YEARS`, evaluated on
   validation against D1 under the existing protocol.

Nothing in this investigation changes D1.

## References

- Agarwal, A., Beygelzimer, A., Dudík, M., Langford, J. & Wallach, H. (2018). A reductions approach to fair
  classification. *ICML*. Implemented as `fairlearn.reductions.ExponentiatedGradient`:
  https://fairlearn.org/main/api_reference/generated/fairlearn.reductions.ExponentiatedGradient.html
- Bank Negara Malaysia (2024). Policy Document on Fair Treatment of Financial Consumers (revised 27 March 2024):
  https://www.bnm.gov.my/en/news-publications/all-news/policy-document-on-fair-treatment-of-financial-consumers/
- Consumer Financial Protection Bureau. Regulation B, 12 CFR 1002.6(b)(2) and Official Interpretation:
  https://www.consumerfinance.gov/rules-policy/regulations/1002/6/
- Hardt, M., Price, E. & Srebro, N. (2016). Equality of opportunity in supervised learning. *NeurIPS*.
  Implemented as `fairlearn.postprocessing.ThresholdOptimizer`.
- Kamiran, F. & Calders, T. (2012). Data preprocessing techniques for classification without discrimination.
  *Knowledge and Information Systems*, 33(1), 1–33.
- Kleinberg, J., Mullainathan, S. & Raghavan, M. (2017). Inherent trade-offs in the fair determination of risk
  scores. *ITCS 2017*, 43:1–43:23. https://arxiv.org/abs/1609.05807
- Weerts, H. et al. (2023). Fairlearn: Assessing and improving fairness of AI systems. *JMLR*.
  https://arxiv.org/abs/2303.16626

## Files

| File | Content |
|---|---|
| `fairness_investigation_repay_d1.ipynb` | The analysis (rerun from this folder with the project `.venv`) |
| `tables/T1_*`–`T2_*` | Group error rates with Wilson intervals; extremes |
| `tables/T3_*`, `T4_*` | Age × gender, age × income type |
| `tables/T5_*`, `T6_*` | Calibration and within-group discrimination; base-rate vs error ratios |
| `tables/T7*`–`T9_*` | Mean SHAP by group; ratio interaction checks; gap decomposition; input profiles |
| `tables/T10_*`–`T12_*` | D1 vs R0–R3 disparities (paired bootstrap), performance, per-group rates |
| `tables/T13_*` | Sample sizes and reliability |
| `figures/F1`–`F5` | Error rates by group; base rates vs flagging; SHAP gap decomposition; set-up comparison; FPR by age across set-ups |
| `fairness_investigation_summary.json` | Key numbers and the 15 integrity checks |
