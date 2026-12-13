# Repayment model v2: post-training threshold analysis (validation, all six set-ups)

Date: 11 Dec 2026. **Status: exploratory analysis only.**
- No model was retrained.
- No model file, approved threshold, T2 output, training-plan rule or app file was changed.
- The test partition was not loaded.

Notebook: `threshold_analysis_repay_v2.ipynb`, which passes 11 checks. Tables are in `tables/` and figures in
`figures/`. The `updated_prediction` columns for every set-up and threshold are in
`updated_predictions_validation.parquet` (a new file).

**Data.** The T2 validation predictions: 61,502 applicants, of whom 4,965 defaulted (8.07%).

**Approved vs exploratory.**
- The **approved** threshold of each set-up is the T2 one, chosen by the pre-stated rule: the highest
  probability giving at least 50% validation recall.
- Every other threshold here is **exploratory**. Replacing the rule would need a revision of the training plan
  and your approval, before the test run.
- A threshold chosen by looking at validation is optimistic on validation.

**Sufficiency rule (stated before the results).** A threshold result is "insufficient" if fewer than 100
applicants are flagged, or fewer than 30 of them defaulted. Such rows are reported but not interpreted.

| Set-up | Approved threshold | Recall | Precision | F1 | Flagged |
|---|---|---|---|---|---|
| **D1** (deployable) | 0.0987 | 0.500 | 0.156 | 0.238 | 25.9% |
| R0 | 0.1252 | 0.500 | 0.212 | 0.298 | 19.1% |
| R1 | 0.1001 | 0.500 | 0.159 | 0.242 | 25.3% |
| R2 | 0.1011 | 0.500 | 0.162 | 0.245 | 24.9% |
| R3 | 0.1031 | 0.500 | 0.167 | 0.250 | 24.2% |
| R4 | 0.0999 | 0.500 | 0.159 | 0.242 | 25.3% |

---

## 1. Predicted probabilities are concentrated below 20%

Tables T1–T2; figures F1–F2.

| | D1 | R0 | R1 | R2 | R3 | R4 |
|---|---|---|---|---|---|---|
| Below 10% | 74.7% | 73.9% | 74.6% | 74.7% | 74.5% | 74.7% |
| 10–20% | 21.0% | 17.9% | 20.8% | 20.6% | 20.6% | 20.9% |
| 30% or more | 0.4% | 2.8% | 0.5% | 0.8% | 0.9% | 0.4% |
| Median | 0.065 | 0.054 | 0.065 | 0.064 | 0.064 | 0.065 |
| 99th percentile | 0.265 | 0.397 | 0.272 | 0.285 | 0.292 | 0.266 |
| Maximum | 0.470 | 0.829 | 0.532 | 0.800 | 0.619 | 0.477 |
| Applicants ≥ 40% | 5 | 587 | 14 | 99 | 98 | 8 |
| Applicants ≥ 60% | 0 | 52 | 0 | 6 | 1 | 0 |

**Concentration.** About 95% of applicants sit below 20% in every set-up except R0 (92%).
- This is what a model should produce when the base rate is 8% and the inputs separate risk only moderately.
- It is not a fault in the probabilities.
- Observed default rates follow the predictions closely in the populated bins: about 5% in 0–10%, 14% in 10–20%
  and 23–24% in 20–30%. So the probabilities are well calibrated where the applicants are.

**Consequence for thresholds.**
- For D1, R1 and R4, thresholds of **40% and above flag almost nobody** (0–14 applicants). They do not describe a
  usable operating point.
- D1's best achievable precision is about 25%: even its highest-risk applicants (30–40%) default only 26% of the
  time.
- Only R0 has a real upper tail. It uses external credit scores, which separate individuals much better (default
  rate 45% in its 40–50% bin).

## 2. Alternative thresholds

Table T3 (all confusion counts and metrics; precision with 95% bootstrap intervals). D1 below; all set-ups are in
T3.

| D1 threshold | TP | FP | TN | FN | Flagged | Precision (95% CI) | Recall | F1 | Specificity |
|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 4,312 | 37,708 | 18,829 | 653 | 68.3% | 0.103 (0.100–0.105) | 0.868 | 0.184 | 0.333 |
| 0.08 | 3,121 | 19,507 | 37,030 | 1,844 | 36.8% | 0.138 (0.134–0.142) | 0.629 | 0.226 | 0.655 |
| **0.0987 (approved)** | 2,483 | 13,427 | 43,110 | 2,482 | 25.9% | 0.156 (0.151–0.161) | 0.500 | 0.238 | 0.763 |
| 0.10 | 2,449 | 13,104 | 43,433 | 2,516 | 25.3% | 0.157 (0.152–0.163) | 0.493 | 0.239 | 0.768 |
| 0.12 | 1,913 | 9,022 | 47,515 | 3,052 | 17.8% | 0.175 (0.168–0.182) | 0.385 | 0.241 | 0.840 |
| 0.15 | 1,305 | 5,147 | 51,390 | 3,660 | 10.5% | 0.202 (0.192–0.212) | 0.263 | 0.229 | 0.909 |
| 0.20 | 625 | 2,041 | 54,496 | 4,340 | 4.3% | 0.234 (0.219–0.250) | 0.126 | 0.164 | 0.964 |
| 0.30 | 62 | 182 | 56,355 | 4,903 | 0.4% | 0.254 (0.203–0.313) | 0.012 | 0.024 | 0.997 |
| 0.40 | 0 | 5 | 56,532 | 4,965 | 0.0% | insufficient | 0 | 0 | 1.000 |
| 0.50, 0.60 | 0 | 0 | 56,537 | 4,965 | 0 | no applicant flagged | 0 | 0 | 1.000 |

**Adjustment for sparse ranges.** Because 40–60% is empty or nearly empty for most set-ups, the analysis adds a
1-point grid from 4% to 30% (table T5; figures F3–F4). That is where every set-up's applicants actually are.

## 3. Comparison with the approved threshold

Table T4; figures F3–F4.

**Precision rises slowly; recall falls fast.** For D1, relative to the approved threshold:

| D1 move | Δ precision (95% CI) | Δ recall | Δ applicants flagged | Extra defaulters missed | Extra repayers flagged | Default rate of applicants whose flag changes |
|---|---|---|---|---|---|---|
| to 8% (lower) | −0.018 (−0.021 to −0.015) | +0.129 | +6,718 (+10.9 pts) | −638 | +6,080 | 9.5% |
| to 12% | +0.019 (+0.015 to +0.022) | −0.115 | −4,975 (−8.1 pts) | +570 | −4,405 | 11.5% |
| to 15% | +0.046 (+0.039 to +0.053) | −0.237 | −9,458 (−15.4 pts) | +1,178 | −8,280 | 12.5% |
| to 20% | +0.078 (+0.064 to +0.093) | −0.374 | −13,244 (−21.5 pts) | +1,858 | −11,386 | 14.0% |
| to 30% | +0.098 (+0.047 to +0.156) | −0.488 | −15,666 (−25.5 pts) | +2,421 | −13,245 | 15.5% |

**What this shows**
- **Precision.** Precision improves with every step up, and the intervals exclude zero, so the change is real.
  But it is **small**: from 15.6% to 17.5% at 12%, and to 20.2% at 15%. Even at 30%, three in four flagged
  applicants still repay.
- **Recall.** It falls steeply: from 50% to 38.5% at 12%, and to 26% at 15%. Each additional point of precision
  costs about 5–6 points of recall.
- **Who stops being flagged.** Moving from the approved line to 12% un-flags 4,975 applicants who default at 11.5%
  (about 1.4 times the 8.07% average). At 15%, those un-flagged default at 12.5%. Raising the threshold does not
  remove "safe" applicants; it stops flagging a group that is clearly riskier than average.
- **Lowering the threshold.** Moving down to 8% catches 638 more defaulters, but flags 6,718 more applicants: more
  than a third of all applicants are flagged, and the newly flagged default at only 9.5%.
- **Is the precision gain from a higher threshold meaningful?** Statistically yes; practically no. Because the
  probabilities are concentrated and calibrated, the applicants just above and just below any line in the 8–15%
  range have similar risk. Moving the line mostly trades flags for missed defaulters at almost the same rate.
- **F1 hardly varies** (D1: 0.238 at the approved line, 0.242 at its maximum at 11%; T7). It cannot tell these
  thresholds apart, which is one more reason not to choose by F1.
- **The research set-ups behave the same way** (T4), with R0 the exception: its tail gives a steeper
  precision-recall curve (precision 28% at 20%, 48% at 40%), but at recall of 29% and 6%.

**What missing more defaulters means for Lendisi.** A defaulter whom the repayment check misses gets no repayment
warning. The DSR rule and the approval model still apply, and the self-reported history notes are caution only.
- That applicant is more likely to take on a loan they will struggle to repay, risking arrears, penalty charges
  and a negative CCRIS record. For B40 and first-time borrowers, this is the harm Lendisi exists to help avoid.
- At 12%, about 570 more of the 4,965 validation defaulters (11.5 points of recall) would be missed. At 15%, about
  1,178 more would be.
- The opposite error, flagging a repayer, discourages or delays a borrower who would have managed. The fairness
  investigation showed that cost falls mostly on younger applicants.

**D1 by age** (table T6, figure F5):

| D1 threshold | FPR <25 | FPR 55+ | TPR <25 | TPR 55+ | FPR range | TPR range |
|---|---|---|---|---|---|---|
| 0.08 | 0.735 | 0.094 | 0.903 | 0.219 | 0.640 | 0.683 |
| **0.0987 (approved)** | 0.586 | 0.049 | 0.781 | 0.148 | 0.538 | 0.634 |
| 0.12 | 0.437 | 0.021 | 0.625 | 0.065 | 0.416 | 0.560 |
| 0.15 | 0.249 | 0.010 | 0.448 | 0.034 | 0.239 | 0.414 |

- **What a higher threshold does.** It reduces young applicants' false flags (0.586 to 0.437 at 12%) and narrows the
  absolute gaps.
- **What it costs.** Defaulters aged 55+ go from mostly missed to almost entirely missed (TPR 0.148 to 0.065), and
  the young-vs-old ordering is unchanged.
- **Why that does not fix the age problem.** A single higher threshold reduces everyone's flags. It does not
  remove the age-driven score shift found in the fairness investigation, so it is not a substitute for the D1
  closure decision on fairness.

## 4. Recommendation (exploratory; not implemented)

**How the operating points were judged** (not by maximum precision or maximum F1):
- the purpose of each set-up;
- how many defaulters are missed;
- how many repayers are flagged;
- whether a precision gain is practically meaningful;
- the default rate of the applicants a move affects;
- for D1, the effect by age.

| Set-up | Recommended operating point | Reasoning |
|---|---|---|
| **D1** | **Keep the approved threshold (0.0987, 50% recall).** Record **12%** as an exploratory sensitivity point only | Above the approved line, precision gains are small (+1.9 points at 12%) against large recall losses (−11.5 points, about 570 more defaulters missed). The applicants it would stop flagging default at 1.4 times the average. Below it, more than a third of applicants are flagged for a small gain. The probabilities are calibrated and concentrated, so no point between 8% and 15% is clearly better, and the pre-stated rule remains the defensible choice. 12% is worth reporting as the "fewer flags" alternative: 17.8% flagged, recall 38.5%, precision 17.5%, under-25 FPR 0.437. But it should be weighed in the D1 fairness decision, not adopted as a threshold change on its own. Thresholds of 30% and above are not usable for D1 (0.4% or fewer flagged, about 1% recall) |
| R0 | Keep the approved threshold (0.1252) | Research only. Its purpose is comparison with D1 **at the same recall**; a different rule would break that comparison. Its tail could support a high-precision "priority review" band (about 48% precision at 40%, 6% recall), but only as a research observation |
| R1, R2, R3, R4 | Keep the approved thresholds (about 0.100–0.103) | Research only, so comparability with D1 is the priority. Their curves are almost identical to D1's (F4); the same trade-off argument applies. A fixed-probability threshold such as 10% would give each set-up a slightly different recall and make the comparison less clean |

**Why not 50% or 60%?** For the deployable model they are not operating points at all: D1 flags no applicant at
either level. For research set-ups that reach them, recall is 0–2%, which would miss almost every defaulter.

**What would be needed to change the approved threshold.** A revision of the training plan stating the new rule
(for example a recall target of 40%, or a cap on the share flagged), your approval, and a decision **before** the
single test run. The new rule would be applied identically to D1 and R0–R4. This analysis does not do that.

## 5. Notes for the FYP report

- **The 50% recall rule.** It was fixed before training, and this analysis supports keeping it. The alternatives
  move along a shallow precision–recall trade-off; none offers a meaningfully better balance.
- **Low absolute precision is expected.** Precision of about 16% at 50% recall follows from an 8% base rate and
  moderate discrimination (ROC-AUC 0.69). It is twice the base rate, but it means the repayment check should be
  presented as **screening guidance**, not a prediction that a flagged applicant will default.
- **Limitations.** Validation only (the test results may differ); exploratory thresholds chosen after seeing
  validation are optimistic; Home Credit data, as in the earlier reports.

## Files

| File | Content |
|---|---|
| `threshold_analysis_repay_v2.ipynb` | The analysis (rerun from this folder with the project `.venv`) |
| `updated_predictions_validation.parquet` | `updated_prediction_<set>_<threshold>` columns for each set-up, for the approved and requested thresholds |
| `tables/T1_probability_bins.csv`, `T2_concentration.csv` | Distribution by 10-point bin; concentration summary |
| `tables/T3_threshold_metrics.csv` | Confusion counts and metrics at each threshold, with precision intervals and sufficiency |
| `tables/T4_vs_approved.csv` | Changes relative to the approved threshold (paired bootstrap) |
| `tables/T5_fine_grid_metrics.csv` | 1-point grid, 4–30% |
| `tables/T6_D1_age_rates_by_threshold.csv` | D1 TPR/FPR by age band at each threshold |
| `tables/T7_operating_points.csv` | Approved, 8%, 12%, 15% and max-F1 (context) per set-up |
| `figures/F1`–`F5` | Bins and default rates; fine distribution; metrics by threshold; precision–recall trade-off; D1 FPR by age |
| `threshold_analysis_summary.json` | Approved thresholds, settings and checks |
