# Repayment model v2: training plan

Status: **revision 4, approved 12 Dec 2026.**

**Progress.**
- Done: T1a, T1b, T2 (11 Dec) and T2b (11 Dec).
- **D1 closed on 12 Dec 2026** by your written acceptance of `repay_v2_D1_closure_record.md`. D1's model, threshold,
  categories and reference distribution are frozen.
- T4 has **not** been run.

**Revision 4** (from `repay_v2_plan_rev4_note.md`, kept as the record):
- The repayment model is **advisory, never an automatic decline**.
- Advisory risk categories are added (section 6B).
- The closure criteria (section 10), the test run (section 11), the phases (section 12) and the exclusions
  (section 14) are amended to match.
- Two changes were made on merging, from your decisions of 12 Dec:
  - the labels are **Lower / Moderate / Elevated**;
  - percentile ranks are **research outputs only**, not shown to applicants.

**Revision 3** (approved 11 Dec 2026) adds the execution environment (section 3A) and the
ranking-preservation verification for any recalibration (section 6A, step 4). Revision 2 made five things
explicit: the threshold tie rule and its checks (section 6), the calibration procedure (section 6A), applicant-level
grouping in early stopping (section 4), the timing check before the search (section 4), and how the fairness
measures are to be read (section 7). Everything below is fixed *before* any model is fitted. A change after fitting starts needs a written reason in the training report, and can never be
prompted by test results.

Inputs: `data/processed/repay_v2_features.parquet` and `repay_v2_groups.parquet`, built by
`preprocess_repayment.ipynb` (38 checks passed). Feature definitions: `repay_feature_dictionary.md` (revision 3.1).
Shared code: `repay_features.py` (`FEATURE_SETS`, `MONOTONE`, `QuantileClipper`, `X_y`).

---

## 1. What is being trained, and why

| Set-up | Role | Question it answers |
|---|---|---|
| **D1** | **The only deployment candidate** | How well can repayment risk be ranked from what the Lendisi form collects? |
| R0 | Research reference | How much do the external credit scores (unavailable to Lendisi) add? |
| R1 / R2 / R3 | Research | How much do bureau records, Home Credit instalment records, or both add? |
| R4 | Sensitivity | How large would a bureau proxy for the self-reported answer look? |

No research result can change D1's inputs (dictionary section 8.0). R0–R4 are reported in Chapter 4 as the
information Lendisi gives up by not having credit records.

## 2. Data roles (unchanged from the agreed v2 plan)

| Partition | Applicants (defaults) | Used for |
|---|---|---|
| Train | 184,506 (14,895) | Tuning (5 saved folds), early stopping (inner split), the final fit |
| Validation | 61,502 (4,965) | Threshold, comparison between set-ups, calibration, fairness, subgroups. **Never used for tuning or early stopping** |
| Test | 61,503 (4,965) | **Untouched until D1 is closed.** Then all six set-ups are scored once, in one run, for reporting only |

## 3. Model and fixed settings (every set-up)

- XGBoost 3.3.0 (as pinned), `objective="binary:logistic"`, `tree_method="hist"`, `random_state=42`, a fixed
  `n_jobs`.
- No resampling, no class weighting (`scale_pos_weight = 1`), as decided for v1 and business v2.
- Missing values are left as `NaN`; XGBoost learns where to send them.
- Monotone constraints from `repay_features.MONOTONE`:
  - D1: none. This includes the three ratios (decision 10) and age and years employed (decision 8).
  - Research blocks: +1 (risk not lower) on the delinquency measures listed in dictionary section 7.2.
- Clipping: `QuantileClipper` on the three money ratios at the 1st/99th percentiles, inside a scikit-learn
  `Pipeline`. It is fitted on each fold's training rows, then on the whole training partition, and stored with
  the model.
- Saved as XGBoost JSON (not pickle: the pickle fails to load on the Windows `.venv`), plus an info JSON with the
  features, parameters, number of trees, clip limits, threshold and results.

## 3A. Execution environment (approved 11 Dec 2026)

- **Everything runs on your local Windows laptop, in the existing project environment** (`.venv`, Python 3.12.4,
  xgboost 3.3.0, scikit-learn 1.9.0, pandas 3.0.3 as pinned in `requirements.txt`). That covers T1a (the timing
  check), T1b, T2 and T4.
- **The cloud workspace is not used** for training, timing or evaluation.
- My shell on your computer is a Linux virtual machine and cannot run your Windows `.venv`. So:
  - I prepare the notebooks and write them to your `model/v2` folder;
  - **you run them**;
  - I read the saved outputs and results files from your folder to report and check them.
- Every results file records the run environment: Python and package versions, the CPU name and core count,
  `n_jobs`, the start and end times, and the seeds. So the runtime projection and the results can be traced to the
  machine that produced them.
- `n_jobs` is fixed for the whole run (set in T1a from your CPU's core count and recorded), so timing, tuning and
  final fits use the same threading.
- **Long-run safeguards:**
  - The search writes each completed set-up × configuration × fold result to `repay_v2_tuning.csv` as soon as it
    finishes.
  - If the laptop sleeps, restarts or the notebook stops, rerunning skips the completed fits and continues. Each fit
    depends only on its fixed seed and data, so resuming gives the same results as an uninterrupted run.
  - Keep the laptop on mains power, with sleep disabled, during T1b.

## 4. Tuning (training partition only)

**Search.** Random search with **30 configurations**. The list is drawn once with seed 42 and saved, and **the same 30
configurations are tried for every set-up**, so no set-up gets a better search than another.

| Parameter | Values |
|---|---|
| `max_depth` | 3, 4, 5, 6 |
| `learning_rate` | 0.02, 0.03, 0.05, 0.08 |
| `min_child_weight` | 1, 5, 20, 50 |
| `subsample` | 0.7, 0.85, 1.0 |
| `colsample_bytree` | 0.5, 0.7, 0.85, 1.0 |
| `reg_lambda` | 1, 3, 10 |
| `gamma` | 0, 0.5, 2 |

**Folds.** The 5 saved folds (`repay_v2_cv_folds.json`).

**Early stopping, without touching the scored fold.**
1. Within each fold, 10% of the fold's training **applicants** (stratified by `TARGET`, seed 42) are held aside as
   an early-stopping set.
2. Up to 3,000 trees are grown; growth stops after 100 rounds without AUC improvement on that set.
3. The held-out fold is scored only after the model is fitted, so the cross-validated scores are not biased by early
   stopping.

**Applicant-level grouping.**
- The repayment data has **exactly one row per applicant**: 307,511 rows and 307,511 distinct `SK_ID_CURR`
  (checked 11 Dec; `repay_features.build()` stops if an id is repeated).
- Each applicant's earlier Home Credit applications and bureau credits are already summarised into that one row
  (the research columns). They never appear as separate rows.
- So no applicant can be on both sides of any split.
- The inner split is still drawn over unique `SK_ID_CURR` values, not row positions. The notebook **asserts**, for
  every fold, that no id is in both the inner-training and early-stopping subsets. It asserts the same for the fold
  split and for the train/validation/test partitions.
- Limitation: if one person holds two different `SK_ID_CURR` values, the data cannot show it. This applies equally
  to every partition and every set-up.

**Selection rule.**
- For each set-up, choose the configuration with the **highest mean cross-validated ROC-AUC**.
- If two are within 0.0005, choose the one with fewer trees (median best iteration).
- PR-AUC is recorded for every configuration but does not choose.

**Final fit.**
- The chosen configuration is refitted on the whole training partition.
- The number of trees is set to the **median best iteration across the 5 folds**. There is no early stopping in the
  final fit, so validation stays untouched.

**Runtime: timing check before the search (step T1a).** About 6 × 30 × 5 = 900 fold fits plus 6 final fits.
1. The check runs on **your laptop** (section 3A), the machine that will run the search.
2. It times fold 0 only, early stopping as in the search, for:
   - **D1** (16 inputs, the fewest) and **R3** (41 inputs, the most);
   - **two configurations** from the saved list: the one expected to be slowest (lowest learning rate, then the
     greatest depth) and the median-complexity one.
   That is 4 timing fits. Their models are discarded and not used for any selection.
3. Projection: the per-fit time of each set-up is interpolated by its number of inputs between D1 and R3, using the
   mean of the two configurations. Then total = Σ over set-ups (per-fit time × 30 × 5) + 6 final fits. Because the
   slowest configuration is included, the projection leans towards an overestimate.
4. **The projection is reported to you before the search starts**, together with the timings it is built from.
5. Pre-stated rule:
   - If the 30-configuration projection is **10 hours or less**, keep 30.
   - Otherwise use **20 configurations for every set-up** (the first 20 of the saved list).
   - If even 20 would take more than 10 hours, stop and ask.
   - The budget is never changed for one set-up alone, and the choice is recorded in the training report.

## 5. Metrics (every set-up)

| Measure | Where |
|---|---|
| ROC-AUC, PR-AUC | CV mean ± SD (5 folds); validation |
| Paired difference from D1 | ROC-AUC and PR-AUC. CV: mean fold-wise difference, and in how many of 5 folds the set-up beats D1. Validation: paired bootstrap 95% interval (2,000 resamples of applicants, seed 42) |
| Brier score, Brier skill score | validation |
| Calibration | reported first, without changing anything: section 6A, step 1 |
| At the threshold (section 6) | recall actually achieved, precision, F1, specificity, share of applicants flagged, false alarms per default caught |

## 6. Threshold rule (approved 11 Dec 2026)

**Rule, for each set-up separately, on its own validation predictions from the final model:**
> the threshold is the **highest predicted probability *t* at which validation recall is at least 50%**. An
> applicant is flagged when the predicted probability is **≥ *t***.

**How *t* is found.** Take the **distinct** predicted probabilities of all validation applicants, in descending
order. *t* is the highest of these values *v* for which recall(*v*) ≥ 0.50, where recall(*v*) is the number of
defaulters with probability ≥ *v*, divided by 4,965.
- This is the same value as the score of the 2,483rd highest-scored defaulter (2,483 = ⌈0.5 × 4,965⌉).
- The notebook computes it the first way and checks it against the second.

**Ties.** Every applicant whose probability equals *t* is flagged, defaulter or not. The number of applicants and of
defaulters tied at *t* is reported.

**Checks the notebook asserts for every set-up:**
1. recall(*t*) ≥ 0.50;
2. at the **next higher distinct** predicted probability *t*⁺, recall(*t*⁺) < 0.50. Both recalls are reported, so
   the reader can see that *t* is the highest threshold reaching 50%;
3. every applicant with probability = *t* is flagged, and no applicant below *t* is.

**Reported with *t*:** the recall achieved (to three decimals; it can be slightly above 50% because of ties), with
precision, F1, specificity, the share flagged, and false alarms per default caught.

**Number precision.** XGBoost returns probabilities in 32-bit floating point. *t* is saved as that exact 32-bit
value, and the app must compare in the same precision, so an applicant tied with *t* is flagged in the app exactly
as in validation.

Reported for context, but **not used to choose**:
- the 40% and 60% recall lines and the max-F1 line;
- the bootstrap stability of *t* (2,000 resamples: the range of re-chosen thresholds), as was done for business v2.

**Two points for interpretation (stated now, so they are not read as findings later):**
1. Validation recall is about 50% *by construction*. An unbiased recall estimate comes only from the test run.
2. *(Revision 4.)* A 50% recall line flags about a quarter of applicants. In the app, this is the share shown the
   **Elevated** category, as a caution, not a decline. How it combines with the approval model and DSR is set by
   the advisory design spec. It is reported here, not tuned.

## 6A. Calibration: report first, recalibrate only if justified

Calibration is whether a predicted 10% risk means about 10 in 100 such applicants default. Recalibration (if any)
uses an increasing map. It is therefore **expected** to leave the ranking, the AUC and who is flagged unchanged
(the threshold moves through the same map), and to change only the probability values the app would show. That
claim is **made only after step 4 verifies it** on the frozen map.

**Step 1: report (T2, every set-up, nothing is changed).**
- On validation, for the final model as trained: the calibration intercept and slope (logistic fit of the outcome
  on the logit of the prediction), a 10-bin reliability curve, the Brier score and the Brier skill score.
- As a second, independent view: the same measures on the **out-of-fold training predictions** of the chosen
  configuration's 5 fold models, as was done for business v2. These rows were not used to fit the model that
  scored them.

**Step 2: propose only if justified (at D1 closure).** Recalibration is proposed only if both hold:
- the validation slope is outside 0.8–1.2, or the intercept is outside ±0.2;
- the out-of-fold training calibration departs **in the same direction**.

If either fails, no recalibration is proposed, and the probabilities are described as they are.

**Step 3: if you approve a proposal, how it is fitted and evaluated.**
- Method: logistic (Platt) recalibration on the logit of the prediction. It has two parameters, so it is hard to
  overfit with about 5,000 validation defaulters.
- **Honest evidence of improvement: cross-fitting within validation.**
  1. Validation is split into 5 stratified parts (seed 42).
  2. For each part, the map is fitted on the other four and applied to that part.
  3. The pooled cross-fitted predictions give the validation Brier score, intercept and slope *after*
     recalibration. No applicant is scored by a map fitted on itself.
- **Never reported as evidence:** validation results computed with a map that was fitted on the same validation
  applicants.
- **The map that is kept** is fitted on all of validation and then frozen. The single test run (section 11) reports
  calibration with and without it, and that is the independent confirmation.
- The cross-fitted predictions above come from five slightly different maps, one per part. They can reorder
  applicants across parts, so their AUC can differ slightly from the uncalibrated AUC. They are used **only** as
  calibration evidence (Brier score, intercept, slope). The ranking claim is about the single frozen map, verified
  in step 4.

**Step 4: verify that the frozen map preserves ranking and classifications.** This must pass before anyone says
recalibration "only changes the displayed probabilities". It runs on validation (T3) and again in the single test
run (T4), and asserts:
1. **The map is increasing.** The fitted slope on the logit is > 0. If it is not, the method is rejected, not
   adjusted.
2. **Order is preserved.** For the distinct uncalibrated probabilities in ascending order, the calibrated values are
   in the same order, with no two distinct uncalibrated values becoming equal (this checks rounding in the stored
   precision). Tied uncalibrated values stay tied. Reported: the number of order violations and of merged values,
   which must be 0.
3. **ROC-AUC and PR-AUC are unchanged** (difference < 1e-9).
4. **Threshold classifications are identical.** The calibrated threshold is *t*_cal = map(*t*), saved in the same
   precision. For every applicant, (*p* ≥ *t*) equals (map(*p*) ≥ *t*_cal). Reported: the number of applicants whose
   flag differs, which must be 0, and recall, precision and F1 before and after, which must be identical.
5. **The live path gives the same flags.** For 5,000 sampled applicants, the live scoring path (`prepare()` →
   frozen model → frozen map → *t*_cal) flags exactly the same applicants as step 4.4. This is checked offline, in
   the notebook; the app is not touched.

If any check fails, the recalibration is not adopted. The failure is reported at D1 closure (or in the test
report), and the "only changes displayed probabilities" statement is not made.

## 6B. Advisory risk categories (revision 4, approved 12 Dec 2026)

**What the categories are.** Lower, Moderate and Elevated predicted risk are **research-defined relative
categories for Lendisi**.
- They are not universal financial risk classifications. Their lines are not proven boundaries between safe and
  risky borrowers.
- The Lower/Moderate line is a **dataset reference rate**, the average default frequency of Home Credit training
  borrowers. The Elevated line is the 50%-recall threshold.
- Both describe Home Credit borrowers, not Malaysian applicants.

**Role of the threshold.** The threshold *t* from section 6 becomes the **Elevated line**. It is no longer a veto.
Its rule, value, 32-bit precision and checks are unchanged.

**The Lower/Moderate line *m*** (option A, chosen 11 Dec 2026) is the **default rate of the training partition**:
defaulters ÷ 184,506. It comes from labels only, with no model. It is the same for every set-up. The validation
and test partitions are not used to set it.

| Category | Rule (*p* = the model's predicted probability of default, 32-bit) |
|---|---|
| Lower | *p* < *m* |
| Moderate | *m* ≤ *p* < *t* |
| Elevated | *p* ≥ *t* |

**Provenance (checked in T2b).** Neither line is recalculated from predictions.
- *m* is read from `repay_v2_features.parquet` with a partition filter of `train`, using only `SK_ID_CURR`,
  `partition` and `TARGET`. The checks: only `train` rows, 184,506 of them, with IDs equal to the split file.
- *t* is read unchanged from each model's saved info file. The checks: its float32 hex matches, and its share
  flagged and recall equal the saved figures.
- Every input file's SHA-256 is checked before use, and again at the end.

**Checks the notebook asserts:**
1. *m* < *t*. If not, the Moderate band is empty, the categories are reported as two, and neither line is moved.
2. Every applicant falls into exactly one category.
3. The Elevated share equals the share flagged in T2.

**Percentile ranks: research outputs only (12 Dec 2026).**
- Each model's validation predictions are saved in full, sorted in float32, as its **reference distribution**
  (`model/v2/categories/repay_v2_<set>_reference.npy`, SHA-256 in `repay_v2_<set>_categories.json`).
- The rank is the share of reference values **strictly below** *p*, found with `searchsorted(side="left")`. Every
  applicant tied at one value therefore gets the same rank, whatever the row order.
- The rank is checked against a direct count for every validation applicant, and against a reference rebuilt from a
  shuffled copy.
- References are **model-specific**. A rank describes position only within that model's validation predictions, and
  ranks from different models are not interchangeable.
- Ranks are reported in research outputs. They are **not shown to applicants**.

**What the applicant sees** is set by the advisory design spec:
- the **category is the headline**;
- the repayment score, 100 × predicted probability of repayment, sits under "details", described as a model
  estimate, not a guarantee;
- then the main factors.

The score is not the headline because the Moderate band is under 2 points wide on that scale.

**Reported, not used to move either line** (validation now, test in T4). This applies to **D1, and to D1_AgeRemoved
as a labelled sensitivity evaluation, only**. R0–R4 have no categories (section 11):
- the category shares, overall and by age band, gender (unknown excluded) and income type;
- the observed default rate in each category, with 2,000-resample bootstrap intervals. These describe the Home
  Credit population only, are never presented as the rate a Malaysian applicant should expect, and are guaranteed
  by no boundary;
- the share of repayers and of defaulters in each category, by age band.

**Interpretation, stated in advance:**
1. *t* comes from a statistical rule (50% recall), not from the cost of a missed warning against an unnecessary
   one.
2. The categories are not calibrated to Malaysian applicants.

## 7. Fairness (every set-up; validation now, test in the single test run)

**What "favourable" means here.** Using fairlearn 0.14, as in v1, "not flagged" is the favourable outcome
**within the repayment risk model only**. Not being flagged does **not** mean an applicant is approved or eligible
for financing. Lendisi's overall result also depends on:
- the approval model;
- the debt-service-ratio rule;
- the self-reported history notes, which are caution notes only.

These metrics describe how the repayment model alone treats groups.

Groups:

| Attribute | Groups | Notes |
|---|---|---|
| Gender | F, M | The 4 XNA applicants (1 in validation) are left out of this attribute only |
| Age band | <25, 25–34, 35–44, 45–54, 55+ | all groups ≥ 1,000 in validation |
| Income-type group | Working, Commercial associate / self-employed, State servant, Pensioner | `Not working` (11 in validation) is reported, but excluded from the metric (< 1,000) |

- **DIR** is the lowest group's not-flagged rate ÷ the highest group's. Its reference point is ≥ 0.80, from the
  four-fifths rule (29 CFR 1607.4(D)).
- **EOD** is fairlearn's equalised-odds difference. Its reference point is ≤ 0.10, the tolerance used in the AIF360
  toolkit.
- **These reference points are evaluation conventions, not definitive proof of fairness.**
  - Meeting them on one dataset does not show the model is fair.
  - Missing them signals a disparity to examine, not a verdict.
  - Neither covers every notion of fairness; with different base rates, DIR and EOD cannot both be satisfied in
    general.
- Both come with bootstrap 95% intervals (2,000 resamples).
- The base default rates of each group are shown next to the metrics. Men 10.1% vs women 7.0%, and under-25s 11.9% vs
  55+ 5.2%, so DIR and EOD are expected to pull against each other.

**No mitigation in this run.** A result outside a reference point is reported with its interval and discussed at
D1 closure (section 10), as was done for business v2.

**Wording.** Results are described as "within" or "outside" the reference point, with the 95% interval and the
group sizes. They are never described as "passed", "fair" or "unbiased".

## 8. Subgroups (every set-up)

Validation ROC-AUC, PR-AUC, recall and precision at the set-up's threshold, with bootstrap 95% intervals:

| Subgroup | Validation applicants (defaults) | Reading |
|---|---|---|
| Under 25 | 2,430 (288) | main subgroup result |
| No bureau record | 8,903 (900) | main subgroup result |
| Thin file | 475 (29) | **indicative only** |

## 9. Explanations (D1, validation)

- TreeSHAP on a fixed random sample of 10,000 validation applicants (seed 42).
- Global importance, with the one-hot columns summed into "Employment type" and "Education". TreeSHAP values are
  additive, so the sums are exact.
- **Decision 8 follow-up:** SHAP dependence of `AGE_YEARS` and `YEARS_EMPLOYED` (with `NaN` tenure shown
  separately). They are compared with the EDA trends: risk falls with age and with tenure. If a fitted shape is
  implausible (e.g. risk rising with tenure over a wide range), it is reported at D1 closure. It is not fixed by
  adding a constraint in this run.
- Dependence plots for the three ratios. The clip limits are marked on them.

## 10. Closing D1 (her decision, after reviewing the validation results)

D1 is closed when you accept, in writing:

1. the chosen configuration and number of trees;
2. the threshold *t* and its achieved recall, precision and F1;
3. **calibration:** the step 1 results (section 6A). If the step 2 rule is met, the recalibration proposal with
   its cross-fitted validation evidence (step 3). If not, the probabilities are described as they are;
4. the fairness wording;
5. the plausibility of the fitted age and tenure shapes;
6. *(revision 4)* **the candidate**: D1, or D1_AgeRemoved (`model/v2/fairness/age_removed_experiment/`), judged in
   your priority order for the advisory role:
   1. calibration within groups;
   2. fairness gaps, reported and disclosed (better calibration does not make a model fair, so unequal caution
      rates and error rates are reported whichever model is chosen);
   3. explainability;
   4. predictive performance.
   - D1_AgeRemoved was devised after viewing validation results, so its validation figures carry selection
     optimism. This is stated in either case.
7. *(revision 4)* **the section 6B category results** for the chosen model, with their disclosure wording.

After closure, D1's model, threshold and any calibration are frozen, together with *m* and its reference
distribution.

## 11. The single test run

- After D1 is closed, all six frozen set-ups are scored on the test partition **once**, in one notebook run, with
  their own frozen thresholds.
- The same tables as sections 5, 7 and 8 are produced, with bootstrap intervals, and test D1 is compared with
  v1's reported test results.
- Nothing is changed because of the test results. If an implementation defect is found, it is fixed and disclosed,
  and the test run is repeated only to correct the defect.
- *(Revision 4, scope clarified 12 Dec 2026.)* **Scope of the section 6B category evaluation in T4:**

  | Model | Category evaluation in T4 |
  |---|---|
  | D1 | **Full.** Every section 6B table, using its frozen *m*, *t* and reference distribution |
  | D1_AgeRemoved | **Separately labelled sensitivity evaluation.** The same section 6B tables, using its own frozen *t* and reference |
  | R0–R4 | **None.** They keep their existing predictive, calibration, fairness and subgroup evaluations (sections 5–8). They have no categories, no reference distributions and no applicant-facing interpretation, because they are research set-ups and are never deployed |

  This does not widen T4. No category file or reference distribution is created for R0–R4.
- *(Revision 4.)* For D1 and D1_AgeRemoved, the test run reports the section 6B tables. It applies the **frozen**
  *m*, *t* and reference
  distributions exactly as saved, after checking their SHA-256. Nothing is recomputed from test predictions: no
  category boundary, no percentile reference, no threshold.
- *(Revision 4, scope decided 12 Dec 2026.)* **D1_AgeRemoved is scored in the same run, as a separately labelled
  sensitivity row:**
  - It is an experimental sensitivity analysis. It is **not a seventh set-up**, and the six-set-up comparison is
    unchanged.
  - D1 remains the primary model. D1_AgeRemoved's test results **cannot replace D1** or trigger any model change.
  - It uses its own frozen experimental threshold and its own reference distribution, scored once on the same test
    partition.
  - Its post-validation development and the resulting selection optimism are disclosed beside its results.

## 12. Phases and stops

| Phase | Work | Partitions touched | Stop |
|---|---|---|---|
| T1a | **Starts only on your instruction.** Timing check on your laptop (4 fits, discarded); projected runtime; 30 or 20 configurations by the rule in section 4 | train (fold 0) | **Projection reported to you before the search**; stop only if even 20 configurations exceed 10 hours |
| T1b | Tuning for all six set-ups (CV) | train | — |
| T2 | Final fits; thresholds; validation metrics, comparison, fairness, subgroups, SHAP | train, validation | **Stop for your review** |
| T2b | *(Revision 4.)* Section 6B categories, reference distributions and tables for D1 and D1_AgeRemoved, from saved validation predictions. No refitting; no existing output modified; output in `model/v2/categories/`. **Done 11 Dec 2026** (45 checks). | train labels (for *m*), validation predictions | Stop for your review |
| T3 | D1 closure (section 10, items 1–7). **Done 12 Dec 2026** (`repay_v2_D1_closure_record.md`) | — | your decision |
| T4 | Single test run; training report (`repay_v2_report.md`) | test (once) | **Stop for your review** |
| — | App integration (instalment fix first, decision 9) | — | not part of this plan |

## 13. Files the training will produce

| File | Content |
|---|---|
| `model/v2/train_repayment_v2.ipynb` | T1–T2 |
| `model/v2/test_repayment_v2.ipynb` | T4 |
| `model/v2/repay_v2_search_configs.json` | the 30 configurations (seed 42) |
| `model/v2/repay_v2_tuning.csv` | every set-up × configuration × fold: ROC-AUC, PR-AUC, best iteration |
| `model/v2/repay_v2_<set>_model.json`, `repay_v2_<set>_info.json` | the six final models, their settings, clip limits, thresholds and results |
| `model/v2/repay_v2_validation_results.csv`, `repay_v2_fairness.csv`, `repay_v2_subgroups.csv` | the T2 tables |
| `model/v2/figures/repay_v2_*.png` | comparison, calibration, SHAP and threshold figures |
| `model/v2/repay_v2_report.md` | the development report, in the format of `msme_v2_report.md` |

## 14. Not in this plan (recorded so they are not added silently)

- Clipped vs unclipped D1: a possible later sensitivity check.
- Fairness mitigation (per-group thresholds or per-group category lines): not planned. *(Revision 4:)* no
  mitigation is applied to D1. D1_AgeRemoved, the one controlled mitigation experiment, is reported as a
  sensitivity analysis only.
- Percentile ranks shown to applicants: not planned (section 6B).
- Any change to D1's inputs: needs a form question, a dictionary revision and your decision.
- App changes, including the instalment calculation (decision 9). *(Revision 4:)* the advisory role ships with
  **v2 integration only**; v1 is not modified.
- Approval v2 (not started). Business v2 stays frozen.
