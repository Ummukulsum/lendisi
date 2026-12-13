# Repayment v2 training plan: revision 4 note (proposed)

Date: 11 Dec 2026. **Status: methodology approved by you on 11 Dec 2026, with seven clarifications, all included
below.**
- The first four cover category meaning, the percentile reference, category default rates, and frozen values at
  test.
- The last three cover percentile ties, partition provenance, and model-specific reference distributions.
- T2b ran under this note on 11 Dec 2026.
- **Merged into `repay_v2_training_plan.md` as revision 4 on 12 Dec 2026.** That plan is now the authoritative
  text, and this note is kept as the record.
- Your decisions of 12 Dec were applied on merging:
  - labels **Lower / Moderate / Elevated**;
  - percentile ranks are research outputs only, not shown to applicants;
  - the category is the headline, with the score under "details";
  - D1_AgeRemoved is a sensitivity row in T4.
- Where this note differs from the plan, the plan applies.
- It amends `repay_v2_training_plan.md` (revision 3).
- On approval, its text is merged into that plan as revision 4, and this note is kept as the record.
- No model, threshold, notebook or app file changes because of this note.

**Why.** On 11 Dec you decided that the repayment model is **advisory, never an automatic decline**. The design is
in the Claude Doc *Lendisi repayment advisory design spec*. That changes:
- what the approved threshold *means* in the app;
- what D1 closure has to weigh.

The rules below are fixed **before** any category is computed.

---

## A. New section 6B: risk categories (after section 6)

**What the categories are.** Low, Moderate and Elevated are **research-defined relative categories for
Lendisi**. They are not universal financial risk classifications, and their lines are not proven boundaries between
safe and risky borrowers.
- The Low/Moderate line is a **dataset reference rate**: the average default frequency of Home Credit training
  borrowers.
- The Elevated line is the 50%-recall threshold.
- Both describe Home Credit borrowers, not Malaysian applicants.

**Role of the threshold.** The threshold *t* from section 6 becomes the **Elevated line**. It is no longer a veto.
Its rule, value, 32-bit precision and checks are unchanged.

**Low/Moderate line (option A, chosen 11 Dec 2026).** The line *m* is the **default rate of the training
partition**: defaulters ÷ 184,506 applicants.
- It comes from labels only, without any model. Stratification makes it about 8.1%.
- It is the same for every set-up.
- The validation partition is not used to set it.

| Category | Rule (*p* = the model's predicted probability of default, 32-bit) |
|---|---|
| Low | *p* < *m* |
| Moderate | *m* ≤ *p* < *t* |
| Elevated | *p* ≥ *t* |

**Provenance: where *m* and *t* come from. Neither is recalculated from predictions in T2b.**
- *m* is calculated **only from training labels**:
  - The labels are read from `repay_v2_features.parquet` with a partition filter of `train`, columns `SK_ID_CURR`,
    `partition` and `TARGET` only.
  - The notebook asserts that only `train` rows were read, that there are 184,506 of them, and that their IDs equal
    the `train` list in `repay_v2_split.json`.
  - No prediction, validation row or test row is used.
  - *m* is computed once in T2b and frozen in the categories file.
- *t* is **read unchanged from the completed outputs**:
  - D1's *t* comes from `repay_v2_D1_info.json` (T2).
  - D1_AgeRemoved's *t* comes from `repay_v2_D1_AgeRemoved_info.json` (the experiment).
  - The notebook does not re-derive *t*. It asserts that the saved float32 hex matches the saved value, and that the
    share flagged and recall at *t* equal the figures recorded with it.
- Each input file's SHA-256 is checked against the value on the laptop before use. The same SHA-256 is checked
  again at the end, to show that no existing output was modified.

**Checks the notebook asserts:**
1. *m* is calculated from training labels only, as above.
2. *m* < *t*. If not, the Moderate band is empty. The categories are then reported as two, and neither line is
   moved.
3. Every validation applicant falls into exactly one category. The Elevated share equals the share flagged in T2.

**Comparison figure: the reference distribution.**
- The model's validation predictions are saved in full as the **reference distribution**: all 61,502 values,
  sorted, in 32-bit precision. The file is `model/v2/categories/repay_v2_<set>_reference.npy`, about 0.25 MB.
- Its SHA-256 is recorded, together with *m* and *t*, in `model/v2/categories/repay_v2_<set>_categories.json`.
- The existing T2 info files are not modified.
- An applicant's percentile rank is the share of reference predictions **strictly below** *p*, found by binary search
  on the sorted array. It is exact, with no interpolation between saved percentiles.

**Ties.** Many applicants share the same float32 prediction.
- The rank counts only strictly lower predictions. Every applicant tied at a value gets the **same** rank, and that
  rank does not depend on row order or on how the sort places equal values.
- The binary search uses the leftmost insertion point (`searchsorted`, side `left`) on the sorted float32 array,
  which returns exactly the count of values below *p*.
- **Checks the notebook asserts:**
  - for **every** validation applicant, the rank equals a direct count of reference values below *p*;
  - the ranks are identical when the reference is rebuilt from a shuffled copy of the predictions;
  - all applicants tied at one value share one rank;
  - the reloaded `.npy` file is byte-identical to the array used.
- The notebook reports the number of distinct values and the largest tie group.

**Model-specific reference distributions.**
- D1 and D1_AgeRemoved each have their **own** reference distribution: their own validation predictions.
- A rank describes an applicant's position **within that model's reference population only**. Ranks from the two
  models are not interchangeable and are never compared as if they were on one scale.
- The app uses the reference that belongs to the model it is running.
- The notebook reports how often the same applicant's displayed figure differs between the two models, to show why.

**Comparison figure: the wording.** The app rounds the rank to the nearest tenth and shows it as "your predicted
risk is higher than about 7 in 10 applicants in the model's reference data".
- The meaning, stated in the plan and the report: *the applicant's predicted default probability is higher than
  about 70% of the predictions for the validation reference population.*
- It does **not** mean a 70% chance of default, a greater likelihood of default than 70% of real applicants, or a
  risk that is 70% higher.
- Below the 10th percentile and above the 90th, the wording is "lower than most" and "higher than most".

**Reported, not used to move either line** (validation, for each candidate):
- the category shares, overall and by age band, gender (unknown excluded) and income type;
- the observed default rate in each category, with 2,000-resample bootstrap intervals. These describe the Home
  Credit validation population only. They are never presented as the rate a Malaysian applicant in that category
  should expect, and the boundaries guarantee no rate;
- in each category, the share of repayers and the share of defaulters by age band (who receives a caution, and who
  is missed).

**Interpretation, stated now:**
1. *t* comes from a statistical rule (50% recall), not from the cost of a missed warning against an unnecessary
   one.
2. The categories describe Home Credit borrowers. They are not calibrated to Malaysian applicants.

## B. Section 6, interpretation point 2: replaced

> A 50% recall line flags about a quarter of applicants. In the app this is the share shown the **Elevated
> caution**, not a decline. How it combines with the approval model and DSR is set by the advisory design spec;
> it is reported here, not tuned.

## C. Section 10, closing D1: added

Two items are added to the list you accept in writing:

6. **The candidate.** D1, or D1_AgeRemoved (`model/v2/fairness/age_removed_experiment/`). Both are judged in your
   priority order for the advisory role:
   1. calibration within groups (overall and by age band, gender and income type);
   2. fairness gaps, reported and disclosed. Better calibration does not make a model fair. Unequal selection
      (caution) rates and error rates are reported for both candidates whichever is chosen;
   3. explainability;
   4. predictive performance.
   - If D1_AgeRemoved is chosen, feature dictionary revision 3.2 is needed first.
   - D1_AgeRemoved was devised after viewing validation results, so its validation figures carry selection
     optimism. This is stated in either case.
7. **The category results** from section 6B, for the chosen candidate, with the disclosure wording.

## D. Section 11, the single test run: added

- The test run also reports the section 6B tables.
- It applies the **frozen** *m*, *t* and validation reference distribution exactly as saved.
- Nothing is recomputed from test predictions:
  - no category boundary;
  - no percentile reference;
  - no threshold.
- The notebook asserts that the SHA-256 of each frozen value matches the closure record.
- **Scope, decided at closure:** either the closed model only, or both candidates with one named primary in advance.
- Nothing is changed because of the test results.

## E. Section 12, phases: a new row before T3

| Phase | Work | Partitions touched | Stop |
|---|---|---|---|
| T2b | Section 6B categories, reference distributions and tables for D1 and D1_AgeRemoved, from saved validation predictions. No refitting; no existing output modified. All files go in `model/v2/categories/`, built by notebook `repay_v2_categories.ipynb`. | train labels (for *m*), validation predictions | **Stop for your review**; D1 is not closed and the app is not changed |

## F. Section 14, not in this plan: updated

- **Fairness mitigation (per-group thresholds or per-group lines):** still not planned.
- **D1_AgeRemoved:** done as a separate experiment. Adoption is decided at closure (item C6).
- **App changes:** not in this plan. The advisory role ships with **v2 integration only**; v1 is not modified.
