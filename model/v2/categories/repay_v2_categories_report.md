# Repayment v2 · T2b: advisory risk categories (validation)

Date: 11 Dec 2026. Run `d001319f1b4848d2`, notebook `repay_v2_categories.ipynb`. **45 checks passed.**
- No model was trained.
- The test partition was not loaded.
- No existing output was modified (input fingerprints were checked before and after).
- Everything was written to `model/v2/categories/` only.
- D1 is **not closed** and the app is unchanged.
- D1_AgeRemoved remains **experimental**.

The rules come from section 6B of the revision 4 note. Low, Moderate and Elevated are **research-defined relative
categories describing Home Credit borrowers**. They are not financial risk standards and are not calibrated to
Malaysian applicants.

## 1. Boundaries and provenance

| | D1 | D1_AgeRemoved |
|---|---|---|
| *m*: training default rate | 14,895 / 184,506 = **8.073%** (`4a55a53d`) | the same |
| *t*: saved threshold | **9.871%** (`6928ca3d`), from the T2 info file | **9.808%** (`b9dbc83d`), from the experiment info file |
| Moderate band width | 1.80 percentage points | 1.73 percentage points |

**Provenance checks**
- *m* was computed from training labels only. The check confirmed that only `train` rows were read, 184,506 of them,
  with IDs equal to the split file.
- *t* was read unchanged. Its float32 hex matches the saved value, and its Elevated share and recall equal the
  saved T2 figures exactly.

## 2. The categories separate observed risk clearly

Table C2; figure G2.

| | Applicants | Share of all defaulters | Observed default rate (95% CI) | Observed ÷ predicted |
|---|---|---|---|---|
| **D1** Low | 63.8% | 37.8% | 4.8% (4.6–5.0) | 0.96 |
| **D1** Moderate | 10.4% | 12.2% | 9.5% (8.8–10.2) | 1.06 |
| **D1** Elevated | 25.9% | 50.0% | 15.6% (15.1–16.1) | 1.02 |
| **AR** Low | 63.6% | 38.2% | 4.8% (4.6–5.1) | 0.95 |
| **AR** Moderate | 10.5% | 11.8% | 9.1% (8.5–9.8) | 1.02 |
| **AR** Elevated | 25.9% | 50.0% | 15.6% (15.0–16.1) | 1.03 |

**Reading.**
- The observed default rate rises from about 5% (Low) to 9–10% (Moderate) to about 16% (Elevated), and the
  intervals do not overlap.
- The Moderate band is narrow on the probability scale, but it still holds about 10% of applicants.
- The categories describe the Home Credit validation population only. They guarantee no rate for any applicant.

## 3. What a category means for each group

Table C3; figure G1. The observed default rate is shown within each category.

| Age band | D1 Low | D1 Elevated | AR Low | AR Elevated |
|---|---|---|---|---|
| <25 | 4.8% (3.1–6.6) | 15.2% | **6.7%** (5.1–8.4) | 15.5% |
| 25–34 | 5.6% | 16.4% | 5.8% | **17.1%** |
| 35–44 | 4.7% | 15.8% | 4.7% | 15.8% |
| 45–54 | 4.7% | 14.0% | 4.7% | **13.3%** |
| 55+ | 4.6% | 14.3% | 4.4% | **13.3%** |

**Age.**
- **D1:** each category carries a similar observed risk in every age band.
- **D1_AgeRemoved:** a category means more risk for younger applicants than for older ones. A "Low" under-25 has a
  6.7% default rate against 4.4% at 55+, and "Elevated" is 17.1% at 25–34 against 13.3% at 45 and over.
- This is the within-age calibration loss found in the experiment, now seen at the category level.

**Gender.** In both models, men default more often than women **in every category**:
- Low: 5.7% for men against 4.4–4.5% for women;
- Elevated: 17.2–17.5% for men against 14.2–14.4% for women.

The known gender miscalibration therefore carries into the categories, so the same label means more risk for a man.
Disclose this.

**Income type.** Within-category rates are similar across groups, with wide intervals for the small groups.

## 4. Who receives a caution, and who is reassured

Tables C3 and C4.

| | D1 | D1_AgeRemoved |
|---|---|---|
| Under-25s shown Elevated | 61% | 47% |
| Under-25 **repayers** shown Elevated | 58.6% | 44.9% |
| 55+ shown Elevated | 5.4% | 7.9% |
| 55+ **defaulters** shown **Low** | 78.3% | 73.1% |
| Men / women shown Elevated | 32.7% / 22.3% | 32.8% / 22.3% |
| Pensioners / Working shown Elevated | 5.7% / 35.6% | 5.5% / 36.2% |

The age disparity in who is cautioned remains large under both models. Most older defaulters receive the most
reassuring category.

## 5. Percentile comparison: ties and model-specific references

Tables C5–C7.

**Ties are handled exactly.**
- For every validation applicant, the rank (share of reference values strictly below *p*) equals a direct count.
- The ranks are identical when the reference is rebuilt from a shuffled copy.
- Every tie group shares a single rank.
- Ties are more common for D1_AgeRemoved:

  | | Distinct values | Applicants in ties | Largest tie group |
  |---|---|---|---|
  | D1 | 59,461 | 3,410 | 24 |
  | D1_AgeRemoved | 53,274 | 12,183 | 78 |

**References are not interchangeable.**
- For 44.7% of applicants, the displayed figure differs between the two models; for 6.5% it differs by two or more
  tenths.
- 11.6% of applicants fall in a different category under the two models (C7).

**A wording problem, for the design (not changed here).** Low covers ranks 0 to 64%. A Low applicant can therefore
read "Low risk" alongside "higher than about 6 in 10 applicants". Moderate covers ranks 64–74%, and Elevated starts
at 74%. These two messages may look contradictory to an applicant. Possible responses:
- show the comparison only for Moderate and Elevated;
- word it differently within Low;
- keep it, with explanatory text.

This is a design-spec decision. It is not a reason to move *m*.

## 6. For your review (no decision taken)

1. **The categories communicate real differences.** Observed risk rises from about 5% to 9–10% to 16%, for both
   models.
2. **D1 keeps each category's meaning consistent across age bands; D1_AgeRemoved does not.** This is your
   first-priority criterion.
3. **Age disparity in who is cautioned persists in both models.** It is smaller under D1_AgeRemoved, as before.
4. **Gender miscalibration** makes the same label mean more risk for men in both models. It needs disclosure, or a
   decision.
5. **The percentile wording for Low** needs a design decision before integration.

**Files:** `repay_v2_categories.ipynb`; `repay_v2_{D1,D1_AgeRemoved}_reference.npy` and `_categories.json` (the
frozen *m*, *t*, rank rule and reference SHA-256); `tables/C1–C7`; `figures/G1–G2`; `categories_summary.json`.
