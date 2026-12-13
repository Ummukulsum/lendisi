"""Repayment model v2: shared preprocessing (model/v2/repay_features.py).

Synthetic data only, so these run without the Home Credit files.
Run from the project root:  python -m unittest tests.test_repay_features -v
"""
import unittest

import numpy as np
import pandas as pd

from model.v2 import repay_features as rf


def _app(rows):
    """Minimal application_train-like frame from a list of dicts (defaults fill the rest)."""
    base = dict(TARGET=0, DAYS_BIRTH=-12000, DAYS_EMPLOYED=-1500, NAME_INCOME_TYPE="Working",
                NAME_EDUCATION_TYPE="Higher education", CNT_CHILDREN=1, NAME_CONTRACT_TYPE="Cash loans",
                AMT_INCOME_TOTAL=100_000.0, AMT_CREDIT=400_000.0, AMT_ANNUITY=20_000.0, CODE_GENDER="F",
                EXT_SOURCE_1=0.5, EXT_SOURCE_2=0.5, EXT_SOURCE_3=np.nan)
    return pd.DataFrame([{**base, "SK_ID_CURR": 1000 + k, **r} for k, r in enumerate(rows)])


def _hist(ids, over=None):
    over = over or {}
    base = dict(bureau_state="no_bureau_record", inst_state="no_instalment_record",
                b_usable_months=np.nan, b_usable_account_months=np.nan, b_delinquent_months=np.nan,
                b_delinquent_accounts=np.nan, b_delinquent_account_months=np.nan, b_worst_status=np.nan,
                i_observed=np.nan, i_late=np.nan, i_late_rate=np.nan, i_max_days_late=np.nan,
                i_unpaid_overdue=np.nan)
    rows = [{"SK_ID_CURR": i, **base, **over.get(i, {})} for i in ids]
    return pd.DataFrame(rows)


EMPTY_INST = pd.DataFrame({"SK_ID_CURR": pd.Series(dtype=int), "status": pd.Series(dtype=str),
                           "days_late": pd.Series(dtype=float), "observed": pd.Series(dtype=bool),
                           "in_window": pd.Series(dtype=bool)})


class ApplicationFeatures(unittest.TestCase):
    def test_sentinel_and_no_tenure_groups_are_nan(self):
        app = _app([dict(NAME_INCOME_TYPE="Pensioner", DAYS_EMPLOYED=365243),
                    dict(NAME_INCOME_TYPE="Unemployed", DAYS_EMPLOYED=365243),
                    dict(NAME_INCOME_TYPE="Pensioner", DAYS_EMPLOYED=-3650),      # pensioner with a recorded tenure
                    dict(NAME_INCOME_TYPE="Student", DAYS_EMPLOYED=-400),
                    dict(NAME_INCOME_TYPE="Working", DAYS_EMPLOYED=-730.5)])
        f = rf.application_features(app)
        self.assertTrue(f["YEARS_EMPLOYED"].iloc[:4].isna().all())
        self.assertAlmostEqual(f["YEARS_EMPLOYED"].iloc[4], 2.0)

    def test_groupings(self):
        app = _app([dict(NAME_INCOME_TYPE="Businessman"), dict(NAME_INCOME_TYPE="Maternity leave"),
                    dict(NAME_EDUCATION_TYPE="Academic degree")])
        f = rf.application_features(app)
        self.assertEqual(f["employment_status"].tolist(),
                         ["Commercial associate / self-employed", "Not working", "Working"])
        self.assertEqual(f["education"].iloc[2], "Higher education")
        emp_cols = [c for c in rf.D1 if c.startswith("emp_")]
        edu_cols = [c for c in rf.D1 if c.startswith("edu_")]
        self.assertTrue((f[emp_cols].sum(axis=1) == 1).all())
        self.assertTrue((f[edu_cols].sum(axis=1) == 1).all())

    def test_unknown_category_stops(self):
        with self.assertRaises(ValueError):
            rf.application_features(_app([dict(NAME_INCOME_TYPE="Gig worker")]))

    def test_ratios_this_loan_only_and_missing_annuity(self):
        f = rf.application_features(_app([{}, dict(AMT_ANNUITY=np.nan)]))
        self.assertAlmostEqual(f["ANNUITY_INCOME_RATIO"].iloc[0], 0.2)
        self.assertAlmostEqual(f["LOAN_INCOME_RATIO"].iloc[0], 4.0)
        self.assertAlmostEqual(f["ANNUITY_CREDIT_RATIO"].iloc[0], 0.05)
        self.assertTrue(np.isnan(f["ANNUITY_INCOME_RATIO"].iloc[1]))
        self.assertTrue(np.isnan(f["ANNUITY_CREDIT_RATIO"].iloc[1]))


class HistoryFeatures(unittest.TestCase):
    def test_no_history_stays_nan_and_avg_days_late(self):
        ids = [1, 2, 3]
        hist = _hist(ids, {
            2: dict(inst_state="late", i_observed=3.0, i_late=2.0, i_late_rate=2 / 3, i_max_days_late=40.0,
                    i_unpaid_overdue=1.0),
            3: dict(bureau_state="delinquent", b_usable_months=10.0, b_delinquent_months=3.0,
                    b_usable_account_months=10.0, b_delinquent_accounts=1.0, b_delinquent_account_months=3.0,
                    b_worst_status=2.0)})
        inst = pd.DataFrame({"SK_ID_CURR": [2, 2, 2, 2],
                             "status": ["on_time", "late_settled", "unpaid_overdue", "late_settled"],
                             "days_late": [-5.0, 10.0, 40.0, 4.0], "observed": [True] * 4,
                             "in_window": [True, True, True, False]})
        h = rf.history_features(hist, rf.avg_days_late(inst))
        self.assertTrue(h.loc[1, ["i_late", "i_avg_days_late", "b_delinquent_months"]].isna().all())
        self.assertAlmostEqual(h.loc[2, "i_avg_days_late"], 5.0)        # (0 + 10) / 2; unpaid and out-of-window excluded
        self.assertEqual(h.loc[1, "proxy_history"], "never_borrowed")
        self.assertEqual(h.loc[3, "proxy_history"], "late_3plus")
        self.assertEqual(h.loc[1, "i_late_band"], "no usable history")
        self.assertEqual(h.loc[2, "i_late_band"], "1-2")


class SetsAndSplit(unittest.TestCase):
    def test_research_sets_are_d1_plus_one_block(self):
        d1 = set(rf.FEATURE_SETS["D1"])
        for name in ("R0", "R1", "R2", "R3", "R4"):
            self.assertTrue(d1 < set(rf.FEATURE_SETS[name]), name)
        self.assertEqual(rf.DEPLOYABLE, ("D1",))
        banned = ("EXT_", "b_", "i_", "bstate_", "istate_", "proxy_", "gender", "CODE_GENDER", "TARGET")
        self.assertFalse([c for c in rf.D1 if c.startswith(banned)])

    def test_no_monotone_constraint_on_ratios(self):
        for c in rf.RATIOS + ["AGE_YEARS", "YEARS_EMPLOYED"]:
            self.assertEqual(rf.MONOTONE[c], 0, c)

    def test_split_must_cover_every_applicant_once(self):
        ids = pd.Index([1, 2, 3])
        ok = {"train": [1], "validation": [2], "test": [3]}
        self.assertEqual(rf.partition_of(ids, ok).tolist(), ["train", "validation", "test"])
        with self.assertRaises(ValueError):
            rf.partition_of(ids, {"train": [1], "validation": [2], "test": []})
        with self.assertRaises(ValueError):
            rf.partition_of(ids, {"train": [1, 2], "validation": [2], "test": [3]})

    def test_folds_are_deterministic_and_stratified(self):
        ids = pd.Index(range(1000))
        y = pd.Series(([1] * 100 + [0] * 900), index=ids)
        a = rf.assign_folds(ids, y)
        b = rf.assign_folds(pd.Index(list(reversed(ids))), y)
        self.assertTrue(a.equals(b))
        self.assertEqual(sorted(a.unique()), [0, 1, 2, 3, 4])
        self.assertTrue((y.groupby(a).mean() == 0.1).all())

    def test_gender_xna_kept_but_missing(self):
        app = _app([dict(CODE_GENDER="XNA", TARGET=1)] + [dict(TARGET=k % 2) for k in range(9)])
        hist = _hist(app["SK_ID_CURR"].tolist())
        split = {"train": app["SK_ID_CURR"].tolist(), "validation": [], "test": []}
        feats, groups, _ = rf.build(app, hist, EMPTY_INST, split)
        self.assertEqual(len(feats), 10)
        self.assertTrue(pd.isna(groups["gender"].iloc[0]))


class Live(unittest.TestCase):
    FORM = dict(age=30, employment_type="Working", years_employed=4, dependants=1,
                education="Academic degree", loan_type="personal", loan_amount=20_000,
                monthly_instalment=500, income=4_000)

    def test_prepare_matches_training_definitions(self):
        row, capped = rf.prepare(self.FORM)
        self.assertEqual(list(row.columns), rf.D1)
        self.assertAlmostEqual(row.at[0, "ANNUITY_INCOME_RATIO"], 0.125)
        self.assertAlmostEqual(row.at[0, "LOAN_INCOME_RATIO"], 5.0)
        self.assertEqual(row.at[0, "edu_Higher education"], 1)
        self.assertEqual(capped, [])

    def test_pensioner_tenure_is_nan_and_card_flag(self):
        row, _ = rf.prepare({**self.FORM, "employment_type": "Pensioner", "loan_type": rf.CARD_LOAN_TYPE})
        self.assertTrue(np.isnan(row.at[0, "YEARS_EMPLOYED"]))
        self.assertEqual(row.at[0, "IS_REVOLVING"], 1)

    def test_out_of_range_is_capped_and_reported(self):
        row, capped = rf.prepare(self.FORM, {"ANNUITY_CREDIT_RATIO": [0.0265, 0.1187]})
        self.assertEqual(capped, ["ANNUITY_CREDIT_RATIO"])          # 500 / 20,000 = 0.025 < 0.0265
        self.assertAlmostEqual(row.at[0, "ANNUITY_CREDIT_RATIO"], 0.0265)

    def test_unknown_form_value_stops(self):
        with self.assertRaises(ValueError):
            rf.prepare({**self.FORM, "employment_type": "Freelancer"})


class Clipper(unittest.TestCase):
    def test_limits_learned_on_fit_rows_and_nan_kept(self):
        X = pd.DataFrame({"ANNUITY_INCOME_RATIO": np.r_[np.arange(100.0), np.nan], "AGE_YEARS": np.arange(101.0)})
        c = rf.QuantileClipper().fit(X)
        out = c.transform(pd.DataFrame({"ANNUITY_INCOME_RATIO": [-5.0, 500.0, np.nan], "AGE_YEARS": [1e6, 0, 0]}))
        lo, hi = c.limits()["ANNUITY_INCOME_RATIO"]
        self.assertEqual(out["ANNUITY_INCOME_RATIO"].iloc[0], lo)
        self.assertEqual(out["ANNUITY_INCOME_RATIO"].iloc[1], hi)
        self.assertTrue(np.isnan(out["ANNUITY_INCOME_RATIO"].iloc[2]))
        self.assertEqual(out["AGE_YEARS"].iloc[0], 1e6)                  # not a clip column


if __name__ == "__main__":
    unittest.main()
