"""Repayment v2 training helpers (model/v2/repay_train_utils.py) checked against scikit-learn and fairlearn.

Synthetic data only; no model is trained. Run from the project root:
    python -m unittest tests.test_repay_train_utils -v
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model", "v2"))
import repay_train_utils as tu  # noqa: E402

RNG = np.random.default_rng(7)
N = 5000
Y = (RNG.random(N) < 0.08).astype(int)
# Scores with signal and deliberate ties (rounded, float32 like XGBoost)
P = np.round(np.clip(0.08 + 0.1 * Y + RNG.normal(0, 0.06, N), 0.001, 0.999), 3).astype(np.float32)


class RankingMetrics(unittest.TestCase):
    def test_auc_and_ap_match_sklearn(self):
        s = tu.Scores(P, Y)
        self.assertAlmostEqual(s.roc_auc(), roc_auc_score(Y, P), places=12)
        self.assertAlmostEqual(s.pr_auc(), average_precision_score(Y, P), places=12)

    def test_weighted_versions_match_sklearn_sample_weight(self):
        s = tu.Scores(P, Y)
        w = np.bincount(RNG.integers(0, N, N), minlength=N).astype(float)      # a bootstrap resample
        self.assertAlmostEqual(s.roc_auc(w), roc_auc_score(Y, P, sample_weight=w), places=10)
        self.assertAlmostEqual(s.pr_auc(w), average_precision_score(Y, P, sample_weight=w), places=10)
        mask = (RNG.random(N) < 0.3).astype(float)                              # a subgroup
        self.assertAlmostEqual(s.roc_auc(mask), roc_auc_score(Y[mask == 1], P[mask == 1]), places=10)


class Threshold(unittest.TestCase):
    def test_highest_distinct_threshold_reaching_target(self):
        s = tu.Scores(P, Y)
        t, t_plus, r_t, r_plus = s.recall_threshold(0.5)
        D = Y.sum()
        recall = lambda v: (P[Y == 1] >= v).sum() / D
        self.assertGreaterEqual(recall(t), 0.5)
        self.assertLess(recall(t_plus), 0.5)
        self.assertAlmostEqual(r_t, recall(t))
        self.assertAlmostEqual(r_plus, recall(t_plus))
        distinct = np.unique(P)
        self.assertEqual(t, max(v for v in distinct if recall(v) >= 0.5))            # brute force over all values
        k = int(np.ceil(0.5 * D))
        self.assertEqual(t, np.sort(P[Y == 1])[::-1][k - 1])                         # the k-th highest defaulter

    def test_max_f1_matches_brute_force(self):
        s = tu.Scores(P, Y)
        f1 = {v: tu.threshold_metrics(tu.counts_at(P, Y, v))["f1"] for v in np.unique(P)}
        self.assertEqual(s.max_f1_threshold(), max(f1, key=f1.get))


class Fairness(unittest.TestCase):
    def test_dir_eod_match_fairlearn(self):
        from fairlearn.metrics import demographic_parity_ratio, equalized_odds_difference
        groups = RNG.choice(["a", "b", "c"], N, p=[0.5, 0.3, 0.2])
        codes = pd.Categorical(groups).codes
        flag = P >= np.quantile(P, 0.8)
        d, e = tu.dir_eod(flag, Y, codes, 3)
        self.assertAlmostEqual(d, demographic_parity_ratio(Y, (~flag).astype(int), sensitive_features=groups), 12)
        self.assertAlmostEqual(e, equalized_odds_difference(Y, flag.astype(int), sensitive_features=groups), 12)


class Calibration(unittest.TestCase):
    def test_slope_and_intercept_recover_known_miscalibration(self):
        x = RNG.normal(-2.5, 1.0, 200_000)
        y = (RNG.random(len(x)) < 1 / (1 + np.exp(-(0.3 + 0.7 * x)))).astype(int)
        p = 1 / (1 + np.exp(-x))
        a, b = tu.calibration_slope(p, y)
        self.assertAlmostEqual(a, 0.3, delta=0.05)
        self.assertAlmostEqual(b, 0.7, delta=0.03)

    def test_well_calibrated_scores(self):
        x = RNG.normal(-2.5, 1.0, 200_000)
        p = 1 / (1 + np.exp(-x))
        y = (RNG.random(len(x)) < p).astype(int)
        rep, rel = tu.calibration_report(p, y)
        self.assertAlmostEqual(rep["slope"], 1.0, delta=0.03)
        self.assertAlmostEqual(rep["intercept"], 0.0, delta=0.03)
        self.assertEqual(len(rel), 10)

    def test_recalibration_rule_needs_both_views(self):
        bad = {"slope": 0.7, "intercept": 0.0}
        ok = {"slope": 0.95, "intercept": 0.05}
        self.assertFalse(tu.recalibration_rule(bad, ok)["rule_met"])
        self.assertTrue(tu.recalibration_rule(bad, {"slope": 0.75, "intercept": 0.0})["rule_met"])


class Splits(unittest.TestCase):
    def test_inner_split_is_by_applicant_and_disjoint(self):
        ids = np.arange(1000, 3000)
        y = (RNG.random(len(ids)) < 0.1).astype(int)
        a, b = tu.inner_split(ids, y, 0.1, 42)
        self.assertFalse(set(a) & set(b))
        self.assertEqual(len(a) + len(b), len(ids))
        with self.assertRaises(ValueError):
            tu.inner_split(np.r_[ids, ids[:1]], np.r_[y, y[:1]], 0.1, 42)


if __name__ == "__main__":
    unittest.main()
