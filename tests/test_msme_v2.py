"""Business (MSME) model: v1/v2 switch, shared preprocessing, explanations and recourse.

Run from the project root:  python -m unittest tests.test_msme_v2 -v
"""
import json
import os
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from model import predict_msme as pm
from model.train_msme_model import ratios_from_accounts as v1_ratios
from model.v2.msme_features import FEATURES_12, EXPLANATION_GROUPS, prepare

# Three businesses: healthy, fragile, and loss-making with no inventory
CASES = {
    "healthy": dict(revenue=2_000_000, operating_profit=260_000, net_profit=180_000, total_assets=1_500_000,
                    total_liabilities=600_000, current_assets=800_000, current_liabilities=300_000,
                    inventory=200_000, loan_amount=300_000, term_years=5, existing_monthly=2_000),
    "fragile": dict(revenue=1_200_000, operating_profit=20_000, net_profit=-15_000, total_assets=900_000,
                    total_liabilities=820_000, current_assets=380_000, current_liabilities=420_000,
                    inventory=180_000, loan_amount=150_000, term_years=5, existing_monthly=4_000),
    "loss_no_stock": dict(revenue=500_000, operating_profit=-40_000, net_profit=-60_000, total_assets=400_000,
                          total_liabilities=390_000, current_assets=120_000, current_liabilities=250_000,
                          inventory=0, loan_amount=80_000, term_years=3, existing_monthly=1_500),
}
ACC = pm.ACCOUNT_KEYS


class VersionSwitch(unittest.TestCase):
    # 13 Dec 2026: the app switched to the v2 models by default (model/model_version.py).
    # LENDISI_MSME_MODEL still overrides the business model when it is set.
    def test_default_follows_the_app_switch(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(pm.model_version(), "v2")
        with mock.patch.dict(os.environ, {"LENDISI_MODEL_VERSION": "v1"}, clear=True):
            self.assertEqual(pm.model_version(), "v1")

    def test_v2_and_unknown_values(self):
        with mock.patch.dict(os.environ, {"LENDISI_MSME_MODEL": " V2 "}, clear=True):
            self.assertEqual(pm.model_version(), "v2")
        with mock.patch.dict(os.environ, {"LENDISI_MSME_MODEL": "v1", "LENDISI_MODEL_VERSION": "v2"}, clear=True):
            self.assertEqual(pm.model_version(), "v1")
        # an unknown value is ignored, so the app-wide setting (default v2) applies
        with mock.patch.dict(os.environ, {"LENDISI_MSME_MODEL": "v3"}, clear=True):
            self.assertEqual(pm.model_version(), "v2")

    def test_assess_follows_the_switch(self):
        with mock.patch.dict(os.environ, {"LENDISI_MSME_MODEL": "v2"}):
            self.assertEqual(pm.assess(CASES["healthy"])["model_version"], "v2")
        with mock.patch.dict(os.environ, {"LENDISI_MSME_MODEL": "v1"}):
            self.assertEqual(pm.assess(CASES["healthy"])["model_version"], "v1")


class LockedConfiguration(unittest.TestCase):
    def test_v2_locked_settings(self):
        _, info = pm.load_bundle("v2")
        self.assertEqual(info["features"], FEATURES_12)
        self.assertEqual(info["threshold"], 0.0775)
        self.assertEqual(info["clip_limits"], {})
        self.assertEqual(info["scale_pos_weight"], 1.0)
        self.assertIsNone(info["recalibration"])
        self.assertEqual(sorted(info["unconstrained"]), ["INV_DAYS", "SALES_TA"])
        self.assertEqual(info["fairness"]["result"], "evaluated; equalised odds unresolved")

    def test_v2_reproduces_saved_test_probabilities(self):
        model, info = pm.load_bundle("v2")
        d = pd.read_csv(pm.TEST_SAMPLE["v2"])
        p = model.predict_proba(d[info["features"]])[:, 1]
        self.assertLess(float(np.abs(p - d["p_bankrupt_candidate"]).max()), 1e-6)

    def test_v1_files_untouched_by_switch(self):
        _, info = pm.load_bundle("v1")
        self.assertEqual(info["version"], "v1")
        self.assertAlmostEqual(info["threshold"], 0.075)


class SharedPreprocessing(unittest.TestCase):
    def test_prepare_matches_v1_ratios(self):
        rng = np.random.default_rng(0)
        _, info = pm.load_bundle("v2")
        for _ in range(200):
            ta = rng.uniform(1e5, 5e6)
            ca = ta * rng.uniform(0.05, 0.9)
            tl = ta * rng.uniform(0.1, 1.2)
            acc = dict(revenue=ta * rng.uniform(0.2, 3), operating_profit=ta * rng.uniform(-0.2, 0.3),
                       net_profit=ta * rng.uniform(-0.25, 0.25), total_assets=ta, total_liabilities=tl,
                       current_assets=ca, current_liabilities=tl * rng.uniform(0.1, 1),
                       inventory=ca * rng.choice([0, rng.uniform(0, 0.8)]))
            a = prepare(acc, info).iloc[0]
            b = pd.Series(v1_ratios(*(acc[k] for k in ACC)))[info["features"]]
            np.testing.assert_allclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-12, atol=1e-12)

    def test_app_uses_prepare_for_v2(self):
        _, info = pm.load_bundle("v2")
        acc = {k: float(CASES["fragile"][k]) for k in ACC}
        with mock.patch("model.v2.msme_features.prepare", wraps=prepare) as spy:
            pm._ratio_frame(acc, info)
        spy.assert_called_once()


class Explanations(unittest.TestCase):
    def test_shap_adds_up_to_the_risk(self):
        # TreeSHAP runs in float32, so totals agree to about 1e-5 percentage points
        for version in ("v1", "v2"):
            for name, f in CASES.items():
                r = pm.assess(f, version)
                total = r["shap_base"] + sum(x["points"] for x in r["shap"])
                self.assertAlmostEqual(total, r["risk_pct"], places=4, msg=f"{version} {name}")
                total_ratios = r["shap_base"] + sum(x["points"] for x in r["shap_ratios"])
                self.assertAlmostEqual(total_ratios, r["risk_pct"], places=4, msg=f"{version} {name}")

    def test_groups_are_sums_of_their_ratios(self):
        for name, f in CASES.items():
            r = pm.assess(f, "v2")
            seen = []
            for g in r["shap"]:
                self.assertAlmostEqual(g["points"], sum(m["points"] for m in g["members"]), places=9)
                seen += [m["feature"] for m in g["members"]]
                if g["group"]:
                    self.assertIn(g["feature"], EXPLANATION_GROUPS)
                    signs = {np.sign(m["points"]) for m in g["members"] if abs(m["points"]) > 0.05}
                    self.assertEqual(g["mixed"], signs == {1.0, -1.0}, msg=f"{name} {g['feature']}")
            self.assertEqual(sorted(seen), sorted(FEATURES_12), msg=name)
            self.assertEqual(sorted(x["feature"] for x in r["shap"] if not x["group"]), ["INV_DAYS", "SALES_TA"])

    def test_v1_explanations_stay_per_ratio(self):
        r = pm.assess(CASES["fragile"], "v1")
        self.assertEqual(len(r["shap"]), 12)
        self.assertNotIn("group", r["shap"][0])


class DecisionsAndRecourse(unittest.TestCase):
    def test_decision_follows_the_line(self):
        for version in ("v1", "v2"):
            for f in CASES.values():
                r = pm.assess(f, version)
                self.assertEqual(r["health_ok"], r["p_bankrupt"] < r["threshold"])
                self.assertEqual(r["approved"], r["health_ok"] and r["dscr_ok"])
        self.assertAlmostEqual(pm.assess(CASES["healthy"], "v2")["limit_pct"], 7.75)

    def test_health_options_clear_the_line(self):
        """Every failure-risk option, re-applied to the accounts, really brings v2 under its line."""
        checked = 0
        for name, f in CASES.items():
            r = pm.assess(f, "v2")
            acc = {k: float(f[k]) for k in ACC}
            for o in r["options"]:
                ch = o["changes"][0]
                d = float(ch["to"]) - float(ch["from"])
                a = dict(acc)
                if "Pay down short-term debt" in o["badge"]:
                    for k in ("current_liabilities", "total_liabilities", "current_assets", "total_assets"):
                        a[k] += d
                elif "owner's capital" in o["badge"]:
                    a["current_assets"] += d; a["total_assets"] += d
                elif "Improve yearly profit" in o["badge"]:
                    a["operating_profit"] += d; a["net_profit"] += d
                else:
                    continue
                self.assertLess(pm._p_bankrupt(a, "v2"), r["threshold"], msg=f"{name}: {o['badge']}")
                checked += 1
        self.assertGreater(checked, 0, "no failure-risk option was produced for the failing cases")

    def test_decision_context_for_the_advisor(self):
        from agents.decision_context import build_msme_decision, decision_numbers
        f = CASES["fragile"]
        d = build_msme_decision(f, pm.assess(f, "v2"))
        self.assertEqual(d["model_version"], "v2")
        self.assertEqual(d["limit_pct"], 7.75)
        self.assertIn(7.75, decision_numbers(d))


if __name__ == "__main__":
    unittest.main()
