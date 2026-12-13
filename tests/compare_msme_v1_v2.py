"""Business model v1 vs v2 on identical cases: an application-level consistency and regression
check, NOT a performance evaluation.

1. The same 60 synthetic businesses go through the full app assessment (assess()) with each
   version: decision, failure risk, top reason and paths to approval.
2. The same 2,084 rows of the v2 test split are scored by both models: agreement of the
   decisions and of the risk ranking. v1 was trained on a different split, so some of these
   rows were in v1's training data; no accuracy is reported for that reason.

Run from the project root:  python -m tests.compare_msme_v1_v2
Writes model/v2/msme_v1_v2_comparison.csv and prints a summary.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from model import predict_msme as pm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "model", "v2", "msme_v1_v2_comparison.csv")


def synthetic_businesses(n=60, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        ta = float(rng.uniform(2e5, 5e6))
        ca = ta * rng.uniform(0.15, 0.85)
        tl = ta * rng.uniform(0.2, 1.1)
        rev = ta * rng.uniform(0.4, 2.5)
        op = rev * rng.uniform(-0.08, 0.18)
        rows.append(dict(case=i + 1, revenue=round(rev), operating_profit=round(op),
                         net_profit=round(op * rng.uniform(0.5, 0.9) if op > 0 else op * rng.uniform(1.0, 1.4)),
                         total_assets=round(ta), total_liabilities=round(tl), current_assets=round(ca),
                         current_liabilities=round(tl * rng.uniform(0.3, 0.9)),
                         inventory=round(ca * (0 if rng.random() < 0.1 else rng.uniform(0.05, 0.6))),
                         loan_amount=round(ta * rng.uniform(0.05, 0.3), -3), term_years=int(rng.choice([3, 5, 7])),
                         existing_monthly=round(ta * rng.uniform(0, 0.004), -2)))
    return rows


def top_reason(res):
    return res["shap"][0]["label"] if res["shap"] else ""


def main():
    rows = []
    for f in synthetic_businesses():
        r = {"case": f["case"]}
        for v in ("v1", "v2"):
            res = pm.assess(f, v)
            r.update({f"{v}_risk_pct": round(res["risk_pct"], 3), f"{v}_limit_pct": res["limit_pct"],
                      f"{v}_health_ok": res["health_ok"], f"{v}_dscr_ok": res["dscr_ok"],
                      f"{v}_eligible": res["approved"], f"{v}_top_reason": top_reason(res),
                      f"{v}_options": len(res["options"])})
        rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(OUT, index=False)

    n = len(d)
    same = (d["v1_eligible"] == d["v2_eligible"]).sum()
    print(f"1. Full assessment, {n} synthetic businesses")
    print(f"   same outcome (Eligible / Not eligible): {same} of {n}")
    print(f"   failure-risk check passes: v1 {d['v1_health_ok'].sum()}, v2 {d['v2_health_ok'].sum()}; "
          f"same result {(d['v1_health_ok'] == d['v2_health_ok']).sum()} of {n}")
    print(f"   repayment-cover check identical: {(d['v1_dscr_ok'] == d['v2_dscr_ok']).all()} (rule, model-independent)")
    print(f"   risk: Spearman {spearmanr(d['v1_risk_pct'], d['v2_risk_pct']).statistic:.3f}, "
          f"median |difference| {np.median(np.abs(d['v1_risk_pct'] - d['v2_risk_pct'])):.2f} points")
    diff = d[d["v1_health_ok"] != d["v2_health_ok"]]
    if len(diff):
        print("   cases where the failure-risk check differs (risk v1 / v2, limits 7.5 / 7.75):")
        for r in diff.itertuples():
            print(f"     case {r.case}: {r.v1_risk_pct:.2f}% / {r.v2_risk_pct:.2f}%")
    print("   v2 top reasons:", d["v2_top_reason"].value_counts().to_dict())

    _, info2 = pm.load_bundle("v2")
    m1, info1 = pm.load_bundle("v1")
    m2, _ = pm.load_bundle("v2")
    t = pd.read_csv(pm.TEST_SAMPLE["v2"])
    p1 = m1.predict_proba(t[info1["features"]])[:, 1]
    p2 = m2.predict_proba(t[info2["features"]])[:, 1]
    f1, f2 = p1 >= info1["threshold"], p2 >= info2["threshold"]
    print(f"\n2. v2 test-split rows ({len(t):,}), scored by both models (agreement only)")
    print(f"   flagged: v1 {f1.mean():.1%}, v2 {f2.mean():.1%}; same decision {np.mean(f1 == f2):.1%}")
    print(f"   risk ranking: Spearman {spearmanr(p1, p2).statistic:.3f}")
    print(f"\nWritten: {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
