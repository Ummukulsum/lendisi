# ============================================================
# tests/car_model_checks.py — how the repayment model behaves on car loans
#
# Reproduces the findings behind the car financing design, so they can be
# re-run and quoted in the report:
#   1. Training range of every numeric model input (from model/X_test.csv,
#      the 30,000-row held-out sample of the Home Credit data)
#   2. DSR sweep          -> risk goes flat above the training range
#   3. Tenure sweep       -> instalment ÷ loan falls below the training
#                            minimum, and risk drops for long tenures
#   4. Enquiries sweep    -> more enquiries LOWER the risk (backwards)
#   5. Late payments      -> behaves sensibly
#   6. P(default) distribution -> where the "Borderline" band comes from
#
#   python -m tests.car_model_checks
#   Output: printed, and saved to tests/results/car_model_checks.txt
# ============================================================

import io
import os
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from model import predict as P                      # noqa: E402
from model.car_policy import monthly_instalment      # noqa: E402

REFERENCE = dict(   # one fixed applicant; only the swept input changes
    income=6000, monthly_debt=800, age=30, years_employed=4, dependants=1,
    employment_type="Working", education="Higher education", late_payments="some",
    loan_amount=90000, loan_term_years=3,
)
RATE_EIR = 3.0      # % a year, reducing balance


def p_default(X, bundle):
    return float(bundle["model"].predict_proba(bundle["preprocessor"].transform(X))[:, 1][0])


def reference_row(bundle, **form):
    f = {**REFERENCE, **form}
    f["loan_annuity"] = monthly_instalment(f["loan_amount"], RATE_EIR, f["loan_term_years"] * 12)
    return P.build_input_dataframe(f, bundle)


def main():
    bundle = P.load_model()
    X_test = pd.read_csv(os.path.join(ROOT, "model", "X_test.csv"))
    threshold = float(P.load_threshold())

    print("Repayment model checks for car financing")
    print(f"Reference applicant: {REFERENCE}, EIR {RATE_EIR}% reducing balance")
    print(f"Decision threshold: P(default) >= {threshold:.2f}\n")

    # 1. Training range of every numeric input
    print("1. Range of each numeric input in the held-out data (n = %d)" % len(X_test))
    print(f"   {'feature':28s} {'min':>9s} {'1%':>9s} {'99%':>9s} {'max':>9s}")
    for c in bundle["num_features"]:
        s = X_test[c].dropna()
        print(f"   {c:28s} {s.min():9.4f} {s.quantile(.01):9.4f} {s.quantile(.99):9.4f} {s.max():9.4f}")

    # 2. DSR sweep
    print("\n2. DSR (DEBT_INCOME_RATIO) sweep, everything else fixed")
    X0 = reference_row(bundle)
    for d in [0.20, 0.30, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90]:
        X = X0.copy(); X["DEBT_INCOME_RATIO"] = d
        print(f"   DSR {d:4.0%}  P(default) {p_default(X, bundle):.4f}")
    q99 = X_test["DEBT_INCOME_RATIO"].quantile(.99)
    print(f"   Only 1% of training loans have DSR above {q99:.0%}; above that the output is flat.")

    # 3. Tenure sweep
    lo = X_test["ANNUITY_CREDIT_RATIO"].min()
    med = X_test["ANNUITY_CREDIT_RATIO"].median()
    print(f"\n3. Tenure sweep, RM {REFERENCE['loan_amount']:,} at {RATE_EIR}% EIR "
          f"(instalment ÷ loan in training: min {lo:.4f}, median {med:.4f})")
    for years in [2, 3, 4, 5, 7, 9]:
        X = reference_row(bundle, loan_term_years=years)
        ratio = float(X["ANNUITY_CREDIT_RATIO"].iloc[0])
        Xl = X.copy(); Xl["ANNUITY_CREDIT_RATIO"] = max(ratio, lo)
        Xm = X.copy(); Xm["ANNUITY_CREDIT_RATIO"] = med
        print(f"   {years} years  instalment ÷ loan {ratio:.4f}{'*' if ratio < lo else ' '}"
              f"  P(default) raw {p_default(X, bundle):.4f}  floored at min {p_default(Xl, bundle):.4f}"
              f"  fixed at median {p_default(Xm, bundle):.4f}")
    print("   * below the training minimum. Flooring at the minimum changes nothing: the drop happens")
    print("     between 3 and 4 years, inside the training range.")

    print("\n3b. The learned effect of instalment ÷ loan itself (same applicant, only this input changes)")
    for v in [lo, 0.025, 0.027, 0.029, 0.032, 0.04, med, 0.06, 0.08, 0.10]:
        X = X0.copy(); X["ANNUITY_CREDIT_RATIO"] = v
        print(f"   {v:.4f}  P(default) {p_default(X, bundle):.4f}")
    print("   Jagged and not monotonic: it reflects Home Credit's own loan products, not car loan risk.")
    print("   Car applications therefore use the training median for this input, so tenure affects the")
    print("   model only through DSR, and the tenure rules handle the rest.")

    # 4. Credit enquiries
    print("\n4. Credit enquiries in the last year (AMT_REQ_CREDIT_BUREAU_YEAR)")
    for e in [0, 1, 2, 4, 6, 10]:
        X = X0.copy(); X["AMT_REQ_CREDIT_BUREAU_YEAR"] = e
        print(f"   {e:2d} enquiries  P(default) {p_default(X, bundle):.4f}")

    # 5. Late payments
    print("\n5. Late payments on the CCRIS/CTOS report (mapped to EXT_SOURCE percentiles)")
    for k, (label, _) in P.CREDIT_HISTORY_OPTIONS.items():
        print(f"   {label:28s} P(default) {p_default(reference_row(bundle, late_payments=k), bundle):.4f}")

    # 6. Score distribution
    pre = bundle["preprocessor"]
    p_all = bundle["model"].predict_proba(pre.transform(X_test[bundle["all_features"]]))[:, 1]
    passing = p_all[p_all < threshold]
    print(f"\n6. P(default) on the held-out data: {np.mean(p_all >= threshold):.1%} at or above the "
          f"threshold {threshold:.2f}")
    for q in [50, 75, 80, 85, 90, 95]:
        print(f"   {q}th percentile of applicants below the threshold: {np.percentile(passing, q):.4f}")
    print(f"   Borderline band used by the app: from the 85th percentile of passing applicants "
          f"({np.percentile(passing, 85):.4f}) up to the threshold. That is the 15% of passing "
          f"applicants closest to the line.")


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    out = buf.getvalue()
    print(out)
    os.makedirs(os.path.join(ROOT, "tests", "results"), exist_ok=True)
    with open(os.path.join(ROOT, "tests", "results", "car_model_checks.txt"), "w", encoding="utf-8") as f:
        f.write(out)
