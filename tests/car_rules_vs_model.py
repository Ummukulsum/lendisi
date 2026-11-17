# ============================================================
# tests/car_rules_vs_model.py — what does the model add to the rules?
#
# Runs a fixed set of synthetic Malaysian car-buyer profiles through
#   A) rules only        (legal limits, policy rules, DSR bands, enquiries)
#   B) rules + model     (the full car check)
# and counts how often the model changes the outcome, and in which
# direction. Also reports how many would have been "Unlikely" under the
# old design, where the model alone could give "Unlikely".
#
# The profiles are SYNTHETIC: a grid of net incomes, car prices, debts,
# credit records, jobs and ages, sampled with a fixed seed. They are a
# stress test of the logic, not a sample of real applicants.
#
#   python -m tests.car_rules_vs_model
#   Output: tests/results/car_rules_vs_model.csv and .txt
# ============================================================

import io
import itertools
import os
import random
import sys
from contextlib import redirect_stdout

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from model.car_policy import check_rules, failed, loan_figures   # noqa: E402
from model.predict_car import OUTCOMES, evaluate, reference        # noqa: E402

N_PROFILES = 80
SEED = 7

NET_INCOMES = [2_000, 2_800, 3_500, 4_500, 6_000, 8_000]          # RM a month, after tax and EPF
CARS = [  # (description, price, new?, car age, EIR %)
    ("entry hatchback, new", 40_000, True, 0, 3.0),
    ("compact sedan, new", 55_000, True, 0, 3.2),
    ("mid-size sedan, new", 95_000, True, 0, 3.5),
    ("premium sedan, new", 150_000, True, 0, 3.8),
    ("compact, used 5 years", 30_000, False, 5, 5.5),
]
DEBT_SHARE = [0.0, 0.15, 0.30, 0.45]                               # existing commitments ÷ income
LATE = ["none", "some", "many"]
JOBS = [("Working", "Secondary / secondary special"), ("Businessman", "Secondary / secondary special"),
        ("State servant", "Higher education"), ("Working", "Higher education"),
        ("Working", "Lower secondary"), ("Businessman", "Lower secondary")]
AGES = [(22, 0, 0), (24, 1, 0), (35, 6, 2), (50, 15, 3)]           # age, years in job, dependants
DEPOSIT = [0.10, 0.20]
TENURE = [5, 7, 9]
ENQUIRIES = [0, 1, 2, 5]


def profiles():
    grid = list(itertools.product(NET_INCOMES, CARS, DEBT_SHARE, LATE, JOBS, AGES, DEPOSIT, TENURE, ENQUIRIES))
    rng = random.Random(SEED)
    out = []
    for inc, car, debt, late, (job, edu), (age, yrs, deps), dep, ten, enq in rng.sample(grid, len(grid)):
        desc, price, new, car_age, eir = car
        if not new:
            ten = min(ten, 7)
        f = dict(car_price=price, is_new=new, car_age=car_age, deposit=round(price * dep, -2), term_years=ten,
                 eir_pct=eir, net_income=inc, commitments=round(inc * debt, -1), savings=None,
                 employment_type=job, years_employed=yrs, age=age, dependants=deps, education=edu,
                 late_payments=late, enquiries=enq)
        if failed(check_rules(f, loan_figures(f)), "legal"):
            continue                       # the form prevents these
        out.append((desc, f))
        if len(out) == N_PROFILES:
            break
    return out


def main():
    ref = reference()
    rows = []
    prof = profiles()
    a = evaluate([f for _, f in prof], use_model=False)
    b = evaluate([f for _, f in prof], use_model=True)
    for (desc, f), ra, rb in zip(prof, a, b):
        old = "unlikely" if (rb["p"] is not None and rb["p"] >= ref["threshold"]) else rb["outcome"]
        rows.append(dict(car=desc, net_income=f["net_income"], commitments=f["commitments"],
                         price=f["car_price"], deposit=f["deposit"], tenure=f["term_years"],
                         late_payments=f["late_payments"], job=f["employment_type"], age=f["age"],
                         enquiries=f["enquiries"], dsr_pct=round(rb["fig"]["dsr_pct"], 1),
                         p_default_pct=None if rb["p"] is None else round(rb["p"] * 100, 1),
                         rules_only=ra["outcome"], rules_plus_model=rb["outcome"],
                         old_design=old if rb["outcome"] != "unlikely" else "unlikely",
                         model_changed=ra["outcome"] != rb["outcome"],
                         model_flags=",".join(x for x in rb["flags"] if x.startswith("model"))))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "tests", "results"), exist_ok=True)
    df.to_csv(os.path.join(ROOT, "tests", "results", "car_rules_vs_model.csv"), index=False)

    n = len(df)
    print(f"Rules only vs rules + model: {n} synthetic car-buyer profiles (seed {SEED})")
    print(f"Model line {ref['threshold']:.0%}, borderline band from {ref['band_lo']:.1%}\n")
    order = ["likely", "borderline", "unlikely"]
    print("Outcome counts")
    for o in order:
        print(f"   {OUTCOMES[o]:16s} rules only {int((df.rules_only == o).sum()):3d}   "
              f"rules + model {int((df.rules_plus_model == o).sum()):3d}")
    ch = df[df.model_changed]
    print(f"\nThe model changed the outcome for {len(ch)} of {n} profiles ({len(ch) / n:.0%}).")
    if len(ch):
        print("   Changes (rules only -> rules + model):")
        for (x, y), g in ch.groupby(["rules_only", "rules_plus_model"]):
            print(f"     {OUTCOMES[x]} -> {OUTCOMES[y]}: {len(g)}")
        print("   Late payments among changed profiles:", dict(ch.late_payments.value_counts()))
    rules_decided = (df.rules_only == "unlikely").sum()
    print(f"\nRules alone decided 'Unlikely' for {rules_decided} profiles; the model cannot change those.")
    high = df[df.p_default_pct >= ref["threshold"] * 100]
    old = (df.old_design == "unlikely").sum() - (df.rules_plus_model == "unlikely").sum()
    print(f"{len(high)} profiles reached the model's {ref['threshold']:.0%} line; "
          f"{int((high.rules_only == 'unlikely').sum())} of them were already 'Unlikely' because of a rule.")
    print(f"Under the old design (model alone could say 'Unlikely'), {old} more profiles would have been "
          f"told 'Unlikely'; now they get 'Borderline' with the model's reasons.")
    print(f"Highest model risk in this set: {df.p_default_pct.max():.1f}%.")
    print("\nThe full table is in tests/results/car_rules_vs_model.csv")


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    out = buf.getvalue()
    print(out)
    with open(os.path.join(ROOT, "tests", "results", "car_rules_vs_model.txt"), "w", encoding="utf-8") as f:
        f.write(out)
