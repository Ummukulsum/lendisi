# ============================================================
# model/car_policy.py — car financing (hire purchase): settings + rules
#
# Layer 1 of the car check. Hard rules are applied BEFORE the model and
# are never learned by it: a model should not "learn" a legal limit.
#
# Every threshold lives in CAR_POLICY with its source and type, so the
# app can show which figures are law and which are bank practice or a
# Lendisi assumption. Real banks keep their exact cut-offs private and
# differ from each other; treat the non-legal values as settings.
#
#   monthly_instalment()  reducing-balance instalment from the EIR
#   check_rules()         every rule, with pass/fail and a plain message
# ============================================================

from types import MappingProxyType

LEGAL, REGULATORY, BANK, ASSUMPTION = "Law", "BNM guideline", "Bank practice", "Lendisi assumption"

# Read-only: change values here, never at runtime.
CAR_POLICY = MappingProxyType({
    "deposit_min_pct": dict(value=10, type=LEGAL,
        source="Hire-Purchase Act 1967, s.31(1): deposit of at least one-tenth of the cash price"),
    "eir_cap_short_pct": dict(value=17.0, type=LEGAL,
        source="Hire-Purchase (Amendment) Act, in force 1 June 2026: EIR cap for tenures up to 5 years"),
    "eir_cap_long_pct": dict(value=16.0, type=LEGAL,
        source="Hire-Purchase (Amendment) Act, in force 1 June 2026: EIR cap for tenures over 5 years"),
    "max_tenure_new_years": dict(value=9, type=REGULATORY,
        source="BNM responsible financing measures (2011): vehicle financing tenure not over 9 years"),
    "max_tenure_used_years": dict(value=7, type=BANK,
        source="Common market practice for used cars; some banks are stricter"),
    "used_car_age_plus_tenure_years": dict(value=15, type=BANK,
        source="Common bank policy: car age at the end of the loan"),
    "max_age_at_end": dict(value=70, type=BANK,
        source="Common bank policy: applicant's age when the loan ends"),
    "min_net_income_rm": dict(value=2000, type=ASSUMPTION,
        source="Prototype setting; banks set their own minimum income"),
    "dsr_ok_pct": dict(value=60, type=BANK,
        source="Banks generally accept a DSR below 60% (PIDM, What is Debt Service Ratio, 2022); "
               "BNM sets no limit. Up to this is 'likely'"),
    "dsr_max_pct": dict(value=70, type=BANK,
        source="Some banks allow car loans up to about 70%; 60-70% is 'borderline', above is 'unlikely'"),
    "dsr_income_basis": dict(value="net", type=REGULATORY,
        source="In Malaysia DSR is computed on net income: gross income minus tax and other statutory "
               "deductions (BNM, Financial Stability Review 1H 2024)"),
    "dsr_near_points": dict(value=5, type=ASSUMPTION,
        source="Within this many points of the DSR cap, the result says 'close to the limit'"),
    "enquiries_flag": dict(value=4, type=ASSUMPTION,
        source="This many credit enquiries in 12 months caps the result at 'borderline'"),
    "comfortable_instalment_pct": dict(value=20, type=ASSUMPTION,
        source="Personal-finance rule of thumb: car instalment within about 20% of net income. Not a bank limit"),
    "borderline_percentile": dict(value=85, type=ASSUMPTION,
        source="P(default) band: from this percentile of applicants who pass the model, up to its "
               "threshold (the passing applicants closest to the line)"),
})


def policy(key):
    return CAR_POLICY[key]["value"]


def eir_cap(term_years: float) -> float:
    return policy("eir_cap_short_pct") if term_years <= 5 else policy("eir_cap_long_pct")


def max_tenure(is_new: bool) -> int:
    return policy("max_tenure_new_years") if is_new else policy("max_tenure_used_years")


# ── Instalment (reducing balance, EIR) ─────────────────────────
def monthly_instalment(principal: float, eir_pct: float, months: int) -> float:
    """Amortising instalment: interest only on the balance still owed."""
    if months <= 0:
        raise ValueError("months must be positive")
    if principal <= 0:
        return 0.0
    r = eir_pct / 100 / 12
    if r == 0:
        return principal / months
    return principal * r / (1 - (1 + r) ** -months)


def loan_figures(f: dict) -> dict:
    """Money figures for a car application form f."""
    price, deposit = float(f["car_price"]), float(f["deposit"])
    loan = max(price - deposit, 0.0)
    months = int(f["term_years"] * 12)
    instal = monthly_instalment(loan, f["eir_pct"], months)
    income = max(float(f["net_income"]), 1.0)
    return {
        "loan": loan,
        "deposit_pct": 100 * deposit / price if price else 0.0,
        "ltv_pct": 100 * loan / price if price else 0.0,
        "months": months,
        "instalment": instal,
        "total_interest": instal * months - loan,
        "dsr_pct": 100 * (instal + float(f["commitments"])) / income,
    }


# ── Rules ──────────────────────────────────────────────────────
def check_rules(f: dict, fig: dict | None = None) -> list[dict]:
    """
    All Layer 1 rules for form f. Each rule:
      id, title, layer ("legal" / "policy"), ok, value, limit, message, type
    'legal' failures mean the deal cannot be financed as entered (not a
    judgement about the person). 'policy' failures make the result
    'Unlikely'. DSR between the two caps is not a failure: it makes the
    result 'Borderline' (see predict_car.assess).
    """
    fig = fig or loan_figures(f)
    new = f.get("is_new", True)
    years = f["term_years"]
    rules = []

    def add(rid, title, layer, ok, value, limit, msg, key):
        rules.append(dict(id=rid, title=title, layer=layer, ok=bool(ok), value=value, limit=limit,
                          message=msg, type=CAR_POLICY[key]["type"], source=CAR_POLICY[key]["source"]))

    dmin = policy("deposit_min_pct")
    need = f["car_price"] * dmin / 100
    add("deposit", "Deposit", "legal", fig["deposit_pct"] >= dmin - 1e-9,
        f"{fig['deposit_pct']:.1f}%", f"at least {dmin}%",
        f"Deposit is {fig['deposit_pct']:.1f}% (RM {f['deposit']:,.0f}); the legal minimum is {dmin}% "
        f"(RM {need:,.0f}), so at most {100 - dmin}% of the price can be financed.", "deposit_min_pct")

    cap = eir_cap(years)
    add("eir", "Interest rate (EIR)", "legal", f["eir_pct"] <= cap + 1e-9, f"{f['eir_pct']:.2f}%",
        f"at most {cap:g}%",
        f"An EIR of {f['eir_pct']:.2f}% is above the legal cap of {cap:g}% for a "
        f"{'tenure up to 5 years' if years <= 5 else 'tenure over 5 years'}.",
        "eir_cap_short_pct" if years <= 5 else "eir_cap_long_pct")

    tmax = max_tenure(new)
    add("tenure", "Loan tenure", "legal" if new else "policy", years <= tmax, f"{years:g} years",
        f"at most {tmax} years",
        f"A {years:g}-year tenure is longer than the {tmax}-year maximum for a "
        f"{'new' if new else 'used'} car.", "max_tenure_new_years" if new else "max_tenure_used_years")

    if not new:
        lim = policy("used_car_age_plus_tenure_years")
        end_age = f.get("car_age", 0) + years
        add("car_age", "Car age at end of loan", "policy", end_age <= lim, f"{end_age:g} years",
            f"at most {lim} years",
            f"The car would be {end_age:g} years old when the loan ends; banks usually accept up to {lim}.",
            "used_car_age_plus_tenure_years")

    lim = policy("max_age_at_end")
    age_end = f["age"] + years
    add("age_end", "Your age at end of loan", "policy", age_end <= lim, f"{age_end:g}", f"at most {lim}",
        f"You would be {age_end:g} when the loan ends; banks usually require {lim} or under.", "max_age_at_end")

    lim = policy("min_net_income_rm")
    add("income", "Net monthly income", "policy", f["net_income"] >= lim, f"RM {f['net_income']:,.0f}",
        f"at least RM {lim:,}",
        f"Net income of RM {f['net_income']:,.0f} is below the RM {lim:,} minimum used here.", "min_net_income_rm")

    hi = policy("dsr_max_pct")
    add("dsr", "Repayments vs income (DSR)", "policy", fig["dsr_pct"] <= hi + 1e-9, f"{fig['dsr_pct']:.0f}%",
        f"at most {hi}%",
        f"All repayments would take {fig['dsr_pct']:.0f}% of net income, above the {hi}% that even "
        f"lenient banks accept for car loans.", "dsr_max_pct")
    return rules


def failed(rules, layer=None):
    return [r for r in rules if not r["ok"] and (layer is None or r["layer"] == layer)]


# ── Affordability: "how much car can I afford?" ────────────────
def max_loan(net_income: float, commitments: float, eir_pct: float, years: float, dsr_pct: float,
             instalment_cap: float | None = None) -> float:
    """Largest loan whose instalment keeps DSR at dsr_pct (and, if given,
    the instalment itself within instalment_cap)."""
    budget = net_income * dsr_pct / 100 - commitments
    if instalment_cap is not None:
        budget = min(budget, instalment_cap)
    if budget <= 0:
        return 0.0
    months = int(years * 12)
    one = monthly_instalment(1.0, eir_pct, months)          # instalment per RM 1 borrowed
    return budget / one


def affordable_price(net_income, commitments, eir_pct, years, dsr_pct, savings=None, instalment_cap=None):
    """Highest car price for this budget, with at least the legal deposit.
    Without savings: assume exactly the minimum deposit.
    With savings S as the deposit: price = loan + S, but S must be at least
    the minimum share of the price, so price <= S / share."""
    share = policy("deposit_min_pct") / 100
    loan = max_loan(net_income, commitments, eir_pct, years, dsr_pct, instalment_cap)
    if loan <= 0:
        return dict(price=0.0, loan=0.0, deposit=0.0, limited_by="commitments")
    if not savings:
        price = loan / (1 - share)
        return dict(price=price, loan=loan, deposit=price * share, limited_by="income")
    price = loan + savings
    if savings < share * price:                              # savings too small for the full loan
        price = savings / share
        return dict(price=price, loan=price - savings, deposit=savings, limited_by="savings")
    return dict(price=price, loan=loan, deposit=savings, limited_by="income")


def affordability_table(f):
    """Rows for the form/result: each allowed tenure from 5 years up, at the
    usual DSR cap and at the borderline maximum."""
    tmax = max_tenure(f.get("is_new", True))
    if not f.get("is_new", True):
        tmax = min(tmax, policy("used_car_age_plus_tenure_years") - f.get("car_age", 0))
    tmax = min(tmax, policy("max_age_at_end") - f.get("age", 30))
    years = sorted({y for y in (3, 5, 7, 9) if 1 <= y <= tmax} | ({int(tmax)} if tmax >= 1 else set()))
    rows = []
    for y in years:
        eir = min(f["eir_pct"], eir_cap(y))
        rows.append(dict(years=y, eir=eir,
                         comfortable=affordable_price(
                             f["net_income"], f["commitments"], eir, y, policy("dsr_ok_pct"), f.get("savings"),
                             instalment_cap=f["net_income"] * policy("comfortable_instalment_pct") / 100),
                         likely=affordable_price(f["net_income"], f["commitments"], eir, y,
                                                 policy("dsr_ok_pct"), f.get("savings")),
                         stretch=affordable_price(f["net_income"], f["commitments"], eir, y,
                                                  policy("dsr_max_pct"), f.get("savings"))))
    return rows
