# ============================================================
# model/card_policy.py — credit card / revolving credit: one source of truth
#
# Two jobs:
#
# 1. CONSISTENCY. A card has no repayment term. In BOTH Home Credit
#    datasets, a revolving line's monthly instalment is exactly 5% of its
#    limit (AMT_ANNUITY / AMT_CREDIT = 0.05; TERM_MONTHS = 0). So the same
#    figure is used everywhere a card's monthly commitment appears:
#      - the DSR rule            (commitment = 5% x limit)
#      - the repayment model     (ANNUITY_CREDIT_RATIO = 0.05,
#                                 NAME_CONTRACT_TYPE = "Revolving loans")
#      - the approval model      (INSTAL_INCOME_RATIO = 0.05 x limit / income,
#                                 IS_REVOLVING = 1, TERM_MONTHS = 0)
#      - recourse searches and the what-if sliders
#    Before this, cards were sent to the repayment model as a cash loan with
#    instalment = limit / term, a ratio no card in the data ever had.
#
# 2. BNM RULES (Bank Negara Malaysia, "New measures on credit cards",
#    18 March 2011), applied before the models like every other hard rule:
#      - minimum income RM 24,000 a year
#      - income RM 36,000 a year or less: cards from at most 2 issuers,
#        and a limit of at most 2x monthly income with each issuer
#    BNM states these in annual income; Lendisi's form asks for monthly
#    income, so annual = monthly x 12 (a stated assumption).
# ============================================================

from types import MappingProxyType

CARD_TYPE = "credit_line"            # loan_type key in loan_offers.LOAN_TYPES

BNM = "BNM credit card measures (18 March 2011)"
CARD_POLICY = MappingProxyType({
    "commitment_pct": dict(value=5.0, type="Data convention",
        source="Home Credit records every revolving line's instalment as 5% of its limit; "
               "used for DSR, both models and recourse"),
    "min_annual_income": dict(value=24_000, type="BNM rule", source=BNM + ": minimum income RM 24,000 a year"),
    "low_income_ceiling": dict(value=36_000, type="BNM rule",
        source=BNM + ": extra limits apply at RM 36,000 a year or less"),
    "max_issuers_low_income": dict(value=2, type="BNM rule",
        source=BNM + ": at most 2 card issuers at RM 36,000 a year or less"),
    "max_limit_multiple": dict(value=2, type="BNM rule",
        source=BNM + ": limit at most 2x monthly income per issuer at RM 36,000 a year or less"),
})


def policy(key):
    return CARD_POLICY[key]["value"]


def is_card(form: dict) -> bool:
    return (form or {}).get("loan_type") == CARD_TYPE


def card_commitment(limit: float) -> float:
    """Monthly commitment counted for a card limit (also works on arrays)."""
    return limit * policy("commitment_pct") / 100


def monthly_commitment(form: dict) -> float:
    """This loan's monthly repayment as Lendisi counts it: 5% of the limit
    for a card, otherwise the flat estimate the personal form shows."""
    loan = float(form.get("loan_amount", 0) or 0)
    if is_card(form):
        return card_commitment(loan)
    years = float(form.get("loan_term_years", 5) or 5)
    return loan / (years * 12)


def max_limit(income_m: float) -> float | None:
    """Highest limit one issuer may grant under the BNM rule, or None when
    the rule does not apply (annual income above the ceiling)."""
    if income_m * 12 > policy("low_income_ceiling"):
        return None
    return income_m * policy("max_limit_multiple")


def card_rules(form: dict) -> list[dict]:
    """The BNM card rules for this application. Empty for other loan types."""
    if not is_card(form):
        return []
    income_m = float(form.get("income", 0) or 0)
    annual = income_m * 12
    limit = float(form.get("loan_amount", 0) or 0)
    issuers = int(form.get("card_issuers", 0) or 0)
    low = annual <= policy("low_income_ceiling")
    rules = []

    need = policy("min_annual_income")
    rules.append(dict(id="card_income", title="Minimum income for a credit card", ok=annual >= need,
                      value=f"RM {annual:,.0f} a year", limit=f"at least RM {need:,} a year",
                      message=(f"Your income of RM {income_m:,.0f} a month (RM {annual:,.0f} a year) is below "
                               f"BNM's minimum of RM {need:,} a year (RM {need / 12:,.0f} a month) for a credit card."),
                      source=CARD_POLICY["min_annual_income"]["source"]))

    cap_n = policy("max_issuers_low_income")
    ok_n = not low or issuers + 1 <= cap_n
    rules.append(dict(id="card_issuers", title="Number of card issuers", ok=ok_n,
                      value=f"{issuers} now, {issuers + 1} with this card",
                      limit=(f"at most {cap_n} at RM {policy('low_income_ceiling'):,} a year or less" if low
                             else "no BNM limit above RM 36,000 a year"),
                      message=(f"You already have cards from {issuers} bank{'s' if issuers != 1 else ''}. At RM "
                               f"{annual:,.0f} a year, BNM allows cards from at most {cap_n} issuers, so a new "
                               f"bank cannot issue another one."),
                      source=CARD_POLICY["max_issuers_low_income"]["source"]))

    cap = max_limit(income_m)
    rules.append(dict(id="card_limit", title="Credit limit", ok=cap is None or limit <= cap + 1e-9,
                      value=f"RM {limit:,.0f}",
                      limit=(f"at most RM {cap:,.0f} (2x monthly income)" if cap is not None
                             else "no BNM cap above RM 36,000 a year"),
                      message=(f"A limit of RM {limit:,.0f} is above BNM's cap of 2x monthly income "
                               f"(RM {cap:,.0f}) for incomes of RM {policy('low_income_ceiling'):,} a year "
                               f"or less." if cap is not None else ""),
                      source=CARD_POLICY["max_limit_multiple"]["source"]))
    return rules


def card_ok(form: dict) -> bool:
    return all(r["ok"] for r in card_rules(form))


def card_ok_vec(income_m, limit, issuers: int):
    """Vectorised check for recourse searches (numpy arrays of what-ifs)."""
    import numpy as np
    income_m, limit = np.asarray(income_m, float), np.asarray(limit, float)
    annual = income_m * 12
    low = annual <= policy("low_income_ceiling")
    ok = annual >= policy("min_annual_income")
    ok &= ~low | (issuers + 1 <= policy("max_issuers_low_income"))
    ok &= ~low | (limit <= income_m * policy("max_limit_multiple") + 1e-9)
    return ok


# ── SHAP labels for a card ─────────────────────────────────────
# In the training data a card ALWAYS has TERM_MONTHS = 0, so "Repayment
# period" and "Credit card / revolving credit" are one fact for a card:
# that it is a card. Show them as one factor, and name the instalment
# ratio after what it is for a card.
_CARD_LABELS = {"Repayment period": "Product: credit card (no fixed term)",
                "Credit card / revolving credit": "Product: credit card (no fixed term)",
                "Instalment-to-income ratio": "Card commitment (5% of limit) vs income"}


def card_shap(items):
    """Merge/rename SHAP (label, value) pairs for a credit card. Order kept."""
    if not items:
        return items
    out, index = [], {}
    for label, value in items:
        name = _CARD_LABELS.get(str(label), str(label))
        if name in index:
            i = index[name]
            out[i] = (name, out[i][1] + float(value))
        else:
            index[name] = len(out)
            out.append((name, float(value)))
    return out
