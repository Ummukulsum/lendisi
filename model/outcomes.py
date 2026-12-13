# ============================================================
# model/outcomes.py — one set of outcome words for every loan type
#
# Lendisi assesses eligibility; a bank approves. Every result screen,
# the AI advisor and the logs use these four outcomes, whatever the
# product. The checks behind them stay product-specific, and the
# result page always names the check (and its reason) underneath.
#
#   Product      before                          outcome
#   Personal     above the line, all checks pass  Eligible
#   Personal     below the approval line          Needs improvement
#   Personal     declined by another check        Not eligible
#   Credit card  (as personal, plus BNM rules)    same mapping
#   Car          Likely eligible                  Eligible
#   Car          Borderline                       Needs improvement
#   Car          Unlikely                         Not eligible
#   Car          Can't be financed as entered     Cannot be assessed
#   Business     likely to qualify                Eligible
#   Business     declined                         Not eligible
#
# No new rules: this file only renames the existing results.
# v2 (13 Dec 2026): personal_v2() — the repayment model no longer declines.
# ============================================================

ELIGIBLE, IMPROVE, NOT_ELIGIBLE, CANNOT = "eligible", "improve", "not_eligible", "cannot"
ORDER = [ELIGIBLE, IMPROVE, NOT_ELIGIBLE, CANNOT]

LABEL = {
    ELIGIBLE: "Eligible",
    IMPROVE: "Needs improvement",
    NOT_ELIGIBLE: "Not eligible",
    CANNOT: "Cannot be assessed",
}
HEADLINE = {
    ELIGIBLE: "You meet the eligibility requirements.",
    IMPROVE: "You're close, but some requirements aren't met.",
    NOT_ELIGIBLE: "You currently don't meet the requirements.",
    CANNOT: "We can't assess this application as entered.",
}
MEANING = {
    ELIGIBLE: "All applicable model and lender-policy checks have passed.",
    # Not every result has a change that closes the gap, so don't promise one (UAT, 1 Dec 2026)
    IMPROVE: "One or more criteria aren't met yet. The result shows the gaps, and any change that would close them.",
    NOT_ELIGIBLE: "One or more eligibility or repayment criteria have failed.",
    CANNOT: "Required information is missing, invalid, or breaks a financing law, so it cannot be assessed.",
}

# car bands (model/predict_car.py) -> outcome
CAR = {"likely": ELIGIBLE, "borderline": IMPROVE, "unlikely": NOT_ELIGIBLE, "not_possible": CANNOT}


def personal(approved: bool, below_line: bool) -> str:
    """Personal financing and credit cards. below_line: the chance of approval
    is under the approval line. If the score clears the line but another check
    (repayment score, DSR, a BNM card rule) fails, the result is Not eligible."""
    if approved:
        return ELIGIBLE
    return IMPROVE if below_line else NOT_ELIGIBLE


def personal_v2(card_ok: bool, dsr_ok: bool, approval_ok: bool) -> str:
    """v2 personal financing and credit cards (repayment advisory design spec).
    A failed hard rule leads: BNM card rule or DSR -> Not eligible. Otherwise the
    approval model alone decides: less likely -> Needs improvement. The repayment
    assessment is advisory and is not an argument here."""
    if not (card_ok and dsr_ok):
        return NOT_ELIGIBLE
    return ELIGIBLE if approval_ok else IMPROVE


def car(band: str) -> str:
    return CAR[band]


def business(approved: bool) -> str:
    return ELIGIBLE if approved else NOT_ELIGIBLE
