# ============================================================
# tests/run_card_checks.py — credit cards: consistency, BNM rules, paths
#
#   1. Consistency: one card's monthly commitment is 5% of the limit in
#      the DSR, the repayment model and the approval model, and both
#      models are told it is revolving credit (as in their training data)
#   2. BNM credit card rules on boundary cases
#   3. Paths for a card that breaks a BNM rule are exact and re-checked
#   4. The advisor: card decisions pass the output guardrails and the
#      prompt carries the BNM check
#   5. How much the fix moved the repayment model's risk (for the report)
#
#   python -m tests.run_card_checks      (no API key needed)
# ============================================================

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd                                                       # noqa: E402

from model import predict as P                                            # noqa: E402
from model.card_policy import card_rules                                  # noqa: E402

CARD = dict(income=2500, loan_amount=5000, monthly_debt=400, loan_term_years=0, age=27, years_employed=2,
            dependants=0, employment_type="Working", education="Secondary / secondary special",
            late_payments="none", loan_type="credit_line", card_issuers=1, gender="F")
OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"   {'OK ' if cond else 'BAD'} {name}" + (f"  ({detail})" if detail else ""))


def main():
    print("1. One figure for a card's monthly commitment, everywhere")
    r = P.predict(CARD)
    X = r["input_df"]
    A = P.approval_rows(CARD, P.load_approval_model())
    instal = r["amounts"]["instal_m"]
    check("DSR counts 5% of the limit", abs(instal - 0.05 * CARD["loan_amount"]) < 1e-9, f"RM {instal:,.0f}")
    check("repayment model told it is a card", X["NAME_CONTRACT_TYPE"].iloc[0] == "Revolving loans")
    check("repayment model instalment / limit = 0.05", abs(X["ANNUITY_CREDIT_RATIO"].iloc[0] - 0.05) < 1e-9)
    check("approval model told it is a card, no term", A["IS_REVOLVING"].iloc[0] == 1 and A["TERM_MONTHS"].iloc[0] == 0)
    ratio = A["INSTAL_INCOME_RATIO"].iloc[0] / A["LOAN_INCOME_RATIO"].iloc[0]
    check("approval model instalment / limit = 0.05", abs(ratio - 0.05) < 1e-9)
    Xt = pd.read_csv(os.path.join(ROOT, "model", "X_test.csv"))
    rev = Xt[Xt["NAME_CONTRACT_TYPE"] == "Revolving loans"]["ANNUITY_CREDIT_RATIO"]
    check("0.05 matches the cards in the training data", abs(rev.median() - 0.05) < 1e-6,
          f"median {rev.median():.4f}, range {rev.min():.2f}-{rev.max():.2f}")
    personal = P.predict({**CARD, "loan_type": "personal", "loan_term_years": 3, "loan_annuity": 5000 / 36})
    check("personal loans unchanged: cash loan, flat instalment",
          personal["input_df"]["NAME_CONTRACT_TYPE"].iloc[0] == "Cash loans"
          and abs(personal["amounts"]["instal_m"] - 5000 / 36) < 1 and personal["card_rules"] == [])

    print("\n2. BNM credit card rules")
    cases = [
        ("RM 1,900 a month: below the minimum income", dict(income=1900, loan_amount=3000), {"card_income"}),
        ("RM 2,000 a month exactly: meets the minimum", dict(income=2000, loan_amount=4000), set()),
        ("RM 2,500, limit RM 8,000: above 2x income", dict(income=2500, loan_amount=8000), {"card_limit"}),
        ("RM 2,500, already 2 banks: third issuer", dict(income=2500, card_issuers=2), {"card_issuers"}),
        ("RM 3,000, limit RM 6,000: on the cap", dict(income=3000, loan_amount=6000), set()),
        ("RM 3,500, limit RM 20,000, 3 banks: above RM 36k, rules lifted",
         dict(income=3500, loan_amount=20000, card_issuers=3), set()),
    ]
    for name, change, want in cases:
        got = {x["id"] for x in card_rules({**CARD, **change}) if not x["ok"]}
        check(name, got == want, f"failed: {sorted(got) or 'none'}")

    print("\n3. Paths for a card that breaks a rule")
    from explainability.dice_recourse import _card_options
    for name, change in [("limit too high", dict(income=2500, loan_amount=8000)),
                         ("too many issuers", dict(income=2500, card_issuers=2)),
                         ("income too low", dict(income=1900, loan_amount=3000))]:
        f = {**CARD, **change}
        opts = _card_options(f)
        print(f"   {name}: " + " | ".join(o["badge"] + ": " + ", ".join(f"{c['from']}->{c['to']}" for c in o["changes"])
                                         for o in opts))
        check(f"{name}: at least one path", len(opts) > 0)
    lower = _card_options({**CARD, "income": 2500, "loan_amount": 8000})[0]
    check("lower limit lands exactly on 2x income", lower["changes"][0]["to"] == "5000", lower["changes"][0]["to"])
    check("and that change alone gets it approved", P.predict({**CARD, "loan_amount": 5000})["approved"])

    print("\n4. Advisor")
    from agents.decision_context import build_decision_context, decision_sentence
    from agents.guardrails import check_output
    from agents.intent_agent import build_direct_response
    from agents.knowledge import core_numbers
    from agents.recourse_agent import _build_prompt
    f = {**CARD, "loan_amount": 8000}
    res = P.predict(f)
    d = build_decision_context(f, res, approval_line=P.approval_line_points("Working"),
                               repay_line=P.repayment_line_points(), dsr_limit=P.DSR_LIMIT)
    st = {"decision": d, "approved": res["approved"], "form_data": f, "counterfactuals": _card_options(f),
          "shap_values": [], "approval_probability": res["approval_chance"], "user_message": "x", "chat_history": []}
    print("   sentence:", decision_sentence(d))
    check("declined by the card rule only", d["decline_reasons"] == ["card"], d["decline_reasons"])
    for intent in ("approval_reason", "summary", "recourse"):
        text = build_direct_response({"intent": intent}, st)
        v = check_output(text, st, extra_numbers=core_numbers())
        check(f"backup wording passes the guardrails ({intent})", not v, [x["rule"] + " " + x["detail"] for x in v])
    sp, up = _build_prompt({**st, "user_message": "Why was my card declined?"}, {"intent": "approval_reason"})
    check("prompt carries the BNM check", "BNM credit card rules" in up and "5% of the limit" in up)

    print("\n5. Effect of the fix on the repayment model (same applicant)")
    b = P.load_model()
    pd_ = lambda Z: float(b["model"].predict_proba(b["preprocessor"].transform(Z))[:, 1][0])
    for late in ("none", "some", "many"):
        Z = P.predict({**CARD, "late_payments": late})["input_df"]
        old = Z.copy()
        old["NAME_CONTRACT_TYPE"] = "Cash loans"
        old["ANNUITY_CREDIT_RATIO"] = 1 / 36             # what a 3-year term used to send
        print(f"   late payments {late:5s}: before {pd_(old):.1%}  after {pd_(Z):.1%}")

    ok = all(OK)
    print(f"\n{sum(OK)}/{len(OK)} checks passed", "- ALL PASSED" if ok else "- SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
