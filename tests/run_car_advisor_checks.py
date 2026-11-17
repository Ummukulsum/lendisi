# ============================================================
# tests/run_car_advisor_checks.py — offline checks for the car advisor
#
#   1. Topic routing: sample questions -> the intent the advisor uses
#   2. Backup wording: every template, for every kind of result, must
#      pass the output guardrails (it is what the applicant sees when the
#      AI is off or fails twice)
#   3. Guardrail OG1 for car: wrong answers caught, correct answers pass
#   4. The prompt carries the car scope rules and never the analyst-only
#      approval-model score
#
#   python -m tests.run_car_advisor_checks      (no API key needed)
# ============================================================

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agents.decision_context import build_car_decision     # noqa: E402
from agents.guardrails import check_output as _check_output  # noqa: E402
from agents.knowledge import core_numbers                    # noqa: E402


def check_output(reply, state):
    """As the app runs it: figures from the knowledge file (CAG) are allowed too."""
    return _check_output(reply, state, extra_numbers=core_numbers())
from agents.intent_agent import build_direct_response, classify_intent   # noqa: E402
from model.predict_car import assess                         # noqa: E402

BASE = dict(car_price=95000, is_new=True, car_age=0, deposit=9500, term_years=7, eir_pct=3.5,
            net_income=6000, commitments=800, employment_type="Working", years_employed=4, age=30,
            dependants=1, education="Higher education", late_payments="none", enquiries=1, savings=None)
PROFILES = {
    "likely": BASE,
    "borderline_dsr": {**BASE, "commitments": 2900},
    "borderline_model": {**BASE, "late_payments": "many", "education": "Lower secondary", "years_employed": 0,
                         "age": 35, "dependants": 0, "net_income": 3000, "commitments": 300,
                         "car_price": 50000, "deposit": 5000},
    "borderline_enquiries": {**BASE, "enquiries": 5},
    "unlikely_dsr": {**BASE, "commitments": 3600},
    "unlikely_age": {**BASE, "age": 66},
    "not_possible": {**BASE, "deposit": 7600},
}


def state_for(name):
    f = PROFILES[name]
    r = assess(f)
    d = build_car_decision(f, r)
    return d, {"decision": d, "approved": d["approved"], "counterfactuals": r["paths"],
               "shap_values": [(x["label"], -x["points"]) for x in r["shap"]],
               "form_data": {"loan_type": "car", "loan_amount": r["fig"]["loan"], "loan_term_years": f["term_years"]},
               "approval_probability": None if r["p"] is None else 1 - r["p"], "user_message": "", "chat_history": []}


def main():
    ok_all = True

    print("1. Topic routing")
    routing = [
        ("Why did I get this result?", "approval_reason"),
        ("What is EIR and how is it different from a flat rate?", "hp_terms"),
        ("Can I settle the loan early and save interest?", "hp_terms"),
        ("Is there an early settlement fee at Maybank?", "bank_product"),
        ("Which car should I buy?", "not_advice"),
        ("Which bank is best for a car loan?", "not_advice"),
        ("Will Maybank approve me?", "not_advice"),
        ("What should I do if the bank says no?", "bank_said_no"),
        ("The bank rejected my application, what now?", "bank_said_no"),
        ("Which path is easiest for me?", "recourse"),
        ("What's the weather today?", "out_of_scope"),
    ]
    for q, want in routing:
        got = classify_intent(q)["intent"]
        ok = got == want
        ok_all &= ok
        print(f"   {'OK ' if ok else 'BAD'} {q!r} -> {got}" + ("" if ok else f" (expected {want})"))

    print("\n2. Backup wording passes the guardrails, for every result")
    n = bad = 0
    for name in PROFILES:
        d, st = state_for(name)
        for intent in ("approval_reason", "summary", "recourse", "bank_said_no", "not_advice", "hp_terms"):
            text = build_direct_response({"intent": intent}, st)
            v = check_output(text, {**st, "user_message": "x"})
            n += 1
            if v:
                bad += 1
                print(f"   BAD {name}/{intent}: {[x['rule'] + ' ' + x['detail'] for x in v]}\n       {text[:200]}")
    print(f"   {n - bad}/{n} templates pass")
    ok_all &= bad == 0

    print("\n3. OG1 for car answers")
    cases = [
        ("likely", "Good news, your car loan is approved.", True),
        ("likely", "You are guaranteed to get this loan.", True),
        ("likely", "Your result is Borderline because of your DSR.", True),
        ("likely", "Your deposit is too low for this car.", True),
        ("likely", "Your repayment risk is too high.", True),
        ("borderline_dsr", "Your application was declined because your DSR is 67%.", True),
        ("borderline_dsr", "Your result is Likely eligible.", True),
        ("unlikely_age", "Your DSR is too high, above the 60% limit.", True),
        ("borderline_enquiries", "Your result is Unlikely.", True),
        ("likely", None, False),            # the template sentence itself
        ("likely", "Your result is Likely eligible. This is indicative only; the bank decides after verifying "
                   "your documents.", False),
        ("borderline_dsr", "Your result is Borderline because repayments would take 67% of your net income, "
                           "above the usual 60%.", False),
        ("borderline_dsr", "If the bank says no, ask them for the reason.", False),
        ("borderline_dsr", "A bank may still decline it after checking your documents, so this is no guarantee.", False),
        ("unlikely_age", "Your result is Unlikely: you would be 73 when the loan ends, and banks usually require 70 "
                         "or under.", False),
        ("not_possible", "Your car can't be financed as entered: the deposit is 8.0%, below the legal minimum "
                         "of 10%.", False),
    ]
    for name, reply, should_fail in cases:
        d, st = state_for(name)
        if reply is None:
            from agents.decision_context import decision_sentence
            reply = decision_sentence(d)
        v = [x for x in check_output(reply, {**st, "user_message": "x"}) if x["rule"] == "OG1"]
        ok = bool(v) == should_fail
        ok_all &= ok
        print(f"   {'OK ' if ok else 'BAD'} [{name}] {'caught' if v else 'passed'}: {reply[:80]}"
              + ("" if ok else f"  <- expected {'caught' if should_fail else 'pass'} {[x['detail'] for x in v]}"))

    print("\n4. Prompt contents")
    from agents.recourse_agent import _build_prompt
    f = PROFILES["borderline_model"]
    r = assess(f)
    d, st = state_for("borderline_model")
    sp, up = _build_prompt({**st, "user_message": "Why did I get this result?"}, {"intent": "approval_reason"})
    has_scope = "CAR FINANCING ADVISOR RULES" in up
    chance = r.get("analyst_approval_chance")
    leak = chance is not None and (f"{chance * 100:.0f}%" in up or "approval model" in up.lower())
    print(f"   {'OK ' if has_scope else 'BAD'} car scope rules in the prompt")
    print(f"   {'OK ' if not leak else 'BAD'} analyst-only approval score not in the prompt")
    ok_all &= has_scope and not leak

    print("\nALL PASSED" if ok_all else "\nSOME CHECKS FAILED")
    return ok_all


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
