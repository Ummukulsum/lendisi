"""Render the personal-loan and credit-card result and recourse screens headlessly
(Streamlit AppTest) with the v2 models, and report any exception or missing text.
The session state is filled the way ui/applicant_form.py fills it after "Check my application".

Run from the project root:  python -m tests.run_v2_ui_check
"""
import os
import sys

from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BASE = dict(income=4000, loan_amount=20000, monthly_debt=300, loan_term_years=3, age=28, years_employed=3,
            dependants=1, employment_type="Working", education="Secondary / secondary special",
            late_payments=None, gender="F", loan_type="personal")
CASES = {
    # name: (form overrides, expected text on the result screen)
    "less_likely": ({}, ["Approval is less likely for this application.", "Repayment assessment:",
                         "advisory", "Details: the approval model's estimate"]),
    "eligible_elevated": ({"employment_type": "Pensioner", "age": 60},
                          ["You meet the eligibility requirements.", "What this means:",
                           "Repayment assessment: Elevated predicted risk", "Factors you can't change right now"]),
    "dsr": ({"income": 1500, "loan_amount": 50000},
            ["affordability limit", "Repayment assessment:"]),
    "card": ({"loan_type": "credit_line", "loan_amount": 6000, "loan_term_years": 0, "card_issuers": 0},
             ["Repayment assessment:", "BNM card rules"]),
    "card_rule": ({"loan_type": "credit_line", "loan_amount": 20000, "loan_term_years": 0, "card_issuers": 3,
                   "income": 2500}, ["Bank Negara Malaysia rule", "Repayment assessment:"]),
}


def _fill_state(overrides):
    import streamlit as st
    from model.predict import predict, approval_line_points, repayment_line_points, DSR_LIMIT
    from model.predict_v2 import with_instalment, suggestions
    from explainability.dice_recourse import _card_options
    from agents.decision_context import build_decision_context
    form = with_instalment({**BASE, **overrides})
    form["loan_annuity"] = form["loan_annuity"]
    st.session_state.form_data = form
    st.session_state.loan_type = form["loan_type"]
    res = predict(form)
    assert res["model_version"] == "v2"
    shap = res["approval_shap"]
    need = (not res["approved"]) or res["repay_category"] == "Elevated"
    cfs = (_card_options(form) if res["headline_reason"] == "card" else
           suggestions(form, res) if need else [])
    st.session_state.update(
        prediction=int(res["prediction"]), approved=res["approved"], approval_prob=res["approval_chance"],
        repay_prob=res["probability"], repay_ok=True, approval_ok=res["approval_ok"],
        repayment=res["repayment"], model_version="v2", shap_values=shap["shap_values"],
        shap_summary=shap["plain_summary"], shap_base_value=shap["base_value"],
        shap_points=shap["shap_values_prob"], counterfactuals=cfs, recourse_needed=need,
        decision=build_decision_context(form, res, approval_line=round(approval_line_points(None, form)),
                                        repay_line=repayment_line_points(), dsr_limit=DSR_LIMIT),
    )
    return res


def _result_page(case):
    import streamlit as st
    from tests.run_v2_ui_check import _fill_state, CASES
    if "form_data" not in st.session_state or st.session_state.get("_case") != case:
        _fill_state(CASES[case][0])
        st.session_state._case = case
    from ui.theme import inject
    inject()
    from ui.result_view import render
    render(lambda screen: None)


def _recourse_page(case):
    import streamlit as st
    from tests.run_v2_ui_check import _fill_state, CASES
    if st.session_state.get("_case") != case:
        _fill_state(CASES[case][0])
        st.session_state._case = case
    from ui.recourse_view import render
    render(lambda screen: None)


def _v1_result_page(case):
    """The v1 path must still work when LENDISI_MODEL_VERSION=v1."""
    import os
    import streamlit as st
    os.environ["LENDISI_MODEL_VERSION"] = "v1"
    from tests.run_v2_ui_check import BASE
    from model.predict import predict
    form = {**BASE, "late_payments": "none"}
    res = predict(form)
    assert res["model_version"] == "v1"
    st.session_state.update(form_data=form, loan_type="personal", prediction=int(res["prediction"]),
                            approved=res["approved"], approval_prob=res["approval_chance"],
                            repay_prob=res["probability"], repay_ok=res["model_approved"],
                            model_version="v1", counterfactuals=[], recourse_needed=not res["approved"],
                            shap_values=[], shap_points=None, shap_base_value=None, decision={})
    from ui.theme import inject
    inject()
    from ui.result_view import render
    render(lambda screen: None)


def _analyst_v2(case):
    import os
    os.environ["LENDISI_MODEL_VERSION"] = "v2"
    from ui.analyst_view import _v2_models_section, _model_card_tab
    _v2_models_section()
    _model_card_tab()


def run(fn, case, expect):
    at = AppTest.from_function(fn, args=(case,), default_timeout=120)
    at.run()
    text = " ".join(str(x.value) for x in list(at.markdown) + list(at.caption) + list(at.info))
    text += " ".join(str(x.label) for x in at.expander)
    text += " ".join(p.proto.popover.label for p in at.get("popover"))
    text += " ".join(" ".join(map(str, t.value.columns)) + " " + t.value.to_string()
                     for t in list(at.table) + list(at.dataframe))
    missing = [e for e in expect if e not in text]
    banned = [b for b in ("repayment model rates the risk", "Lendisi declines", "approved or declined by the repayment")
              if b in text]
    status = "OK" if not at.exception and not missing and not banned else "FAIL"
    print(f"{status}  {fn.__name__} {case}")
    for e in at.exception:
        print("   exception:", e.message)
    for m in missing:
        print("   missing text:", m)
    for b in banned:
        print("   v1 wording still shown:", b)
    return status == "OK"


if __name__ == "__main__":
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)
    os.environ["LENDISI_MODEL_VERSION"] = "v2"
    ok = all([run(_result_page, c, exp) for c, (_, exp) in CASES.items()]
             + [run(_recourse_page, c, []) for c in CASES]
             + [run(_analyst_v2, "dashboard", ["Repayment v2 (D1)", "Approval v2, credit cards",
                                               "Candidate for integration into the Lendisi academic prototype"])])
    ok = run(_v1_result_page, "v1", ["Repayment"]) and ok
    sys.exit(0 if ok else 1)
