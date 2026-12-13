"""Render the business result screen and the analyst's business-model section headlessly
(Streamlit AppTest) for v1 and v2, and report any exception or missing text.

Run from the project root:  python -m tests.run_msme_ui_check
"""
import os
import sys

from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _result_page(version):
    import streamlit as st
    from model.predict_msme import assess
    form = dict(revenue=1_200_000, operating_profit=20_000, net_profit=-15_000, total_assets=900_000,
                total_liabilities=820_000, current_assets=380_000, current_liabilities=420_000,
                inventory=180_000, loan_amount=150_000, term_years=5, existing_monthly=4_000)
    st.session_state.setdefault("screen", "msme_result")
    st.session_state.msme_form = form
    st.session_state.msme_result = assess(form, version)
    from ui.msme_view import render_result
    render_result(lambda screen: None)


def _analyst_section(version):
    import os
    os.environ["LENDISI_MSME_MODEL"] = version
    from ui.analyst_view import _msme_model_section, _model_card_tab
    _msme_model_section()
    _model_card_tab()


def run(fn, version, expect):
    at = AppTest.from_function(fn, args=(version,), default_timeout=60)
    at.run()
    text = " ".join(str(x.value) for x in list(at.markdown) + list(at.caption) + list(at.info))
    text += " ".join(str(getattr(x, "label", "")) + " " + str(getattr(x, "value", "")) for x in at.metric)
    text += " ".join(str(x.label) for x in at.expander)
    text += " ".join(p.proto.popover.label for p in at.get("popover"))
    text += " ".join(" ".join(map(str, t.value.columns)) + " " + t.value.to_string() for t in at.table)
    missing = [e for e in expect if e not in text]
    status = "OK" if not at.exception and not missing else "FAIL"
    print(f"{status}  {fn.__name__} {version}")
    for e in at.exception:
        print("   exception:", e.message)
    for m in missing:
        print("   missing text:", m)
    return status == "OK"


if __name__ == "__main__":
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)
    ok = all([
        run(_result_page, "v1", ["limit 7.5%", "Equalised Odds"]),
        run(_result_page, "v2", ["limit 7.75%", "Profitability", "Fairness was evaluated, with unresolved uncertainty",
                                 "The ratios inside each group"]),
        run(_analyst_section, "v1", ["Business (MSME) model on the test set", "Business (MSME) model v2"]),
        run(_analyst_section, "v2", ["v2 development candidate", "Fairness: evaluated, equalised odds unresolved",
                                     "must not be described as having passed fairness testing"]),
    ])
    sys.exit(0 if ok else 1)
