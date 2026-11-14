# ============================================================
# ui/role_select.py — Screen 1: Role selection
#
# Separates the two user audiences so the UI can be tailored.
# Applicants get the what-if result screen.
# Analysts get a tabbed dashboard with full technical detail.
# ============================================================

import streamlit as st

from ui.theme import WELCOME_CSS, logo_html


def render(go_to):
    st.markdown(WELCOME_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="ln-welcome">'
        f'{logo_html("white", 52)}'
        '<span class="ln-tagline">Smart loan decision support</span>'
        '<h1>See why a loan is declined, and <em>what would change it.</em></h1>'
        '<p>Lendisi scores a personal loan application with an XGBoost model, explains the '
        'result factor by factor with SHAP, and shows the smallest changes that would get it approved.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.write("")

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown(
            '<div class="ln-role"><span class="tag">For applicants</span>'
            '<h2>Check my loan</h2>'
            '<p>Enter your income, debts and the loan you want.</p>'
            '<ul><li>Your approval score against the approval line</li>'
            '<li>The factors that raised or lowered it</li>'
            '<li>Three ways to get approved, then banks that lend it</li></ul>'
            '<span class="who">B40 · MSMEs · young adults</span></div>',
            unsafe_allow_html=True,
        )
        if st.button("Continue as applicant", key="btn_applicant",
                     type="primary", width="stretch"):
            st.session_state.role = "applicant"
            go_to("form")

    with col2:
        st.markdown(
            '<div class="ln-role"><span class="tag">For analysts</span>'
            '<h2>Audit the model</h2>'
            '<p>Inspect how the model behaves across all applicants.</p>'
            '<ul><li>Model performance on the test set</li>'
            '<li>Global SHAP feature importance</li>'
            '<li>Fairness metrics by gender and income type</li>'
            '<li>Live log of every decision (passcode required)</li></ul>'
            '<span class="who">Credit analysts · researchers · policymakers</span></div>',
            unsafe_allow_html=True,
        )
        if st.button("Continue as analyst", key="btn_analyst",
                     width="stretch"):
            st.session_state.role = "analyst"
            go_to("analyst")

    st.write("")
    with st.expander("About this prototype"):
        st.markdown("""
**Lendisi** is an FYP research prototype demonstrating an Explainable AI Loan Support Decision system.

| Component | Technology |
|-----------|------------|
| ML model | XGBoost (trained on Home Credit dataset) |
| Explainability | SHAP (TreeSHAP) — local + global |
| Counterfactual recourse | DiCE |
| Fairness evaluation | Fairlearn — DIR + Equalised Odds |
| Conversational agent | LangGraph + gpt-oss-20b via Groq |
| Interface | Streamlit |

**Disclaimer:** Research prototype only. Not connected to any real bank. Does not make real loan decisions.
        """)
