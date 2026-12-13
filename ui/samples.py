# ============================================================
# ui/samples.py — sample applicant profiles for demos and testing
#
# A "Load a sample profile" picker at the top of the applicant form.
# Loading one only fills in the form: nothing is checked or logged
# until the person presses the form's own button, and every field
# can still be changed by hand.
#
# Most profiles are the made-up personas of the UAT plan (PF1, PF2,
# PF3, CC2, CF1, CF3, BF1, BF3), so a demo matches the test document.
# Labels describe the profile, not the outcome: the outcome depends
# on which model set the app runs (v1 or v2).
# ============================================================

import streamlit as st

SECONDARY = "Secondary / secondary special"

SAMPLES = {
    "PF1": dict(label="Personal financing · steady salary, small loan (PF1 Siti)", loan_type="personal",
                data=dict(income=6000, monthly_debt=300, employment_type="Working", years_employed=10,
                          education=SECONDARY, age=40, dependants=1, late_payments="none", gender="F",
                          loan_amount=10000, loan_term_years=3)),
    "PF2": dict(label="Personal financing · high repayments for the income (PF2 Hafiz)", loan_type="personal",
                data=dict(income=3000, monthly_debt=1200, employment_type="Working", years_employed=2,
                          education=SECONDARY, age=28, dependants=2, late_payments="none", gender="M",
                          loan_amount=40000, loan_term_years=3)),
    "PF3": dict(label="Personal financing · young worker, new to the job (PF3 Daniel)", loan_type="personal",
                data=dict(income=2600, monthly_debt=200, employment_type="Working", years_employed=0,
                          education="Lower secondary", age=23, dependants=0, late_payments="many", gender="M",
                          loan_amount=15000, loan_term_years=5)),
    "GIG": dict(label="Personal financing · B40 gig worker, new to credit", loan_type="personal",
                data=dict(income=2200, monthly_debt=100, employment_type="Businessman", years_employed=1,
                          education=SECONDARY, age=24, dependants=0, late_payments="none", gender="F",
                          loan_amount=5000, loan_term_years=2)),
    "CC2": dict(label="Credit card · limit above the BNM cap (CC2 Amir)", loan_type="credit_line",
                data=dict(income=2500, monthly_debt=400, employment_type="Working", years_employed=2,
                          education=SECONDARY, age=27, dependants=0, late_payments="none", gender="M",
                          loan_amount=8000, card_issuers=1)),
    "CF1": dict(label="Car financing · first car, modest price (CF1 Aina)", loan_type="car",
                data=dict(net_income=2800, commitments=250, age=24, dependants=0, employment_type="Working",
                          years_employed=1, late_payments="none", enquiries=0, education=SECONDARY, gender="F",
                          car_price=55000, is_new=True, car_age=0, deposit=5500, term_years=9, eir_pct=3.2,
                          savings=None)),
    "CF3": dict(label="Car financing · high commitments, recent enquiries (CF3 Mei)", loan_type="car",
                data=dict(net_income=6000, commitments=2900, age=32, dependants=1, employment_type="Working",
                          years_employed=6, late_payments="none", enquiries=5, education="Higher education",
                          gender="F", car_price=95000, is_new=True, car_age=0, deposit=9500, term_years=7,
                          eir_pct=3.5, savings=None)),
    "BF1": dict(label="Business (MSME) · healthy shop, small loan (BF1 Kedai Maju)", loan_type="msme",
                data=dict(revenue=600000, operating_profit=90000, net_profit=60000, total_assets=400000,
                          total_liabilities=150000, current_assets=180000, inventory=30000,
                          current_liabilities=80000, loan_amount=100000, term_years=5, existing_monthly=0)),
    "BF3": dict(label="Business (MSME) · large loan for its profit (BF3 Rasa Catering)", loan_type="msme",
                data=dict(revenue=600000, operating_profit=90000, net_profit=60000, total_assets=400000,
                          total_liabilities=150000, current_assets=180000, inventory=30000,
                          current_liabilities=80000, loan_amount=400000, term_years=5, existing_monthly=2000)),
}

ACCOUNT_KEYS = ("revenue", "operating_profit", "net_profit", "total_assets", "total_liabilities",
                "current_assets", "inventory", "current_liabilities")


def load(key: str) -> None:
    """Put a sample's answers where each form reads its previous answers."""
    s = SAMPLES[key]
    ss = st.session_state
    ss.loan_type = ss.loan_type_pick = s["loan_type"]
    data = dict(s["data"])
    if s["loan_type"] in ("personal", "credit_line"):
        ss.form_prefill = {**data, "loan_type": s["loan_type"]}
    elif s["loan_type"] == "car":
        ss.car_draft = data
    else:
        ss.msme_draft = data
        for k in ACCOUNT_KEYS:                 # keyed inputs: reset so they take the sample's value
            ss.pop(f"msme_{k}", None)
    ss.sample_loaded = s["label"]


def picker() -> None:
    """The 'Load a sample profile' row at the top of the applicant form."""
    keys = list(SAMPLES)
    with st.container(key="ln_samples", border=True):
        st.markdown('<div class="ln-sample-h">Try a sample profile</div>'
                    '<p class="ln-caption">For demonstrations and testing: fills in the form with a made-up '
                    'applicant. Nothing is checked until you press the button at the end, and you can change '
                    'any field.</p>', unsafe_allow_html=True)
        c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
        with c1:
            pick = st.selectbox("Sample profile", keys, index=None, placeholder="Choose a sample profile…",
                                format_func=lambda k: SAMPLES[k]["label"], key="sample_pick",
                                label_visibility="collapsed")
        with c2:
            if st.button("Load sample", key="sample_load", disabled=pick is None, width="stretch"):
                load(pick)
                st.rerun()
        if st.session_state.get("sample_loaded"):
            st.caption(f"Loaded: {st.session_state.sample_loaded}. Made-up figures, not a real applicant.")
