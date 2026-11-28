# ============================================================
# loan_offers.py — loan-type selection + bank rate comparison
#
# Loan type is chosen BEFORE the application form. It sets the
# amount/tenure limits shown in the form and maps onto the one
# loan-type field the Home Credit model knows about
# (NAME_CONTRACT_TYPE: "Cash loans" / "Revolving loans").
#
# Bank rates come from bank_rates.csv, filled in by hand from each
# bank's published product page, with source_url and checked_on so
# every figure in the app is traceable. They are advertised rates,
# not a personalised offer.
# ============================================================

import os

import pandas as pd
import streamlit as st

RATES_PATH = os.path.join(os.path.dirname(__file__), "bank_rates.csv")

# model_contract_type: what the Home Credit model is told.
# scored: False means the model was not trained on this kind of loan,
# so the app shows offers but no AI decision for it.
LOAN_TYPES = {
    "personal": {
        "label": "Personal financing",
        "model_contract_type": "Cash loans",
        "scored": True,
        "amount_range": (1_000, 150_000),
        "tenure_range": (12, 120),
        "rate_type": "flat",
    },
    "credit_line": {
        "label": "Credit card / revolving credit",
        "model_contract_type": "Revolving loans",
        "scored": True,
        "amount_range": (1_000, 50_000),
        "tenure_range": (12, 60),
        "rate_type": "flat",
    },
    "car": {
        "label": "Car financing (hire purchase)",
        "model_contract_type": "Cash loans",
        "scored": True,          # rules + repayment model: model/predict_car.py
        "amount_range": (10_000, 1_000_000),   # car price
        "tenure_range": (12, 108),
        "rate_type": "effective",               # EIR, reducing balance since 1 June 2026
    },
    "msme": {
        "label": "Business (MSME) financing",
        "model_contract_type": "Cash loans",
        "scored": True,          # separate business model: model/predict_msme.py
        "amount_range": (5_000, 500_000),
        "tenure_range": (12, 84),
        "rate_type": "effective",
    },
}


def monthly_instalment(principal: float, annual_rate_pct: float, months: int, rate_type: str) -> float:
    """Flat rate (common for Malaysian personal/HP loans) charges interest
    on the original principal; effective rate is a standard amortising loan."""
    if months <= 0:
        raise ValueError("months must be positive")
    r = annual_rate_pct / 100
    if rate_type == "flat":
        return (principal + principal * r * months / 12) / months
    m = r / 12
    if m == 0:
        return principal / months
    return principal * m / (1 - (1 + m) ** -months)


RATE_COLUMNS = [
    "bank", "loan_type", "product_name", "rate_type", "rate_min_pct", "rate_max_pct",
    "min_amount_rm", "max_amount_rm", "min_tenure_months", "max_tenure_months",
    "min_monthly_income_rm", "source_url", "checked_on",
]


CARD_OFFERS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "card_offers.csv")
CARD_SERVICE_TAX_RM = 25     # Government card service tax, the same at every bank (in every PDS)


def load_card_offers(path: str = CARD_OFFERS_PATH) -> pd.DataFrame:
    """Entry-level credit card from each bank, as its product disclosure
    sheet (knowledge/pds/) states it. Sorted by yearly cost, then the rate
    for prompt payers. Empty table if the file is missing."""
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path, encoding="utf-8-sig", dtype={"pds_date": str}).fillna("")
    df["yearly_cost_rm"] = df["annual_fee_rm"].astype(float) + CARD_SERVICE_TAX_RM
    return df.sort_values(["yearly_cost_rm", "rate_prompt_pct"]).reset_index(drop=True)


def load_rates(path: str = RATES_PATH) -> pd.DataFrame:
    """Returns an empty table (shown as "not loaded yet") when the file is
    missing, completely empty, or lacks the expected header row."""
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        # utf-8-sig copes with the invisible marker Excel adds when saving CSV.
        df = pd.read_csv(path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    df.columns = df.columns.str.strip()
    if not set(RATE_COLUMNS).issubset(df.columns):
        return pd.DataFrame()
    return df


def compare_offers(rates: pd.DataFrame, loan_type: str, amount: float, months: int,
                   monthly_income: float | None = None) -> pd.DataFrame:
    """Offers that accept this amount/tenure/income, cheapest first.
    Uses the advertised minimum AND maximum rate so the applicant sees
    the best case and the worst case, not just a teaser rate."""
    if rates.empty:
        return rates
    # Some banks publish only a "from" rate or only a maximum amount. A blank
    # limit means "not published", so it does not exclude the offer; the
    # worst-case columns stay blank when no maximum rate is published.
    inf = float("inf")
    df = rates[(rates.loan_type == loan_type)
               & (rates.min_amount_rm.fillna(0) <= amount) & (rates.max_amount_rm.fillna(inf) >= amount)
               & (rates.min_tenure_months.fillna(0) <= months)
               & (rates.max_tenure_months.fillna(inf) >= months)
               & rates.rate_min_pct.notna()].copy()
    if monthly_income is not None:
        df = df[df.min_monthly_income_rm.fillna(0) <= monthly_income]
    if df.empty:
        return df
    for col, rate_col in (("best", "rate_min_pct"), ("worst", "rate_max_pct")):
        df[f"monthly_{col}"] = df.apply(
            lambda r: monthly_instalment(amount, r[rate_col], months, r.rate_type)
            if pd.notna(r[rate_col]) else float("nan"), axis=1)
        df[f"total_cost_{col}"] = df[f"monthly_{col}"] * months - amount
    return df.sort_values("total_cost_best").reset_index(drop=True)


def render_loan_type_picker():
    """Call ABOVE the st.form in the applicant form (a radio inside a form
    cannot update the form's limits until submit). The choice is kept in
    st.session_state.loan_type, separate from form_data, because the form
    rebuilds form_data on every submit."""
    keys = list(LOAN_TYPES)
    # A keyed radio, seeded from the last choice: without a key, Streamlit
    # rebuilt the widget whenever its starting index changed, and a click
    # from car financing straight to business financing was lost.
    if st.session_state.get("loan_type_pick") not in keys:
        current = st.session_state.get("loan_type", keys[0])
        st.session_state.loan_type_pick = current if current in keys else keys[0]
    choice = st.radio("What do you need the loan for?", keys, key="loan_type_pick",
                      format_func=lambda k: LOAN_TYPES[k]["label"], horizontal=True)
    st.session_state.loan_type = choice
    cfg = LOAN_TYPES[choice]
    if not cfg["scored"]:
        st.info(f"Lendisi does not score {cfg['label'].lower()}. The only vehicle loans in our training "
                "data are short plans (median 12 months), not 5–9 year car financing, so a model would be "
                "guessing. You can compare bank offers here and ask the advisor about hire purchase terms.")
    return choice, cfg


def render_offer_comparison(loan_type: str, amount: float, months: int,
                            monthly_income: float | None = None):
    """Call on the result screen (approved) and the recourse screen
    (rejected: re-run with the counterfactual amount/tenure)."""
    rates = load_rates()
    if rates.empty:
        st.caption("Bank rate table not loaded yet.")
        return
    offers = compare_offers(rates, loan_type, amount, months, monthly_income)
    if offers.empty:
        st.warning("No listed bank offers this amount and tenure. Try a smaller amount or a longer tenure.")
        return
    top = offers.iloc[0]
    st.success(f"Lowest advertised cost: **{top.bank}** {top.product_name}, from "
               f"{top.rate_min_pct:.2f}% p.a. ({top.rate_type}), about "
               f"RM {top.monthly_best:,.0f}/month.")
    show = offers[["bank", "product_name", "rate_type", "rate_min_pct", "rate_max_pct",
                   "monthly_best", "monthly_worst", "total_cost_best", "checked_on", "source_url"]]
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "rate_min_pct": st.column_config.NumberColumn("From % p.a.", format="%.2f"),
        "rate_max_pct": st.column_config.NumberColumn("Up to % p.a.", format="%.2f"),
        "monthly_best": st.column_config.NumberColumn("Monthly (best)", format="RM %.0f"),
        "monthly_worst": st.column_config.NumberColumn("Monthly (worst)", format="RM %.0f"),
        "total_cost_best": st.column_config.NumberColumn("Total interest (best)", format="RM %.0f"),
        "source_url": st.column_config.LinkColumn("Source"),
    })
    st.markdown('<div class="disclaimer">Advertised rates from each bank\'s public page on the '
                'date shown. Your actual rate depends on the bank\'s own assessment. '
                'This comparison is not an offer of credit.</div>', unsafe_allow_html=True)
