# ============================================================
# model/predict.py
#
# PURPOSE
#   Load the saved model and preprocessor at Streamlit startup,
#   then expose a single predict() function that the UI screens call.
#
# WHY A SEPARATE FILE?
#   Keeps all model I/O in one place. The Streamlit UI screens
#   never import joblib or XGBoost directly — they only call predict().
#   This makes it easy to swap the model later without touching the UI.
#
# CACHING
#   We use @st.cache_resource to load the model ONCE per Streamlit
#   session, not on every rerun. Without this, Streamlit would reload
#   a 50MB pickle file every time the user clicks a button.
# ============================================================

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from xgboost.core import XGBoostError
from xgboost import XGBClassifier

# Path to this file's directory (model/)
HERE = os.path.dirname(os.path.abspath(__file__))

# Affordability rule, applied on top of the model score.
#   DSR = all monthly debt repayments ÷ net monthly income, where net income
#   is gross income minus tax and other statutory deductions. In Malaysia DSR
#   is computed on net income and covers bank and non-bank debts
#   (BNM, Financial Stability Review 1H 2024; PIDM, 2022).
#   BNM sets no DSR limit; each bank sets its own. Banks generally accept a
#   DSR below 60% (PIDM, 2022), so 60% is used here. An application above
#   the limit is declined however good its score is.
DSR_LIMIT = 0.60

# Sources shown wherever the app explains DSR (popovers, car rules, advisor knowledge)
DSR_SOURCES = {
    "definition": ("Bank Negara Malaysia, Financial Stability Review 1H 2024",
                   "https://www.bnm.gov.my/documents/20124/15829666/fsr24h1_en_box1.pdf"),
    "limit": ("PIDM, What is Debt Service Ratio (2022)",
              "https://www.pidm.gov.my/finlit/manage-your-financial-commitments/what-is-debt-service-ratio"),
}


def dsr_cite(which: str) -> str:
    """Markdown link to a DSR source, e.g. [Bank Negara Malaysia, ...](url)."""
    name, url = DSR_SOURCES[which]
    return f"[{name}]({url})"

# Self-reported credit history → percentile of the external bureau scores
# (EXT_SOURCE_*) in the training data. The app cannot query CCRIS/CTOS,
# so this mapping is a stated assumption of the prototype.
CREDIT_HISTORY_OPTIONS = {
    "none": ("No late payments", 0.75),
    "some": ("1–2 late payments", 0.50),
    "many": ("3 or more late payments", 0.25),
}


def _artefact_stamp() -> tuple:
    """Modification times of the model files — part of the cache key, so a
    retrained model is picked up without restarting Streamlit."""
    names = ("xgb_model.json", "xgb_model.pkl", "preprocessor.pkl",
             "feature_names.pkl", "threshold.pkl")
    return tuple(os.path.getmtime(os.path.join(HERE, n)) if os.path.exists(os.path.join(HERE, n)) else 0
                 for n in names)


def load_model():
    """Model bundle for the current model files (cached per file version)."""
    return _load_model(_artefact_stamp())


@st.cache_resource(max_entries=2)
def _load_model(stamp: tuple):
    """
    Load XGBoost model, preprocessor, and feature name lists.

    Called once at app startup (cached by Streamlit).
    Returns a dict with everything needed for inference.

    Raises a clear error if train_model.py hasn't been run yet.
    """
    model_path        = os.path.join(HERE, "xgb_model.pkl")
    model_json_path   = os.path.join(HERE, "xgb_model.json")
    preprocessor_path = os.path.join(HERE, "preprocessor.pkl")
    features_path     = os.path.join(HERE, "feature_names.pkl")

    for path, name in [
        (model_path,        "xgb_model.pkl"),
        (preprocessor_path, "preprocessor.pkl"),
        (features_path,     "feature_names.pkl"),
    ]:
        if not os.path.exists(path):
            st.error(
                f"**Model file not found: `{name}`**\n\n"
                "You need to train the model first.\n"
                "Run the Colab training notebook and download the .pkl files "
                "into the `model/` folder. See README.md for instructions."
            )
            st.stop()

    model = None
    model_error = None

    if os.path.exists(model_json_path):
        try:
            model = XGBClassifier()
            model.load_model(model_json_path)
        except Exception as exc:
            model_error = exc

    if model is None:
        try:
            model = joblib.load(model_path)
        except XGBoostError as exc:
            model_error = exc

    if model is None:
        st.error(
            "**Model artifact could not be restored.**\n\n"
            "The XGBoost model file is corrupted or incompatible with the current "
            "runtime. Retrain the model to regenerate `xgb_model.json` and `xgb_model.pkl`."
        )
        if model_error is not None:
            st.exception(model_error)
        st.stop()
        raise RuntimeError(
            "Model artifact could not be restored; the XGBoost file is corrupted or incompatible."
        )

    preprocessor = joblib.load(preprocessor_path)
    feature_info = joblib.load(features_path)

    # Handle both formats:
    #   New train_model.py → saves a dict with keys:
    #       all_features, numeric_features, cat_features, engineered
    #   Old format → plain list of feature names
    if isinstance(feature_info, list):
        feature_info = {
            "all_features":     feature_info,
            "numeric_features": feature_info,
            "cat_features":     [],
            "engineered":       [],
        }

    return {
        "model":        model,
        "preprocessor": preprocessor,
        "all_features": feature_info["all_features"],
        "num_features": feature_info["numeric_features"],
        "cat_features": feature_info["cat_features"],
        "fill_values":  feature_info.get("fill_values", {}),
        "ext_percentiles": feature_info.get("ext_percentiles", {}),
        "threshold":    load_threshold(),
    }


def load_threshold() -> float:
    """
    The decision threshold on P(default), saved by train_model.py.

    Every screen (result, recourse, analyst, fairness) reads this one
    value so the approval line is drawn exactly where the model decides.
    """
    threshold_path = os.path.join(HERE, "threshold.pkl")
    if os.path.exists(threshold_path):
        return float(joblib.load(threshold_path))
    return 0.30


def repayment_line_points() -> int:
    """The repayment model's line on the 0–100 scale (P(repay) × 100)."""
    return round((1 - load_threshold()) * 100)


# ── Approval model (train_approval_model.py) ──────────────────
# The repayment model above only saw loans that were already approved.
# The approval model learned from past Approved / Refused applications,
# so it answers the question applicants actually ask: "would a lender
# accept this?". Its chance of approval is the main score on screen.

APPROVAL_FILES = ("approval_model.json", "approval_preprocessor.pkl", "approval_features.pkl")


def load_approval_model():
    """Approval model bundle, or None if it has not been trained yet."""
    paths = [os.path.join(HERE, n) for n in APPROVAL_FILES]
    if not all(os.path.exists(p) for p in paths):
        return None
    return _load_approval_model(tuple(os.path.getmtime(p) for p in paths))


@st.cache_resource(max_entries=2)
def _load_approval_model(stamp: tuple):
    model = XGBClassifier()
    model.load_model(os.path.join(HERE, "approval_model.json"))
    info = joblib.load(os.path.join(HERE, "approval_features.pkl"))
    return {
        "model":        model,
        "preprocessor": joblib.load(os.path.join(HERE, "approval_preprocessor.pkl")),
        "all_features": info["all_features"],
        "threshold":    float(info["threshold"]),     # refuse when P(refused) >= this
        # Optional per-employment-type lines (equalised-odds post-processing)
        "group_thresholds": info.get("group_thresholds", {}),
        "fill_values":  info.get("fill_values", {}),
        "ext_percentiles": info.get("ext_percentiles", {}),
        "metrics":      info.get("metrics", {}),
    }


def approval_refusal_cut(bundle: dict, employment_type: str = None) -> float:
    """P(refused) cut-off for this applicant's employment type."""
    return float(bundle["group_thresholds"].get(employment_type, bundle["threshold"]))


def approval_line_points(employment_type: str = None, form: dict = None):
    """The approval line on the main 0–100 scale (chance of approval × 100).
    v2: one line per product (cash or card), exact float; v1: per employment type."""
    from model.model_version import is_v2
    if is_v2():
        from model.predict_v2 import approval_line_points as v2_line
        return v2_line(form or {})
    bundle = load_approval_model()
    if bundle is None:                       # approval model not trained yet
        return repayment_line_points()
    return round((1 - approval_refusal_cut(bundle, employment_type)) * 100)


def approval_rows(form_data: dict, bundle: dict, income_m=None, loan=None,
                  term_years=None) -> pd.DataFrame:
    """
    Approval-model inputs for an applicant. income_m, loan and term_years
    may be arrays of what-if values (one row each) for recourse searches.
    Existing debt is not an input: past applications do not record it,
    which is why the DSR rule stays a separate check.
    """
    amounts = applicant_amounts(form_data)
    income = np.atleast_1d(amounts["income_m"] if income_m is None else income_m).astype(float)
    loan = np.atleast_1d(amounts["loan"] if loan is None else loan).astype(float)
    years = np.atleast_1d(float(form_data.get("loan_term_years", 5) or 5)
                          if term_years is None else term_years).astype(float)
    n = max(len(income), len(loan), len(years))
    income, loan, years = (np.broadcast_to(a, n) for a in (income, loan, years))
    income = np.maximum(income, 1)
    revolving = form_data.get("loan_type") == "credit_line"

    history = form_data.get("late_payments", "some")
    q = CREDIT_HISTORY_OPTIONS.get(history, CREDIT_HISTORY_OPTIONS["some"])[1]
    row = dict(bundle["fill_values"])
    row.update(bundle["ext_percentiles"].get(q, {}))
    row.update({
        "AGE_YEARS":           float(form_data.get("age", 28)),
        "YEARS_EMPLOYED":      float(max(form_data.get("years_employed", 2), 0)),
        "CNT_CHILDREN":        float(form_data.get("dependants", 0)),
        "NAME_INCOME_TYPE":    form_data.get("employment_type", "Working"),
        "NAME_EDUCATION_TYPE": form_data.get("education", "Secondary / secondary special"),
        "IS_REVOLVING":        float(revolving),
    })
    df = pd.DataFrame([row] * n)
    df["LOAN_INCOME_RATIO"] = loan / income
    if revolving:      # card instalment = 5% of the limit, as in the training data
        from model.card_policy import card_commitment
        df["INSTAL_INCOME_RATIO"] = card_commitment(loan) / income
    else:
        df["INSTAL_INCOME_RATIO"] = loan / (years * 12) / income
    # Home Credit records revolving credit with no instalment count
    df["TERM_MONTHS"] = 0.0 if revolving else years * 12
    return df.reindex(columns=bundle["all_features"])


def approval_chance(form_data: dict, **what_if) -> np.ndarray:
    """P(a lender approves) for the applicant, or for what-if values."""
    bundle = load_approval_model()
    rows = approval_rows(form_data, bundle, **what_if)
    return bundle["model"].predict_proba(bundle["preprocessor"].transform(rows))[:, 0]


def applicant_amounts(form_data: dict) -> dict:
    """
    The applicant's money figures in RM, as entered on the form.

    income_m  : monthly income
    loan      : loan amount requested
    instal_m  : this loan's estimated monthly repayment
    other_m   : existing monthly debt payments
    """
    from model.card_policy import is_card, card_commitment
    loan = float(form_data.get("loan_amount", 20000))
    term_years = float(form_data.get("loan_term_years", 5) or 5)
    instal_m = form_data.get("loan_annuity")
    if is_card(form_data):
        # A card has no term: its commitment is 5% of the limit, the same
        # figure both models were trained on (see model/card_policy.py)
        instal_m = card_commitment(loan)
    elif not instal_m:
        instal_m = loan / (term_years * 12)
    return {
        "income_m": float(form_data.get("income", 3000)),
        "loan":     loan,
        "instal_m": float(instal_m),
        "other_m":  float(form_data.get("monthly_debt", 0)),
    }


def debt_service_ratio(amounts: dict) -> float:
    """All monthly repayments (this loan + existing debts) ÷ monthly income."""
    return (amounts["instal_m"] + amounts["other_m"]) / max(amounts["income_m"], 1)


def ratio_features(income_m, loan, instal_m, other_m) -> dict:
    """
    Convert RM amounts into the unit-free ratios the model was trained on.

    In Home Credit, AMT_ANNUITY is a monthly instalment (AMT_CREDIT /
    AMT_ANNUITY runs from 8 to 45 months) and AMT_INCOME_TOTAL is on the
    same footing (annuity / income has a median of 0.16). Building the
    ratios from monthly RM figures therefore gives values on the same
    scale the model was trained on, whatever the currency.
    """
    income_m = np.maximum(income_m, 1)
    loan     = np.maximum(loan, 1)
    return {
        # all monthly commitments / monthly income
        "DEBT_INCOME_RATIO":    (instal_m + other_m) / income_m,
        # loan / monthly income
        "LOAN_INCOME_RATIO":    loan / income_m,
        # monthly instalment / loan (≈ 1 / number of instalments)
        "ANNUITY_CREDIT_RATIO": instal_m / loan,
    }


def build_input_dataframe(form_data: dict, feature_info: dict) -> pd.DataFrame:
    """
    Convert Streamlit form values into a single-row DataFrame
    matching the exact columns and order the preprocessor expects.

    Money amounts enter the model only as ratios (see ratio_features()),
    so RM values never have to match Home Credit's currency or scale.

    Features the form does not collect (e.g. ORGANIZATION_TYPE) are
    filled with the training-set medians/modes saved by train_model.py.
    The external bureau scores come from the applicant's self-reported
    late payments (CREDIT_HISTORY_OPTIONS); a real lender would query
    CCRIS/CTOS instead.

    Gender is NOT a model input. It is collected (optionally) only for
    fairness monitoring.
    """
    amounts  = applicant_amounts(form_data)
    age      = form_data.get("age", 28)
    employed = form_data.get("years_employed", 2)
    dependants = form_data.get("dependants", 0)

    # Start from the training-set defaults, then overwrite what we know
    row = dict(feature_info.get("fill_values", {}))
    row.update({
        # Days stored as negatives in the Home Credit dataset
        "DAYS_BIRTH"                 : -(age * 365),
        "DAYS_EMPLOYED"              : -(employed * 365),
        "AGE_YEARS"                  : float(age),
        "YEARS_EMPLOYED"             : float(max(employed, 0)),

        # Family
        "CNT_FAM_MEMBERS"            : dependants + 1,
        "CNT_CHILDREN"               : dependants,

        # Categorical answers from the form
        "NAME_INCOME_TYPE"           : form_data.get("employment_type", "Working"),
        "NAME_EDUCATION_TYPE"        : form_data.get("education", "Secondary / secondary special"),
        # Product type, as Home Credit records it. Without this every
        # application was scored as a cash loan, credit cards included.
        "NAME_CONTRACT_TYPE"         : ("Revolving loans" if form_data.get("loan_type") == "credit_line"
                                        else "Cash loans"),
    })
    row.update(ratio_features(**amounts))

    # Self-reported credit history → bureau-score percentile
    history = form_data.get("late_payments", "some")
    q = CREDIT_HISTORY_OPTIONS.get(history, CREDIT_HISTORY_OPTIONS["some"])[1]
    percentiles = feature_info.get("ext_percentiles", {})
    row.update(percentiles.get(q, {}))

    # Enforce exact column order from training.
    # reindex() fills any missing columns with NaN —
    # the preprocessor's SimpleImputer handles those at transform time.
    all_feats = feature_info["all_features"]
    df = pd.DataFrame([row])
    df = df.reindex(columns=all_feats)
    return df


def predict(form_data: dict) -> dict:
    """
    Run a prediction for a single applicant.

    This is the only function called by the Streamlit UI screens.

    Parameters
    ----------
    form_data : Dict of user inputs from applicant_form.py
                Keys: income, loan_amount, monthly_debt, loan_annuity,
                      loan_term_years, age, years_employed, dependants,
                      employment_type, education, late_payments
                      (gender is ignored)

    Returns
    -------
    Dict with keys:
        approved         : bool   — True only if all checks pass:
                                    approval model, repayment model, DSR,
                                    and (credit cards) the BNM card rules
        card_rules, card_ok : BNM credit card rules (empty / True otherwise)
        approval_chance  : float  — P(a lender approves), approval model;
                                    the main score on the result screen
        approval_ok      : bool   — approval model's decision
        approval_processed : np.ndarray — its preprocessed input (for SHAP)
        model_approved   : bool   — the repayment model's decision alone
        dsr, dsr_ok      : debt service ratio and whether it is within the cap
        probability      : float  — approval probability (0.0–1.0)
        prob_default     : float  — default probability (0.0–1.0)
        prediction       : int    — 0 = approved, 1 = default
        threshold        : float  — P(default) cut-off used
        amounts          : dict   — RM figures (for DiCE recourse)
        input_df         : pd.DataFrame — raw input (for DiCE)
        input_processed  : np.ndarray  — preprocessed input (for SHAP)
    """
    # v2 (default): closed v2 models; the repayment model is advisory only.
    # v1 is kept unchanged below (LENDISI_MODEL_VERSION=v1).
    from model.model_version import is_v2
    if is_v2():
        from model.predict_v2 import predict as predict_v2
        return predict_v2(form_data)

    model_bundle = load_model()
    model        = model_bundle["model"]
    preprocessor = model_bundle["preprocessor"]

    # Build input DataFrame with correct columns and order
    input_df = build_input_dataframe(form_data, model_bundle)

    # Preprocess using the same pipeline fitted during training
    input_processed = preprocessor.transform(input_df)

    # Get probabilities
    # predict_proba returns [P(class_0), P(class_1)]
    # class_0 = repaid (approved), class_1 = defaulted (rejected)
    prob_array    = model.predict_proba(input_processed)[0]
    prob_default  = float(prob_array[1])
    prob_approval = float(prob_array[0])

    # Decision threshold — chosen by train_model.py on a validation split
    # (the dataset has only ~8% defaults, so 0.50 would approve almost
    # everyone). Falls back to 0.30 if threshold.pkl is missing.
    threshold = model_bundle["threshold"]

    model_approved = prob_default < threshold

    # Affordability rule on top of the score
    amounts = applicant_amounts(form_data)
    dsr     = debt_service_ratio(amounts)
    dsr_ok  = dsr <= DSR_LIMIT

    # Would a lender accept the application at all?
    approval_bundle = load_approval_model()
    if approval_bundle is not None:
        approval_df = approval_rows(form_data, approval_bundle)
        approval_processed = approval_bundle["preprocessor"].transform(approval_df)
        chance = float(approval_bundle["model"].predict_proba(approval_processed)[0, 0])
        cut = approval_refusal_cut(approval_bundle, form_data.get("employment_type"))
        approval_ok = 1 - chance < cut
    else:
        # Approval model not trained yet: fall back to the repayment score
        approval_processed, chance, approval_ok = None, prob_approval, True

    # Credit cards: BNM's rules are hard rules, checked like the DSR cap
    from model.card_policy import card_rules
    rules = card_rules(form_data)
    card_ok = all(r["ok"] for r in rules)

    approved   = approval_ok and model_approved and dsr_ok and card_ok
    prediction = 0 if approved else 1

    return {
        "model_version"  : "v1",
        "approved"       : approved,
        "probability"    : prob_approval,
        "prob_default"   : prob_default,
        "prediction"     : prediction,
        "model_approved" : model_approved,
        "dsr"            : dsr,
        "dsr_ok"         : dsr_ok,
        "threshold"      : threshold,
        "amounts"        : amounts,
        "input_df"       : input_df,
        "input_processed": input_processed,
        "approval_chance": chance,
        "approval_ok"    : approval_ok,
        "approval_processed": approval_processed,
        "has_approval_model": approval_bundle is not None,
        "card_rules"     : rules,
        "card_ok"        : card_ok,
    }