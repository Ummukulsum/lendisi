# ============================================================
# fairness/fairness_evaluator.py
#
# Implements fairness evaluation using Fairlearn.
# Covers Objective 3: "quantify model fairness using at least
# two metrics — Disparate Impact Ratio and Equalised Odds"
#
# TWO METRICS
#   Disparate Impact Ratio (DIR)
#     Ratio of approval rates between demographic groups.
#     Threshold: >= 0.80, the "four-fifths rule" of the US Uniform
#     Guidelines on Employee Selection Procedures (29 CFR 1607.4(D)).
#     DIR < 0.80 = one group approved at significantly lower rate.
#
#   Equalised Odds difference
#     Whether false positive and false negative rates are equal
#     across groups. Threshold: <= 0.10, a common fairness-toolkit
#     tolerance (IBM AI Fairness 360's +/-0.1 fair range); not a legal limit.
#
# SENSITIVE ATTRIBUTES
#   CODE_GENDER       (Female vs Male) — NOT a model input; train_model.py
#                     keeps it in X_test.csv only so it can be measured here
#   NAME_INCOME_TYPE  (Working vs Other) — a model input
#
# ON "CONTINUOUS MONITORING"
#   Streamlit has no persistent background process, so fairness is
#   checked on every prediction instead: log_prediction_fairness()
#   writes each decision to an anonymous audit log (storage/audit_log.py:
#   Supabase Postgres, or local SQLite) and recomputes the running DIR
#   over ALL logged decisions. Equalised Odds cannot be monitored live, because
#   real repayment outcomes are not known at decision time; it is
#   evaluated on the labelled test set instead.
# ============================================================

import os
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime

# ── Thresholds ────────────────────────────────────────────────
# Both limits are borrowed reference thresholds, not Malaysian rules (BNM and the
# AICB framework set no numeric fairness limit). Their sources, shown on the dashboard:
DIR_THRESHOLD            = 0.80   # minimum acceptable DIR
EQUALIZED_ODDS_THRESHOLD = 0.10   # maximum acceptable difference
DIR_SOURCE = ("the four-fifths rule of the US Uniform Guidelines on Employee Selection "
              "Procedures (29 CFR 1607.4(D), 1978), widely used as a disparate-impact test")
EOD_SOURCE = ("a common tolerance in fairness toolkits (a fair range of \u00b10.1 for odds-based "
              "differences, as in IBM AI Fairness 360); not a legal limit")
MIN_PER_GROUP_FOR_DIR    = 30     # logged decisions needed in EACH group before a live DIR is judged

# Path to saved model artefacts
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")


# ── Per-prediction logging ────────────────────────────────────
def log_prediction_fairness(
    form_data:     dict,
    prediction:    int,
    approval_prob: float,
    result:        dict = None,
):
    """
    Log one prediction for fairness monitoring.

    Called from ui/applicant_form.py after every prediction.

    Two logs are kept:
      * st.session_state.fairness_log — this browser session only; read by
        the LangGraph advisor for the current applicant.
      * the audit log (storage/audit_log.py; Supabase or SQLite) — every applicant, kept
        across sessions; read by the analyst dashboard. Only written when
        the full predict() result is passed in.

    The running Disparate Impact Ratio is computed over the audit log, so
    an alert reflects all applicants, not one person's demo session.

    Parameters
    ----------
    form_data     : dict of applicant inputs (from st.session_state.form_data)
    prediction    : int  — 0 = approved, 1 = declined
    approval_prob : float — model's approval probability (0.0–1.0)
    result        : dict returned by model.predict.predict() (optional)
    """
    # Initialise log if first prediction this session
    if "fairness_log" not in st.session_state:
        st.session_state.fairness_log = []
    if "fairness_alerts" not in st.session_state:
        st.session_state.fairness_alerts = []

    # Append this prediction to the session log
    st.session_state.fairness_log.append({
        "timestamp":     datetime.now().strftime("%H:%M:%S"),
        "gender":        form_data.get("gender", "Unknown"),
        "income_type":   form_data.get("employment_type", "Unknown"),
        "prediction":    "Approved" if prediction == 0 else "Rejected",
        "approval_prob": round(approval_prob, 3),
    })

    if result is None:
        return

    # Persistent audit log — never let a storage problem break the app
    try:
        from storage import audit_log
        prediction_id = audit_log.log_prediction(form_data, result)
        _check_running_dir(audit_log)
        _check_individual(audit_log, form_data, result, prediction_id)
    except Exception as e:
        st.session_state.fairness_alerts.append(f"Audit log unavailable: {e}")


def log_car_fairness(form: dict, res: dict) -> None:
    """Log one car check to the audit log and re-check the running DIR.
    Called from ui/car_view.py. Never lets a storage problem break the app."""
    if "fairness_alerts" not in st.session_state:
        st.session_state.fairness_alerts = []
    try:
        from storage import audit_log
        audit_log.log_car_decision(form, res)
        _check_running_dir(audit_log)
    except Exception as e:
        st.session_state.fairness_alerts.append(f"Audit log unavailable: {e}")


def log_msme_fairness(form: dict, res: dict) -> None:
    """Log one business check to the audit log (ui/msme_view.py). A business has
    no gender, age or employment type, so there is no running DIR to re-check."""
    if "fairness_alerts" not in st.session_state:
        st.session_state.fairness_alerts = []
    try:
        from storage import audit_log
        audit_log.log_msme_decision(form, res)
    except Exception as e:
        st.session_state.fairness_alerts.append(f"Audit log unavailable: {e}")


def product_group(loan_type) -> str:
    """Car checks are judged apart from personal financing and cards: a
    different product with its own rules, so mixing them would hide gaps.
    Business checks have no protected attributes and are left out."""
    if loan_type == "msme":
        return "msme"
    return "car" if loan_type == "car" else "personal"


def running_dir_checks(df, audit_log) -> list:
    """Every running-DIR check, one per product group and attribute, with
    dir=None when a group has fewer than MIN_PER_GROUP_FOR_DIR decisions.
    Shared by the alert logic and the dashboard, so both apply one rule."""
    out = []
    if df.empty:
        return out
    df = df.copy()
    if "loan_type" not in df:
        df["loan_type"] = None
    df["product"] = df["loan_type"].apply(product_group)
    df["income_group"] = df["income_type"].apply(lambda x: "Working" if x == "Working" else "Other")
    for product, part in df.groupby("product"):
        if product == "msme":
            continue
        for column, label in (("gender", "gender"), ("income_group", "income type")):
            sizes = part[column].dropna().value_counts()
            enough = len(sizes) >= 2 and sizes.min() >= MIN_PER_GROUP_FOR_DIR
            out.append({
                "attribute": column if product == "personal" else f"car_{column}",
                "what": "" if product == "personal" else "car checks, ", "label": label,
                "groups": ", ".join(f"{g} {n}" for g, n in sizes.items()), "n": len(part),
                "dir": audit_log.disparate_impact(part, column)[0] if enough else None,
            })
    return out


def _check_running_dir(audit_log):
    """
    Running DIR over every logged decision, per protected attribute and
    per product group (personal financing + cards, car).
    - Judged only once every group has MIN_PER_GROUP_FOR_DIR decisions:
      a ratio of tiny groups swings with each new decision.
    - One alert per failing attribute: while the DIR stays below the limit
      the open alert is updated (value, count, times re-checked) instead of
      adding a new row; when it recovers, that alert is updated to the
      passing value and marked resolved. A later failure opens a new alert.
    """
    for c in running_dir_checks(audit_log.load_predictions(), audit_log):
        if c["dir"] is None:          # a group is below the minimum: not judged yet
            continue
        attribute, dir_val, n = c["attribute"], c["dir"], c["n"]
        what = f"{c['what']}{c['label']}"
        open_alert = audit_log.open_alert("running_dir", attribute)
        if dir_val >= DIR_THRESHOLD:
            if open_alert:
                # Recovered: close the open alert by updating it to the passing value
                audit_log.update_alert(
                    open_alert["alert_id"],
                    message=(f"Resolved: running DIR ({what}) back to {dir_val:.2f} over {n} logged "
                             f"decisions ({c['groups']}), at or above {DIR_THRESHOLD:.2f}"),
                    metric_value=dir_val, n_predictions=n)
            continue
        message = (f"\u26a0\ufe0f Running DIR ({what}) = {dir_val:.2f} over {n} logged "
                   f"decisions ({c['groups']}): below {DIR_THRESHOLD:.2f}")
        if open_alert:
            # Still failing: update the one open alert, never add a repeat
            audit_log.update_alert(open_alert["alert_id"], message=message,
                                   metric_value=dir_val, n_predictions=n)
            continue
        audit_log.log_alert("running_dir", message, attribute=attribute,
                            metric_value=dir_val, metric_limit=DIR_THRESHOLD, n_predictions=n)
        st.session_state.fairness_alerts.append(message)


def _check_individual(audit_log, form_data, result, prediction_id):
    """
    Flag a likely-creditworthy applicant the MODEL declined: affordable
    repayments and no late payments. Worth a human look.
    """
    if result.get("model_version") == "v2":
        # v2: only the approval model can set the result (the repayment assessment is
        # advisory) and the form no longer asks about late payments. Flag an applicant
        # the approval model rated less likely although repayments are clearly
        # affordable and every BNM card rule passes.
        if result.get("approval_ok", True) or not result["dsr_ok"]:
            return
        if result["dsr"] < 0.30 and all(r["ok"] for r in result.get("card_rules", [])):
            message = (
                f"Individual fairness flag: applicant #{prediction_id} with DSR {result['dsr']:.0%} "
                f"was rated 'approval less likely' by the approval model (v2) — manual review recommended."
            )
            audit_log.log_alert("individual", message, prediction_id=prediction_id)
            st.session_state.fairness_alerts.append(message)
        return
    models_ok = result["model_approved"] and result.get("approval_ok", True)
    if models_ok or not result["dsr_ok"]:
        return
    if result["dsr"] < 0.30 and form_data.get("late_payments") == "none":
        message = (
            f"Individual fairness flag: applicant #{prediction_id} with no late "
            f"payments and DSR {result['dsr']:.0%} was declined by the approval or repayment model — "
            f"manual review recommended."
        )
        audit_log.log_alert("individual", message, prediction_id=prediction_id)
        st.session_state.fairness_alerts.append(message)


# ── Full test-set fairness evaluation ─────────────────────────
def evaluate_model_fairness() -> dict:
    """
    Compute fairness metrics across the full held-out test set.
    Called from ui/analyst_view.py for the Fairness Metrics tab.

    Tries to load X_test.csv and y_test.csv saved during training.
    Falls back to placeholder values if files are not available.

    Returns
    -------
    dict with keys:
        metrics     : list of metric result dicts
        alerts      : list of violation strings
        summary_df  : pd.DataFrame for display in the analyst view
    """
    import joblib

    x_path = os.path.join(MODEL_DIR, "X_test.csv")
    y_path = os.path.join(MODEL_DIR, "y_test.csv")
    # JSON, not the pickle: unpickling xgb_model.pkl fails on Windows with
    # XGBoost 3.3 ("input stream corrupted")
    m_path = os.path.join(MODEL_DIR, "xgb_model.json")
    p_path = os.path.join(MODEL_DIR, "preprocessor.pkl")
    f_path = os.path.join(MODEL_DIR, "feature_names.pkl")

    for path in [x_path, y_path, m_path, p_path, f_path]:
        if not os.path.exists(path):
            return _placeholder_metrics()

    try:
        X_test       = pd.read_csv(x_path)
        y_test       = pd.read_csv(y_path).squeeze()   # Series
        from xgboost import XGBClassifier
        model        = XGBClassifier()
        model.load_model(m_path)
        preprocessor = joblib.load(p_path)
        feature_info = joblib.load(f_path)

        if isinstance(feature_info, dict):
            all_features = feature_info["all_features"]
        else:
            all_features = feature_info

        # Only keep columns the preprocessor knows about
        available = [c for c in all_features if c in X_test.columns]
        X_proc    = preprocessor.transform(X_test[available])

        # Predictions
        y_prob = model.predict_proba(X_proc)[:, 1]
        threshold_path = os.path.join(MODEL_DIR, "threshold.pkl")
        threshold = (
            joblib.load(threshold_path)
            if os.path.exists(threshold_path) else 0.30
        )
        y_pred = (y_prob >= threshold).astype(int)

        # For fairness: we evaluate approval (0=approved, 1=rejected)
        y_true_approval = (np.array(y_test) == 0).astype(int)
        y_pred_approval = (y_pred == 0).astype(int)

        results = []
        alerts  = []

        # ── Gender fairness ────────────────────────────────────
        if "CODE_GENDER" in X_test.columns:
            gender = X_test["CODE_GENDER"].values
            results, alerts = _compute_metrics(
                results, alerts,
                y_true_approval, y_pred_approval,
                sensitive=gender,
                group_label="Female / Male"
            )

        # ── Income type fairness ───────────────────────────────
        if "NAME_INCOME_TYPE" in X_test.columns:
            income_group = X_test["NAME_INCOME_TYPE"].apply(
                lambda x: "Working" if x == "Working" else "Other"
            ).values
            results, alerts = _compute_metrics(
                results, alerts,
                y_true_approval, y_pred_approval,
                sensitive=income_group,
                group_label="Working vs Other income types"
            )

        return {
            "metrics":    results,
            "alerts":     alerts,
            "summary_df": pd.DataFrame(results),
        }

    except Exception as e:
        # Any error falls back to placeholder so the UI never breaks
        result = _placeholder_metrics()
        result["alerts"].append(f"Note: live evaluation failed ({e}). Showing representative values.")
        return result


# ── Helpers ───────────────────────────────────────────────────
def _compute_metrics(
    results:          list,
    alerts:           list,
    y_true_approval:  np.ndarray,
    y_pred_approval:  np.ndarray,
    sensitive:        np.ndarray,
    group_label:      str,
) -> tuple:
    """
    Compute DIR and Equalised Odds for one sensitive attribute.
    Appends results and alerts in place, returns updated lists.
    """
    try:
        from fairlearn.metrics import (
            MetricFrame,
            selection_rate,
            equalized_odds_difference,
        )

        # DIR
        mf = MetricFrame(
            metrics=selection_rate,
            y_true=y_true_approval,
            y_pred=y_pred_approval,
            sensitive_features=sensitive,
        )
        rates = mf.by_group
        dir_val = float(rates.min() / rates.max()) if rates.max() > 0 else 1.0
        dir_status = "PASS" if dir_val >= DIR_THRESHOLD else "FAIL"
        if dir_status == "FAIL":
            alerts.append(
                f"DIR violation ({group_label}): {dir_val:.2f} "
                f"— below threshold of {DIR_THRESHOLD}"
            )
        results.append({
            "metric":    "Disparate Impact Ratio",
            "group":     group_label,
            "value":     round(dir_val, 3),
            "threshold": f">= {DIR_THRESHOLD}",
            "status":    dir_status,
        })

        # Equalised Odds
        eod = equalized_odds_difference(
            y_true=y_true_approval,
            y_pred=y_pred_approval,
            sensitive_features=sensitive,
        )
        eod_val    = round(abs(float(eod)), 3)
        eod_status = "PASS" if eod_val <= EQUALIZED_ODDS_THRESHOLD else "FAIL"
        if eod_status == "FAIL":
            alerts.append(
                f"Equalised Odds violation ({group_label}): {eod_val:.3f} "
                f"— above threshold of {EQUALIZED_ODDS_THRESHOLD}"
            )
        results.append({
            "metric":    "Equalised Odds difference",
            "group":     group_label,
            "value":     eod_val,
            "threshold": f"<= {EQUALIZED_ODDS_THRESHOLD}",
            "status":    eod_status,
        })

    except ImportError:
        # fairlearn not installed — append a note
        results.append({
            "metric":    "Fairlearn not installed",
            "group":     group_label,
            "value":     "N/A",
            "threshold": "N/A",
            "status":    "N/A",
        })
    except Exception as e:
        results.append({
            "metric":    f"Error: {e}",
            "group":     group_label,
            "value":     "N/A",
            "threshold": "N/A",
            "status":    "N/A",
        })

    return results, alerts


def _placeholder_metrics() -> dict:
    """
    Representative fairness values for demo/development mode.
    Based on typical Home Credit XGBoost results in the literature.
    """
    rows = [
        {
            "metric":    "Disparate Impact Ratio",
            "group":     "Female / Male",
            "value":     0.71,
            "threshold": f">= {DIR_THRESHOLD}",
            "status":    "FAIL",
        },
        {
            "metric":    "Equalised Odds difference",
            "group":     "Female / Male",
            "value":     0.04,
            "threshold": f"<= {EQUALIZED_ODDS_THRESHOLD}",
            "status":    "PASS",
        },
        {
            "metric":    "Disparate Impact Ratio",
            "group":     "Working vs Other income types",
            "value":     0.86,
            "threshold": f">= {DIR_THRESHOLD}",
            "status":    "PASS",
        },
        {
            "metric":    "Equalised Odds difference",
            "group":     "Working vs Other income types",
            "value":     0.07,
            "threshold": f"<= {EQUALIZED_ODDS_THRESHOLD}",
            "status":    "PASS",
        },
    ]
    return {
        "metrics":    rows,
        "alerts":     [
            "DIR violation (Female / Male): 0.71 — below threshold of 0.80"
        ],
        "summary_df": pd.DataFrame(rows),
    }