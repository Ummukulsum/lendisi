# ============================================================
# explainability/shap_explainer.py
#
# Implements SHAP explanations using TreeSHAP.
# Covers Objective 2: "SHAP for localised feature-level attribution"
#
# TWO EXPLANATION TYPES
#   explain_local()   Why was THIS specific prediction made?
#                     Called from applicant_form.py after every prediction.
#                     Input: input_processed (np.ndarray from predict())
#
#   explain_global()  Which features matter most across all predictions?
#                     Called from analyst_view.py for the global SHAP tab.
#                     Input: X_test_processed (saved during training)
#
# WHY TREESHAP?
#   TreeSHAP computes exact Shapley values for tree-based models
#   (including XGBoost) in polynomial time — no sampling approximation.
#   Theoretically grounded in cooperative game theory (Lundberg & Lee, 2017).
#   Shown to outperform LIME in stability (Gramegna & Giudici, 2021).
# ============================================================

import os
import numpy as np
import joblib
import shap
import plotly.graph_objects as go
import streamlit as st

# Where model artefacts live
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")


# ── Cached explainer ──────────────────────────────────────────
def _get_approval_explainer():
    """TreeSHAP explainer for the approval model (approval_model.json)."""
    model_path = os.path.join(MODEL_DIR, "approval_model.json")
    if not os.path.exists(model_path):
        raise FileNotFoundError("approval_model.json not found. Run model/train_approval_model.py.")
    return _build_explainer(model_path, os.path.getmtime(model_path))


def _get_explainer():
    """
    The TreeSHAP explainer for the CURRENT model file.

    The model file's modification time is part of the cache key: without
    it, a Streamlit server that stayed running while the model was
    retrained kept explaining the OLD model, whose feature count no longer
    matched — and every explanation silently failed.

    xgb_model.json is preferred, as in model/predict.py. Unpickling
    xgb_model.pkl failed on Windows with "input stream corrupted", so the
    pickle is only a fallback.
    """
    for name in ("xgb_model.json", "xgb_model.pkl"):
        model_path = os.path.join(MODEL_DIR, name)
        if os.path.exists(model_path):
            return _build_explainer(model_path, os.path.getmtime(model_path))
    raise FileNotFoundError(
        "xgb_model.json / xgb_model.pkl not found. "
        "Run model/train_model.py first."
    )


class XGBNativeTreeSHAP:
    """
    TreeSHAP values computed by XGBoost itself (pred_contribs=True).

    Same algorithm and same numbers as shap.TreeExplainer on an XGBoost
    model (Lundberg et al., 2020), in log-odds for class 1. Used as a
    fallback because some shap/xgboost version pairs cannot read the
    model's base_score (error: could not convert string to float:
    '[3.1636265E-1]'), which left the explanation empty.
    """

    def __init__(self, model):
        self.booster = model.get_booster() if hasattr(model, "get_booster") else model
        self.expected_value = None

    def shap_values(self, X):
        import xgboost as xgb
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
        dm = xgb.DMatrix(X, feature_names=self.booster.feature_names)
        contribs = self.booster.predict(dm, pred_contribs=True)
        self.expected_value = float(contribs[0, -1])    # bias column = base value
        return contribs[:, :-1]


def make_tree_explainer(model):
    """shap.TreeExplainer when it can read the model, else XGBoost's own TreeSHAP."""
    try:
        return shap.TreeExplainer(model)
    except Exception:
        return XGBNativeTreeSHAP(model)


@st.cache_resource(max_entries=2)
def _build_explainer(model_path: str, mtime: float):
    """Load the model from disk and wrap it in a TreeSHAP explainer (cached)."""
    if model_path.endswith(".json"):
        from xgboost import XGBClassifier
        model = XGBClassifier()
        model.load_model(model_path)
    else:
        model = joblib.load(model_path)
    return make_tree_explainer(model)


def _load_feature_names(filename: str = "feature_names.pkl") -> list:
    """
    Load the ordered feature name list from feature_names.pkl
    (or approval_features.pkl for the approval model).
    Handles both the new dict format and the old plain-list format.
    """
    path = os.path.join(MODEL_DIR, filename)
    if not os.path.exists(path):
        return []
    data = joblib.load(path)
    if isinstance(data, dict):
        return data.get("all_features", [])
    return data   # old plain-list format


CREDIT_HISTORY_FEATURES = {"EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_MEAN"}
LATE_PAYMENTS_LABEL = "Late payments (CCRIS/CTOS)"


def _readable(name: str) -> str:
    """
    Convert a raw dataset column name to a plain-English label
    suitable for display to non-technical applicants.
    """
    label_map = {
        "DAYS_BIRTH"                 : "Age",
        "DAYS_EMPLOYED"              : "Employment duration",
        "DAYS_REGISTRATION"          : "Registration age",
        "DAYS_ID_PUBLISH"            : "ID document age",
        "EXT_SOURCE_1"               : "External credit score 1",
        "EXT_SOURCE_2"               : "External credit score 2",
        "EXT_SOURCE_3"               : "External credit score 3",
        "EXT_SOURCE_MEAN"            : "Average credit score",
        "CNT_FAM_MEMBERS"            : "Family size",
        "CNT_CHILDREN"               : "Number of dependants",   # the form's wording
        "REGION_POPULATION_RELATIVE" : "Region population density",
        "OBS_30_CNT_SOCIAL_CIRCLE"   : "Social circle observations",
        "DEF_30_CNT_SOCIAL_CIRCLE"   : "Social circle defaults",
        "AMT_REQ_CREDIT_BUREAU_YEAR" : "Credit enquiries (yearly)",
        "AMT_REQ_CREDIT_BUREAU_MON"  : "Credit enquiries (monthly)",
        "REGION_RATING_CLIENT"       : "Region credit rating",
        "REGION_RATING_CLIENT_W_CITY": "City credit rating",
        "HOUR_APPR_PROCESS_START"    : "Application hour",
        "DEBT_INCOME_RATIO"          : "Debt-to-income ratio",
        "INSTAL_INCOME_RATIO"        : "Instalment-to-income ratio",
        "TERM_MONTHS"                : "Repayment period",
        "IS_REVOLVING"               : "Credit card / revolving credit",
        "LOAN_INCOME_RATIO"          : "Loan-to-income ratio",
        "ANNUITY_CREDIT_RATIO"       : "Repayment speed (instalment ÷ loan)",
        "AGE_YEARS"                  : "Age (years)",
        "YEARS_EMPLOYED"             : "Years employed",
        "NAME_INCOME_TYPE"           : "Employment type",
        "NAME_EDUCATION_TYPE"        : "Education level",
        "NAME_FAMILY_STATUS"         : "Family status",
        "NAME_HOUSING_TYPE"          : "Housing type",
        "OCCUPATION_TYPE"            : "Occupation",
        "NAME_CONTRACT_TYPE"         : "Contract type",
        "FLAG_OWN_CAR"               : "Car ownership",
        "FLAG_OWN_REALTY"            : "Property ownership",
        "ORGANIZATION_TYPE"          : "Organisation type",
        "WEEKDAY_APPR_PROCESS_START" : "Application weekday",
        LATE_PAYMENTS_LABEL          : LATE_PAYMENTS_LABEL,
    }
    return label_map.get(name, name.replace("_", " ").title())


# ── Local SHAP ────────────────────────────────────────────────
def explain_local(input_processed: np.ndarray, model: str = "repayment") -> dict:
    """
    Compute SHAP values for a single prediction.
    Answers: "Why was THIS specific decision made?"

    Called from ui/applicant_form.py immediately after predict().
    The result is stored in st.session_state and displayed in
    ui/result_view.py.

    Parameters
    ----------
    input_processed : np.ndarray of shape (1, n_features)
                      The preprocessed applicant data from predict()
                      — result["input_processed"] for the repayment
                      model, result["approval_processed"] for the
                      approval model
    model           : "repayment" or "approval". Both models predict the
                      bad outcome (default / refusal) as class 1, so the
                      same sign handling applies to each.

    Returns
    -------
    dict with keys:
        shap_values   : list of (readable_feature_name, float) tuples
                        sorted by absolute value descending (top 10)
        plain_summary : str — one plain-English sentence for non-technical users
        top_positive  : (name, value) — feature that helped the most
        top_negative  : (name, value) — feature that hurt the most
    """
    try:
        if model == "approval":
            explainer     = _get_approval_explainer()
            feature_names = _load_feature_names("approval_features.pkl")
        else:
            explainer     = _get_explainer()
            feature_names = _load_feature_names()

        # Compute SHAP values
        # shap_values is either:
        #   list of 2 arrays  (binary classification with some versions)
        #   single 2D array   (newer shap versions)
        raw = explainer.shap_values(input_processed)

        ev = np.ravel(explainer.expected_value)
        if isinstance(raw, list):
            # Index [0] = SHAP for class 0 (approved/repaid)
            # We explain the approval class so positive = good for applicant
            vals = raw[0][0]
            base_logit = float(ev[0])
        else:
            # Newer shap versions return a single combined array oriented
            # toward XGBoost's native positive class, which in this dataset
            # is TARGET=1 (DEFAULT), not approval. Verified directly: for
            # a range of profiles, 1 - sigmoid(expected_value + raw[0].sum())
            # exactly reconstructs the real approval probability, while
            # sigmoid(expected_value + raw[0].sum()) (no negation) gives
            # the DEFAULT probability instead. Without negating here, every
            # sign shown on the chart is inverted: features colored green
            # ("helped approval") were actually increasing default risk,
            # and vice versa. Negate so positive consistently means
            # "helped approval" in both branches.
            vals = -raw[0]
            base_logit = -float(ev[0])

        # ── Approval-point view (result screen waterfall) ──
        # TreeSHAP values are log-odds. Convert them to approval
        # probability so they read as "points out of 100" and add up:
        #   base = sigmoid(base_logit)            average applicant
        #   p    = sigmoid(base_logit + sum(vals)) this applicant
        # Each feature gets vals_i × k, where k is the slope of the
        # sigmoid between those two points, so sum(vals × k) = p − base
        # exactly and every sign matches the log-odds explanation.
        total = float(np.sum(vals))
        base_p = float(1 / (1 + np.exp(-base_logit)))
        p = float(1 / (1 + np.exp(-(base_logit + total))))
        k = (p - base_p) / total if abs(total) > 1e-9 else p * (1 - p)
        prob_vals = np.asarray(vals, dtype=float) * k

        # Pair feature names with SHAP values
        if feature_names and len(feature_names) == len(vals):
            pairs = list(zip(feature_names, vals.tolist()))
        else:
            # Fallback if feature names don't line up
            pairs = [(f"Feature {i}", float(v)) for i, v in enumerate(vals)]

        # The four bureau-score features all come from one answer, the
        # late-payments question (model/predict.CREDIT_HISTORY_OPTIONS), so
        # show them as one plain-language bar, as the car chart does.
        # SHAP values are additive, so the group's value is their sum.
        # (UAT defect D-02, 2026-12-01)
        prob_vals = np.asarray(prob_vals, dtype=float)
        idx = [i for i, (f, _) in enumerate(pairs) if f in CREDIT_HISTORY_FEATURES]
        if idx:
            keep = [i for i in range(len(pairs)) if i not in idx]
            pairs = [pairs[i] for i in keep] + [(LATE_PAYMENTS_LABEL, float(sum(pairs[i][1] for i in idx)))]
            prob_vals = np.append(prob_vals[keep], prob_vals[idx].sum())

        # Sort by absolute impact (most influential first)
        pairs_sorted = sorted(pairs, key=lambda x: abs(x[1]), reverse=True)

        # Convert to readable labels, keep top 10
        readable_pairs = [(_readable(f), float(v)) for f, v in pairs_sorted[:10]]

        # Same top 10 in approval probability, plus the remainder so
        # base_value + sum(shap_values_prob) = approval probability
        names = [f for f, _ in pairs]
        prob_by_name = dict(zip(names, prob_vals.tolist()))
        prob_pairs = [(_readable(f), float(prob_by_name[f])) for f, _ in pairs_sorted[:10]]
        rest = float(sum(prob_by_name[f] for f, _ in pairs_sorted[10:]))
        if pairs_sorted[10:]:
            prob_pairs.append(("Other factors", rest))

        positives = [(f, v) for f, v in readable_pairs if v > 0]
        negatives = [(f, v) for f, v in readable_pairs if v < 0]

        top_pos = positives[0] if positives else ("your profile", 0.0)
        top_neg = negatives[0] if negatives else (None, 0.0)

        # Plain-English summary — shown above the chart for non-technical users
        if top_neg[0]:
            summary = (
                f"The biggest concern is your **{top_neg[0].lower()}**, "
                f"which reduced your approval probability the most. "
                f"Your **{top_pos[0].lower()}** is a positive signal."
            )
        else:
            summary = (
                f"Your profile shows strong positive signals, led by "
                f"your **{top_pos[0].lower()}**."
            )

        return {
            "shap_values":      readable_pairs,
            "shap_values_prob": prob_pairs,   # approval probability units
            "base_value":       base_p,       # average applicant's approval probability
            "plain_summary":    summary,
            "top_positive":     top_pos,
            "top_negative":     top_neg,
        }

    except Exception as e:
        # Return safe fallback so the app never crashes on SHAP errors
        return {
            "shap_values":   [],
            "plain_summary": f"Explanation unavailable: {e}",
            "top_positive":  ("unknown", 0.0),
            "top_negative":  ("unknown", 0.0),
        }


# ── Global SHAP ───────────────────────────────────────────────
def explain_global() -> dict:
    """
    Compute mean absolute SHAP values across the test set.
    Answers: "Which features drive the model's decisions overall?"

    Called from ui/analyst_view.py for the Global SHAP tab.

    Returns
    -------
    dict with key:
        feature_importance : list of (readable_name, mean_abs_shap) tuples
                             sorted descending, top 10
    """
    try:
        explainer     = _get_explainer()
        feature_names = _load_feature_names()

        # Load the processed test set saved during training
        test_path = os.path.join(MODEL_DIR, "X_test_processed.pkl")
        if not os.path.exists(test_path):
            raise FileNotFoundError("X_test_processed.pkl not found")

        X_test_proc = joblib.load(test_path)

        # Subsample for speed (500 rows is statistically representative)
        n = min(500, len(X_test_proc))
        idx = np.random.choice(len(X_test_proc), size=n, replace=False)
        X_sample = X_test_proc[idx]

        raw = explainer.shap_values(X_sample)
        vals_matrix = np.abs(raw[0] if isinstance(raw, list) else raw)
        mean_abs    = vals_matrix.mean(axis=0)

        if feature_names and len(feature_names) == len(mean_abs):
            pairs = [(_readable(f), float(v))
                     for f, v in zip(feature_names, mean_abs)]
        else:
            pairs = [(f"Feature {i}", float(v))
                     for i, v in enumerate(mean_abs)]

        pairs_sorted = sorted(pairs, key=lambda x: x[1], reverse=True)
        return {"feature_importance": pairs_sorted[:10]}

    except Exception:
        # Placeholder values from Misheva et al. (2021) and Bücker et al. (2022)
        # Used when test set files are not available
        return {
            "placeholder": True,
            "feature_importance": [
                ("Average credit score",    0.182),
                ("External credit score 2", 0.161),
                ("Debt-to-income ratio",    0.134),
                ("Monthly repayment",       0.118),
                ("Loan amount",             0.096),
                ("Monthly income",          0.081),
                ("Age (years)",             0.073),
                ("Years employed",          0.062),
                ("Region population",       0.044),
                ("Employment type",         0.038),
            ]
        }


# ── Plotly chart ──────────────────────────────────────────────
def plot_shap_bars(shap_values: list, title: str = "Feature contributions") -> go.Figure:
    """
    Render a horizontal bar chart of SHAP values using Plotly.
    Green = positive (helped approval), Red = negative (hurt approval).

    Parameters
    ----------
    shap_values : list of (feature_name, shap_value) tuples
    title       : chart title string

    Returns
    -------
    plotly Figure — pass directly to st.plotly_chart()
    """
    if not shap_values:
        return go.Figure()

    features = [f for f, _ in shap_values]
    values   = [v for _, v in shap_values]
    colors   = ["#2ECC71" if v >= 0 else "#E05252" for v in values]

    fig = go.Figure(go.Bar(
        x=values,
        y=features,
        orientation="h",
        marker_color=colors,
        text=[f"{v:+.3f}" for v in values],
        textposition="inside",
        insidetextanchor="end",
        textfont=dict(color="#0B1626", size=11, family="Schibsted Grotesk, sans-serif"),
    ))

    # Pad the x-axis range a little so bars don't sit flush against the
    # plot edge — purely cosmetic now that labels render inside the bars.
    max_abs = max(abs(v) for v in values) if values else 1.0
    pad = max_abs * 0.15

    fig.update_layout(
        title=dict(text=title, font=dict(color="#F7F9FC", size=13)),
        xaxis=dict(
            title="SHAP value (impact on approval probability)",
            color="#5A7090",
            gridcolor="rgba(255,255,255,0.05)",
            zeroline=True,
            zerolinecolor="rgba(255,255,255,0.25)",
            range=[min(values + [0]) - pad, max(values + [0]) + pad],
        ),
        yaxis=dict(color="#A8B8CC", autorange="reversed"),
        plot_bgcolor="#1A2D45",
        paper_bgcolor="#1A2D45",
        font=dict(family="Schibsted Grotesk, sans-serif", color="#A8B8CC"),
        height=max(300, len(shap_values) * 40),
        margin=dict(l=10, r=20, t=40, b=40),
    )

    return fig