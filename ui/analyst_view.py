# ============================================================
# ui/analyst_view.py — Screen 6: Analyst / Researcher dashboard
#
# Four tabs:
#   1. Model performance  — accuracy, F1, precision, recall, ROC-AUC
#   2. Fairness metrics   — DIR + Equalised Odds via Fairlearn
#   3. Global SHAP        — mean |SHAP| across test set
#   4. Test-Set Audit     — pick any held-out Home Credit record from
#                           X_test.csv (not a Lendisi applicant) and see
#                           the repayment model's decision, the real
#                           outcome and local SHAP
#   5. Live monitoring    — every logged decision (audit log),
#                           running DIR, fairness alerts, CSV export,
#                           filtered by product
#
# Car (hire purchase) and credit card sections live in
# ui/analyst_products.py.
#
# Access needs the analyst passcode (ANALYST_PASSCODE in
# .streamlit/secrets.toml or the environment).
#
# If the model files are missing, the performance and SHAP tabs say so
# instead of showing invented numbers.
# ============================================================

import hmac
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.theme import style_fig, chart_colour, CHART
from ui import analyst_products as products

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")


def _expected_passcode():
    try:
        code = st.secrets.get("ANALYST_PASSCODE")
    except Exception:          # no secrets.toml at all
        code = None
    return code or os.environ.get("ANALYST_PASSCODE")


def _passcode_gate() -> bool:
    """True once this session has entered the analyst passcode."""
    if st.session_state.get("analyst_ok"):
        return True
    if st.session_state.pop("analyst_loading", False):
        from ui.theme import loading_screen
        loading_screen("Opening the analyst dashboard")
    from ui.theme import page_head
    with page_head():
        st.markdown('<div class="ln-hero"><div><h1 class="ln-headline">Analyst Access</h1>'
                    '<p class="ln-sub">The dashboard is for staff only. Enter the analyst passcode to continue.</p>'
                    '</div></div>', unsafe_allow_html=True)
    expected = _expected_passcode()
    if not expected:
        st.error(
            "No analyst passcode is set. Add a line like\n\n"
            "`ANALYST_PASSCODE = \"choose-a-passcode\"`\n\n"
            "to `.streamlit/secrets.toml` (or the Secrets box on Streamlit Cloud), "
            "then restart the app."
        )
        return False
    with st.form("analyst_login"):
        entered = st.text_input("Passcode", type="password")
        ok = st.form_submit_button("Open dashboard", type="primary")
    if ok:
        # Constant-time comparison, so timing does not leak the passcode
        if hmac.compare_digest(entered.encode(), str(expected).encode()):
            st.session_state.analyst_ok = True
            st.rerun()
        st.error("Incorrect passcode.")
    return False


# The Model performance tab shows one of these at a time (no long scroll)
PERF_SECTIONS = ["v2 models (active)", "Approval model v1", "Repayment model v1", "Cost of errors",
                 "Data & training", "Car financing", "Credit cards", "Business (MSME)"]

_PILL_ICON = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
              'aria-hidden="true"><path d="M3 20h18M6 20v-6M11 20V8M16 20v-9M21 20V5"/></svg>')


def _v2_test_aucs() -> dict:
    """v2 test-set ROC-AUCs, read from the one-time test outputs (model/v2/test/), never re-scored.
    A file that is missing leaves its entry blank rather than falling back to v1 figures."""
    import csv, json
    out, base = {}, os.path.join(MODEL_DIR, "v2")
    try:
        with open(os.path.join(base, "test", "approval_v2_test_results.csv"), encoding="utf-8") as fh:
            rows = {r["set"]: r for r in csv.DictReader(fh)}
        out["approval_cash"] = float(rows["cash_D"]["roc_auc"])
        out["approval_card"] = float(rows["card_D"]["roc_auc"])
    except Exception:
        pass
    try:
        with open(os.path.join(base, "test", "repay_v2_test_summary.json"), encoding="utf-8") as fh:
            out["repayment"] = float(json.load(fh)["models"]["D1"]["roc_auc"])
    except Exception:
        pass
    try:
        from model.predict_msme import load_bundle
        out["msme"] = load_bundle("v2")[1]["metrics"]["roc_auc"]
    except Exception:
        pass
    try:                       # car financing still uses the v1 repayment model
        from model.predict_car import _repayment_metrics
        out["car_repayment"] = _repayment_metrics().get("roc_auc")
    except Exception:
        pass
    return out


# v2 header rows: (key, model, what it predicts, used for)
DASH_MODELS_V2 = [
    ("approval_cash", "Approval v2, cash loans", "Would past lenders have approved a similar application?",
     "Personal financing (sets the result, with the DSR limit)"),
    ("approval_card", "Approval v2, credit cards", "Would past lenders have approved a similar card application?",
     "Credit cards (sets the result, with the BNM rules and DSR)"),
    ("repayment", "Repayment v2", "If granted, how likely is repayment difficulty?",
     "Personal financing, credit cards (advice only)"),
    ("msme", "Business (MSME) v2", "Will the company fail within three years?", "Business financing"),
    ("car_repayment", "Repayment v1 (car)", "Will the borrower keep up repayments?", "Car financing"),
]


def _model_aucs() -> dict:
    """Each model's test-set ROC-AUC, from what is stored with it (no re-scoring here)."""
    out = {}
    try:
        from model.predict import load_approval_model
        out["approval"] = load_approval_model()["metrics"]["roc_auc"]
    except Exception:
        pass
    try:
        from model.predict_car import _repayment_metrics
        out["repayment"] = _repayment_metrics().get("roc_auc")
    except Exception:
        pass
    try:
        from model.predict_msme import load_bundle
        out["msme"] = load_bundle()[1]["metrics"]["roc_auc"]
    except Exception:
        pass
    return out


# The three models, what each decides, and where it is used (the header table)
DASH_MODELS = [
    ("approval", "Approval model", "Would a lender accept the application?", "Personal financing, credit cards"),
    ("repayment", "Repayment model", "Will the borrower keep up repayments?",
     "Personal financing, credit cards, car financing"),
    ("msme", "Business (MSME) model", "Will the company fail within three years?", "Business financing"),
]


def _dash_header_html() -> str:
    from model.model_version import is_v2
    v2 = is_v2()
    auc = _v2_test_aucs() if v2 else _model_aucs()
    models = DASH_MODELS_V2 if v2 else DASH_MODELS
    rows = "".join(
        f'<div class="ln-mrow"><b>{name}</b><span>{question}</span><span class="ln-muse">{used}</span>'
        f'<span class="ln-mauc">{"" if auc.get(key) is None else f"{auc[key]:.2f}"}</span></div>'
        for key, name, question, used in models)
    return ('<div class="ln-dash-head">'
            f'<span class="ln-dash-pill">{_PILL_ICON}Analyst view</span>'
            '<h1 class="ln-headline">Model Overview &amp; Fairness Dashboard</h1>'
            + ('<p class="ln-sub">Lendisi runs its v2 models. Here you can see how well each one performs, '
               'whether it treats groups of applicants fairly, and every result applicants have received.</p>'
               if v2 else
               '<p class="ln-sub">Three models sit behind every check Lendisi runs. Here you can see how well each '
               'one performs, whether it treats groups of applicants fairly, and every result applicants have received.</p>')
            + '<div class="ln-mtable" role="table" aria-label="The models">'
            '<div class="ln-mrow ln-mhead" role="row"><span>Model</span><span>What it predicts</span>'
            '<span>Used for</span><span class="ln-mauc">Test AUC</span></div>'
            f'{rows}</div>'
            '<p class="ln-mfoot">Explanations use TreeSHAP. Fairness is measured with Fairlearn '
            '(disparate impact and equalised odds).'
            + (' Test AUC: the held-out test partition, evaluated once after each model was frozen. '
               'The business test result is exploratory (its test ranking was seen before selection). '
               'Car financing still uses the v1 repayment model.' if v2 else '')
            + '</p></div>')


DASH_CSS = """
<style>
.ln-dash-pill { display: inline-flex; align-items: center; gap: 10px; padding: 8px 16px 8px 13px; border-radius: 999px;
  background: var(--ln-pale); color: var(--ln-ink); font-size: 14.5px; font-weight: 600; margin: 0 0 22px; }
.ln-dash-pill svg { width: 20px; height: 20px; }
.ln-dash-head .ln-headline [data-testid="stHeaderActionElements"] { display: none; }
.ln-dash-head .ln-sub { max-width: 760px; }
/* the three models: a ruled table, not cards */
.ln-mtable { margin: 28px 0 0; border-top: 1.5px solid var(--ln-ink); max-width: 1040px; }
.ln-mrow { display: grid; grid-template-columns: 1.1fr 1.6fr 1.5fr 0.6fr; gap: 20px; align-items: baseline;
  padding: 14px 0; border-bottom: 1px solid var(--ln-rule); font-size: 15px; color: var(--ln-ink); }
.ln-mrow b { font-weight: 700; }
.ln-mrow .ln-muse { color: var(--ln-muted); }
.ln-mrow .ln-mauc { text-align: right; font-weight: 700; font-size: 17px; }
.ln-mhead { padding: 8px 0; font-size: 13px; font-weight: 600; color: var(--ln-muted); }
.ln-mhead .ln-mauc { font-size: 13px; font-weight: 600; }
.ln-mfoot { margin: 10px 0 0 !important; font-size: 13.5px !important; color: var(--ln-muted) !important; }
@media (max-width: 900px) {
  .ln-mrow { grid-template-columns: 1fr auto; gap: 4px 16px; }
  .ln-mrow > span:nth-child(2), .ln-mrow > span:nth-child(3) { grid-column: 1; }
  .ln-mrow .ln-mauc { grid-column: 2; grid-row: 1; }
  .ln-mhead > span:nth-child(2), .ln-mhead > span:nth-child(3) { display: none; }
}
/* the Model performance sections: a row of pills */
.st-key-perf_section { margin: 6px 0 22px; }
.st-key-perf_section button { background: var(--ln-surface) !important; border-color: var(--ln-rule) !important;
  color: var(--ln-ink) !important; }
.st-key-perf_section button p { font-size: 14px !important; font-weight: 600 !important; color: var(--ln-ink) !important; }
.st-key-perf_section button[aria-checked="true"] { background: var(--ln-pale) !important; border-color: var(--ln-accent) !important; }
.st-key-perf_section button:hover { border-color: var(--ln-accent) !important; }
</style>
"""


def render(go_to):
    if not _passcode_gate():
        return

    from ui.theme import page_head
    with page_head():
        st.markdown(DASH_CSS + _dash_header_html(), unsafe_allow_html=True)
    st.divider()

    tabs = st.tabs([
        "Model Performance",
        "Fairness Metrics",
        "Global SHAP",
        "Test-Set Audit",
        "Live Monitoring",
        "Model Card",
    ])

    # ============================================================
    # TAB 1: MODEL PERFORMANCE
    # ============================================================
    with tabs[0]:
        section = st.segmented_control(
            "Section", PERF_SECTIONS, default=PERF_SECTIONS[0], key="perf_section",
            label_visibility="collapsed") or PERF_SECTIONS[0]
        if section == "v2 models (active)":
            _v2_models_section()
        elif section == "Approval model v1":
            _approval_model_section()
        elif section == "Repayment model v1":
            st.markdown("##### Repayment model on the test set")
            st.caption("Will an approved applicant repay? Trained on approved loans only "
                       "(application_train.csv). Second check on the applicant screen.")
            metrics = _load_model_metrics()

            if not metrics:
                st.info("Model files not found in model/. Run `python model/train_model.py` "
                        "to train the model and show its test-set results here.")
            else:
                base = 1 - metrics["default_rate"]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}",
                          help="How well the model ranks defaulters above repayers (0.5 = chance, 1 = perfect). "
                               "Unaffected by the class imbalance or the chosen line.")
                c2.metric("Recall (defaults caught)", f"{metrics['recall']:.1%}")
                c3.metric("F1-score (default)", f"{metrics['f1']:.3f}")
                c4.metric("Precision (default)", f"{metrics['precision']:.3f}",
                          help="Of the applicants the model flags, the share who really defaulted.")

                c5, c6, c7, c8 = st.columns(4)
                c5.metric("Default rate in the test set", f"{metrics['default_rate']:.1%}")
                c6.metric("Accuracy", f"{metrics['accuracy']:.1%}",
                          delta=f"Always-repay baseline {base:.1%}", delta_color="off",
                          help="Meets the 80% target of Objective 1, but read it with the baseline: "
                               f"because only {metrics['default_rate']:.0%} default, predicting that everyone "
                               f"repays scores {base:.0%} while catching no defaults at all.")
                c7.metric("Decision threshold", f"P(default) < {metrics['threshold']:.2f}",
                          help="Chosen on a validation split of the training data (max F1). "
                               "The same value draws the approval line on the applicant screen.")
                c8.metric("Approval rate", f"{metrics['approval_rate']:.1%}")
                st.caption(f"Most applicants repay, so accuracy flatters any model: approving everyone "
                           f"would score {base:.1%}. ROC-AUC, recall and F1 show how well defaults are found. "
                           f"At this line the model catches {metrics['recall']:.0%} of defaults, against none "
                           "for approving everyone. See Cost of errors for what each kind of mistake costs.")
        elif section == "Cost of errors":
            _cost_of_errors_section()
        elif section == "Data & training":
            info = _load_training_info()
            st.markdown("##### Dataset & training configuration")
            ca, cb = st.columns(2)
            with ca:
                st.markdown(f"""
- **Dataset:** Home Credit Default Risk (Kaggle)
- **Sample:** {info.get('n_sample', 150_000):,} records (stratified)
- **Features:** {len(info.get('all_features', [])) or 33} model inputs ({len(info.get('engineered', [])) or 6} engineered)
- **Money amounts:** ratios only (debt-to-income, loan-to-income, instalment-to-loan)
- **Gender:** not a model input; used for fairness measurement only
- **Class imbalance:** no resampling or weighting; threshold tuned on validation data
- **Applicant app adds:** a DSR cap of 60% on net income (DSR basis: BNM Financial Stability Review 1H 2024; 60%: PIDM, 2022, as BNM sets no limit) and a self-reported credit-history question (mapped to bureau-score percentiles)
- **Split:** 80% train / 20% test (stratified)
                """)
            with cb:
                st.markdown("""
- **Algorithm:** XGBoost (XGBClassifier)
- **n_estimators:** 800
- **max_depth:** 6
- **learning_rate:** 0.03
- **Validation:** 5-fold cross-validation (ROC-AUC)
- **Monotone constraints:** debt-to-income, loan-to-income, bureau scores
- **eval_metric:** AUC
                """)

            st.caption("Every decision the applicant screen makes is logged anonymously. "
                       "See the Live Monitoring tab.")
        elif section == "Car financing":
            products.car_model_section()
        elif section == "Credit cards":
            products.card_section()
        else:
            _msme_model_section()

    # ============================================================
    # TAB 2: FAIRNESS METRICS
    # ============================================================
    with tabs[1]:
        from model.model_version import is_v2 as _is_v2
        _v2 = _is_v2()
        if _v2:
            _v2_fairness_section()
            st.divider()
            st.markdown("##### Repayment v1, used for car financing: fairness on its test set")
        else:
            st.markdown("##### Fairness on the test set (Fairlearn)")
        st.caption(
            "Audited on the held-out test set across demographic subgroups, with session-level "
            "prediction logging approximating live monitoring."
        )

        fairness = _load_fairness_metrics()

        for alert in fairness.get("alerts", []):
            st.error(alert)

        for alert in st.session_state.get("fairness_alerts", [])[-3:]:
            st.warning(f"Live session: {alert}")

        st.divider()

        df_m = fairness.get("summary_df", pd.DataFrame())
        if not df_m.empty:
            if _v2:   # v2 wording: a position against a reference point, not a verdict
                df_m = df_m.assign(status=df_m["status"].map({"PASS": "within", "FAIL": "outside"}).fillna(df_m["status"]))
            def _colour_status(val):
                if val in ("FAIL", "outside"): return "color: " + chart_colour("bad") + "; font-weight: 600"
                if val in ("PASS", "within"): return "color: " + chart_colour("good") + "; font-weight: 600"
                return ""
            st.dataframe(
                df_m.style.map(_colour_status, subset=["status"]),
                width="stretch",
                hide_index=True,
            )

        st.divider()
        from fairness.fairness_evaluator import (DIR_THRESHOLD as _DIR, EQUALIZED_ODDS_THRESHOLD as _EOD,
                                                 DIR_SOURCE, EOD_SOURCE)
        st.caption(f"Pass marks: DIR of at least {_DIR:.2f} and EOD of at most {_EOD:.2f}. Both are borrowed "
                   "reference thresholds: Bank Negara Malaysia and the AICB AI Governance Framework set no "
                   "numeric fairness limit. Sources are under About these metrics.")
        with st.expander("About these metrics"):
            st.markdown(f"""
**Disparate Impact Ratio (DIR)**
Approval rate of the less-favoured group divided by that of the more-favoured group.
Pass mark: at least {_DIR:.2f}. Source: {DIR_SOURCE}.
A DIR below {_DIR:.2f} means one group is approved at a noticeably lower rate.

**Equalised Odds Difference (EOD)**
The larger of the gaps in true-positive and false-positive rates between groups.
Pass mark: at most {_EOD:.2f}. Source: {EOD_SOURCE}.

**Which groups.** The approval model is
compared by gender and across its employment types; the repayment model by gender and as Working
against every other employment type; the business model as smaller against larger firms; the car
check by age band (below).

**Scope.** These figures come from the held-out test sets, where the real outcome is known.
Live Monitoring can only track DIR, because repayment outcomes are not known when a decision is made.
            """)

        st.divider()
        products.car_fairness_section()

    # ============================================================
    # TAB 3: GLOBAL SHAP
    # ============================================================
    with tabs[2]:
        if _v2:
            _v2_global_shap_section()
            st.divider()
            st.markdown("##### Repayment v1, used for car financing: which features matter most")
        else:
            st.markdown("##### Which features matter most (mean |SHAP| on the test set)")
        st.caption("Monitor which features influence the model's decisions most overall.")

        importance = _load_global_shap()
        if not importance:
            st.info("Global SHAP needs the trained model and model/X_test_processed.pkl. "
                    "Run `python model/train_model.py` first.")
        else:
            features_g = [f for f, _ in importance]
            values_g   = [v for _, v in importance]

            fig = go.Figure(go.Bar(
                x=values_g, y=features_g,
                orientation="h",
                marker_color=CHART["brand"],
                text=[f"{v:.3f}" for v in values_g],
                textposition="outside",
                textfont=dict(color=CHART["ink"], size=11),
            ))
            fig.update_layout(
                xaxis=dict(
                    title="Mean |SHAP value|",
                    color="#5D6B62",
                    gridcolor="rgba(20,83,45,0.08)",
                ),
                yaxis=dict(color=CHART["ink"], autorange="reversed"),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Schibsted Grotesk, sans-serif", color=CHART["ink"]),
                height=420,
                margin=dict(l=10, r=80, t=20, b=40),
            )
            st.plotly_chart(style_fig(fig), width="stretch")
            st.info(
                "Global SHAP = mean absolute SHAP value across all test-set predictions. "
                "Generated using TreeSHAP (Lundberg & Lee, 2017). "
                "EXT_SOURCE scores are external credit bureau signals, the strongest "
                "predictors in the Home Credit dataset (Misheva et al., 2021; Bücker et al., 2022)."
            )

    # ============================================================
    # TAB 4: CASE EXPLORER
    # Live rows from X_test.csv — analyst picks any real case.
    # ============================================================
    with tabs[3]:
        st.markdown("##### Audit a Test-Set Case" + (" (repayment v1, used for car financing)" if _v2 else ""))
        st.caption(
            "These are Home Credit records held back from training, not people who applied on Lendisi. "
            "Each has a known outcome, so you can see where the repayment model was right or wrong, "
            "and the local SHAP explanation of why."
        )

        x_path = os.path.join(MODEL_DIR, "X_test.csv")
        y_path = os.path.join(MODEL_DIR, "y_test.csv")

        if not os.path.exists(x_path) or not os.path.exists(y_path):
            # ── Fallback: pre-loaded demo cases ──────────────────
            st.info(
                "X_test.csv not found in model/, so demo cases are shown. "
                "Download X_test.csv and y_test.csv from Colab and place "
                "them in the model/ folder to explore real test cases."
            )
            _render_demo_cases()
        else:
            # ── Live case explorer ────────────────────────────────
            _render_live_cases(x_path, y_path)

    # ============================================================
    # TAB 5: LIVE MONITORING
    # ============================================================
    with tabs[4]:
        _live_monitoring()

    with tabs[5]:
        _model_card_tab()


# ============================================================
# LIVE CASE EXPLORER
# Loads real rows from X_test.csv and runs prediction + SHAP
# ============================================================
def _render_live_cases(x_path: str, y_path: str):
    """
    Let the analyst pick any row from the real test set.
    Runs the full prediction + SHAP pipeline on the selected row
    and displays the result — same as what a real applicant sees,
    but the analyst controls which case they're inspecting.
    """
    import joblib

    # Load test set
    X_test = pd.read_csv(x_path)
    y_test = pd.read_csv(y_path).squeeze()

    total = len(X_test)
    st.caption(f"Test set: {total:,} held-out Home Credit records")

    # ── Case selection controls ───────────────────────────────
    col_filter, col_idx = st.columns([2, 1])

    with col_filter:
        filter_by = st.selectbox(
            "Filter by outcome",
            options=["All cases", "Actual defaults (TARGET=1)", "Actual repaid (TARGET=0)"],
            help="Filter the test set to find interesting cases to inspect"
        )

    # Apply filter
    if filter_by == "Actual defaults (TARGET=1)":
        mask = y_test.values == 1
    elif filter_by == "Actual repaid (TARGET=0)":
        mask = y_test.values == 0
    else:
        mask = np.ones(total, dtype=bool)

    filtered_idx = np.where(mask)[0]

    with col_idx:
        row_position = st.number_input(
            f"Test record (0 – {len(filtered_idx)-1})",
            min_value=0,
            max_value=len(filtered_idx) - 1,
            value=0,
            step=1,
            help="Which record from the filtered test set to audit"
        )

    selected_row = int(filtered_idx[row_position])
    actual_label = int(y_test.iloc[selected_row])

    # Show the raw feature values for this case
    with st.expander("View this record's raw feature values"):
        row_df = X_test.iloc[[selected_row]].T.reset_index()
        row_df.columns = ["Feature", "Value"]
        row_df["Value"] = row_df["Value"].map(lambda v: "" if pd.isna(v) else str(v))
        st.dataframe(row_df, width="stretch", hide_index=True)

    st.markdown("---")

    if st.button("Run prediction + SHAP for this case", type="primary"):
        with st.spinner("Running model and SHAP explanation…"):
            try:
                m_path = os.path.join(MODEL_DIR, "xgb_model.json")
                if not os.path.exists(m_path):
                    m_path = os.path.join(MODEL_DIR, "xgb_model.pkl")

                preprocessor = joblib.load(os.path.join(MODEL_DIR, "preprocessor.pkl"))
                feature_info = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))

                if isinstance(feature_info, dict):
                    all_features = feature_info["all_features"]
                else:
                    all_features = feature_info

                # Load model
                if m_path.endswith(".json"):
                    from xgboost import XGBClassifier
                    model = XGBClassifier()
                    model.load_model(m_path)
                else:
                    model = joblib.load(m_path)

                # Preprocess the selected row
                available = [c for c in all_features if c in X_test.columns]
                row_raw   = X_test.iloc[[selected_row]][available]
                row_proc  = preprocessor.transform(row_raw)

                # Predict
                prob_array   = model.predict_proba(row_proc)[0]
                prob_default = float(prob_array[1])

                threshold_path = os.path.join(MODEL_DIR, "threshold.pkl")
                threshold = (
                    joblib.load(threshold_path)
                    if os.path.exists(threshold_path) else 0.30
                )
                approved = prob_default < threshold
                prob_repay = float(prob_array[0])      # the repayment model's chance of repaying

                # Result banner
                actual_str = "Repaid ✓" if actual_label == 0 else "Defaulted ✗"
                model_str  = "Approved" if approved else "Rejected"

                col_res1, col_res2 = st.columns(2)
                with col_res1:
                    if approved:
                        st.success(f"**Model decision: {model_str}**\nChance of repaying: {prob_repay:.1%}")
                    else:
                        st.error(f"**Model decision: {model_str}**\nChance of repaying: {prob_repay:.1%}")
                with col_res2:
                    st.info(f"**Actual outcome:** {actual_str}\n\nTest record {selected_row}")

                # Agreement / disagreement flag
                model_correct = (approved and actual_label == 0) or (not approved and actual_label == 1)
                if model_correct:
                    st.success("✓ Model prediction matches actual outcome")
                else:
                    st.warning(
                        "The model's prediction does not match the actual outcome. "
                        "This misclassification is worth investigating."
                    )

                # SHAP explanation
                st.markdown("##### Local SHAP values for this case")
                st.caption("Why did the model make this decision for this specific applicant?")

                from explainability.shap_explainer import make_tree_explainer
                explainer = make_tree_explainer(model)
                raw_shap  = explainer.shap_values(row_proc)

                if isinstance(raw_shap, list):
                    vals = raw_shap[0][0]
                else:
                    vals = raw_shap[0]

                # Pair with readable feature names
                from explainability.shap_explainer import _readable
                pairs = sorted(
                    [(_readable(f), float(v)) for f, v in zip(available, vals)],
                    key=lambda x: abs(x[1]),
                    reverse=True
                )[:10]

                features_l = [f for f, _ in pairs]
                values_l   = [v for _, v in pairs]
                # Values are in log-odds of default: + raises the risk (red), − lowers it (green)
                colors_l   = [CHART["bad"] if v > 0 else CHART["good"] for v in values_l]

                fig2 = go.Figure(go.Bar(
                    x=values_l, y=features_l,
                    orientation="h",
                    marker_color=colors_l,
                    text=[f"{v:+.3f}" for v in values_l],
                    textposition="outside",
                    textfont=dict(color=CHART["ink"], size=11),
                ))
                fig2.update_layout(
                    title=dict(
                        text=f"Local SHAP for test record {selected_row} ({model_str})",
                        font=dict(color="#17382B", size=13)
                    ),
                    xaxis=dict(
                        title="SHAP value (log-odds of default): + raises the risk, − lowers it",
                        color="#5D6B62",
                        gridcolor="rgba(20,83,45,0.08)",
                        zeroline=True,
                        zerolinecolor="rgba(20,83,45,0.35)",
                    ),
                    yaxis=dict(color=CHART["ink"], autorange="reversed"),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Schibsted Grotesk, sans-serif", color=CHART["ink"]),
                    height=max(300, len(pairs) * 42),
                    margin=dict(l=10, r=90, t=40, b=40),
                )
                st.plotly_chart(style_fig(fig2), width="stretch")

            except Exception as e:
                st.error(f"Error running case analysis: {e}")
                st.exception(e)


# ============================================================
# DEMO CASES — fallback when X_test.csv is not available
# ============================================================
def _render_demo_cases():
    """Pre-loaded example cases shown when test set files are missing."""
    case_options = {
        "High-risk rejection (22% prob, female, self-employed, RM 1,800/mo)": "high_risk",
        "Borderline case (52% prob, male, working, RM 4,200/mo)":             "borderline",
        "Clear approval (88% prob, male, state servant, RM 7,500/mo)":        "approval",
    }
    selected_label = st.selectbox("Select a demo case:", list(case_options.keys()))
    case_key       = case_options[selected_label]
    case           = DEMO_CASES[case_key]

    approved = case["approved"]
    pct      = case["prob"]

    if approved:
        st.success(f"**Approved at {pct}%**: {selected_label}")
    else:
        st.error(f"**Rejected at {pct}%**: {selected_label}")

    shap_vals  = case["shap"]
    features_d = [f for f, _ in shap_vals]
    values_d   = [v for _, v in shap_vals]
    colors_d   = [CHART["good"] if v > 0 else CHART["bad"] for v in values_d]

    fig3 = go.Figure(go.Bar(
        x=values_d, y=features_d,
        orientation="h",
        marker_color=colors_d,
        text=[f"{v:+.3f}" for v in values_d],
        textposition="outside",
        textfont=dict(color=CHART["ink"], size=11),
    ))
    fig3.update_layout(
        title=dict(text="Local SHAP values (demo case)", font=dict(color="#17382B", size=13)),
        xaxis=dict(
            color="#5D6B62",
            gridcolor="rgba(20,83,45,0.08)",
            zeroline=True,
            zerolinecolor="rgba(20,83,45,0.35)",
        ),
        yaxis=dict(color=CHART["ink"], autorange="reversed"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Schibsted Grotesk, sans-serif", color=CHART["ink"]),
        height=340,
        margin=dict(l=10, r=90, t=40, b=40),
    )
    st.plotly_chart(style_fig(fig3), width="stretch")


DEMO_CASES = {
    "high_risk": {
        "approved": False, "prob": 22,
        "shap": [
            ("External credit score 2",  -0.31),
            ("Monthly repayment amount", -0.24),
            ("Total income",             -0.18),
            ("Years employed",           -0.12),
            ("Employment type",          -0.09),
            ("Age",                      +0.05),
        ]
    },
    "borderline": {
        "approved": True, "prob": 52,
        "shap": [
            ("External credit score 3",  +0.14),
            ("Total income",             +0.11),
            ("Monthly repayment amount", -0.10),
            ("Years employed",           +0.08),
            ("External credit score 2",  -0.06),
            ("Employment type",          +0.04),
        ]
    },
    "approval": {
        "approved": True, "prob": 88,
        "shap": [
            ("External credit score 2",  +0.38),
            ("External credit score 3",  +0.29),
            ("Years employed",           +0.21),
            ("Total income",             +0.18),
            ("Age",                      +0.12),
            ("Monthly repayment amount", -0.04),
        ]
    },
}


# ============================================================
# TAB 5: LIVE MONITORING — reads the audit log
# ============================================================
def _live_monitoring():
    st.markdown("##### Every applicant's result, as it is logged")
    st.caption("Anonymous record of each applicant's assessment made on Lendisi.")
    try:
        from storage import audit_log
        from fairness.fairness_evaluator import DIR_THRESHOLD, DIR_SOURCE, MIN_PER_GROUP_FOR_DIR
        df = audit_log.load_predictions()
        alerts = audit_log.load_alerts()
    except Exception as e:
        st.error(f"Audit log could not be read: {e}")
        return

    st.caption(f"Storage: {audit_log.backend()}")

    if df.empty:
        st.info("No decisions logged yet. Run an assessment on the applicant screen.")
        return

    df = products.add_product(df)
    st.markdown("###### Product mix")
    products.product_mix(df)
    choices = ["All products"] + sorted(df["product"].unique())
    pick = st.radio("Show", choices, horizontal=True, key="an_product")
    if pick != "All products":
        df = df[df["product"] == pick].copy()

    # Count by the outcome the applicant was shown, not the stored Approved/Declined:
    # a car "Needs improvement" is stored as Declined (UAT defect D-07)
    df["outcome"] = _outcome_labels(df)
    rule_n = df["rule_failed"].notna().sum() if "rule_failed" in df else 0
    n = len(df)
    cols = st.columns(5)
    cols[0].metric("Decisions logged", f"{n:,}")
    for col, label in zip(cols[1:], ("Eligible", "Needs improvement", "Not eligible", "Cannot be assessed")):
        k = int((df["outcome"] == label).sum())
        col.metric(label, f"{k:,} ({k / n:.0%})")
    c5, c6, c7, _, _ = st.columns(5)
    c5.metric("Failed a model check", f"{df['decline_reason'].isin(['model', 'both']).sum():,}",
              help="Chance of approval below the line, repayment score below the line, (car) "
                   "repayment risk in the Borderline or Unlikely band, or (business) failure risk above "
                   "the limit. Includes Needs improvement results.")
    c6.metric("Failed the DSR check", f"{df['decline_reason'].isin(['dsr', 'both']).sum():,}",
              help="Repayments above the DSR limit (car: above the typical level; business: repayment "
                   "cover below 1.25x).")
    c7.metric("Decided by a rule", f"{rule_n:,}",
              help="BNM card rules, car legal limits and bank-practice rules (and the car "
                   "enquiries flag). The models did not decide these.")

    if pick in ("All products", "Car (hire purchase)") and (df["loan_type"] == "car").any():
        st.markdown("###### Car checks")
        products.car_monitoring(df)
    if rule_n:
        st.markdown("###### Rule declines")
        products.rule_declines(df)

    st.markdown("###### Running Disparate Impact Ratio (approval rates)")
    df["income_group"] = df["income_type"].apply(lambda x: "Working" if x == "Working" else "Other")
    # A business has no gender, age or employment type: leave business checks out of the DIR
    fair = df[df["loan_type"] != "msme"]
    if fair.empty:
        st.caption("Business checks have no gender, age or employment type, so they have no DIR.")
    rows = []
    for column, label in (("gender", "Gender"), ("income_group", "Income type (Working vs Other)"),
                          ("age_band", "Age band")):
        dir_val, rates = audit_log.disparate_impact(fair, column)
        sizes = fair[column].dropna().value_counts()
        small = len(sizes) >= 2 and sizes.min() < MIN_PER_GROUP_FOR_DIR
        rows.append({
            "attribute": label,
            "decisions by group": ", ".join(f"{g}: {n}" for g, n in sizes.items()),
            "approval rate by group": ", ".join(f"{g}: {r:.0%}" for g, r in rates.items()),
            "DIR": "—" if dir_val is None else round(dir_val, 3),
            "status": "Not enough groups" if dir_val is None else
                      (f"Too few to judge (needs {MIN_PER_GROUP_FOR_DIR} per group)" if small else
                       ("PASS" if dir_val >= DIR_THRESHOLD else "FAIL")),
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(f"Pass mark: DIR of at least {DIR_THRESHOLD:.2f}, a borrowed reference threshold from "
               f"{DIR_SOURCE}. A ratio of small groups swings with every new decision, so a DIR is judged, "
               f"and an alert raised, only once every group has {MIN_PER_GROUP_FOR_DIR} logged decisions. "
               f"Alerts are judged separately for car checks and for personal financing with cards"
               + (". Pick a product above: mixing products here can hide or create gaps."
                  if pick == "All products" and df["product"].nunique() > 1 else "."))

    if "repay_category" in df and df["repay_category"].notna().any():
        _v2_repay_monitoring(df[df["repay_category"].notna()])

    from fairness.fairness_evaluator import running_dir_checks
    judged = {c["attribute"]: c["dir"] is not None
              for c in running_dir_checks(audit_log.load_predictions(), audit_log)}
    _alerts_section(alerts, judged)

    _guardrail_monitoring(audit_log)
    _advisor_source_monitoring(audit_log)

    st.markdown("###### Decision log")
    log = df.drop(columns=["income_group"])
    # outcome = what the applicant was told; decision = stored Approved/Declined used for DIR
    log = log[["prediction_id", "created_at", "product", "outcome"]
              + [c for c in log.columns if c not in ("prediction_id", "created_at", "product", "outcome")]]
    st.dataframe(log.iloc[::-1], width="stretch", hide_index=True)
    st.download_button("Download log as CSV", log.to_csv(index=False),
                       file_name="lendisi_prediction_log.csv", mime="text/csv")


def _v2_repay_monitoring(v2):
    """v2 repayment assessment (advisory): share of Elevated results by group. It never
    changes a result, so it is monitored separately from the approval-rate DIR."""
    st.markdown("###### Repayment assessment (v2, advisory): Elevated share by group")
    v2 = v2.copy()
    v2["income_group"] = v2["income_type"].apply(lambda x: "Working" if x == "Working" else "Other")
    rows = []
    for column, label in (("gender", "Gender"), ("income_group", "Income type (Working vs Other)"),
                          ("age_band", "Age band")):
        g = v2.dropna(subset=[column]).groupby(column)["repay_category"]
        rows.append({"attribute": label,
                     "assessments by group": ", ".join(f"{k}: {n}" for k, n in g.size().items()),
                     "Elevated share by group": ", ".join(f"{k}: {(s == 'Elevated').mean():.0%}" for k, s in g),
                     "Lower share by group": ", ".join(f"{k}: {(s == 'Lower').mean():.0%}" for k, s in g)})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(f"{len(v2):,} v2 assessments. Descriptive only: live applicants are not a sample with known "
               "outcomes, so these shares are not a fairness test.")


def _alerts_section(alerts: pd.DataFrame, judged: dict = None):
    """One row per problem, not per re-check: repeats of the same running-DIR
    alert (logged before the 9 December fix) are grouped with a count.
    `judged` maps attribute -> True if every group now has the minimum count;
    an alert whose groups are now too small is shown as not judged."""
    from fairness.fairness_evaluator import MIN_PER_GROUP_FOR_DIR
    judged = judged or {}
    if alerts.empty:
        st.markdown("###### Fairness alerts")
        st.caption("No alerts raised.")
        return
    a = alerts.copy()
    a["created_at"] = pd.to_datetime(a["created_at"])
    dir_rows = a[a["alert_type"] == "running_dir"]
    rows = []
    for attribute, g in dir_rows.groupby(dir_rows["attribute"].fillna("")):
        g = g.sort_values("alert_id")
        latest = g.iloc[-1]
        failing = (pd.notna(latest["metric_value"]) and pd.notna(latest["metric_limit"])
                   and latest["metric_value"] < latest["metric_limit"])
        status = "Open" if failing else "Resolved"
        if failing and not judged.get(attribute, False):
            status = f"Not judged (fewer than {MIN_PER_GROUP_FOR_DIR} per group)"
        rows.append({
            "status": status,
            "alert": latest["message"],
            "times raised": len(g),
            "decisions checked": latest["n_predictions"],
            "first raised": g["created_at"].min(),
            "last raised": latest["created_at"],
        })
    for _, r in a[~a.index.isin(dir_rows.index)].iterrows():
        rows.append({"status": "Review", "alert": r["message"], "times raised": 1,
                     "decisions checked": r["n_predictions"],
                     "first raised": r["created_at"], "last raised": r["created_at"]})
    table = pd.DataFrame(rows).sort_values(["status", "last raised"], ascending=[True, False])
    n_open = int((table["status"] == "Open").sum())
    st.markdown(f"###### Fairness alerts ({n_open} open, {len(table)} in all)")
    st.dataframe(table, width="stretch", hide_index=True,
                 column_config={"alert": st.column_config.TextColumn(width="large"),
                                "times raised": st.column_config.NumberColumn(width="small")})
    st.caption("Running-DIR alerts are grouped: one row per attribute, with how many times it was raised. "
               "An open alert is updated as new decisions arrive instead of being repeated. Alerts raised "
               f"before the {MIN_PER_GROUP_FOR_DIR}-per-group minimum was added show as not judged until every group "
               "reaches it. "
               "Individual flags (a likely-creditworthy applicant declined by a model) are listed for review.")


def _outcome_labels(df: pd.DataFrame) -> pd.Series:
    """The outcome each logged applicant was shown (model/outcomes.py words)."""
    from model import outcomes
    def one(r):
        if r.get("loan_type") == "car":
            band = r.get("outcome_band")
            return outcomes.LABEL[outcomes.car(band)] if band in outcomes.CAR else "Unknown"
        if r.get("decision") == "Approved":
            return outcomes.LABEL[outcomes.ELIGIBLE]
        if r.get("model_set") == "v2" and r.get("loan_type") != "msme":
            # v2: a failed hard rule (BNM card rule, DSR) leads, as on the result screen
            card_ok = not isinstance(r.get("rule_failed"), str) or not r.get("rule_failed")
            return outcomes.LABEL[outcomes.personal_v2(card_ok, r.get("dsr_ok") == 1, r.get("approval_ok") == 1)]
        # below the approval line -> Needs improvement; any other failed check -> Not eligible
        below = r.get("approval_ok") == 0
        return outcomes.LABEL[outcomes.IMPROVE if below else outcomes.NOT_ELIGIBLE]
    return df.apply(one, axis=1)


def _guardrail_monitoring(audit_log):
    """AI advisor guardrail triggers (guardrail_event table)."""
    st.markdown("###### AI advisor guardrails")
    try:
        from agents.guardrails import RULE_NAMES
        events = audit_log.load_guardrail_events()
    except Exception as e:
        st.caption(f"Guardrail log could not be read: {e}")
        return
    if events.empty:
        st.caption("No guardrail triggers logged yet. Rules: knowledge/guardrails_spec.md")
        return
    counts = (events.groupby("guardrail_id").size().rename("triggers").reset_index())
    counts["rule"] = counts["guardrail_id"].map(lambda r: f"{r} {RULE_NAMES.get(r, '')}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Guardrail triggers", f"{len(events):,}")
    c2.metric("Inputs blocked", f"{(events['action'] == 'blocked').sum():,}")
    c3.metric("LLM answers replaced", f"{(events['action'] == 'replaced').sum():,}")
    from ui.analyst_products import hbar
    hbar(counts.set_index("rule")["triggers"], title="triggers")
    st.caption("Each trigger names the rule that fired. The applicant's message text is never stored.")
    st.dataframe(events[["created_at", "stage", "guardrail_id", "intent", "attempt", "action", "detail"]].head(50),
                 width="stretch", hide_index=True)


def _advisor_source_monitoring(audit_log):
    """AI-written vs standard wording, per advisor reply (advisor_reply table).
    Analyst-only: the applicant's screen never says which one they got."""
    st.markdown("###### AI advisor replies")
    try:
        replies = audit_log.load_advisor_replies()
    except Exception as e:
        st.caption(f"Advisor reply log could not be read: {e}")
        return
    if replies.empty:
        st.caption("No advisor replies logged yet.")
        return
    n = len(replies)
    ai = int((replies["source"] == "llm").sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Replies", f"{n:,}")
    c2.metric("AI-written", f"{ai:,} ({ai / n:.0%})")
    c3.metric("Standard wording", f"{n - ai:,} ({(n - ai) / n:.0%})")
    names = audit_log.REPLY_REASONS
    short = {"ai_first_try": "AI-written", "ai_after_retry": "AI-written on retry",
             "replaced": "AI replaced", "input_guardrail": "Input guardrail",
             "out_of_scope": "Off-topic", "fixed_intent": "Greeting / thanks",
             "no_ai_key": "No AI key", "ai_error": "AI call failed"}
    counts = replies.groupby("reason").size().rename("replies").reset_index()
    counts["why"] = counts["reason"].map(lambda r: short.get(r, r))
    from ui.analyst_products import hbar
    hbar(counts.set_index("why")["replies"], title="replies")
    st.caption("Source of each reply, for testing and monitoring. The applicant is not shown which one "
               "they got, and no message or reply text is stored.")
    show = replies.assign(source=replies["source"].map({"llm": "AI-written", "template": "Standard wording"}),
                          why=replies["reason"].map(lambda r: names.get(r, r)))
    st.dataframe(show[["created_at", "source", "why", "intent", "attempts", "loan_type", "error"]].head(50),
                 width="stretch", hide_index=True)


# ============================================================
# DATA LOADERS
# ============================================================
def _msme_model_section():
    """Test-set results of the business (MSME) financial-health model."""
    st.markdown("##### Business (MSME) model on the test set")
    st.caption("Risk of business failure within 3 years from 12 ratios of the annual accounts. "
               "Trained on the Polish Companies Bankruptcy dataset (UCI, 10,416 companies, 2000–2013). "
               "Script: model/train_msme_model.py. Report: model/msme_report.txt")
    try:
        from model.predict_msme import available, load_bundle
        if not available():
            st.info("Business model files not found. Run model/train_msme_model.py.")
            return
        _, info = load_bundle()
    except Exception as e:
        st.caption(f"Business model could not be loaded: {e}")
        return
    m = info["metrics"]
    if info.get("version") == "v2":
        _msme_v2_metrics(info, m)
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC", f"{m['roc_auc']:.3f}", help=f"5-fold cross-validated: {m['cv_auc_mean']:.3f} ± {m['cv_auc_std']:.3f}")
    c2.metric("Recall (failures caught)", f"{m['recall']:.1%}")
    c3.metric("Failure rate in the test set", f"{m['bankrupt_rate_test']:.1%}",
              help=f"Accuracy {m['accuracy']:.1%}, against {1 - m['bankrupt_rate_test']:.1%} for predicting "
                   f"that no company fails. F1 {m['f1']:.3f}, precision {m['precision']:.3f}. "
                   f"Approval rate {m['approval_rate']:.1%}.")
    c4.metric("Risk limit", f"{info['threshold'] * 100:.1f}%", help="Chosen on a validation split (max F1)")
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("DIR, small vs large", f"{m['DIR_small_large']:.3f}",
              delta="Pass" if m["DIR_small_large"] >= 0.8 else "Fail",
              delta_color="normal" if m["DIR_small_large"] >= 0.8 else "inverse")
    c6.metric("EOD, small vs large", f"{m['EOD_small_large']:.3f}",
              delta="Pass" if m["EOD_small_large"] <= 0.1 else "Fail",
              delta_color="normal" if m["EOD_small_large"] <= 0.1 else "inverse")
    c7.metric("Unconstrained AUC (CV)", f"{m['cv_auc_unconstrained']:.3f}",
              help="Without the accounting-theory monotone constraints")
    c8.metric("Logistic baseline (CV)", f"{m['cv_auc_logistic_baseline']:.3f}")
    size = _msme_size_rates(info, info.get("version", "v1"))
    if size:
        sm, lg = size["small"], size["large"]
        st.markdown("###### Why the business model fails Equalised Odds")
        st.dataframe(pd.DataFrame([
            {"companies": "Smaller", "in test set": sm["n"], "failed within 3 years": f"{sm['fail']:.1%}",
             "failures caught": f"{sm['tpr']:.0%}", "healthy firms wrongly flagged": f"{sm['fpr']:.1%}",
             "approved": f"{sm['approve']:.1%}"},
            {"companies": "Larger", "in test set": lg["n"], "failed within 3 years": f"{lg['fail']:.1%}",
             "failures caught": f"{lg['tpr']:.0%}", "healthy firms wrongly flagged": f"{lg['fpr']:.1%}",
             "approved": f"{lg['approve']:.1%}"},
        ]), width="stretch", hide_index=True)
        st.caption(
            f"Smaller and larger firms fail at similar rates, so the gap is not in the outcomes but in the "
            f"model's errors. Smaller firms' ratios look riskier to it, so it flags them more often: it catches "
            f"{sm['tpr']:.0%} of failing smaller firms but only {lg['tpr']:.0%} of failing larger ones, and wrongly "
            f"flags {sm['fpr']:.1%} of healthy smaller firms against {lg['fpr']:.1%} of larger ones. The difference "
            f"in failures caught ({abs(sm['tpr'] - lg['tpr']):.2f}) is what exceeds the 0.10 limit. Company size is not "
            "a model input; size is the median of total assets.")
        st.markdown(
            "**Mitigation plan.** (1) Treat the business result as a financial-health indicator, never a "
            "decision: the applicant screen says so and shows the ratios behind it. (2) Next model version: "
            "separate risk limits for smaller and larger firms, chosen to equalise error rates, the same "
            "post-processing already used for the approval model's employment types (Hardt et al., 2016). "
            "(3) Log a size band with each business check so the gap can be watched live. (4) Retrain on "
            "Malaysian SME data when an outcome-labelled source is available.")
    other = m.get("auc_other_horizons", {})
    if other:
        st.caption("AUC on other horizons (same company may appear; indicative): "
                   + ", ".join(f"failure within {5 - int(k[0]) + 1 if k[0].isdigit() else k} year(s) "
                               f"{v:.3f}" for k, v in other.items()))
    st.caption("Rejected alternatives: SBA U.S. small-business loans (Term field leaks the outcome, AUC 0.97 "
               "with it, 0.62 honest and constrained); Home Credit vehicle loans (12-month plans, not car finance).")


def _msme_v2_metrics(info, m):
    """Business v2 development candidate. Main evidence: repeated CV and validation;
    the test results are a secondary, exploratory check."""
    st.info("Showing the **v2 model**, the app default (set LENDISI_MSME_MODEL=v1 for v1): 12 ratios, line "
            f"{info['threshold']:.4f}, grouped explanations. Main evidence is repeated cross-validation and "
            "validation; the test split is an exploratory check (this model's test ranking was inspected "
            "before it was chosen). Report: model/v2/msme_v2_report.md")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC (5×5 CV)", f"{m['cv_auc_mean']:.3f}",
              help=f"± {m['cv_auc_std']:.3f} across 25 folds. Validation {m['val_roc_auc']:.3f}; "
                   f"test (exploratory) {m['roc_auc']:.3f}")
    c2.metric("PR-AUC (5×5 CV)", f"{m['cv_pr_auc_mean']:.3f}",
              help=f"± {m['cv_pr_auc_std']:.3f}. Guessing scores the failure rate, about 0.047. "
                   f"Validation {m['val_pr_auc']:.3f}; test (exploratory) {m['pr_auc']:.3f}")
    c3.metric("Failures caught at the line", f"{m['val_recall']:.0%} validation",
              help=f"Test (exploratory) {m['recall']:.0%}. Precision {m['val_precision']:.3f} on validation, "
                   f"{m['precision']:.3f} on test; {m['false_alarms_per_catch']:.1f} healthy firms flagged per "
                   "failure caught on test")
    c4.metric("Risk limit", f"{info['threshold'] * 100:.2f}%",
              help="Highest line reaching 50% recall on the validation split. Max-F1, 40% and 60% recall "
                   "lines are kept as comparison results")
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("DIR, small vs large", f"{m['DIR_small_large_val']:.3f} / {m['DIR_small_large']:.3f}",
              help="Validation / test. Pass mark 0.80")
    c6.metric("EOD, small vs large", f"{m['EOD_small_large_val']:.3f} / {m['EOD_small_large']:.3f}",
              delta="Unresolved", delta_color="off",
              help=f"Validation / test. 95% CIs {m['EOD_ci_val'][0]:.3f}–{m['EOD_ci_val'][1]:.3f} and "
                   f"{m['EOD_ci_test'][0]:.3f}–{m['EOD_ci_test'][1]:.3f}; both cross the 0.10 limit")
    c7.metric("Failure rate in the test set", f"{m['bankrupt_rate_test']:.1%}",
              help=f"Accuracy {m['accuracy']:.1%} against {1 - m['bankrupt_rate_test']:.1%} for predicting that "
                   "no company fails, so accuracy is not a useful measure here")
    c8.metric("Brier skill score (test)", f"{m['brier_skill']:.3f}",
              help="Improvement over always predicting the failure rate. Small: the probabilities are only a "
                   "little better than the base rate, so use the result as a ranking indicator")
    st.markdown("###### Fairness: evaluated, equalised odds unresolved")
    st.markdown("\n".join(f"- {line}" for line in info["fairness"]["statement"]))
    st.caption(info["fairness"]["do_not_claim"])
    size = _msme_size_rates(info, info.get("version", "v1"))
    if size:
        sm, lg = size["small"], size["large"]
        st.dataframe(pd.DataFrame([
            {"companies": "Smaller", "in test set": sm["n"], "failed within 3 years": f"{sm['fail']:.1%}",
             "failures caught": f"{sm['tpr']:.0%}", "healthy firms wrongly flagged": f"{sm['fpr']:.1%}",
             "approved": f"{sm['approve']:.1%}"},
            {"companies": "Larger", "in test set": lg["n"], "failed within 3 years": f"{lg['fail']:.1%}",
             "failures caught": f"{lg['tpr']:.0%}", "healthy firms wrongly flagged": f"{lg['fpr']:.1%}",
             "approved": f"{lg['approve']:.1%}"},
        ]), width="stretch", hide_index=True)
        st.caption("Test split (exploratory). Size is the median of total assets on the training split; it is "
                   "not a model input.")


@st.cache_data(show_spinner=False)
def _msme_size_rates(_info, version: str = "v1") -> dict:
    """Failure rate and error rates for smaller vs larger firms on the held-out set."""
    try:
        from model.predict_msme import load_bundle
        model, info = load_bundle(version)
        from model.predict_msme import TEST_SAMPLE
        d = pd.read_csv(TEST_SAMPLE[info.get("version", "v1")])
        flag = model.predict_proba(d[info["features"]])[:, 1] >= info["threshold"]
        out = {}
        for key, small in (("small", 1), ("large", 0)):
            g = (d["SMALL"] == small).to_numpy()
            y, f = d["y"].to_numpy()[g], flag[g]
            out[key] = {"n": int(g.sum()), "fail": float(y.mean()), "tpr": float(f[y == 1].mean()),
                        "fpr": float(f[y == 0].mean()), "approve": float((~f).mean())}
        return out
    except Exception:
        return {}


def _v2_models_section():
    """The frozen v2 personal and card models: validation evidence from their info files.
    The independent test partition was evaluated once, after closure; its results are in the reports."""
    from model.model_version import model_version
    from model.predict_v2 import bundle
    active = model_version()
    st.markdown("##### v2 models")
    st.caption(f"App setting LENDISI_MODEL_VERSION = **{active}**. "
               + ("These models decide the personal-loan and credit-card results." if active == "v2" else
                  "The app is running the v1 models; these v2 figures are for comparison.")
               + " Candidate for integration into the Lendisi academic prototype. Trained on Home Credit "
               "data; no external validity for Malaysian applicants is claimed.")
    b = bundle()
    rows = []
    for key, name in (("cash", "Approval v2, cash loans"), ("card", "Approval v2, credit cards")):
        info, v = b["approval"][key]["info"], b["approval"][key]["info"]["validation"]
        rows.append({"model": name, "inputs": len(b["approval"][key]["features"]),
                     "training rows": f"{info['trained_on']['rows']:,}",
                     "CV ROC-AUC": f"{v['cv_roc_auc']:.3f} ± {v['cv_roc_sd']:.3f}",
                     "validation ROC-AUC (95% CI)": f"{v['roc_auc']:.3f} ({v['roc_auc_ci'][0]:.3f}–{v['roc_auc_ci'][1]:.3f})",
                     "line": f"p(refused) ≥ {b['approval'][key]['t']:.5f}",
                     "share marked less likely": f"{v['share_less_likely']:.1%}",
                     "role": "sets the headline (with BNM card rules and DSR)"})
    r = b["repay"]["info"]["validation"]
    rows.append({"model": "Repayment v2 (D1)", "inputs": len(b["repay"]["features"]), "training rows": "184,506",
                 "CV ROC-AUC": f"{r['cv_roc_auc']:.3f} ± {r['cv_roc_sd']:.3f}",
                 "validation ROC-AUC (95% CI)": f"{r['val_roc_auc']:.3f} ({r['val_roc_ci'][0]:.3f}–{r['val_roc_ci'][1]:.3f})",
                 "line": f"Lower < {b['repay']['m']:.4f} ≤ Moderate < {b['repay']['t']:.4f} ≤ Elevated",
                 "share marked less likely": "—",
                 "role": "advisory only; never changes the result"})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("Validation figures from the frozen info files (model/v2/*_info.json; SHA-256 checked at load). "
               "The independent test partition was evaluated once, after model closure: see "
               "model/v2/approval_v2_report.md and model/v2/repay_v2_report.md. Fairness is reported there "
               "with 95% intervals; a result whose interval crosses the reference point is inconclusive. "
               "v1 figures were measured on different populations and are not directly comparable.")


def _interval_label(lo, hi, ref, higher_is_better):
    """The interval rule used in the v2 reports: a 95% interval that crosses the
    reference point is inconclusive; otherwise within or outside it."""
    if lo <= ref <= hi:
        return "inconclusive"
    inside = lo > ref if higher_is_better else hi < ref
    return "within" if inside else "outside"


def _v2_fairness_rows():
    """v2 fairness on validation and on the one-time test, from the frozen CSVs."""
    import ast
    base = os.path.join(MODEL_DIR, "v2")
    sources = [("Approval v2, cash loans", "cash_D", "approval_v2_fairness.csv", "test/approval_v2_test_fairness.csv", "set"),
               ("Approval v2, credit cards", "card_D", "approval_v2_fairness.csv", "test/approval_v2_test_fairness.csv", "set"),
               ("Repayment v2 (advisory)", "D1", "repay_v2_fairness.csv", "test/tables/T4_6_fairness.csv", None)]
    names = {"gender": "Gender", "age_band": "Age band", "income_type_group": "Employment type"}
    rows = []
    for model, key, val_f, test_f, set_col in sources:
        for part, f in (("validation", val_f), ("test", test_f)):
            try:
                d = pd.read_csv(os.path.join(base, f))
            except Exception:
                continue
            col = set_col or ("set" if "set" in d.columns else "model")
            d = d[d[col] == key]
            for _, r in d.iterrows():
                dlo, dhi = ast.literal_eval(r["DIR_ci"]); elo, ehi = ast.literal_eval(r["EOD_ci"])
                rows.append({"model": model, "partition": part, "attribute": names.get(r["attribute"], r["attribute"]),
                             "DIR (95% CI)": f"{r['DIR']:.3f} ({dlo:.3f}–{dhi:.3f})",
                             "DIR vs 0.80": _interval_label(dlo, dhi, 0.80, True),
                             "EOD (95% CI)": f"{r['EOD']:.3f} ({elo:.3f}–{ehi:.3f})",
                             "EOD vs 0.10": _interval_label(elo, ehi, 0.10, False)})
    return pd.DataFrame(rows)


def _v2_fairness_section():
    st.markdown("##### v2 models: fairness on validation and on the one-time test")
    st.caption("Disparate impact ratio (DIR, reference 0.80) and equalized odds difference (EOD = the larger of the "
               "true- and false-positive rate gaps, reference 0.10), each with a 95% bootstrap interval. A result "
               "whose interval crosses the reference point is inconclusive. These are reference points, not pass "
               "marks: no v2 model is described as having passed fairness testing.")
    df = _v2_fairness_rows()
    if df.empty:
        st.info("The v2 fairness files in model/v2 could not be read.")
        return
    def _tone(v):
        return {"outside": "color: " + chart_colour("bad") + "; font-weight: 600",
                "within": "color: " + chart_colour("good") + "; font-weight: 600",
                "inconclusive": "font-weight: 600"}.get(v, "")
    st.dataframe(df.style.map(_tone, subset=["DIR vs 0.80", "EOD vs 0.10"]), width="stretch", hide_index=True)
    st.caption("Sources: model/v2/approval_v2_fairness.csv, model/v2/test/approval_v2_test_fairness.csv, "
               "model/v2/repay_v2_fairness.csv and model/v2/test/tables/T4_6_fairness.csv. The approval models "
               "reproduce past lender decisions, including any disparity in them. Business v2 fairness is under "
               "Model Performance › Business (MSME).")


def _v2_global_shap_section():
    st.markdown("##### Repayment v2 (D1): which inputs matter most")
    try:
        imp = pd.read_csv(os.path.join(MODEL_DIR, "v2", "repay_v2_D1_shap_importance.csv"), index_col=0).iloc[:, 0]
    except Exception:
        st.info("model/v2/repay_v2_D1_shap_importance.csv could not be read.")
        return
    from model.predict_v2 import REPAY_LABELS
    labels = [REPAY_LABELS.get(k, k) for k in imp.index]
    fig = go.Figure(go.Bar(x=imp.values, y=labels, orientation="h", marker_color=CHART["brand"],
                           text=[f"{v:.3f}" for v in imp.values], textposition="outside",
                           textfont=dict(color=CHART["ink"], size=11)))
    fig.update_layout(xaxis=dict(title="Mean |SHAP value| (log-odds)", color="#5D6B62",
                                 gridcolor="rgba(20,83,45,0.08)"),
                      yaxis=dict(color=CHART["ink"], autorange="reversed"),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Schibsted Grotesk, sans-serif", color=CHART["ink"]),
                      height=380, margin=dict(l=10, r=80, t=20, b=40))
    st.plotly_chart(style_fig(fig), width="stretch")
    st.caption("Mean absolute TreeSHAP value (log-odds), from the frozen file "
               "model/v2/repay_v2_D1_shap_importance.csv (employment type and education one-hot columns grouped). "
               "The approval models' explanations are shown per applicant on the result screen.")


def _approval_model_section():
    """Test-set results of the approval model (train_approval_model.py)."""
    st.markdown("##### Approval model v1 on the test set")
    st.caption("Would a lender accept the application? Trained on past Approved / Refused "
               "applications (previous_application.csv). Its chance of approval is the main "
               "score on the applicant screen.")
    from model.predict import load_approval_model
    bundle = load_approval_model()
    if bundle is None:
        st.info("Approval model not found. Run `python model/train_approval_model.py`.")
        return
    m, groups = bundle["metrics"], bundle["group_thresholds"]
    base = max(m["true_approval_rate"], 1 - m["true_approval_rate"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC", f"{m['roc_auc']:.3f}")
    c2.metric("Accuracy", f"{m['accuracy']:.1%}", delta=f"Always-approve baseline {base:.1%}",
              delta_color="off",
              help="Predicting that every application is approved would score the real approval rate. "
                   f"Recall {m['recall']:.1%}, F1 {m['f1']:.3f}, precision {m['precision']:.3f}.")
    c3.metric("Approval rate", f"{m['approval_rate']:.1%}",
              help=f"Home Credit's real approval rate on the same applications: "
                   f"{m['true_approval_rate']:.1%}. The line is set to match it.")
    c4.metric("Approval line", f"{(1 - bundle['threshold']) * 100:.0f} points",
              help="Chance of approval needed. Chosen on a validation split so the model "
                   "approves the same share Home Credit did.")
    c5, c6, c7, c8 = st.columns(4)
    for col, key, label, limit, good in (
        (c5, "DIR_gender", "DIR by gender", 0.80, lambda v: v >= 0.80),
        (c6, "EOD_gender", "EOD by gender", 0.10, lambda v: v <= 0.10),
        (c7, "DIR_income_type", "DIR by income type", 0.80, lambda v: v >= 0.80),
        (c8, "EOD_income_type", "EOD by income type", 0.10, lambda v: v <= 0.10),
    ):
        v = m.get(key)
        if v is not None:
            col.metric(label, f"{v:.3f}", delta="Pass ✓" if good(v) else "Fail ✗",
                       delta_color="normal" if good(v) else "inverse")
    if groups:
        st.caption("Per-employment-type approval lines (equalised-odds post-processing): "
                   + ", ".join(f"{k} {(1 - v) * 100:.0f}" for k, v in sorted(groups.items())))


def _cost_of_errors_section():
    """Gap 6: what each kind of mistake costs, under stated assumptions (repayment model)."""
    import numpy as np
    m = _load_model_metrics()
    if not m:
        st.info("Model files not found. Run model/train_model.py first.")
        return
    st.markdown("##### Cost of errors (repayment model)")
    st.caption("All money figures below are assumptions for illustration, not real lender data. "
               "Change them to see how the trade-off moves.")
    c1, c2, c3 = st.columns(3)
    loan = c1.number_input("Average loan (RM), assumed", 1_000, 500_000, 20_000, step=1_000, key="cost_loan")
    lgd = c2.number_input("Loss when a borrower defaults (% of loan), assumed", 5, 100, 45, step=5,
                          key="cost_lgd",
                          help="45% is the Basel foundation-IRB loss-given-default for senior unsecured "
                               "loans, used here only as a reference value.") / 100
    margin = c3.number_input("Profit on a loan that is repaid (% of loan), assumed", 1, 50, 10, step=1,
                             key="cost_margin") / 100
    loss, gain = loan * lgd, loan * margin

    y, p = m["y_test"], m["y_prob"]
    n = len(y)

    def outcome(th):
        approve = p < th
        good_in, bad_in = int((approve & (y == 0)).sum()), int((approve & (y == 1)).sum())
        good_out = int((~approve & (y == 0)).sum())
        net = good_in * gain - bad_in * loss
        return {"approved": approve.mean(), "defaults approved": bad_in, "repayers declined": good_out,
                "net": net, "per 1,000": net / n * 1000}

    model = outcome(m["threshold"])
    everyone = outcome(1.01)
    grid = np.round(np.arange(0.04, 0.61, 0.01), 2)
    best_th = max(grid, key=lambda t: outcome(t)["net"])
    best = outcome(best_th)

    rows = [
        ("Approve everyone", everyone),
        (f"Model at its line (P(default) < {m['threshold']:.2f})", model),
        (f"Model at the cheapest line for these assumptions (< {best_th:.2f})", best),
    ]
    st.dataframe(pd.DataFrame([{
        "policy": name, "approved": f"{o['approved']:.1%}",
        "defaults approved (missed)": f"{o['defaults approved']:,}",
        "repayers declined (lost business)": f"{o['repayers declined']:,}",
        "net result on test set (RM)": f"{o['net']:,.0f}",
        "per 1,000 applicants (RM)": f"{o['per 1,000']:,.0f}",
    } for name, o in rows]), width="stretch", hide_index=True)
    st.caption(
        f"Assumed: each approved default loses RM {loss:,.0f} ({lgd:.0%} of RM {loan:,}); each approved loan that "
        f"is repaid earns RM {gain:,.0f} ({margin:.0%}). A declined applicant costs or earns nothing. Test set: "
        f"{n:,} approved Home Credit loans, {m['default_rate']:.1%} defaulted. With these figures one missed "
        f"default wipes out the profit from about {loss / gain:.1f} good loans, which is why the line sits well "
        "below 0.5. The line in use was chosen for F1, not cost; the cheapest line is shown for comparison only.")


def _model_card_tab():
    """Gap 7: static model card with version, training date, owner and threshold approval."""
    import hashlib, json
    path = os.path.join(MODEL_DIR, "model_card.json")
    try:
        with open(path, encoding="utf-8") as fh:
            card = json.load(fh)
    except Exception as e:
        st.info(f"model/model_card.json could not be read: {e}")
        return

    def version(fname):
        try:
            with open(os.path.join(MODEL_DIR, fname), "rb") as fh:
                return hashlib.md5(fh.read()).hexdigest()[:8]
        except OSError:
            return "missing"

    st.markdown("##### Model card")
    st.caption(f"{card['system']}. Owner: {card['owner']}. Reviewer: {card['reviewer']}. "
               f"Status: {card['sign_off']}.")
    c1, c2 = st.columns(2)
    c1.markdown(f"**Intended use.** {card['intended_use']}")
    c2.markdown(f"**Not for.** {card['not_for']}")
    # One column per model, one row per field, so long text wraps instead of running off the side
    fields = [("Status", lambda md: md.get("status", "Live")),
              ("Version", lambda md: version(md["file"])), ("Predicts", lambda md: md["question"]),
              ("Algorithm", lambda md: md["algorithm"]), ("Training data", lambda md: md["data"]),
              ("Trained", lambda md: md["trained"]), ("Decision line", lambda md: md["threshold"]),
              ("Line set", lambda md: md["threshold_set"]), ("Line approved", lambda md: md["threshold_approved"])]
    table = pd.DataFrame({md["name"]: [get(md) for _, get in fields] for md in card["models"]},
                         index=[name for name, _ in fields])
    st.table(table)
    st.caption("Version is the first 8 characters of the model file's MD5 hash, so it changes whenever "
               "the model is retrained.")
    st.markdown("###### Rules and pass marks")
    st.dataframe(pd.DataFrame([{"rule set": r["name"], "last changed": r["last_changed"],
                                "approved": r["approved"]} for r in card["rules"]]),
                 width="stretch", hide_index=True)
    st.markdown("###### Known limits")
    st.markdown("\n".join(f"- {x}" for x in card["known_limits"]))
    st.caption("Edit model/model_card.json to record the owner, reviewer and approval dates.")


def _load_model_metrics() -> dict:
    try:
        import joblib
        from sklearn.metrics import (
            accuracy_score, precision_score,
            recall_score, f1_score, roc_auc_score
        )

        p_path = os.path.join(MODEL_DIR, "preprocessor.pkl")
        f_path = os.path.join(MODEL_DIR, "feature_names.pkl")
        x_path = os.path.join(MODEL_DIR, "X_test.csv")
        y_path = os.path.join(MODEL_DIR, "y_test.csv")
        j_path = os.path.join(MODEL_DIR, "xgb_model.json")
        k_path = os.path.join(MODEL_DIR, "xgb_model.pkl")

        for p in [p_path, f_path, x_path, y_path]:
            if not os.path.exists(p):
                raise FileNotFoundError(p)

        if os.path.exists(j_path):
            from xgboost import XGBClassifier
            model = XGBClassifier()
            model.load_model(j_path)
        else:
            model = joblib.load(k_path)

        preprocessor = joblib.load(p_path)
        feature_info = joblib.load(f_path)
        all_features = feature_info["all_features"] if isinstance(feature_info, dict) else feature_info

        X_test = pd.read_csv(x_path)
        y_test = pd.read_csv(y_path).squeeze()

        available = [c for c in all_features if c in X_test.columns]
        X_proc    = preprocessor.transform(X_test[available])

        y_prob = model.predict_proba(X_proc)[:, 1]
        t_path = os.path.join(MODEL_DIR, "threshold.pkl")
        threshold = joblib.load(t_path) if os.path.exists(t_path) else 0.30
        y_pred = (y_prob >= threshold).astype(int)

        return {
            "accuracy":  accuracy_score(y_test, y_pred),
            "f1":        f1_score(y_test, y_pred, zero_division=0),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall":    recall_score(y_test, y_pred, zero_division=0),
            "roc_auc":   roc_auc_score(y_test, y_prob),
            "default_rate": float(y_test.mean()),
            "threshold": float(threshold),
            "approval_rate": float((y_pred == 0).mean()),
            "y_test": y_test.to_numpy(), "y_prob": y_prob,
        }
    except Exception:
        return {}


def _load_training_info() -> dict:
    try:
        import joblib
        info = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
        return info if isinstance(info, dict) else {}
    except Exception:
        return {}


def _load_fairness_metrics() -> dict:
    try:
        from fairness.fairness_evaluator import evaluate_model_fairness
        return evaluate_model_fairness()
    except Exception:
        from fairness.fairness_evaluator import _placeholder_metrics
        return _placeholder_metrics()


def _load_global_shap() -> list:
    try:
        from explainability.shap_explainer import explain_global
        res = explain_global()
        if res.get("placeholder"):
            st.warning("Showing placeholder values from the literature: model/X_test_processed.pkl "
                       "could not be read with the current model. Re-run model/train_model.py.")
        return res["feature_importance"]
    except Exception:
        return []
