# ============================================================
# app.py — Lendisi (CreditLens) entry point + router
#
# The ONLY file Streamlit runs directly.
# All screens are imported from ui/ and rendered based on
# st.session_state.screen. This is the session-state routing
# pattern — Streamlit reruns the full script on every
# interaction, so we use session_state as memory.
# ============================================================

import os

import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FAVICON_PATH = os.path.join(BASE_DIR, "assets", "lendisi_favicon.png")
MODEL_PATH = os.path.join(BASE_DIR, "model", "xgb_model.pkl")

APP_NAME = "Lendisi"

st.set_page_config(
    page_title=APP_NAME,
    # Fall back to an emoji so a missing asset never crashes the app.
    page_icon=FAVICON_PATH if os.path.exists(FAVICON_PATH) else "💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# INITIALISE SESSION STATE
# Every key used anywhere in the app must be initialised here.
# Calling init_state() on every rerun is safe — it only sets
# keys that don't already exist.
# ============================================================
# Keys that belong to ONE application. They are cleared when the
# user starts a new application or switches role, so a previous
# applicant's SHAP values, counterfactuals or chat never leak into
# the next one.
APPLICATION_DEFAULTS = {
    "form_data":        {},
    "app_kind":         "personal",  # "personal", "msme" (business) or "car" (hire purchase)
    "msme_form":        {},          # business application inputs
    "msme_result":      None,        # model/predict_msme.assess() output
    "car_form":         {},          # car financing inputs (last checked)
    "car_draft":        {},          # car form being edited
    "car_result":       None,        # model/predict_car.assess() output
    "prediction":       None,
    "approval_prob":    None,
    "shap_values":      [],
    "shap_summary":     "",
    "shap_base_value":  None,   # SHAP expected value (probability space)
    "shap_points":      None,   # SHAP values in approval probability
    "counterfactuals":  [],
    "chat_history":     [],
    "decision":         {},     # all three checks, for the AI advisor (CG2)
    "pii_notice_shown": False,  # IG5 notice shown once per chat
    "approved":         None,
    "repay_prob":       None,   # repayment model P(repay)
    "repay_ok":         True,   # repayment model decision
    "recourse_needed":  True,
    "loan_type":        "personal",
}

# Keys that live for the whole browser session.
SESSION_DEFAULTS = {
    "screen":           "role_select",
    "role":             None,
    "fairness_metrics": {},
    "fairness_alerts":  [],
    "fairness_log":     [],
    "analyst_tab":      "performance",
    "analyst_ok":       False,  # passed the analyst passcode this session
    "demo_mode":        not os.path.exists(MODEL_PATH),
}


def init_state():
    for defaults in (SESSION_DEFAULTS, APPLICATION_DEFAULTS):
        for k, v in defaults.items():
            if k not in st.session_state:
                # Copy mutable defaults so reruns never share one list/dict.
                st.session_state[k] = v.copy() if isinstance(v, (list, dict)) else v


def reset_application():
    for k, v in APPLICATION_DEFAULTS.items():
        st.session_state[k] = v.copy() if isinstance(v, (list, dict)) else v


init_state()

# ============================================================
# GLOBAL STYLES
# Fonts, colours and component styles live in ui/theme.py.
# Pair with .streamlit/config.toml (base = "light"); night mode is CSS.
# ============================================================
from ui.theme import inject as inject_theme
# Day/night: kept in session state; ?theme=night in the address bar
# restores night mode after a page refresh.
if "night" not in st.session_state:
    st.session_state.night = st.query_params.get("theme") == "night"
inject_theme(st.session_state.night)

# Directional slide between the landing and the two views (ui/transitions.py).
# Drawn first, so the outgoing screen's ghost covers the page before the new one renders.
from ui import transitions
transitions.play()

# ============================================================
# NAVIGATION HELPERS
# ============================================================
def go_to(screen: str):
    st.session_state.screen = screen
    st.rerun()


def start_over():
    # Slide home the way the user came in, reversed
    if st.session_state.screen != "role_select":
        transitions.start(transitions.home_direction(st.session_state.role or
                                                     st.session_state.get("intro_role")), ghost="page")
    reset_application()
    st.session_state.role = None
    st.session_state.analyst_ok = False   # analyst must re-enter the passcode
    go_to("role_select")


# ============================================================
# NAV BAR
# ============================================================
on_result = (st.session_state.screen in ("result", "msme_result", "car_result")
             and st.session_state.prediction is not None)


def _header():
    hdr_left, hdr_right = st.columns([5, 6], vertical_alignment="center")
    with hdr_left:
        fd = st.session_state.form_data
        mf = st.session_state.get("msme_form") or {}
        cf = st.session_state.get("car_form") or {}
        if st.session_state.get("app_kind") == "car" and cf and st.session_state.screen in ("car_result", "chat"):
            line = (f"Car financing · RM {cf['car_price'] - cf['deposit']:,.0f} · {cf['term_years'] * 12} mo · "
                    f"net income RM {cf['net_income']:,}/mo")
        elif st.session_state.get("app_kind") == "msme" and mf and st.session_state.screen in ("msme_result", "chat"):
            line = (f"Business financing · RM {mf['loan_amount']:,} · {mf['term_years'] * 12} mo · "
                    f"revenue RM {mf['revenue']:,}/yr")
        elif fd and st.session_state.screen in ("result", "recourse", "chat") and "income" in fd and fd.get("income"):
            if fd.get("loan_type") == "credit_line":
                line = f"Credit card · limit RM {fd['loan_amount']:,} · income RM {fd['income']:,}/mo"
            else:
                line = (f"Personal loan · RM {fd['loan_amount']:,} · {fd['loan_term_years'] * 12} mo · "
                        f"income RM {fd['income']:,}/mo")
        else:
            line = "Explainable AI credit scoring"
            if st.session_state.role:
                line += f" · {st.session_state.role.capitalize()} mode"
        from ui.theme import logo_html
        if st.session_state.screen != "role_select":     # the landing carries the big logo
            st.markdown(f'<div class="ln-header">{logo_html("white", 40)}'
                        f'<span class="ln-appline">{line}</span></div>', unsafe_allow_html=True)
    with hdr_right:
        links = []
        if on_result:
            links += [("Edit application", lambda: go_to("form")), ("Ask the advisor", lambda: go_to("chat"))]
        if st.session_state.role:
            links.append(("Start over", start_over))
        from ui.theme import theme_toggle
        # Same place on every screen: links, then the day/night switch, flush right
        with st.container(key="ln_nav_links", horizontal=True, horizontal_alignment="right",
                          vertical_alignment="center", gap="medium"):
            for label, action in links:
                if st.button(label, key=f"nav_{label}", type="tertiary"):
                    action()
            theme_toggle()      # day / night switch, on every screen


# Every screen except the landing opens with the forest header band
# (ui/theme.py): header here, then the screen adds its step bar and
# headline through ui.theme.page_head().
if st.session_state.screen == "role_select":
    st.session_state._ln_band = None
    _header()
else:
    band = st.container(key="ln_band")
    st.session_state._ln_band = band
    with band:
        _header()

if st.session_state.demo_mode:
    st.warning(
        "Demo mode: the trained model was not found, so results use "
        "pre-computed example values, not a live prediction.",
        icon=":material/warning:",
    )

# ============================================================
# ROUTER
# Guards send the user back a step instead of letting a view
# crash on missing state (e.g. after a browser refresh).
# ============================================================
s = st.session_state.screen

if s in ("result", "recourse", "chat", "msme_result", "car_result") and st.session_state.prediction is None:
    s = "form" if st.session_state.role == "applicant" else "role_select"
    st.session_state.screen = s
if s == "analyst" and st.session_state.role != "analyst":
    s = st.session_state.screen = "role_select"

try:
    if s == "role_select":
        from ui.role_select import render; render(go_to)
    elif s == "role_intro":
        from ui.role_select import render_intro; render_intro(go_to)
    elif s == "form":
        from ui.applicant_form import render; render(go_to)
    elif s == "result":
        from ui.result_view import render; render(go_to)
    elif s == "recourse":
        from ui.recourse_view import render; render(go_to)
    elif s == "msme_result":
        from ui.msme_view import render_result; render_result(go_to)
    elif s == "car_result":
        from ui.car_view import render_result; render_result(go_to)
    elif s == "chat":
        from ui.chat_view import render; render(go_to)
    elif s == "analyst":
        from ui.analyst_view import render; render(go_to)
    else:
        st.error(f"Unknown screen: {s}")
        if st.button("Go home", key="unknown_go_home"):
            start_over()
except Exception as exc:  # keep one failing screen from blanking the whole app
    # st.rerun()/st.stop() raise BaseException subclasses, so they pass through.
    st.error("Something went wrong on this screen.")
    with st.expander("Technical details"):
        st.exception(exc)
    if st.button("Start over", key="error_start_over"):
        start_over()
