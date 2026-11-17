# ============================================================
# ui/role_select.py — Screen 1: welcome + role intro
#
#   render()        split landing: forest panel (logo, promise, what
#                   Lendisi does) | sage panel with the two views
#   render_intro()  what the chosen view does, in three steps, before
#                   the applicant form or the analyst passcode
#
# Applicants get the result screens; analysts the monitoring dashboard.
# Colours follow ui/theme.py; night mode swaps the variables below.
# ============================================================

import html

import streamlit as st

from ui.theme import logo_html

LANDING_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&display=swap');
:root { --ln-forest: #14532D; --ln-sage: #86A897; --ln-mist: #E6EDE8; --ln-mist-ink: #14532D;
        --ln-sage-ink: #0F2A1B; --ln-pill: #14532D; --ln-pill-hover: #0F3F22; }
/* ---- landing: two panels, edge to edge, same height ---- */
.st-key-ln_land [data-testid="stHorizontalBlock"] { gap: 0 !important; align-items: stretch; }
.st-key-ln_land [data-testid="stColumn"] { padding: 0 !important; }
.st-key-ln_land_left, .st-key-ln_land_right { min-height: 620px; height: 100%; }
.st-key-ln_land_left { background: var(--ln-forest); border-radius: 22px 0 0 22px; padding: 56px 56px 44px !important;
  justify-content: center; }
.st-key-ln_land_right { background: var(--ln-sage); border-radius: 0 22px 22px 0; padding: 48px 44px !important;
  justify-content: center; gap: 36px !important; }
/* each option = button + its note, spaced the same; label, options and notes centred */
.st-key-ln_opt_analyst, .st-key-ln_opt_applicant { gap: 12px !important; }
.st-key-ln_land_right [data-testid="stMarkdownContainer"] { margin: 0 !important; }
.st-key-ln_land_right [data-testid="stMarkdownContainer"] p { margin: 0 !important; }
.ln-land { display: flex; flex-direction: column; gap: 22px; }
.ln-land .ln-logo { margin-bottom: 18px; align-self: flex-start; object-fit: contain; object-position: left center; }
.ln-land .ln-kicker { font-size: 12px; font-weight: 600; letter-spacing: 0.22em; text-transform: uppercase; color: #B8D4C2; }
.ln-land h1 { font-size: clamp(34px, 4.2vw, 58px); line-height: 1.02; font-weight: 800; letter-spacing: -0.035em;
  margin: 0; color: #FFFFFF; text-wrap: balance; max-width: 15ch; padding: 0; }
.ln-land h1 em { font-style: normal; color: #22C55E; }
.ln-land p { font-size: 17px; line-height: 1.6; color: #D0DDD5; margin: 0; max-width: 56ch; }
.ln-land .ln-kinds { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 6px; }
.ln-land .ln-kinds span { font-size: 13px; color: #E8F5EC; border: 1px solid rgba(255,255,255,0.28); border-radius: 999px;
  padding: 5px 12px; }
.ln-pick { font-size: 16px; color: var(--ln-sage-ink); font-weight: 600; text-align: center; }
.ln-pill-note { font-size: 14px; line-height: 1.45; color: var(--ln-sage-ink); text-align: center;
  max-width: 30ch; margin-left: auto !important; margin-right: auto !important; }
.stApp .st-key-btn_analyst button, .stApp .st-key-btn_applicant button {
  min-height: 104px; border-radius: 999px !important; border: 0 !important; background: var(--ln-pill) !important;
  box-shadow: 0 10px 24px rgba(15, 42, 27, 0.18); transition: background .15s ease, transform .15s ease; }
.st-key-btn_analyst button p, .st-key-btn_applicant button p {
  color: #FFFFFF !important; font-size: 22px !important; font-weight: 700; letter-spacing: 0.04em; }
.stApp .st-key-btn_analyst button:hover, .stApp .st-key-btn_applicant button:hover { background: var(--ln-pill-hover) !important;
  transform: translateY(-1px); }
.st-key-btn_analyst button:focus-visible, .st-key-btn_applicant button:focus-visible {
  outline: 3px solid #FFFFFF; outline-offset: 3px; }
@media (max-width: 900px) {
  .st-key-ln_land_left { border-radius: 22px 22px 0 0; padding: 36px 26px !important; min-height: 0; }
  .st-key-ln_land_right { border-radius: 0 0 22px 22px; padding: 32px 22px !important; min-height: 0; }
}
@media (prefers-reduced-motion: reduce) { .stApp .st-key-btn_analyst button, .stApp .st-key-btn_applicant button { transition: none; } }

/* ---- intro: mist card | three steps, on sage ---- */
.st-key-ln_intro { background: var(--ln-sage); border-radius: 22px; padding: 44px 48px 36px !important; }
.st-key-ln_intro [data-testid="stHorizontalBlock"] { align-items: center; }
.st-key-ln_intro_right { padding-left: 28px !important; }
.st-key-ln_intro_card { background: var(--ln-mist); border-radius: 28px; padding: 40px 36px 30px !important; }
.st-key-ln_intro_card .ln-intro-title { font-size: clamp(40px, 4.6vw, 64px); line-height: 0.98; font-weight: 800; letter-spacing: -0.02em;
  color: var(--ln-mist-ink); text-transform: uppercase; text-align: center; margin: 0 0 28px; }
.ln-statement { background: #14532D; padding: 28px 26px 24px; color: #FFFFFF; }
.st-key-ln_intro_card .ln-statement .ln-st-head { font-family: 'Playfair Display', Georgia, serif; font-size: 27px; line-height: 1.22; font-weight: 700;
  text-align: center; margin: 0 0 16px; color: #FFFFFF; padding: 0; letter-spacing: 0; }
.ln-statement ul { margin: 0; padding-left: 20px; }
.ln-statement li { font-size: 16px; line-height: 1.5; color: #E8F5EC; margin: 0 0 6px; }
.st-key-ln_intro_card .ln-who { text-align: center; font-size: 16px; color: var(--ln-sage-ink); margin-top: 22px; }
.ln-steps { display: flex; flex-direction: column; gap: 34px; margin: 6px 0 34px; }
.ln-step { display: grid; grid-template-columns: 92px minmax(0, 1fr); gap: 26px; align-items: center; }
.ln-step svg { width: 84px; height: 84px; color: var(--ln-sage-ink); }
.ln-step b { display: block; font-size: 13px; font-weight: 600; color: var(--ln-sage-ink); opacity: 0.75; margin-bottom: 4px; }
.ln-step span { font-size: clamp(22px, 2.2vw, 30px); line-height: 1.18; font-weight: 700; color: var(--ln-sage-ink);
  letter-spacing: -0.01em; }
.ln-step small { display: block; font-size: 15px; line-height: 1.45; font-weight: 400; color: var(--ln-sage-ink);
  opacity: 0.85; margin-top: 6px; letter-spacing: 0; }
.st-key-ln_intro .stButton button[kind="primary"] { border-radius: 999px; min-height: 52px; }
.st-key-ln_intro .stButton button[kind="secondary"] { border-radius: 999px; min-height: 52px; background: transparent;
  border-color: var(--ln-sage-ink); }
.st-key-ln_intro .stButton button[kind="secondary"] p { color: var(--ln-sage-ink); }
@media (max-width: 900px) { .st-key-ln_intro { padding: 26px 18px !important; } .st-key-ln_intro_right { padding-left: 0 !important; }
  .st-key-ln_intro_card { padding: 28px 18px 22px !important; } .ln-step { grid-template-columns: 64px minmax(0, 1fr); gap: 16px; }
  .ln-step svg { width: 58px; height: 58px; } }
</style>
"""

NIGHT_LANDING = """
<style>
:root { --ln-forest: #103F24; --ln-sage: #1B3527; --ln-mist: #102419; --ln-mist-ink: #4ADE80;
        --ln-sage-ink: #E8F5EC; --ln-pill: #166534; --ln-pill-hover: #15803D; }
.stApp .st-key-btn_analyst button, .stApp .st-key-btn_applicant button { border: 1px solid #2F6B45 !important; }
</style>
"""

# Line icons drawn for Lendisi (stroke = currentColor, so they follow day/night)
_SVG = '<svg viewBox="0 0 64 64" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" ' \
       'stroke-linejoin="round" aria-hidden="true">{}</svg>'
ICONS = {
    "form": _SVG.format('<rect x="10" y="10" width="34" height="46" rx="3"/><rect x="20" y="5" width="14" height="9" rx="2"/>'
                        '<rect x="16" y="22" width="5" height="5"/><path d="M26 24.5h10"/><rect x="16" y="33" width="5" height="5"/>'
                        '<path d="M26 35.5h6"/><rect x="16" y="44" width="5" height="5"/><path d="M52 16l5 5-19 19-7 2 2-7z"/>'),
    "result": _SVG.format('<path d="M12 6h28l12 12v40H12z"/><path d="M40 6v12h12"/><rect x="18" y="12" width="16" height="5"/>'
                          '<circle cx="25" cy="31" r="7"/><path d="M25 24v7h7"/><path d="M37 27h10M37 32h10M37 37h7"/>'
                          '<path d="M18 52V46M25 52V43M32 52V47M39 52V41M46 52V45"/>'),
    "advisor": _SVG.format('<path d="M32 4v7"/><circle cx="32" cy="4" r="2.5"/><path d="M14 54l2-9a22 20 0 1 1 9 5z"/>'
                           '<rect x="18" y="20" width="28" height="20" rx="8"/><circle cx="27" cy="29" r="2.4" fill="currentColor"/>'
                           '<circle cx="37" cy="29" r="2.4" fill="currentColor"/><path d="M29 35h6"/>'
                           '<path d="M12 27v6M52 27v6"/>'),
    "lock": _SVG.format('<rect x="12" y="28" width="40" height="28" rx="4"/><path d="M20 28v-8a12 12 0 0 1 24 0v8"/>'
                        '<circle cx="32" cy="40" r="3.5"/><path d="M32 43.5V49"/>'),
    "fair": _SVG.format('<path d="M32 8v46M18 54h28M12 18h40"/><circle cx="32" cy="8" r="3"/><path d="M12 18L5 34h14z"/>'
                        '<path d="M52 18l-7 16h14z"/><path d="M5 34a7 4 0 0 0 14 0M45 34a7 4 0 0 0 14 0"/>'),
    "monitor": _SVG.format('<rect x="6" y="10" width="52" height="34" rx="3"/><path d="M24 54h16M32 44v10"/>'
                           '<path d="M12 31h9l4-9 6 16 5-11 3 4h13"/>'),
}

ROLES = {
    "applicant": dict(
        title="Applicant view",
        statement="Enter your income, debts and the loan you want.",
        bullets=["Your result against each check, in plain words",
                 "The factors that raised or lowered it",
                 "The smallest changes that would improve it, and how much car fits your budget",
                 "Personal, car and business financing"],
        who="For B40 earners, MSMEs and young adults",
        steps=[("form", "Fill in the form", "Your loan, income, debts and credit record. Nothing is stored with your name."),
               ("result", "Get your result", "Each check explained, with the paths to a better result."),
               ("advisor", "Ask the AI advisor", "Plain-English answers about your result and what to do next.")],
        go="Start my application", screen="form"),
    "analyst": dict(
        title="Analyst view",
        statement="Inspect how the models behave across all applicants.",
        bullets=["Accuracy of the personal, car and business models",
                 "Which factors matter most overall (global SHAP)",
                 "Fairness by gender, employment type and company size",
                 "An anonymous log of every decision and advisor safety check"],
        who="For credit analysts, researchers and policymakers",
        steps=[("lock", "Enter the passcode", "The dashboard is for staff only."),
               ("fair", "Check performance and fairness", "Test-set results and fairness limits for each model."),
               ("monitor", "Monitor live decisions", "Outcomes, fairness alerts and guardrail events as they happen.")],
        go="Open the dashboard", screen="analyst"),
}


def _css():
    st.markdown(LANDING_CSS, unsafe_allow_html=True)
    if st.session_state.get("night"):
        st.markdown(NIGHT_LANDING, unsafe_allow_html=True)


# ── Landing ───────────────────────────────────────────────────
def render(go_to):
    _css()
    with st.container(key="ln_land"):
        left, right = st.columns([62, 38], gap=None)
        with left:
            with st.container(key="ln_land_left"):
                st.markdown(
                    '<div class="ln-land">'
                    f'{logo_html("white", 84)}'
                    '<span class="ln-kicker">Smart loan decision support</span>'
                    '<h1>See why a loan is declined, and <em>what would change it.</em></h1>'
                    '<p>Lendisi checks a loan application with machine-learning models and clear lending rules, '
                    'explains the result factor by factor with SHAP, and shows the smallest changes that would '
                    'get it approved.</p>'
                    '<div class="ln-kinds"><span>Personal financing</span><span>Car financing</span>'
                    '<span>Business financing</span></div>'
                    '</div>', unsafe_allow_html=True)
        with right:
            with st.container(key="ln_land_right"):
                st.markdown('<p class="ln-pick">How do you want to use Lendisi?</p>', unsafe_allow_html=True)
                with st.container(key="ln_opt_analyst"):
                    if st.button("ANALYST VIEW", key="btn_analyst", width="stretch"):
                        _choose("analyst", go_to)
                    st.markdown('<p class="ln-pill-note">Audit model performance, fairness and live decisions.</p>',
                                unsafe_allow_html=True)
                with st.container(key="ln_opt_applicant"):
                    if st.button("APPLICANT VIEW", key="btn_applicant", width="stretch"):
                        _choose("applicant", go_to)
                    st.markdown('<p class="ln-pill-note">Check a loan, see why, and what would change the result.</p>',
                                unsafe_allow_html=True)

    st.write("")
    with st.expander("About this prototype"):
        st.markdown("""
**Lendisi** is an FYP research prototype of an explainable AI loan decision support system.

| Component | Technology |
|-----------|------------|
| ML models | XGBoost: Home Credit (personal and car), Polish Companies Bankruptcy (business) |
| Explainability | SHAP (TreeSHAP), local and global |
| Recourse | Model-checked paths to a better result |
| Fairness evaluation | Fairlearn: DIR and Equalised Odds |
| AI advisor | LangGraph + gpt-oss-20b via Groq, with CAG, RAG and guardrails |
| Interface | Streamlit |

**Disclaimer:** research prototype only. Not connected to any real bank, and does not make real loan decisions.
        """)


def _choose(role, go_to):
    st.session_state.intro_role = role
    go_to("role_intro")


# ── Role intro ────────────────────────────────────────────────
def render_intro(go_to):
    _css()
    role = st.session_state.get("intro_role")
    if role not in ROLES:
        go_to("role_select")
        return
    r = ROLES[role]
    with st.container(key="ln_intro"):
        left, right = st.columns([45, 55])
        with left:
            with st.container(key="ln_intro_card"):
                bullets = "".join(f"<li>{html.escape(b)}</li>" for b in r["bullets"])
                st.markdown(
                    f'<div class="ln-intro-title" role="heading" aria-level="1">{html.escape(r["title"])}</div>'
                    f'<div class="ln-statement"><div class="ln-st-head">{html.escape(r["statement"])}</div>'
                    f'<ul>{bullets}</ul></div>'
                    f'<div class="ln-who">{html.escape(r["who"])}</div>', unsafe_allow_html=True)
        with right, st.container(key="ln_intro_right"):
            steps = "".join(
                f'<div class="ln-step">{ICONS[icon]}<div><b>Step {i}</b><span>{html.escape(head)}'
                f'<small>{html.escape(note)}</small></span></div></div>'
                for i, (icon, head, note) in enumerate(r["steps"], 1))
            st.markdown(f'<div class="ln-steps">{steps}</div>', unsafe_allow_html=True)
            c1, c2 = st.columns([3, 2])
            with c1:
                if st.button(r["go"], type="primary", width="stretch", key="intro_go"):
                    st.session_state.role = role
                    go_to(r["screen"])
            with c2:
                if st.button("Back", width="stretch", key="intro_back"):
                    go_to("role_select")
