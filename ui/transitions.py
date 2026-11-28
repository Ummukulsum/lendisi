# ============================================================
# ui/transitions.py — directional slide between the landing page
# and the two experiences (analyst / applicant)
#
# Streamlit replaces a screen on the server and re-renders it, so
# the old screen cannot be animated out once a button is pressed.
# The slide is therefore staged on the NEW screen's first render:
#
#   1. A "ghost" of the screen being left is drawn as a fixed,
#      full-window panel on top: the landing's green composition, an
#      intro page (header + its three columns), or, going home from
#      anywhere else, a plain ivory panel with the header.
#   2. The ghost slides off in one direction, trailing a soft
#      gradient edge that blends its colour into the incoming screen.
#   3. The new screen's blocks slide in from the opposite side and
#      fade up, with a short stagger on its main content.
#
#   Analyst view    landing exits LEFT,  analyst intro enters from RIGHT
#   Applicant view  landing exits RIGHT, applicant intro enters from LEFT
#   Back / Start over: the same pair of moves, reversed.
#
# start(...) stores a one-shot request in session state; play() is
# called once near the top of app.py on every run and draws the
# ghost + CSS only on the run that follows the request. Any later
# rerun (typing, a click) renders normally, so nothing replays.
#
# TIMING — change these to tune the feel (milliseconds):
SLIDE_MS = 700        # incoming screen slide
GHOST_MS = 820        # outgoing ghost + its gradient edge (a little longer, so the edge clears)
FADE_MS = 420         # staggered fade of the incoming content
STAGGER_MS = 70       # delay between staggered items
FADE_START_MS = 380   # when the staggered fade begins
EASE = "cubic-bezier(0.77, 0, 0.175, 1)"   # ease-in-out, quartic: slow start, smooth settle
ENTER_FROM = 36       # how far the incoming screen starts off-centre, in vw
# ============================================================

import html

import streamlit as st

KEY = "ln_tx"                 # session key for the pending transition
DIRS = ("left", "right")      # direction the OLD screen leaves towards


def start(direction: str, ghost: str, role: str = None):
    """Request a transition for the next render.
    direction: where the current screen leaves to ("left" | "right").
    ghost:     "landing" (the landing's composition), "intro" (an intro page,
               for `role`) or "page" (a plain panel with the header)."""
    if direction in DIRS:
        st.session_state[KEY] = {"dir": direction, "ghost": ghost, "role": role}


def home_direction(role) -> str:
    """Going back home reverses the way in: the analyst screen leaves to
    the right (the landing returns from the left); the applicant screen
    leaves to the left."""
    return "right" if role == "analyst" else "left"


def _ghost_landing_html() -> str:
    """The original landing: logo, promise and the two ways in."""
    from ui.role_select import hero_html
    return (f'<div class="ln-ghost-inner">{hero_html()}'
            '<div class="ln-ghost-nav">'
            '<div><span>APPLICANT VIEW</span>'
            '<small>Check your loan odds, inspect key factors, and discover ways to improve approval rate.</small></div></div></div>')


def _ghost_header_html(role, home=False) -> str:
    """The app header (logo | descriptor ... portal | theme), as drawn by app.py."""
    from ui.theme import logo_html
    icon = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true">'
            '<circle cx="12" cy="8" r="4"/><path d="M4 21c.8-4.4 4-6.6 8-6.6s7.2 2.2 8 6.6"/></svg>')
    portal = (f'<span class="ln-portal ln-ghost-portal">{icon}{html.escape(role.capitalize())} portal</span>'
              if role in ("applicant", "analyst") else "")
    if home:      # the intro pages show a Home button there
        portal = '<span class="ln-portal ln-ghost-portal"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 11 12 4l8.5 7"/><path d="M5.5 9.5V20h13V9.5"/><path d="M10 20v-5.5h4V20"/></svg>Home</span>'
    return (f'<div class="ln-ghost-top"><div class="ln-header">{logo_html("auto", 40)}<span class="ln-vr"></span>'
            f'<span class="ln-appline">SMART LOAN DECISION SUPPORT</span></div>{portal}</div>')


def _ghost_intro_html(role) -> str:
    """An intro page: header, then its three columns where the real ones sit."""
    from ui.role_select import ROLES, intro_hero_html, journey_html, arch_html
    r = ROLES.get(role)
    if not r:
        return _ghost_page_html(role)
    actions = f'<div class="ln-ghost-cta"><span class="ln-ghost-btn">{html.escape(r["go"])}</span></div>'
    back = '<div class="ln-ghost-back"><span class="ln-ghost-link"><i></i>Go back</span></div>'
    return ('<div class="ln-ghost-ed">' + _ghost_header_html(role, home=True) + '<div class="ln-ghost-grid">'
            f'<div class="g1">{back}{intro_hero_html(r)}{actions}</div>'
            f'<div class="g2">{arch_html()}</div>'
            f'<div class="g3">{journey_html(r)}</div></div></div>')


def _ghost_page_html(role) -> str:
    return '<div class="ln-ghost-ed">' + _ghost_header_html(role) + '</div>'


def play():
    """Draw the pending transition, if any. Always renders one zero-size
    container so the page layout is the same with or without it."""
    t = st.session_state.pop(KEY, None)
    with st.container(key="ln_tx"):
        if not t:
            st.markdown(BASE_CSS, unsafe_allow_html=True)
            return
        out = t["dir"]                                      # ghost leaves this way
        sign = -1 if out == "left" else 1
        kind = t.get("ghost", "page")
        if kind == "landing":
            inner = _ghost_landing_html()
        elif kind == "intro":
            inner = _ghost_intro_html(t.get("role"))
        else:
            inner = _ghost_page_html(t.get("role"))
        cls = "ln-ghost-landing" if kind == "landing" else "ln-ghost-page"
        st.markdown(BASE_CSS + _motion_css(sign) +
                    f'<div class="ln-ghost {cls} ln-ghost-{out}" aria-hidden="true">{inner}</div>',
                    unsafe_allow_html=True)


# Always present: keeps the ghost's container out of the layout flow,
# and stops a sideways scrollbar while screens move.
BASE_CSS = """
<style>
[data-testid="stLayoutWrapper"]:has(> .st-key-ln_tx), .st-key-ln_tx {
  position: absolute !important; width: 0 !important; height: 0 !important; overflow: visible !important;
  margin: 0 !important; padding: 0 !important; }
[data-testid="stAppViewContainer"], .stMain { overflow-x: clip; }
</style>
"""


def _motion_css(sign: int) -> str:
    # sign = -1: ghost leaves to the LEFT, new screen enters from the RIGHT.
    from ui.role_select import COLS
    c1, c2, c3 = COLS
    enter = -sign * ENTER_FROM
    ghost_to = sign * 140                                  # 100vw + the 40vw gradient edge
    stagger = "".join(
        f".ln-stagger > :nth-child({i}), .ln-steps > .ln-step:nth-child({i}) "
        f"{{ animation-delay: {FADE_START_MS + (i - 1) * STAGGER_MS}ms; }}\n" for i in range(1, 7))
    return f"""
<style>
:root {{ --ln-tx-slide: {SLIDE_MS}ms; --ln-tx-ghost: {GHOST_MS}ms; --ln-tx-fade: {FADE_MS}ms; --ln-tx-ease: {EASE}; }}
@keyframes lnEnter {{ from {{ transform: translateX({enter}vw); opacity: 0; }} 35% {{ opacity: 0.6; }}
                      to {{ transform: none; opacity: 1; }} }}
@keyframes lnGhost {{ from {{ transform: translateX(0); visibility: visible; }}
                      to {{ transform: translateX({ghost_to}vw); visibility: hidden; }} }}
@keyframes lnFadeUp {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: none; }} }}

/* the incoming screen: every top-level block except the ghost's own container */
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :not(:has(> .st-key-ln_tx)) {{
  animation: lnEnter var(--ln-tx-slide) var(--ln-tx-ease) both; }}
/* its main content settles in a beat later, one item after another */
.ln-stagger > *, .ln-steps > .ln-step {{ animation: lnFadeUp var(--ln-tx-fade) ease-out both; }}
{stagger}
/* the ghost of the screen being left: a full-window panel */
.ln-ghost {{ position: fixed; inset: 0; z-index: 999990; pointer-events: auto; will-change: transform;
  animation: lnGhost var(--ln-tx-ghost) var(--ln-tx-ease) forwards; }}
.ln-ghost::after {{ content: ""; position: absolute; top: 0; bottom: 0; width: 40vw; pointer-events: none; }}
.ln-ghost-left::after  {{ left: 100%;  background: linear-gradient(to right, var(--ln-ghost-bg), transparent); }}
.ln-ghost-right::after {{ right: 100%; background: linear-gradient(to left,  var(--ln-ghost-bg), transparent); }}
.ln-ghost .ln-stagger > * {{ animation: none !important; }}

/* -- the original landing (forest), laid out where its blocks sit -- */
.ln-ghost-landing {{ --ln-ghost-bg: var(--ln-land-deep); background: var(--ln-land-bg); }}
.ln-ghost-inner {{ max-width: 1200px; margin: 0 auto; padding: 112px 1rem 0; }}
.ln-ghost-nav {{ display: grid; grid-template-columns: 1fr; gap: 24px; max-width: 420px; margin: 48px auto 0; }}
.ln-ghost-nav > div {{ position: relative; box-sizing: border-box; height: 128px; padding: 26px 24px 0; display: flex; flex-direction: column;
  align-items: center; gap: 16px; color: var(--ln-land-ink); font-family: var(--ln-sans);
  border: 1px solid var(--ln-land-line); border-radius: 18px; background: var(--ln-land-fill); }}
.ln-ghost-nav span {{ font-size: clamp(19px, 1.9vw, 23px); font-weight: 800; letter-spacing: 0.06em; line-height: 1.6; }}
.ln-ghost-nav small {{ position: absolute; left: 0; right: 0; bottom: 20px; margin: 0 auto; max-width: 46ch; text-align: center;
  font-size: 14px; line-height: 1.45; color: var(--ln-land-soft); opacity: 0.8; }}
@media (max-width: 640px) {{ .ln-ghost-nav {{ grid-template-columns: 1fr; margin-top: 32px; }} .ln-ghost-nav > div {{ height: 128px; padding-top: 22px; }}
  .ln-ghost-nav small {{ bottom: 18px; }} }}

/* -- an ivory page: the header, and for an intro its three columns -- */
.ln-ghost-page {{ --ln-ghost-bg: var(--ln-bg); background: var(--ln-bg);
  --ln-sans: 'Manrope', 'Helvetica Neue', Arial, sans-serif; --ln-serif: 'Instrument Serif', Georgia, serif; font-family: var(--ln-sans); }}
.ln-ghost-page p, .ln-ghost-page h1, .ln-ghost-page li, .ln-ghost-page span {{ font-family: var(--ln-sans); }}
.ln-ghost-page .ln-display em {{ font-family: var(--ln-serif); }}
.ln-ghost-ed {{ max-width: 1360px; margin: 0 auto; padding: 44px 3rem 0; }}
.ln-ghost-top {{ position: relative; box-sizing: border-box; height: 64px; padding: 0 0 14px; margin-bottom: 20px;
  display: flex; justify-content: space-between; align-items: flex-start; }}
.ln-ghost-top::after {{ content: ""; position: absolute; left: 50%; bottom: 0; width: 100vw; transform: translateX(-50%);
  border-bottom: 1px solid var(--ln-rule); }}
.ln-ghost-portal {{ margin: 4px 42px 0 0; }}
.ln-ghost-grid {{ display: flex; }}
.ln-ghost-grid > * {{ box-sizing: border-box; min-width: 0; }}
.ln-ghost-grid > .g1 {{ flex: 0 0 {c1}%; padding: 44px 48px 40px 0; }}
.ln-ghost-grid > .g2 {{ flex: 0 0 {c2}%; margin-top: -18px; }}
.ln-ghost-grid > .g3 {{ flex: 0 0 {c3}%; padding: 40px 0 40px 36px; }}
.ln-ghost-cta {{ display: flex; align-items: center; justify-content: center; max-width: 450px; }}
.ln-ghost-btn {{ display: inline-flex; align-items: center; gap: 12px; height: 64px; padding: 0 44px; border-radius: 999px;
  background: var(--ln-btn); color: var(--ln-btn-ink); font: 600 17.5px var(--ln-sans); }}
.ln-ghost-back {{ height: 28px; margin: 0 0 34px; display: flex; align-items: center; }}
.ln-ghost-link {{ display: inline-flex; align-items: center; gap: 10px; color: var(--ln-accent); font: 600 15px var(--ln-sans); }}
.ln-ghost-btn i, .ln-ghost-link i {{ width: 18px; height: 12px; background: currentColor;
  -webkit-mask: var(--ln-arrow-r) center / contain no-repeat; mask: var(--ln-arrow-r) center / contain no-repeat; }}
.ln-ghost-link i {{ -webkit-mask-image: var(--ln-arrow-l); mask-image: var(--ln-arrow-l); }}
.ln-ghost-vr {{ width: 1px; height: 40px; background: var(--ln-rule); }}
@media (max-width: 900px) {{ .ln-ghost-grid {{ flex-direction: column; }} .ln-ghost-grid > .g2 {{ display: none; }}
  .ln-ghost-grid > .g1 {{ padding: 28px 0 8px; }} .ln-ghost-grid > .g3 {{ padding: 8px 0 24px; }} .ln-ghost-portal {{ display: none; }} }}
@media (max-width: 640px) {{ .ln-ghost-ed {{ padding-left: 1rem; padding-right: 1rem; }} }}

@media (prefers-reduced-motion: reduce) {{
  .ln-ghost {{ display: none; }}
  [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :not(:has(> .st-key-ln_tx)),
  .ln-stagger > *, .ln-steps > .ln-step {{ animation: lnFade 200ms ease-out both !important; animation-delay: 0ms !important; }}
  @keyframes lnFade {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
}}
</style>
"""
