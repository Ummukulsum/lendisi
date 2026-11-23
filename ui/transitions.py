# ============================================================
# ui/transitions.py — directional slide between the landing page
# and the two experiences (analyst / applicant)
#
# Streamlit replaces a screen on the server and re-renders it, so
# the old screen cannot be animated out once a button is pressed.
# The slide is therefore staged on the NEW screen's first render:
#
#   1. A "ghost" of the screen being left is drawn as a fixed,
#      full-viewport panel on top (the landing's green composition,
#      or a plain panel in the page colour when going back home).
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

import streamlit as st

KEY = "ln_tx"                 # session key for the pending transition
DIRS = ("left", "right")      # direction the OLD screen leaves towards


def start(direction: str, ghost: str):
    """Request a transition for the next render.
    direction: where the current screen leaves to ("left" | "right").
    ghost:     "landing" (draw the landing's composition) or "page" (plain panel)."""
    if direction in DIRS:
        st.session_state[KEY] = {"dir": direction, "ghost": ghost}


def home_direction(role) -> str:
    """Going back home reverses the way in: the analyst screen leaves to
    the right (the landing returns from the left); the applicant screen
    leaves to the left."""
    return "right" if role == "analyst" else "left"


def _ghost_landing_html(night: bool) -> str:
    from ui.role_select import hero_html
    return (f'<div class="ln-ghost-inner">{hero_html()}'
            '<div class="ln-ghost-nav">'
            '<div><span>ANALYST VIEW</span><i class="ln-arrow ln-arrow-l"></i>'
            '<small>Model performance, fairness and live decisions</small></div>'
            '<div><span>APPLICANT VIEW</span><i class="ln-arrow ln-arrow-r"></i>'
            '<small>Check a loan, see why, and what would change it</small></div></div></div>')


def play():
    """Draw the pending transition, if any. Always renders one zero-size
    container so the page layout is the same with or without it."""
    t = st.session_state.pop(KEY, None)
    with st.container(key="ln_tx"):
        if not t:
            st.markdown(BASE_CSS, unsafe_allow_html=True)
            return
        night = bool(st.session_state.get("night"))
        out = t["dir"]                                      # ghost leaves this way
        sign = -1 if out == "left" else 1
        inner = _ghost_landing_html(night) if t["ghost"] == "landing" else ""
        kind = "ln-ghost-landing" if t["ghost"] == "landing" else "ln-ghost-page"
        st.markdown(BASE_CSS + _motion_css(sign) +
                    f'<div class="ln-ghost {kind} ln-ghost-{out}" aria-hidden="true">{inner}</div>',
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
/* the ghost of the screen being left */
.ln-ghost {{ position: fixed; inset: 0; z-index: 999990; pointer-events: auto; will-change: transform;
  animation: lnGhost var(--ln-tx-ghost) var(--ln-tx-ease) forwards; }}
.ln-ghost::after {{ content: ""; position: absolute; top: 0; bottom: 0; width: 40vw; pointer-events: none; }}
.ln-ghost-left::after  {{ left: 100%;  background: linear-gradient(to right, var(--ln-ghost-bg), transparent); }}
.ln-ghost-right::after {{ right: 100%; background: linear-gradient(to left,  var(--ln-ghost-bg), transparent); }}
.ln-ghost-landing {{ --ln-ghost-bg: var(--ln-land-deep); background: var(--ln-land-bg); }}
.ln-ghost-page {{ --ln-ghost-bg: var(--ln-bg); background: var(--ln-band) 0 0 / 100% 200px no-repeat, var(--ln-bg); }}
/* laid out to sit exactly where the real landing's blocks are (header row + Streamlit spacing) */
.ln-ghost-inner {{ max-width: 1200px; margin: 0 auto; padding: 112px 1rem 0; }}
.ln-ghost-nav {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; max-width: 880px; margin: 56px auto 0; }}
.ln-ghost-nav > div {{ position: relative; height: 200px; padding: 38px 20px 0; display: flex; flex-direction: column;
  align-items: center; gap: 16px; color: var(--ln-land-ink); font-family: var(--ln-sans); }}
.ln-ghost-nav span {{ font-size: clamp(19px, 1.9vw, 23px); font-weight: 800; letter-spacing: 0.06em; line-height: 1.6; }}
.ln-ghost-nav small {{ position: absolute; left: 0; right: 0; bottom: 30px; margin: 0 auto; max-width: 32ch; text-align: center;
  font-size: 14px; line-height: 1.45; color: var(--ln-land-soft); opacity: 0.8; }}
@media (max-width: 640px) {{ .ln-ghost-nav {{ grid-template-columns: 1fr; margin-top: 32px; }} .ln-ghost-nav > div {{ height: 176px; padding-top: 26px; }}
  .ln-ghost-nav small {{ bottom: 24px; }} }}

@media (prefers-reduced-motion: reduce) {{
  .ln-ghost {{ display: none; }}
  [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :not(:has(> .st-key-ln_tx)),
  .ln-stagger > *, .ln-steps > .ln-step {{ animation: lnFade 200ms ease-out both !important; animation-delay: 0ms !important; }}
  @keyframes lnFade {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
}}
</style>
"""
