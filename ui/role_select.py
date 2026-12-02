# ============================================================
# ui/role_select.py — Screen 1: landing + role intros
#
#   render()        the landing (original design): full-window forest
#                   gradient, logo, promise, and the two ways in
#                   (Analyst view ←, Applicant view →)
#   render_intro()  the chosen view, in the editorial layout shared with
#                   the rest of the app:
#
#   | pill, headline, description, benefits, actions | building | journey |
#   |                    46%                         |   22%    |   32%   |
#
# Choosing a view slides the landing away and going back slides the
# intro away (ui/transitions.py). The transition "ghost" redraws the
# screen being left, so hero_html(), intro_hero_html(), journey_html()
# and COLS are shared with it.
# ============================================================

import html

import streamlit as st

from ui.architecture import ARCH_CSS, finance_svg
from ui.theme import logo_html

COLS = [46, 22, 32]        # intro: left text | building | journey (also used by the ghost)

# ── Landing styles (original design) ──────────────────────────
LANDING_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');
/* the landing keeps its original type: Inter, with Playfair Display for the promise */
.ln-ghost-landing { --ln-sans: 'Inter', 'Helvetica Neue', Arial, sans-serif; --ln-serif: 'Playfair Display', Georgia, serif; }
:root { --ln-forest: #14532D; --ln-sage: #86A897; --ln-mist: #E6EDE8; --ln-mist-ink: #14532D;
        --ln-sage-ink: #0F2A1B; --ln-pill: #14532D; --ln-pill-hover: #0F3F22;
        --ln-land-bg: radial-gradient(120% 85% at 50% -10%, #E8F5E9 0%, #CDE9CF 50%, #A5D6A7 100%);
        --ln-land-deep: #CDE9CF; --ln-land-accent: #2E7D32; --ln-land-ink: #0F3D14; --ln-land-soft: #3D5A43;
        --ln-land-chrome: #1B5E20; --ln-land-line: rgba(27, 94, 32, 0.32); --ln-land-line-hi: rgba(27, 94, 32, 0.62);
        --ln-land-fill: rgba(250, 248, 242, 0.62); --ln-land-glow: rgba(46, 125, 50, 0.16); --ln-land-focus: #1B5E20;
        --ln-land-panel: rgba(250, 248, 242, 0.7); --ln-land-hoverfill: rgba(27, 94, 32, 0.05);
        --ln-land-ease: cubic-bezier(0.22, 1, 0.36, 1); }

/* ---- hero (also drawn inside the transition ghost) ---- */
.ln-landhero { max-width: 700px; margin: 0 auto; display: flex; flex-direction: column; align-items: center; gap: 18px; text-align: center; }
.ln-landhero .ln-hero-logo { align-self: center; margin-bottom: 30px; }
.ln-landhero .ln-hero-logo .ln-logo { display: block; }
/* the tagline sits under the word mark, starting at the L (48.3% into the logo) */
.ln-landhero .ln-brandlock { position: relative; }
.ln-landhero .ln-kicker.ln-tagline { position: absolute; left: 48.3%; top: 41px; white-space: nowrap;
  font-size: 12px; letter-spacing: 0.22em; }
@media (max-width: 640px) { .ln-landhero .ln-kicker.ln-tagline { font-size: 9.5px; letter-spacing: 0.08em; } }
.ln-landhero .ln-kicker { font-size: 12px; font-weight: 600; letter-spacing: 0.22em; text-transform: uppercase;
  color: var(--ln-land-soft); }
.ln-landhero h1 { font-family: var(--ln-serif) !important; font-size: clamp(32px, 4.3vw, 54px); line-height: 1.08;
  font-weight: 700; letter-spacing: -0.015em; margin: 0; padding: 0; color: var(--ln-land-ink); }
.ln-landhero h1 em { font-style: normal; color: var(--ln-land-accent); }
.ln-landhero p { font-size: 16px; line-height: 1.65; color: var(--ln-land-soft); margin: 4px auto 0; max-width: 58ch; }
.ln-ghost .ln-stagger > * { animation: none !important; }

/* ---- the two ways in ---- */
.st-key-ln_nav { max-width: 420px; width: 100%; margin: 48px auto 0; }
.st-key-ln_nav [data-testid="stHorizontalBlock"] { gap: 24px !important; }
.st-key-ln_opt_analyst, .st-key-ln_opt_applicant { position: relative; gap: 0 !important;
  transition: opacity .45s ease; }
.stApp .st-key-btn_analyst button, .stApp .st-key-btn_applicant button {
  min-height: 128px; width: 100%; padding: 26px 24px 66px !important; border-radius: 18px !important;
  display: flex; flex-direction: column; align-items: center; justify-content: flex-start; gap: 16px;
  background: var(--ln-land-fill) !important; border: 1px solid var(--ln-land-line) !important;
  box-shadow: none !important;
  color: var(--ln-land-ink) !important;
  transition: background .45s ease, border-color .45s ease; }
.st-key-btn_analyst button p, .st-key-btn_applicant button p {
  color: var(--ln-land-ink) !important; font-size: clamp(19px, 1.9vw, 23px) !important; font-weight: 800;
  letter-spacing: 0.06em; transition: transform .45s var(--ln-land-ease); }
.ln-opt-note { position: absolute; left: 0; right: 0; bottom: 20px; margin: 0 auto !important; max-width: 46ch;
  text-align: center; font-size: 14px !important; line-height: 1.45 !important; color: var(--ln-land-soft); pointer-events: none;
  opacity: 0.8; transition: opacity .45s ease; }
.st-key-ln_opt_analyst [data-testid="stMarkdownContainer"], .st-key-ln_opt_applicant [data-testid="stMarkdownContainer"] { margin: 0; }
/* hover / keyboard focus: the chosen side lights up, the other side steps back */
.stApp .st-key-btn_analyst button:is(:hover, :focus-visible) {
  background: radial-gradient(90% 120% at 0% 50%, var(--ln-land-glow), var(--ln-land-fill) 70%) !important;
  border-color: var(--ln-land-line-hi) !important; }
.stApp .st-key-btn_applicant button:is(:hover, :focus-visible) {
  background: radial-gradient(90% 120% at 100% 50%, var(--ln-land-glow), var(--ln-land-fill) 70%) !important;
  border-color: var(--ln-land-line-hi) !important; }
.st-key-ln_nav button:is(:hover, :focus-visible) p { transform: scale(1.05); }
.st-key-ln_opt_analyst:has(button:is(:hover, :focus-visible)) .ln-opt-note,
.st-key-ln_opt_applicant:has(button:is(:hover, :focus-visible)) .ln-opt-note { opacity: 1; }
.st-key-ln_nav:has(.st-key-btn_analyst button:is(:hover, :focus-visible)) .st-key-ln_opt_applicant,
.st-key-ln_nav:has(.st-key-btn_applicant button:is(:hover, :focus-visible)) .st-key-ln_opt_analyst { opacity: 0.45; }
.st-key-ln_nav button:focus-visible { outline: 2px solid var(--ln-land-focus) !important; outline-offset: 4px; }
@media (max-width: 640px) {
  .st-key-ln_nav { margin-top: 32px; }
  .stApp .st-key-btn_analyst button, .stApp .st-key-btn_applicant button { min-height: 128px; padding: 22px 16px 68px !important; }
  .ln-opt-note { bottom: 18px; }
}
@media (prefers-reduced-motion: reduce) {
  .st-key-ln_nav button p, .st-key-ln_opt_analyst, .st-key-ln_opt_applicant { transition: none !important; }
}

/* ---- about this prototype, on the green ---- */
.st-key-ln_about { max-width: 700px; width: 100%; margin: 32px auto 0; }
.st-key-ln_about details { background: var(--ln-land-panel); border: 1px solid var(--ln-land-line) !important; }
.st-key-ln_about summary:hover { background: var(--ln-land-hoverfill); }
.st-key-ln_about *, .st-key-ln_about summary p { color: var(--ln-land-chrome) !important; }
.st-key-ln_about table td, .st-key-ln_about table th { border-color: var(--ln-land-line) !important; background: transparent !important; }

</style>
"""

NIGHT_LANDING = """
<style>
:root { --ln-forest: #103F24; --ln-sage: #1B3527; --ln-mist: #102419; --ln-mist-ink: #4ADE80;
        --ln-sage-ink: #E8F5EC; --ln-pill: #166534; --ln-pill-hover: #15803D;
        --ln-land-bg: radial-gradient(120% 85% at 50% -10%, #0F3A22 0%, #0A2716 50%, #04170B 100%);
        --ln-land-deep: #0A2716; --ln-land-accent: #4ADE80; --ln-land-ink: #FFFFFF; --ln-land-soft: #A9C4B3;
        --ln-land-chrome: #E3EEE7; --ln-land-line: rgba(255, 255, 255, 0.30); --ln-land-line-hi: rgba(255, 255, 255, 0.55);
        --ln-land-fill: rgba(255, 255, 255, 0.04); --ln-land-glow: rgba(34, 197, 94, 0.20); --ln-land-focus: #FFFFFF;
        --ln-land-panel: rgba(0, 0, 0, 0.14); --ln-land-hoverfill: rgba(255, 255, 255, 0.05); }
</style>
"""

# The landing fills the whole window with its gradient (pale green by day, deep forest by night).
LANDING_PAGE_BG = """
<style>
:root { --ln-sans: 'Inter', 'Helvetica Neue', Arial, sans-serif; --ln-serif: 'Playfair Display', Georgia, serif; }
/* as before: text in spans (the kicker) keeps Streamlit's own face here */
.stApp { font-variant-numeric: normal; }
.st-key-ln_land [data-testid="stMarkdownContainer"], .st-key-ln_about [data-testid="stMarkdownContainer"] { font-family: "Source Sans", sans-serif; }
.block-container { max-width: 1200px; padding-top: 3.5rem !important; padding-left: 5rem !important; padding-right: 5rem !important; }
@media (max-width: 640px) { .block-container { padding-left: 1rem !important; padding-right: 1rem !important; } }
/* the landing's header is just the day/night switch, in white, with no rule under it */
.st-key-ln_top { min-height: 0 !important; height: 40px; padding: 0 !important; margin: 0 !important; }
.st-key-ln_top::after { display: none !important; }
.st-key-nav_theme button [data-testid="stMarkdownContainer"] { position: static !important; width: auto !important; height: auto !important;
  overflow: visible !important; clip: auto !important; }
.st-key-nav_theme button { padding: 0 !important; min-height: 40px !important; }
.st-key-ln_nav_links { min-height: 0 !important; }
.st-key-nav_theme button [data-testid="stIconMaterial"] { font-size: 16px !important; width: 16px; height: 16px; line-height: 16px; color: inherit !important; }
.stApp, [data-testid="stAppViewContainer"] { background: var(--ln-land-deep) !important; }
[data-testid="stAppViewContainer"] { background: var(--ln-land-bg) !important; background-attachment: fixed !important; }
[data-testid="stHeader"], [data-testid="stMain"] { background: transparent !important; }
/* fixed header height on the landing, so the transition ghost can sit exactly on top of it */
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(.st-key-ln_top) {
  height: 40px; overflow: visible; }
/* style-only blocks take no space here (day and night inject a different number of them) */
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(style) {
  display: none; }
.ln-landhero h1 [data-testid="stHeaderActionElements"] { display: none; }
[data-testid="stHeader"] *, .st-key-nav_theme button, .st-key-nav_theme button p,
.st-key-nav_theme button span { color: var(--ln-land-chrome) !important; }
.st-key-nav_analyst button { min-height: 34px !important; padding: 0 16px !important; border-radius: 999px !important;
  border: 1px solid var(--ln-land-line) !important; background: var(--ln-land-fill) !important;
  transition: background .3s ease, border-color .3s ease; }
.st-key-nav_analyst button:is(:hover, :focus-visible) { border-color: var(--ln-land-line-hi) !important;
  background: var(--ln-land-glow) !important; }
.st-key-nav_analyst button, .st-key-nav_analyst button p, .st-key-nav_analyst button span {
  color: var(--ln-land-chrome) !important; font-size: 14px !important; font-weight: 600 !important; }
.st-key-nav_analyst button [data-testid="stIconMaterial"] { font-size: 17px !important; }
</style>
"""

# ── Intro styles (editorial) ──────────────────────────────────
INTRO_CSS = """
<style>
/* ---- the shared split layout ---- */
.st-key-ln_split > [data-testid="stHorizontalBlock"] { gap: 0 !important; align-items: stretch; }
.st-key-ln_split [data-testid="stColumn"]:nth-child(1) { padding: 44px 48px 40px 0; }
.st-key-ln_split [data-testid="stColumn"]:nth-child(2) { margin-top: -18px; }
.st-key-ln_split [data-testid="stColumn"]:nth-child(3) { padding: 40px 0 40px 36px; }
.ln-arch-col { height: clamp(640px, calc(100vh - 128px), 860px); }

/* ---- left: pill, display headline, description, benefits ---- */
.ln-pill { display: inline-flex; align-items: center; gap: 10px; padding: 9px 18px 9px 14px; border-radius: 999px;
  background: var(--ln-pale); color: var(--ln-ink); font-size: 15px; font-weight: 600; margin: 0 0 30px; }
.ln-pill svg { width: 22px; height: 22px; }
.ln-display { font-family: var(--ln-sans) !important; font-size: clamp(38px, 3.9vw, 58px) !important; line-height: 1.04 !important;
  font-weight: 600 !important; letter-spacing: -0.042em !important; color: var(--ln-ink) !important; margin: 0 !important;
  padding: 0 !important; text-wrap: balance; }
.ln-display .l1 { display: block; text-wrap: balance; }
.ln-display em { display: block; font-family: var(--ln-serif); font-style: italic; font-weight: 400; letter-spacing: -0.012em;
  font-size: 1.08em; line-height: 1.02; color: var(--ln-serif-ink); }
.ln-display [data-testid="stHeaderActionElements"] { display: none; }
.ln-lede { font-size: 18px !important; line-height: 1.6 !important; color: var(--ln-muted) !important; margin: 26px 0 0 !important;
  max-width: 46ch; }
.ln-benefit-block { display: inline-flex; flex-direction: column; max-width: 100%; }
.ln-short-rule { width: 100%; height: 1px; background: var(--ln-ink); margin: 34px 0 30px; opacity: 0.55; }
.ln-benefits { display: flex; list-style: none; margin: 0 0 40px !important; padding: 0 !important; }
.ln-benefits li { flex: 0 1 150px; box-sizing: border-box; display: flex; flex-direction: column; align-items: center; gap: 12px; text-align: center;
  padding: 2px 18px; margin: 0 !important; font-size: 15px; line-height: 1.35; color: var(--ln-ink); }
.ln-benefits li + li { border-left: 1px solid var(--ln-rule); }
.ln-benefits li:first-child { padding-left: 0; }
.ln-benefits svg { width: 34px; height: 34px; color: var(--ln-accent); }

/* ---- actions: one primary pill, centred under the benefits (which are 3 x 150px wide) ---- */
.st-key-ln_cta { max-width: 450px; justify-content: center; align-items: center; }
.st-key-ln_cta .stButton > button[kind="primary"] { min-height: 64px; padding-left: 44px !important; padding-right: 44px !important; }
.st-key-ln_cta .stButton > button[kind="primary"] p { font-size: 17.5px; }
.st-key-ln_cta .stButton > button[kind="primary"]::after { display: none !important; }
/* ---- "Go back", above the pill ---- */
.st-key-ln_back { margin: 0 0 18px; }
.st-key-ln_back .stButton > button[kind="tertiary"] { gap: 10px; padding: 0 !important; min-height: 28px; }
.st-key-ln_back .stButton > button[kind="tertiary"] p { font-size: 15px; font-weight: 600; }
.st-key-ln_back .stButton > button[kind="tertiary"]::before {
  content: ""; flex: none; width: 18px; height: 12px; background: currentColor;
  -webkit-mask: var(--ln-arrow-l) center / contain no-repeat; mask: var(--ln-arrow-l) center / contain no-repeat;
  transition: transform var(--ln-t) var(--ln-ease); }
.st-key-ln_back .stButton > button[kind="tertiary"]:hover::before { transform: translateX(-4px); }
.st-key-ln_back .stButton > button[kind="tertiary"]:hover { text-decoration: none; }
.ln-cta-note { font-size: 14px !important; color: var(--ln-muted) !important; margin: 18px 0 0 !important; max-width: 52ch; }

/* ---- right: the journey ---- */
.ln-jlabel { display: flex; align-items: center; gap: 18px; margin: 34px 0 34px; font-size: 13px; font-weight: 700;
  letter-spacing: 0.26em; text-transform: uppercase; color: var(--ln-ink); }
.ln-jlabel::after { content: ""; flex: 1; height: 1px; background: var(--ln-rule); }
.ln-jsteps { list-style: none; margin: 0 !important; padding: 0 !important; position: relative; display: flex !important; flex-direction: column; gap: 22px; }
/* the connecting line runs from the first marker's centre to the last one's */
.ln-jsteps li { position: relative; }
.ln-jsteps li:not(:first-child)::before, .ln-jsteps li:not(:last-child)::after {
  content: ""; position: absolute; left: 23.25px; width: 1.5px; background: var(--ln-accent); opacity: 0.85; }
.ln-jsteps li:not(:first-child)::before { top: -22px; height: calc(50% + 22px); }
.ln-jsteps li:not(:last-child)::after { top: 50%; bottom: 0; }
.ln-jsteps li { display: grid; grid-template-columns: 48px minmax(0, 1fr); gap: 22px; align-items: center; margin: 0 !important; }
.ln-jnum { position: relative; z-index: 1; width: 48px; height: 48px; border-radius: 50%; background: var(--ln-btn); color: var(--ln-btn-ink);
  display: grid; place-items: center; font-size: 15px; font-weight: 700; letter-spacing: 0.02em; }
.ln-jcard { display: grid; grid-template-columns: 46px minmax(0, 1fr); gap: 18px; align-items: center;
  padding: 22px 22px 22px 22px; border-radius: var(--ln-r-card); background: var(--ln-surface); }
.ln-jcard svg { width: 46px; height: 46px; color: var(--ln-ink); }
.ln-jcard b { display: block; font-size: 17px; line-height: 1.25; font-weight: 700; letter-spacing: -0.015em; color: var(--ln-ink); }
.ln-jcard small { display: block; font-size: 14.5px; line-height: 1.5; color: var(--ln-muted); margin-top: 8px; }


@media (max-width: 1100px) {
  .ln-jcard { grid-template-columns: 1fr; gap: 12px; }
  .ln-jcard svg { width: 40px; height: 40px; }
}
@media (max-width: 900px) {
  .st-key-ln_split > [data-testid="stHorizontalBlock"] { flex-direction: column; }
  .st-key-ln_split [data-testid="stColumn"]:nth-child(1) { padding: 28px 0 8px; }
  .st-key-ln_split [data-testid="stColumn"]:nth-child(2) { display: none; }
  .st-key-ln_split [data-testid="stColumn"]:nth-child(3) { padding: 8px 0 24px; }
  .ln-benefits li { padding: 2px 10px; font-size: 14px; }
  .ln-jcard { grid-template-columns: 40px minmax(0, 1fr); padding: 18px; }
}
@media (max-width: 640px) { .st-key-ln_cta { max-width: none; } }
@media (prefers-reduced-motion: reduce) {
  .st-key-ln_back .stButton > button::before { transition: none !important; }
}
</style>
"""

# Thin line icons drawn for Lendisi (stroke = currentColor, so they follow day/night)
_SVG = ('<svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" '
        'stroke-linejoin="round" aria-hidden="true">{}</svg>')
ICONS = {
    # benefits
    "shield": _SVG.format('<path d="M24 5l15 5v11c0 10-6.5 17-15 21-8.5-4-15-11-15-21V10z"/><path d="M17 24l5 5 9-10"/>'),
    "bulb": _SVG.format('<path d="M24 12a10 10 0 0 0-6 18c1.5 1.2 2 2.6 2 4.5h8c0-1.9.5-3.3 2-4.5a10 10 0 0 0-6-18z"/>'
                        '<path d="M20 39h8M21 43h6M24 3v3M10 9l2 2M38 9l-2 2M5 21h3M40 21h3"/>'),
    "routes": _SVG.format('<path d="M24 4v40M17 44h14"/><path d="M24 9h13l5 5-5 5H24"/>'
                          '<path d="M24 23H11l-5 5 5 5h13"/>'),          # a signpost: more than one way
    "assistant": _SVG.format('<path d="M8 9h32a3 3 0 0 1 3 3v19a3 3 0 0 1-3 3H22l-8 7v-7H8a3 3 0 0 1-3-3V12a3 3 0 0 1 3-3z"/>'
                             '<rect x="15" y="16" width="18" height="12" rx="4"/><circle cx="20.5" cy="22" r="1.4"/>'
                             '<circle cx="27.5" cy="22" r="1.4"/><path d="M24 16v-3"/><circle cx="24" cy="12" r="1"/>'
                             '<path d="M12 22h3M33 22h3"/>'),
    "growth": _SVG.format('<path d="M6 42h36"/><path d="M10 42V32M17 42V27M24 42V30M31 42V23M38 42V17"/>'
                          '<path d="M8 25l10-8 7 4 15-12"/><path d="M33 9h7v7"/>'),
    "gauge": _SVG.format('<path d="M8 32a16 16 0 0 1 32 0"/><path d="M24 32l8-10"/><circle cx="24" cy="32" r="2.5"/>'
                         '<path d="M6 40h36"/>'),
    "scale": _SVG.format('<path d="M24 7v34M15 41h18M10 13h28"/><circle cx="24" cy="7" r="2"/>'
                         '<path d="M10 13l-6 13h12zM38 13l-6 13h12z"/>'),
    "pulse": _SVG.format('<rect x="5" y="9" width="38" height="26" rx="3"/><path d="M18 42h12M24 35v7"/>'
                         '<path d="M10 23h7l3-6 5 12 4-8 2 2h7"/>'),
    # journey
    "profile": _SVG.format('<path d="M12 4h17l9 9v31H12z"/><path d="M29 4v9h9"/><circle cx="25" cy="23" r="5"/>'
                           '<path d="M17 36c1.5-4.5 4.5-6.5 8-6.5s6.5 2 8 6.5"/>'),
    "inspect": _SVG.format('<circle cx="20" cy="20" r="14"/><path d="M30 30l12 12"/>'
                           '<path d="M14 26v-6M20 26V13M26 26v-9"/>'),
    "idea": _SVG.format('<path d="M24 12a10 10 0 0 0-6 18c1.5 1.2 2 2.6 2 4.5h8c0-1.9.5-3.3 2-4.5a10 10 0 0 0-6-18z"/>'
                        '<path d="M20 39h8M21 43h6M24 3v3M10 9l2 2M38 9l-2 2M5 21h3M40 21h3"/>'),
    "lock": _SVG.format('<rect x="10" y="21" width="28" height="22" rx="3"/><path d="M16 21v-6a8 8 0 0 1 16 0v6"/>'
                        '<circle cx="24" cy="31" r="2.5"/><path d="M24 33.5V37"/>'),
    "assess": _SVG.format('<path d="M10 4h20l8 8v32H10z"/><path d="M30 4v8h8"/><path d="M16 22h16M16 29h16M16 36h9"/>'
                          '<path d="M31 35l3 3 5-6"/>'),
    "explain": _SVG.format('<path d="M6 40h36"/><path d="M11 40V22h7v18M21 40V12h7v28M31 40V27h7v13"/>'),
    # pills
    "people": ('<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><circle cx="9" cy="8" r="3.6"/>'
               '<path d="M2.5 19.5c.6-3.6 3.3-5.6 6.5-5.6s5.9 2 6.5 5.6z"/><circle cx="16.8" cy="9" r="2.8"/>'
               '<path d="M16.4 13.6c2.7 0 4.6 1.6 5.1 4.6h-4.4c-.2-1.8-.9-3.4-2.1-4.5.4-.07.9-.1 1.4-.1z"/></svg>'),
    "chart": ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
              'aria-hidden="true"><path d="M3 20h18M6 20v-6M11 20V8M16 20v-9M21 20V5"/></svg>'),
}

ROLES = {
    "applicant": dict(
        pill="Applicant view", pill_icon="people",
        headline="Understand your loan.", accent="Plan your next step.",
        lede="Get a clear explanation of your result for personal, credit card, car or business financing, "
             "and explore ways to improve your eligibility.",
        benefits=[("shield", "Transparent results"), ("bulb", "Actionable insights"), ("routes", "Explore options")],
        journey_label="Your loan journey",
        steps=[("profile", "Enter your financial information",
                "Tell us about yourself, your income, debts, and the loan you want. "
                "None of the personal details will be stored."),
               ("inspect", "Understand your loan assessment",
                "Get to know more about your results and understand it deeply."),
               ("assistant", "Explore alternative paths",
                "Chat with the AI advisor and see what changes can be made to help you get approved.")],
        go="Start my application", screen="form"),
    "analyst": dict(
        pill="Analyst view", pill_icon="chart",
        headline="Inspect how models decide.", accent="Audit their fairness.",
        lede="Review test accuracy, core feature weights, and strict fairness compliance across personal, "
             "car, and business loan portfolios.",
        benefits=[("gauge", "Model accuracy"), ("scale", "Fairness checks"), ("pulse", "Live monitoring")],
        journey_label="Your review path",
        steps=[("lock", "Enter the passcode",
                "For an authorized access environment for credit analysts, researchers, and policymakers."),
               ("scale", "Check performance and fairness",
                "Inspect model accuracy, feature importance (SHAP), and demographic fairness boundaries."),
               ("pulse", "Monitor live decisions",
                "Track anonymous credit outcomes, fairness alerts, and automated safety audits.")],
        go="Open the dashboard", screen="analyst"),
}




def _css():
    """Intro styles, plus the landing's (the slide-in ghost redraws the landing)."""
    st.markdown(INTRO_CSS + ARCH_CSS + LANDING_CSS, unsafe_allow_html=True)
    if st.session_state.get("night"):
        st.markdown(NIGHT_LANDING, unsafe_allow_html=True)


# ── Landing ───────────────────────────────────────────────────
def hero_html() -> str:
    """Logo, promise and description. Shared with the transition ghost
    (ui/transitions.py), so the screen that slides away is this one."""
    night = bool(st.session_state.get("night"))
    return ('<div class="ln-landhero ln-stagger">'
            f'<div class="ln-hero-logo"><div class="ln-brandlock">{logo_html("white" if night else "forest", 64)}'
            '<span class="ln-kicker ln-tagline">Smart loan decision support</span></div></div>'
            '<h1>See why your loan declined,<br>and <em>what would change it.</em></h1>'
            '<p>No more guessing why a loan was declined. Lendisi walks you through every factor behind '
            'a decision and maps out the simplest path to getting approved.</p>'
            '</div>')


def render(go_to):
    # the intro styles too: going back home, the intro slides away over this page
    st.markdown(LANDING_CSS + INTRO_CSS + ARCH_CSS, unsafe_allow_html=True)
    if st.session_state.get("night"):
        st.markdown(NIGHT_LANDING, unsafe_allow_html=True)
    st.markdown(LANDING_PAGE_BG, unsafe_allow_html=True)
    with st.container(key="ln_land"):
        st.markdown(hero_html(), unsafe_allow_html=True)
        # The applicant card is the one way in on the page; analysts use the
        # "Analyst portal" link in the header (app.py, analyst_portal_button()).
        with st.container(key="ln_nav"):
            with st.container(key="ln_opt_applicant"):
                if st.button("APPLICANT VIEW", key="btn_applicant", width="stretch"):
                    _choose("applicant", go_to)
                st.markdown('<p class="ln-opt-note">Check your loan odds, inspect key factors, and discover ways to improve approval rate.</p>',
                            unsafe_allow_html=True)

    with st.container(key="ln_about"):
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


def analyst_portal_button(go_to):
    """The analysts' way in, in the landing header next to the day/night switch.
    It opens the analyst intro (then the passcode-gated dashboard, ui/analyst_view.py),
    with the same slide as the old Analyst View card."""
    if st.button("Analyst portal", key="nav_analyst", type="tertiary", icon=":material/insights:",
                 help="Model performance, fairness and live decisions"):
        _choose("analyst", go_to)


def _choose(role, go_to):
    from ui import transitions
    st.session_state.intro_role = role
    # Analyst: the landing leaves to the left and the analyst side comes in from the right.
    # Applicant: the mirror image.
    transitions.start("left" if role == "analyst" else "right", ghost="landing")
    go_to("role_intro")


# ── Intro pieces (also drawn by the transition ghost) ─────────
def intro_hero_html(c: dict) -> str:
    pill = (f'<span class="ln-pill">{ICONS[c["pill_icon"]]}{html.escape(c["pill"])}</span>'
            if c.get("pill") else "")
    benefits = ""
    if c.get("benefits"):
        benefits = ('<ul class="ln-benefits">' + "".join(
            f'<li>{ICONS[i]}<span>{html.escape(t)}</span></li>' for i, t in c["benefits"]) + '</ul>')
    return (f'<div class="ln-stagger">{pill}'
            f'<h1 class="ln-display"><span class="l1">{html.escape(c["headline"])}</span><em>{html.escape(c["accent"])}</em></h1>'
            f'<p class="ln-lede">{html.escape(c["lede"])}</p>'
            f'<div class="ln-benefit-block"><div class="ln-short-rule"></div>{benefits}</div></div>')


def journey_html(c: dict) -> str:
    steps = "".join(
        f'<li><span class="ln-jnum">{i:02d}</span><div class="ln-jcard">{ICONS[icon]}'
        f'<div><b>{html.escape(head)}</b><small>{html.escape(note)}</small></div></div></li>'
        for i, (icon, head, note) in enumerate(c["steps"], 1))
    return (f'<div class="ln-jlabel">{html.escape(c["journey_label"])}</div>'
            f'<ol class="ln-jsteps ln-stagger">{steps}</ol>')


def arch_html() -> str:
    return f'<div class="ln-arch-col">{finance_svg()}</div>'


def _split(c: dict, actions, back=None):
    """The three-column composition; back() draws the "Go back" link above the
    text and actions() the button under it."""
    with st.container(key="ln_split"):
        left, mid, right = st.columns(COLS, gap=None)
        with left:
            if back:
                with st.container(key="ln_back"):
                    back()
            st.markdown(intro_hero_html(c), unsafe_allow_html=True)
            with st.container(key="ln_cta", horizontal=True, vertical_alignment="center"):
                actions()
            if c.get("note"):
                st.markdown(f'<p class="ln-cta-note">{html.escape(c["note"])}</p>', unsafe_allow_html=True)
        with mid:
            st.markdown(arch_html(), unsafe_allow_html=True)
        with right:
            st.markdown(journey_html(c), unsafe_allow_html=True)


# ── Role intro ────────────────────────────────────────────────
def render_intro(go_to):
    _css()
    role = st.session_state.get("intro_role")
    if role not in ROLES:
        go_to("role_select")
        return
    r = ROLES[role]

    def actions():
        if st.button(r["go"], type="primary", key="intro_go"):
            st.session_state.role = role
            if role == "analyst" and not st.session_state.get("analyst_ok"):
                st.session_state.analyst_loading = True    # one short loading screen before the passcode
            go_to(r["screen"])

    def back():
        if st.button("Go back", type="tertiary", key="intro_back"):
            from ui import transitions
            transitions.start(transitions.home_direction(role), ghost="intro", role=role)
            go_to("role_select")

    _split(r, actions, back)

