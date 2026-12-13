# ============================================================
# ui/theme.py — Lendisi visual system
# "Modern editorial fintech, architectural minimalism"
#
# DESIGN TOKENS (CSS variables on :root, re-set for night mode).
# Every screen styles itself with these; change a value here and the
# whole app follows.
#
#   colour   day palette: #E8F5E9 page · #A5D6A7 sage · #66BB6A bright, with deep greens for text
#            --ln-bg        pale green page (#E8F5E9)
#            --ln-surface   warm beige (#FAF8F2): inputs, cards, panels — the accent to the greens
#            --ln-beige     the deeper beige (#F3F0E7) for quiet bands
#            --ln-pale      light green tint: quiet highlights, pills
#            --ln-sage / --ln-sage-deep   #A5D6A7 / #66BB6A
#            --ln-ink       deep forest text      --ln-muted  secondary text
#            --ln-rule      thin neutral borders and dividers
#            --ln-accent    forest links / active states
#            --ln-bright    mid green for focus rings and markers
#            --ln-btn / --ln-btn-ink / --ln-btn-hover   primary buttons
#            --ln-serif-ink the editorial accent line in big headlines
#            --ln-good / --ln-bad / --ln-warn   outcomes
#   type     --ln-sans  Schibsted Grotesk (everything, landing included). Figures are its
#            normal proportional figures: its tabular figures leave gaps around a decimal point.
#            One family only: --ln-serif and --ln-mono are aliases of --ln-sans.
#   shape    --ln-r-ctl 8px inputs · --ln-r-btn pill buttons
#            --ln-r-card 14px panels · --ln-r-panel 18px large panels
#   depth    flat: --ln-shadow is "none" (kept so older rules stay valid)
#   motion   --ln-t 200ms · --ln-ease
#   layout   --ln-header-h height of the header row
#
# Every page opens with the same header (logo | descriptor ... portal,
# links, theme) above a thin full-width rule. page_head() returns the
# area under it where each screen puts its step bar and headline.
# Pair with .streamlit/config.toml (base = "light").
# ============================================================

import base64
import functools
import os

import streamlit as st

INK = "#0F3D14"      # text: deep green
MUTED = "#3D5A43"
RULE = "#BFDDC1"
ACCENT = "#1B5E20"   # buttons, links, focus
BRIGHT = "#66BB6A"   # markers and highlights
PALE = "#D3ECD5"     # light green tint
GOOD = "#2E7D32"     # approved
BAD = "#B23B2E"      # declined
BG = "#E8F5E9"       # pale green page

# Same colours as CSS variables, for inline HTML styles. They follow the
# day/night switch automatically (the Python hex values above do not).
CSS_INK, CSS_MUTED, CSS_GOOD, CSS_BAD = "var(--ln-ink)", "var(--ln-muted)", "var(--ln-good)", "var(--ln-bad)"


def amount_in_range(value, lo, hi, what: str) -> bool:
    """Warn under an amount field when it is outside [lo, hi]; True when it is fine (or empty).
    Use with a wide number_input range: Streamlit silently ignores a typed value outside
    min_value/max_value while still showing it in the box (UAT defect D-03)."""
    import streamlit as st
    if value is None or lo <= value <= hi:
        return True
    side = f"Below the minimum of RM {lo:,}" if value < lo else f"Above the maximum of RM {hi:,}"
    st.markdown(f'<p class="ln-field-msg" style="color:{CSS_BAD}">✗ {side}. {what} ranges from '
                f'RM {lo:,} to RM {hi:,}.</p>', unsafe_allow_html=True)
    return False
CSS_WARN = "var(--ln-warn)"   # borderline (car financing)

ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
LOGO_HEADER = os.path.join(ASSETS, "lendisi_logo_header.png")
LOGO_WHITE = os.path.join(ASSETS, "lendisi_logo_white.svg")   # vector, stays sharp when zoomed
LOGO_FOREST = os.path.join(ASSETS, "lendisi_logo_forest.svg")  # vector, for the pale-green landing
LOGO_MONO = os.path.join(ASSETS, "lendisi_logo_mono.png")          # forest, for ivory pages
LOGO_MONO_NIGHT = os.path.join(ASSETS, "lendisi_logo_mono_night.png")   # ivory, for night mode
FAVICON = os.path.join(ASSETS, "lendisi_favicon.png")
ICON = os.path.join(ASSETS, "lendisi_avatar.png")   # square, for the chat avatar


@functools.lru_cache(maxsize=8)
def _data_uri(path: str) -> str:
    try:
        with open(path, "rb") as f:
            mime = "image/svg+xml" if path.endswith(".svg") else "image/png"
            return f"data:{mime};base64," + base64.b64encode(f.read()).decode()
    except OSError:
        return ""


def is_night() -> bool:
    return bool(st.session_state.get("night", False))


def scales_svg(size: int = 22, still: bool = False, label: str = "") -> str:
    """The Lendisi balance (pillar, triangular base, beam and two hanging pans, as in the logo)
    as inline SVG in currentColor. Animated, the beam tips slowly from side to side while each
    pan counter-rotates so it keeps hanging straight. Used for the advisor's status pill and
    the analyst loading screen."""
    a11y = f'role="img" aria-label="{label}"' if label else 'aria-hidden="true"'
    pan = ('<g class="{c}"><path d="M{x} 18 L{l} 47 M{x} 18 L{r} 47" stroke="currentColor" stroke-width="1.6" fill="none"/>'
           '<path d="M{l0} 47 H{r0} Q{x} 61 {l0} 47 Z" fill="currentColor"/></g>')
    return (f'<svg class="ln-scales{" still" if still else ""}" viewBox="0 0 100 92" width="{size}" '
            f'height="{round(size * 0.92)}" {a11y}>'
            '<circle cx="50" cy="9" r="4" fill="currentColor"/>'
            '<rect x="47.5" y="12" width="5" height="62" rx="1.5" fill="currentColor"/>'
            '<path d="M50 70 L64 86 H36 Z" fill="currentColor" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/>'
            '<g class="ln-beam"><path d="M14 18 H86" stroke="currentColor" stroke-width="5" stroke-linecap="round"/>'
            '<circle cx="50" cy="18" r="5.5" fill="currentColor"/>'
            + pan.format(c="ln-pan-l", x=14, l=3, r=25, l0=0, r0=28)
            + pan.format(c="ln-pan-r", x=86, l=75, r=97, l0=72, r0=100)
            + '</g></svg>')


LOADING_SECONDS = 1.4


def loading_screen(sub: str):
    """A short full-page loading screen: the Lendisi balance tipping above a filling bar.
    Shown once while a screen opens (applicant form, analyst passcode), then removed."""
    import time
    import streamlit as st
    holder = st.empty()
    holder.markdown(
        '<div class="ln-loading" role="status" aria-live="polite">'
        f'<div class="ln-loading-scales">{scales_svg(150, label="Loading")}</div>'
        f'<div class="ln-loading-bar"><span style="animation-duration:{LOADING_SECONDS}s"></span></div>'
        '<div class="ln-loading-word">Loading</div>'
        f'<div class="ln-loading-sub">{sub}</div></div>',
        unsafe_allow_html=True)
    time.sleep(LOADING_SECONDS)
    holder.empty()


def logo_html(variant: str = "auto", height: int = 36) -> str:
    """The Lendisi logo as an inline <img> (falls back to the word mark).
    variant "auto" picks the forest logo by day and the ivory one by night."""
    if variant == "auto":
        path = LOGO_MONO_NIGHT if is_night() else LOGO_MONO
    else:
        path = {"white": LOGO_WHITE, "forest": LOGO_FOREST, "header": LOGO_HEADER}.get(variant, LOGO_MONO)
    uri = _data_uri(path) or _data_uri(LOGO_HEADER)
    if not uri:
        return '<span class="ln-brand">lendisi</span>'
    return f'<img class="ln-logo" src="{uri}" alt="Lendisi" style="height:{height}px">'


# A small arrow drawn as a mask, so it takes the text colour (buttons, links)
ARROW_R = ("url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 18 12'%3E"
           "%3Cpath d='M1 6h15M11 1l5 5-5 5' fill='none' stroke='black' stroke-width='1.6' "
           "stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E\")")
ARROW_L = ("url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 18 12'%3E"
           "%3Cpath d='M17 6H2M7 1L2 6l5 5' fill='none' stroke='black' stroke-width='1.6' "
           "stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E\")")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;600;700;800;900&display=swap');

:root {
  --ln-bg: #E8F5E9; --ln-surface: #FAF8F2; --ln-pale: #D3ECD5; --ln-sage: #A5D6A7; --ln-sage-deep: #66BB6A;
  --ln-ink: #0F3D14; --ln-muted: #3D5A43; --ln-rule: #BFDDC1;
  --ln-accent: #1B5E20; --ln-hover: #2E7D32; --ln-bright: #66BB6A; --ln-serif-ink: #2E7D32;
  --ln-btn: #1B5E20; --ln-btn-ink: #FFFFFF; --ln-btn-hover: #134517;
  --ln-good: #2E7D32; --ln-bad: #B23B2E; --ln-warn: #9A5B0C; --ln-zone: #C8E6C9; --ln-brand: #1B5E20;
  --ln-beige: #F3F0E7;
  --ln-sans: 'Schibsted Grotesk', 'Helvetica Neue', Arial, sans-serif;
  --ln-serif: var(--ln-sans);
  --ln-mono: var(--ln-sans);
  --ln-r-ctl: 8px; --ln-r-btn: 999px; --ln-r-card: 14px; --ln-r-panel: 18px;
  --ln-shadow: none; --ln-shadow-lift: none;
  --ln-t: 200ms; --ln-ease: cubic-bezier(0.22, 1, 0.36, 1);
  --ln-header-h: 64px;
  --ln-arrow-r: ARROW_R; --ln-arrow-l: ARROW_L;
  /* the architectural drawing (ui/architecture.py) */
  --ln-arch-wall: #C8E6C9; --ln-arch-wall2: #A5D6A7; --ln-arch-slab: #F6F2E8; --ln-arch-slab2: #E9E3D3;
  --ln-arch-glass: #1B5E20; --ln-arch-glass2: #2E7D32; --ln-arch-mull: #0F3D14;
  --ln-arch-leaf1: #2E7D32; --ln-arch-leaf2: #43A047; --ln-arch-leaf3: #66BB6A; --ln-arch-ground: #EFEADC;
}

/* ---- Base ---- */
.stApp, .stMarkdown, [data-testid="stMarkdownContainer"], p, li, label, input, textarea, button,
/* Streamlit gives headings its own face (Source Sans) with higher specificity: use the app's one typeface */
h1, h2, h3, h4, h5, h6, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp [data-testid="stHeadingWithActionElements"], .ln-headline { font-family: var(--ln-sans) !important; }
.stApp { font-variant-numeric: lining-nums proportional-nums; color: var(--ln-ink); }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stBottom"],
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: var(--ln-bg) !important; }
[data-testid="stHeader"] { background: transparent !important; }
.block-container { max-width: 1360px; padding-top: 2.75rem; padding-left: 3rem !important; padding-right: 3rem !important; }
@media (max-width: 640px) { .block-container { padding-left: 1rem !important; padding-right: 1rem !important; } }
h1, h2, h3, h4 { letter-spacing: -0.025em; color: var(--ln-ink); }
.stApp p, .stApp li { line-height: 1.6; }
/* section titles (##### in the dashboards) and small labels (######), same scale on every page */
.stApp h5 { font-size: 20px !important; font-weight: 700 !important; letter-spacing: -0.015em; color: var(--ln-ink);
  margin: 10px 0 6px !important; padding: 0 !important; }
.stApp h6 { font-size: 15px !important; font-weight: 700 !important; letter-spacing: -0.005em;
  color: var(--ln-ink); margin: 22px 0 8px !important; padding: 0 !important; }
hr { border-color: var(--ln-rule) !important; }
/* blocks that only carry a <style> take no space (each would otherwise add a gap) */
[data-testid="stElementContainer"]:has([data-testid="stMarkdownContainer"] > style):not(:has([data-testid="stMarkdownContainer"] > :not(style))) {
  display: none; }

/* ---- Panels: flat surfaces, thin borders, no shadows ---- */
[data-testid="stVerticalBlockBorderWrapper"], .st-key-ln_card { border-radius: var(--ln-r-card) !important;
  border-color: var(--ln-rule) !important; }
[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"][class*="border"],
[data-testid="stVerticalBlockBorderWrapper"] { background: var(--ln-surface); box-shadow: none; }
[data-testid="stExpander"] details { border-radius: var(--ln-r-card); border-color: var(--ln-rule);
  background: var(--ln-surface); }
[data-testid="stExpander"] summary { border-radius: var(--ln-r-card); transition: background var(--ln-t) ease; }
[data-testid="stExpander"] summary:hover { background: var(--ln-pale); }
[data-testid="stExpander"] summary p { font-weight: 600; }
[data-testid="stAlert"] { border-radius: var(--ln-r-ctl); }
/* Alerts in the Lendisi palette (Streamlit's info box is blue by default) */
[data-testid="stAlertContainer"] { border-radius: var(--ln-r-ctl) !important; border-left: 2px solid var(--ln-alert-edge, var(--ln-accent)) !important;
  background: var(--ln-alert-bg, var(--ln-pale)) !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) { --ln-alert-bg: var(--ln-pale); --ln-alert-edge: var(--ln-accent); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) { --ln-alert-bg: rgba(46, 125, 79, 0.10); --ln-alert-edge: var(--ln-good); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) { --ln-alert-bg: rgba(154, 91, 12, 0.09); --ln-alert-edge: var(--ln-warn); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) { --ln-alert-bg: rgba(178, 59, 46, 0.08); --ln-alert-edge: var(--ln-bad); }
[data-testid="stAlertContainer"] p, [data-testid="stAlertContainer"] li { color: var(--ln-ink) !important; }
[data-testid="stAlertContainer"] [data-testid="stIconMaterial"], [data-testid="stAlertContainer"] svg { color: var(--ln-alert-edge) !important; }
/* metrics: a figure under a thin rule, not a floating card */
[data-testid="stMetric"] { background: transparent; border: 0; border-top: 1px solid var(--ln-ink); border-radius: 0;
  padding: 12px 2px 6px; height: 100%; }
[data-testid="stMetricValue"] { font-family: var(--ln-sans); font-weight: 600; letter-spacing: -0.02em; }
[data-testid="stMetricLabel"] p { color: var(--ln-muted) !important; font-weight: 600; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border-radius: var(--ln-r-ctl); overflow: hidden; }
/* Static tables (st.table): colours from the theme, so the text stays readable in night mode */
[data-testid="stTable"] table { color: var(--ln-ink); border-color: var(--ln-rule); }
[data-testid="stTable"] td { color: var(--ln-ink) !important; border-color: var(--ln-rule) !important; vertical-align: top; }
[data-testid="stTable"] th { color: var(--ln-muted) !important; border-color: var(--ln-rule) !important; font-weight: 600; }
[data-testid="stPopoverBody"] { border-radius: var(--ln-r-card) !important; border: 1px solid var(--ln-rule); box-shadow: 0 12px 32px -18px rgba(15, 61, 20, 0.35); }

/* ---- Buttons: pill shape, one motion ---- */
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button, [data-testid="stPopover"] button {
  border-radius: var(--ln-r-btn); font-weight: 600; min-height: 46px; padding-left: 22px; padding-right: 22px;
  box-shadow: none !important;
  transition: background var(--ln-t) ease, border-color var(--ln-t) ease, color var(--ln-t) ease; }
.stButton > button:disabled, .stFormSubmitButton > button:disabled { opacity: 0.45; cursor: not-allowed; }
.stButton > button:focus-visible, .stFormSubmitButton > button:focus-visible, .stDownloadButton > button:focus-visible,
[data-testid="stPopover"] button:focus-visible { outline: 2px solid var(--ln-bright) !important; outline-offset: 3px; }
.stButton > button[kind="secondary"], .stDownloadButton > button { background: var(--ln-surface); border: 1px solid var(--ln-rule);
  color: var(--ln-ink); }
.stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover { border-color: var(--ln-accent);
  background: var(--ln-pale); color: var(--ln-accent); }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] { color: var(--ln-btn-ink);
  background: var(--ln-btn); border: 1px solid var(--ln-btn); gap: 12px; }
.stButton > button[kind="primary"] p, .stFormSubmitButton > button[kind="primary"] p { color: var(--ln-btn-ink) !important; }
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
  background: var(--ln-btn-hover); border-color: var(--ln-btn-hover); color: var(--ln-btn-ink); }
/* buttons say what they do; no decorative arrow */

/* ---- Step bar and check chips ---- */
.step-pill { display: inline-block; padding: 2px 0; margin: 0 14px 16px 0; font-size: 13.5px;
  font-weight: 600; border-bottom: 2px solid transparent; }
.step-active  { color: var(--ln-ink); border-bottom-color: var(--ln-bright); }
.step-done    { color: var(--ln-muted); }
.step-pending { color: var(--ln-sage-deep); }
/* Clickable step bar (ui/steps.py) */
.st-key-ln_steps { margin: 0 0 18px; }
.st-key-ln_steps button { text-decoration: none !important; min-height: 0 !important; padding: 2px 0 !important; border-radius: 0 !important;
  border: 0 !important; border-bottom: 1.5px solid transparent !important; background: transparent !important; }
.st-key-ln_steps button::after { display: none !important; }
.st-key-ln_steps button p { font-size: 14px; font-weight: 600; color: var(--ln-muted); }
.st-key-ln_steps button:hover:not(:disabled) p { color: var(--ln-accent); }
.st-key-ln_steps button:disabled p { color: var(--ln-sage-deep); }
.st-key-ln_steps [class*="_active"] button { border-bottom-color: var(--ln-ink) !important; cursor: default; }
.st-key-ln_steps [class*="_active"] button p { color: var(--ln-ink); }
/* Sample profile picker at the top of the applicant form (ui/samples.py) */
.st-key-ln_samples { margin: 4px 0 18px; }
.ln-sample-h { font-size: 15px; font-weight: 700; color: var(--ln-ink); margin: 0 0 2px; }
.st-key-ln_samples .ln-caption { margin: 0 0 4px; }
/* International-data reminder beside each result */
.ln-data-note { font-size: 13px; color: var(--ln-muted); border-left: 3px solid var(--ln-rule);
  padding: 6px 0 6px 12px; margin: 10px 0 14px; }
.ln-data-note b { color: var(--ln-ink); font-weight: 600; }
/* Clickable check chips on the result screen (popovers) */
.st-key-ln_checks { margin: 18px 0 4px; }
.st-key-ln_checks [data-testid="stPopover"] button { min-height: 0; padding: 7px 14px; border-radius: var(--ln-r-btn);
  border: 1px solid var(--ln-rule); background: var(--ln-surface); }
.st-key-ln_checks [data-testid="stPopover"] button:hover { border-color: var(--ln-accent); }
.st-key-ln_checks [data-testid="stPopover"] button p { font-size: 13px; }
.banner-reject, .banner-approve { border: 1px solid var(--ln-rule); border-radius: 0; padding: 16px 20px; margin-bottom: 16px; background: transparent; }
.banner-title-reject  { color: var(--ln-bad); font-size: 18px; font-weight: 700; }
.banner-title-approve { color: var(--ln-good); font-size: 18px; font-weight: 700; }
.banner-sub { color: var(--ln-muted); font-size: 13px; margin-top: 4px; }
.disclaimer { border-top: 1px solid var(--ln-rule); padding: 10px 0 0; font-size: 12px; color: var(--ln-muted); margin-top: 12px; }

/* ---- Header: logo | descriptor ............ portal | links | theme, over a thin full-width rule ---- */
.st-key-ln_top { position: relative; min-height: var(--ln-header-h); padding-bottom: 14px; margin-bottom: 4px; }
.st-key-ln_top::after { content: ""; position: absolute; left: 50%; bottom: 0; width: 100vw; transform: translateX(-50%);
  border-bottom: 1px solid var(--ln-rule); pointer-events: none; }
.st-key-ln_top [data-testid="stHorizontalBlock"] { align-items: center; }
.ln-header { display: flex; align-items: center; gap: 22px; min-height: 48px; }
.ln-header .ln-brand { font-size: 22px; color: var(--ln-ink); }
.ln-logo { display: block; width: auto; }
.ln-vr { flex: none; width: 1px; height: 34px; background: var(--ln-rule); }
.ln-appline { font-size: 14.5px; font-weight: 500; color: var(--ln-ink); letter-spacing: -0.005em;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.st-key-ln_nav_links { gap: 22px !important; min-height: 48px; }
.st-key-ln_top [data-testid="stMarkdownContainer"] { margin: 0 !important; }
.st-key-ln_top p { margin: 0 !important; }
.ln-appline { position: relative; top: -2px; }
.st-key-ln_nav_links .stButton > button[kind="tertiary"] { min-height: 36px; }
.ln-portal { display: inline-flex; align-items: center; gap: 10px; font-size: 14.5px; font-weight: 500; color: var(--ln-ink);
  white-space: nowrap; padding-right: 22px; border-right: 1px solid var(--ln-rule); line-height: 34px; }
.ln-portal svg { width: 22px; height: 22px; }
/* the logo is a link home: an invisible button laid over the logo */
.st-key-ln_brand { position: relative; }
.st-key-nav_logo { position: absolute !important; left: 0; top: 50%; transform: translateY(-50%); width: 160px; height: 48px; z-index: 2; }
.st-key-nav_logo .stButton, .st-key-nav_logo [data-testid="stTooltipHoverTarget"] { width: 100%; height: 100%; }
.st-key-nav_logo button { width: 100%; height: 100%; min-height: 0 !important; padding: 0 !important; border: 0 !important;
  background: transparent !important; color: transparent !important; cursor: pointer; border-radius: 8px !important; }
.st-key-nav_logo button p { opacity: 0; }
.st-key-nav_logo button:focus-visible { outline: 2px solid var(--ln-accent) !important; outline-offset: 2px; }
/* Streamlit's toolbar strip spans the top of the window; let clicks through it to the logo,
   except on its own buttons and links */
[data-testid="stHeader"], [data-testid="stToolbar"] { pointer-events: none; }
[data-testid="stToolbar"] button, [data-testid="stToolbar"] a, [data-testid="stToolbar"] [role="button"] { pointer-events: auto; }
/* Home, on the intro pages (where the portal label used to be) */
.st-key-nav_home button { gap: 10px; padding: 0 22px 0 0 !important; border-radius: 0 !important; border: 0 !important;
  border-right: 1px solid var(--ln-rule) !important; min-height: 34px !important; line-height: 34px; }
.st-key-nav_home button p { font-size: 14.5px !important; font-weight: 500 !important; color: var(--ln-ink) !important; }
.st-key-nav_home button [data-testid="stIconMaterial"] { font-size: 22px !important; color: var(--ln-ink) !important; }
.st-key-nav_home button:hover p, .st-key-nav_home button:hover [data-testid="stIconMaterial"] { color: var(--ln-accent) !important; }
/* theme switch: icon only (the label stays for screen readers) */
.st-key-nav_theme button { padding: 0 2px !important; min-height: 36px; }
.st-key-nav_theme button [data-testid="stMarkdownContainer"] { position: absolute; width: 1px; height: 1px; overflow: hidden;
  clip: rect(0 0 0 0); white-space: nowrap; }
.st-key-nav_theme button [data-testid="stIconMaterial"] { font-size: 22px !important; width: 22px; height: 22px; line-height: 22px; color: var(--ln-ink); }
.st-key-ln_nav_links:has(.ln-portal) .st-key-nav_theme, .st-key-ln_nav_links .st-key-nav_theme { padding-left: 0; }

/* ---- Page head: step bar + headline under the header ---- */
.st-key-ln_band { padding: 22px 0 18px; margin-bottom: 10px; }
.st-key-ln_band:not(:has(.ln-headline)) { padding: 0; }

/* ---- Result: hero ---- */
.ln-eyebrow { font-size: 14px; font-weight: 600; color: var(--ln-muted); margin: 0 0 8px; }
.ln-hero { display: flex; justify-content: space-between; align-items: flex-end; gap: 32px; flex-wrap: wrap; }
.ln-hero > div:first-child { flex: 1 1 520px; min-width: 0; }
.ln-headline { font-size: clamp(32px, 3.5vw, 46px) !important; line-height: 1.06 !important; font-weight: 700 !important; letter-spacing: -0.02em !important;
  margin: 0; padding: 0 !important; text-wrap: balance; color: var(--ln-ink); }
.ln-headline [data-testid="stHeaderActionElements"] { display: none; }
.ln-sub { margin: 14px 0 0; color: var(--ln-muted); font-size: 16px; line-height: 1.6; max-width: 680px; }
.ln-sub strong { color: var(--ln-ink); }
.ln-score { font-family: var(--ln-sans); font-size: 88px; font-weight: 600; letter-spacing: -0.03em; line-height: 0.85; }
.ln-score small { font-size: 18px; color: var(--ln-muted); letter-spacing: 0; font-weight: 400; margin-left: 4px; }

/* ---- Result: approval scale ---- */
.ln-scale { position: relative; height: 122px; margin: 24px 12px 8px; }
.ln-zone { position: absolute; left: 50%; right: 0; top: 40px; height: 40px; background: var(--ln-zone); }
.ln-zone { border-radius: 0 6px 6px 0; }
.ln-zone.off { background: repeating-linear-gradient(135deg, rgba(178, 59, 46, 0.08) 0 6px, transparent 6px 12px); }
.ln-zone.off span { color: var(--ln-bad); }
.ln-checks { display: flex; gap: 10px; flex-wrap: wrap; margin: 18px 0 4px; }
.ln-check { display: flex; align-items: baseline; gap: 8px; padding: 8px 14px; border: 1px solid var(--ln-rule); border-radius: var(--ln-r-btn); font-size: 13px; }
.ln-check span { color: var(--ln-muted); }
.ln-check small { color: var(--ln-muted); font-size: 11px; }
.ln-verdict { font-family: var(--ln-sans); font-size: 56px; font-weight: 700; letter-spacing: -0.025em; line-height: 0.9; text-align: right; }
.ln-verdict small { display: block; font-size: 15px; color: var(--ln-muted); letter-spacing: 0; font-weight: 400; margin-top: 8px; }
.ln-zone span { position: absolute; right: 10px; top: 10px; font-size: 12.5px; font-weight: 700; color: var(--ln-good); }
.ln-axis { position: absolute; left: 0; right: 0; top: 80px; height: 1.5px; background: var(--ln-ink); }
.ln-ticks { position: absolute; left: 0; right: 0; top: 74px; height: 6px;
  background-image: repeating-linear-gradient(90deg, var(--ln-ink) 0 1px, transparent 1px 10%); }
.ln-line { position: absolute; left: 50%; top: 28px; width: 2px; height: 60px; background: var(--ln-ink); transform: translateX(-1px); }
.ln-tick { position: absolute; top: 90px; transform: translateX(-50%); font-size: 11px; color: var(--ln-muted); }
.ln-you { position: absolute; top: 47px; width: 26px; height: 26px; border-radius: 50%; transform: translateX(-50%);
  border: 4px solid var(--ln-bg); box-sizing: border-box; }
.ln-was { position: absolute; top: 53px; width: 14px; height: 14px; border-radius: 50%; transform: translateX(-50%);
  border: 1.5px dashed var(--ln-muted); box-sizing: border-box; }
.ln-path { position: absolute; transform: translateX(-50%); display: inline-flex; align-items: center; gap: 6px;
  padding: 3px 10px 3px 8px; border-radius: var(--ln-r-btn); border: 1.5px solid var(--ln-ink);
  background: var(--ln-bg); color: var(--ln-ink); font-size: 12px; font-weight: 600; white-space: nowrap; cursor: default; }
.ln-path i { width: 8px; height: 8px; border-radius: 50%; flex: none; box-sizing: border-box; }
/* a path that passes every check: green, filled dot */
.ln-path.pass { border-color: var(--ln-good); color: var(--ln-good); }
.ln-path.pass i { background: var(--ln-good); }
/* a path whose score clears the line but another check still fails: dashed, muted, hollow dot */
.ln-path.fail { border-style: dashed; border-color: var(--ln-muted); color: var(--ln-muted); }
.ln-path.fail i { border: 1.5px solid var(--ln-muted); }
/* the path the sliders are set to */
.ln-path.pass.on { background: var(--ln-good); color: var(--ln-bg); }
.ln-path.pass.on i { background: var(--ln-bg); }
.ln-path.fail.on { background: var(--ln-muted); color: var(--ln-bg); border-style: solid; }
.ln-path.fail.on i { border-color: var(--ln-bg); }
/* the key under the scale */
.ln-path-key { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; margin: 2px 12px 10px;
  font-size: 12.5px; color: var(--ln-muted); }
.ln-path-key .ln-path { position: static; transform: none; font-size: 11.5px; padding: 1px 9px 1px 7px; }
/* path preset buttons under the scale: no arrow */
[class*="st-key-preset_"] button::after { display: none !important; }

/* ---- Result: section labels and slider notes ---- */
.ln-h2 { font-size: 17px; font-weight: 700; letter-spacing: -0.01em; margin: 6px 0 14px; color: var(--ln-ink); }
.ln-note { display: flex; justify-content: space-between; gap: 12px; font-size: 12px; color: var(--ln-muted); margin: -10px 0 14px; }
.ln-note b { font-weight: 600; color: var(--ln-accent); }
.ln-repay { border-top: 1px solid var(--ln-rule); padding-top: 14px; margin-top: 6px; }
.ln-repay div { font-size: 13px; color: var(--ln-muted); }
.ln-repay strong { font-size: 22px; font-weight: 600; color: var(--ln-ink); }

/* ---- Result: SHAP waterfall ---- */
.ln-wf-row { display: grid; grid-template-columns: minmax(0, 190px) minmax(0, 1fr) 52px; gap: 14px; align-items: center;
  min-height: 38px; border-bottom: 1px solid var(--ln-rule); font-size: 14px; color: var(--ln-ink); }
.ln-wf-row.total { font-weight: 800; border-bottom-color: var(--ln-ink); }
.ln-wf-track { position: relative; height: 14px; }
.ln-wf-track.line::after { content: ""; position: absolute; left: var(--ln-line, 50%); top: -12px; bottom: -12px; border-left: 1.5px dashed var(--ln-ink); opacity: 0.6; }
.ln-wf-bar { position: absolute; top: 0; bottom: 0; }
.ln-wf-val { text-align: right; font-weight: 600; }
.ln-caption { font-size: 12px !important; color: var(--ln-muted); line-height: 1.5; margin: 12px 0 0; }
/* captions: the muted text colour at full strength (Streamlit fades them to 60%, too light on green) */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--ln-muted) !important; opacity: 1 !important; }
.ln-wf-note { font-size: 13px; line-height: 1.5; color: var(--ln-ink); background: var(--ln-pale);
  border-left: 2px solid var(--ln-bad); border-radius: 6px; padding: 10px 12px; margin: 0 0 14px; }
.ln-wf-note.warn { border-left-color: var(--ln-warn); }
.ln-wf-note.good { border-left-color: var(--ln-good); }
/* ---- Car financing ---- */
.ln-live { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px 18px; margin-top: 6px; }
.ln-live div { font-size: 12px; color: var(--ln-muted); }
.ln-live strong { display: block; font-size: 18px; font-weight: 600; color: var(--ln-ink); }
.ln-field-msg { font-size: 13px; margin: -6px 0 10px; }
.ln-rule-row { display: grid; grid-template-columns: 22px minmax(0, 1fr) auto; gap: 8px; padding: 6px 0;
  border-bottom: 1px solid var(--ln-rule); font-size: 14px; color: var(--ln-ink); }
.ln-rule-row small { display: block; color: var(--ln-muted); font-size: 12px; }
.ln-rule-row .num { text-align: right; }

/* ---- Result: bank table ---- */
.ln-table-wrap { overflow-x: auto; }
.ln-table { width: 100%; border-collapse: collapse; font-size: 14px; color: var(--ln-ink); }
.ln-table th { text-align: left; font-weight: 600; font-size: 12px; color: var(--ln-muted); padding: 8px 12px 8px 0; border-bottom: 1px solid var(--ln-ink); }
.ln-table td { padding: 10px 12px 10px 0; border-bottom: 1px solid var(--ln-rule); }
.ln-table .num { text-align: right; }
.ln-table a { color: var(--ln-accent); }
.ln-locked { font-size: 16px; line-height: 1.5; margin: 0 0 12px; color: var(--ln-ink); }

/* ---- Text links (tertiary buttons): no box, underline on hover ---- */
.ln-brand { font-weight: 800; font-size: 22px; letter-spacing: -0.03em; line-height: 1.1; }
.stButton > button[kind="tertiary"] { color: var(--ln-accent); font-weight: 600; font-size: 14.5px;
  text-decoration: none; padding: 0; min-height: 32px; border-radius: 0; }
.stButton > button[kind="tertiary"] p { font-size: 14.5px; color: inherit; }
.stButton > button[kind="tertiary"]:hover { color: var(--ln-hover); text-decoration: underline; text-underline-offset: 4px; }

/* ---- Adjust column: custom labels, thin sliders, rule on the right ---- */
.st-key-ln_adjust { border-right: 1px solid var(--ln-rule); padding-right: 32px; }
.st-key-ln_adjust .stButton { text-align: right; }
.ln-ctl { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; margin-bottom: -14px; }
.ln-ctl span { font-size: 16px; font-weight: 600; color: var(--ln-ink); }
.ln-ctl b { font-size: 18px; font-weight: 600; color: var(--ln-ink); }
.st-key-ln_adjust [data-testid="stSliderThumbValue"],
.st-key-ln_adjust [data-testid="stSliderTickBar"] { display: none !important; }
.st-key-ln_adjust [data-baseweb="slider"] > div > div { height: 2px !important; }
.st-key-ln_adjust [data-baseweb="slider"] > div > div > div { background: var(--ln-ink) !important; }
.st-key-ln_adjust [data-testid="stSlider"] [role="group"] > div > div:first-child { height: 2px !important; background: var(--ln-rule) !important; }
.st-key-ln_adjust [data-testid="stSlider"] [role="group"] > div > div[data-rac] { width: 20px !important; height: 20px !important;
  border-radius: 50% !important; background: var(--ln-accent) !important; border: 4px solid var(--ln-bg) !important;
  box-shadow: 0 0 0 1.5px var(--ln-accent) !important; box-sizing: border-box; }
.st-key-ln_adjust [role="slider"] { width: 20px !important; height: 20px !important; background: var(--ln-accent) !important;
  border: 4px solid var(--ln-bg) !important; box-shadow: 0 0 0 1.5px var(--ln-accent) !important; }
[data-testid="stSlider"] [role="slider"] { background: var(--ln-accent) !important; box-shadow: none !important; }
.ln-repay-note { color: var(--ln-muted); font-size: 14px; }
.ln-h2-row { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; }
.ln-h2-row small { font-size: 12px; font-weight: 400; letter-spacing: 0; text-transform: none; color: var(--ln-muted); }

/* ---- Application form ---- */
[data-testid="stForm"] { border: none !important; padding: 0 !important; }
.ln-form-h { border-top: 1px solid var(--ln-rule); padding-top: 20px; margin-top: 20px; }
.ln-form-repay { border-top: none; margin-top: 28px; padding: 14px 18px; background: var(--ln-pale); border-radius: var(--ln-r-card); }
/* the card's commitment box: compact, level with the field next to it */
.ln-form-repay.ln-card-repay { margin-top: 0; padding: 10px 16px; }
.ln-form-repay.ln-card-repay strong { font-size: 19px; }
/* room between the live figures and the button */
.ln-form-gap { height: 26px; }
/* the three "check my ..." buttons: a pill of a sensible width (not full width), no arrow */
.st-key-apply_submit button, .st-key-car_submit button, .st-key-msme_submit button, .st-key-res_recourse button {
  min-width: 320px; min-height: 54px; padding-left: 40px !important; padding-right: 40px !important; }
.st-key-apply_submit button::after, .st-key-car_submit button::after, .st-key-msme_submit button::after { display: none !important; }
/* recourse and advisor buttons: no arrow */
[class*="st-key-rc_"] button::after, [class*="st-key-chat_"] button::after,
.st-key-res_recourse button::after { display: none !important; }
.ln-sub.ln-sub-note { font-size: 13.5px; margin-top: 6px; }
.stNumberInput input, .stTextInput input { font-size: 16px !important; font-variant-numeric: lining-nums proportional-nums; }
[data-baseweb="input"], [data-baseweb="select"] > div, .stNumberInput [data-baseweb="input"] {
  border-radius: var(--ln-r-ctl) !important; background: var(--ln-surface) !important; border: 1px solid var(--ln-rule) !important;
  transition: border-color var(--ln-t) ease, box-shadow var(--ln-t) ease; }
.stNumberInput [data-testid^="stNumberInputStep"] { background: transparent !important; border-left: 1px solid var(--ln-rule) !important; border-radius: 0 !important; }
/* Streamlit 1.59 inputs (react-aria) */
[data-testid="stNumberInputContainer"], [data-testid="stTextInputRootElement"], .stSelectbox [role="group"],
[data-testid="stDateInputField"] { border-radius: var(--ln-r-ctl) !important; background: var(--ln-surface) !important;
  border: 1px solid var(--ln-rule) !important; overflow: hidden; transition: border-color var(--ln-t) ease, box-shadow var(--ln-t) ease; }
[data-testid="stNumberInputContainer"]:focus-within, [data-testid="stTextInputRootElement"]:focus-within,
.stSelectbox [role="group"]:focus-within, [data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within {
  border-color: var(--ln-accent) !important; box-shadow: 0 0 0 3px rgba(76, 128, 93, 0.18) !important; }
[data-testid="stTextInputRootElement"]:hover, [data-testid="stNumberInputContainer"]:hover,
.stSelectbox [role="group"]:hover { border-color: var(--ln-sage-deep) !important; }
[data-testid="InputInstructions"], .stNumberInput [data-testid="stWidgetLabel"] + div small { color: var(--ln-muted); }
[data-testid="stWidgetLabel"] p { font-size: 14px; font-weight: 600; color: var(--ln-ink); }
.stRadio [role="radiogroup"] { gap: 6px 24px; }
.stFormSubmitButton > button { min-height: 52px; font-size: 16px; }

/* ---- Chat and tabs ---- */
[data-testid="stChatMessage"] { border-radius: var(--ln-r-card); background: var(--ln-surface); border: 1px solid var(--ln-rule); }
[data-testid="stChatMessage"]:has(img) { background: var(--ln-pale); border-color: transparent; }
[data-testid="stChatInput"] textarea { font-family: var(--ln-sans); }
[data-testid="stChatInput"] > div { border-radius: var(--ln-r-card) !important; border-color: var(--ln-rule) !important; background: var(--ln-surface) !important; }
.stTabs [data-baseweb="tab-list"] { gap: 28px; border-bottom: 1px solid var(--ln-rule); }
.stTabs [data-baseweb="tab"] { padding: 12px 0; background: transparent !important; transition: color var(--ln-t) ease; }
.stTabs [data-baseweb="tab"] p { font-size: 14.5px; font-weight: 600; color: var(--ln-muted); transition: color var(--ln-t) ease; }
.stTabs [data-baseweb="tab"]:hover p { color: var(--ln-ink); }
.stTabs [aria-selected="true"], .stTabs [aria-selected="true"] p { color: var(--ln-ink) !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--ln-ink) !important; height: 2px; border-radius: 0; }
.stTabs [data-baseweb="tab-border"] { display: none; }
a, [data-testid="stMarkdownContainer"] a { color: var(--ln-accent) !important; text-underline-offset: 3px; }
[data-testid="stMarkdownContainer"] a:hover { color: var(--ln-hover) !important; }

/* ---- Advisor: chat box with the status pill on its top edge ---- */
/* Advisor chat icon: round, pinned bottom-right above Streamlit's "Manage app" tab; label kept
   for screen readers only. .stApp ... [kind] outweighs the night-mode button rules so it stays filled. */
.st-key-advisor_fab { position: fixed !important; right: 28px; bottom: 76px; z-index: 999; width: auto !important; }
.stApp .st-key-advisor_fab button[kind] { width: 56px !important; height: 56px; min-height: 56px; padding: 0 !important; border-radius: 50% !important;
  background: var(--ln-btn) !important; border: none !important; color: var(--ln-btn-ink) !important;
  box-shadow: 0 6px 18px rgba(15, 61, 20, 0.28); transition: background var(--ln-t) ease, transform var(--ln-t) ease; }
.stApp .st-key-advisor_fab button[kind]:hover { color: var(--ln-btn-ink) !important; background: var(--ln-btn-hover) !important; transform: translateY(-2px); }
.st-key-advisor_fab button:focus-visible { outline: 2px solid var(--ln-accent) !important; outline-offset: 3px; }
.st-key-advisor_fab button [data-testid="stIconMaterial"] { font-size: 26px !important; color: var(--ln-btn-ink) !important; margin: 0 !important; }
.st-key-advisor_fab button [data-testid="stMarkdownContainer"] { position: absolute; width: 1px; height: 1px; overflow: hidden;
  clip: rect(0 0 0 0); white-space: nowrap; }
@media (max-width: 640px) { .st-key-advisor_fab { right: 16px; bottom: 64px; } }
.st-key-chat_box { position: relative; gap: 0 !important; }
.st-key-chat_box [data-testid="stElementContainer"]:has(.ln-status) { position: relative; z-index: 3;
  margin: 0 0 -15px 26px; width: auto !important; align-self: flex-start; }
.ln-status { display: inline-flex; align-items: center; gap: 8px; padding: 4px 14px 4px 10px; min-height: 30px; box-sizing: border-box;
  border: 1px solid var(--ln-rule); border-radius: 999px; background: var(--ln-bg); color: var(--ln-muted);
  font-size: 12.5px; font-weight: 600; letter-spacing: 0.01em; transition: color var(--ln-t) ease, border-color var(--ln-t) ease; }
.ln-status .ln-scales { color: var(--ln-muted); }
.ln-status.busy { color: var(--ln-accent); border-color: var(--ln-accent); }
.ln-status.busy .ln-scales { color: var(--ln-accent); }
.st-key-chat_box [data-testid="stChatInput"] { padding-top: 6px; }
.st-key-chat_box [data-testid="stChatInput"] textarea { min-height: 64px; padding-top: 18px; }
.st-key-chat_box [data-testid="stAlert"] { margin-top: 22px; }
/* the new application: its own level, heavier than the two chat buttons */
.st-key-chat_new_app button { min-height: 54px; font-size: 15.5px !important; font-weight: 700 !important; letter-spacing: 0.01em; }
.st-key-chat_new_app button p { font-size: 15.5px !important; font-weight: 700 !important; }

/* ---- Analyst loading screen: covers the page while the dashboard opens ---- */
.ln-loading { position: fixed; inset: 0; z-index: 999990; display: flex; flex-direction: column; align-items: center;
  justify-content: center; gap: 0; background: var(--ln-bg); color: var(--ln-ink); }
.ln-loading-scales { color: var(--ln-accent); margin-bottom: 34px; }
.ln-loading-bar { width: min(340px, 72vw); height: 18px; border-radius: 999px; background: var(--ln-surface);
  border: 1px solid var(--ln-rule); overflow: hidden; box-sizing: border-box; }
.ln-loading-bar span { display: block; height: 100%; width: 100%; border-radius: 999px; transform-origin: left center;
  background: linear-gradient(180deg, var(--ln-bright) 0%, var(--ln-accent) 62%, var(--ln-accent) 100%);
  animation: ln-fill 1.4s cubic-bezier(.45, .05, .25, 1) forwards; }
@keyframes ln-fill { from { transform: scaleX(0.04); } to { transform: scaleX(1); } }
.ln-loading-word { margin-top: 18px; font-family: var(--ln-sans); font-size: 30px; font-weight: 700;
  letter-spacing: 0.06em; text-transform: uppercase; color: var(--ln-ink); }
.ln-loading-sub { margin-top: 6px; font-size: 14px; color: var(--ln-muted); }

/* ---- The balance, tipping (advisor status pill, analyst loading screen) ---- */
.ln-scales { display: block; overflow: visible; }
.ln-scales .ln-beam { transform-box: view-box; transform-origin: 50px 18px; animation: ln-tip 1.8s ease-in-out infinite; }
.ln-scales .ln-pan-l { transform-box: view-box; transform-origin: 14px 18px; animation: ln-hang 1.8s ease-in-out infinite; }
.ln-scales .ln-pan-r { transform-box: view-box; transform-origin: 86px 18px; animation: ln-hang 1.8s ease-in-out infinite; }
.ln-scales.still .ln-beam, .ln-scales.still .ln-pan-l, .ln-scales.still .ln-pan-r { animation: none; }
@keyframes ln-tip { 0%, 100% { transform: rotate(-10deg); } 50% { transform: rotate(10deg); } }
@keyframes ln-hang { 0%, 100% { transform: rotate(10deg); } 50% { transform: rotate(-10deg); } }

@media (prefers-reduced-motion: reduce) {
  .ln-scales .ln-beam, .ln-scales .ln-pan-l, .ln-scales .ln-pan-r { animation: none !important; }
  .ln-loading-bar span { animation: none !important; transform: none; }
  .stButton > button, .stFormSubmitButton > button, [data-testid="stPopover"] button, .stTabs [data-baseweb="tab"],
  .stButton > button::after, .stFormSubmitButton > button::after { transition: none !important; }
}
@media (max-width: 900px) {
  .ln-appline, .ln-vr { display: none; }
  .ln-portal { display: none; }
}
@media (max-width: 640px) {
  .st-key-ln_top [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: 12px !important; }
  .st-key-ln_top [data-testid="stColumn"] { min-width: 0 !important; width: auto !important; flex: 1 1 auto !important; }
  .st-key-ln_top .ln-logo { height: 32px !important; }
  .ln-headline { font-size: 30px !important; }
  .ln-score { font-size: 56px; }
  .ln-verdict { font-size: 40px; }
  .ln-wf-row { grid-template-columns: minmax(0, 120px) minmax(0, 1fr) 44px; gap: 10px; font-size: 13px; }
  .st-key-ln_adjust { border-right: none; padding-right: 0; }
}
</style>
""".replace("ARROW_R", ARROW_R).replace("ARROW_L", ARROW_L)


# ---- Night mode ----
# Streamlit cannot switch its built-in theme from a button, so night mode
# re-colours everything with CSS: the palette variables above, plus
# Streamlit's own widgets (inputs, menus, pop-outs, chat, tabs, tables).
# Night is a deep green-black with warm ivory text (about 15:1), muted
# text about 8:1, and pale sage buttons with forest text (about 12:1).
NIGHT_CSS = """
<style>
:root {
  --ln-bg: #0F1713; --ln-surface: #16211B; --ln-pale: #1D2B23; --ln-sage: #2A3D31; --ln-sage-deep: #5D7866;
  --ln-ink: #ECE9DF; --ln-muted: #A6B2A9; --ln-rule: #2C3A31;
  --ln-accent: #A9D0B1; --ln-hover: #C9E3CD; --ln-bright: #8CC09A; --ln-serif-ink: #9CC5A6;
  --ln-btn: #CFE3CC; --ln-btn-ink: #10241A; --ln-btn-hover: #E3F0E0;
  --ln-good: #8CC79B; --ln-bad: #EE8C7C; --ln-warn: #E2B25C; --ln-zone: #1F3828; --ln-brand: #A9D0B1;
  --ln-arch-wall: #22352A; --ln-arch-wall2: #1B2C22; --ln-arch-slab: #3B4D41; --ln-arch-slab2: #2E3F34;
  --ln-arch-glass: #0A130E; --ln-arch-glass2: #122119; --ln-arch-mull: #08100C;
  --ln-arch-leaf1: #2C5639; --ln-arch-leaf2: #3D6D4C; --ln-arch-leaf3: #557F60; --ln-arch-ground: #17231C;
}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stBottom"],
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"], [data-testid="stMain"] {
  background: var(--ln-bg) !important; color: var(--ln-ink); }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stHeader"] * { color: var(--ln-muted); }
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp td, .stApp th, .stApp summary, .stApp strong, .stApp em, [data-testid="stMetricValue"],
[data-testid="stMetricLabel"] p, [data-testid="stWidgetLabel"] p { color: var(--ln-ink); }
.stApp h6 { color: var(--ln-muted); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, .stApp small,
[data-testid="stMetricDelta"] { color: var(--ln-muted) !important; }
[data-testid="stCaptionContainer"] { opacity: 1 !important; }   /* muted colour already set for contrast */
.stApp code { background: var(--ln-pale); color: var(--ln-ink); }
hr, [data-testid="stDivider"] { border-color: var(--ln-rule) !important; }
[data-testid="stTooltipIcon"] svg, [data-testid="stTooltipHoverTarget"] svg { stroke: var(--ln-muted); color: var(--ln-muted); }

/* Form fields */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"],
.stNumberInput [data-baseweb="input"], [data-baseweb="base-input"] {
  background: var(--ln-surface) !important; border-color: var(--ln-rule) !important; }
[data-baseweb="input"] input, [data-baseweb="textarea"] textarea, [data-baseweb="select"] div,
[data-baseweb="base-input"] input {
  color: var(--ln-ink) !important; -webkit-text-fill-color: var(--ln-ink); background: transparent !important; }
[data-baseweb="select"] svg { color: var(--ln-muted); }
[data-testid="stNumberInputContainer"], [data-testid="stTextInputRootElement"], .stSelectbox [role="group"] {
  background: var(--ln-surface) !important; border-color: var(--ln-rule) !important; }
.stApp input, .stApp textarea { color: var(--ln-ink) !important; -webkit-text-fill-color: var(--ln-ink); }
.stApp input::placeholder, .stApp textarea::placeholder { color: var(--ln-muted) !important; -webkit-text-fill-color: var(--ln-muted); }
.stSelectbox svg, [data-testid="stNumberInputContainer"] svg { color: var(--ln-ink); fill: currentColor; }
.stNumberInput [data-testid^="stNumberInputStep"] { background: transparent !important; color: var(--ln-ink) !important; }
[data-testid="stTooltipIcon"] button { background: transparent !important; color: var(--ln-muted) !important; }
.react-aria-Popover, .react-aria-ListBox, [data-testid="stSelectboxVirtualDropdown"] {
  background: var(--ln-surface) !important; color: var(--ln-ink) !important; border-color: var(--ln-rule) !important; }
.react-aria-ListBoxItem, .react-aria-ListBoxItem * { color: var(--ln-ink) !important; }
.react-aria-ListBoxItem[data-focused], .react-aria-ListBoxItem[data-hovered], .react-aria-ListBoxItem[data-selected] {
  background: var(--ln-pale) !important; }
.stRadio label div, .stCheckbox label div { border-color: var(--ln-muted); }

/* Menus, tooltips and pop-outs (drawn outside the page) */
[data-baseweb="popover"] > div, [data-baseweb="menu"], [data-baseweb="popover"] ul, [role="listbox"] {
  background: var(--ln-surface) !important; color: var(--ln-ink) !important; }
[role="option"] { color: var(--ln-ink) !important; }
[role="option"]:hover, [role="option"][aria-selected="true"] { background: var(--ln-pale) !important; }
[data-testid="stPopoverBody"] { background: var(--ln-surface) !important; color: var(--ln-ink);
  border: 1px solid var(--ln-rule); box-shadow: 0 12px 32px -18px rgba(0, 0, 0, 0.7); }
[data-testid="stPopoverBody"] p, [data-testid="stPopoverBody"] li { color: var(--ln-ink); }
[data-baseweb="tooltip"] div { background: var(--ln-pale) !important; color: var(--ln-ink) !important; }

/* Chat send button: Streamlit keeps its day colours here, which vanish on the night background */
[data-testid="stChatInputSubmitButton"] { background: var(--ln-btn) !important; color: var(--ln-btn-ink) !important; }
[data-testid="stChatInputSubmitButton"] svg { fill: var(--ln-btn-ink) !important; color: var(--ln-btn-ink) !important; }
[data-testid="stChatInputSubmitButton"]:hover:not(:disabled) { background: var(--ln-btn-hover) !important; }
[data-testid="stChatInputSubmitButton"]:disabled { background: var(--ln-sage) !important; color: var(--ln-muted) !important; }
[data-testid="stChatInputSubmitButton"]:disabled svg { fill: var(--ln-muted) !important; color: var(--ln-muted) !important; }

/* Buttons */
.stButton > button[kind="secondary"], [data-testid="stPopover"] button, .stDownloadButton > button {
  background: transparent !important; color: var(--ln-ink) !important; border-color: var(--ln-rule) !important; }
.stButton > button[kind="secondary"]:hover, [data-testid="stPopover"] button:hover, .stDownloadButton > button:hover {
  border-color: var(--ln-accent) !important; color: var(--ln-accent) !important; background: var(--ln-pale) !important; }
.stButton > button[kind="secondary"] p, [data-testid="stPopover"] button p { color: inherit; }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
  background: var(--ln-btn) !important; border-color: var(--ln-btn) !important; color: var(--ln-btn-ink) !important; }
.stButton > button[kind="primary"] p, .stFormSubmitButton > button[kind="primary"] p { color: var(--ln-btn-ink) !important; }
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
  background: var(--ln-btn-hover) !important; border-color: var(--ln-btn-hover) !important; }
.stButton > button[kind="tertiary"] p { color: var(--ln-accent); }
.stButton > button:disabled { opacity: 0.55; }

/* Expanders, alerts, tabs, chat, sliders, tables */
[data-testid="stExpander"] details { background: var(--ln-surface); border-color: var(--ln-rule); }
[data-testid="stExpander"] summary svg { color: var(--ln-muted); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) { --ln-alert-bg: rgba(140, 199, 155, 0.10); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) { --ln-alert-bg: rgba(226, 178, 92, 0.10); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) { --ln-alert-bg: rgba(238, 140, 124, 0.10); }
[data-testid="stAlert"] p, [data-testid="stAlert"] li { color: var(--ln-ink) !important; }
.stTabs [data-baseweb="tab-list"] { border-bottom-color: var(--ln-rule); }
.stTabs [data-baseweb="tab"] p { color: var(--ln-muted); }
.stTabs [aria-selected="true"] p { color: var(--ln-ink) !important; }
[data-testid="stChatMessage"] { background: var(--ln-surface); border: 1px solid var(--ln-rule); }
[data-testid="stChatMessage"]:has(img) { background: var(--ln-pale); border-color: transparent; }
[data-testid="stChatInput"], [data-testid="stChatInput"] > div { background: var(--ln-surface) !important; border-color: var(--ln-rule) !important; }
[data-testid="stChatInput"] textarea { color: var(--ln-ink) !important; -webkit-text-fill-color: var(--ln-ink); }
[data-testid="stChatInput"] textarea::placeholder { color: var(--ln-muted) !important; -webkit-text-fill-color: var(--ln-muted); }
[data-testid="stTickBarMin"], [data-testid="stTickBarMax"], [data-testid="stSliderThumbValue"] { color: var(--ln-muted) !important; }
/* st.dataframe draws on a canvas in the light theme: invert it, keep hues.
   st.table is plain HTML and takes the theme colours directly, so it is not inverted. */
[data-testid="stDataFrame"] { filter: invert(0.92) hue-rotate(180deg); }
.ln-wf-row.total { border-bottom-color: var(--ln-ink); }
.ln-check, .ln-table td, .ln-table th { color: var(--ln-ink); }
</style>
"""


def inject(night: bool = None):
    st.markdown(CSS, unsafe_allow_html=True)
    if night is None:
        night = is_night()
    if night:
        st.markdown(NIGHT_CSS, unsafe_allow_html=True)


def theme_toggle(key: str = "nav_theme") -> None:
    """Day / night switch shown in the header of every screen (icon only;
    the label is kept for screen readers and the tooltip)."""
    night = is_night()
    label = "Day mode" if night else "Night mode"
    icon = ":material/light_mode:" if night else ":material/dark_mode:"
    if st.button(label, key=key, type="tertiary", icon=icon,
                 help="Switch to the light theme" if night else "Switch to the dark theme"):
        st.session_state.night = not night
        # Remember the choice in the address bar, so a page refresh keeps it
        try:
            if st.session_state.night:
                st.query_params["theme"] = "night"
            else:
                st.query_params.pop("theme", None)
        except Exception:
            pass
        st.rerun()


def page_head():
    """The area under the header (set up in app.py) where each screen puts
    its step bar and headline:  with page_head(): ..."""
    band = st.session_state.get("_ln_band")
    return band if band is not None else st.container()


# Chart palette: forest, sage and the outcome colours of the rest of the app
CHART = {"brand": "#1B5E20", "good": "#2E7D32", "bad": "#B23B2E", "warn": "#9A5B0C",
         "neutral": "#A5D6A7", "ink": "#2F4A35", "sage": "#66BB6A"}
_CHART_NIGHT = {"brand": "#A9D0B1", "good": "#8CC79B", "bad": "#EE8C7C", "warn": "#E2B25C",
                "neutral": "#4E6656", "ink": "#D6D9CF", "sage": "#6F9478"}
_FONT = "Schibsted Grotesk, Helvetica Neue, Arial, sans-serif"


def chart_colour(name: str = "brand") -> str:
    """A palette colour for charts, night-aware."""
    return (_CHART_NIGHT if is_night() else CHART)[name]


def style_fig(fig):
    """Re-colour a Plotly figure for the current day/night mode: Lendisi
    font, transparent background (the page colour shows through), soft grid."""
    fig.update_layout(font=dict(family=_FONT), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      hoverlabel=dict(font_family=_FONT))
    if not is_night():
        fig.update_layout(font=dict(color="#3E5247"))
        fig.update_xaxes(gridcolor="rgba(23,56,43,0.08)", zerolinecolor="rgba(23,56,43,0.3)")
        fig.update_yaxes(gridcolor="rgba(23,56,43,0.08)")
        return fig
    swap = {CHART[k].upper(): _CHART_NIGHT[k] for k in CHART}
    for tr in fig.data:
        marker = getattr(tr, "marker", None)
        if marker is not None and marker.color is not None:
            c = marker.color
            if isinstance(c, (list, tuple)):
                marker.color = [swap.get(str(x).upper(), x) for x in c]
            else:
                marker.color = swap.get(str(c).upper(), c)
        if hasattr(tr, "textfont"):
            tr.textfont.color = "#D6D9CF"
    fig.update_layout(font=dict(color="#D6D9CF"), legend_font_color="#D6D9CF")
    if fig.layout.title and fig.layout.title.text:          # only style titles that exist
        fig.update_layout(title_font_color="#ECE9DF")
    fig.update_xaxes(color="#A6B2A9", gridcolor="rgba(236,233,223,0.08)", zerolinecolor="rgba(236,233,223,0.3)")
    fig.update_yaxes(color="#D6D9CF", gridcolor="rgba(236,233,223,0.08)")
    return fig
