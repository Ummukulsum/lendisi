# ============================================================
# ui/theme.py — Lendisi visual system (green & white brand)
#
# DESIGN TOKENS (CSS variables on :root, re-set for night mode)
#   colour   --ln-bg page · --ln-surface cards/inputs · --ln-pale tints
#            --ln-ink / --ln-muted text · --ln-rule lines
#            --ln-accent brand green · --ln-bright highlight
#            --ln-good / --ln-bad / --ln-warn outcomes
#            --ln-band forest gradient (landing + every page's header band)
#   type     --ln-sans Inter (everything) · --ln-serif Playfair Display
#            (big statements only: landing, intro, page headlines)
#            --ln-mono Spline Sans Mono (figures)
#   shape    --ln-r-ctl 10px controls · --ln-r-card 14px cards · --ln-r-panel 20px panels
#   depth    --ln-shadow cards · --ln-shadow-lift hover
#   motion   --ln-t 180ms · --ln-ease
#
# Every page opens with the forest band (header, step bar, headline);
# the working area below stays light (day) or dark green (night).
# page_head() returns the band so each screen can put its headline in it.
#
# One place for fonts, colours, the logo and the custom HTML pieces
# used by the screens. White surfaces, deep green #14532D for the
# brand, buttons and links, bright green #22C55E for highlights
# (the check in the logo), pale green #F0FDF4 panels. Numbers are
# set in a monospace face so figures line up like a statement.
# Pair with .streamlit/config.toml (base = "light").
# ============================================================

import base64
import functools
import os

import streamlit as st

INK = "#0F2A1B"      # text: near-black green
MUTED = "#5B7466"
RULE = "#D0DDD5"
ACCENT = "#14532D"   # brand deep green: buttons, links, focus
BRIGHT = "#22C55E"   # the logo's check mark: highlights
PALE = "#F0FDF4"     # panels
GOOD = "#16A34A"     # approved (readable on white)
BAD = "#DC2626"      # declined
BG = "#FFFFFF"

# Same colours as CSS variables, for inline HTML styles. They follow the
# day/night switch automatically (the Python hex values above do not).
CSS_INK, CSS_MUTED, CSS_GOOD, CSS_BAD = "var(--ln-ink)", "var(--ln-muted)", "var(--ln-good)", "var(--ln-bad)"
CSS_WARN = "var(--ln-warn)"   # borderline (car financing)

ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
LOGO_HEADER = os.path.join(ASSETS, "lendisi_logo_header.png")
LOGO_WHITE = os.path.join(ASSETS, "lendisi_logo_white.png")
FAVICON = os.path.join(ASSETS, "lendisi_favicon.png")
ICON = os.path.join(ASSETS, "lendisi_avatar.png")   # square, for the chat avatar


@functools.lru_cache(maxsize=8)
def _data_uri(path: str) -> str:
    try:
        with open(path, "rb") as f:
            return "data:image/png;base64," + base64.b64encode(f.read()).decode()
    except OSError:
        return ""


def is_night() -> bool:
    return bool(st.session_state.get("night", False))


def logo_html(variant: str = "header", height: int = 36) -> str:
    """The Lendisi logo as an inline <img> (falls back to the word mark)."""
    uri = _data_uri(LOGO_WHITE if variant == "white" else LOGO_HEADER)
    if not uri:
        return '<span class="ln-brand">lendisi</span>'
    return f'<img class="ln-logo" src="{uri}" alt="Lendisi" style="height:{height}px">'

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&family=Spline+Sans+Mono:wght@400;500;600&display=swap');

:root {
  --ln-bg: #F5F8F5; --ln-ink: #0F2A1B; --ln-muted: #5B7466; --ln-rule: #D6E2DA;
  --ln-accent: #14532D; --ln-bright: #22C55E; --ln-pale: #EEF6F0; --ln-hover: #1F7444;
  --ln-good: #16A34A; --ln-bad: #DC2626; --ln-zone: #DCFCE7; --ln-warn: #B45309;
  --ln-brand: #14532D; --ln-surface: #FFFFFF;
  --ln-band: radial-gradient(130% 160% at 50% -60%, #1F7444 0%, #14532D 52%, #0D3A20 100%);
  --ln-band-deep: #14532D; --ln-on-band: #FFFFFF; --ln-on-band-soft: #C4D9CB;
  --ln-sans: 'Inter', 'Helvetica Neue', Arial, sans-serif;
  --ln-serif: 'Playfair Display', Georgia, 'Times New Roman', serif;
  --ln-mono: 'Spline Sans Mono', ui-monospace, Menlo, monospace;
  --ln-r-ctl: 10px; --ln-r-card: 14px; --ln-r-panel: 20px;
  --ln-shadow: 0 1px 2px rgba(13, 58, 32, 0.05), 0 8px 24px -12px rgba(13, 58, 32, 0.16);
  --ln-shadow-lift: 0 2px 4px rgba(13, 58, 32, 0.06), 0 14px 32px -14px rgba(13, 58, 32, 0.24);
  --ln-t: 180ms; --ln-ease: cubic-bezier(0.22, 1, 0.36, 1);
}

/* ---- Base ---- */
.stApp, .stMarkdown, p, li, label, input, textarea, button,
h1, h2, h3, h4, h5, h6 { font-family: var(--ln-sans); }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: var(--ln-bg); }
[data-testid="stHeader"] { background: transparent !important; }
.block-container { max-width: 1200px; padding-top: 3.5rem; }
h1, h2, h3, h4 { letter-spacing: -0.02em; }
/* section titles (##### in the dashboards) and small labels (######), same scale on every page */
.stApp h5 { font-size: 19px !important; font-weight: 700 !important; letter-spacing: -0.01em; color: var(--ln-ink);
  margin: 8px 0 6px !important; padding: 0 !important; }
.stApp h6 { font-size: 12.5px !important; font-weight: 700 !important; letter-spacing: 0.1em; text-transform: uppercase;
  color: var(--ln-muted); margin: 18px 0 8px !important; padding: 0 !important; }
hr { border-color: var(--ln-rule) !important; }

/* ---- Cards and containers ---- */
[data-testid="stVerticalBlockBorderWrapper"], .st-key-ln_card { border-radius: var(--ln-r-card) !important;
  border-color: var(--ln-rule) !important; }
[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"][class*="border"],
[data-testid="stVerticalBlockBorderWrapper"] { background: var(--ln-surface); box-shadow: var(--ln-shadow); }
[data-testid="stExpander"] details { border-radius: var(--ln-r-card); border-color: var(--ln-rule);
  background: var(--ln-surface); }
[data-testid="stExpander"] summary { border-radius: var(--ln-r-card); transition: background var(--ln-t) ease; }
[data-testid="stExpander"] summary:hover { background: var(--ln-pale); }
[data-testid="stExpander"] summary p { font-weight: 600; }
[data-testid="stAlert"] { border-radius: var(--ln-r-ctl); }
/* Alerts in the Lendisi palette (Streamlit's info box is blue by default) */
[data-testid="stAlertContainer"] { border-radius: var(--ln-r-ctl) !important; border-left: 3px solid var(--ln-alert-edge, var(--ln-accent)) !important;
  background: var(--ln-alert-bg, var(--ln-pale)) !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) { --ln-alert-bg: var(--ln-pale); --ln-alert-edge: var(--ln-accent); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) { --ln-alert-bg: rgba(22, 163, 74, 0.10); --ln-alert-edge: var(--ln-good); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) { --ln-alert-bg: rgba(180, 83, 9, 0.09); --ln-alert-edge: var(--ln-warn); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) { --ln-alert-bg: rgba(220, 38, 38, 0.08); --ln-alert-edge: var(--ln-bad); }
[data-testid="stAlertContainer"] p, [data-testid="stAlertContainer"] li { color: var(--ln-ink) !important; }
[data-testid="stAlertContainer"] [data-testid="stIconMaterial"], [data-testid="stAlertContainer"] svg { color: var(--ln-alert-edge) !important; }
[data-testid="stMetric"] { background: var(--ln-surface); border: 1px solid var(--ln-rule); border-radius: var(--ln-r-card);
  padding: 14px 16px 12px; box-shadow: var(--ln-shadow); height: 100%; }
[data-testid="stMetricValue"] { font-family: var(--ln-mono); }
[data-testid="stMetricLabel"] p { color: var(--ln-muted) !important; font-weight: 600; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border-radius: var(--ln-r-ctl); overflow: hidden; }
[data-testid="stPopoverBody"] { border-radius: var(--ln-r-card) !important; }

/* ---- Buttons: one shape, one motion ---- */
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button, [data-testid="stPopover"] button {
  border-radius: var(--ln-r-ctl); font-weight: 600; min-height: 44px;
  transition: background var(--ln-t) ease, border-color var(--ln-t) ease, color var(--ln-t) ease,
              box-shadow var(--ln-t) ease, transform var(--ln-t) var(--ln-ease); }
.stButton > button:active:not(:disabled), .stFormSubmitButton > button:active:not(:disabled),
.stDownloadButton > button:active:not(:disabled) { transform: translateY(1px); }
.stButton > button:disabled, .stFormSubmitButton > button:disabled { opacity: 0.45; cursor: not-allowed; }
.stButton > button:focus-visible, .stFormSubmitButton > button:focus-visible, .stDownloadButton > button:focus-visible,
[data-testid="stPopover"] button:focus-visible { outline: 2px solid var(--ln-bright) !important; outline-offset: 2px; }
.stButton > button[kind="secondary"], .stDownloadButton > button { background: var(--ln-surface); border: 1px solid var(--ln-rule);
  color: var(--ln-accent); }
.stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover { border-color: var(--ln-accent);
  background: var(--ln-pale); color: var(--ln-accent); }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] { color: #FFFFFF;
  background: var(--ln-accent); border-color: var(--ln-accent); box-shadow: 0 6px 16px -10px rgba(13, 58, 32, 0.6); }
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
  background: var(--ln-hover); border-color: var(--ln-hover); color: #FFFFFF; box-shadow: var(--ln-shadow-lift); }

/* ---- Older screens (form, recourse) keep their classes, restyled ---- */
.step-pill { display: inline-block; padding: 2px 0; margin: 0 14px 16px 0; font-size: 12px;
  font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; border-bottom: 2px solid transparent; }
.step-active  { color: var(--ln-ink); border-bottom-color: var(--ln-bright); }
.step-done    { color: var(--ln-muted); }
.step-pending { color: #A9BDB1; }
/* Clickable step bar (ui/steps.py) */
.st-key-ln_steps { margin: 0 0 16px; }
.st-key-ln_steps button { text-decoration: none !important; min-height: 0 !important; padding: 2px 0 !important; border-radius: 0 !important;
  border: 0 !important; border-bottom: 2px solid transparent !important; background: transparent !important; }
.st-key-ln_steps button p { font-size: 12px; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
  color: var(--ln-muted); }
.st-key-ln_steps button:hover:not(:disabled) p { color: var(--ln-accent); }
.st-key-ln_steps button:disabled p { color: #A9BDB1; }
.st-key-ln_steps [class*="_active"] button { border-bottom-color: var(--ln-bright) !important; cursor: default; }
.st-key-ln_steps [class*="_active"] button p { color: var(--ln-ink); }
/* Clickable check chips on the result screen (popovers) */
.st-key-ln_checks { margin: 18px 0 4px; }
.st-key-ln_checks [data-testid="stPopover"] button { min-height: 0; padding: 7px 12px; border-radius: var(--ln-r-ctl);
  border: 1px solid var(--ln-rule); background: var(--ln-pale); }
.st-key-ln_checks [data-testid="stPopover"] button:hover { border-color: var(--ln-accent); }
.st-key-ln_checks [data-testid="stPopover"] button p { font-size: 13px; }
.banner-reject, .banner-approve { border: 1px solid var(--ln-rule); border-radius: 0; padding: 16px 20px; margin-bottom: 16px; background: transparent; }
.banner-title-reject  { color: var(--ln-bad); font-size: 18px; font-weight: 700; }
.banner-title-approve { color: var(--ln-good); font-size: 18px; font-weight: 700; }
.banner-sub { color: var(--ln-muted); font-size: 13px; margin-top: 4px; }
.disclaimer { border-top: 1px solid var(--ln-rule); padding: 10px 0 0; font-size: 12px; color: var(--ln-muted); margin-top: 12px; }

/* ---- Header band: forest gradient, full width, behind header + step bar + headline ---- */
.st-key-ln_band { position: relative; isolation: isolate; padding-bottom: 34px; margin-bottom: 18px;
  --ln-ink: var(--ln-on-band); --ln-muted: var(--ln-on-band-soft); --ln-accent: #FFFFFF; --ln-hover: #4ADE80;
  --ln-good: #4ADE80; --ln-bad: #FCA5A5; --ln-warn: #FCD34D; --ln-rule: rgba(255, 255, 255, 0.2);
  --ln-pale: rgba(255, 255, 255, 0.08); --ln-surface: rgba(255, 255, 255, 0.08); }
.st-key-ln_band::before { content: ""; position: absolute; z-index: -1; top: -120px; bottom: 0; left: 50%;
  width: 100vw; transform: translateX(-50%); background: var(--ln-band); box-shadow: 0 1px 0 rgba(255, 255, 255, 0.06); }
.st-key-ln_band p, .st-key-ln_band h1, .st-key-ln_band li { color: var(--ln-ink); }
.st-key-ln_band .ln-headline { font-family: var(--ln-serif); font-weight: 700; letter-spacing: -0.015em; color: #FFFFFF; }
.st-key-ln_band .ln-sub, .st-key-ln_band [data-testid="stCaptionContainer"] p { color: var(--ln-on-band-soft) !important; }
.st-key-ln_band .ln-sub strong { color: #FFFFFF; }
.st-key-ln_band .ln-score small, .st-key-ln_band .ln-verdict small { color: var(--ln-on-band-soft); }
.st-key-ln_band .stButton > button[kind="tertiary"], .st-key-ln_band .stButton > button[kind="tertiary"] p { color: #FFFFFF; }
.st-key-ln_band .stButton > button[kind="tertiary"]:hover p { color: #4ADE80; }
.st-key-ln_band .st-key-ln_steps button:disabled p { color: rgba(255, 255, 255, 0.38); }
.st-key-ln_band .st-key-ln_steps button:hover:not(:disabled) p { color: #4ADE80; }
.st-key-ln_band [data-testid="stPopover"] button { background: rgba(255, 255, 255, 0.08) !important;
  border: 1px solid rgba(255, 255, 255, 0.22) !important; color: #FFFFFF !important; }
.st-key-ln_band [data-testid="stPopover"] button:hover { background: rgba(255, 255, 255, 0.14) !important;
  border-color: rgba(255, 255, 255, 0.45) !important; }
.st-key-ln_band [data-testid="stPopover"] button p, .st-key-ln_band [data-testid="stPopover"] button svg { color: #FFFFFF !important; }
.st-key-ln_band [data-testid="stPopover"] button [data-testid="stMarkdownContainer"] span[class*="green"],
.st-key-ln_band [data-testid="stPopover"] button span[style*="green"] { color: #4ADE80 !important; }
.st-key-ln_band hr { border-color: rgba(255, 255, 255, 0.16) !important; }
.st-key-ln_band .stMarkdownColoredText { filter: brightness(1.7) saturate(1.15); }
/* header links: one row, flush right, same spacing on every screen */
.st-key-ln_nav_links { gap: 22px !important; }
.st-key-ln_nav_links .stButton > button[kind="tertiary"] { min-height: 32px; }
.st-key-ln_band [data-testid="stTooltipIcon"] svg { stroke: var(--ln-on-band-soft); }

/* ---- Header ---- */
.ln-brand { font-weight: 800; font-size: 22px; letter-spacing: -0.03em; line-height: 1.1; }
.ln-appline { font-family: var(--ln-mono); font-size: 13px; color: var(--ln-muted); }

/* ---- Result: hero ---- */
.ln-eyebrow { font-size: 12px; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; color: var(--ln-muted); margin: 0 0 8px; }
.ln-hero { display: flex; justify-content: space-between; align-items: flex-end; gap: 32px; flex-wrap: wrap; }
.ln-hero > div:first-child { flex: 1 1 520px; min-width: 0; }
.ln-headline { font-size: 40px; line-height: 1.1; font-weight: 800; letter-spacing: -0.035em; margin: 0; text-wrap: balance; color: var(--ln-ink); }
.ln-sub { margin: 12px 0 0; color: var(--ln-muted); font-size: 15px; line-height: 1.5; max-width: 680px; }
.ln-score { font-family: var(--ln-mono); font-size: 84px; font-weight: 600; letter-spacing: -0.05em; line-height: 0.85; }
.ln-score small { font-size: 18px; color: var(--ln-muted); letter-spacing: 0; font-weight: 400; margin-left: 4px; }

/* ---- Result: approval scale ---- */
.ln-scale { position: relative; height: 122px; margin: 24px 12px 8px; }
.ln-zone { position: absolute; left: 50%; right: 0; top: 40px; height: 40px; background: var(--ln-zone); }
.ln-zone { border-radius: 0 6px 6px 0; }
.ln-zone.off { background: repeating-linear-gradient(135deg, rgba(220,38,38,0.08) 0 6px, transparent 6px 12px); }
.ln-zone.off span { color: var(--ln-bad); }
.ln-checks { display: flex; gap: 10px; flex-wrap: wrap; margin: 18px 0 4px; }
.ln-check { display: flex; align-items: baseline; gap: 8px; padding: 8px 12px; border: 1px solid var(--ln-line, #22324A); border-radius: 6px; font-size: 13px; }
.ln-check span { color: var(--ln-muted); }
.ln-check small { color: var(--ln-muted); font-size: 11px; }
.ln-verdict { font-family: var(--ln-mono); font-size: 56px; font-weight: 600; letter-spacing: -0.04em; line-height: 0.9; text-align: right; }
.ln-verdict small { display: block; font-size: 15px; color: var(--ln-muted); letter-spacing: 0; font-weight: 400; margin-top: 8px; }
.ln-zone span { position: absolute; right: 10px; top: 11px; font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--ln-good); }
.ln-axis { position: absolute; left: 0; right: 0; top: 80px; height: 1.5px; background: var(--ln-ink); }
.ln-ticks { position: absolute; left: 0; right: 0; top: 74px; height: 6px;
  background-image: repeating-linear-gradient(90deg, var(--ln-ink) 0 1px, transparent 1px 10%); }
.ln-line { position: absolute; left: 50%; top: 28px; width: 2px; height: 60px; background: var(--ln-ink); transform: translateX(-1px); }
.ln-tick { position: absolute; top: 90px; transform: translateX(-50%); font-family: var(--ln-mono); font-size: 11px; color: var(--ln-muted); }
.ln-you { position: absolute; top: 47px; width: 26px; height: 26px; border-radius: 50%; transform: translateX(-50%);
  border: 4px solid var(--ln-bg); box-sizing: border-box; }
.ln-was { position: absolute; top: 53px; width: 14px; height: 14px; border-radius: 50%; transform: translateX(-50%);
  border: 1.5px dashed var(--ln-muted); box-sizing: border-box; }
.ln-path { position: absolute; transform: translateX(-50%); padding: 2px 6px; border-radius: 4px; border: 1.5px solid var(--ln-ink);
  background: var(--ln-bg); color: var(--ln-ink); font-family: var(--ln-mono); font-size: 12px; font-weight: 600; white-space: nowrap; }
.ln-path.on { background: var(--ln-ink); color: var(--ln-bg); }

/* ---- Result: section labels and slider notes ---- */
.ln-h2 { font-size: 13px; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; margin: 6px 0 14px; color: var(--ln-ink); }
.ln-note { display: flex; justify-content: space-between; gap: 12px; font-size: 12px; color: var(--ln-muted); margin: -10px 0 14px; }
.ln-note b { font-family: var(--ln-mono); font-weight: 500; color: var(--ln-accent); }
.ln-repay { border-top: 1px solid var(--ln-rule); padding-top: 14px; margin-top: 6px; }
.ln-repay div { font-size: 13px; color: var(--ln-muted); }
.ln-repay strong { font-family: var(--ln-mono); font-size: 22px; font-weight: 600; color: var(--ln-ink); }

/* ---- Result: SHAP waterfall ---- */
.ln-wf-row { display: grid; grid-template-columns: minmax(0, 190px) minmax(0, 1fr) 52px; gap: 14px; align-items: center;
  min-height: 38px; border-bottom: 1px solid var(--ln-rule); font-size: 14px; color: var(--ln-ink); }
.ln-wf-row.total { font-weight: 800; border-bottom-color: var(--ln-ink); }
.ln-wf-track { position: relative; height: 14px; }
.ln-wf-track.line::after { content: ""; position: absolute; left: var(--ln-line, 50%); top: -12px; bottom: -12px; border-left: 1.5px dashed var(--ln-ink); opacity: 0.6; }
.ln-wf-bar { position: absolute; top: 0; bottom: 0; }
.ln-wf-val { font-family: var(--ln-mono); text-align: right; font-weight: 600; }
.ln-caption { font-size: 12px !important; color: var(--ln-muted); line-height: 1.5; margin: 12px 0 0; }
.ln-wf-note { font-size: 13px; line-height: 1.5; color: var(--ln-ink); background: var(--ln-pale);
  border-left: 3px solid var(--ln-bad); border-radius: 6px; padding: 10px 12px; margin: 0 0 14px; }
.ln-wf-note.warn { border-left-color: var(--ln-warn); }
.ln-wf-note.good { border-left-color: var(--ln-good); }
/* ---- Car financing ---- */
.ln-live { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px 18px; margin-top: 6px; }
.ln-live div { font-size: 12px; color: var(--ln-muted); }
.ln-live strong { display: block; font-family: var(--ln-mono); font-size: 18px; font-weight: 600; color: var(--ln-ink); }
.ln-field-msg { font-size: 13px; margin: -6px 0 10px; }
.ln-rule-row { display: grid; grid-template-columns: 22px minmax(0, 1fr) auto; gap: 8px; padding: 6px 0;
  border-bottom: 1px solid var(--ln-rule); font-size: 14px; color: var(--ln-ink); }
.ln-rule-row small { display: block; color: var(--ln-muted); font-size: 12px; }
.ln-rule-row .num { font-family: var(--ln-mono); text-align: right; }

/* ---- Result: bank table ---- */
.ln-table-wrap { overflow-x: auto; }
.ln-table { width: 100%; border-collapse: collapse; font-size: 14px; color: var(--ln-ink); }
.ln-table th { text-align: left; font-weight: 600; font-size: 12px; color: var(--ln-muted); padding: 8px 12px 8px 0; border-bottom: 1.5px solid var(--ln-accent); }
.ln-table td { padding: 10px 12px 10px 0; border-bottom: 1px solid var(--ln-rule); }
.ln-table .num { font-family: var(--ln-mono); text-align: right; }
.ln-table th.num { font-family: var(--ln-sans); }
.ln-table a { color: var(--ln-accent); }
.ln-locked { font-size: 16px; line-height: 1.5; margin: 0 0 12px; color: var(--ln-ink); }

/* ---- Header (brand + application line + text links) ---- */
.ln-header { display: flex; align-items: center; gap: 28px; flex-wrap: wrap; }
.ln-header .ln-brand { font-size: 20px; color: var(--ln-accent); }
.ln-logo { display: block; width: auto; }
.stButton > button[kind="tertiary"] { color: var(--ln-accent); font-weight: 600; font-size: 14px;
  text-decoration: underline; text-underline-offset: 3px; padding: 0; min-height: 32px; }
.stButton > button[kind="tertiary"]:hover { color: var(--ln-good); }
.stButton > button[kind="tertiary"] p { font-size: 14px; }

/* ---- Adjust column: custom labels, thin sliders, rule on the right ---- */
.st-key-ln_adjust { border-right: 1px solid var(--ln-rule); padding-right: 32px; }
.st-key-ln_adjust .stButton { text-align: right; }
.ln-ctl { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; margin-bottom: -14px; }
.ln-ctl span { font-size: 16px; font-weight: 600; color: var(--ln-ink); }
.ln-ctl b { font-family: var(--ln-mono); font-size: 18px; font-weight: 600; color: var(--ln-ink); }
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
.ln-repay-note { color: var(--ln-muted); font-size: 14px; }
.ln-h2-row { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; }
.ln-h2-row small { font-size: 12px; font-weight: 400; letter-spacing: 0; text-transform: none; color: var(--ln-muted); }

/* ---- Application form ---- */
[data-testid="stForm"] { border: none !important; padding: 0 !important; }
.ln-form-h { border-top: 1px solid var(--ln-rule); padding-top: 18px; margin-top: 18px; }
.ln-form-repay { border-top: none; margin-top: 28px; padding: 14px 16px; background: var(--ln-pale); border-radius: var(--ln-r-card); }
.stNumberInput input, .stTextInput input { font-family: var(--ln-mono) !important; font-size: 16px !important; }
[data-baseweb="input"], [data-baseweb="select"] > div, .stNumberInput [data-baseweb="input"] {
  border-radius: var(--ln-r-ctl) !important; background: var(--ln-surface) !important; border: 1px solid var(--ln-rule) !important;
  transition: border-color var(--ln-t) ease, box-shadow var(--ln-t) ease; }
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within { border-color: var(--ln-accent) !important; }
.stNumberInput [data-testid^="stNumberInputStep"] { background: var(--ln-pale) !important; border-left: 1px solid var(--ln-rule) !important; border-radius: 0 !important; }
/* Streamlit 1.59 inputs (react-aria) */
[data-testid="stNumberInputContainer"], [data-testid="stTextInputRootElement"], .stSelectbox [role="group"],
[data-testid="stDateInputField"] { border-radius: var(--ln-r-ctl) !important; background: var(--ln-surface) !important;
  border: 1px solid var(--ln-rule) !important; overflow: hidden; transition: border-color var(--ln-t) ease, box-shadow var(--ln-t) ease; }
[data-testid="stNumberInputContainer"]:focus-within, [data-testid="stTextInputRootElement"]:focus-within,
.stSelectbox [role="group"]:focus-within, [data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within {
  border-color: var(--ln-accent) !important; box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.18) !important; }
[data-testid="stTextInputRootElement"]:hover, [data-testid="stNumberInputContainer"]:hover,
.stSelectbox [role="group"]:hover { border-color: var(--ln-muted) !important; }
/* validation messages under fields */
[data-testid="InputInstructions"], .stNumberInput [data-testid="stWidgetLabel"] + div small { color: var(--ln-muted); }
[data-testid="stWidgetLabel"] p { font-size: 14px; font-weight: 600; color: var(--ln-ink); }
.stRadio [role="radiogroup"] { gap: 6px 24px; }
.stFormSubmitButton > button { min-height: 52px; font-size: 16px; }

/* ---- Chat, tabs, header ---- */
[data-testid="stChatMessage"] { border-radius: var(--ln-r-card); background: var(--ln-surface); border: 1px solid var(--ln-rule); }
[data-testid="stChatMessage"]:has(img) { background: var(--ln-pale); border: 1px solid #DCEFE2; }
[data-testid="stChatInput"] textarea { font-family: var(--ln-sans); }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--ln-rule); }
.stTabs [data-baseweb="tab"] { padding: 10px 14px; border-radius: var(--ln-r-ctl) var(--ln-r-ctl) 0 0;
  transition: background var(--ln-t) ease, color var(--ln-t) ease; }
.stTabs [data-baseweb="tab"]:hover { background: var(--ln-pale); }
.stTabs [data-baseweb="tab"] p { font-size: 14.5px; font-weight: 600; color: var(--ln-muted); }
.stTabs [aria-selected="true"], .stTabs [aria-selected="true"] p { color: var(--ln-accent) !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--ln-bright) !important; height: 3px; border-radius: 3px 3px 0 0; }
.stTabs [data-baseweb="tab-border"] { display: none; }
a, [data-testid="stMarkdownContainer"] a { color: var(--ln-accent) !important; text-underline-offset: 2px; }
[data-testid="stMarkdownContainer"] a:hover { color: var(--ln-good) !important; }

@media (prefers-reduced-motion: reduce) {
  .stButton > button, .stFormSubmitButton > button, [data-testid="stPopover"] button, .stTabs [data-baseweb="tab"] { transition: none !important; }
}
@media (max-width: 640px) {
  .ln-headline { font-size: 28px; }
  .ln-score { font-size: 56px; }
  .ln-verdict { font-size: 40px; }
  .ln-wf-row { grid-template-columns: minmax(0, 120px) minmax(0, 1fr) 44px; gap: 10px; font-size: 13px; }
  .st-key-ln_adjust { border-right: none; padding-right: 0; }
}
</style>
"""


# ---- Night mode ----
# Streamlit cannot switch its built-in theme from a button, so night mode
# re-colours everything with CSS: the palette variables above, plus
# Streamlit's own widgets (inputs, menus, pop-outs, chat, tabs, tables).
# Contrast: body text #E8F5EC on #0B1A12 is about 16:1, muted text
# #A3BFAE about 9:1, buttons #052E16 on #22C55E about 8:1.
NIGHT_CSS = """
<style>
:root {
  --ln-bg: #0F241A; --ln-surface: #15301F; --ln-pale: #183824; --ln-ink: #E8F5EC; --ln-muted: #A9C4B3;
  --ln-rule: #2A4A36; --ln-accent: #4ADE80; --ln-bright: #22C55E; --ln-hover: #4ADE80;
  --ln-good: #4ADE80; --ln-bad: #F87171; --ln-zone: #14532D; --ln-brand: #14532D; --ln-warn: #FBBF24;
  --ln-band: radial-gradient(130% 160% at 50% -60%, #217040 0%, #165030 52%, #11402A 100%);
  --ln-band-deep: #165030; --ln-on-band-soft: #A9C4B3;
  --ln-shadow: 0 1px 2px rgba(0, 0, 0, 0.25), 0 10px 26px -14px rgba(0, 0, 0, 0.6);
  --ln-shadow-lift: 0 2px 4px rgba(0, 0, 0, 0.3), 0 16px 34px -14px rgba(0, 0, 0, 0.7);
}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stBottom"],
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"], [data-testid="stMain"] {
  background: var(--ln-bg) !important; color: var(--ln-ink); }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stHeader"] * { color: var(--ln-muted); }
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp td, .stApp th, .stApp summary, .stApp strong, .stApp em, [data-testid="stMetricValue"],
[data-testid="stMetricLabel"] p, [data-testid="stWidgetLabel"] p { color: var(--ln-ink); }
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
.stNumberInput [data-testid^="stNumberInputStep"] { background: var(--ln-pale) !important; color: var(--ln-ink) !important; }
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
  border: 1px solid var(--ln-rule); }
[data-testid="stPopoverBody"] p, [data-testid="stPopoverBody"] li { color: var(--ln-ink); }
[data-baseweb="tooltip"] div { background: var(--ln-pale) !important; color: var(--ln-ink) !important; }

/* Buttons */
.stButton > button[kind="secondary"], [data-testid="stPopover"] button, .stDownloadButton > button {
  background: var(--ln-surface) !important; color: var(--ln-ink) !important; border-color: var(--ln-rule) !important; }
.stButton > button[kind="secondary"]:hover, [data-testid="stPopover"] button:hover {
  border-color: var(--ln-accent) !important; color: var(--ln-accent) !important; }
.stButton > button[kind="secondary"] p, [data-testid="stPopover"] button p { color: inherit; }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
  background: var(--ln-bright) !important; border-color: var(--ln-bright) !important; }
.stButton > button[kind="primary"] p, .stFormSubmitButton > button[kind="primary"] p { color: #052E16 !important; }
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
  background: #4ADE80 !important; border-color: #4ADE80 !important; }
.stButton > button[kind="tertiary"] p { color: var(--ln-accent); }
.stButton > button:disabled { opacity: 0.55; }

/* Expanders, alerts, tabs, chat, sliders, tables */
[data-testid="stExpander"] details { background: var(--ln-surface); border-color: var(--ln-rule); }
[data-testid="stExpander"] summary svg { color: var(--ln-muted); }
[data-testid="stAlert"] > div { filter: brightness(0.95); }
[data-testid="stAlert"] p, [data-testid="stAlert"] li { color: var(--ln-ink) !important; }
.stTabs [data-baseweb="tab-list"] { border-bottom-color: var(--ln-rule); }
.stTabs [data-baseweb="tab"] p { color: var(--ln-muted); }
.stTabs [aria-selected="true"] p { color: var(--ln-accent) !important; }
[data-testid="stChatMessage"] { background: var(--ln-surface); border: 1px solid var(--ln-rule); }
[data-testid="stChatMessage"]:has(img) { background: var(--ln-pale); border-color: #2A5A3C; }
[data-testid="stChatInput"], [data-testid="stChatInput"] > div { background: var(--ln-surface) !important; border-color: var(--ln-rule) !important; }
[data-testid="stChatInput"] textarea { color: var(--ln-ink) !important; -webkit-text-fill-color: var(--ln-ink); }
[data-testid="stChatInput"] textarea::placeholder { color: var(--ln-muted) !important; -webkit-text-fill-color: var(--ln-muted); }
[data-testid="stSlider"] [role="slider"] { background: var(--ln-bright) !important; }
[data-testid="stTickBarMin"], [data-testid="stTickBarMax"], [data-testid="stSliderThumbValue"] { color: var(--ln-muted) !important; }
/* st.dataframe draws on a canvas in the light theme: invert it, keep hues */
[data-testid="stDataFrame"], [data-testid="stTable"] { filter: invert(0.92) hue-rotate(180deg); }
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
    """Day / night switch shown in the header of every screen."""
    night = is_night()
    label = "Day mode" if night else "Night mode"
    icon = ":material/light_mode:" if night else ":material/dark_mode:"
    if st.button(label, key=key, type="tertiary", icon=icon,
                 help="Switch between the light and dark theme"):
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
    """The forest header band of the current page (set up in app.py).
    Screens put their step bar and headline in it:  with page_head(): ..."""
    band = st.session_state.get("_ln_band")
    return band if band is not None else st.container()


# Chart palette: the same greens, red and amber as the rest of the app
CHART = {"brand": "#14532D", "good": "#16A34A", "bad": "#DC2626", "warn": "#B45309",
         "neutral": "#A7BFB0", "ink": "#334E40"}


def chart_colour(name: str = "brand") -> str:
    """A palette colour for Streamlit's built-in charts, night-aware."""
    night = {"brand": "#22C55E", "good": "#4ADE80", "bad": "#F87171", "warn": "#FBBF24",
             "neutral": "#5E7D6B", "ink": "#C9DDD0"}
    return (night if is_night() else CHART)[name]


def style_fig(fig):
    """Re-colour a Plotly figure for the current day/night mode: Lendisi
    fonts, transparent background (the page colour shows through), soft grid."""
    fig.update_layout(font=dict(family="Inter, Helvetica Neue, Arial, sans-serif"),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      hoverlabel=dict(font_family="Inter, Helvetica Neue, Arial, sans-serif"))
    if not is_night():
        fig.update_xaxes(gridcolor="rgba(15,42,27,0.08)", zerolinecolor="rgba(15,42,27,0.25)")
        fig.update_yaxes(gridcolor="rgba(15,42,27,0.08)")
        return fig
    swap = {"#14532D": "#22C55E", "#16A34A": "#4ADE80", "#DC2626": "#F87171"}
    for tr in fig.data:
        marker = getattr(tr, "marker", None)
        if marker is not None and marker.color is not None:
            c = marker.color
            marker.color = [swap.get(x, x) for x in c] if isinstance(c, (list, tuple)) else swap.get(c, c)
        if hasattr(tr, "textfont"):
            tr.textfont.color = "#C9DDD0"
    fig.update_layout(font=dict(color="#C9DDD0"), legend_font_color="#C9DDD0")
    if fig.layout.title and fig.layout.title.text:          # only style titles that exist
        fig.update_layout(title_font_color="#E8F5EC")
    fig.update_xaxes(color="#A3BFAE", gridcolor="rgba(232,245,236,0.08)", zerolinecolor="rgba(232,245,236,0.3)")
    fig.update_yaxes(color="#C9DDD0", gridcolor="rgba(232,245,236,0.08)")
    return fig


# ---- Welcome screen ----
WELCOME_CSS = """
<style>
.ln-welcome { display: flex; flex-direction: column; gap: 16px; padding: 40px 44px; border-radius: 18px;
  background: var(--ln-brand); }
.ln-welcome .ln-logo { margin-bottom: 8px; }
.ln-welcome h1 { font-size: 48px; line-height: 1.04; font-weight: 800; letter-spacing: -0.035em; margin: 0; color: #FFFFFF;
  text-wrap: balance; max-width: 820px; }
.ln-welcome h1 em { font-style: normal; color: var(--ln-bright); }
.ln-welcome p { font-size: 17px; line-height: 1.55; color: #D0DDD5; margin: 0; max-width: 660px; }
.ln-welcome .ln-tagline { font-size: 12px; font-weight: 600; letter-spacing: 0.22em; text-transform: uppercase; color: #B8D4C2; }
.ln-role { border: 1px solid var(--ln-rule); border-top: 4px solid var(--ln-bright); border-radius: 14px; padding: 22px 24px;
  background: var(--ln-pale); display: flex; flex-direction: column; gap: 10px; min-height: 230px; }
.ln-role .tag { font-family: var(--ln-mono); font-size: 12px; color: var(--ln-accent); letter-spacing: 0.04em; font-weight: 600; }
.ln-role h2 { font-size: 26px; font-weight: 800; letter-spacing: -0.02em; margin: 0; color: var(--ln-ink); }
.ln-role p { font-size: 15px; line-height: 1.55; color: var(--ln-ink); margin: 0; }
.ln-role ul { list-style: none; margin: 4px 0 0; padding: 0; display: flex; flex-direction: column; gap: 6px; }
.ln-role li { font-size: 14px; color: var(--ln-muted); padding-left: 16px; position: relative; }
.ln-role li::before { content: ""; position: absolute; left: 0; top: 7px; width: 7px; height: 7px; border-radius: 50%; background: var(--ln-bright); }
.ln-role .who { font-family: var(--ln-mono); font-size: 12px; color: var(--ln-muted); margin-top: auto; }
@media (max-width: 640px) { .ln-welcome { padding: 28px 22px; } .ln-welcome h1 { font-size: 32px; } }
</style>
"""
