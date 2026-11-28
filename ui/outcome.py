# ============================================================
# ui/outcome.py — the outcome pill and the legend on every result screen
#
# The words come from model/outcomes.py, so the result pages, the AI
# advisor and the logs all say the same thing.
# ============================================================

import html

from model.outcomes import LABEL, MEANING, ORDER

TONE = {"eligible": "good", "improve": "warn", "not_eligible": "bad", "cannot": "muted"}

CSS = """
<style>
.ln-outcome { display: inline-flex; align-items: center; gap: 8px; padding: 6px 14px 6px 11px; border-radius: 999px;
  font-size: 14px; font-weight: 700; margin: 0 0 14px; border: 1px solid currentColor; background: var(--ln-surface); }
.ln-outcome i, .ln-legend i { width: 9px; height: 9px; border-radius: 50%; background: currentColor; flex: none; }
.ln-outcome.good, .ln-legend .good { color: var(--ln-good); }
.ln-outcome.warn, .ln-legend .warn { color: var(--ln-warn); }
.ln-outcome.bad, .ln-legend .bad { color: var(--ln-bad); }
.ln-outcome.muted, .ln-legend .muted { color: var(--ln-muted); }
.ln-legend { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 18px 0 6px; }
.ln-legend > div { padding: 10px 12px; border-radius: 10px; border: 1px solid var(--ln-rule); background: transparent;
  opacity: .62; transition: opacity var(--ln-t) ease; }
.ln-legend > div.on { opacity: 1; background: var(--ln-surface); border-color: currentColor; }
.ln-legend b { display: flex; align-items: center; gap: 7px; font-size: 13px; font-weight: 700; }
.ln-legend span { display: block; font-size: 12px; line-height: 1.4; color: var(--ln-muted); margin-top: 4px; }
.ln-legend-h { font-size: 11.5px; font-weight: 700; letter-spacing: .12em; text-transform: uppercase;
  color: var(--ln-muted); margin: 18px 0 0; }
@media (max-width: 900px) { .ln-legend { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.ln-outcome-big { font-family: var(--ln-sans); font-size: 52px; font-weight: 700; letter-spacing: -0.04em;
  line-height: 0.95; text-align: right; }
.ln-outcome-big.good { color: var(--ln-good); } .ln-outcome-big.warn { color: var(--ln-warn); }
.ln-outcome-big.bad { color: var(--ln-bad); } .ln-outcome-big.muted { color: var(--ln-muted); }
.ln-outcome-fig { display: block; margin-top: 12px; font-size: 14px; font-weight: 400; letter-spacing: 0;
  color: var(--ln-muted); }
.ln-outcome-fig b { font-size: 20px; font-weight: 700; color: var(--ln-ink); margin-right: 2px; }
@media (max-width: 640px) { .ln-outcome-big { font-size: 38px; text-align: left; } }
</style>
"""


def verdict_html(outcome: str, figure: str, caption: str) -> str:
    """The result's right-hand block: the outcome in large type, the key figure under it, smaller."""
    return (f'<div class="ln-outcome-big {TONE[outcome]}">{html.escape(LABEL[outcome])}'
            f'<span class="ln-outcome-fig"><b>{html.escape(figure)}</b> {html.escape(caption)}</span></div>')


def pill_html(outcome: str) -> str:
    """The outcome, as a coloured pill above the headline."""
    return f'<span class="ln-outcome {TONE[outcome]}"><i></i>{html.escape(LABEL[outcome])}</span>'


def legend_html(outcome: str) -> str:
    """All four possible outcomes, the applicant's own highlighted. The same on every loan type."""
    cells = "".join(
        f'<div class="{TONE[o]}{" on" if o == outcome else ""}"><b><i></i>{html.escape(LABEL[o])}</b>'
        f'<span>{html.escape(MEANING[o])}</span></div>' for o in ORDER)
    return (f'<div class="ln-legend-h">Possible outcomes, the same for every loan type</div>'
            f'<div class="ln-legend" role="list" aria-label="Possible outcomes">{cells}</div>')
