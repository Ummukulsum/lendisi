# ============================================================
# ui/shap_plain.py — the SHAP chart in plain words
#
# A short "In plain words" box under each SHAP chart, for applicants
# who don't read waterfall charts. Built only from the chart's own
# numbers (no AI), so it can never disagree with the chart:
#   - where the applicant ends up against the average applicant,
#   - the three factors that helped most and the three that held them back
#     most, each with a size word instead of a number,
#   - a reminder that age, education, employment type and dependants
#     are not things to change (as the advisor guardrails require).
# ============================================================

import html

# What each chart label means, as the subject of a plain sentence
SUBJECT = {
    # personal financing and credit cards (explainability/shap_explainer.py)
    "Late payments (CCRIS/CTOS)": "Your repayment history on your CCRIS/CTOS report",
    "Repayment period": "The length of the loan you chose",
    "Age (years)": "Your age",
    "Age": "Your age",
    "Years employed": "How long you have been in your current job",
    "Years in current job": "How long you have been in your current job",
    "Employment duration": "How long you have been in your current job",
    "Number of dependants": "The number of people who depend on you",
    "Dependants": "The number of people who depend on you",
    "Loan-to-income ratio": "The size of the loan compared with your income",
    "Loan vs monthly income": "The size of the loan compared with your income",
    "Loan amount ÷ monthly income": "The size of the loan compared with your income",
    "Credit limit ÷ monthly income": "The credit limit compared with your income",
    "Education level": "Your education level",
    "Education": "Your education level",
    "Employment type": "Your type of employment",
    "Debt-to-income ratio": "Your existing debts compared with your income",
    "Instalment-to-income ratio": "Your repayments compared with your income",
    "Repayments vs income (DSR)": "Your repayments compared with your income",
    "Repayment speed (instalment ÷ loan)": "How quickly the loan is paid back",
    "Repayment speed (fixed for car loans)": "The typical repayment speed for car loans (the same for everyone)",
    "Miscellaneous (not asked)": "Details Lendisi doesn't ask for (set to typical values)",
    "Product: credit card (no fixed term)": "The product being a credit card",
    "Card commitment (5% of limit) vs income": "The card's monthly commitment compared with your income",
    # business (model/predict_msme.SHORT_LABELS); {v} is the business's own figure
    "Return on assets": "Your return on assets of {v} (profit made on what the business owns)",
    "Debt ratio": "Your debt ratio of {v} (how much of the business is funded by debt)",
    "Working capital ÷ assets": "Your working capital of {v} of assets (what is left after short-term debts)",
    "Current ratio": "Your current ratio of {v} (short-term assets against short-term debts)",
    "Asset turnover": "Your asset turnover of {v} (sales made for each ringgit of assets)",
    "Operating profit ÷ assets": "Your operating profit of {v} of assets",
    "Net margin": "Your net profit margin of {v}",
    "Operating margin": "Your operating margin of {v}",
    "Quick ratio": "Your quick ratio of {v} (cash and money owed to you, against short-term debts)",
    "Current assets ÷ liabilities": "Your current assets of {v} of all liabilities",
    "Short-term debt ÷ assets": "Your short-term debt of {v} of assets",
    "Inventory days": "Your inventory days of {v} (how long stock sits before it sells)",
    # business v2 grouped reasons (model/predict_msme.GROUP_LABELS)
    "Profitability": "Your profitability (profit against revenue and against what the business owns)",
    "Liquidity": "Your liquidity (cash and short-term assets against short-term debts)",
    "Borrowing level": "Your borrowing level (how much of the business is funded by debt)",
}

# Facts the model uses but an applicant should never be told to change
NOT_TO_CHANGE = {"Age (years)", "Age", "Education level", "Education", "Employment type",
                 "Number of dependants", "Dependants"}
# Not about the applicant: leftovers, and inputs fixed at typical values for everyone
SKIP = {"Other factors", "Other ratios", "Miscellaneous (not asked)", "Repayment speed (fixed for car loans)"}

CSS = """<style>
.ln-plain { margin: 18px 0 6px; padding: 16px 18px; border-radius: var(--ln-r-card); background: var(--ln-surface);
  border: 1px solid var(--ln-rule); font-size: 14.5px; line-height: 1.55; color: var(--ln-ink); }
.ln-plain b.ln-plain-h { display: block; font-size: 15px; margin-bottom: 6px; }
.ln-plain p { margin: 0 0 8px; }
.ln-plain .ln-plain-k { font-weight: 700; margin: 10px 0 2px; }
.ln-plain ul { margin: 0 0 4px; padding-left: 20px; }
.ln-plain li { margin: 0 0 3px; }
.ln-plain .ln-plain-note { color: var(--ln-muted); font-size: 13.5px; margin: 10px 0 0; }
</style>"""

# kind -> (what the score is, size cut-offs (big, medium), sentence verbs (helped, hurt))
KINDS = {
    "approval": ("chance of approval", (10, 4), ("raised your chance", "lowered your chance")),
    # v2: the approval model's estimate is a ranking aid from past lender decisions, not a chance
    "approval_v2": ("approval estimate", (10, 4), ("raised the estimate", "lowered the estimate")),
    "car":      ("repayment risk",     (2.0, 0.7), ("lowered your risk", "raised your risk")),
    "msme":     ("failure risk",       (1.0, 0.3), ("lowered the risk", "raised the risk")),
}


def _size(v, cuts):
    big, mid = cuts
    return "a lot" if v >= big else "noticeably" if v >= mid else "slightly"


def _subject(label, value=None):
    text = SUBJECT.get(label)
    if text is None:
        text = f"Your {label[0].lower() + label[1:]}" if label else "Another factor"
        if value:
            text += f" ({value})"
        return text
    if not value:          # no figure to show: drop the " of {v}" part
        text = text.replace(" of {v}", "").replace("{v}", "")
    return text.replace("{v}", value or "")


def summary_html(kind, base, final, factors, top=3):
    """factors: [(label, effect, value)], effect > 0 = helped the applicant
    (approval points gained, or risk points removed). base/final in the chart's units."""
    what, cuts, (up, down) = KINDS[kind]
    rows = [(l, e, v) for l, e, v in factors if l not in SKIP]
    helped = sorted([r for r in rows if r[1] > cuts[1] / 4], key=lambda r: -r[1])[:top]
    hurt = sorted([r for r in rows if r[1] < -cuts[1] / 4], key=lambda r: r[1])[:top]

    if kind == "approval_v2":
        diff = round(final) - round(base)
        lead = (f"The model starts everyone at the average approval estimate, {base:.0f} out of 100. "
                f"Your answers moved it to <b>{final:.0f}</b>, "
                + (f"{abs(diff)} point{'s' if abs(diff) != 1 else ''} {'above' if diff > 0 else 'below'} average."
                   if diff else "about the same as average.")
                + " The estimate comes from past lender decisions; it is not your chance of approval.")
    elif kind == "approval":
        diff = final - base
        lead = (f"The model starts everyone at the average applicant's chance of approval, "
                f"{base:.0f} out of 100. Your answers moved it to <b>{final:.0f}</b>, "
                + (f"{abs(diff):.0f} points {'above' if diff > 0 else 'below'} average." if round(diff)
                   else "about the same as average."))
    else:
        who = "company" if kind == "msme" else "applicant"
        diff = final - base
        lead = (f"The model starts every {who} at the average {what}, {base:.1f}%. "
                f"Yours is <b>{final:.1f}%</b>, "
                + (f"{'lower' if diff < 0 else 'higher'} than average, "
                   f"which is {'good' if diff < 0 else 'a concern'}." if abs(diff) >= 0.05
                   else "about the same as average."))

    def items(rs, verb):
        return "".join(f"<li>{html.escape(_subject(l, v))} {verb} {_size(abs(e), cuts)}.</li>" for l, e, v in rs)

    parts = [CSS, '<div class="ln-plain"><b class="ln-plain-h">For Your Understanding</b>', f"<p>{lead}</p>"]
    if helped:
        parts.append(f'<div class="ln-plain-k">What helped most</div><ul>{items(helped, up)}</ul>')
    if hurt:
        parts.append(f'<div class="ln-plain-k">What held you back most</div><ul>{items(hurt, down)}</ul>')
    if not helped and not hurt:
        parts.append("<p>No single factor stood out: your answers are close to the average applicant's.</p>")
    fixed = [l for l, _, _ in hurt if l in NOT_TO_CHANGE]
    if fixed:
        parts.append('<p class="ln-plain-note">Some of these, such as '
                     f'{html.escape(_subject(fixed[0]).lower())}, are part of how the model scores everyone. '
                     'They are not things to change; the Recourse options focus on what is within your control.</p>')
    parts.append('<p class="ln-plain-note">The chart shows the same thing in numbers: green bars helped, '
                 'red bars held you back, and longer bars mattered more.</p></div>')
    return "".join(parts)
