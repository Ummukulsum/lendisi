# ============================================================
# ui/msme_view.py — business (MSME) financing: form + result
#
# Shown when the loan type is "Business (MSME) financing".
#   render_form()   the loan and 8 figures from the latest annual accounts
#   render_result() two checks, each clickable, like the personal result:
#       1. Failure risk (AI)    model/predict_msme.py, SHAP explained
#       2. Repayment cover      DSCR >= 1.25 (rule)
#     plus model-checked paths to approval and the data's limitations.
# ============================================================

import html

import streamlit as st

from ui.theme import CSS_BAD as BAD, CSS_GOOD as GOOD, CSS_INK as INK, CSS_MUTED as MUTED

# Read straight off the statements: income statement on the left, balance sheet on the right
PL_FIELDS = [
    # key, label, help
    ("revenue", "Annual revenue (RM)", "Total sales for the last financial year."),
    ("operating_profit", "Operating profit / EBIT (RM)",
     "Profit from the business's operations, before interest and tax (EBIT). Negative for a loss."),
    ("net_profit", "Net profit after tax (RM)", "The bottom line. Enter a negative number for a loss."),
]
BS_FIELDS = [
    ("total_assets", "Total assets (RM)", "Everything the business owns: cash, stock, receivables, equipment, property."),
    ("current_assets", "Current assets (RM)", "Cash, stock and money owed to you that turn into cash within 12 months."),
    ("inventory", "Of which inventory / stock (RM)", "Part of current assets (used for the quick ratio). "
                                                     "Enter 0 for service businesses."),
    ("total_liabilities", "Total liabilities (RM)", "Everything the business owes: loans, suppliers, other debts."),
    ("current_liabilities", "Current liabilities (RM)", "Debts due within 12 months: suppliers, short-term loans, overdraft."),
]
ACCOUNT_FIELDS = PL_FIELDS + BS_FIELDS
TERMS = [1, 2, 3, 4, 5, 6, 7]


def _prev(key):
    """The previous answer, or None (an empty field: no example values)."""
    for src in ("msme_draft", "msme_form"):        # a loaded sample (ui/samples.py), else the last check
        v = (st.session_state.get(src) or {}).get(key)
        if v is not None:
            return int(v)
    return None


# ── Form ──────────────────────────────────────────────────────
def render_form(go_to, cfg):
    from model.predict_msme import DSCR_MIN, available
    if not available():
        st.warning("The business model files (model/msme_model.json, msme_features.pkl) are missing. "
                   "Run model/train_msme_model.py.")
        return

    st.info("Business financing is assessed differently from personal loans: an AI model reads your "
            "latest annual accounts to estimate the risk of business failure, and a repayment-cover "
            "check makes sure profit can carry the loan.")

    from model.predict_msme import MSME_FLAT_RATE, monthly_instalment
    st.markdown('<div class="ln-h2 ln-form-h">Loan details</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    lo, hi = cfg["amount_range"]
    with c1:
        prev_loan = _prev("loan_amount")
        # Wide widget range, checked below (Streamlit silently ignores out-of-range typing)
        loan = st.number_input("Loan amount requested (RM)", min_value=0, max_value=hi * 100, step=5_000,
                               value=prev_loan, placeholder=f"RM {lo:,} to {hi:,}")
        from ui.theme import amount_in_range
        amount_ok = amount_in_range(loan, lo, hi, "Business financing")
        years = st.selectbox("Loan term", TERMS, index=TERMS.index(_prev("term_years")) if _prev("term_years") in TERMS
                             else None, placeholder="Select…", format_func=lambda y: f"{y} year{'s' if y > 1 else ''}")
        existing = st.number_input("Existing business loan repayments (RM per month)", min_value=0,
                                   max_value=500_000, step=500, value=_prev("existing_monthly"),
                                   placeholder="Enter 0 if none",
                                   help="All current monthly repayments on business loans, hire purchase and financing.")
    with c2:
        if loan and years and amount_ok:
            instal = monthly_instalment(loan, years)
            st.markdown(
                f'<div class="ln-repay ln-form-repay"><div>Estimated monthly repayment</div>'
                f'<strong>RM {instal:,.0f}</strong>'
                f'<p class="ln-caption">Indicative {MSME_FLAT_RATE:g}% p.a. flat over {years * 12} months. '
                f'Yearly operating profit should cover total annual repayments by at least {DSCR_MIN}×.</p></div>',
                unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="ln-repay ln-form-repay"><div>Estimated monthly repayment</div><strong>RM —</strong>'
                f'<p class="ln-caption">Enter the amount and term to see it (indicative {MSME_FLAT_RATE:g}% p.a. '
                'flat).</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="ln-h2 ln-form-h">Your business financials</div>', unsafe_allow_html=True)
    st.caption("Enter figures from your latest annual filing or management accounts. Used solely by our scoring "
               "model to compute financial ratios. Your figures are never stored or shared.")
    values = {}
    left, right = st.columns(2)
    for col, title, fields in ((left, "Income statement (P&L)", PL_FIELDS), (right, "Balance sheet", BS_FIELDS)):
        with col:
            st.markdown(f'<div class="ln-acc-h">{title}</div>', unsafe_allow_html=True)
            for key, label, help_ in fields:
                values[key] = st.number_input(label, value=_prev(key), step=1_000, placeholder="RM",
                                              min_value=None if key in ("net_profit", "operating_profit") else 0,
                                              help=help_, key=f"msme_{key}")
    with left:
        # The P&L has 3 lines and the balance sheet 5: this note fills the space under the P&L,
        # so the two columns end level and the button sits under a balanced block.
        st.markdown(
            '<div class="ln-acc-note"><b>What Lendisi evaluates from this</b>'
            '<ul><li><strong>Business Stability:</strong> Assesses risk using standard financial health ratios.</li>'
            '<li><strong>Affordability Check:</strong> Confirms your profit can comfortably handle the yearly '
            'installments.</li></ul></div>',
            unsafe_allow_html=True)
    st.markdown("""<style>
.ln-acc-h { font-size: 15px; font-weight: 700; color: var(--ln-ink); margin: 6px 0 4px; }
.ln-acc-note { margin-top: 10px; padding: 16px 18px; border-radius: var(--ln-r-card); background: var(--ln-surface);
  border: 1px solid var(--ln-rule); font-size: 14px; line-height: 1.5; color: var(--ln-muted); }
.ln-acc-note b { display: block; color: var(--ln-ink); font-size: 14.5px; margin-bottom: 6px; }
.ln-acc-note ul { margin: 0; padding-left: 18px; }
.ln-acc-note li { margin: 0 0 6px; }
.ln-acc-note li strong { color: var(--ln-ink); font-weight: 700; }
</style>""", unsafe_allow_html=True)

    # Live accounting checks: warnings as you type, so slips are caught before the ratios are worked out
    v = values
    warn = []
    if v["current_assets"] is not None and v["total_assets"] is not None and v["current_assets"] > v["total_assets"]:
        warn.append(("error", "Current assets are more than total assets. Current assets are part of total assets."))
    if v["inventory"] is not None and v["current_assets"] is not None and v["inventory"] > v["current_assets"]:
        warn.append(("error", "Inventory is more than current assets. Inventory is part of current assets."))
    if (v["current_liabilities"] is not None and v["total_liabilities"] is not None
            and v["current_liabilities"] > v["total_liabilities"]):
        warn.append(("error", "Current liabilities are more than total liabilities. "
                              "Current liabilities are part of total liabilities."))
    if v["net_profit"] is not None and v["operating_profit"] is not None and v["net_profit"] > v["operating_profit"]:
        warn.append(("info", "Net profit is higher than operating profit. That is unusual unless the business had "
                             "significant non-operating income (e.g. an asset sale); please double-check."))
    for kind, msg in warn:
        (st.warning if kind == "error" else st.info)(msg)

    st.markdown('<div class="ln-form-gap"></div>', unsafe_allow_html=True)
    submitted = st.button("Check my business application", type="primary", key="msme_submit")
    if not submitted:
        return
    labels = {k: l.replace(" (RM)", "") for k, l, _ in ACCOUNT_FIELDS}
    labels.update(loan_amount="Loan amount", term_years="Loan term", existing_monthly="Existing business loan repayments")
    entered = {**values, "loan_amount": loan, "term_years": years, "existing_monthly": existing}
    missing = [labels[k] for k, x in entered.items() if x is None]
    if missing:
        st.error("Please fill in: " + ", ".join(missing) + ".")
        return
    if not amount_ok:
        st.error(f"The loan amount must be from RM {lo:,} to RM {hi:,}. Please change it to continue.")
        return
    from model.predict_msme import assess, validate
    form = entered
    errors = validate(form)
    if errors:
        for e in errors:
            st.error(e)
        return
    with st.spinner("Assessing the business…"):
        res = assess(form)
    from fairness.fairness_evaluator import log_msme_fairness
    log_msme_fairness(form, res)                       # anonymous audit-log row for the analyst dashboard
    _store(form, res)
    go_to("msme_result")


def _store(form, res):
    """Keep the result, and fill the shared keys the advisor and step bar use."""
    from agents.decision_context import build_msme_decision
    ss = st.session_state
    ss.msme_form, ss.msme_result, ss.app_kind = form, res, "msme"
    ss.msme_draft = None                                  # the submitted figures take over from a sample
    ss.car_result = None
    ss.prediction = 0 if res["approved"] else 1
    ss.approved = res["approved"]
    ss.approval_prob = 1 - res["p_bankrupt"]
    # Advisor convention: positive = helped the application (lowered the risk)
    ss.shap_values = [(r["label"], -r["points"]) for r in res["shap"]]
    ss.counterfactuals = res["options"]
    ss.decision = build_msme_decision(form, res)
    ss.chat_history = []
    ss.form_data = {"loan_type": "msme", "loan_amount": form["loan_amount"], "loan_term_years": form["term_years"]}


# ── Result ────────────────────────────────────────────────────
def render_result(go_to):
    from ui.steps import step_nav
    from ui.theme import page_head
    res, form = st.session_state.get("msme_result"), st.session_state.get("msme_form")
    if not res:
        go_to("form")
        return

    from model import outcomes
    from ui.outcome import CSS as OUTCOME_CSS, legend_html
    with page_head():
        step_nav("result", go_to)
        _hero(res)
        _checks(res, form)
        st.markdown(OUTCOME_CSS + legend_html(outcomes.business(res["approved"])), unsafe_allow_html=True)
        from ui.outcome import data_note_html
        st.markdown(data_note_html("msme"), unsafe_allow_html=True)

    st.divider()
    left, right = st.columns([5, 7], gap="large")
    with left:
        _ratios_table(res)
    with right:
        _waterfall(res)

    st.divider()
    _paths(res)
    st.divider()
    st.markdown('<div class="ln-h2">Bank offers</div>', unsafe_allow_html=True)
    st.caption("Lendisi's bank rate table does not list business financing products yet. "
               "Ask the advisor about financing terms, or compare SME products directly with banks.")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Ask the advisor", type="primary", width="stretch", key="msme_chat"):
            go_to("chat")
    with c2:
        if st.button("Edit my business figures", width="stretch", key="msme_edit"):
            go_to("form")
    _limitations(res)


def _hero(res):
    from model import outcomes
    from ui.outcome import CSS as OUTCOME_CSS, verdict_html
    risk, limit = res["risk_pct"], res["limit_pct"]
    outcome = outcomes.business(res["approved"])
    if res["approved"]:
        head = outcomes.HEADLINE[outcome]
        sub = "Both checks pass: low risk of business failure, and profit covers the repayments."
    elif not res["health_ok"] and not res["dscr_ok"]:
        head = "High failure risk, and profit does not cover the repayments."
        sub = "Both checks fail. The paths below show what would change each one."
    elif not res["health_ok"]:
        head = f"The model sees a {risk:.1f}% risk of business failure. The limit is {_lim(limit)}%."
        sub = "Profit covers the repayments, but the accounts look too fragile for this loan."
    else:
        head = (f"Profit would cover repayments only {res['dscr']:.2f}×. "
                f"Banks usually need {res['dscr_min']}×.")
        sub = "The business itself looks healthy; the loan is too large for its profit."
    colour = GOOD if res["health_ok"] else BAD
    st.markdown(
        f'{OUTCOME_CSS}<div class="ln-hero"><div><h1 class="ln-headline">{html.escape(head)}</h1>'
        f'<p class="ln-sub">{html.escape(sub)}</p></div>'
        f'{verdict_html(outcome, f"{risk:.1f}%", "risk of business failure within 3 years")}</div>',
        unsafe_allow_html=True)


def _checks(res, form):
    from model.predict_msme import MSME_FLAT_RATE

    def label(ok, title, value, rule):
        return f"{':green[✓]' if ok else ':red[✗]'} {title} **{value}**, {rule}"
    with st.container(key="ln_checks", horizontal=True, gap="small"):
        with st.popover(label(res["health_ok"], "Failure risk", f"{res['risk_pct']:.1f}%",
                              f"limit {_lim(res['limit_pct'])}%"), key="msme_chk_health"):
            m = res["metrics"]
            st.markdown(
                "**What it is.** An AI model's estimate of the chance the business fails within 3 years, "
                "from 12 ratios of your annual accounts (profitability, debt and liquidity). It was trained "
                "on 10,416 records of Polish companies, 2000–2013 (UCI Polish Companies Bankruptcy data).\n\n"
                f"**Your result.** {res['risk_pct']:.1f}% against a limit of {_lim(res['limit_pct'])}%, so this check "
                f"{'passes' if res['health_ok'] else 'does not pass'}. The average company in the data has "
                f"about {res['shap_base']:.1f}%.\n\n"
                + ("**Why this limit.** It was chosen on held-out data as the line that catches about half of "
                   "companies that later failed, while keeping the number of healthy companies flagged in check.\n\n"
                   if res.get("model_version") == "v2" else
                   "**Why this limit.** It was chosen on held-out data to balance catching companies that later "
                   "failed against flagging healthy ones.\n\n")
                + (f"**How reliable.** AUC {m['cv_auc_mean']:.2f} in cross-validation and {m['val_roc_auc']:.2f} "
                   f"on validation companies (0.5 = guessing, 1 = perfect). "
                   if res.get("model_version") == "v2" else
                   f"**How reliable.** AUC {m['roc_auc']:.2f} on unseen companies (0.5 = guessing, 1 = perfect). ")
                + "Your loan amount is not an input, so asking for more money cannot change this check.")
        with st.popover(label(res["dscr_ok"], "Repayment cover", f"{res['dscr']:.2f}×",
                              f"needs {res['dscr_min']}×"), key="msme_chk_dscr"):
            annual = 12 * (res["instalment"] + form["existing_monthly"])
            st.markdown(
                "**What it is.** The debt service coverage ratio (DSCR): yearly operating profit divided by "
                "yearly loan repayments.\n\n"
                f"**Your numbers.** This loan RM {res['instalment']:,.0f} a month + existing RM "
                f"{form['existing_monthly']:,.0f} = RM {annual:,.0f} a year. Operating profit RM "
                f"{form['operating_profit']:,.0f} ÷ RM {annual:,.0f} = **{res['dscr']:.2f}×**.\n\n"
                f"**The limit.** {res['dscr_min']}× is a common bank benchmark (a prototype assumption; each "
                f"bank sets its own). The repayment estimate uses an indicative {MSME_FLAT_RATE:g}% a year flat "
                "rate, so a real bank's figure may differ.")
    st.caption("Click a check to see how it was worked out.")


def _ratios_table(res):
    from model.predict_msme import SHORT_LABELS, fmt_ratio
    st.markdown('<div class="ln-h2">Your ratios</div>', unsafe_allow_html=True)
    rows = "".join(f'<tr><td>{html.escape(SHORT_LABELS[k])}</td><td class="num">{fmt_ratio(k, v)}</td></tr>'
                   for k, v in res["ratios"].items())
    st.markdown(f'<div class="ln-table-wrap"><table class="ln-table"><tr><th>Ratio</th><th class="num">Value</th></tr>'
                f'{rows}</table></div>', unsafe_allow_html=True)
    st.caption("Computed from the figures you entered. The model uses ratios only, so currency does not matter.")


def _waterfall(res, top=6):
    st.markdown('<div class="ln-h2 ln-h2-row"><span>What drives your failure risk</span>'
                '<small>SHAP, in percentage points</small></div>', unsafe_allow_html=True)
    if res["health_ok"] and not res["dscr_ok"]:
        st.markdown(f'<div class="ln-wf-note">This chart explains the <b>failure risk</b>, which passes '
                    f'({res["risk_pct"]:.1f}%, limit {_lim(res["limit_pct"])}%). The decline comes from '
                    f'repayment cover ({res["dscr"]:.2f}×, needs {res["dscr_min"]}×), a separate check.</div>',
                    unsafe_allow_html=True)
    factors = res["shap"][:top]
    other = sum(r["points"] for r in res["shap"][top:])
    base = res["shap_base"]
    span = max(res["limit_pct"] * 2, res["risk_pct"] * 1.15, base * 1.6)
    pct = lambda v: max(0.0, min(100.0, v / span * 100))
    line = pct(res["limit_pct"])

    def row(label, left, width, value, colour, total=False):
        cls = "ln-wf-row total" if total else "ln-wf-row"
        return (f'<div class="{cls}"><span>{html.escape(label)}</span>'
                f'<div class="ln-wf-track line" style="--ln-line:{line}%"><div class="ln-wf-bar" '
                f'style="left:{left}%;width:{max(width, 0.4)}%;background:{colour}"></div></div>'
                f'<span class="ln-wf-val" style="color:{colour}">{value}</span></div>')

    rows = [row("Average company", 0, pct(base), f"{base:.1f}%", "#A5D6A7")]
    run = base
    other_label = "Other factors" if res.get("model_version") == "v2" else "Other ratios"
    for r in factors + ([{"label": other_label, "value": "", "points": other}] if abs(other) > 0.005 else []):
        v = r["points"]
        a, b = pct(run), pct(run + v)
        colour = BAD if v > 0.005 else GOOD if v < -0.005 else MUTED
        lab = f'{r["label"]} ({r["value"]})' if r.get("value") else r["label"]
        rows.append(row(lab, min(a, b), abs(b - a), f'{"+" if v >= 0 else "−"}{abs(v):.1f}', colour))
        run += v
    rows.append(row("Your failure risk", 0, pct(res["risk_pct"]), f'{res["risk_pct"]:.1f}%',
                    GOOD if res["health_ok"] else BAD, total=True))
    st.markdown("".join(rows) + f'<p class="ln-caption">Every company starts from the average risk, '
                f'{base:.1f}%. Red factors raise it, green lower it. The dashed line is the limit, '
                f'{_lim(res["limit_pct"])}%.</p>', unsafe_allow_html=True)
    from ui.shap_plain import summary_html
    st.markdown(summary_html("msme", base, res["risk_pct"],
                             [(r["label"], -r["points"], r.get("value")) for r in res["shap"]]),
                unsafe_allow_html=True)
    if any(r.get("group") for r in res["shap"]):
        _group_breakdown(res)


def _group_breakdown(res):
    """v2: the ratios inside each grouped reason. Group bars are the sum of their ratios."""
    with st.expander("The ratios inside each group"):
        st.caption("Closely related ratios are shown together so the same idea is not counted as several "
                   "reasons. Each group's bar is the sum of its ratios, in percentage points of failure risk.")
        for g in res["shap"]:
            if not g.get("group"):
                continue
            sign = "raised" if g["points"] > 0.005 else "lowered" if g["points"] < -0.005 else "barely changed"
            st.markdown(f"**{g['label']}** {sign} the risk ({'+' if g['points'] >= 0 else '−'}{abs(g['points']):.1f})")
            st.markdown("\n".join(f"- {html.escape(m['long'])}: {m['value']}, "
                                   f"{'+' if m['points'] >= 0 else '−'}{abs(m['points']):.1f}" for m in g["members"]))
            if g.get("mixed"):
                up = [m["label"] for m in g["members"] if m["points"] > 0.05]
                down = [m["label"] for m in g["members"] if m["points"] < -0.05]
                st.caption(f"Mixed: {', '.join(up).lower()} raised the risk while {', '.join(down).lower()} lowered it.")
        inv = next((r for r in res["shap_ratios"] if r["feature"] == "INV_DAYS"), None)
        if inv:
            st.caption("Inventory days works both ways: in the training data, companies with no inventory and "
                       "companies whose stock sat unsold for a long time (around three months or more) failed "
                       "more often than those turning stock over in about two to eight weeks.")


def _paths(res):
    st.markdown('<div class="ln-h2">Paths to approval</div>', unsafe_allow_html=True)
    if res["approved"]:
        st.success("Both checks pass. No changes are needed for this loan.")
        return
    if not res["options"]:
        st.info("No single realistic change clears the failing check. The advisor can talk you through "
                "longer-term steps.")
        return
    st.caption("Each option changes one thing. Failure-risk options were re-scored with the model before "
               "being shown; repayment-cover options are exact arithmetic.")
    cols = st.columns(min(3, len(res["options"])))
    for i, o in enumerate(res["options"]):
        ch = o["changes"][0]
        with cols[i % len(cols)]:
            with st.container(border=True):
                st.markdown(f"**{o['badge']}**")
                f0, t0 = int(float(ch["from"])), int(float(ch["to"]))
                if "(RM)" in ch["label"]:
                    st.markdown(f"{ch['label'].replace(' (RM)', '')}: RM {f0:,} → **RM {t0:,}**")
                else:
                    st.markdown(f"{ch['label']}: {f0} → **{t0}**")
                st.caption(o["note"])


def _limitations(res):
    m = res["metrics"]
    st.markdown('<div class="disclaimer">Research prototype. The business model learned from Polish companies '
                '(2000\u20132013), not from Malaysian SMEs, so its results may not transfer. A bank makes its '
                'own decision.</div>', unsafe_allow_html=True)
    with st.expander("About this business model and its limits"):
        st.markdown(
            f"""
**Data.** Polish Companies Bankruptcy dataset (UCI ML Repository, CC BY 4.0): 10,416 records of Polish
companies, 2000–2013, labelled by whether the company went bankrupt within 3 years. No public Malaysian SME credit dataset
with outcomes was available.

{_reliability_text(res, m)}

{_fairness_text(res, m)}

**Limits.** Polish accounting standards and economic conditions differ from Malaysia (MFRS / MPERS);
the data covers registered companies that file accounts, not necessarily micro-businesses; it predicts
business failure, not loan default. Treat the result as a financial-health indicator, not a bank decision.
""")


def _reliability_text(res, m) -> str:
    if res.get("model_version") == "v2":
        return (f"**How well it works.** AUC {m['cv_auc_mean']:.2f} in repeated cross-validation and "
                f"{m['val_roc_auc']:.2f} on validation companies. At this limit it caught about "
                f"{m['val_recall']:.0%} of validation companies that later failed, and about {m['recall']:.0%} "
                "in a later held-out check. Failure is rare (about 5%), so most companies it flags do not fail.")
    return (f"**How well it works.** AUC {m['roc_auc']:.2f} on unseen companies (cross-validated "
            f"{m['cv_auc_mean']:.2f}).\nIt flags about {m['recall']:.0%} of companies that later failed.")


def _fairness_text(res, m) -> str:
    if res.get("model_version") == "v2":
        return ("**Fairness (smaller vs larger companies).** Fairness was evaluated, with unresolved uncertainty. "
                f"Smaller and larger companies are flagged at similar rates (DIR {m['DIR_small_large_val']:.2f} "
                f"on validation, {m['DIR_small_large']:.2f} on test; the pass mark is 0.80). The error-rate check "
                f"(Equalised Odds) gave inconsistent results, {m['EOD_small_large_val']:.2f} on validation and "
                f"{m['EOD_small_large']:.2f} on test against a 0.10 limit, and there were too few failed "
                "companies in each size group to show that the model meets that limit. No separate limits by "
                "company size are used. Company size is not a model input. Read the result as an indicator only.")
    return (f"**Fairness (smaller vs larger companies).** Approval rates are similar (DIR {m['DIR_small_large']:.2f},\n"
            f"passes ≥ 0.80), but error rates differ more than the 0.10 limit (Equalised Odds {m['EOD_small_large']:.2f}): "
            "smaller firms\nare flagged more often, both those that later failed and those that did not. Company size "
            "is not a model input.\nUntil separate limits for smaller and larger firms are added, read the result as an "
            "indicator only.")


def _lim(v) -> str:
    """The risk limit with as many decimals as it has: 7.5, 7.75."""
    return f"{v:.2f}".rstrip("0").rstrip(".")
