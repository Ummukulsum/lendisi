# ============================================================
# ui/car_view.py — car financing (hire purchase): form + result
#
# Shown when the loan type is "Car financing (hire purchase)".
#   render_form()   live form: legal limits are built into the fields
#                   (tenure options, EIR maximum) and a deposit under 10%
#                   is flagged next to the field and blocks the check
#   render_result() outcome band, rules, repayment risk (SHAP), paths,
#                   why a bank may differ, and what to do if it says no
#
# Logic lives in model/car_policy.py (rules) and model/predict_car.py
# (model layer, outcome, paths).
# ============================================================

import html
import math

import streamlit as st

from ui.theme import CSS_BAD as BAD, CSS_GOOD as GOOD, CSS_MUTED as MUTED, CSS_WARN as WARN

EMPLOYMENT = ["Working", "Businessman", "Commercial associate", "State servant", "Pensioner", "Unemployed"]
EDUCATION = ["Secondary / secondary special", "Higher education", "Incomplete higher",
             "Lower secondary", "Academic degree"]
DEFAULTS = dict(car_price=95_000, is_new=True, car_age=0, deposit=9_500, term_years=7, eir_pct=3.5,
                net_income=6_000, commitments=800, savings=0, age=30, employment_type="Working",
                years_employed=4, dependants=1, education="Secondary / secondary special",
                late_payments="none", enquiries=1, gender="M")
COLOUR = {"likely": GOOD, "borderline": WARN, "unlikely": BAD, "not_possible": BAD}


def _prev(key):
    """Previous answer: the draft being edited, else the last submitted form, else
    None (an empty field: the form shows no example values)."""
    for src in ("car_draft", "car_form"):
        d = st.session_state.get(src) or {}
        if d.get(key) is not None:
            return d[key]
    return True if key == "is_new" else None


def _num(v, cast=int, hi=None):
    """A previous answer for a number field (None stays None)."""
    if v is None:
        return None
    v = cast(v)
    return min(v, hi) if hi is not None else v


def _idx(options, v):
    return options.index(v) if v in options else None


# ── Form ──────────────────────────────────────────────────────
def render_form(go_to, cfg):
    from model.car_policy import eir_cap, loan_figures, max_tenure, policy
    from model.predict import CREDIT_HISTORY_OPTIONS

    st.info("**An early, indicative check before you go to a bank.** Nothing here is stored with your "
            "identity, and this tool does not pull your credit record, so it does not affect your credit "
            "score. The bank still makes the real decision.")
    d = {}
    pick = "Select…"
    opts = list(CREDIT_HISTORY_OPTIONS)

    # ── About you: money in and out, work and household ───────
    st.markdown('<div class="ln-h2 ln-form-h">About you</div>', unsafe_allow_html=True)
    # Paired rows, so related answers sit side by side and both columns end level
    r1a, r1b = st.columns(2)
    with r1a:
        d["net_income"] = st.number_input("Net monthly income (RM)", min_value=0, max_value=500_000, step=100,
                                          value=_num(_prev("net_income")), placeholder="e.g. 6,000",
                                          help="After tax and EPF deductions (the basis BNM asks banks to use).")
    with r1b:
        d["age"] = st.number_input("Age (years)", min_value=18, max_value=80, step=1,
                                   value=_num(_prev("age")), placeholder="e.g. 30")
    r2a, r2b = st.columns(2)
    with r2a:
        d["commitments"] = st.number_input("Existing monthly commitments (RM)", min_value=0, max_value=200_000,
                                           step=50, value=_num(_prev("commitments")), placeholder="Enter 0 if none",
                                           help="All current monthly repayments: loans, other hire purchase, "
                                                "credit card minimum payments, PTPTN.")
    with r2b:
        d["dependants"] = st.number_input("Number of dependants", min_value=0, max_value=20, step=1,
                                          value=_num(_prev("dependants")), placeholder="Enter 0 if none")
    r3a, r3b = st.columns(2)
    with r3a:
        d["employment_type"] = st.selectbox("Employment type", EMPLOYMENT, placeholder=pick,
                                            index=_idx(EMPLOYMENT, _prev("employment_type")),
                                            format_func=lambda x: "Self-employed" if x == "Businessman" else x)
    with r3b:
        d["years_employed"] = st.number_input("Years in current job", min_value=0, max_value=50, step=1,
                                              value=_num(_prev("years_employed")), placeholder="e.g. 4")
    if d["employment_type"] in ("Businessman", "Commercial associate"):
        st.caption("Income that varies (self-employed, commission, gig work): enter your average monthly "
                   "income over the last 12 months after tax and EPF, e.g. from your Form B or bank "
                   "statements. Banks often count only part of variable income, so check the "
                   "'if your income is 20% lower' line on the result.")
    r4a, r4b = st.columns(2)
    with r4a:
        d["late_payments"] = st.selectbox("Late payments on your CCRIS/CTOS report (last 12 months)", opts,
                                          index=_idx(opts, _prev("late_payments")), placeholder=pick,
                                          format_func=lambda k: CREDIT_HISTORY_OPTIONS[k][0])
    with r4b:
        d["enquiries"] = st.number_input("Credit enquiries on your report (last 12 months)", min_value=0,
                                         max_value=50, step=1, value=_num(_prev("enquiries")),
                                         placeholder="Enter 0 if none",
                                         help="How many times lenders checked your report because you applied "
                                              "for credit.")
    st.caption("Read your own CCRIS report (free through BNM's eCCRIS) or CTOS report first, so these two "
               "answers are accurate. Checking your own report does not count as an enquiry.")
    r5a, r5b = st.columns(2)
    with r5a:
        d["education"] = st.selectbox("Highest education level", EDUCATION, placeholder=pick,
                                      index=_idx(EDUCATION, _prev("education")))
    with r5b:
        d["gender"] = st.selectbox("Gender", ["M", "F"], index=_idx(["M", "F"], _prev("gender")), placeholder=pick,
                                   format_func=lambda x: "Male" if x == "M" else "Female",
                                   help="Collected for AI fairness monitoring only. Not a model input, never "
                                        "a reason or a suggestion (AICB AI Governance Framework, Fairness).")

    # ── The car and the loan ──────────────────────────────────
    st.markdown('<div class="ln-h2 ln-form-h">The car and the loan</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    dmin = policy("deposit_min_pct")
    ok, need, eir_ok = True, None, True
    with c1:
        # Wide widget range, checked below (Streamlit silently ignores out-of-range typing)
        d["car_price"] = st.number_input("Car price (RM)", min_value=0, max_value=100_000_000, step=1_000,
                                         value=_num(_prev("car_price")), placeholder="e.g. 95,000")
        from ui.theme import amount_in_range
        price_ok = amount_in_range(d["car_price"], 10_000, 1_000_000, "A car price")
        d["is_new"] = st.radio("New or used?", [True, False], index=0 if _prev("is_new") else 1,
                               format_func=lambda v: "New" if v else "Used", horizontal=True)
        d["car_age"] = 0
        if not d["is_new"]:
            d["car_age"] = st.number_input("Car age (years)", min_value=0, max_value=30, step=1,
                                           value=_num(_prev("car_age")), placeholder="e.g. 3")
        d["deposit"] = st.number_input("Deposit / down payment (RM)", min_value=0,
                                       max_value=int(d["car_price"] or 1_000_000), step=500,
                                       value=_num(_prev("deposit"), hi=d["car_price"]), placeholder="e.g. 9,500",
                                       help=f"By law (Hire-Purchase Act 1967, s.31) at least {dmin}% of the "
                                            f"cash price, so at most {100 - dmin}% can be financed.")
        if d["car_price"] and d["deposit"] is not None:
            need = math.ceil(d["car_price"] * dmin / 100)
            dep_pct = 100 * d["deposit"] / d["car_price"]
            ok = dep_pct >= dmin - 1e-9
            st.markdown(f'<p class="ln-field-msg" style="color:{GOOD if ok else BAD}">'
                        f'{"✓" if ok else "✗"} {dep_pct:.1f}% of the price. '
                        f'{"" if ok else f"The legal minimum is {dmin}% (RM {need:,})."}</p>',
                        unsafe_allow_html=True)
    with c2:
        tmax = max_tenure(d["is_new"])
        years = list(range(1, tmax + 1))
        prev_years = _prev("term_years")
        d["term_years"] = st.selectbox("Loan tenure", years, placeholder=pick,
                                       index=_idx(years, min(int(prev_years), tmax) if prev_years else None),
                                       format_func=lambda y: f"{y} year{'s' if y > 1 else ''}",
                                       help=f"Up to {tmax} years for a {'new' if d['is_new'] else 'used'} car "
                                            f"({'BNM limit' if d['is_new'] else 'common bank practice'}).")
        cap = eir_cap(d["term_years"] or 1)
        # No max_value here: Streamlit silently ignores a typed value above it while still
        # showing it in the box (UAT defect D-03). Check the cap below instead, like the deposit.
        d["eir_pct"] = st.number_input("Interest rate, EIR (% a year)", min_value=0.0, max_value=30.0,
                                       step=0.05, format="%.2f", value=_num(_prev("eir_pct"), float),
                                       placeholder="e.g. 3.50",
                                       help=f"The effective interest rate on a reducing balance, as lenders must "
                                            f"quote it since 1 June 2026. Legal cap: {cap:g}% for this tenure.")
        if d["eir_pct"] is not None and d["term_years"]:
            eir_ok = d["eir_pct"] <= cap + 1e-9
            span = "up to 5 years" if d["term_years"] <= 5 else "over 5 years"
            st.markdown(f'<p class="ln-field-msg" style="color:{GOOD if eir_ok else BAD}">'
                        f'{"✓" if eir_ok else "✗"} '
                        + (f"Within the legal maximum of {cap:g}% for tenures {span}." if eir_ok else
                           f"Above the legal maximum of {cap:g}% for tenures {span}. Lenders can't charge this.")
                        + '</p>', unsafe_allow_html=True)
        d["savings"] = st.number_input("Savings you could put towards the deposit (RM, optional)", min_value=0,
                                       max_value=1_000_000, step=1_000, value=_num(_prev("savings")),
                                       placeholder="Optional",
                                       help="Only used so that suggested changes stay realistic. Leave empty to skip.")

    # Live figures: shown once the car and loan fields are filled
    have_loan = all(d[k] is not None for k in ("car_price", "deposit", "term_years", "eir_pct"))
    if have_loan and not (eir_ok and price_ok):
        fix = ("Lower the interest rate to the legal maximum or below" if price_ok else
               "Enter a car price from RM 10,000 to RM 1,000,000")
        st.markdown('<div class="ln-repay ln-form-repay"><div>Estimated monthly instalment</div>'
                    f'<strong>RM —</strong><p class="ln-caption">{fix} to see your instalment and DSR.</p></div>',
                    unsafe_allow_html=True)
    elif have_loan:
        fig = loan_figures({**d, "commitments": d["commitments"] or 0, "net_income": max(d["net_income"] or 0, 1)})
        have_dsr = d["net_income"] and d["commitments"] is not None
        dsr_col = (GOOD if fig["dsr_pct"] <= policy("dsr_ok_pct") else WARN if fig["dsr_pct"] <= policy("dsr_max_pct")
                   else BAD)
        dsr_txt = f'<strong style="color:{dsr_col}">{fig["dsr_pct"]:.0f}%</strong>' if have_dsr else '<strong>—</strong>'
        st.markdown(
            f'<div class="ln-repay ln-form-repay"><div>Estimated monthly instalment</div>'
            f'<strong>RM {fig["instalment"]:,.0f}</strong>'
            f'<div class="ln-live">'
            f'<div>Amount financed<strong>RM {fig["loan"]:,.0f}</strong></div>'
            f'<div>Total interest<strong>RM {fig["total_interest"]:,.0f}</strong></div>'
            f'<div>Financed share of price<strong>{fig["ltv_pct"]:.0f}%</strong></div>'
            f'<div>Repayments vs income (DSR){dsr_txt}</div>'
            f'</div><p class="ln-caption">Reducing balance at {d["eir_pct"]:.2f}% EIR over {fig["months"]} months: '
            f'interest is charged only on what you still owe. DSR = (this instalment + existing commitments) ÷ net '
            f'income; up to {policy("dsr_ok_pct")}% is typical, {policy("dsr_ok_pct")}–{policy("dsr_max_pct")}% '
            f'is borderline.</p></div>', unsafe_allow_html=True)
        if have_dsr:
            afford_table({**d, "savings": d["savings"] or None}, d["car_price"], d["term_years"])
    else:
        st.markdown('<div class="ln-repay ln-form-repay"><div>Estimated monthly instalment</div>'
                    '<strong>RM —</strong><p class="ln-caption">Enter the car price, deposit, tenure and interest '
                    'rate to see your instalment and DSR.</p></div>', unsafe_allow_html=True)
    st.session_state.car_draft = dict(d)

    st.markdown('<div class="ln-form-gap"></div>', unsafe_allow_html=True)
    if not st.button("Check my car financing eligibility", type="primary", key="car_submit"):
        return
    names = {"net_income": "Net monthly income", "commitments": "Existing monthly commitments",
             "employment_type": "Employment type", "years_employed": "Years in current job",
             "education": "Highest education level", "age": "Age", "dependants": "Number of dependants",
             "late_payments": "Late payments on your CCRIS/CTOS report", "enquiries": "Credit enquiries",
             "gender": "Gender", "car_price": "Car price", "car_age": "Car age", "deposit": "Deposit",
             "term_years": "Loan tenure", "eir_pct": "Interest rate"}
    missing = [n for k, n in names.items() if d.get(k) is None]
    if missing:
        st.error("Please fill in: " + ", ".join(missing) + ".")
        return
    if not price_ok:
        st.error("The car price must be from RM 10,000 to RM 1,000,000. Please change it to continue.")
        return
    if not ok:
        st.error(f"The deposit must be at least {dmin}% of the car price (RM {need:,}) by law. "
                 "Please raise it to continue.")
        return
    if not eir_ok:
        cap = eir_cap(d["term_years"])
        st.error(f"The interest rate must be at most {cap:g}% a year for a {d['term_years']}-year loan "
                 "(Hire-Purchase (Amendment) Act). Please lower it to continue.")
        return
    if d["net_income"] <= 0:
        st.error("Please enter your net monthly income to continue.")
        return
    from model.predict_car import assess
    form = {**d, "savings": d["savings"] or None}
    with st.spinner("Checking the rules and running the repayment model…"):
        res = assess(form)
    _store(form, res)
    go_to("car_result")


def _store(form, res):
    ss = st.session_state
    ss.car_form, ss.car_result, ss.app_kind = form, res, "car"
    ss.msme_result = None
    ss.prediction = 0 if res["outcome"] == "likely" else 1
    ss.approved = res["outcome"] == "likely"
    ss.approval_prob = None if res["p"] is None else 1 - res["p"]
    ss.shap_values = [(r["label"], -r["points"]) for r in res["shap"]]    # + = helped
    ss.counterfactuals = res["paths"]
    ss.chat_history = []
    ss.form_data = {"loan_type": "car", "loan_amount": res["fig"]["loan"], "loan_term_years": form["term_years"]}
    from agents.decision_context import build_car_decision
    ss.decision = build_car_decision(form, res)        # for the advisor; no approval-model score in it
    from fairness.fairness_evaluator import log_car_fairness
    log_car_fairness(form, res)                        # anonymous audit-log row for the analyst dashboard


# ── Result ────────────────────────────────────────────────────
def render_result(go_to):
    from ui.steps import step_nav
    from ui.theme import page_head
    res, form = st.session_state.get("car_result"), st.session_state.get("car_form")
    if not res:
        go_to("form")
        return
    from model import outcomes
    from ui.outcome import CSS as OUTCOME_CSS, legend_html
    with page_head():
        step_nav("result", go_to)
        _hero(res)
        _checks(res, form)
        st.markdown(OUTCOME_CSS + legend_html(outcomes.car(res["outcome"])), unsafe_allow_html=True)
        from ui.outcome import data_note_html
        st.markdown(data_note_html("car"), unsafe_allow_html=True)
    _income_sensitivity(res, form)
    st.divider()
    left, right = st.columns([5, 7], gap="large")
    with left:
        _loan_table(res, form)
    with right:
        _waterfall(res)
    _range_notice(res)
    st.divider()
    _paths(res)
    st.divider()
    afford_table(form, form["car_price"], form["term_years"], on_result=True)
    st.divider()
    _bank_may_differ(res, form)
    _if_bank_says_no(res, form)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Edit my car application", type="primary", width="stretch", key="car_edit"):
            go_to("form")
    with c2:
        if st.button("Ask the advisor", width="stretch", key="car_chat"):
            go_to("chat")
    _limitations(res)


def _main_reason(res):
    from model.car_policy import policy
    by_id = {r["id"]: r for r in res["rules"]}
    if res["outcome"] == "not_possible":
        return by_id[res["reasons"][0]]["message"]
    if res["outcome"] == "unlikely":
        rid = res["reasons"][0]
        return by_id[rid]["message"]
    if res["outcome"] == "borderline":
        parts = []
        if "dsr" in res["flags"]:
            parts.append(f"repayments would take {res['fig']['dsr_pct']:.0f}% of net income, above the usual "
                         f"{policy('dsr_ok_pct')}%")
        if "model_high" in res["flags"]:
            parts.append(f"the repayment model sees some risk signals in your credit profile "
                         f"({res['risk_pct']:.1f}%, above its {res['threshold_pct']:.0f}% line)")
        if "model" in res["flags"]:
            parts.append(f"repayment risk of {res['risk_pct']:.1f}% is close to the {res['threshold_pct']:.0f}% line")
        if "enquiries" in res["flags"]:
            parts.append(f"{st.session_state.car_form['enquiries']} credit enquiries in 12 months")
        return "; ".join(parts) + "."
    return ""


def _hero(res):
    from model import outcomes
    from ui.outcome import CSS as OUTCOME_CSS, verdict_html
    o = res["outcome"]
    outcome = outcomes.car(o)
    reason = _main_reason(res)
    head = outcomes.HEADLINE[outcome]
    if o == "likely":
        sub = ("Every rule passes and the repayment model sees a low risk"
               + (", though repayments are close to the DSR limit." if "dsr_near" in res["notes"] else "."))
    elif o == "not_possible":
        sub = reason
    else:
        sub = reason[0].upper() + reason[1:]
    sub += " Indicative only. The bank decides after verifying your documents."
    if res["risk_pct"] is not None:
        big, small = f"{res['risk_pct']:.1f}%", "risk of missed repayments"
    else:
        big, small = "—", "the model was not run"
    st.markdown(
        f'{OUTCOME_CSS}<div class="ln-hero"><div><h1 class="ln-headline">{html.escape(head)}</h1>'
        f'<p class="ln-sub">{html.escape(sub)}</p></div>'
        f'{verdict_html(outcome, big, small)}</div>',
        unsafe_allow_html=True)


def _rule_rows(rules):
    rows = "".join(
        f'<div class="ln-rule-row"><span style="color:{GOOD if r["ok"] else BAD}">{"✓" if r["ok"] else "✗"}</span>'
        f'<span>{html.escape(r["title"])}<small>{html.escape(r["type"])}, {html.escape(r["source"])}</small></span>'
        f'<span class="num">{html.escape(r["value"])}, {html.escape(r["limit"])}</span></div>'
        for r in rules)
    st.markdown(rows, unsafe_allow_html=True)


def _checks(res, form):
    from model.car_policy import policy
    rules = res["rules"]
    n_ok = sum(r["ok"] for r in rules)
    mark = lambda ok: ":green[✓]" if ok else ":red[✗]"
    with st.container(key="ln_checks", horizontal=True, gap="small"):
        with st.popover(f"{mark(n_ok == len(rules))} Rules **{n_ok} of {len(rules)}** pass", key="car_chk_rules"):
            st.markdown("**Layer 1: rules, checked before the model.** Law and BNM limits can't be traded off "
                        "against a good profile; bank-practice figures are typical values that differ by bank.")
            _rule_rows(rules)
        dsr, ok_cap, hi = res["fig"]["dsr_pct"], policy("dsr_ok_pct"), policy("dsr_max_pct")
        dmark = ":green[✓]" if dsr <= ok_cap else ":orange[!]" if dsr <= hi else ":red[✗]"
        with st.popover(f"{dmark} DSR **{dsr:.0f}%**, usual limit {ok_cap}%", key="car_chk_dsr"):
            from model.predict import dsr_cite
            st.markdown(
                "**What it is.** All monthly debt repayments divided by net monthly income (income after tax, EPF "
                "and other statutory deductions): the strongest single affordability signal banks use. This is how "
                f"DSR is computed in Malaysia (source: {dsr_cite('definition')}).\n\n"
                f"**Your numbers.** New instalment RM {res['fig']['instalment']:,.0f} + existing RM "
                f"{form['commitments']:,.0f} = RM {res['fig']['instalment'] + form['commitments']:,.0f} ÷ net income "
                f"RM {form['net_income']:,.0f} = **{dsr:.0f}%**.\n\n"
                f"**The limits.** Up to {ok_cap}% is typical (banks generally accept a DSR below 60%; source: "
                f"{dsr_cite('limit')}); {ok_cap}–{hi}% is borderline (some banks allow it for car loans); above {hi}% "
                "is unlikely. Bank Negara Malaysia does not set a DSR limit: these are bank practice, not law.\n\n"
                "**Why it is a rule, not just a model input.** Fewer than 1% of the loans the model learned from "
                "had a DSR above 48%, so above that its risk estimate stops changing. The rule decides there.")
        if res["risk_pct"] is not None:
            p, thr, lo = res["risk_pct"], res["threshold_pct"], res["band_lo_pct"]
            rmark = ":green[✓]" if p < lo else ":orange[!]"
            m = res["metrics"]
            with st.popover(f"{rmark} Repayment risk **{p:.1f}%**, line {thr:.0f}%", key="car_chk_risk"):
                st.markdown(
                    "**What it is.** The repayment model's estimate of the chance you miss repayments, from your "
                    "income, debts, credit record, job and household. It judges you as a borrower, not the car.\n\n"
                    f"**Your result.** {p:.1f}%. Below {lo:.1f}% is clear; {lo:.1f}% or more makes the result "
                    f"Borderline (from {lo:.1f}% to {thr:.0f}% is the 15% of passing applicants closest to the line).\n\n"
                    "**Why the model alone never says Unlikely.** On held-out data, about 3 in 4 people at or "
                    f"above its {thr:.0f}% line went on to repay. Telling them 'Unlikely' could stop them applying "
                    "when a bank would say yes, so only a rule you can check makes a result Unlikely.\n\n"
                    f"**How reliable.** AUC {m.get('roc_auc', float('nan')):.2f} on unseen applicants. It catches "
                    f"about {m.get('recall', 0):.0%} of people who later defaulted, so it misses many risky cases; "
                    "treat it as one signal, not a verdict.")
        if form.get("enquiries", 0) >= policy("enquiries_flag"):
            with st.popover(f":orange[!] Credit enquiries **{form['enquiries']}**, flag at {policy('enquiries_flag')}",
                            key="car_chk_enq"):
                st.markdown(
                    f"**Why it matters.** Many recent applications can signal credit hunger, so {policy('enquiries_flag')} "
                    "or more in 12 months caps the result at Borderline.\n\n"
                    "**Why it is a rule.** The model learned the opposite (more enquiries slightly lowered its "
                    "risk), which is backwards, so enquiries are not a model input.")
    st.caption("Click a check to see how it was worked out.")


def _loan_table(res, form):
    f = res["fig"]
    rows = [("Car price", f"RM {form['car_price']:,.0f}"),
            ("Deposit", f"RM {form['deposit']:,.0f} ({f['deposit_pct']:.1f}%)"),
            ("Amount financed", f"RM {f['loan']:,.0f} ({f['ltv_pct']:.0f}% of price)"),
            ("Car", "New" if form["is_new"] else f"Used, {form['car_age']} years old"),
            ("Tenure", f"{form['term_years']} years ({f['months']} months)"),
            ("Interest rate", f"{form['eir_pct']:.2f}% EIR, reducing balance"),
            ("Monthly instalment", f"RM {f['instalment']:,.0f}"),
            ("Total interest", f"RM {f['total_interest']:,.0f}"),
            ("Total repayable", f"RM {f['instalment'] * f['months']:,.0f}")]
    st.markdown('<div class="ln-h2">Your loan</div>', unsafe_allow_html=True)
    body = "".join(f'<tr><td>{a}</td><td class="num">{html.escape(b)}</td></tr>' for a, b in rows)
    st.markdown(f'<div class="ln-table-wrap"><table class="ln-table">{body}</table></div>', unsafe_allow_html=True)
    st.caption("Deal features (financed share, tenure, car age) are checked by the rules. They are not model "
               "inputs: no available dataset links them to repayment outcomes.")


def _waterfall(res, top=6):
    st.markdown('<div class="ln-h2 ln-h2-row"><span>What drives your repayment risk</span>'
                '<small>SHAP, in percentage points</small></div>', unsafe_allow_html=True)
    if res["risk_pct"] is None:
        st.markdown('<div class="ln-wf-note">The model was not run, because a legal rule failed. Fix the '
                    'deal first; see the change below.</div>', unsafe_allow_html=True)
        return
    if res["outcome"] == "unlikely" and "model" not in res["reasons"]:
        st.markdown(f'<div class="ln-wf-note">This chart explains the <b>repayment risk</b>, which is below the '
                    f'limit ({res["risk_pct"]:.1f}%, limit {res["threshold_pct"]:.0f}%). The result comes from a '
                    f'rule: {html.escape(_main_reason(res))}</div>', unsafe_allow_html=True)
    factors = res["shap"][:top]
    other = sum(r["points"] for r in res["shap"][top:])
    base, thr = res["shap_base"], res["threshold_pct"]
    span = max(thr * 1.5, res["risk_pct"] * 1.15, base * 1.6)
    pct = lambda v: max(0.0, min(100.0, v / span * 100))
    line = pct(thr)

    def row(label, left, width, value, colour, total=False):
        cls = "ln-wf-row total" if total else "ln-wf-row"
        return (f'<div class="{cls}"><span>{html.escape(label)}</span>'
                f'<div class="ln-wf-track line" style="--ln-line:{line}%"><div class="ln-wf-bar" '
                f'style="left:{left}%;width:{max(width, 0.4)}%;background:{colour}"></div></div>'
                f'<span class="ln-wf-val" style="color:{colour}">{value}</span></div>')

    rows = [row("Average applicant", 0, pct(base), f"{base:.1f}%", "#A5D6A7")]
    run = base
    for r in factors + ([{"label": "Other factors", "points": other}] if abs(other) > 0.005 else []):
        v = r["points"]
        a, b = pct(run), pct(run + v)
        colour = BAD if v > 0.005 else GOOD if v < -0.005 else MUTED
        rows.append(row(r["label"], min(a, b), abs(b - a), f'{"+" if v >= 0 else "−"}{abs(v):.1f}', colour))
        run += v
    o = res["outcome"]
    rows.append(row("Your repayment risk", 0, pct(res["risk_pct"]), f'{res["risk_pct"]:.1f}%',
                    WARN if res["risk_pct"] >= res["band_lo_pct"] else GOOD, total=True))
    st.markdown("".join(rows) + f'<p class="ln-caption">Everyone starts from the average applicant\'s risk, '
                f'{base:.1f}%. Red factors raise it, green lower it. The dashed line is the model\'s {thr:.0f}% line. '
                f'Miscellaneous groups the details Lendisi doesn\'t ask for (such as region, housing and '
                f'occupation), which are set to typical values. Repayment speed is fixed at a typical value for '
                f'car loans, and credit enquiries are a rule, not a model input.</p>', unsafe_allow_html=True)
    from ui.shap_plain import summary_html
    st.markdown(summary_html("car", base, res["risk_pct"], [(r["label"], -r["points"], None) for r in res["shap"]]),
                unsafe_allow_html=True)


def _range_notice(res):
    flags = res.get("range_flags") or []
    if not flags:
        return
    names = ", ".join(sorted({f["label"].lower() for f in flags}))
    worst = "outside" if any(f["status"] == "outside" for f in flags) else "at the edge of"
    with st.expander(f"Some of your figures are {worst} what the model learned from ({names})"):
        for f in flags:
            val = f"{f['value']:.0%}" if f["feature"] == "DEBT_INCOME_RATIO" else f"{f['value']:.3g}"
            st.markdown(f"- **{f['label']}**: {val}. Usual range in the training data: {f['range']}. "
                        f"{'Beyond anything the model has seen.' if f['status'] == 'outside' else 'Rare in the training data.'}")
        st.caption("Tree models do not extrapolate: beyond their data their output simply stops changing. "
                   "The rules cover the most important case (DSR). Lendisi logs these flags to monitor drift.")


def _paths(res):
    st.markdown('<div class="ln-h2">Paths to a better result</div>', unsafe_allow_html=True)
    if res["outcome"] == "likely":
        st.success("No changes are needed. You could still compare a shorter tenure to pay less interest.")
        return
    if not res["paths"]:
        st.info("No single realistic change gets to a better result. Paying every bill on time and reducing "
                "existing debts are the longer-term steps.")
        return
    st.caption("Each option changes one thing. Options marked 'Re-checked' were run through the rules and the "
               "model again. Changing what the model outputs is not a guarantee that a bank approves.")
    cols = st.columns(min(3, len(res["paths"])))
    for i, p in enumerate(res["paths"]):
        with cols[i % len(cols)]:
            with st.container(border=True):
                st.markdown(f"**{p['badge']}**")
                st.markdown(p["change"])
                if p["outcome_label"]:
                    c = COLOUR[p["outcome"]]
                    st.markdown(f'<span style="color:{c};font-weight:600">→ {html.escape(p["outcome_label"])}</span>',
                                unsafe_allow_html=True)
                st.caption(f"{p['note']} {p['checked']}.")


def _bank_may_differ(res, form):
    from model.car_policy import policy
    st.markdown('<div class="ln-h2">Why a bank may decide differently</div>', unsafe_allow_html=True)
    st.markdown(
        "- **The bank verifies your income and documents** (payslips, EPF statement, bank statements, IC, licence). "
        "Lendisi used your own answers.\n"
        "- **The bank checks your credit record directly** in CCRIS and CTOS. Lendisi used your answers about "
        "late payments and enquiries.\n"
        "- **Each bank has its own limits**: DSR cap, minimum income, income basis (net or gross), age and tenure "
        "rules.\n"
        "- **The bank still assesses the specific car**: its value, make, age and condition.")
    st.caption(f"Inputs used: net income RM {form['net_income']:,.0f}, commitments RM {form['commitments']:,.0f}, "
               f"car RM {form['car_price']:,.0f} ({'new' if form['is_new'] else 'used'}), deposit "
               f"RM {form['deposit']:,.0f}, {form['term_years']} years at {form['eir_pct']:.2f}% EIR. DSR limit "
               f"applied: {policy('dsr_ok_pct')}% (borderline to {policy('dsr_max_pct')}%), on net income.")


def _if_bank_says_no(res, form):
    from model.car_policy import policy
    strain = res["fig"]["dsr_pct"] > policy("dsr_ok_pct") or form["late_payments"] == "many"
    with st.expander("If the bank says no"):
        steps = ("1. **Ask the bank for the reason.** Banks can tell you which part of the assessment failed.\n"
                 "2. **Check your own credit report** (eCCRIS through BNM, or CTOS) for errors or entries you "
                 "don't recognise, and ask for corrections.\n"
                 "3. **Compare the bank's reason with this result** and the paths above. If they differ, the bank's "
                 "verified figures or its own limits are usually why.")
        if strain:
            steps += ("\n4. **If repayments already feel heavy,** AKPK (Agensi Kaunseling dan Pengurusan Kredit) "
                      "offers free debt counselling and repayment plans.")
        st.markdown(steps)


def _limitations(res):
    m = res["metrics"]
    st.markdown('<div class="disclaimer">Research prototype. The repayment model learned from Home Credit cash '
                'loans from an international lender, not from Malaysian car loans, so its risk figure may not '
                'transfer. The bank makes its own decision.</div>', unsafe_allow_html=True)
    with st.expander("About this check and its limits"):
        st.markdown(
            f"""
**Two layers.** Hard rules first (law, BNM guidelines, typical bank practice); then the repayment model for
applicants who pass. A model should not learn a legal rule, and it cannot learn limits it never saw in its data.

**The model.** Home Credit Default Risk data (consumer cash loans), not Malaysian car loans. AUC
{m.get('roc_auc', float('nan')):.2f}; it catches about {m.get('recall', 0):.0%} of people who later defaulted
(precision {m.get('precision', 0):.0%}), so it misses many risky cases and most people it flags still repay.
That is why the model alone can only make a result Needs improvement, never Not eligible.

**Adapted for car loans.** Repayment speed (instalment ÷ loan) is fixed at the training median, because its
learned effect is jagged and would have made longer tenures look safer. Credit enquiries are a rule, because the
model learned that more enquiries lower risk. The CCRIS/CTOS answer is converted to the model's bureau-score
inputs by Lendisi's own mapping. Real car-loan outcome data would let the model learn these properly.

**Your answers.** Everything is self-reported, so the result is only as accurate as the answers. This tool does not
affect your credit score; a bank's application later can, because it creates an enquiry.
""")


# ── Affordability and income sensitivity ──────────────────────
def afford_table(f, price_now, years_now, on_result=False):
    """'How much car can I afford?' Car price for each tenure at three
    budgets. DSR-based only: the full check also reads the credit profile."""
    from model.car_policy import affordability_table, policy
    rows = affordability_table(f)
    if not rows:
        return
    st.markdown('<div class="ln-h2 ln-form-h">What car price fits your budget?</div>', unsafe_allow_html=True)
    comf = policy("comfortable_instalment_pct")
    ok, hi = policy("dsr_ok_pct"), policy("dsr_max_pct")
    head = (f'<tr><th>Tenure</th><th class="num">Comfortable<br><small>instalment ≤ {comf}% of income</small></th>'
            f'<th class="num">Usual limit<br><small>DSR {ok}%</small></th>'
            f'<th class="num">Stretch<br><small>DSR {hi}%, borderline</small></th></tr>')
    cell = lambda a: "—" if a["price"] < 1000 else f'RM {a["price"]:,.0f}'
    body = ""
    for r in rows:
        mark = " ◂ your tenure" if r["years"] == years_now else ""
        body += (f'<tr><td>{r["years"]} years{mark}</td><td class="num">{cell(r["comfortable"])}</td>'
                 f'<td class="num">{cell(r["likely"])}</td><td class="num">{cell(r["stretch"])}</td></tr>')
    st.markdown(f'<div class="ln-table-wrap"><table class="ln-table">{head}{body}</table></div>',
                unsafe_allow_html=True)
    now = next((r for r in rows if r["years"] == years_now), None)
    dep = "your savings as the deposit" if f.get("savings") else f"the legal minimum {policy('deposit_min_pct')}% deposit"
    if now:
        if price_now <= now["comfortable"]["price"]:
            verdict = f"Your car (RM {price_now:,.0f}) is within the comfortable budget for this tenure."
        elif price_now <= now["likely"]["price"]:
            verdict = (f"Your car (RM {price_now:,.0f}) fits the usual DSR limit but is above the comfortable "
                       f"budget of RM {now['comfortable']['price']:,.0f}.")
        elif price_now <= now["stretch"]["price"]:
            verdict = f"Your car (RM {price_now:,.0f}) is in the stretch zone: borderline at most banks."
        else:
            verdict = f"Your car (RM {price_now:,.0f}) is above what your income supports at {hi}% DSR."
        st.markdown(f"**{verdict}**")
    limited = any(r["likely"]["limited_by"] == "savings" for r in rows)
    st.caption(f"Highest car price with {dep}, at {f['eir_pct']:.2f}% EIR (capped at the legal maximum for each "
               f"tenure), after your existing commitments of RM {f['commitments']:,.0f} a month. "
               + ("Your savings limit the price: the deposit must be at least 10%. " if limited else "")
               + "Based on affordability only; the full check also reads your credit profile. Running costs "
               "(insurance, road tax, fuel, servicing) are not included. The comfortable column is a rule of "
               "thumb, not a bank limit.")


def _income_sensitivity(res, form):
    """Same application with 20% less income: for variable income, or a bank
    that counts only part of commission or self-employed income."""
    if res["outcome"] == "not_possible":
        return
    from model.predict_car import OUTCOMES, evaluate
    ev = evaluate([{**form, "net_income": form["net_income"] * 0.8}])[0]
    same = ev["outcome"] == res["outcome"]
    st.markdown(
        f'<div class="ln-wf-note {"good" if same else "warn"}">If your income is <b>20% lower</b> than you entered '
        f'(RM {form["net_income"] * 0.8:,.0f}), the result would be <b>{OUTCOMES[ev["outcome"]]}</b> '
        f'(DSR {ev["fig"]["dsr_pct"]:.0f}%). '
        + ("Your result does not depend on the exact income figure." if same else
           "If your income varies, or a bank counts only part of it, plan for this result.")
        + '</div>', unsafe_allow_html=True)
