# ============================================================
# ui/result_view.py — Screen 3: Result + what-if simulator
#
# One screen that answers three questions in order:
#   1. Where do I stand?   chance of approval (approval model) on a scale
#                          with the approval line, plus the two other
#                          checks: repayment model and the DSR cap
#   2. Why?                SHAP waterfall, average applicant → my score
#   3. What can I change?  sliders + DiCE paths as one-tap presets,
#                          re-scored live by the real model
# Bank offers unlock only once the what-if profile crosses the
# line, so the comparison is the last step of recourse rather
# than the point of the app.
# (Miller 2019 on contrastive explanation; Mothilal et al. 2020;
#  Wachter et al. 2018 on counterfactuals as "what would change it")
# ============================================================

import html

import streamlit as st

# CSS variables, so inline colours follow the day/night switch
from ui.theme import CSS_INK as INK, CSS_MUTED as MUTED, CSS_GOOD as GOOD, CSS_BAD as BAD

from model.predict import approval_line_points, repayment_line_points, DSR_LIMIT
from model.card_policy import card_commitment, card_rules, is_card, policy as card_policy
from model.model_version import is_v2
from ui.theme import CSS_WARN as WARN

# Approval line, in points (= chance of approval × 100), read from the
# approval model's saved threshold so the line sits where it decides.
THRESHOLD = approval_line_points()
# The repayment model's own line (= P(repay) × 100), the second check
REPAY_LINE = repayment_line_points()
TOP_FACTORS = 5         # SHAP rows shown before "Other factors"
# v2 (13 Dec 2026): the headline comes from the BNM card rules, DSR and the
# approval model; the repayment model is an advisory panel that never
# changes it. Set in render() from LENDISI_MODEL_VERSION.
V2 = False

# Slider widget keys → form_data fields
SLIDER_FIELDS = {
    "sim_loan_amount": "loan_amount",
    "sim_loan_term_years": "loan_term_years",
    "sim_monthly_debt": "monthly_debt",
    "sim_income": "income",
}

# Counterfactual change label keyword → form_data field.
# Ratio features ("Loan-to-income ratio") are skipped: they are
# derived, so the sliders move the underlying amounts instead.
CF_FIELDS = [
    ("loan amount", "loan_amount"),
    ("credit limit", "loan_amount"),
    ("debt", "monthly_debt"),
    ("income", "income"),
    ("term", "loan_term_years"),
    ("tenure", "loan_term_years"),
]

TERM_YEARS = [1, 2, 3, 4, 5, 7, 9, 10, 15, 20]


def render(go_to):
    form = st.session_state.get("form_data") or {}
    if not form:
        go_to("form")

    from loan_offers.loan_offers import LOAN_TYPES
    loan_type = st.session_state.get("loan_type", "personal")
    cfg = LOAN_TYPES.get(loan_type, LOAN_TYPES["personal"])

    # v1: the approval line can depend on employment type (per-group lines).
    # v2: one line per product (cash / card); shown rounded, decisions use the exact line.
    global THRESHOLD, V2
    V2 = is_v2()
    THRESHOLD = approval_line_points(form.get("employment_type"), form)
    if V2:
        THRESHOLD = round(THRESHOLD)

    from ui.steps import step_nav
    from ui.theme import page_head

    _sync_sliders(form, cfg)
    applied_score = round(st.session_state.approval_prob * 100)
    profile = _what_if_profile(form)
    moved = _differs(profile, form)

    if moved:
        score, points, exact, repay, appr_ok, rep = _score(profile, form)
    else:
        repay = (_pct(st.session_state.get("repay_prob")), st.session_state.get("repay_ok", True))
        score = applied_score
        points, exact = _to_points(st.session_state.get("shap_points") or st.session_state.shap_values,
                                   score, st.session_state.get("shap_base_value"))
        appr_ok = bool(st.session_state.get("approval_ok", score >= THRESHOLD)) if V2 else score >= THRESHOLD
        rep = st.session_state.get("repayment") if V2 else None
        if V2 and rep:
            repay = (rep["category"], True)

    paths = _paths(form)
    approved = _passes(score, profile, repay[1], appr_ok)
    card_fails = [r for r in card_rules(profile) if not r["ok"]]

    from model import outcomes
    from ui.outcome import CSS as OUTCOME_CSS, legend_html
    if V2:
        outcome = outcomes.personal_v2(not card_fails, _dsr(profile) <= DSR_LIMIT, appr_ok)
    else:
        outcome = outcomes.personal(approved, below_line=score < THRESHOLD)
    with page_head():
        step_nav("result", go_to)
        if V2:
            _hero_v2(appr_ok, applied_score, moved, approved, _dsr(profile), rep, card_fails, outcome, paths)
            _checks_v2(score, appr_ok, _dsr(profile), rep, profile, points, exact)
        else:
            _hero(score, applied_score, moved, approved, _dsr(profile), repay, card_fails, outcome, paths)
            _checks(score, _dsr(profile), repay, profile, points, exact)
        st.markdown(OUTCOME_CSS + legend_html(outcome), unsafe_allow_html=True)
        from ui.outcome import data_note_html
        st.markdown(data_note_html("card" if loan_type == "credit_line" else "personal"), unsafe_allow_html=True)
    if V2:
        _repay_panel(rep, approved)
        with st.expander("Details: the approval model's estimate", expanded=False):
            _scale(score, applied_score, moved, paths, profile, approved)
            st.caption(_V2_ESTIMATE_NOTE)
    else:
        _scale(score, applied_score, moved, paths, profile, approved)
    _preset_buttons(paths, profile, go_to)

    st.divider()
    left, right = st.columns([5, 7], gap="large")
    with left:
        with st.container(key="ln_adjust"):
            _controls(form)
    # Plain copy of the slider positions; it survives leaving this screen
    st.session_state.sim_saved = {k: st.session_state[k] for k in SLIDER_FIELDS
                                  if k in st.session_state}
    with right:
        _waterfall(points, score, exact, approved, _dsr(profile), repay, card_fails, appr_ok)

    st.divider()
    _offers(profile, approved, loan_type, paths)

    alerts = st.session_state.get("fairness_alerts", [])
    if alerts:
        with st.expander(f"Fairness monitoring ({len(alerts)} alert{'s' if len(alerts) != 1 else ''})"):
            for a in alerts[-3:]:
                st.warning(a)
            st.caption("Generated by the fairness monitoring agent. Logged for analyst review.")

    # The next step, at the end of the page, so nobody has to scroll back up to the step bar
    st.markdown('<div class="ln-form-gap"></div>', unsafe_allow_html=True)
    if st.button("Explore your recourse options", type="primary", key="res_recourse"):
        go_to("recourse")

    st.markdown(
        '<div class="disclaimer">Research prototype. The models learned from Home Credit, an international '
        'lender\'s data, not from Malaysian borrowers, so these results may not transfer to Malaysian lending. '
        + ('The approval result reproduces past lender decisions, including any bias in them; it is not a '
           'measure of your creditworthiness. ' if V2 else '') +
        'What-if scores are model estimates, not an offer of credit; a bank makes its own decision. '
        'Gender is collected for fairness monitoring only.</div>',
        unsafe_allow_html=True,
    )


# ── Hero ──────────────────────────────────────────────────────
def _hero(score, applied_score, moved, approved, dsr, repay, card_fails=(), outcome=None, paths=()):
    gap = THRESHOLD - score
    # Chance of approval clears the line, but another check declines it.
    # Lead with the decline, not the score, so it never reads as approved.
    blocked = score >= THRESHOLD and not approved
    if blocked:
        if card_fails:
            m = card_fails[0]["message"]
            headline = m
            # Point to paths on this screen only when there are some (UAT defect D-05);
            # rule paths such as closing a card are on the Recourse step
            sub = ("This is a Bank Negara Malaysia rule for credit cards, so it applies whatever the score. "
                   + ("See the paths below for the change that meets it." if paths else
                      "The Recourse step shows the change that meets it."))
        elif dsr > DSR_LIMIT:
            headline = (f"Repayments would take {dsr:.0%} of your income. "
                        f"The limit is {DSR_LIMIT:.0%}.")
            sub = "No lender approves a loan the applicant cannot afford, so affordability overrides the score."
        else:
            headline = ("A lender would likely consider this application, "
                        "but the repayment model rates the risk of default too high.")
            sub = (f"Repayment score {repay[0]}/100; it needs {REPAY_LINE}. "
                   "Borrowing less or over a shorter period lowers the risk.")
        if moved:
            sub += f" Your application as submitted scored {applied_score}."
    elif not moved:
        sub = ""
        if approved:
            headline = "You meet the eligibility requirements."
        # Only promise a path that exists (UAT defect D-04): "over it" when a path
        # clears the line, "closer" when none does, and say so when there is none.
        elif any(p["ok"] for p in paths):
            headline = f"You are {gap} points below the approval line. Here is what would move you over it."
        elif paths:
            headline = f"You are {gap} points below the approval line. Here are changes that would move you closer."
        else:
            headline = f"You are {gap} points below the approval line."
            sub = ("No single change to your loan amount, existing debt or income closes this gap right now. "
                   "The chart below shows the factors behind the score, and the AI advisor can talk you "
                   "through longer-term steps.")
    else:
        if approved:
            headline = f"With these changes you clear the approval line by {score - THRESHOLD} points."
        elif score > applied_score:
            headline = f"Closer. You are now {gap} points below the approval line."
        else:
            headline = f"These changes move you further from the line. You are {gap} points below it."
        sub = f"Your application as submitted scored {applied_score}."

    from ui.outcome import CSS as OUTCOME_CSS, verdict_html
    badge = OUTCOME_CSS + verdict_html(outcome, f"{score}/100", "chance of approval")
    st.markdown(
        f'<div class="ln-hero"><div>'
        f'<h1 class="ln-headline">{html.escape(headline)}</h1>'
        + (f'<p class="ln-sub">{_md_bold(sub)}</p>' if sub else '') + '</div>'
        f'{badge}</div>',
        unsafe_allow_html=True,
    )


# ── v2: headline, checks and the repayment panel ──────────────
_V2_ESTIMATE_NOTE = ("The approval estimate comes from a model of past lender decisions (Home Credit data, not "
                     "Malaysian). It is a ranking aid, not a reliable chance for you: the same estimate can mean "
                     "different things for different decision years and groups. The headline uses only whether it "
                     "is on or above the line.")
_CAT_TONE = {"Lower": "lower", "Moderate": "moderate", "Elevated": "elevated"}
_REPAY_CSS = """
<style>
.ln-repay-panel { border: 1px solid var(--ln-rule); border-left: 5px solid currentColor; border-radius: 12px;
  padding: 14px 18px; margin: 18px 0 8px; background: var(--ln-surface); }
.ln-repay-panel.lower { color: var(--ln-good); } .ln-repay-panel.moderate { color: #A68A00; }
.ln-repay-panel.elevated { color: var(--ln-warn); }
.ln-repay-panel h3 { margin: 0 0 4px; font-size: 18px; font-weight: 700; color: currentColor; }
.ln-repay-panel p, .ln-repay-panel li { color: var(--ln-ink); font-size: 14px; line-height: 1.5; margin: 4px 0; }
.ln-repay-panel .ln-caption { color: var(--ln-muted); }
.ln-repay-panel h4 { margin: 10px 0 2px; font-size: 14px; font-weight: 700; color: var(--ln-ink); }
.ln-what { border-left: 4px solid var(--ln-warn); padding: 8px 12px; margin: 8px 0 0; font-size: 14px; }
</style>
"""


def _hero_v2(appr_ok, applied_score, moved, approved, dsr, rep, card_fails=(), outcome=None, paths=()):
    """Spec order: BNM card rule, then DSR, then the approval model. The repayment
    assessment never changes the headline; it has its own panel."""
    if card_fails:
        headline = card_fails[0]["message"]
        sub = ("This is a Bank Negara Malaysia rule for credit cards, so it applies whatever the models say. "
               + ("See the paths below for the change that meets it." if paths else
                  "The Recourse step shows the change that meets it."))
    elif dsr > DSR_LIMIT:
        headline = (f"Repayments would take {dsr:.0%} of your income, above the "
                    f"{DSR_LIMIT:.0%} affordability limit.")
        sub = "A lender will not approve a loan the applicant cannot afford, so this check leads the result."
    elif not appr_ok:
        headline = "Approval is less likely for this application."
        if any(p["ok"] for p in paths):
            sub = "Lenders refused similar past applications more often. The paths below would make the result Eligible."
        elif paths:
            sub = "Lenders refused similar past applications more often. The changes below move the estimate closer."
        else:
            sub = ("Lenders refused similar past applications more often. No single change to the loan amount, "
                   "existing debt or term makes it Eligible right now. The chart below shows the factors behind it.")
    else:
        headline = ("With these changes you meet the eligibility requirements." if moved
                    else "You meet the eligibility requirements.")
        sub = ""
    if moved and not approved:
        sub += " Your application as submitted is shown in the details below."
    from ui.outcome import CSS as OUTCOME_CSS, verdict_html
    figure = "Favourable" if appr_ok else "Less likely"
    badge = OUTCOME_CSS + verdict_html(outcome, figure, "approval estimate")
    st.markdown(
        f'<div class="ln-hero"><div>'
        f'<h1 class="ln-headline">{html.escape(headline)}</h1>'
        + (f'<p class="ln-sub">{_md_bold(sub)}</p>' if sub.strip() else '') + '</div>'
        f'{badge}</div>',
        unsafe_allow_html=True,
    )
    if approved and rep and rep.get("category") == "Elevated":
        st.markdown(_REPAY_CSS + '<div class="ln-what"><b>What this means:</b> your application looks eligible, '
                    'but the repayment assessment shows some risk worth reviewing before you apply.</div>',
                    unsafe_allow_html=True)


def _checks_v2(score, appr_ok, dsr, rep, profile, points, exact):
    """The checks behind the result. Only the hard rules and the approval model can
    change the headline; the repayment assessment is marked as advisory."""
    def label(ok, title, value, rule):
        mark = ":green[✓]" if ok else ":red[✗]"
        return f"{mark} {title} **{value}**, {rule}"

    ok_dsr = dsr <= DSR_LIMIT
    with st.container(key="ln_checks", horizontal=True, gap="small"):
        with st.popover(label(appr_ok, "Approval estimate", "Favourable" if appr_ok else "Less likely",
                              "sets the headline"), key="chk_approval"):
            _explain_approval_v2(score, appr_ok, profile, points, exact)
        if rep:
            dot = {"Lower": ":green[●]", "Moderate": ":orange[●]", "Elevated": ":orange[▲]"}[rep["category"]]
            with st.popover(f"{dot} Repayment assessment **{rep['category']}**, advisory", key="chk_repay"):
                _explain_repayment_v2(rep)
        with st.popover(label(ok_dsr, "Repayments vs income", f"{dsr:.0%}", f"limit {DSR_LIMIT:.0%}"),
                        key="chk_dsr"):
            _explain_dsr(profile, dsr)
        rules = card_rules(profile)
        if rules:
            n_ok = sum(r["ok"] for r in rules)
            with st.popover(label(n_ok == len(rules), "BNM card rules", f"{n_ok} of {len(rules)}", "must all pass"),
                            key="chk_card"):
                _explain_card(rules)
    st.caption("Click a check to see how it was worked out. The repayment assessment is advice only: "
               "it never changes the result.")


def _explain_approval_v2(score, ok, profile, points, exact):
    card = is_card(profile)
    from model.predict_v2 import bundle
    info = bundle()["approval"]["card" if card else "cash"]["info"]
    rate = f"{info['line']['q']:.0%}"
    st.markdown(
        "**What it is.** A model of how lenders decided on similar applications in the past. It was "
        f"trained on {info['trained_on']['rows']:,} past {'credit card' if card else 'cash loan'} applications "
        "that Home Credit's lenders approved or refused (not Malaysian data). It reproduces those past "
        "decisions, including any "
        "bias in them; it does not measure your creditworthiness.\n\n"
        f"**Your result.** {'Favourable' if ok else 'Less likely'}. The line marks as less likely the same "
        f"share of applications that those lenders refused, about {rate}.\n\n"
        f"**Details.** The model's estimate is {score}/100 against a line of {THRESHOLD}. Treat the number as "
        "a ranking aid, not a reliable chance for you."
    )
    if points and exact:
        _, factors = points
        top = [(l, v) for l, v in factors if l != "Other factors"][:3]
        if top:
            lines = "\n".join(f"- {l}: {'raised' if v >= 0 else 'lowered'} the estimate" for l, v in top)
            st.markdown(f"**What moved it most**\n{lines}")
    st.caption("The full breakdown is in the chart “What drives the approval estimate” below.")


def _explain_repayment_v2(rep):
    st.markdown(
        "**What it is.** A second model, trained on 184,506 Home Credit loans that were granted, estimates "
        "the risk of repayment difficulty if this loan were granted. It is **advice only**: it never changes "
        "the result above.\n\n"
        f"**Your result.** {rep['category']} predicted risk. {_category_text(rep['category'])}\n\n"
        "**The categories.** Lower: below the average default rate in the data (8.1%). Moderate: from that "
        "average up to the caution level (9.9%). Elevated: at or above the caution level.")
    st.caption("The repayment panel below lists the factors behind it.")


def _category_text(cat):
    from model.predict_v2 import CATEGORY_TEXT
    return CATEGORY_TEXT[cat]


def _repay_panel(rep, approved):
    """Repayment assessment (advisory). Category first; factors split into what the
    loan request can change and what it cannot; the score only under details."""
    if not rep:
        return
    from model.predict_v2 import MEANING
    cat = rep["category"]
    adjust = [f for f in rep.get("raising", []) + rep.get("lowering", []) if f["changeable"]]
    fixed = [f for f in rep.get("raising", []) + rep.get("lowering", []) if not f["changeable"]]
    li = lambda fs: "".join(f"<li>{html.escape(f['text'])}</li>" for f in fs)
    body = (f'<h3>Repayment assessment: {html.escape(cat)} predicted risk</h3>'
            f'<p>{html.escape(_category_text(cat))}</p>'
            f'<p class="ln-caption">{html.escape(MEANING)}</p>')
    if adjust:
        body += f'<h4>Things you can adjust</h4><ul>{li(adjust)}</ul>'
    if fixed:
        body += f"<h4>Factors you can't change right now</h4><ul>{li(fixed)}</ul>"
    if cat == "Elevated" and not adjust:
        body += ('<p>The main factors are circumstances that can\'t change right now. You can still apply; '
                 'a lender will make its own assessment.</p>')
    st.markdown(_REPAY_CSS + f'<div class="ln-repay-panel {_CAT_TONE[cat]}">{body}</div>', unsafe_allow_html=True)
    with st.expander("Repayment assessment details", expanded=False):
        st.markdown(f"Repayment score **{rep['score']:.1f} / 100**. The score represents 100 × the predicted "
                    "probability of repayment. It is a model estimate, not a guarantee.")
        if rep.get("capped"):
            st.caption("Some of your figures are outside the range the model learned from, so the model used the "
                       "nearest value it knows.")


def _checks(score, dsr, repay, profile, points, exact):
    """The three checks behind the decision. Each chip opens a short
    explanation of how that check was worked out for this applicant."""
    def label(ok, title, value, rule):
        mark = ":green[✓]" if ok else ":red[✗]"
        return f"{mark} {title} **{value}**, {rule}"

    ok_approval = score >= THRESHOLD
    ok_dsr = dsr <= DSR_LIMIT
    with st.container(key="ln_checks", horizontal=True, gap="small"):
        with st.popover(label(ok_approval, "Chance of approval", f"{score}/100", f"needs {THRESHOLD}"),
                        key="chk_approval"):
            _explain_approval(score, ok_approval, profile, points, exact)
        if repay[0] is not None:
            with st.popover(label(repay[1], "Repayment score", f"{repay[0]}/100", f"needs {REPAY_LINE}"),
                            key="chk_repay"):
                _explain_repayment(repay)
        with st.popover(label(ok_dsr, "Repayments vs income", f"{dsr:.0%}", f"limit {DSR_LIMIT:.0%}"),
                        key="chk_dsr"):
            _explain_dsr(profile, dsr)
        rules = card_rules(profile)
        if rules:
            n_ok = sum(r["ok"] for r in rules)
            with st.popover(label(n_ok == len(rules), "BNM card rules", f"{n_ok} of {len(rules)}", "must all pass"),
                            key="chk_card"):
                _explain_card(rules)
    st.caption("Click a check to see how it was worked out.")


def _employment_name(code):
    return "self-employed" if code == "Businessman" else str(code or "Working").lower()


def _explain_approval(score, ok, profile, points, exact):
    gap = score - THRESHOLD
    verdict = (f"passes, {gap} point{'s' if abs(gap) != 1 else ''} above the line" if gap > 0 else
               "passes, exactly on the line" if gap == 0 else
               f"does not pass, {-gap} point{'s' if gap != -1 else ''} below the line")
    st.markdown(
        "**What it is.** An estimate of how likely a lender is to accept this application. "
        "It comes from a model trained on 451,864 past loan applications that lenders "
        "approved or refused (Home Credit data, not Malaysian).\n\n"
        f"**Your result.** {score}/100. The approval line for "
        f"{_employment_name(profile.get('employment_type'))} applicants is {THRESHOLD}, "
        f"so this check {verdict}.\n\n"
        "**Why the line depends on employment type.** With one shared line, some "
        "employment types were wrongly refused more often than others. A separate line "
        "per type keeps those error rates about equal (equalised odds). Overall about 68% "
        "of applications pass, the same as the real approval rate in the data."
    )
    if points and exact:
        _, factors = points
        top = [(l, v) for l, v in factors if l != "Other factors"][:3]
        if top:
            lines = "\n".join(f"- {l}: {'+' if v >= 0 else '−'}{abs(round(v))} points" for l, v in top)
            st.markdown(f"**What moved your score most**\n{lines}")
    st.caption("The full breakdown is in the chart \u201cWhat drives your chance of approval\u201d below.")


def _explain_repayment(repay):
    value, ok = repay
    st.markdown(
        "**What it is.** A second model, trained on 150,000 loans that were already given, "
        "estimates the chance you repay without defaulting. The score is that chance × 100.\n\n"
        f"**Your result.** {value}/100. The line is {REPAY_LINE}, which means a default risk "
        f"below {100 - REPAY_LINE}%, so this check {'passes' if ok else 'does not pass'}. "
        "The line was chosen on held-out data to balance catching likely defaults against "
        "refusing people who would repay.\n\n"
        "**What it looks at.** Mainly your debt and loan compared with your income, the "
        "repayment period, and your credit history (the late-payments answer). More debt "
        "or a bigger loan relative to income never improves this score, and a cleaner "
        "credit history never lowers it."
    )
    st.caption("The chart below explains the chance-of-approval score, not this one.")


def _explain_card(rules):
    st.markdown("**What they are.** Bank Negara Malaysia's credit card rules (18 March 2011). They are hard "
                "rules: a card is declined if any one fails, whatever the models say.")
    for r in rules:
        mark = "✓" if r["ok"] else "✗"
        st.markdown(f"{mark} **{r['title']}**: {r['value']}, {r['limit']}" + ("" if r["ok"] else f"  \n{r['message']}"))
    st.caption("BNM states income per year; Lendisi uses your monthly income × 12.")


def _dsr_text():
    from model.predict import dsr_cite
    what = ("**What it is.** Your debt service ratio (DSR): all monthly debt repayments divided by net monthly "
            "income, that is, income after tax, EPF and other statutory deductions. This is how DSR is computed "
            f"in Malaysia (source: {dsr_cite('definition')}).\n\n")
    limit = ("Bank Negara Malaysia does not set a DSR limit; each bank sets its own. Banks generally accept a DSR "
             f"below 60% (source: {dsr_cite('limit')}).")
    return what, limit


_DSR_WHAT, _DSR_LIMIT_NOTE = _dsr_text()


def _explain_dsr(p, dsr):
    if is_card(p):
        instal, debt, income = p["loan_annuity"], p["monthly_debt"], p["income"]
        total = instal + debt
        st.markdown(
            _DSR_WHAT +
            f"**Your numbers.** This card is counted as RM {instal:,} a month ({card_policy('commitment_pct'):g}% "
            f"of the RM {p['loan_amount']:,} limit) + other debt RM {debt:,} = RM {total:,}. Divided by income "
            f"RM {income:,} = **{dsr:.0%}**.\n\n"
            f"**The limit.** Above {DSR_LIMIT:.0%} the application is not eligible. " + _DSR_LIMIT_NOTE +
            " The 5% is the same figure the models were trained on for credit cards.")
        return
    months = int(p["loan_term_years"] * 12)
    instal, debt, income = p["loan_annuity"], p["monthly_debt"], p["income"]
    total = instal + debt
    limit = DSR_LIMIT
    st.markdown(
        _DSR_WHAT +
        f"**Your numbers.** This loan RM {instal:,} a month (RM {p['loan_amount']:,} over "
        f"{months} months, flat, no interest) + other debt RM {debt:,} = RM {total:,}. "
        f"Divided by income RM {income:,} = **{dsr:.0%}**.\n\n"
        f"**The limit.** Above {limit:.0%} the application is not eligible. " + _DSR_LIMIT_NOTE
    )
    if dsr > limit:
        room = limit * income - debt
        options = []
        if room > 0:
            options.append(f"borrow at most RM {int(room * months // 100 * 100):,} over the same period")
        max_debt = int((limit * income - instal) // 50 * 50)
        if 0 <= max_debt < debt:
            options.append(f"bring other monthly debt down to RM {max_debt:,}")
        import math
        options.append(f"have a monthly income of at least RM {int(math.ceil(total / limit / 100) * 100):,}")
        st.markdown("**To get under the limit** (any one of these): " + "; ".join(options) + ".")
    else:
        headroom = int(limit * income - total)
        st.markdown(f"**Headroom.** You could add about RM {headroom:,} a month in repayments "
                    f"before reaching the {limit:.0%} limit.")
    st.caption("This covers the affordability check only. Use the sliders to see the effect on all three checks.")


def _scale(score, applied_score, moved, paths, profile, approved):
    ticks = "".join(f'<span class="ln-tick" style="left:{i}%">{i}</span>' for i in range(0, 101, 10))
    markers, row_end = [], []          # row_end[r] = score of the last marker placed in row r
    for p in sorted(paths, key=lambda p: p["score"]):
        # Stack close markers on rows above the scale: a "Path A · 92" pill is about 9 points wide
        row = next((r for r, end in enumerate(row_end) if p["score"] - end >= 9), len(row_end))
        if row == len(row_end):
            row_end.append(p["score"])
        row_end[row] = p["score"]
        on = " on" if _same(p["profile"], profile) else ""
        # The marker shows the path's chance of approval; its style says whether the
        # path passes every check (a high score alone can still fail DSR or a BNM rule)
        state = "pass" if p["ok"] else "fail"
        tip = "passes every check" if p["ok"] else "another check still fails"
        markers.append(f'<span class="ln-path {state}{on}" style="left:{_clamp(p["score"])}%;top:{8 - row * 28}px" '
                       f'title="Path {p["key"]}: chance of approval {p["score"]}, {tip}">'
                       f'<i></i>Path {p["key"]}: {p["score"]}</span>')
    was = f'<div class="ln-was" style="left:{_clamp(applied_score)}%"></div>' if moved else ""
    # Green only when actually approved — a score above the line can still
    # be declined by the DSR cap
    colour = GOOD if approved else BAD if score >= THRESHOLD else INK
    blocked = score >= THRESHOLD and not approved
    zone_off = " off" if blocked else ""
    zone_label = "Another check fails" if blocked else "Eligible"
    st.markdown(
        f'<div class="ln-scale" role="img" aria-label="Chance of approval: {score}, approval line {THRESHOLD}" '
        f'style="margin-top:{24 + 28 * max(0, len(row_end) - 1)}px">'
        f'<div class="ln-zone{zone_off}" style="left:{THRESHOLD}%"><span>{zone_label}</span></div>'
        f'<div class="ln-axis"></div><div class="ln-ticks"></div><div class="ln-line" style="left:{THRESHOLD}%"></div>'
        f'{ticks}{was}{"".join(markers)}'
        f'<div class="ln-you" style="left:{_clamp(score)}%;background:{colour};box-shadow:0 0 0 1.5px {colour}"></div>'
        f'</div>'
        + ('<p class="ln-path-key"><span class="ln-path pass"><i></i>Passes every check</span>'
           '<span class="ln-path fail"><i></i>Another check still fails</span>'
           'Each marker shows where a path below would put your chance of approval.</p>' if paths else ''),
        unsafe_allow_html=True,
    )


def _preset_buttons(paths, profile, go_to):
    if not paths:
        return
    cols = st.columns(len(paths) + 1)
    for col, p in zip(cols, paths):
        with col:
            st.button(f'{p["key"]}: {p["summary"]}', key=f'preset_{p["key"]}', width="stretch",
                      type="primary" if _same(p["profile"], profile) else "secondary",
                      on_click=_apply, args=(p["profile"],))
    with cols[-1]:
        if st.button("Path details", key="preset_details", width="stretch"):
            go_to("recourse")


# ── Controls ──────────────────────────────────────────────────
def _controls(form):
    head, reset = st.columns([2, 3], vertical_alignment="center")
    with head:
        st.markdown('<div class="ln-h2">Adjust</div>', unsafe_allow_html=True)
    with reset:
        st.button("Back to my application", key="sim_reset", type="tertiary", on_click=_apply, args=(form,))
    b = st.session_state.sim_bounds
    ss = st.session_state

    _label("Loan amount", f"RM {ss.sim_loan_amount:,}")
    st.slider("Loan amount", b["loan_amount"][0], b["loan_amount"][1], step=500,
              key="sim_loan_amount", label_visibility="collapsed")
    _note("You applied for", form["loan_amount"], ss.sim_loan_amount, money=True)

    _label("Other monthly debt", f"RM {ss.sim_monthly_debt:,}")
    st.slider("Other monthly debt", b["monthly_debt"][0], b["monthly_debt"][1], step=50,
              key="sim_monthly_debt", label_visibility="collapsed")
    _note("Car, PTPTN, card minimums. Today", form["monthly_debt"], ss.sim_monthly_debt, money=True)

    card = is_card(form)
    if not card:            # a credit card has no repayment period
        _label("Repayment period", f"{ss.sim_loan_term_years} year{'s' if ss.sim_loan_term_years > 1 else ''}")
        st.select_slider("Repayment period", options=b["terms"], key="sim_loan_term_years",
                         label_visibility="collapsed")
        _note("You applied for", form["loan_term_years"], ss.sim_loan_term_years, unit=" yr")

    _label("Monthly income", f"RM {ss.sim_income:,}")
    st.slider("Monthly income", b["income"][0], b["income"][1], step=100,
              key="sim_income", label_visibility="collapsed")
    _note("You entered", form["income"], ss.sim_income, money=True)

    p = _what_if_profile(form)
    dsr = _dsr(p)
    over = dsr > DSR_LIMIT
    st.markdown(
        f'<div class="ln-repay"><div>{"Monthly commitment counted (5% of the limit)" if card else "Repayment the model sees (no interest)"}</div>'
        f'<strong>RM {p["loan_annuity"]:,}</strong> '
        f'<span class="ln-repay-note" style="color:{BAD if over else MUTED}">a month, {dsr:.0%} of your income with '
        f'other debt (limit {DSR_LIMIT:.0%})</span></div>',
        unsafe_allow_html=True,
    )


def _label(text, value):
    st.markdown(f'<div class="ln-ctl"><span>{text}</span><b>{value}</b></div>', unsafe_allow_html=True)


def _note(text, base, value, money=False, unit=""):
    fmt = (lambda v: f"RM {v:,.0f}") if money else (lambda v: f"{v:g}{unit}")
    if value == base:
        delta = "as applied"
    else:
        d = value - base
        delta = f'<b>{"+" if d > 0 else "−"}{fmt(abs(d))}</b>'
    st.markdown(f'<div class="ln-note"><span>{text} {fmt(base)}</span><span>{delta}</span></div>',
                unsafe_allow_html=True)


# ── SHAP waterfall ────────────────────────────────────────────
def _waterfall(points, score, exact, approved=True, dsr=0.0, repay=(None, True), card_fails=(), appr_ok=None):
    title = "What drives the approval estimate" if V2 else "What drives your chance of approval"
    st.markdown(f'<div class="ln-h2 ln-h2-row"><span>{title}</span>'
                f'<small>SHAP, in approval points</small></div>', unsafe_allow_html=True)
    passes = (score >= THRESHOLD) if appr_ok is None else appr_ok
    # The chart explains ONE check (chance of approval). When that check
    # passes but another one declines the application, say so here, so a
    # passing score next to "Declined" does not look like a contradiction.
    blocked_by = []
    if not approved and passes:
        for r in card_fails:
            blocked_by.append(f"the BNM credit card rule on {r['title'].lower()} ({r['value']}, {r['limit']})")
        if dsr > DSR_LIMIT:
            blocked_by.append(f"repayments vs income ({dsr:.0%}, limit {DSR_LIMIT:.0%})")
        if not V2 and repay[0] is not None and not repay[1]:
            blocked_by.append(f"the repayment score ({repay[0]}, needs {REPAY_LINE})")
    if blocked_by:
        st.markdown(
            (f'<div class="ln-wf-note">This chart explains the <b>approval estimate</b>, which is favourable. '
             f'The result comes from {" and ".join(blocked_by)}, a separate check that is not part of this '
             f'estimate. Open that check above to see the numbers.</div>' if V2 else
             f'<div class="ln-wf-note">This chart explains the <b>chance of approval</b>, which passes '
             f'({score}, needs {THRESHOLD}). The decline comes from {" and ".join(blocked_by)}, '
             f'a separate check that is not part of this score. Open that check above to see the numbers.</div>'),
            unsafe_allow_html=True)
    if not points:
        st.caption("No SHAP explanation available for this profile.")
        summary = st.session_state.get("shap_summary") or ""
        if summary.startswith("Explanation unavailable"):
            st.caption(summary)   # the underlying error, to help diagnose
        return

    rows = []
    base, factors = points
    if exact:
        rows.append(_wf_row("Average applicant", 0, _clamp(base), f"{base:.0f}", "#A5D6A7", MUTED, line_at=THRESHOLD))
        run = base
        for label, v in factors:
            a, b = _clamp(run), _clamp(run + v)
            r = round(v)
            colour = GOOD if r > 0 else BAD if r < 0 else MUTED
            rows.append(_wf_row(label, min(a, b), max(abs(b - a), 0.4),
                                "0" if r == 0 else f'{"+" if r > 0 else "−"}{abs(r)}', colour, colour,
                                line_at=THRESHOLD))
            run += v
        # Green only when the application is approved; a passing score that
        # another check overrides is shown neutral, like the scale above.
        colour = GOOD if approved else MUTED
        rows.append(_wf_row("Your approval estimate" if V2 else "Your chance of approval", 0, _clamp(score),
                            str(score), colour, INK, total=True, line_at=THRESHOLD))
        caption = (f"Every applicant starts from the average {'estimate' if V2 else 'chance of approval'}, "
                   f"{base:.0f}. Each factor then adds or removes points. The dashed line is the approval line "
                   f"at {THRESHOLD}." + (" Points are a model estimate from past lender decisions, not a "
                                         "chance for you." if V2 else ""))
    else:
        # SHAP not in probability space: show relative influence only.
        # Return base_value from explain_local with model_output="probability"
        # to get the additive waterfall above.
        biggest = max(abs(v) for _, v in factors) or 1
        for label, v in factors:
            w = abs(v) / biggest * 48
            colour = GOOD if v > 0 else BAD
            rows.append(_wf_row(label, 50 if v >= 0 else 50 - w, w, f"{v:+.2f}", colour, colour))
        caption = "Right of centre helped your application, left worked against it. Longer bars mattered more."

    st.markdown("".join(rows) + f'<p class="ln-caption">{caption}</p>', unsafe_allow_html=True)
    if exact:
        from ui.shap_plain import summary_html
        st.markdown(summary_html("approval_v2" if V2 else "approval", base, score, [(l, v, None) for l, v in factors]),
                    unsafe_allow_html=True)


def _wf_row(label, left, width, value, bar, text, total=False, line_at=50):
    """line_at: where the dashed line sits, in % (approval line, or centre)."""
    cls = "ln-wf-row total" if total else "ln-wf-row"
    return (f'<div class="{cls}"><span>{html.escape(label)}</span>'
            f'<div class="ln-wf-track line" style="--ln-line:{line_at}%"><div class="ln-wf-bar" style="left:{left}%;width:{width}%;background:{bar}"></div></div>'
            f'<span class="ln-wf-val" style="color:{text}">{value}</span></div>')


def _to_points(shap_values, score, base_value):
    """Return ((base, [(label, value)]), exact).

    exact=True when SHAP values are in probability space, i.e.
    base_value + sum(values) reproduces the predicted probability;
    values are then converted to points and add up to the score."""
    vals = [(str(l), float(v)) for l, v in (shap_values or [])]
    if not vals:
        return None, False
    other = sum(v for l, v in vals if l == "Other factors")
    vals = [(l, v) for l, v in vals if l != "Other factors"]
    vals.sort(key=lambda x: abs(x[1]), reverse=True)
    exact = base_value is not None and abs((float(base_value) + sum(v for _, v in vals) + other) * 100 - score) <= 2
    scale = 100 if exact else 1
    top = [(l, v * scale) for l, v in vals[:TOP_FACTORS]]
    rest = sum(v for _, v in vals[TOP_FACTORS:]) + other
    if vals[TOP_FACTORS:] or other:
        top.append(("Other factors", rest * scale))
    base = float(base_value) * 100 if exact else None
    return (base, top), exact


# ── Scoring ───────────────────────────────────────────────────
def _score(profile, form):
    """Score a what-if profile with the real model; fall back to a
    labelled approximation in demo mode (no model files)."""
    if not st.session_state.get("demo_mode"):
        try:
            prob, shap_values, base, repay, appr_ok, rep = _score_with_model(tuple(sorted(profile.items())))
            score = round(prob * 100)
            points, exact = _to_points(shap_values, score, base)
            if appr_ok is None:                 # v1: the score against the line decides
                appr_ok = score >= THRESHOLD
            return score, points, exact, repay, appr_ok, rep
        except (FileNotFoundError, ImportError):
            st.session_state.demo_mode = True
    return _score_demo(profile, form)


@st.cache_data(show_spinner=False, max_entries=256)
def _score_with_model(items):
    from model.predict import predict
    from explainability.shap_explainer import explain_local
    result = predict(dict(items))
    if result.get("model_version") == "v2":
        shap_res = result["approval_shap"]
        shap_values = [(str(l), float(v)) for l, v in shap_res["shap_values_prob"]]
        rep = result["repayment"]
        return (float(result["approval_chance"]), shap_values, float(shap_res["base_value"]),
                (rep["category"], True), bool(result["approval_ok"]), rep)
    if result["has_approval_model"]:
        shap_res = explain_local(result["approval_processed"], model="approval")
    else:
        shap_res = explain_local(result["input_processed"])
    shap_values = [(str(l), float(v)) for l, v in (shap_res.get("shap_values_prob") or shap_res["shap_values"])]
    if is_card(dict(items)):
        from model.card_policy import card_shap
        shap_values = card_shap(shap_values)
    base = shap_res.get("base_value")
    repay = (_pct(result["probability"]), bool(result["model_approved"]))
    return float(result["approval_chance"]), shap_values, None if base is None else float(base), repay, None, None


def _score_demo(profile, form):
    """Demo-mode estimate: shift the stored explanation by the change in
    debt-to-income and loan-to-income. Illustrative only."""
    def ratios(p):
        income = max(p["income"], 1)
        return (p["loan_annuity"] + p["monthly_debt"]) / income, p["loan_amount"] / (income * 12)

    dti0, lti0 = ratios(form)
    dti1, lti1 = ratios(profile)
    d_dti = -370 * (dti1 - dti0)
    d_lti = -60 * (lti1 - lti0)
    applied = round(st.session_state.approval_prob * 100)
    score = round(min(97, max(2, applied + d_dti + d_lti)))

    shifted = []
    for label, v in st.session_state.shap_values:
        low = label.lower()
        if "debt-to-income" in low:
            v = v + d_dti / 100
        elif "loan-to-income" in low:
            v = v + d_lti / 100
        shifted.append((label, v))
    # Keep the waterfall additive after clamping the score
    base = st.session_state.get("shap_base_value")
    if base is not None and shifted:
        drift = score / 100 - (base + sum(v for _, v in shifted))
        if abs(drift) > 0.005:
            shifted.append(("Other factors", drift))
    points, exact = _to_points(shifted, score, base)
    return score, points, exact, (None, True), score >= THRESHOLD, None


# ── DiCE paths ────────────────────────────────────────────────
def _paths(form):
    """Turn each counterfactual into a preset profile and score it."""
    out = []
    for i, cf in enumerate(st.session_state.get("counterfactuals") or []):
        p, parts = dict(form), []
        for ch in cf.get("changes", []):
            label = (ch.get("label") or "").lower()
            if "ratio" in label:
                continue
            to = _num(ch.get("to_val", ch.get("to")))
            for kw, field in CF_FIELDS:
                if kw in label:
                    if field == "loan_term_years":
                        to = round(to / 12) if "month" in label else round(to)
                        parts.append(f"{to:g}-year term")
                    elif field == "loan_amount":
                        parts.append(f"limit RM {to:,.0f}" if is_card(form) else f"borrow RM {to:,.0f}")
                    elif field == "monthly_debt":
                        parts.append(f"debt RM {to:,.0f}")
                    else:
                        parts.append(f"income RM {to:,.0f}")
                    p[field] = to
                    break
        if not parts:
            continue
        p = _with_annuity(_clamp_profile(p))
        score, _, _, repay, appr_ok, _ = _score(p, form)
        out.append({"key": "ABC"[i] if i < 3 else str(i + 1), "profile": p, "score": score,
                    "ok": _passes(score, p, repay[1], appr_ok), "summary": _cap(", ".join(parts))})
    return out


# ── Offers ────────────────────────────────────────────────────
def _offers(profile, approved, loan_type, paths):
    amount = profile["loan_amount"]
    months = profile["loan_term_years"] * 12
    st.markdown(f'<div class="ln-h2">'
                f'{"Cards you could apply for" if is_card(profile) else f"Where you could borrow RM {amount:,.0f}"}'
                f'</div>', unsafe_allow_html=True)

    if is_card(profile):
        _card_offers(profile, approved)
        return
    if not approved:
        best = max(paths, key=lambda p: (p["ok"], p["score"]), default=None)
        if best and best["ok"]:
            st.markdown(f'<p class="ln-locked">Bank offers open once your result is Eligible. '
                        f'The quickest way there is path {best["key"]}.</p>', unsafe_allow_html=True)
            st.button(f'Try path {best["key"]}: {best["summary"]}', key="offers_try", type="tertiary",
                      on_click=_apply, args=(best["profile"],))
        else:
            st.markdown('<p class="ln-locked">Bank offers open once your result is Eligible. '
                        'Try the sliders above.</p>', unsafe_allow_html=True)
        return

    from loan_offers.loan_offers import load_rates, compare_offers
    rates = load_rates()
    offers = compare_offers(rates, loan_type, amount, months, profile["income"]) if not rates.empty else rates
    if offers.empty:
        st.markdown('<p class="ln-locked">No listed bank offers this amount and period. '
                    'Try a smaller amount or a longer period.</p>', unsafe_allow_html=True)
        return

    rows = []
    for r in offers.head(6).itertuples():
        src = (f'<a href="{html.escape(str(r.source_url))}" target="_blank" rel="noopener">Source</a>'
               if isinstance(r.source_url, str) and r.source_url.startswith("http") else "")
        rows.append(
            f'<tr><td><b>{html.escape(str(r.bank))}</b></td><td>{html.escape(str(r.product_name))}</td>'
            f'<td class="num">{r.rate_min_pct:.2f}% {html.escape(str(r.rate_type))}</td>'
            f'<td class="num"><b>RM {r.monthly_best:,.0f}</b></td>'
            f'<td class="num">RM {r.total_cost_best:,.0f}</td><td>{src}</td></tr>')
    checked = offers["checked_on"].dropna().max() if "checked_on" in offers else ""
    st.markdown(
        '<div class="ln-table-wrap"><table class="ln-table"><thead><tr>'
        '<th>Bank</th><th>Product</th><th class="num">Rate from</th><th class="num">Monthly</th>'
        '<th class="num">Total interest</th><th></th></tr></thead><tbody>'
        + "".join(rows) +
        f'</tbody></table></div><p class="ln-caption">Lowest advertised rates, checked {checked}. '
        'Your actual rate depends on the bank\'s own assessment.</p>',
        unsafe_allow_html=True,
    )


def _card_offers(profile, approved):
    """Entry-level card from each bank, from its product disclosure sheet."""
    if not approved:
        st.markdown('<p class="ln-locked">Card offers open once your result is Eligible. '
                    'Try the paths or the sliders above.</p>', unsafe_allow_html=True)
        return
    from loan_offers.loan_offers import CARD_SERVICE_TAX_RM, load_card_offers
    from model.card_policy import max_limit
    cards = load_card_offers()
    if cards.empty:
        st.markdown('<p class="ln-locked">Card offers are not loaded.</p>', unsafe_allow_html=True)
        return
    rate = lambda r: (f"{r.rate_prompt_pct:g}%" if r.rate_prompt_pct == r.rate_other_pct
                      else f"{r.rate_prompt_pct:g}% → {r.rate_other_pct:g}%")
    rows = "".join(
        f'<tr><td><b>{html.escape(r.bank)}</b></td><td>{html.escape(r.card)}{" (Islamic)" if r.islamic == "yes" else ""}</td>'
        f'<td class="num">{rate(r)}</td><td class="num"><b>RM {r.yearly_cost_rm:,.0f}</b></td>'
        f'<td>{html.escape(r.annual_fee_note)}</td><td>{html.escape(r.cash_advance_fee)}</td>'
        f'<td class="num">{html.escape(str(r.pds_date) or "not dated")}</td></tr>'
        for r in cards.itertuples())
    cap = max_limit(profile["income"])
    cap_txt = (f" At your income, BNM caps the limit each bank can give you at RM {cap:,.0f}." if cap else "")
    st.markdown(
        '<div class="ln-table-wrap"><table class="ln-table"><thead><tr>'
        '<th>Bank</th><th>Card</th><th class="num">Interest a year</th><th class="num">Yearly cost</th>'
        '<th>Annual fee</th><th>Cash advance fee</th><th class="num">PDS date</th></tr></thead><tbody>'
        + rows +
        f'</tbody></table></div><p class="ln-caption">Each bank\'s entry-level card, from its product disclosure '
        f'sheet. Interest applies only to what you don\'t pay in full by the due date: the lower rate is for paying '
        f'at least the minimum on time for 12 months, the higher one if you miss more than 2 payments in a year. '
        f'Yearly cost = annual fee + the RM {CARD_SERVICE_TAX_RM} government service tax every card pays.{cap_txt} '
        f'Banks may ask for a higher income than BNM\'s RM 24,000 a year; the sheets don\'t state it.</p>',
        unsafe_allow_html=True)


# ── State helpers ─────────────────────────────────────────────
def _sync_sliders(form, cfg):
    """Seed the sliders from the submitted application, and re-seed
    whenever a new application is submitted."""
    sig = tuple(sorted(form.items()))
    if st.session_state.get("sim_for") == sig:
        # Streamlit deletes a widget's value when its page is not shown, so
        # after visiting the advisor or recourse screen the slider keys are
        # gone. Put back where the applicant left them (or the application).
        saved = st.session_state.get("sim_saved") or {}
        missing = [k for k in SLIDER_FIELDS if k not in st.session_state]
        if missing:
            p = _clamp_profile({f: saved.get(k, form[f]) for k, f in SLIDER_FIELDS.items()})
            for k in missing:
                st.session_state[k] = p[SLIDER_FIELDS[k]]
        return
    min_amt, max_amt = cfg["amount_range"]
    min_m, max_m = cfg["tenure_range"]
    terms = ([form["loan_term_years"]] if is_card(form) else
             sorted(set([y for y in TERM_YEARS if min_m <= y * 12 <= max_m] + [form["loan_term_years"]])))
    st.session_state.sim_bounds = {
        "loan_amount": (int(min_amt), int(max_amt)),
        "terms": terms,
        "monthly_debt": (0, int(max(5_000, form["monthly_debt"] * 2))),
        "income": (500, int(max(20_000, form["income"] * 2))),
    }
    st.session_state.sim_for = sig
    _apply(form)


def _apply(profile):
    """Move the sliders to a profile (preset button / reset callback)."""
    p = _clamp_profile(profile)
    for key, field in SLIDER_FIELDS.items():
        st.session_state[key] = p[field]


def _clamp_profile(profile):
    """Snap values to slider steps and keep them inside slider bounds."""
    b = st.session_state.sim_bounds
    p = dict(profile)
    for field, step in (("loan_amount", 500), ("monthly_debt", 50), ("income", 100)):
        lo, hi = b[field]
        p[field] = int(min(hi, max(lo, round(p[field] / step) * step)))
    p["loan_term_years"] = min(b["terms"], key=lambda y: abs(y - p["loan_term_years"]))
    return p


def _what_if_profile(form):
    p = dict(form)
    for key, field in SLIDER_FIELDS.items():
        p[field] = st.session_state.get(key, form[field])
    return _with_annuity(p)


def _with_annuity(p):
    # Same estimate the applicant form gives the model: 5% of the limit for
    # a credit card, otherwise the flat amount ÷ months
    if is_card(p):
        p["loan_annuity"] = int(round(card_commitment(p["loan_amount"])))
    else:
        p["loan_annuity"] = int(p["loan_amount"] / (p["loan_term_years"] * 12))
    return p


def _differs(profile, form):
    return not _same(profile, form)


def _same(a, b):
    a, b = _clamp_profile(a), _clamp_profile(b)
    return all(a[f] == b[f] for f in SLIDER_FIELDS.values())


def _dsr(p):
    """Debt service ratio: all monthly repayments ÷ monthly income."""
    return (p["loan_annuity"] + p["monthly_debt"]) / max(p["income"], 1)


def _passes(score, p, repay_ok=True, appr_ok=None):
    """v1: approved = chance of approval on or above the line, the repayment model
    approves, AND repayments are within the DSR cap (and card rules).
    v2: the approval model's own decision (exact line), DSR and card rules only;
    the repayment assessment is advisory and never counts."""
    if appr_ok is None:
        appr_ok = score >= THRESHOLD
    if V2:
        repay_ok = True
    return (appr_ok and repay_ok and _dsr(p) <= DSR_LIMIT
            and all(r["ok"] for r in card_rules(p)))


def _pct(prob):
    return None if prob is None else round(float(prob) * 100)


def _cap(text):
    return text[:1].upper() + text[1:]


def _clamp(v):
    return max(0, min(100, v))


def _num(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).replace(",", "").replace("RM", "").strip())
    except ValueError:
        return 0.0


def _md_bold(text):
    """Escape text, keeping **bold** from the SHAP plain summary."""
    parts = html.escape(text or "").split("**")
    return "".join(f"<strong>{p}</strong>" if i % 2 else p for i, p in enumerate(parts))
