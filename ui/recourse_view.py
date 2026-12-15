# ============================================================
# ui/recourse_view.py — Screen 4: Counterfactual recourse
#
# Displays DiCE counterfactual options.
# Three diverse options because a single counterfactual may be
# infeasible for a given individual (Mothilal et al., 2020).
# ============================================================

import streamlit as st

def _title(head, sub):
    import html
    st.markdown(f'<div class="ln-hero"><div><h1 class="ln-headline">{html.escape(head)}</h1>'
                f'<p class="ln-sub">{html.escape(sub)}</p></div></div>', unsafe_allow_html=True)


def render(go_to):
    from ui.steps import step_nav
    from ui.theme import page_head
    head = page_head()
    with head:
        step_nav("recourse", go_to)
    # Below the title (added to head later): where the estimates come from
    from ui.outcome import data_note_html, data_note_kind
    st.markdown(data_note_html(data_note_kind()), unsafe_allow_html=True)

    prediction      = st.session_state.get("prediction", 0)
    counterfactuals = st.session_state.get("counterfactuals", [])
    recourse_needed = st.session_state.get("recourse_needed", True)
    v2 = st.session_state.get("model_version") == "v2"
    if v2:
        _render_v2(head, prediction, counterfactuals, recourse_needed, go_to)
        return

    if not recourse_needed:
        with head:
            _title("You're Eligible.",
                   "Your application clears the approval line and the affordability limit. No changes are needed.")
        st.success("Nothing to act on here: your profile already clears the model's approval line.")
        c_a, c_b = st.columns(2)
        with c_a:
            if st.button("Talk to the AI advisor", type="primary", width="stretch", key="rc_chat_ok"):
                go_to("chat")
        with c_b:
            if st.button("Back to result", width="stretch", key="rc_back_ok"):
                go_to("result")
        return

    if prediction == 0:
        with head:
            _title("Paths to maintain your approval.", "Your application looks good. Here are areas to sustain or improve.")
    else:
        with head:
            _title("Paths to approval.",
                   "Changes that would move your application towards approval, in ringgit. "
                   "The result screen scores each one with the model. Pick the path that fits your situation.")

    if not counterfactuals:
        st.info("No single realistic change to your loan amount, existing debt or income gets this "
                "application approved. The score is driven mostly by credit history, age and "
                "employment, which cannot change quickly. The advisor can talk you through longer-term steps.")
        if st.button("Ask the AI advisor", type="primary", width="stretch", key="rc_chat_none"):
            go_to("chat")
        return

    for i, cf in enumerate(counterfactuals):
        # First card highlighted as recommended
        with st.container(border=True):
            c_head, c_feas = st.columns([3, 1])
            with c_head:
                title = cf.get("label") or cf.get("badge") or f"Option {i + 1}"
                st.markdown(f"**{title}**")
                if i == 0:
                    st.caption("Recommended: the smallest change")
            with c_feas:
                feas = cf.get("feasibility", 50)
                if feas >= 70:   st.success(f"Feasibility: {feas}%")
                elif feas >= 45: st.warning(f"Feasibility: {feas}%")
                else:            st.error(f"Feasibility: {feas}%")

            # Changes table
            for ch in cf.get("changes", []):
                c1, c2, c3, c4 = st.columns([3, 1.5, 0.3, 1.5])
                from_value = _parse_display_number(ch.get("from_val", ch.get("from")))
                to_value = _parse_display_number(ch.get("to_val", ch.get("to")))
                label = ch.get("label", "")
                with c1: st.markdown(f"**{ch['label']}**")
                with c2: st.markdown(f":red[{_format_change_value(label, from_value)}]")
                with c3: st.markdown("→")
                with c4: st.markdown(f":green[{_format_change_value(label, to_value)}]")

            note = cf.get("note", "")
            if note:
                st.info(note)

    _render_offers_for_options(counterfactuals)

    st.divider()
    st.markdown(
        '<div class="disclaimer">'
        'These options are AI-generated hypothetical scenarios, not financial advice. '
        'Making these changes does not guarantee approval from any real lender. '
        'Consult a licensed financial advisor for personalised guidance. '
        'Research prototype using the Home Credit benchmark dataset.'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.expander("How were these options calculated?"):
        st.markdown("""
Generated using **DiCE (Diverse Counterfactual Explanations)** (Mothilal et al., 2020).

DiCE finds the smallest set of changes to your profile that would flip the model's decision to "approved".
Three diverse options are generated so at least one is likely feasible for your situation.

**Limitations (Karimi et al., 2021):**
- Model-based predictions, not causal guarantees
- Real lenders consider additional factors beyond this dataset
- Feasibility scores estimate change magnitude only
        """)

    c_a, c_b = st.columns(2)
    with c_a:
        if st.button("Talk to the AI advisor", type="primary", width="stretch", key="rc_chat"):
            go_to("chat")
    with c_b:
        if st.button("Back to result", width="stretch", key="rc_back"):
            go_to("result")


def _render_v2(head, prediction, counterfactuals, recourse_needed, go_to):
    """v2 (design spec): suggestions change only the loan amount or limit, existing
    debt or the term; each was re-scored with the frozen models before it is shown.
    Age, job tenure, employment type, education and dependants are never changed."""
    rep = st.session_state.get("repayment") or {}
    elevated = rep.get("category") == "Elevated"
    if not recourse_needed:
        with head:
            _title("You're Eligible.",
                   "Your application meets the requirements, and the repayment assessment is "
                   f"{rep.get('category', 'not elevated')}. No changes are needed.")
        c_a, c_b = st.columns(2)
        with c_a:
            if st.button("Talk to the AI advisor", type="primary", width="stretch", key="rc_chat_ok"):
                go_to("chat")
        with c_b:
            if st.button("Back to result", width="stretch", key="rc_back_ok"):
                go_to("result")
        return
    with head:
        if prediction == 0:
            _title("Ways to lower your repayment risk.",
                   "You meet the requirements, but the repayment assessment is Elevated. These changes lower it "
                   "and keep the result Eligible.")
        else:
            _title("Paths to an Eligible result.",
                   "Changes to what you control, in ringgit. Each one was re-scored with the models.")
    if not counterfactuals:
        if prediction == 0 and elevated:
            st.info("The main factors are circumstances that can't change right now. You can still apply; "
                    "a lender will make its own assessment.")
        else:
            st.info("No single change to your loan amount, existing debt or term makes this application Eligible "
                    "right now. The advisor can talk you through longer-term steps.")
        if st.button("Ask the AI advisor", type="primary", width="stretch", key="rc_chat_none"):
            go_to("chat")
        return
    for i, cf in enumerate(counterfactuals):
        with st.container(border=True):
            st.markdown(f"**{cf.get('badge') or f'Option {i + 1}'}**")
            if i == 0:
                st.caption("The smallest change")
            for ch in cf.get("changes", []):
                c1, c2, c3, c4 = st.columns([3, 1.5, 0.3, 1.5])
                label = ch.get("label", "")
                with c1: st.markdown(f"**{label}**")
                with c2: st.markdown(_format_change_value(label, _parse_display_number(ch.get("from_val", ch.get("from")))))
                with c3: st.markdown("→")
                with c4: st.markdown(f"**{_format_change_value(label, _parse_display_number(ch.get('to_val', ch.get('to'))))}**")
            if cf.get("note"):
                st.info(cf["note"])
            if any("term" in (ch.get("label") or "").lower() for ch in cf.get("changes", [])):
                st.caption("A shorter term raises the monthly repayment; the flat estimate has no interest, so "
                           "check the total cost with the bank.")
    _render_offers_for_options(counterfactuals)
    st.divider()
    st.markdown('<div class="disclaimer">These options are model-checked scenarios, not financial advice, and '
                'do not guarantee approval by any lender. Research prototype using Home Credit data.</div>',
                unsafe_allow_html=True)
    with st.expander("How were these options calculated?"):
        st.markdown("Each option changes one thing you control: the loan amount or credit limit, your existing "
                    "monthly debt, or a shorter term. Lendisi tries small steps first and keeps the first one "
                    "that works after re-scoring with the approval model, the repayment model, the DSR limit and "
                    "(for cards) BNM's rules. Your age, years employed, employment type, education and dependants "
                    "are never changed. Model-based checks, not causal guarantees (Karimi et al., 2021).")
    c_a, c_b = st.columns(2)
    with c_a:
        if st.button("Talk to the AI advisor", type="primary", width="stretch", key="rc_chat"):
            go_to("chat")
    with c_b:
        if st.button("Back to result", width="stretch", key="rc_back"):
            go_to("result")


def _render_offers_for_options(counterfactuals):
    """For options that change the loan amount, show which banks offer
    that smaller amount, so the recourse turns into a concrete next step."""
    form_data = st.session_state.get("form_data", {})
    if not form_data:
        return
    amounts = []
    for cf in counterfactuals:
        for ch in cf.get("changes", []):
            if "loan amount" in (ch.get("label") or "").lower():
                amount = _parse_display_number(ch.get("to_val", ch.get("to")))
                if amount > 0 and amount not in amounts:
                    amounts.append(amount)
    if not amounts:
        return

    from loan_offers.loan_offers import render_offer_comparison
    st.divider()
    st.markdown("##### Banks offering the smaller loan")
    for amount in amounts:
        st.caption(f"RM {amount:,.0f} over {form_data['loan_term_years'] * 12} months")
        render_offer_comparison(
            st.session_state.get("loan_type", "personal"),
            amount,
            form_data["loan_term_years"] * 12,
            form_data["income"],
        )


def _parse_display_number(value) -> float:
    """Convert numeric display values from the counterfactual payload safely."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).replace(",", "").strip()
    try:
        return float(text)
    except ValueError:
        return 0.0


def _format_change_value(label: str, value: float) -> str:
    """Format counterfactual values using a label-aware display style."""
    label_lower = (label or "").lower()

    if "credit score" in label_lower or "ext_source" in label_lower:
        return f"{value:.2f}"

    if any(token in label_lower for token in ["ratio", "gender", "employment", "education", "dependant"]):
        return f"{value:.2f}" if abs(value) < 10 else f"{value:,.0f}"

        if "year" in label_lower and "(rm)" not in label_lower:
            n = int(round(value))
        return f"{n} year" if n == 1 else f"{n} years"

    if "month" in label_lower and "(rm)" not in label_lower:
        n = int(round(value))
        return f"{n} month" if n == 1 else f"{n} months"

    if "issuer" in label_lower:
        return f"{value:,.0f}"

    return f"RM {value:,.0f}"