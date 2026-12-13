# ============================================================
# ui/applicant_form.py — Screen 2: Applicant input form
#
# Collects the applicant's profile and triggers the full pipeline:
#   predict() → explain_local() → generate_counterfactuals()
#   → log_prediction_fairness() → navigate to result screen
#
# DESIGN DECISIONS
#   - Plain English labels (not raw dataset column names)
#   - Loan term selector so the repayment estimate is meaningful
#   - Fields start empty (no example values) and nothing is checked until
#     the applicant presses the button: pressing Enter in a field only
#     confirms that field (an st.form would submit the whole page on Enter)
#   - "Try a sample profile" (ui/samples.py) fills the fields with a made-up
#     applicant for demos and testing; the fields stay editable
#   - Demo mode if model .pkl files are not yet present
# ============================================================

import streamlit as st

from loan_offers.loan_offers import render_loan_type_picker, render_offer_comparison


def render(go_to):
    """Renders the applicant profile input form."""
    if st.session_state.pop("applicant_loading", False):    # set by "Start my application"
        from ui.theme import loading_screen
        loading_screen("Opening your application form")

    # ── Step indicator ────────────────────────────────────────
    from ui.steps import step_nav
    from ui.theme import page_head
    with page_head():
        step_nav("profile", go_to)
        st.markdown(
            '<div class="ln-hero"><div>'
            '<h1 class="ln-headline">See where you stand before you apply</h1>'
            '<p class="ln-sub">Whether it\'s for a car, personal use, credit card, or business, we\'ll assess your '
            'application, explain the key factors behind the result, and show what could improve it.</p>'
            '<p class="ln-sub ln-sub-note">This is a simulated decision based on automated risk scoring, '
            'not an official bank assessment.</p>'
            '</div></div>',
            unsafe_allow_html=True,
        )
    # Sample profiles for demos and UAT (fills the form only; ui/samples.py)
    from ui.samples import picker as sample_picker
    sample_picker()
    st.markdown('<div class="ln-h2 ln-form-h">Loan type</div>', unsafe_allow_html=True)

    # ── Loan type ────────────────────────────────────────────
    # Outside the form so changing it immediately updates the
    # amount and term limits below.
    loan_type, loan_cfg = render_loan_type_picker()

    # Business financing has its own form and model (ui/msme_view.py)
    if loan_type == "msme":
        from ui.msme_view import render_form as render_msme_form
        render_msme_form(go_to, loan_cfg)
        return
    # Car financing: rules + repayment model (ui/car_view.py)
    if loan_type == "car":
        from ui.car_view import render_form as render_car_form
        render_car_form(go_to, loan_cfg)
        return
    min_amount, max_amount = loan_cfg["amount_range"]
    min_months, max_months = loan_cfg["tenure_range"]
    term_options = [y for y in [1, 2, 3, 4, 5, 7, 9, 10, 15, 20]
                    if min_months <= y * 12 <= max_months]

    # ── Form ─────────────────────────────────────────────────
    # st.form() batches the remaining inputs and only triggers a rerun on
    # submit. (Loan amount and term are above, outside the form.)
    # Re-opening the form (Profile step / Edit application) shows the
    # applicant's previous answers instead of the defaults.
    # A loaded sample profile (ui/samples.py) comes first, until the form is submitted.
    prev = st.session_state.get("form_prefill") or st.session_state.get("form_data") or {}

    def _prev(field, lo=None, hi=None):
        """The applicant's previous answer, or None (an empty field)."""
        v = prev.get(field)
        if v is None:
            return None
        try:
            v = int(v)
        except (TypeError, ValueError):
            return None
        if lo is not None:
            v = max(lo, v)
        if hi is not None:
            v = min(hi, v)
        return v

    def _prev_index(field, options):
        v = prev.get(field)
        return options.index(v) if v in options else None

    from model.card_policy import CARD_TYPE, card_commitment, policy as card_policy
    from model.predict import CREDIT_HISTORY_OPTIONS
    card = loan_type == CARD_TYPE
    pick = "Select…"
    EMPLOYMENT = ["Working", "Businessman", "Commercial associate", "State servant", "Pensioner", "Unemployed"]
    EDUCATION = ["Secondary / secondary special", "Higher education", "Incomplete higher",
                 "Lower secondary", "Academic degree"]

    # ── About you: money in and out, work and household ───────
    st.markdown('<div class="ln-h2 ln-form-h">About you</div>', unsafe_allow_html=True)
    col3, col4 = st.columns(2)
    with col3:
        income = st.number_input(
            "Monthly income (RM)", min_value=0, max_value=500_000, step=100,
            value=_prev("income", 0, 500_000), placeholder="e.g. 3,500",
            help="Your total monthly take-home (net) income from all sources: after tax, EPF and SOCSO. "
                 "In Malaysia, DSR is worked out on net income (Bank Negara Malaysia, Financial Stability "
                 "Review 1H 2024)."
        )
        monthly_debt = st.number_input(
            "Existing monthly debt payments (RM)", min_value=0, max_value=100_000, step=50,
            value=_prev("monthly_debt", 0, 100_000), placeholder="Enter 0 if none",
            help="Total of all existing monthly loan repayments, hire purchase, credit card minimum payments, etc."
        )
        card_issuers = 0
        if card:
            card_issuers = st.number_input(
                "Banks you already have a credit card with", min_value=0, max_value=20, step=1,
                value=_prev("card_issuers", 0, 20), placeholder="Enter 0 if none",
                help=("Count banks, not cards. BNM limits people earning RM 36,000 a year "
                      "or less to cards from 2 banks."),
            )
        employment_type = st.selectbox(
            "Employment type", options=EMPLOYMENT, index=_prev_index("employment_type", EMPLOYMENT),
            placeholder=pick, format_func=lambda x: "Self-employed" if x == "Businessman" else x,
        )
        years_employed = st.number_input(
            "Years in current employment", min_value=0, max_value=50, step=1,
            value=_prev("years_employed", 0, 50), placeholder="e.g. 3",
            help="Enter 0 if self-employed, recently started, or unemployed"
        )
        education = st.selectbox(
            "Highest education level", options=EDUCATION, index=_prev_index("education", EDUCATION),
            placeholder=pick,
        )
    with col4:
        age = st.number_input("Age (years)", min_value=18, max_value=80, step=1,
                              value=_prev("age", 18, 80), placeholder="e.g. 28")
        dependants = st.number_input(
            "Number of dependants", min_value=0, max_value=20, step=1,
            value=_prev("dependants", 0, 20), placeholder="Enter 0 if none",
            help="Children or family members financially dependent on you"
        )
        from model.model_version import is_v2
        if is_v2():
            # The v2 models use no credit-bureau information (closed specifications),
            # so the app does not ask a question it would not use.
            late_payments = None
        else:
            late_payments = st.selectbox(
                "Late payments on your CCRIS/CTOS report (last 12 months)",
                options=list(CREDIT_HISTORY_OPTIONS), index=_prev_index("late_payments", list(CREDIT_HISTORY_OPTIONS)),
                placeholder=pick, format_func=lambda k: CREDIT_HISTORY_OPTIONS[k][0],
                help="Self-reported. Lendisi cannot check your credit report, so this stands in for a credit bureau score.",
            )
        gender = st.selectbox(
            "Gender", options=["M", "F"], index=_prev_index("gender", ["M", "F"]), placeholder=pick,
            format_func=lambda x: "Male" if x == "M" else "Female",
            help=("Collected for AI fairness monitoring only. It is not used as a credit decision factor. "
                  "Supports the Fairness principle of the AICB AI Governance Framework."),
        )

    # ── Loan details: the estimate updates as soon as both are filled ──
    st.markdown(f'<div class="ln-h2 ln-form-h">{"Card details" if card else "Loan details"}</div>',
                unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        # Wide widget range, checked below: Streamlit would otherwise silently ignore an amount
        # outside the range while still showing it in the box
        loan_amount = st.number_input(
            "Credit limit requested (RM)" if card else "Loan amount requested (RM)",
            min_value=0, max_value=max_amount * 100, step=500 if card else 1_000,
            value=_prev("loan_amount"),
            placeholder=f"RM {min_amount:,} to {max_amount:,}",
            help=("The credit limit you want on the card" if card else "The total amount you wish to borrow")
        )
        from ui.theme import amount_in_range
        amount_ok = amount_in_range(loan_amount, min_amount, max_amount,
                                    "A credit limit" if card else "Personal financing")
        if card:
            loan_term_years = 0          # a card has no repayment term (see model/card_policy.py)
        else:
            loan_term_years = st.selectbox(
                "Loan term", options=term_options, index=_prev_index("loan_term_years", term_options),
                placeholder=pick, format_func=lambda x: f"{x} year{'s' if x > 1 else ''}",
                help="How long you plan to repay the loan"
            )
    estimated_monthly = None
    with col2:
        if not amount_ok:
            st.markdown(
                f'<div class="ln-repay ln-form-repay{" ln-card-repay" if card else ""}"><div>'
                f'{"Monthly commitment counted" if card else "Estimated monthly repayment"}</div>'
                f'<strong>RM —</strong><p class="ln-caption">Enter an amount from RM {min_amount:,} to '
                f'RM {max_amount:,} to see it.</p></div>', unsafe_allow_html=True)
        elif card and loan_amount:
            # One figure everywhere: 5% of the limit (DSR, both models, recourse)
            estimated_monthly = int(round(card_commitment(loan_amount)))
            pct = card_policy("commitment_pct")
            st.markdown(
                f'<div class="ln-repay ln-form-repay ln-card-repay"><div>Monthly commitment counted</div>'
                f'<strong>RM {estimated_monthly:,}</strong>'
                f'<p class="ln-caption">{pct:g}% of the RM {loan_amount:,} limit, the way the training data '
                f'records every credit card. BNM rule: if you earn RM {card_policy("low_income_ceiling") // 12:,} '
                f'a month or less, each bank can give at most {card_policy("max_limit_multiple")}x your monthly '
                f'income, and you can hold cards from at most {card_policy("max_issuers_low_income")} banks.</p></div>',
                unsafe_allow_html=True,
            )
        elif not card and loan_amount and loan_term_years:
            # Simple flat division (prototype — no interest rate applied).
            loan_term_months = loan_term_years * 12
            estimated_monthly = int(loan_amount / loan_term_months)
            st.markdown(
                f'<div class="ln-repay ln-form-repay"><div>Estimated monthly repayment</div>'
                f'<strong>RM {estimated_monthly:,}</strong>'
                f'<p class="ln-caption">RM {loan_amount:,} over {loan_term_months} months, flat, '
                f'no interest. Updates as you change the amount or term.</p></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="ln-repay ln-form-repay{" ln-card-repay" if card else ""}"><div>'
                f'{"Monthly commitment counted" if card else "Estimated monthly repayment"}</div>'
                f'<strong>RM —</strong><p class="ln-caption">'
                f'{"Enter the credit limit" if card else "Enter the amount and term"} to see it.</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        '<p class="ln-caption">Lendisi keeps only an anonymous record of each decision '
        '(no name, IC number, income or loan amount) to monitor fairness. '
        'Gender is collected only to check that the model treats groups fairly '
        '(AICB AI Governance Framework, Fairness principle) '
        'and is never used as a reason or a suggestion.</p>',
        unsafe_allow_html=True,
    )
    # Only this button runs the check (pressing Enter in a field does not)
    st.markdown('<div class="ln-form-gap"></div>', unsafe_allow_html=True)
    submitted = st.button("Check my application", type="primary", key="apply_submit")

    # ── On submit ─────────────────────────────────────────────
    if submitted:
        answers = {"Monthly income": income, "Existing monthly debt payments": monthly_debt,
                   "Employment type": employment_type, "Years in current employment": years_employed,
                   "Highest education level": education, "Age": age, "Number of dependants": dependants,
                   "Gender": gender,
                   ("Credit limit requested" if card else "Loan amount requested"): loan_amount}
        if not is_v2():
            answers["Late payments on your CCRIS/CTOS report"] = late_payments
        if card:
            answers["Banks you already have a credit card with"] = card_issuers
        else:
            answers["Loan term"] = loan_term_years
        missing = [k for k, v in answers.items() if v is None]
        if missing:
            st.error("Please fill in: " + ", ".join(missing) + ".")
            return
        if income == 0:
            st.error("Please enter your monthly income to continue.")
            return
        if not amount_ok:
            st.error(f"The {'credit limit' if card else 'loan amount'} must be from RM {min_amount:,} to "
                     f"RM {max_amount:,}. Please change it to continue.")
            return

        # The model was not trained on this loan type, so show bank
        # offers only and skip the AI decision.
        if not loan_cfg["scored"]:
            st.markdown("##### Bank offers for this loan")
            render_offer_comparison(loan_type, loan_amount, loan_term_years * 12, income)
            return

        # Store form data in session state so result/recourse/chat
        # screens can access it without re-collecting from the user
        st.session_state.app_kind = "personal"
        st.session_state.form_prefill = None      # the submitted answers take over from a sample
        st.session_state.msme_result = None
        st.session_state.car_result = None
        st.session_state.form_data = {
            "income":          income,
            "loan_amount":     loan_amount,
            "monthly_debt":    monthly_debt,   # existing debts
            "loan_annuity":    estimated_monthly,  # this loan's repayment
            "loan_term_years": loan_term_years,
            "age":             age,
            "years_employed":  years_employed,
            "dependants":      dependants,
            "employment_type": employment_type,
            "education":       education,
            "late_payments":   late_payments,
            "gender":          gender,
            "loan_type":       loan_type,
        }
        if card:
            st.session_state.form_data["card_issuers"] = int(card_issuers)

        with st.spinner("Running credit assessment…"):
            try:
                from model.predict import predict, load_model
                from explainability.shap_explainer import explain_local
                from explainability.dice_recourse import build_dice_explainer, generate_counterfactuals
                from fairness.fairness_evaluator import log_prediction_fairness

                # Step 1: Predict
                result = predict(st.session_state.form_data)
                v2 = result.get("model_version") == "v2"

                # Step 2: SHAP explanation of the main score. When the
                # approval model is trained, the score on screen is the
                # chance of approval, so SHAP explains that model.
                if v2:
                    shap_res = result["approval_shap"]
                elif result["has_approval_model"]:
                    shap_res = explain_local(result["approval_processed"], model="approval")
                else:
                    shap_res = explain_local(result["input_processed"])

                # Step 3: Counterfactuals / recourse suggestions.
                # Only needed when the model declines — the same decision
                # (and threshold) the result screen shows.
                recourse_needed = not result["approved"]

                if v2:
                    # v2 (design spec): only what the applicant controls (loan amount or
                    # limit, existing debt, term), each re-scored with the frozen models.
                    # Also offered when Eligible but the repayment assessment is Elevated.
                    from model.predict_v2 import suggestions
                    from explainability.dice_recourse import _card_options
                    recourse_needed = recourse_needed or result["repay_category"] == "Elevated"
                    if result["headline_reason"] == "card":
                        counterfactuals = _card_options(st.session_state.form_data)
                    elif recourse_needed:
                        counterfactuals = suggestions(st.session_state.form_data, result)
                    else:
                        counterfactuals = []
                elif recourse_needed:
                    model_bundle = load_model()
                    feature_info = {
                        "all_features": model_bundle["all_features"],
                        "cat_features": model_bundle["cat_features"],
                        "num_features": model_bundle["num_features"],
                    }
                    dice_data, dice_model = build_dice_explainer(
                        model_bundle["model"],
                        model_bundle["preprocessor"],
                        feature_info,
                    )
                    counterfactuals = generate_counterfactuals(
                        result["input_df"],
                        dice_data,
                        dice_model,
                        feature_info,
                        amounts=result["amounts"],
                        form_data=st.session_state.form_data,
                    )
                else:
                    counterfactuals = []

                # Step 4: Log for fairness monitoring
                log_prediction_fairness(
                    st.session_state.form_data,
                    int(result["prediction"]),
                    result["probability"],
                    result=result,
                )

                # Step 5: Store all outputs in session state
                st.session_state.prediction      = int(result["prediction"])
                st.session_state.approved        = result["approved"]
                # Main score: chance of approval (approval model)
                st.session_state.approval_prob   = result["approval_chance"]
                # Second check: repayment model
                st.session_state.repay_prob      = result["probability"]
                st.session_state.repay_ok        = True if v2 else result["model_approved"]
                # v2: the approval model's exact decision and the advisory repayment result
                st.session_state.approval_ok     = bool(result["approval_ok"])
                st.session_state.repayment       = result.get("repayment")
                st.session_state.model_version   = result.get("model_version", "v1")
                if card and not v2:     # one "it's a card" factor instead of term + product (v1 labels)
                    from model.card_policy import card_shap
                    shap_res["shap_values"] = card_shap(shap_res["shap_values"])
                    if shap_res.get("shap_values_prob"):
                        shap_res["shap_values_prob"] = card_shap(shap_res["shap_values_prob"])
                st.session_state.shap_values     = shap_res["shap_values"]
                st.session_state.shap_summary    = shap_res["plain_summary"]
                # Lets the result screen draw an additive waterfall when
                # SHAP is computed with model_output="probability"
                st.session_state.shap_base_value = shap_res.get("base_value")
                st.session_state.shap_points     = shap_res.get("shap_values_prob")
                st.session_state.counterfactuals = counterfactuals
                st.session_state.recourse_needed = recourse_needed
                # Whole decision (all three checks) for the AI advisor (guardrail CG2)
                from agents.decision_context import build_decision_context
                from model.predict import approval_line_points, repayment_line_points, DSR_LIMIT
                st.session_state.decision = build_decision_context(
                    st.session_state.form_data, result,
                    approval_line=round(approval_line_points(st.session_state.form_data.get("employment_type"),
                                                             st.session_state.form_data)),
                    repay_line=repayment_line_points(), dsr_limit=DSR_LIMIT)
                st.session_state.chat_history    = []   # reset chat for new run

                go_to("result")

            except FileNotFoundError:
                st.warning(
                    "Model files not found, so Lendisi is running in demo mode. "
                    "Download the .pkl files from Colab and place them in `model/`."
                )
                _load_demo_values()
                go_to("result")

            except Exception as e:
                st.error(f"Error running assessment: {e}")
                st.exception(e)   # shows full traceback for debugging



# ── Demo mode ─────────────────────────────────────────────────
def _load_demo_values():
    """
    Pre-computed representative values used when model .pkl files
    are not yet available. Lets the UI be demonstrated without training.
    """
    st.session_state.prediction    = 0          # rejected
    st.session_state.approved      = False
    st.session_state.approval_prob = 0.32
    # Probability-space SHAP values: 0.47 + sum(values) = 0.32
    st.session_state.shap_base_value = 0.47
    st.session_state.shap_points     = None
    st.session_state.shap_values   = [
        ("Debt-to-income ratio",  -0.11),
        ("Loan-to-income ratio",  -0.07),
        ("External credit score", -0.04),
        ("Monthly income",        +0.04),
        ("Years employed",        +0.03),
        ("Education level",       +0.01),
        ("Number of dependants",  -0.01),
    ]
    st.session_state.shap_summary = (
        "The biggest concern is your **debt-to-income ratio**, which significantly "
        "reduced your approval probability. Your **monthly income** is a positive factor."
    )
    st.session_state.counterfactuals = [
        {
            "label": "Option 1: Reduce monthly debt payments",
            "changes": [
                {"label": "Monthly debt payments (RM)", "from_val": 600, "to_val": 420}
            ],
            "feasibility": 75,
            "note": (
                "Reducing your monthly debt payments from RM 600 to RM 420 "
                "brings your debt-to-income ratio below the 30% threshold. "
                "Contact your lenders about restructuring existing loans."
            ),
        },
        {
            "label": "Option 2: Increase monthly income",
            "changes": [
                {"label": "Monthly income (RM)", "from_val": 3500, "to_val": 4800}
            ],
            "feasibility": 45,
            "note": (
                "If your income were RM 4,800/month, your current debt payments "
                "would fall within the acceptable range."
            ),
        },
        {
            "label": "Option 3: Request a smaller loan",
            "changes": [
                {"label": "Loan amount requested (RM)", "from_val": 20000, "to_val": 14000}
            ],
            "feasibility": 60,
            "note": (
                "Requesting RM 14,000 instead brings your loan-to-income ratio "
                "into the approved range. You can reapply for a top-up later."
            ),
        },
    ]
    st.session_state.chat_history = []