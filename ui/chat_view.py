# ============================================================
# ui/chat_view.py — Screen 5: Conversational recourse agent
#
# LangGraph-powered chat. Connects to agents/graph.py.
#
# HOW CHAT WORKS IN STREAMLIT:
# Streamlit reruns the full script on every interaction.
# We replay st.session_state.chat_history on each rerun
# to show the full conversation. New messages trigger a
# run_agents() call, then st.rerun() to display the response.
#
# GUARDRAILS (2026-11-10, knowledge/guardrails_spec.md)
#   - Every message goes through agents/guardrails.py inside the graph.
#   - IG3: after 20 user messages the input box is replaced by a
#     "Start new chat" button (the result is kept).
#   - IG5: personal details are removed before the message is stored
#     in chat_history or sent to the LLM.
# ============================================================

import streamlit as st

from agents.guardrails import MAX_USER_MESSAGES, PII_NOTICE

def render(go_to, new_application=None):
    from ui.steps import step_nav
    from ui.theme import page_head
    with page_head():
        step_nav("advisor", go_to)
        st.markdown(
            '<div class="ln-hero"><div><h1 class="ln-headline">Ask about your result</h1>'
            '<p class="ln-sub">This is powered by gpt-oss-20b via Groq (cloud) / Ollama (local) · '
            'It is in English only · Please use this for your guidance only and not as financial or legal '
            'advice. Your questions are sent to Groq to write the answer but all personal details are '
            'redacted.</p>'
            '</div></div>',
            unsafe_allow_html=True
        )

    # ---- Opening message on first visit ----
    if len(st.session_state.chat_history) == 0:
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": _build_opening()
        })

    # ---- Display history ----
    for msg in st.session_state.chat_history:
        from ui.theme import ICON
        import os as _os
        bot = ICON if _os.path.exists(ICON) else ":material/smart_toy:"
        avatar = bot if msg["role"] == "assistant" else ":material/person:"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])

    # ---- Suggested questions (only on first message) ----
    if len(st.session_state.chat_history) == 1:
        st.markdown("**Try asking:**")
        dec = st.session_state.get("decision") or {}
        approved_now = dec.get("approved", st.session_state.get("approved", False))
        if dec.get("kind") == "car":
            suggestions = [
                "Why did I get this result?",
                "Which path is easiest for me?" if dec.get("outcome") != "likely" else "How much car can I afford?",
                "What is EIR and how is it different from a flat rate?",
                "What should I do if the bank says no?",
            ]
        elif approved_now:
            suggestions = [
                "Explain my result in plain English",
                "What helped my score the most?",
                "Is there an early settlement fee?",
                "Is the model fair to people like me?",
            ]
        else:
            suggestions = [
                "Why am I not eligible?",
                "Which option is easiest to achieve?",
                "What can I do this month to improve my chances?",
                "Is the model fair to people like me?",
            ]
        cols = st.columns(2)
        for i, s in enumerate(suggestions):
            with cols[i % 2]:
                if st.button(s, key=f"sug_{i}", width="stretch"):
                    _handle_message(s)
                    st.rerun()

    # ---- Chat input (IG3: limited to MAX_USER_MESSAGES per chat) ----
    n_user = sum(1 for m in st.session_state.chat_history if m["role"] == "user")
    if n_user >= MAX_USER_MESSAGES:
        st.info(f"This chat has reached its {MAX_USER_MESSAGES}-message limit. "
                "Please start a new chat to keep going. Your result is kept.")
        if st.button("Start new chat", type="primary", key="new_chat_limit"):
            _new_chat()
            st.rerun()
    else:
        user_input = st.chat_input("Ask a question about your result…")
        if user_input:
            _handle_message(user_input)
            st.rerun()

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Back to recourse options", width="stretch", key="chat_back"):
            kind = st.session_state.get("app_kind")
            go_to(f"{kind}_result" if kind in ("msme", "car") else "recourse")
    with c2:
        if st.button("Start new chat", width="stretch", key="chat_new"):
            _new_chat()
            st.rerun()
    # A separate, lower level: this one clears the application, not just the chat.
    # It sits in the pinned bottom bar (st.bottom, where st.chat_input lives), under the chat box.
    bottom = getattr(st, "bottom", None) or st.container()
    with bottom:
        _, mid, _ = st.columns([1, 1, 1])
        with mid:
            if st.button("Start new application", type="primary", width="stretch", key="chat_new_app"):
                if new_application:
                    new_application()
                else:
                    go_to("form")

# ============================================================
# HELPERS
# ============================================================
def _new_chat():
    """Clear the conversation but keep the applicant's result."""
    st.session_state.chat_history = []
    st.session_state.pii_notice_shown = False


def _handle_message(user_input: str):
    """Run the guarded agent graph, then store the (redacted) turn."""
    history = st.session_state.chat_history
    stored_message = user_input
    try:
        from agents.graph import run_agent
        result   = run_agent(
            form_data       = st.session_state.get("form_data", {}),
            approved        = st.session_state.get("approved", False),
            probability     = st.session_state.get("approval_prob", 0.0),
            shap_values     = st.session_state.get("shap_values", []),
            counterfactuals = st.session_state.get("counterfactuals", []),
            fairness_log    = st.session_state.get("fairness_log", []),
            decision        = st.session_state.get("decision") or None,
            user_message    = user_input,
            chat_history    = history,
            n_user_messages = sum(1 for m in history if m["role"] == "user"),
        )
        response = result.get("agent_response") or "I couldn't generate a response. Please try again."
        # RAG: list the documents the answer was built from (not written by the LLM)
        if result.get("retrieved"):
            from agents.retriever import sources_line
            response += "\n\n_" + sources_line(result["retrieved"]) + "_"
        # IG5: keep only the redacted text, never the personal details
        if result.get("pii_redacted"):
            stored_message = result.get("user_message") or "[message removed]"
            if not st.session_state.get("pii_notice_shown"):
                response = f"_{PII_NOTICE}_\n\n{response}"
                st.session_state.pii_notice_shown = True
        # IG2: an over-long message is not kept in the history either
        if result.get("intent") == "guardrail_IG2":
            stored_message = user_input[:80] + "…"
    except Exception as e:
        response = (
            f"Error: {str(e)[:120]}. "
            "Check GROQ_API_KEY in .streamlit/secrets.toml "
            "or ensure Ollama is running locally."
        )
    history.append({"role": "user", "content": stored_message})
    history.append({"role": "assistant", "content": response})

def _build_opening() -> str:
    """Contextualised first message, built from the full decision."""
    from agents.decision_context import decision_sentence, fallback_decision

    decision = st.session_state.get("decision") or fallback_decision(
        st.session_state.get("approved", False),
        st.session_state.get("approval_prob", 0.0) or 0.0,
        st.session_state.get("form_data", {}))
    shap_values = st.session_state.get("shap_values", []) or []
    cfs         = st.session_state.get("counterfactuals", []) or []
    negatives   = [f for f, v in shap_values if v < 0]
    positives   = [f for f, v in shap_values if v > 0]

    text = decision_sentence(decision) + "\n\n"
    if decision.get("kind") == "car":
        return text + ("I can explain each rule, your repayment risk, the paths, how much car fits your budget, "
                       "how hire purchase works under the 2026 rules, or what to do if a bank says no. I can't "
                       "recommend a car or a bank, or predict a particular bank's decision. What would you like "
                       "to know?")
    if decision.get("approved"):
        top_pos = positives[0] if positives else "your financial profile"
        text += (f"The strongest positive factor in your score is **{top_pos.lower()}**. "
                 "I can explain what contributed to this result. What would you like to know?")
    else:
        top_neg = negatives[0] if negatives else "your financial profile"
        if cfs:
            paths = "path" if len(cfs) == 1 else "paths"
            offer = (f"I can explain the {len(cfs)} {paths} to approval, what each change means, "
                     "or the fairness checks.")
        else:
            offer = ("No single realistic change clears all three checks. I can explain "
                     "longer-term steps or the fairness checks.")
        text += (f"The factor working against your score the most is **{top_neg.lower()}**. "
                 f"{offer} What would you like to know?")
    return text
