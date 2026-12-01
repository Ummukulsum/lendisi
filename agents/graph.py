# ============================================================
# agents/graph.py
#
# PURPOSE
#   Define and compile the LangGraph multi-agent graph.
#   This wires together the fairness monitoring agent and the
#   conversational recourse agent into a single executable pipeline.
#
# MAPS TO YOUR DOCUMENT
#   Objective 4  : LangGraph-based multi-agent orchestration
#   Section 1.5.1: "Multi-agent orchestration using LangGraph
#                   comprising two autonomous agents"
#   Section 2.2.6: LangGraph stateful directed graph architecture
#
# GRAPH STRUCTURE (updated 2026-11-10, guardrails + CAG)
#   START → input_guardrail ─(blocked)→ END
#         → intent_router ─(out of scope)→ END
#         → fairness_monitor → retriever (RAG, bank questions only)
#         → recourse_advisor → output_guardrail
#   output_guardrail ─(fails, first attempt)→ recourse_advisor (one retry)
#                    ─(fails again)→ template answer → END
#                    ─(passes)→ END
#   Rules: knowledge/guardrails_spec.md, code: agents/guardrails.py
#
#   Every time the user sends a message in the chat screen,
#   or every time a prediction is made, the full graph runs.
#   The fairness agent runs first, writes alerts to state,
#   then the recourse agent uses that enriched state to generate
#   its response.
#
# STATE SCHEMA
#   Typed dict (AgentState) that flows through the graph.
#   Each node reads from state and writes updated values back.
#   LangGraph manages state immutability between nodes.
# ============================================================

from typing import TypedDict, Optional, List, Dict, Any
from langgraph.graph import StateGraph, END

from agents.fairness_agent  import fairness_monitor_node
from agents import guardrails
from agents.intent_agent    import classify_intent, build_direct_response
from agents.recourse_agent  import recourse_advisor_node


# ── Agent state schema ────────────────────────────────────────
# Every field that any node reads or writes must be declared here.
# TypedDict gives you type hints without runtime enforcement.

class AgentState(TypedDict):
    # ── Prediction context ──────────────────────────────────
    form_data            : Dict[str, Any]   # raw user inputs from the form
    approved             : bool             # model decision
    approval_probability : float            # model approval probability (0–1)

    # ── Intent routing context ──────────────────────────────
    intent               : str
    intent_scope         : str
    intent_confidence    : float
    intent_reason        : str

    # ── Explainability context ──────────────────────────────
    # shap_values: list of dicts [{feature, shap_value, abs_shap}, ...]
    shap_values          : List[Dict]
    # counterfactuals: list of dicts from DiCE or rule-based fallback
    counterfactuals      : List[Dict]

    # ── Fairness context ─────────────────────────────────────
    # fairness_metrics: output of check_session_fairness()
    fairness_metrics     : Dict[str, Any]
    # fairness_log: full session prediction log
    fairness_log         : List[Dict]

    # ── Agent outputs ────────────────────────────────────────
    # Written by fairness_monitor_node
    fairness_alerts      : List[str]
    fairness_summary     : str

    # ── Chat context ─────────────────────────────────────────
    # user_message: the current message the user just sent
    user_message         : str
    # agent_response: written by recourse_advisor_node
    agent_response       : str
    # chat_history: full conversation history for context
    chat_history         : List[Dict[str, str]]

    # ── Decision context (CG2) ───────────────────────────────
    # All three checks + decline reasons (agents/decision_context.py)
    decision             : Dict[str, Any]

    # ── Guardrails ───────────────────────────────────────────
    n_user_messages      : int          # user messages before this one (IG3)
    input_blocked        : bool
    pii_redacted         : List[str]    # kinds of personal data removed (IG5)
    response_source      : str          # "llm" or "template"
    source_reason        : str          # why (storage/audit_log.REPLY_REASONS)
    source_error         : str          # AI error class, if the call failed
    attempts             : int          # 0 = first answer, 1 = the one retry
    guardrail_feedback   : str          # failed rule(s), for the retry prompt
    guardrail_violations : List[Dict]   # last output check result
    guardrail_events     : List[Dict]   # everything to write to guardrail_event
    rejected_answers     : List[Dict]   # LLM answers that failed a rule (evaluation only)
    refusal_response     : str

    # ── RAG ──────────────────────────────────────────────────
    retrieved            : List[Dict]   # PDS chunks for bank_product questions


def build_graph() -> Any:
    """
    Build and compile the LangGraph multi-agent graph.

    Graph structure:
        START → intent_router → fairness_monitor → recourse_advisor → END
        START → intent_router → END (for out-of-scope queries)

    Returns
    -------
    Compiled LangGraph app (callable with .invoke(state))
    """
    # Create the state graph using our AgentState schema
    graph = StateGraph(AgentState)

    # ── Add nodes ────────────────────────────────────────────
    # Each node is a Python function that takes state and returns
    # updated state. Nodes run sequentially in the order defined
    # by add_edge() calls below.

    graph.add_node("input_guardrail", input_guardrail_node)
    graph.add_node("intent_router", intent_router_node)
    graph.add_node("fairness_monitor", fairness_monitor_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("recourse_advisor", recourse_advisor_node)
    graph.add_node("output_guardrail", output_guardrail_node)

    # ── Define edges ─────────────────────────────────────────
    # Stage 1: input guardrails run before anything else. A blocked
    # message gets its fixed reply and never reaches the LLM.
    graph.add_conditional_edges(
        "input_guardrail",
        lambda state: "blocked" if state.get("input_blocked") else "ok",
        {"blocked": END, "ok": "intent_router"},
    )

    # The graph routes by intent next. Out-of-scope queries stop immediately (IG9).
    graph.add_conditional_edges(
        "intent_router",
        route_by_intent,
        {
            "out_of_scope": END,
            "in_scope": "fairness_monitor",
        },
    )

    # fairness_monitor → recourse_advisor → output_guardrail
    # Fairness alerts are computed BEFORE the recourse agent builds its
    # response, so it can mention any fairness issues.
    graph.add_edge("fairness_monitor", "retriever")
    graph.add_edge("retriever", "recourse_advisor")
    graph.add_edge("recourse_advisor", "output_guardrail")

    # Stage 3: output guardrails. One retry at most (attempts 0 → 1).
    graph.add_conditional_edges(
        "output_guardrail",
        route_after_output_check,
        {"retry": "recourse_advisor", "done": END},
    )

    graph.set_entry_point("input_guardrail")

    # Compile the graph into an executable runnable
    compiled = graph.compile()
    return compiled


def run_agent(
    user_message    : str,
    form_data       : dict,
    approved        : bool = None,
    probability     : float = None,
    shap_values     : list = None,
    counterfactuals : list = None,
    fairness_log    : list = None,
    chat_history    : list = None,
    prediction      : int = None,
    approval_prob   : float = None,
    decision        : dict = None,
    n_user_messages : int = None,
    log_events      : bool = True,
) -> dict:
    """
    Convenience wrapper — build the full state dict and run the graph.

    This is what ui/chat_screen.py calls on each user message.
    Returns the full updated state including agent_response and
    fairness_alerts.

    Parameters
    ----------
    user_message    : The message the user just typed
    form_data       : Dict of applicant inputs
    approved        : Bool from prediction result
    probability     : Approval probability float
    shap_values     : List of SHAP dicts from get_local_shap()
    counterfactuals : List of CF dicts from generate_counterfactuals()
    fairness_log    : Current session fairness log
    chat_history    : List of {role, content} dicts

    Returns
    -------
    Full updated AgentState dict
    """
    if approved is None and prediction is not None:
        approved = prediction == 0
    if probability is None and approval_prob is not None:
        probability = approval_prob
    if approved is None:
        approved = False
    if probability is None:
        probability = 0.0
    if shap_values is None:
        shap_values = []
    if counterfactuals is None:
        counterfactuals = []
    if fairness_log is None:
        fairness_log = []
    if chat_history is None:
        chat_history = []
    if decision is None:
        from agents.decision_context import fallback_decision
        decision = fallback_decision(approved, probability, form_data)
    if n_user_messages is None:
        n_user_messages = sum(1 for m in chat_history if m.get("role") == "user")

    # Compute the minimum running fairness context needed by the monitor.
    fairness_metrics = {
        "n_predictions": len(fairness_log),
    }

    # Build initial state
    initial_state: AgentState = {
        "form_data"            : form_data,
        "approved"             : approved,
        "approval_probability" : probability,
        "shap_values"          : shap_values,
        "counterfactuals"      : counterfactuals,
        "fairness_metrics"     : fairness_metrics,
        "fairness_log"         : fairness_log,
        "fairness_alerts"      : [],
        "fairness_summary"     : "",
        "user_message"         : user_message,
        "agent_response"       : "",
        "chat_history"         : chat_history,
        "decision"             : decision,
        "n_user_messages"      : n_user_messages,
        "input_blocked"        : False,
        "pii_redacted"         : [],
        "response_source"      : "",
        "source_reason"        : "",
        "source_error"         : "",
        "attempts"             : 0,
        "guardrail_feedback"   : "",
        "guardrail_violations" : [],
        "guardrail_events"     : [],
        "refusal_response"     : "",
        "intent"               : "",
        "intent_scope"         : "",
        "intent_confidence"    : 0.0,
        "intent_reason"        : "",
        "retrieved"            : [],
        "rejected_answers"     : [],
    }

    # Run the full graph
    result = agent_graph.invoke(initial_state)

    # Write guardrail triggers to the audit log (never the message text)
    if log_events and result.get("guardrail_events"):
        try:
            from storage import audit_log
            audit_log.log_guardrail_events(result["guardrail_events"], intent=result.get("intent", ""))
        except Exception:
            pass   # logging must never break the chat
    # Analyst-only record of AI-written vs standard wording (never shown to the applicant)
    if log_events and result.get("agent_response"):
        try:
            from storage import audit_log
            audit_log.log_advisor_reply(
                source=result.get("response_source") or "template",
                reason=result.get("source_reason") or "unknown",
                intent=result.get("intent", ""), attempts=result.get("attempts", 0),
                loan_type=(form_data or {}).get("loan_type"), error=result.get("source_error"))
        except Exception:
            pass
    return result


def intent_router_node(state: dict) -> dict:
    """Classify the incoming user question before any model call."""
    intent_result = classify_intent(
        state.get("user_message", ""),
        state.get("form_data", {}),
    )

    routed_state = {
        **state,
        "intent": intent_result["intent"],
        "intent_scope": intent_result["scope"],
        "intent_confidence": intent_result["confidence"],
        "intent_reason": intent_result["reason"],
        "refusal_response": intent_result["refusal_response"],
    }

    if intent_result["scope"] == "out_of_scope":
        routed_state["agent_response"] = intent_result["refusal_response"]
        routed_state["response_source"] = "template"
        routed_state["source_reason"] = "out_of_scope"
        routed_state["guardrail_events"] = state.get("guardrail_events", []) + [
            {"stage": "input", "guardrail_id": "IG9", "action": "blocked",
             "detail": intent_result["reason"][:200]}]

    return routed_state


def input_guardrail_node(state: dict) -> dict:
    """Stage 1: IG1-IG8 (agents/guardrails.check_input)."""
    check = guardrails.check_input(state.get("user_message", ""),
                                   state.get("n_user_messages", 0))
    events = state.get("guardrail_events", []) + check["events"]
    if check["blocked"]:
        return {**state, "input_blocked": True, "agent_response": check["reply"],
                "response_source": "template", "source_reason": "input_guardrail",
                "intent": "guardrail_" + check["rule"],
                "user_message": check["text"] or "", "pii_redacted": check["pii"],
                "guardrail_events": events}
    # The redacted text replaces the original from here on (IG5)
    return {**state, "input_blocked": False, "user_message": check["text"],
            "pii_redacted": check["pii"], "guardrail_events": events}


def retriever_node(state: dict) -> dict:
    """RAG: fetch PDS passages for questions about a lender's product."""
    intent = state.get("intent")
    if intent not in ("bank_product", "summary"):
        return {**state, "retrieved": []}
    try:
        from agents.retriever import retrieve, STRONG_MATCH
        # 'summary' is the catch-all intent: only add documents when a passage
        # matches strongly (e.g. "How does Rule 78 work?"), so ordinary
        # questions about the result do not pull in bank text.
        docs = retrieve(state.get("user_message", ""),
                        min_score=None if intent == "bank_product" else STRONG_MATCH,
                        applicant_type=(state.get("form_data") or {}).get("loan_type"))
    except Exception:
        docs = []
    return {**state, "retrieved": docs}


def _bank_names() -> list:
    try:
        import pandas as pd
        from loan_offers.loan_offers import RATES_PATH
        return pd.read_csv(RATES_PATH)["bank"].dropna().unique().tolist()
    except Exception:
        return []


def output_guardrail_node(state: dict) -> dict:
    """
    Stage 3: OG1-OG10 on LLM answers.
    First failure  → feedback + one retry.
    Second failure → deterministic template (always correct).
    """
    if state.get("response_source") != "llm":
        return {**state, "guardrail_violations": []}

    from agents.knowledge import core_numbers
    attempt = state.get("attempts", 0)
    violations = guardrails.check_output(state.get("agent_response", ""), state,
                                         extra_numbers=core_numbers(),
                                         bank_names=_bank_names())
    events = list(state.get("guardrail_events", []))
    if not violations:
        return {**state, "guardrail_violations": []}

    rejected = state.get("rejected_answers", []) + [{
        "attempt": attempt, "answer": state.get("agent_response", ""),
        "violations": "; ".join(f"{v['rule']}: {v['detail']}" for v in violations)}]
    state = {**state, "rejected_answers": rejected}
    if attempt == 0:
        events += guardrails.output_events(violations, attempt, "retried")
        feedback = " ".join(v["feedback"] for v in violations)
        return {**state, "attempts": 1, "guardrail_feedback": feedback,
                "guardrail_violations": violations, "guardrail_events": events}

    events += guardrails.output_events(violations, attempt, "replaced")
    intent_result = {"intent": state.get("intent", "summary"),
                     "scope": state.get("intent_scope", "in_scope")}
    return {**state, "agent_response": build_direct_response(intent_result, state),
            "response_source": "template", "source_reason": "replaced", "guardrail_violations": violations,
            "guardrail_events": events}


def route_after_output_check(state: dict) -> str:
    """Retry once when the first LLM answer failed a rule."""
    if state.get("guardrail_violations") and state.get("response_source") == "llm" \
            and state.get("attempts", 0) == 1:
        return "retry"
    return "done"


def route_by_intent(state: dict) -> str:
    """Return the next graph branch based on intent scope."""
    return "out_of_scope" if state.get("intent_scope") == "out_of_scope" else "in_scope"


# Module-level compiled graph instance.
# Import and call this from Streamlit screens:
#   from agents.graph import agent_graph
#   result = agent_graph.invoke(state)
agent_graph = build_graph()
