# ============================================================
# agents/intent_agent.py
#
# PURPOSE
#   Lightweight intent and scope classification for the Lendisi
#   AI advisor.
#
# GOALS
#   - Detect whether the user is asking about their application
#   - Route unrelated questions away from the LLM
#   - Provide direct refusal and intent-specific fallback templates
#   - Keep classification fast and dependency-free
# ============================================================

from typing import Any, Dict, List, TypedDict
import re


class IntentResult(TypedDict):
    intent: str
    scope: str
    confidence: float
    reason: str
    refusal_response: str


REFUSAL_RESPONSE = (
    "Unfortunately that's not under my expertise, but if you have doubts "
    "regarding your application, I can answer those."
)


_GREETING_RE = re.compile(r"^\s*(hi|hello|hey|greetings|good\s+(morning|afternoon|evening))\b", re.I)
_THANKS_RE = re.compile(r"\b(thanks|thank you|thx|appreciate it)\b", re.I)

_APPLICATION_TERMS = {
    "application", "loan", "credit", "approval", "approved", "rejected",
    "reject", "eligibility", "recourse", "fairness", "bias", "income",
    "debt", "probability", "shap", "counterfactual", "model", "score",
    "reason", "why", "result", "recourse", "advisor", "application",
    # Lendisi concepts the CAG knowledge can answer (added 2026-11-10)
    "apply", "reapply", "lendisi", "dsr", "affordability", "repayment", "instalment",
    "borrow", "decline", "declined", "approval line", "factor", "option", "ccris", "ctos",
    "akpk", "flat rate", "effective rate", "bank offer", "interest rate",
    # Lender products, answered from the PDS documents (RAG)
    "bank", "lender", "maybank", "cimb", "aeon", "boost", "fee", "fees", "charge",
    "stamp duty", "settlement", "takaful", "insurance", "profit rate", "financing",
    "hire purchase", "car loan", "pds", "product disclosure", "salary deduction",
    # Business (MSME) financing
    "business", "msme", "sme", "company", "dscr", "cover", "profit", "revenue", "liabilities",
    "assets", "ratio", "margin", "failure", "bankrupt", "cash flow", "inventory", "capital",
}

_OUT_OF_SCOPE_TERMS = {
    "weather", "joke", "movie", "music", "game", "recipe", "travel",
    "sports", "politics", "health", "doctor", "lawyer", "coding", "python",
    "resume", "cv", "homework", "essay", "assignment", "shopping",
}

_INTENT_KEYWORDS = {
    "approval_reason": {
        "why", "reason", "explain", "what happened", "why was", "why am i",
        "rejected", "approved", "denied", "declined", "decision", "outcome",
        "approval probability", "chance", "probability",
    },
    "recourse": {
        "what should i change", "what can i change", "what needs to change",
        "what needs to be changed", "what do i need to change", "what to change",
        "how do i improve", "how can i improve", "improve", "better", "recourse",
        "options", "option", "easiest", "smallest change", "path", "achieve",
        "increase income", "reduce debt", "lower loan", "loan amount", "next step",
        "what should i do", "what can i do",
    },
    "fairness": {
        "fair", "fairness", "bias", "biased", "discrimination", "discriminated",
        "gender", "female", "male", "equal", "equality", "dir", "equalised odds",
    },
    "bank_product": {
        "maybank", "cimb", "aeon", "boost", "bank's", "lender", "fee", "fees", "charge", "charges",
        "stamp duty", "processing fee", "early settlement", "settle early", "settle my", "takaful",
        "insurance", "profit rate", "interest rate", "late payment charge", "late payment interest",
        "penalty", "pds", "product disclosure", "hire purchase", "car loan", "tawarruq",
        "salary deduction", "civil servant", "government employee", "rule 78", "rebate", "ibra",
        "guarantor", "collateral", "tenure",
    },
    "summary": {
        "explain my result", "summarize", "summary", "what does this mean",
        "how am i doing", "overview", "plain english", "interpret", "meaning",
    },
}


def classify_intent(user_message: str, form_data: Dict[str, Any] | None = None) -> IntentResult:
    """
    Classify the user's question into a small set of advisor intents.

    Returns a scope flag so the graph can route unrelated questions away
    from the LLM before any model call happens.
    """
    text = _normalise(user_message)

    if not text:
        return _result(
            intent="summary",
            scope="in_scope",
            confidence=0.0,
            reason="Empty message",
        )

    if _GREETING_RE.search(text):
        return _result("greeting", "in_scope", 0.98, "Greeting detected")

    if _THANKS_RE.search(text) and len(text.split()) <= 8:
        return _result("thanks", "in_scope", 0.96, "Thanks detected")

    app_score = _term_score(text, _APPLICATION_TERMS)
    unrelated_score = _term_score(text, _OUT_OF_SCOPE_TERMS)

    best_intent, best_score = _best_intent(text)

    if app_score == 0 and unrelated_score > 0:
        return _result(
            intent="out_of_scope",
            scope="out_of_scope",
            confidence=min(0.99, 0.70 + unrelated_score * 0.05),
            reason="Unrelated topic detected",
        )

    if app_score == 0 and best_score == 0:
        return _result(
            intent="out_of_scope",
            scope="out_of_scope",
            confidence=0.55,
            reason="No application-related terms detected",
        )

    if best_score == 0:
        best_intent = "summary"
        best_score = 1

    confidence = min(0.99, 0.50 + best_score * 0.10 + app_score * 0.05)
    return _result(
        intent=best_intent,
        scope="in_scope",
        confidence=confidence,
        reason=f"Matched intent '{best_intent}'",
    )


def should_bypass_llm(intent: str) -> bool:
    """Return True for intents that should always use a template response."""
    return intent in {"out_of_scope", "greeting", "thanks"}


def build_direct_response(intent_result: IntentResult, state: Dict[str, Any]) -> str:
    """Return an intent-specific template response without calling an LLM."""
    intent = intent_result.get("intent", "summary")

    if intent == "out_of_scope":
        return REFUSAL_RESPONSE
    if intent == "greeting":
        return (
            "I can help with your Lendisi result, the fairness checks, or your paths to approval. "
            "Ask me why your application was approved or declined, or what to change next."
        )
    if intent == "thanks":
        return (
            "You're welcome. If you'd like, I can explain your result, the recourse options, "
            "or any fairness notes tied to your application."
        )

    from agents.decision_context import decision_sentence, fallback_decision

    approved = state.get("approved", False)
    probability = float(state.get("approval_probability", 0.0) or 0.0)
    decision = state.get("decision") or fallback_decision(approved, probability, state.get("form_data"))
    outcome_text = decision_sentence(decision)
    shap_values = state.get("shap_values", []) or []
    counterfactuals = state.get("counterfactuals", []) or []
    fairness_summary = state.get("fairness_summary", "") or ""
    fairness_alerts = state.get("fairness_alerts", []) or []

    msme = decision.get("kind") == "msme"
    top_features = _top_shap_features(shap_values, limit=2,
                                      helped_first=bool(decision.get("approved", approved)),
                                      msme=msme)
    top_changes = _top_counterfactual_summary(counterfactuals)

    if intent == "approval_reason":
        if msme and not decision.get("approved") and decision.get("health_ok"):
            # Check 1 passed: the ratios did not cause this decline, so do not blame them.
            drivers = (f"The failure-risk check passed ({decision.get('risk_pct')}% against a limit of "
                       f"{decision.get('limit_pct')}%), so the business itself looks sound; the decline "
                       "comes only from the loan repayments being too large for the operating profit. ")
        elif msme:
            drivers = (f"The ratios that moved the failure risk most were {'; '.join(top_features)}. "
                       if top_features else "")
        else:
            drivers = (f"The strongest factors in the score were {'; '.join(top_features)}. "
                       if top_features else "")
        next_step = ("If you want, I can also tell you the most realistic next change to make."
                     if not approved else "I can also explain what each factor means.")
        return f"{outcome_text} {drivers}{next_step}"

    if intent == "recourse":
        if top_changes:
            return (
                f"The most practical next step is {top_changes}. "
                "If you want, I can also explain why that change matters and how feasible it is."
            )
        if top_features:
            return (
                f"No single realistic change was found that clears all the checks. "
                f"The most important factors are {', '.join(top_features)}. "
                "Longer-term steps are paying every bill on time for 12 months and reducing total debt."
            )
        return (
            "The model did not return a clear recourse path, but I can still help interpret your result "
            "and suggest general ways to strengthen the application."
        )

    if intent == "bank_product":
        docs = state.get("retrieved", []) or []
        if not docs:
            return ("The product disclosure sheets Lendisi has don't cover that. "
                    "Please check the lender's own product disclosure sheet or ask the lender directly.")
        top = docs[0]
        from agents.retriever import best_excerpt
        excerpt = best_excerpt(state.get("user_message", ""), top["text"])
        name = top["product"] if top["product"].startswith(top["provider"]) else f'{top["provider"]} {top["product"]}'
        return (f'Here is what the {name} product disclosure sheet says: '
                f'"{excerpt}…" [1]. ' "These are the lender's published terms, not a personal offer.")

    if intent == "fairness":
        if fairness_alerts:
            return (
                f"Fairness monitoring raised {len(fairness_alerts)} alert(s). "
                f"{fairness_summary or fairness_alerts[0]}"
            )
        if fairness_summary:
            return fairness_summary
        return "No fairness alerts are available for this session yet."

    # summary / default in-scope template
    if top_features:
        feature_text = "; ".join(top_features)
        if msme and not decision.get("approved") and decision.get("health_ok"):
            return (f"{outcome_text} The failure-risk check passed, so the business itself looks sound; "
                    "the decline is about the loan size relative to operating profit.")
        if msme:
            return f"{outcome_text} The ratios that moved the failure risk most were {feature_text}."
        return f"{outcome_text} The main factors in the score were {feature_text}."
    return (
        f"{outcome_text} "
        "I can explain the decision, the fairness checks, or the next steps to improve your profile."
    )


def _best_intent(text: str) -> tuple[str, int]:
    best_intent = "summary"
    best_score = 0

    for intent, keywords in _INTENT_KEYWORDS.items():
        score = _term_score(text, keywords)
        if score > best_score:
            best_intent = intent
            best_score = score

    if best_score == 0 and any(word in text for word in ("how", "what", "explain", "meaning")):
        return "summary", 1

    return best_intent, best_score


def _term_score(text: str, keywords: set[str]) -> int:
    score = 0
    for keyword in keywords:
        if keyword in text:
            score += 1
    return score


def _top_shap_features(shap_values: List[Any], limit: int = 2, helped_first: bool = False,
                       msme: bool = False) -> List[str]:
    features: List[str] = []
    normalised = []
    for item in shap_values:
        if isinstance(item, dict):
            feature = item.get("feature") or item.get("label") or "Unknown"
            value = item.get("shap_value", item.get("value", 0))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            feature, value = item[0], item[1]
        else:
            continue
        normalised.append((str(feature), float(value)))

    positive = [item for item in normalised if item[1] > 0]
    negative = [item for item in normalised if item[1] < 0]
    hurt = sorted(negative, key=lambda item: item[1])
    helped = sorted(positive, key=lambda item: item[1], reverse=True)
    ranked = helped + hurt if helped_first else hurt + helped

    for feature, value in ranked[:limit]:
        if msme:   # MSME SHAP explains failure risk: negative value = raised the risk
            direction = "lowered your failure risk" if value > 0 else "raised your failure risk"
        else:
            direction = ("helped" if value > 0 else "hurt") + " your score"
        features.append(f"{feature} ({direction})")
    return features


def _top_counterfactual_summary(counterfactuals: List[Any]) -> str:
    if not counterfactuals:
        return ""

    first = counterfactuals[0]
    if not isinstance(first, dict):
        return ""

    title = first.get("label") or first.get("badge") or "Option 1"
    changes = first.get("changes", []) or []
    if not changes:
        return title

    change = changes[0]
    field = change.get("label", "a key input")
    from_value = change.get("from_val", change.get("from", "?"))
    to_value = change.get("to_val", change.get("to", "?"))
    return f"{title}: change {field} from {from_value} to {to_value}"


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _result(intent: str, scope: str, confidence: float, reason: str) -> IntentResult:
    return {
        "intent": intent,
        "scope": scope,
        "confidence": round(confidence, 2),
        "reason": reason,
        "refusal_response": REFUSAL_RESPONSE,
    }