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
    # Credit cards
    "credit card", "card", "credit limit", "bnm rule", "issuer", "minimum payment",
    # Car financing (hire purchase)
    "car", "vehicle", "deposit", "down payment", "eir", "rule of 78", "reducing balance", "tenure",
    "eligible", "borderline", "unlikely", "afford", "hire-purchase",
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
        "guarantor", "collateral", "tenure", "annual fee", "cash advance", "finance charge",
        "rhb", "public bank", "public islamic", "hong leong", "hlb", "bsn",
    },
    "hp_terms": {
        "eir", "effective interest", "effective rate", "flat rate", "reducing balance", "rule of 78",
        "rule 78", "early settlement", "settle early", "settle the loan early", "new law", "hire-purchase act",
        "hire purchase act", "amendment", "deposit", "down payment", "how does hire purchase",
        "what is hire purchase", "interest cap", "rate cap",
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

    # Narrow car advisor: never pick a car, brand or bank, never predict a bank
    if _NOT_ADVICE_RE.search(text):
        return _result("not_advice", "in_scope", 0.9, "Asked for a recommendation or a bank's decision")
    if any(p in text for p in _BANK_SAID_NO):
        return _result("bank_said_no", "in_scope", 0.9, "The bank said no")
    # General hire-purchase questions go to the knowledge base, not the bank documents,
    # unless they name a bank or a bank-specific charge.
    if best_intent == "bank_product" and _term_score(text, _INTENT_KEYWORDS["hp_terms"]) \
            and not _term_score(text, _BANK_SPECIFIC):
        best_intent = "hp_terms"

    confidence = min(0.99, 0.50 + best_score * 0.10 + app_score * 0.05)
    return _result(
        intent=best_intent,
        scope="in_scope",
        confidence=confidence,
        reason=f"Matched intent '{best_intent}'",
    )


_NOT_ADVICE_RE = re.compile(
    r"\b(which|what)\s+(car|cars|brand|model|bank|banks|lender|lenders)\b[^?.]{0,40}"
    r"\b(should|best|recommend|cheapest|choose|pick|go\s+for|buy)\b"
    r"|\b(recommend|suggest)\s+(a|me\s+a|any)?\s*(car|brand|bank|lender)\b"
    r"|\b(will|would)\s+(the\s+)?(bank|banks|lender|maybank|cimb|public\s+bank|rhb|hong\s+leong|ambank|"
    r"bank\s+islam|aeon|bsn)\s+(approve|accept|give\s+me|lend)\b"
    r"|\bshould\s+i\s+(buy|get|choose)\s+(a|an|the)?\s*(proton|perodua|honda|toyota|myvi|axia|bezza|saga|"
    r"x50|city|civic|vios|byd|nissan|mazda)\b", re.I)
_BANK_SAID_NO = ("bank said no", "bank says no", "bank rejected", "bank declined", "bank turned me down",
                 "rejected by the bank", "declined by the bank", "bank refused", "bank reject",
                 "the bank didn't approve", "bank did not approve")
_BANK_SPECIFIC = {"maybank", "cimb", "aeon", "boost", "public bank", "rhb", "hong leong", "ambank", "hlb",
                  "bank islam", "bsn", "fee", "fees", "charge", "pds", "product disclosure", "takaful",
                  "insurance", "stamp duty", "processing", "bank's"}


def should_bypass_llm(intent: str) -> bool:
    """Return True for intents that should always use a template response."""
    return intent in {"out_of_scope", "greeting", "thanks", "not_advice"}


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
    car = decision.get("kind") == "car"
    top_features = _top_shap_features(shap_values, limit=2,
                                      helped_first=bool(decision.get("approved", approved)),
                                      msme=msme, car=car, v2=decision.get("model_version") == "v2")
    top_changes = _top_counterfactual_summary(counterfactuals)

    if intent == "not_advice":
        return _not_advice_reply(decision)
    if intent == "bank_said_no":
        return _bank_said_no_reply(decision)
    if intent == "hp_terms":
        return HP_TERMS_REPLY
    if car:
        return _car_template(intent, decision, counterfactuals, top_features, outcome_text)

    if intent == "approval_reason":
        if msme and not decision.get("approved") and decision.get("health_ok"):
            # Check 1 passed: the ratios did not cause this decline, so do not blame them.
            drivers = (f"The failure-risk check passed ({decision.get('risk_pct')}% against a limit of "
                       f"{decision.get('limit_pct')}%), so the business itself looks sound; the decline "
                       "comes only from the loan repayments being too large for the operating profit. ")
        elif msme:
            drivers = (f"The ratios that moved the failure risk most were {'; '.join(top_features)}. "
                       if top_features else "")
        elif decision.get("model_version") == "v2":
            first = (decision.get("decline_reasons") or [None])[0]
            if first in ("card", "dsr"):
                drivers = "This comes from the rule above, not from the models. "
            else:
                drivers = (f"The strongest factors in the approval estimate were {'; '.join(top_features)}. "
                           if top_features else "")
        elif decision.get("decline_reasons") == ["card"]:
            # Only a BNM card rule failed: the scores are not the reason
            drivers = ("The models' checks passed; the decline comes only from the Bank Negara Malaysia "
                       "credit card rule above. ")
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
        if decision.get("model_version") == "v2":
            return f"{outcome_text} The main factors in the approval estimate were {feature_text}."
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


HP_TERMS_REPLY = (
    "Since 1 June 2026, new hire-purchase loans in Malaysia must quote an effective interest rate (EIR) "
    "on a reducing balance: interest is charged only on what you still owe, so paying more or settling "
    "early saves interest. The old flat rate and the Rule of 78 are no longer allowed for new loans. The "
    "EIR is capped at 17% a year for tenures up to 5 years and 16% for longer ones. By law the deposit "
    "must be at least 10% of the cash price, and BNM limits vehicle financing to 9 years. A longer tenure "
    "lowers the monthly instalment but adds to the total interest you pay."
)


def _not_advice_reply(d):
    text = ("I can't recommend a car, a brand or a bank, or predict what a particular bank will decide. "
            "Each bank verifies your documents and applies its own limits. ")
    if d.get("kind") == "car" and d.get("afford"):
        a = d["afford"]
        text += (f"What I can tell you: at {d['term_years']} years, a car up to about RM {a['comfortable']:,} keeps "
                 f"the instalment within {d['comfortable_pct']}% of your income, and up to about RM {a['likely']:,} "
                 f"stays within the usual {d['dsr_ok_pct']}% DSR limit. ")
    return text + ("To compare banks, look at the EIR, the total interest and the early-settlement terms in each "
                   "bank's product disclosure sheet.")


def _bank_said_no_reply(d):
    text = ("If a bank says no: 1) ask the bank for the reason; banks can tell you which part of the "
            "assessment failed. 2) Check your own credit report (eCCRIS through BNM, or CTOS) for errors "
            "or entries you don't recognise, and ask for corrections. 3) Compare the bank's reason with "
            "Lendisi's result and paths; if they differ, the bank's verified figures or its own limits are "
            "usually why.")
    strain = d.get("debt_strain") if d.get("kind") == "car" else "dsr" in d.get("decline_reasons", [])
    if strain:
        text += (" 4) If your repayments already feel heavy, AKPK (Agensi Kaunseling dan Pengurusan Kredit) "
                 "offers free debt counselling and repayment plans.")
    return text


def _car_template(intent, d, paths, top_features, outcome_text):
    """Backup wording for the car advisor (also used when the AI is off
    or fails a guardrail twice). Built only from the decision dict."""
    model_flag = any(f.startswith("model") for f in d.get("flags", []))
    if intent == "recourse":
        usable = [p for p in paths if isinstance(p, dict) and p.get("change")]
        if d["outcome"] == "likely" or not usable:
            return (outcome_text + " " + ("No change is needed. A shorter tenure would cost less interest if the "
                    "instalment still fits your budget." if d["outcome"] == "likely" else
                    "No single realistic change gets to a better result. Paying every bill on time and reducing "
                    "existing debts are the longer-term steps."))
        bits = []
        for p in usable[:3]:
            reach = f", which reaches {p['outcome_label']}" if p.get("outcome_label") else ""
            bits.append(f"{p['badge']}: {p['change'].replace('**', '')}{reach}")
        return "The paths, each changing one thing: " + "; ".join(bits) + ". Changing what Lendisi shows is " \
               "not a guarantee that a bank approves."
    if model_flag and top_features:
        drivers = f"The factors that raised your repayment risk most were {'; '.join(top_features)}. "
    elif d["outcome"] in ("unlikely", "not_possible") or (d["outcome"] == "borderline" and not model_flag):
        drivers = ("This comes from the rules, not the repayment model"
                   + (f", which puts your risk at {d['risk_pct']}%." if d.get("risk_pct") is not None else ".") + " ")
    else:
        drivers = ""
    offer = ("I can also explain the paths, how much car fits your budget, how hire purchase works, or what to "
             "do if a bank says no.")
    return f"{outcome_text} {drivers}{offer}"


def _top_shap_features(shap_values: List[Any], limit: int = 2, helped_first: bool = False,
                       msme: bool = False, car: bool = False, v2: bool = False) -> List[str]:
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
        elif car:  # car SHAP explains repayment risk
            direction = "lowered your repayment risk" if value > 0 else "raised your repayment risk"
        elif v2:   # v2: the approval model's estimate, never a score
            direction = "raised your approval estimate" if value > 0 else "lowered your approval estimate"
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