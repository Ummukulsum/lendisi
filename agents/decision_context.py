# ============================================================
# agents/decision_context.py
#
# PURPOSE
#   One plain dict describing the WHOLE decision: all three checks,
#   their lines, and which check declined the application.
#
#   Guardrail CG2 (knowledge/guardrails_spec.md): the advisor must see
#   every check, not just the chance-of-approval score. Otherwise it can
#   tell a DSR-declined applicant that they are "above the line".
#
#   The same dict feeds three places, so they can never disagree:
#     - the LLM prompt          (agents/recourse_agent.py)
#     - the template answers    (agents/intent_agent.py)
#     - the output guardrails   (agents/guardrails.py)
#
#   Pure Python, no Streamlit, so it can be unit-tested.
# ============================================================

from typing import Any, Dict, List, Optional

DSR_LIMIT_DEFAULT = 0.60
REPAY_LINE_DEFAULT = 84

CHECK_NAMES = {
    "approval":  "chance of approval below the approval line",
    "repayment": "repayment check below its line of {repay_line}",
    "dsr":       "repayments would take {dsr_pct}% of income (limit {dsr_limit_pct}%)",
}


def build_decision_context(form_data: Dict[str, Any], result: Dict[str, Any],
                           approval_line: int, repay_line: int,
                           dsr_limit: float = DSR_LIMIT_DEFAULT) -> Dict[str, Any]:
    """Build the decision dict from predict()'s result."""
    amounts = result.get("amounts", {}) or {}
    approval_ok = bool(result.get("approval_ok", True))
    repay_ok = bool(result.get("model_approved", True))
    dsr = float(result.get("dsr", 0.0) or 0.0)
    dsr_ok = bool(result.get("dsr_ok", dsr <= dsr_limit))

    reasons: List[str] = []
    if not approval_ok:
        reasons.append("approval")
    if not repay_ok:
        reasons.append("repayment")
    if not dsr_ok:
        reasons.append("dsr")

    return {
        "approved":        bool(result.get("approved", False)),
        "approval_score":  round(float(result.get("approval_chance", 0.0) or 0.0) * 100),
        "approval_line":   int(approval_line),
        "approval_ok":     approval_ok,
        "repay_score":     round(float(result.get("probability", 0.0) or 0.0) * 100),
        "repay_line":      int(repay_line),
        "repay_ok":        repay_ok,
        "dsr_pct":         round(dsr * 100),
        "dsr_limit_pct":   round(dsr_limit * 100),
        "dsr_ok":          dsr_ok,
        "decline_reasons": reasons,
        "employment_type": form_data.get("employment_type", "Working"),
        "loan_amount":     float(amounts.get("loan", form_data.get("loan_amount", 0)) or 0),
        "income":          float(amounts.get("income_m", form_data.get("income", 0)) or 0),
        "monthly_debt":    float(amounts.get("other_m", form_data.get("monthly_debt", 0)) or 0),
        "instalment":      round(float(amounts.get("instal_m", 0) or 0)),
        "term_years":      float(form_data.get("loan_term_years", 0) or 0),
    }


def fallback_decision(approved: bool, probability: float,
                      form_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Minimal decision dict when only the old fields exist (demo mode)."""
    form_data = form_data or {}
    score = round(float(probability or 0.0) * 100)
    return {
        "approved": bool(approved), "approval_score": score, "approval_line": None,
        "approval_ok": bool(approved), "repay_score": None, "repay_line": REPAY_LINE_DEFAULT,
        "repay_ok": True, "dsr_pct": None, "dsr_limit_pct": round(DSR_LIMIT_DEFAULT * 100),
        "dsr_ok": True, "decline_reasons": [] if approved else ["approval"],
        "employment_type": form_data.get("employment_type", "Working"),
        "loan_amount": float(form_data.get("loan_amount", 0) or 0),
        "income": float(form_data.get("income", 0) or 0),
        "monthly_debt": float(form_data.get("monthly_debt", 0) or 0),
        "instalment": None, "term_years": float(form_data.get("loan_term_years", 0) or 0),
    }


def decision_sentence(d: Dict[str, Any]) -> str:
    """One correct, plain-English sentence about the outcome."""
    score, line = d.get("approval_score"), d.get("approval_line")
    score_txt = f"Your chance-of-approval score is {score} out of 100"
    if line is not None:
        score_txt += f" and the approval line for your employment type is {line}"

    if d.get("approved"):
        return f"Your application passed all three checks. {score_txt}."

    parts = []
    for r in d.get("decline_reasons", []):
        if r == "approval":
            parts.append("the chance-of-approval score is below the approval line")
        elif r == "repayment":
            parts.append(f"the repayment check scored {d.get('repay_score')}, below its line of {d.get('repay_line')}")
        elif r == "dsr":
            parts.append(f"repayments would take {d.get('dsr_pct')}% of your income, above the "
                         f"{d.get('dsr_limit_pct')}% limit")
    why = "; ".join(parts) if parts else "one of the checks did not pass"
    return f"Your application was declined because {why}. {score_txt}."


def decision_prompt_block(d: Dict[str, Any]) -> str:
    """The DECISION section of the LLM prompt."""
    def mark(ok):
        return "PASS" if ok else "FAIL"

    lines = [f"DECISION: {'APPROVED' if d.get('approved') else 'DECLINED'}"]
    line = d.get("approval_line")
    lines.append(f"- Check 1, chance of approval: {d.get('approval_score')}/100"
                 + (f" (approval line for {d.get('employment_type')}: {line})" if line is not None else "")
                 + f" -> {mark(d.get('approval_ok'))}")
    if d.get("repay_score") is not None:
        lines.append(f"- Check 2, repayment: {d.get('repay_score')}/100 (line {d.get('repay_line')})"
                     f" -> {mark(d.get('repay_ok'))}")
    if d.get("dsr_pct") is not None:
        lines.append(f"- Check 3, repayments vs income (DSR): {d.get('dsr_pct')}% "
                     f"(limit {d.get('dsr_limit_pct')}%) -> {mark(d.get('dsr_ok'))}")
    if not d.get("approved"):
        names = {"approval": "check 1 (chance of approval)", "repayment": "check 2 (repayment)",
                 "dsr": "check 3 (DSR)"}
        lines.append("- Declined by: " + ", ".join(names[r] for r in d.get("decline_reasons", [])))
    if d.get("instalment"):
        lines.append(f"- Estimated monthly repayment for this loan: RM {d['instalment']:,} (flat, no interest)")
    return "\n".join(lines)


def decision_numbers(d: Dict[str, Any]) -> List[float]:
    """Every number the advisor may legitimately quote about the decision."""
    vals: List[float] = []
    for k in ("approval_score", "approval_line", "repay_score", "repay_line", "dsr_pct",
              "dsr_limit_pct", "loan_amount", "income", "monthly_debt", "instalment", "term_years"):
        v = d.get(k)
        if isinstance(v, (int, float)):
            vals.append(float(v))
    # Gaps ("you are 3 points below the line") and derived figures
    s, l = d.get("approval_score"), d.get("approval_line")
    if isinstance(s, (int, float)) and isinstance(l, (int, float)):
        vals.append(abs(float(s) - float(l)))
    s, l = d.get("repay_score"), d.get("repay_line")
    if isinstance(s, (int, float)) and isinstance(l, (int, float)):
        vals.append(abs(float(s) - float(l)))
    s, l = d.get("dsr_pct"), d.get("dsr_limit_pct")
    if isinstance(s, (int, float)) and isinstance(l, (int, float)):
        vals.append(abs(float(s) - float(l)))
    if d.get("term_years"):
        vals.append(float(d["term_years"]) * 12)
    if d.get("instalment") is not None or d.get("monthly_debt"):
        vals.append(float(d.get("instalment") or 0) + float(d.get("monthly_debt") or 0))
    return vals
