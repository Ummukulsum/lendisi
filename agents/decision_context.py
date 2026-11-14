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


# ── Business (MSME) financing ─────────────────────────────────
def build_msme_decision(form: Dict[str, Any], res: Dict[str, Any]) -> Dict[str, Any]:
    """Decision dict for a business application (model/predict_msme.py).
    kind="msme" switches the sentence, prompt block and number list.
    approval_ok / dsr_ok / repay_ok mirror the checks so the existing
    output guardrails stay meaningful."""
    return {
        "kind": "msme",
        "approved": bool(res["approved"]),
        "risk_pct": round(res["risk_pct"], 1), "limit_pct": round(res["limit_pct"], 1),
        "health_ok": bool(res["health_ok"]),
        "dscr": round(res["dscr"], 2), "dscr_min": res["dscr_min"], "dscr_ok_msme": bool(res["dscr_ok"]),
        "approval_ok": bool(res["health_ok"]), "dsr_ok": True, "repay_ok": True,
        "decline_reasons": list(res["decline_reasons"]),
        "loan_amount": float(form["loan_amount"]), "term_years": float(form["term_years"]),
        "instalment": round(res["instalment"]), "existing_monthly": float(form["existing_monthly"]),
        "revenue": float(form["revenue"]), "operating_profit": float(form["operating_profit"]),
        "net_profit": float(form["net_profit"]), "total_assets": float(form["total_assets"]),
        "total_liabilities": float(form["total_liabilities"]), "current_assets": float(form["current_assets"]),
        "current_liabilities": float(form["current_liabilities"]), "inventory": float(form["inventory"]),
        "ratios": dict(res["ratios"]),
    }


def _msme_reason_text(d):
    parts = []
    if "health" in d.get("decline_reasons", []):
        parts.append(f"the model estimates a {d['risk_pct']}% risk of business failure within 3 years, "
                     f"above the {d['limit_pct']}% limit")
    if "dscr" in d.get("decline_reasons", []):
        parts.append(f"operating profit covers the loan repayments only {d['dscr']:.2f} times, "
                     f"below the {d['dscr_min']} times banks usually need")
    return "; ".join(parts)


def _msme_sentence(d):
    if d.get("approved"):
        return (f"Your business passed both checks: a {d['risk_pct']}% risk of failure within 3 years "
                f"(limit {d['limit_pct']}%) and repayment cover of {d['dscr']:.2f} times (needs {d['dscr_min']}).")
    return f"Your business application was declined because {_msme_reason_text(d)}."


def _msme_prompt_block(d):
    from model.predict_msme import SHORT_LABELS, fmt_ratio
    mark = lambda ok: "PASS" if ok else "FAIL"
    lines = [f"DECISION: {'APPROVED' if d['approved'] else 'DECLINED'} (business / MSME financing)",
             f"- Check 1, failure risk within 3 years (AI model on annual accounts): {d['risk_pct']}% "
             f"(limit {d['limit_pct']}%) -> {mark(d['health_ok'])}",
             f"- Check 2, repayment cover (DSCR = operating profit / yearly repayments): {d['dscr']:.2f}x "
             f"(needs {d['dscr_min']}x) -> {mark(d['dscr_ok_msme'])}"]
    if not d["approved"]:
        names = {"health": "check 1 (failure risk)", "dscr": "check 2 (repayment cover)"}
        lines.append("- Declined by: " + ", ".join(names[r] for r in d["decline_reasons"]))
    lines.append(f"- Loan RM {d['loan_amount']:,.0f} over {d['term_years']:g} years: about RM {d['instalment']:,} "
                 f"a month (flat, no interest); existing business repayments RM {d['existing_monthly']:,.0f} a month")
    lines.append(f"- Accounts: revenue RM {d['revenue']:,.0f}, operating profit RM {d['operating_profit']:,.0f}, "
                 f"net profit RM {d['net_profit']:,.0f}, total assets RM {d['total_assets']:,.0f}, "
                 f"total liabilities RM {d['total_liabilities']:,.0f}")
    lines.append("- Ratios: " + ", ".join(f"{SHORT_LABELS.get(k, k)} {fmt_ratio(k, v)}" for k, v in d["ratios"].items()))
    lines.append("- The loan amount is not an input to check 1; only check 2 depends on it.")
    return "\n".join(lines)


def decision_sentence(d: Dict[str, Any]) -> str:
    """One correct, plain-English sentence about the outcome."""
    if d.get("kind") == "msme":
        return _msme_sentence(d)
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
    if d.get("kind") == "msme":
        return _msme_prompt_block(d)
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
    if d.get("kind") == "msme":
        for k in ("risk_pct", "limit_pct", "dscr", "dscr_min", "loan_amount", "term_years", "instalment",
                  "existing_monthly", "revenue", "operating_profit", "net_profit", "total_assets",
                  "total_liabilities", "current_assets", "current_liabilities", "inventory"):
            if isinstance(d.get(k), (int, float)):
                vals.append(float(d[k]))
        vals += [d["term_years"] * 12, 12 * (d["instalment"] + d["existing_monthly"]),
                 abs(d["risk_pct"] - d["limit_pct"]), d["total_assets"] - d["total_liabilities"],
                 d["current_assets"] - d["current_liabilities"]]
        for v in d.get("ratios", {}).values():
            vals += [float(v), float(v) * 100]
        return vals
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
