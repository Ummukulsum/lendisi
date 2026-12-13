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
    v2 = result.get("model_version") == "v2"
    # v2: the repayment assessment is advisory and is never a reason for the result.
    repay_ok = True if v2 else bool(result.get("model_approved", True))
    dsr = float(result.get("dsr", 0.0) or 0.0)
    dsr_ok = bool(result.get("dsr_ok", dsr <= dsr_limit))

    reasons: List[str] = []
    if not approval_ok:
        reasons.append("approval")
    if not repay_ok:
        reasons.append("repayment")
    if not dsr_ok:
        reasons.append("dsr")
    card_rules = [{k: r[k] for k in ("id", "title", "ok", "value", "limit", "message")}
                  for r in (result.get("card_rules") or [])]
    if any(not r["ok"] for r in card_rules):
        reasons.append("card")

    out = {
        "is_card":         form_data.get("loan_type") == "credit_line",
        "card_rules":      card_rules,
        "card_ok":         all(r["ok"] for r in card_rules),
        "card_issuers":    int(form_data.get("card_issuers", 0) or 0),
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
    if v2:
        rep = result.get("repayment") or {}
        out.update({
            "model_version":   "v2",
            "headline_reason": result.get("headline_reason"),
            "headline":        result.get("headline"),
            # Spec order: card rule, then DSR, then the approval model (first failure leads).
            "decline_reasons": [r for r in ("card", "dsr", "approval") if r in reasons],
            "repay_category":  rep.get("category"),
            "repay_score":     rep.get("score"),          # 100 x P(repay), details only
            "repay_line":      None,
            "repay_factors":   [f["text"] for f in rep.get("raising", []) + rep.get("lowering", [])],
            "repay_changeable": [f["label"] for f in rep.get("raising", []) + rep.get("lowering", [])
                                 if f.get("changeable")],
        })
    return out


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
        "risk_pct": round(res["risk_pct"], 1), "limit_pct": round(res["limit_pct"], 2),
        "model_version": res.get("model_version", "v1"),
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
        return (f"Your business result is Eligible: it passed both checks, a {d['risk_pct']}% risk of failure "
                f"within 3 years (limit {d['limit_pct']}%) and repayment cover of {d['dscr']:.2f} times "
                f"(needs {d['dscr_min']}).")
    return f"Your business result is Not eligible because {_msme_reason_text(d)}."


def _msme_prompt_block(d):
    from model.predict_msme import SHORT_LABELS, fmt_ratio
    mark = lambda ok: "PASS" if ok else "FAIL"
    lines = [f"DECISION: {'APPROVED' if d['approved'] else 'DECLINED'} (business / MSME financing)",
             f"OUTCOME WORD SHOWN TO THE APPLICANT: {'Eligible' if d['approved'] else 'Not eligible'}",
             f"- Check 1, failure risk within 3 years (AI model on annual accounts): {d['risk_pct']}% "
             f"(limit {d['limit_pct']}%) -> {mark(d['health_ok'])}",
             f"- Check 2, repayment cover (DSCR = operating profit / yearly repayments): {d['dscr']:.2f}x "
             f"(needs {d['dscr_min']}x) -> {mark(d['dscr_ok_msme'])}"]
    if not d["approved"]:
        names = {"health": "check 1 (failure risk)", "dscr": "check 2 (repayment cover)"}
        lines.append("- Declined by: " + ", ".join(names[r] for r in d["decline_reasons"]))
    lines.append(f"- Loan RM {d['loan_amount']:,.0f} over {d['term_years']:g} years: about RM {d['instalment']:,} "
                 f"a month (indicative 6.5% a year, flat); existing business repayments RM {d['existing_monthly']:,.0f} a month")
    lines.append(f"- Accounts: revenue RM {d['revenue']:,.0f}, operating profit RM {d['operating_profit']:,.0f}, "
                 f"net profit RM {d['net_profit']:,.0f}, total assets RM {d['total_assets']:,.0f}, "
                 f"total liabilities RM {d['total_liabilities']:,.0f}")
    lines.append("- Ratios: " + ", ".join(f"{SHORT_LABELS.get(k, k)} {fmt_ratio(k, v)}" for k, v in d["ratios"].items()))
    lines.append("- The loan amount is not an input to check 1; only check 2 depends on it.")
    if d.get("model_version") == "v2":
        lines.append("- The failure-risk explanation groups related ratios: Profitability (net and operating "
                     "profit against assets and revenue), Liquidity (working capital, current ratio, quick ratio, "
                     "current assets against all liabilities) and Borrowing level (debt ratio, short-term debt). "
                     "Asset turnover and inventory days are shown on their own. Inventory days works both ways: "
                     "no inventory and very slow-moving stock both raised risk in the training data.")
    return "\n".join(lines)


# ── Car financing (hire purchase) ─────────────────────────────
from model.outcomes import CAR as _CAR_OUTCOME, LABEL as OUTCOME_LABEL, personal as _personal_outcome
CAR_OUTCOME_WORDS = {band: OUTCOME_LABEL[o] for band, o in _CAR_OUTCOME.items()}


def build_car_decision(form: Dict[str, Any], res: Dict[str, Any]) -> Dict[str, Any]:
    """Decision dict for a car application (model/predict_car.py).
    kind="car" switches the sentence, prompt block, numbers and OG1 rules.
    The approval model's score is deliberately NOT included: it is an
    analyst-only signal and must never reach the applicant."""
    import re as _re
    from model.car_policy import affordability_table, policy
    from model.predict import CREDIT_HISTORY_OPTIONS
    fig = res["fig"]
    row = next((r for r in affordability_table(form) if r["years"] == form["term_years"]), None)
    path_numbers: List[float] = []
    for p in res.get("paths", []):
        for txt in (p.get("change", ""), p.get("note", "")):
            for n in _re.findall(r"\d[\d,]*(?:\.\d+)?", txt or ""):
                try:
                    path_numbers.append(float(n.replace(",", "")))
                except ValueError:
                    pass
    sens = None
    if res["outcome"] != "not_possible":
        from model.predict_car import evaluate
        ev = evaluate([{**form, "net_income": form["net_income"] * 0.8}])[0]
        sens = {"outcome": ev["outcome"], "dsr_pct": round(ev["fig"]["dsr_pct"]),
                "income": round(form["net_income"] * 0.8)}
    return {
        "kind": "car",
        "outcome": res["outcome"], "outcome_label": CAR_OUTCOME_WORDS[res["outcome"]],
        "approved": res["outcome"] == "likely",
        "reasons": list(res["reasons"]), "flags": list(res["flags"]), "notes": list(res["notes"]),
        "rules": [{k: r[k] for k in ("id", "title", "layer", "ok", "value", "limit", "type", "message")}
                  for r in res["rules"]],
        "car_price": float(form["car_price"]), "is_new": bool(form["is_new"]), "car_age": form.get("car_age", 0),
        "deposit": float(form["deposit"]), "deposit_pct": round(fig["deposit_pct"], 1),
        "deposit_min_pct": policy("deposit_min_pct"),
        "loan": round(fig["loan"]), "ltv_pct": round(fig["ltv_pct"]), "term_years": form["term_years"],
        "months": fig["months"], "eir_pct": float(form["eir_pct"]), "instalment": round(fig["instalment"]),
        "total_interest": round(fig["total_interest"]), "total_repayable": round(fig["instalment"] * fig["months"]),
        "net_income": float(form["net_income"]), "commitments": float(form["commitments"]),
        "dsr_pct": round(fig["dsr_pct"]), "dsr_ok_pct": policy("dsr_ok_pct"), "dsr_max_pct": policy("dsr_max_pct"),
        "risk_pct": None if res["risk_pct"] is None else round(res["risk_pct"], 1),
        "threshold_pct": round(res["threshold_pct"]), "band_lo_pct": round(res["band_lo_pct"], 1),
        "late_payments": CREDIT_HISTORY_OPTIONS[form["late_payments"]][0],
        "debt_strain": fig["dsr_pct"] > policy("dsr_ok_pct") or form["late_payments"] == "many",
        "enquiries": int(form.get("enquiries", 0)), "enquiries_flag": policy("enquiries_flag"),
        "age": form["age"], "age_at_end": form["age"] + form["term_years"], "max_age_at_end": policy("max_age_at_end"),
        "afford": None if not row else {k: round(row[k]["price"]) for k in ("comfortable", "likely", "stretch")},
        "comfortable_pct": policy("comfortable_instalment_pct"),
        "sensitivity": sens, "path_numbers": path_numbers,
    }


def _car_reason_text(d):
    by = {r["id"]: r for r in d["rules"]}
    if d["outcome"] in ("not_possible", "unlikely"):
        return " ".join(by[r]["message"] for r in d["reasons"] if r in by)
    parts = []
    if "dsr" in d["flags"]:
        parts.append(f"repayments would take {d['dsr_pct']}% of net income, above the usual {d['dsr_ok_pct']}% "
                     f"but within {d['dsr_max_pct']}%")
    if "model_high" in d["flags"]:
        parts.append(f"the repayment model sees some risk signals in your credit profile ({d['risk_pct']}%, "
                     f"above its {d['threshold_pct']}% line)")
    if "model" in d["flags"]:
        parts.append(f"your repayment risk of {d['risk_pct']}% is close to the model's {d['threshold_pct']}% line")
    if "enquiries" in d["flags"]:
        parts.append(f"there were {d['enquiries']} credit enquiries in 12 months ({d['enquiries_flag']} or more "
                     "suggests credit hunger to banks)")
    return "; ".join(parts) + "."


def _car_sentence(d):
    tail = " This is indicative only; the bank decides after verifying your documents."
    if d["outcome"] == "likely":
        near = (f" It is close to the usual DSR limit." if "dsr_near" in d["notes"] else "")
        return (f"Your car financing result is Eligible: every rule passes, repayments would take "
                f"{d['dsr_pct']}% of your net income (usual limit {d['dsr_ok_pct']}%), and the repayment model "
                f"puts your risk at {d['risk_pct']}% (its line is {d['threshold_pct']}%).{near}{tail}")
    if d["outcome"] == "not_possible":
        return f"Your car financing result is Cannot be assessed: {_car_reason_text(d)}{tail}"
    return f"Your car financing result is {d['outcome_label']} because {_car_reason_text(d)}{tail}"


def _car_prompt_block(d):
    mark = lambda ok: "PASS" if ok else "FAIL"
    lines = [f"RESULT: {d['outcome_label'].upper()} (car financing / hire purchase; an indicative soft check, "
             "not a bank decision)"]
    lines.append("- Layer 1 rules (checked before the model):")
    for r in d["rules"]:
        lines.append(f"  - {r['title']}: {r['value']} (limit: {r['limit']}; {r['type']}) -> {mark(r['ok'])}")
    lines.append(f"- DSR {d['dsr_pct']}%: up to {d['dsr_ok_pct']}% is typical, {d['dsr_ok_pct']}-{d['dsr_max_pct']}% "
                 f"is borderline, above {d['dsr_max_pct']}% is unlikely (bank practice, net income basis)")
    if d["risk_pct"] is None:
        lines.append("- Repayment model: NOT RUN, because a legal rule failed")
    else:
        lines.append(f"- Layer 2 repayment model: {d['risk_pct']}% risk of missed repayments; borderline from "
                     f"{d['band_lo_pct']}%, model line {d['threshold_pct']}%. The model alone can only make the "
                     "result Borderline, never Unlikely.")
    if d["reasons"]:
        lines.append("- Result decided by rule(s): " + ", ".join(d["reasons"]))
    if d["flags"]:
        lines.append("- Borderline because of: " + ", ".join(d["flags"]))
    car = "new" if d["is_new"] else "used, %s years old" % d["car_age"]
    lines.append(f"- Car RM {d['car_price']:,.0f} ({car}); "
                 f"deposit RM {d['deposit']:,.0f} ({d['deposit_pct']}%, legal minimum {d['deposit_min_pct']}%); "
                 f"amount financed RM {d['loan']:,}")
    lines.append(f"- {d['term_years']} years ({d['months']} months) at {d['eir_pct']:.2f}% EIR, reducing balance: "
                 f"RM {d['instalment']:,} a month; total interest RM {d['total_interest']:,}; total repayable "
                 f"RM {d['total_repayable']:,}")
    lines.append(f"- Net income RM {d['net_income']:,.0f} a month; existing commitments RM {d['commitments']:,.0f}; "
                 f"late payments: {d['late_payments']}; credit enquiries in 12 months: {d['enquiries']} "
                 f"(flag at {d['enquiries_flag']}; enquiries are a rule, not a model input)")
    if d["afford"]:
        a = d["afford"]
        lines.append(f"- Affordable car price at this tenure: comfortable RM {a['comfortable']:,} (instalment within "
                     f"{d['comfortable_pct']}% of income, a rule of thumb), usual DSR limit RM {a['likely']:,}, "
                     f"stretch RM {a['stretch']:,}")
    if d["sensitivity"]:
        sv = d["sensitivity"]
        lines.append(f"- If income were 20% lower (RM {sv['income']:,}): {CAR_OUTCOME_WORDS[sv['outcome']]} "
                     f"(DSR {sv['dsr_pct']}%)")
    lines.append(f"- Signs of debt strain (mention AKPK only if true or if asked about debt problems): "
                 f"{'yes' if d['debt_strain'] else 'no'}")
    return "\n".join(lines)


def _car_numbers(d):
    vals = [float(v) for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    for r in d["rules"]:
        import re as _re
        for n in _re.findall(r"\d[\d,]*(?:\.\d+)?", f"{r['value']} {r['limit']} {r['message']}"):
            vals.append(float(n.replace(",", "")))
    vals += d.get("path_numbers", [])
    if d.get("afford"):
        vals += list(d["afford"].values())
    if d.get("sensitivity"):
        vals += [d["sensitivity"]["dsr_pct"], d["sensitivity"]["income"]]
    vals += [d["instalment"] + d["commitments"], d["car_price"] - d["deposit"], 100 - d["deposit_min_pct"],
             d["car_price"] * d["deposit_min_pct"] / 100, 20, 80]
    if d.get("risk_pct") is not None:
        vals.append(abs(d["threshold_pct"] - d["risk_pct"]))
    vals += [abs(d["dsr_pct"] - d["dsr_ok_pct"]), abs(d["dsr_pct"] - d["dsr_max_pct"])]
    return vals


def decision_sentence(d: Dict[str, Any]) -> str:
    """One correct, plain-English sentence about the outcome."""
    if d.get("kind") == "msme":
        return _msme_sentence(d)
    if d.get("kind") == "car":
        return _car_sentence(d)
    if d.get("model_version") == "v2":
        return _v2_sentence(d)
    score, line = d.get("approval_score"), d.get("approval_line")
    score_txt = f"Your chance-of-approval score is {score} out of 100"
    if line is not None:
        score_txt += f" and the approval line for your employment type is {line}"

    if d.get("approved"):
        checks = "all four checks, including BNM's credit card rules" if d.get("is_card") else "all three checks"
        return f"Your result is Eligible: your application passed {checks}. {score_txt}."

    parts = []
    for r in d.get("decline_reasons", []):
        if r == "approval":
            parts.append("the chance-of-approval score is below the approval line")
        elif r == "repayment":
            parts.append(f"the repayment check scored {d.get('repay_score')}, below its line of {d.get('repay_line')}")
        elif r == "dsr":
            parts.append(f"repayments would take {d.get('dsr_pct')}% of your income, above the "
                         f"{d.get('dsr_limit_pct')}% limit")
        elif r == "card":
            for rule in d.get("card_rules", []):
                if not rule["ok"]:
                    parts.append("a Bank Negara Malaysia credit card rule is not met: "
                                 + rule["message"].rstrip(".")[0].lower() + rule["message"].rstrip(".")[1:])
    why = "; ".join(parts) if parts else "one of the checks did not pass"
    label = OUTCOME_LABEL[_personal_outcome(False, "approval" in d.get("decline_reasons", []))]
    return f"Your result is {label} because {why}. {score_txt}."


def _v2_sentence(d):
    rep = (f" Separately, the repayment assessment (advice only, it does not change the result) shows "
           f"{d['repay_category']} predicted risk." if d.get("repay_category") else "")
    if d.get("approved"):
        return f"Your result is Eligible: you meet the eligibility requirements.{rep}"
    first = (d.get("decline_reasons") or ["approval"])[0]
    if first == "card":
        rule = next((r for r in d.get("card_rules", []) if not r["ok"]), None)
        why = ("a Bank Negara Malaysia credit card rule is not met" +
               (": " + rule["message"].rstrip(".")[0].lower() + rule["message"].rstrip(".")[1:] if rule else ""))
        return f"Your result is Not eligible because {why}.{rep}"
    if first == "dsr":
        return (f"Your result is Not eligible because repayments would take {d.get('dsr_pct')}% of your income, "
                f"above the {d.get('dsr_limit_pct')}% affordability limit.{rep}")
    return (f"Your result is {OUTCOME_LABEL['improve']}: approval is less likely for this application, because "
            f"lenders refused similar past applications more often.{rep}")


def _v2_prompt_block(d):
    mark = lambda ok: "PASS" if ok else "FAIL"
    label = {"card": OUTCOME_LABEL["not_eligible"], "dsr": OUTCOME_LABEL["not_eligible"],
             "approval": OUTCOME_LABEL["improve"]}
    first = (d.get("decline_reasons") or [None])[0]
    lines = [f"RESULT HEADLINE SHOWN TO THE APPLICANT: {d.get('headline')}",
             "OUTCOME WORD SHOWN TO THE APPLICANT: " + ("Eligible" if d.get("approved") else label[first]),
             "Lendisi is a self-assessment tool, not a lender. Never say the applicant was 'approved' or "
             "'declined'; use Eligible, favourable or less likely.",
             "Headline order: BNM credit card rules, then the DSR limit, then the approval model. The first "
             "check that fails sets the headline."]
    lines.append(f"- Approval model (past lender approve/refuse decisions, Home Credit data, not Malaysian): "
                 f"{'favourable' if d.get('approval_ok') else 'less likely'} -> {mark(d.get('approval_ok'))}. "
                 f"Its estimate is {d.get('approval_score')}/100 against a line of {d.get('approval_line')}; quote "
                 "the number only if asked, and call it a model estimate, not the applicant's chance.")
    if d.get("dsr_pct") is not None:
        lines.append(f"- Repayments vs income (DSR): {d.get('dsr_pct')}% (limit {d.get('dsr_limit_pct')}%) "
                     f"-> {mark(d.get('dsr_ok'))}")
    if d.get("repay_category"):
        lines.append(f"- Repayment assessment (ADVISORY ONLY; it never changes the result and must never be "
                     f"given as a reason the application is not eligible): {d['repay_category']} predicted risk "
                     f"of repayment difficulty. Categories: Lower below the 8.1% average default rate in the "
                     f"data, Moderate up to 9.9%, Elevated at or above 9.9%. Repayment score {d.get('repay_score')}"
                     "/100 (= 100 x predicted probability of repayment; details only).")
        for t in d.get("repay_factors", []):
            lines.append(f"  - {t}")
        if d.get("repay_changeable"):
            lines.append("  - Factors the applicant can adjust: " + ", ".join(d["repay_changeable"]))
        lines.append("  - Fixed factors (age, years employed, employment type, education, dependants) describe "
                     "patterns in the training data; do not tell the applicant to change them.")
    if d.get("is_card"):
        lines.append("- Product: CREDIT CARD. Its monthly commitment is counted as 5% of the limit, used for the "
                     "DSR and the models.")
        lines.append(f"- Banks the applicant already has a credit card with: {d.get('card_issuers', 0)}")
        lines.append("- BNM credit card rules (18 March 2011; annual income = monthly x 12):")
        for r in d.get("card_rules", []):
            lines.append(f"  - {r['title']}: {r['value']} ({r['limit']}) -> {mark(r['ok'])}")
        if d.get("instalment"):
            lines.append(f"- Monthly commitment counted for this card: RM {d['instalment']:,} (5% of the limit)")
    elif d.get("instalment"):
        lines.append(f"- Estimated monthly repayment for this loan: RM {d['instalment']:,} (flat, no interest)")
    return "\n".join(lines)


def decision_prompt_block(d: Dict[str, Any]) -> str:
    """The DECISION section of the LLM prompt."""
    if d.get("kind") == "msme":
        return _msme_prompt_block(d)
    if d.get("kind") == "car":
        return _car_prompt_block(d)
    if d.get("model_version") == "v2":
        return _v2_prompt_block(d)
    def mark(ok):
        return "PASS" if ok else "FAIL"

    lines = [f"DECISION: {'APPROVED' if d.get('approved') else 'DECLINED'}",
             "OUTCOME WORD SHOWN TO THE APPLICANT: " + OUTCOME_LABEL[_personal_outcome(
                 bool(d.get("approved")), "approval" in d.get("decline_reasons", []))]]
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
                 "dsr": "check 3 (DSR)", "card": "check 4 (BNM credit card rules)"}
        lines.append("- Declined by: " + ", ".join(names[r] for r in d.get("decline_reasons", [])))
    if d.get("is_card"):
        lines.append("- Product: CREDIT CARD. It has no repayment term. Its monthly commitment is counted as 5% "
                     "of the limit (the convention in the training data), used for the DSR and both models.")
        lines.append(f"- Banks the applicant already has a credit card with: {d.get('card_issuers', 0)}")
        lines.append("- Check 4, BNM credit card rules (18 March 2011; annual income = monthly x 12):")
        for r in d.get("card_rules", []):
            lines.append(f"  - {r['title']}: {r['value']} ({r['limit']}) -> {mark(r['ok'])}")
        if d.get("instalment"):
            lines.append(f"- Monthly commitment counted for this card: RM {d['instalment']:,} (5% of the limit)")
    elif d.get("instalment"):
        lines.append(f"- Estimated monthly repayment for this loan: RM {d['instalment']:,} (flat, no interest)")
    return "\n".join(lines)


def decision_numbers(d: Dict[str, Any]) -> List[float]:
    """Every number the advisor may legitimately quote about the decision."""
    vals: List[float] = []
    if d.get("kind") == "car":
        return _car_numbers(d)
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
    if d.get("is_card"):
        import re as _re
        inc = float(d.get("income") or 0)
        vals += [5, 2, 24000, 36000, 2000, 3000, inc * 12, inc * 2, float(d.get("card_issuers", 0)),
                 float(d.get("card_issuers", 0)) + 1, 2011]
        for r in d.get("card_rules", []):
            for n in _re.findall(r"\d[\d,]*(?:\.\d+)?", f"{r['value']} {r['limit']} {r['message']}"):
                vals.append(float(n.replace(",", "")))
    return vals
