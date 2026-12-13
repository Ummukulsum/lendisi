# ============================================================
# model/predict_v2.py — the v2 decision for personal loans and credit cards
#
# Uses the CLOSED v2 models exactly as frozen. Nothing here trains,
# tunes, recalibrates or changes a line:
#   approval   cash_D / card_D   (approval_v2_closure_record.md, 13 Dec 2026)
#   repayment  D1                (repay_v2_D1_closure_record.md, 12 Dec 2026)
# Every frozen file is checked against its closure-record SHA-256 before
# it is used; a mismatch stops the app instead of scoring with a changed file.
#
# Roles (repayment advisory design spec, 11-12 Dec 2026):
#   headline   BNM card rules -> DSR -> approval model, checked in that order
#   repayment  advisory only: a category (Lower / Moderate / Elevated) and
#              its main factors. It never changes the headline.
# Wording: the approval result is "favourable" or "less likely", never
# "approved" or "declined"; the model's percentage is a detail.
# ============================================================

import functools
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.join(HERE, "v2")
if V2 not in sys.path:                 # approval_features imports repay_features by name
    sys.path.insert(0, V2)

import repay_features as rf            # noqa: E402  (frozen; SHA-checked below)
import approval_features as af         # noqa: E402

# SHA-256 at closure (a copy whose line endings git converted still matches)
FROZEN = {
    "approval_v2_cash_D_model.json": "9cd37f423fcf925b6eabadb6d2f608e8347f58ed134f9f2ecffe3661e5a1b322",
    "approval_v2_cash_D_info.json":  "4755a66dc2613525c56a066559a97dd4222dd04c3ad49a7041e9ab7fd4e367aa",
    "approval_v2_card_D_model.json": "84ad3f103266a99f4faf7baf53eb332d6d5cdb18e152f6b38fafc04dfd6a83fa",
    "approval_v2_card_D_info.json":  "c00f37d083d90948c5dca6be4350b7726bd9b27237f52227708223307e85cc36",
    "repay_v2_D1_model.json":        "9a553809c1d2003ebfacf7383b8ffbaecd4e4495f9d627ac5235080f0576029f",
    "repay_v2_D1_info.json":         "297ef9faea3c97e05263993eb1dd083a17cc07d5f906d82fe09ea12daca97af7",
    "categories/repay_v2_D1_categories.json": "bf1937953b3de9c6822c23d4070841a3d862f901611229b1769736e33f62d78d",
    "approval_features.py":          "ac0c6bb0ba64a3acb0f76f80c86a0cb8f885aea0a29b6d0f3c8a7e0089eaa915",
    "repay_features.py":             "8fae70792d630d817664f0d213a5b298be4721cb1fbe8a0c450e34434ce67f56",
}


class FrozenArtefactError(RuntimeError):
    """A frozen v2 file does not match its closure record."""


def file_shas(path: str) -> set:
    """SHA-256 of the file as stored, and with its line endings converted either
    way (git on Windows may rewrite LF/CRLF on checkout; the content is the same)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    lf = raw.replace(b"\r\n", b"\n")
    return {hashlib.sha256(x).hexdigest() for x in (raw, lf, lf.replace(b"\n", b"\r\n"))}


def verify_frozen() -> dict:
    """SHA-256 of every frozen file; raises FrozenArtefactError on any mismatch."""
    got = {}
    for name, expected in FROZEN.items():
        path = os.path.join(V2, name)
        if not os.path.exists(path):
            raise FrozenArtefactError(f"missing frozen v2 file: model/v2/{name}")
        shas = file_shas(path)
        if expected not in shas:
            raise FrozenArtefactError(f"model/v2/{name} does not match its closure record "
                                      f"(expected SHA-256 {expected[:12]}…)")
        got[name] = expected
    return got


def _f32(hex_value: str) -> np.float32:
    return np.frombuffer(bytes.fromhex(hex_value), dtype=np.float32)[0]


@functools.lru_cache(maxsize=1)
def bundle() -> dict:
    """Load the frozen models once (after the SHA-256 check)."""
    from xgboost import XGBClassifier
    verify_frozen()

    def load(name):
        m = XGBClassifier()
        m.load_model(os.path.join(V2, name))
        return m

    info = {k: json.load(open(os.path.join(V2, f"approval_v2_{k}_D_info.json"), encoding="utf-8"))
            for k in ("cash", "card")}
    rinfo = json.load(open(os.path.join(V2, "repay_v2_D1_info.json"), encoding="utf-8"))
    cats = json.load(open(os.path.join(V2, "categories", "repay_v2_D1_categories.json"), encoding="utf-8"))
    out = {
        "approval": {k: {"model": load(f"approval_v2_{k}_D_model.json"), "info": info[k],
                         "features": list(info[k]["features"]),
                         "clip": {c: (float(v[0]), float(v[1])) for c, v in info[k]["clip_limits"].items()},
                         "t": _f32(info[k]["line"]["t_float32_hex"])}
                     for k in ("cash", "card")},
        "repay": {"model": load("repay_v2_D1_model.json"), "info": rinfo,
                  "features": list(rinfo["features"]), "clip": rinfo["clip_limits"],
                  "m": _f32(cats["m_float32_hex"]), "t": _f32(cats["t_float32_hex"])},
    }
    for k in ("cash", "card"):
        if out["approval"][k]["features"] != af.FEATURE_SETS[k]["D"]:
            raise FrozenArtefactError(f"approval {k} inputs differ from approval_features.FEATURE_SETS")
    if out["repay"]["features"] != rf.D1:
        raise FrozenArtefactError("repayment inputs differ from repay_features.D1")
    return out


# ── Shared helpers ────────────────────────────────────────────
def product_of(form: dict) -> str:
    return "card" if form.get("loan_type") == rf.CARD_LOAN_TYPE else "cash"


def with_instalment(form: dict) -> dict:
    """This loan's monthly figure, as the form shows it: 5% of the limit for a
    card, otherwise the flat amount ÷ months (no interest)."""
    from model.card_policy import card_commitment
    f = dict(form)
    if product_of(f) == "card":
        f["loan_annuity"] = int(round(card_commitment(float(f["loan_amount"]))))
    else:
        years = float(f.get("loan_term_years") or 0) or 1.0
        f["loan_annuity"] = int(float(f["loan_amount"]) / (years * 12))
    return f


def _group(names, values, groups):
    """Sum one-hot contributions into one named factor."""
    out = {}
    for n, v in zip(names, values):
        label = next((g for g, members in groups.items() if n in members), n)
        out[label] = out.get(label, 0.0) + float(v)
    return out


def _contribs(model, X: pd.DataFrame) -> np.ndarray:
    from xgboost import DMatrix
    return model.get_booster().predict(DMatrix(X), pred_contribs=True)[0]


# ── Approval (headline) ───────────────────────────────────────
APPROVAL_LABELS = {
    "LOAN_INCOME_RATIO": "Loan amount ÷ monthly income",
    "TERM_MONTHS": "Repayment period",
    "AGE_YEARS": "Age",
    "YEARS_EMPLOYED": "Years in current job",
    "CNT_CHILDREN": "Number of dependants",
}


def approval_line_points(form: dict) -> float:
    """The approval line on the 0-100 'model estimate' scale: (1 - t) x 100."""
    return float((1 - bundle()["approval"][product_of(form)]["t"]) * 100)


def approval_v2(form: dict, explain: bool = True) -> dict:
    """P(refused) from the frozen product model, its line, and (optionally)
    an additive explanation in approval points."""
    prod = product_of(form)
    a = bundle()["approval"][prod]
    X = af.prepare(form)[a["features"]].astype(float)
    capped = []
    for c, (lo, hi) in a["clip"].items():
        v = X.at[0, c]
        if v < lo or v > hi:
            capped.append(c)
        X.at[0, c] = min(max(v, lo), hi)
    p = np.float32(a["model"].predict_proba(X)[0, 1])
    out = {"product": prod, "p_refused": float(p), "chance": float(1 - p), "t": float(a["t"]),
           "favourable": bool(p < a["t"]), "line_points": float((1 - a["t"]) * 100),
           "capped": capped, "X": X}
    if explain:
        c = _contribs(a["model"], X)
        vals, base_logit = -c[:-1], -float(c[-1])          # positive = raises the chance of approval
        groups = {"Employment type": af.EMP, "Education": af.EDU}
        g = _group(a["features"], vals, groups)
        total = float(sum(g.values()))
        base_p = float(1 / (1 + np.exp(-base_logit)))
        p_app = float(1 / (1 + np.exp(-(base_logit + total))))
        k = (p_app - base_p) / total if abs(total) > 1e-9 else p_app * (1 - p_app)
        label = lambda n: ("Credit limit ÷ monthly income" if (n == "LOAN_INCOME_RATIO" and prod == "card")
                           else APPROVAL_LABELS.get(n, n))
        pairs = sorted(((label(n), v) for n, v in g.items()), key=lambda x: abs(x[1]), reverse=True)
        out["shap"] = {
            "shap_values": [(l, float(v)) for l, v in pairs],
            "shap_values_prob": [(l, float(v) * k) for l, v in pairs],
            "base_value": base_p,
            "plain_summary": _approval_summary(pairs),
        }
    return out


def _approval_summary(pairs):
    pos = [l for l, v in pairs if v > 0]
    neg = [l for l, v in pairs if v < 0]
    if neg:
        s = f"The factor that lowered the estimate most is **{neg[0].lower()}**."
        return s + (f" **{pos[0]}** raised it." if pos else "")
    return f"Every factor raised the estimate, led by **{pos[0].lower()}**." if pos else ""


# ── Repayment (advisory) ──────────────────────────────────────
CHANGEABLE = {"LOAN_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "ANNUITY_CREDIT_RATIO", "IS_REVOLVING"}
REPAY_LABELS = {
    "LOAN_INCOME_RATIO": "Loan amount compared with your income",
    "ANNUITY_INCOME_RATIO": "Monthly repayment compared with your income",
    "ANNUITY_CREDIT_RATIO": "Repayment period (monthly repayment compared with the loan)",
    "IS_REVOLVING": "Product type (credit card or loan)",
    "AGE_YEARS": "Your age group",
    "YEARS_EMPLOYED": "Years in your current job",
    "CNT_CHILDREN": "Number of dependants",
    "Employment type": "Your employment type",
    "Education": "Your education level",
}
CATEGORY_TEXT = {
    "Lower": "Your predicted repayment risk is below the average default rate in the data the model learned from.",
    "Moderate": "Your predicted repayment risk is around that average, below the model's caution level.",
    "Elevated": ("Your predicted repayment risk is at or above the model's caution level. "
                 "Review the factors below before applying."),
}
MEANING = "This is a model estimate based on past borrowers. It is not a decision and not a guarantee about you."


def category_of(p_default: float) -> str:
    r = bundle()["repay"]
    p = np.float32(p_default)
    return "Lower" if p < r["m"] else "Elevated" if p >= r["t"] else "Moderate"


def repayment_v2(form: dict, instal_m: float, explain: bool = True) -> dict:
    """Advisory repayment assessment from the frozen D1 model."""
    r = bundle()["repay"]
    f = dict(form, monthly_instalment=float(instal_m))
    X, capped = rf.prepare(f, r["clip"])
    X = X[r["features"]].astype(float)
    p = np.float32(r["model"].predict_proba(X)[0, 1])
    out = {"p_default": float(p), "category": category_of(p), "score": round(float(1 - p) * 100, 1),
           "capped": capped, "X": X, "m": float(r["m"]), "t": float(r["t"])}
    if explain:
        c = _contribs(r["model"], X)[:-1]              # positive = raises the estimated risk
        g = _group(r["features"], c, {"Employment type": rf._one_hot_names("emp", rf.EMPLOYMENT_LEVELS),
                                      "Education": rf._one_hot_names("edu", rf.EDUCATION_LEVELS)})
        items = [{"feature": n, "label": REPAY_LABELS.get(n, n), "value": float(v),
                  "changeable": n in CHANGEABLE} for n, v in g.items() if abs(v) >= 0.01]
        raising = sorted((i for i in items if i["value"] > 0), key=lambda i: -i["value"])[:3]
        lowering = sorted((i for i in items if i["value"] < 0), key=lambda i: i["value"])[:2]
        for i in raising + lowering:
            i["text"] = _factor_text(i)
        out["raising"], out["lowering"] = raising, lowering
    return out


def _factor_text(i: dict) -> str:
    up = i["value"] > 0
    if i["changeable"]:
        return f"{i['label']} {'raised' if up else 'lowered'} your predicted repayment risk."
    # Fixed circumstances: a pattern in past borrowers, never a judgement of the person
    return (f"{i['label']}: in the data the model learned from, applicants like you on this factor had "
            f"repayment difficulty {'more' if up else 'less'} often.")


# ── The decision ──────────────────────────────────────────────
HEADLINES = {
    "card": "Does not meet a BNM credit card requirement",
    "dsr": "Repayments are above the affordability limit",
    "approval": "Approval is less likely",
    "eligible": "Eligible",
}


def headline_reason(card_ok: bool, dsr_ok: bool, approval_ok: bool) -> str:
    """Spec order: card rules, then DSR, then the approval model. The repayment
    assessment is not an argument, so it can never change the headline."""
    if not card_ok:
        return "card"
    if not dsr_ok:
        return "dsr"
    if not approval_ok:
        return "approval"
    return "eligible"


def predict(form_data: dict, explain: bool = True) -> dict:
    """v2 result for one applicant. Keys shared with model.predict.predict() keep
    their meaning; the repayment model no longer feeds 'approved'."""
    from model.card_policy import card_rules
    from model.predict import DSR_LIMIT, applicant_amounts, debt_service_ratio

    amounts = applicant_amounts(form_data)
    dsr = debt_service_ratio(amounts)
    dsr_ok = dsr <= DSR_LIMIT
    rules = card_rules(form_data)
    card_ok = all(r["ok"] for r in rules)
    appr = approval_v2(form_data, explain=explain)
    rep = repayment_v2(form_data, amounts["instal_m"], explain=explain)
    reason = headline_reason(card_ok, dsr_ok, appr["favourable"])
    approved = reason == "eligible"
    return {
        "model_version":   "v2",
        "approved":        approved,
        "headline_reason": reason,
        "headline":        HEADLINES[reason],
        "prediction":      0 if approved else 1,
        # approval model (headline)
        "approval_chance": appr["chance"],
        "approval_ok":     appr["favourable"],
        "approval_line":   appr["t"],
        "approval_line_points": appr["line_points"],
        "approval_product": appr["product"],
        "approval_capped": appr["capped"],
        "approval_shap":   appr.get("shap"),
        "has_approval_model": True,
        "approval_processed": None,
        # repayment model (advisory)
        "repayment":       {k: v for k, v in rep.items() if k != "X"},
        "repay_category":  rep["category"],
        "probability":     1 - rep["p_default"],      # P(repay), as in v1
        "prob_default":    rep["p_default"],
        "threshold":       rep["t"],                  # the Elevated line
        "model_approved":  rep["category"] != "Elevated",   # history column only; never used for the headline
        "input_df":        rep["X"],
        "input_processed": None,
        # rules
        "dsr":             dsr,
        "dsr_ok":          dsr_ok,
        "card_rules":      rules,
        "card_ok":         card_ok,
        "amounts":         amounts,
    }


# ── Suggestions (changeable inputs only, re-scored) ───────────
def _amount_floor(form):
    try:
        from loan_offers.loan_offers import LOAN_TYPES
        return float(LOAN_TYPES.get(form.get("loan_type", "personal"), LOAN_TYPES["personal"])["amount_range"][0])
    except Exception:
        return 1000.0


def suggestions(form_data: dict, base: dict = None) -> list:
    """Single changes the applicant controls (loan amount or limit, existing
    monthly debt, a shorter term), each re-scored with the frozen models.
      Headline not Eligible -> the smallest change that makes it Eligible.
      Eligible but Elevated -> the smallest change that lowers the repayment
                               category and keeps the result Eligible.
    Age, job tenure, employment type, education and dependants are never
    changed. An empty list means no single change does it."""
    base = base or predict(form_data, explain=False)
    target_eligible = not base["approved"]
    if not target_eligible and base["repay_category"] != "Elevated":
        return []
    if base["headline_reason"] == "card":
        return []                      # BNM card rules have their own options (dice_recourse._card_options)
    order = {"Lower": 0, "Moderate": 1, "Elevated": 2}
    card = product_of(form_data) == "card"
    loan = float(form_data["loan_amount"])
    debt = float(form_data.get("monthly_debt") or 0)
    years = float(form_data.get("loan_term_years") or 0)
    floor = _amount_floor(form_data)
    levers = [
        ("Ask for a lower limit" if card else "Borrow less",
         "Credit limit requested (RM)" if card else "Loan amount requested (RM)", "loan_amount", loan,
         [v for v in (round(loan * f / 100) * 100 for f in np.arange(0.95, 0.19, -0.05)) if v >= floor]),
        ("Clear some existing debt", "Monthly debt payment (RM)", "monthly_debt", debt,
         [round(debt * f / 50) * 50 for f in np.arange(0.9, -0.01, -0.1)] if debt > 0 else []),
    ]
    if not card and years > 1:
        levers.append(("Shorter repayment period", "Loan term (years)", "loan_term_years", years,
                       [y for y in (1, 2, 3, 4, 5, 7, 9, 10, 15, 20) if y < years][::-1]))
    out = []
    for badge, label, field, orig, values in levers:
        for v in values:
            f = with_instalment({**form_data, field: v})
            res = predict(f, explain=False)
            if target_eligible:
                ok = res["approved"]
            else:
                ok = res["approved"] and order[res["repay_category"]] < order[base["repay_category"]]
            if ok:
                note = (f"Re-scored with the models: with this change alone the result is Eligible "
                        f"and the repayment assessment is {res['repay_category']}."
                        if target_eligible else
                        f"Re-scored with the models: the result stays Eligible and the repayment assessment "
                        f"moves from {base['repay_category']} to {res['repay_category']}.")
                out.append({
                    "badge": badge, "easy": True,
                    "feasibility": max(10, min(95, int(100 - abs(v - orig) / max(orig, 1) * 100))),
                    "changes": [{"label": label, "from": f"{orig:.0f}", "to": f"{v:.0f}"}],
                    "note": note, "eligible_after": res["approved"], "category_after": res["repay_category"],
                })
                break
    out.sort(key=lambda o: -o["feasibility"])
    for i, o in enumerate(out):
        o["badge"] = f"Option {i + 1} — {o['badge']}"
    return out
