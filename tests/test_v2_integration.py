"""Integration tests for the v2 switch (personal financing and credit cards).

Run from the project root:  python -m pytest tests/test_v2_integration.py -q

They check the decision logic against the design spec, never the models' quality:
the frozen artefacts are loaded unchanged (SHA-256 checked) and nothing is retrained.
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["LENDISI_MODEL_VERSION"] = "v2"

from model import predict_v2 as pv2                      # noqa: E402
from model.predict_v2 import predict, suggestions, with_instalment, headline_reason, HEADLINES  # noqa: E402

BASE = dict(income=4000, loan_amount=20000, monthly_debt=300, loan_term_years=3, age=25, years_employed=5,
            dependants=1, employment_type="Working", education="Secondary / secondary special",
            late_payments=None, gender="F", loan_type="personal")

# Inputs found to reach each (repayment category, headline) with the frozen models
CASES = {
    ("Elevated", "approval"): {},
    ("Elevated", "eligible"): dict(loan_amount=5000, loan_term_years=1),
    ("Lower", "approval"):    dict(loan_amount=5000, loan_term_years=3),
    ("Lower", "eligible"):    dict(loan_amount=5000, loan_term_years=1, education="Higher education"),
    ("Moderate", "approval"): dict(age=60, education="Higher education"),
    ("Moderate", "eligible"): dict(age=60, loan_amount=5000, loan_term_years=1),
}


def run(**over):
    form = with_instalment({**BASE, **over})
    return form, predict(form)


# ── Frozen artefacts ──────────────────────────────────────────
def test_frozen_artefacts_verify():
    pv2.verify_frozen()                                  # raises if any file changed


def test_changed_artefact_is_refused(monkeypatch):
    key = next(iter(pv2.FROZEN))
    monkeypatch.setitem(pv2.FROZEN, key, "0" * 64)
    with pytest.raises(pv2.FrozenArtefactError):
        pv2.verify_frozen()


def test_lines_match_closure_records():
    b = pv2.bundle()
    assert round((1 - b["approval"]["cash"]["t"]) * 100, 2) == 66.13
    assert round((1 - b["approval"]["card"]["t"]) * 100, 2) == 55.29
    assert round(b["repay"]["m"], 6) == 0.080729
    assert round(b["repay"]["t"], 6) == 0.098710


# ── Headline order: card rule, DSR, approval model ────────────
@pytest.mark.parametrize("card_ok,dsr_ok,appr_ok,expected", [
    (False, False, False, "card"), (False, True, True, "card"), (False, False, True, "card"),
    (True, False, False, "dsr"), (True, False, True, "dsr"),
    (True, True, False, "approval"),
    (True, True, True, "eligible"),
])
def test_headline_order(card_ok, dsr_ok, appr_ok, expected):
    assert headline_reason(card_ok, dsr_ok, appr_ok) == expected


def test_headlines_never_say_approved_or_declined():
    for text in HEADLINES.values():
        assert "approved" not in text.lower() and "declined" not in text.lower()


# ── Each category and headline reachable; repayment never decides ──
@pytest.mark.parametrize("key", list(CASES))
def test_category_and_headline(key):
    _, r = run(**CASES[key])
    assert (r["repay_category"], r["headline_reason"]) == key
    assert r["model_version"] == "v2"


@pytest.mark.parametrize("key", list(CASES))
def test_repayment_never_changes_the_result(key):
    _, r = run(**CASES[key])
    card_ok = all(x["ok"] for x in r.get("card_rules", []))
    assert r["approved"] == (card_ok and r["dsr_ok"] and r["approval_ok"])
    assert r["headline_reason"] == headline_reason(card_ok, r["dsr_ok"], r["approval_ok"])


def test_approval_line_is_exact():
    _, r = run()
    import numpy as np
    t = np.float32(pv2.bundle()["approval"]["cash"]["t"])
    p = np.float32(r["approval"]["p_refused"]) if "approval" in r else np.float32(1 - r["approval_chance"])
    assert r["approval_ok"] == bool(p < t)


def test_dsr_headline():
    _, r = run(income=1500, loan_amount=50000)
    assert r["headline_reason"] == "dsr" and not r["approved"]


def test_card_rule_headline():
    _, r = run(loan_type="credit_line", loan_amount=20000, loan_term_years=0, card_issuers=3, income=2500)
    assert r["headline_reason"] == "card" and r["approval_product"] == "card"


def test_shap_points_add_up():
    _, r = run()
    s = r["approval_shap"]
    total = s["base_value"] + sum(v for _, v in s["shap_values_prob"])
    assert abs(total - r["approval_chance"]) < 1e-6


# ── Suggestions ───────────────────────────────────────────────
def test_no_suggestions_when_eligible_and_not_elevated():
    for key in (("Lower", "eligible"), ("Moderate", "eligible")):
        form, r = run(**CASES[key])
        assert suggestions(form, r) == []


def test_suggestions_are_rescored_and_reach_their_target():
    form, r = run()                                      # approval less likely
    opts = suggestions(form, r)
    assert opts, "expected at least one option"
    for o in opts:
        assert o["eligible_after"] is True
        labels = " ".join(c["label"].lower() for c in o["changes"])
        assert "income" not in labels and "age" not in labels


def test_elevated_eligible_suggestions_lower_the_category():
    form, r = run(**CASES[("Elevated", "eligible")])
    for o in suggestions(form, r):
        assert o["eligible_after"] is True and o["category_after"] in ("Lower", "Moderate")


# ── Advisor context and guardrails ────────────────────────────
def test_decision_context_never_blames_repayment():
    from agents.decision_context import build_decision_context, decision_sentence, decision_prompt_block
    form, r = run()
    d = build_decision_context(form, r, approval_line=66, repay_line=0)
    assert "repayment" not in d["decline_reasons"] and d["repay_ok"] is True
    text = (decision_sentence(d) + decision_prompt_block(d)).lower()
    assert "declined" not in decision_sentence(d).lower()
    assert "advisory only" in text


def test_guardrail_blocks_repayment_blame():
    from agents.guardrails import _REPAY_BLAME_V2
    assert _REPAY_BLAME_V2.search("You are not eligible because of your elevated repayment risk.")
    assert not _REPAY_BLAME_V2.search("The repayment assessment is advice only.")


# ── Audit log ─────────────────────────────────────────────────
def test_audit_log_records_v2(tmp_path, monkeypatch):
    from storage import audit_log
    # Always a throwaway SQLite file: never the configured AUDIT_DB_URL (e.g. Supabase)
    db = (tmp_path / "t.db").as_posix()
    monkeypatch.setattr(audit_log, "_database_url", lambda: f"sqlite:///{db}")
    monkeypatch.setattr(audit_log, "_engine", None)
    form, r = run(**CASES[("Elevated", "eligible")])
    pid = audit_log.log_prediction(form, r)
    row = audit_log.load_predictions().set_index("prediction_id").loc[pid]
    assert row["model_set"] == "v2" and row["repay_category"] == "Elevated"
    assert row["decision"] == "Approved" and (row["decline_reason"] is None or row["decline_reason"] != row["decline_reason"])
    assert row["model_version"].startswith("v2-")


# ── v1 still works ────────────────────────────────────────────
def test_v1_path_still_works(monkeypatch):
    monkeypatch.setenv("LENDISI_MODEL_VERSION", "v1")
    from model.predict import predict as predict_any
    r = predict_any({**BASE, "late_payments": "none"})
    assert r["model_version"] == "v1" and "approved" in r


# ── Business checks in the audit log ──────────────────────────
def test_audit_log_records_msme(tmp_path, monkeypatch):
    from storage import audit_log
    from model.predict_msme import assess
    db = (tmp_path / "m.db").as_posix()
    monkeypatch.setattr(audit_log, "_database_url", lambda: f"sqlite:///{db}")
    monkeypatch.setattr(audit_log, "_engine", None)
    form = dict(revenue=600000, operating_profit=90000, net_profit=60000, total_assets=400000,
                total_liabilities=150000, current_assets=180000, inventory=30000, current_liabilities=80000,
                loan_amount=400000, term_years=5, existing_monthly=2000)        # persona BF3
    res = assess(form)
    pid = audit_log.log_msme_decision(form, res)
    row = audit_log.load_predictions().set_index("prediction_id").loc[pid]
    assert row["loan_type"] == "msme" and row["model_set"] == res["model_version"]
    assert row["model_version"].startswith(f"msme-{res['model_version']}")
    assert row["decision"] == "Declined" and row["decline_reason"] == "dsr"
    # no account figures or loan amount anywhere in the row
    stored = {str(v) for v in row.to_dict().values()}
    assert not any(str(form[k]) in stored for k in form if form[k] not in (0, 5))


# ── Live Monitoring counts each row by the outcome the applicant saw ──
def test_live_monitoring_outcome_matches_result_screen():
    import pandas as pd
    from ui.analyst_view import _outcome_labels
    rows = pd.DataFrame([
        dict(loan_type="personal", model_set="v2", decision="Declined", dsr_ok=0, approval_ok=0, rule_failed=None),
        dict(loan_type="personal", model_set="v2", decision="Declined", dsr_ok=1, approval_ok=0, rule_failed=None),
        dict(loan_type="credit_line", model_set="v2", decision="Declined", dsr_ok=1, approval_ok=0,
             rule_failed="card_limit"),
        dict(loan_type="msme", model_set="v2", decision="Declined", dsr_ok=0, approval_ok=None, rule_failed=None),
        dict(loan_type="personal", model_set="v1", decision="Declined", dsr_ok=0, approval_ok=0, rule_failed=None),
    ])
    assert list(_outcome_labels(rows)) == ["Not eligible", "Needs improvement", "Not eligible",
                                           "Not eligible", "Needs improvement"]
