# ============================================================
# storage/audit_log.py
#
# PURPOSE
#   Persistent, anonymous record of every credit decision the app
#   makes, plus the fairness alerts raised from those records.
#   The analyst dashboard reads it to monitor fairness ACROSS ALL
#   applicants, not just one browser session.
#
# WHERE THE DATA LIVES
#   * Supabase (hosted PostgreSQL) when AUDIT_DB_URL is set in
#     .streamlit/secrets.toml or the environment. Survives app
#     restarts and redeploys on Streamlit Community Cloud.
#   * Otherwise a local SQLite file, data/lendisi.db — handy for
#     offline development; reset whenever Streamlit Cloud restarts.
#   SQLAlchemy Core is used so the same code and schema run on both.
#
# PRIVACY (PDPA 2010 — data minimisation)
#   No name, IC number, income, loan amount or free text is stored.
#   Only what fairness monitoring needs: the protected attributes,
#   an age BAND, the score, the debt service ratio and the decision.
#
# TABLES
#   prediction_log  one row per assessment
#   fairness_alert  one row per alert; may point to a prediction
#   Car rows (added 2026-11-21): decision 'Approved' means the car check
#   said "Likely eligible"; outcome_band keeps the four-band result.
#   Rule declines (card BNM rules, car legal/policy rules) leave
#   decline_reason NULL and name the rule in rule_failed.
#   guardrail_event one row per advisor guardrail trigger (added
#                   2026-11-10). Stores the rule ID and a short detail,
#                   NEVER the applicant's message text.
#   advisor_reply   one row per advisor reply (added 2026-12-01): was it
#                   AI-written ('llm') or the standard wording ('template'),
#                   and why. Analyst-only; the applicant is never told.
#                   No message or reply text is stored.
# ============================================================

import hashlib
import os
from datetime import datetime

import pandas as pd
from sqlalchemy import (
    CheckConstraint, Column, DateTime, Float, ForeignKey, Integer,
    MetaData, String, Table, Text, create_engine, insert, inspect, select, text,
)

HERE = os.path.dirname(os.path.abspath(__file__))
SQLITE_PATH = os.path.join(HERE, "..", "data", "lendisi.db")

metadata = MetaData()

prediction_log = Table(
    "prediction_log", metadata,
    Column("prediction_id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime, nullable=False),
    Column("gender", String(1)),                      # 'M' / 'F' (fairness only)
    Column("income_type", String(40)),                # NAME_INCOME_TYPE category
    Column("age_band", String(10)),                   # '18-25', '26-35', ...
    Column("late_payments", String(10)),              # 'none' / 'some' / 'many'
    Column("score", Float, nullable=False),           # repayment model: P(repaid) x 100
    Column("prob_default", Float, nullable=False),
    Column("dsr", Float, nullable=False),             # debt service ratio
    Column("model_approved", Integer, nullable=False),    # repayment model's decision
    Column("dsr_ok", Integer, nullable=False),
    Column("decision", String(10), nullable=False),
    Column("decline_reason", String(10)),             # 'model' (approval or repayment) / 'dsr' / 'both' / NULL
    Column("threshold", Float, nullable=False),       # P(default) cut-off used
    Column("model_version", String(16), nullable=False),  # short hash of xgb_model.json
    # Approval model (added 21 Oct 2026; NULL on older rows)
    Column("approval_chance", Float),                 # P(lender approves)
    Column("approval_ok", Integer),
    # Product and rule layer (added 21 Nov 2026; NULL on older rows)
    Column("loan_type", String(20)),                  # 'personal' / 'credit_line' / 'car' / 'msme'
    Column("outcome_band", String(14)),               # car only: likely / borderline / unlikely / not_possible
    Column("rule_failed", String(80)),                # rule ids that decided it, e.g. 'card_limit', 'age_end'
    Column("range_flags", Integer),                   # car only: model inputs outside / at the edge of training data
    # v2 models (added 13 Dec 2026; NULL on older rows)
    Column("model_set", String(4)),                   # 'v1' / 'v2' (personal, card and business checks)
    Column("repay_category", String(10)),             # v2 only: Lower / Moderate / Elevated (advisory)
    CheckConstraint("model_approved IN (0, 1)", name="ck_model_approved"),
    CheckConstraint("dsr_ok IN (0, 1)", name="ck_dsr_ok"),
    CheckConstraint("decision IN ('Approved', 'Declined')", name="ck_decision"),
    CheckConstraint("decline_reason IN ('model', 'dsr', 'both')", name="ck_decline_reason"),
)

fairness_alert = Table(
    "fairness_alert", metadata,
    Column("alert_id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime, nullable=False),
    Column("alert_type", String(20), nullable=False),
    Column("attribute", String(20)),                  # e.g. 'gender' (running_dir only)
    Column("metric_value", Float),
    Column("metric_limit", Float),
    Column("n_predictions", Integer),                 # log size when raised
    Column("message", Text, nullable=False),
    Column("prediction_id", Integer, ForeignKey("prediction_log.prediction_id")),
    CheckConstraint("alert_type IN ('running_dir', 'individual')", name="ck_alert_type"),
)

guardrail_event = Table(
    "guardrail_event", metadata,
    Column("event_id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime, nullable=False),
    Column("stage", String(10), nullable=False),          # 'input' / 'output'
    Column("guardrail_id", String(8), nullable=False),    # e.g. 'IG7', 'OG2'
    Column("intent", String(30)),                         # advisor intent, if known
    Column("attempt", Integer),                           # 0 = first answer, 1 = retry
    Column("action", String(10), nullable=False),         # blocked / redacted / retried / replaced
    Column("detail", String(200)),                        # rule detail, never message text
    CheckConstraint("stage IN ('input', 'output')", name="ck_ge_stage"),
    CheckConstraint("action IN ('blocked', 'redacted', 'retried', 'replaced')", name="ck_ge_action"),
)

advisor_reply = Table(
    "advisor_reply", metadata,
    Column("reply_id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime, nullable=False),
    Column("source", String(10), nullable=False),         # 'llm' / 'template'
    Column("reason", String(20), nullable=False),         # see REPLY_REASONS
    Column("intent", String(30)),                         # advisor intent label
    Column("attempts", Integer),                          # 1 = AI answer needed a retry
    Column("loan_type", String(20)),                      # personal / credit_line / car / msme
    Column("error", String(40)),                          # AI error class only, never its message
    CheckConstraint("source IN ('llm', 'template')", name="ck_ar_source"),
)

# Why a reply came out the way it did (shown on the analyst dashboard)
REPLY_REASONS = {
    "ai_first_try":    "AI-written, passed the output checks first time",
    "ai_after_retry":  "AI-written, passed on the retry",
    "replaced":        "AI answer failed the output checks twice, so standard wording",
    "input_guardrail": "Message blocked by an input guardrail",
    "out_of_scope":    "Off-topic question",
    "fixed_intent":    "Greeting, thanks or similar: always standard wording",
    "no_ai_key":       "No AI available (Groq key missing or Groq not loaded)",
    "ai_error":        "AI call failed (rate limit, timeout, ...)",
}

_engine = None


def _database_url() -> str:
    url = None
    try:
        import streamlit as st
        url = st.secrets.get("AUDIT_DB_URL")
    except Exception:                 # no secrets.toml, or not running in Streamlit
        pass
    url = url or os.environ.get("AUDIT_DB_URL")
    if url:
        # Supabase gives "postgres://" or "postgresql://"; use the psycopg2 driver
        return url.replace("postgres://", "postgresql://", 1)
    os.makedirs(os.path.dirname(SQLITE_PATH), exist_ok=True)
    return f"sqlite:///{os.path.abspath(SQLITE_PATH)}"


def get_engine():
    """Create the engine once and make sure both tables exist."""
    global _engine
    if _engine is None:
        # pool_pre_ping: Supabase's pooler closes idle connections
        _engine = create_engine(_database_url(), pool_pre_ping=True)
        metadata.create_all(_engine)
        _add_missing_columns(_engine)
    return _engine


def _add_missing_columns(engine) -> None:
    """create_all() never alters an existing table, so add columns that
    were introduced after the table was first created (e.g. on Supabase)."""
    existing = {c["name"] for c in inspect(engine).get_columns("prediction_log")}
    with engine.begin() as conn:
        for col in prediction_log.columns:
            if col.name not in existing:
                ddl_type = col.type.compile(dialect=engine.dialect)
                conn.execute(text(f"ALTER TABLE prediction_log ADD COLUMN {col.name} {ddl_type}"))


def backend() -> str:
    """'PostgreSQL (Supabase)' or 'SQLite (local file)' — for the dashboard."""
    return "PostgreSQL (Supabase)" if get_engine().dialect.name == "postgresql" else "SQLite (local file)"


def age_band(age) -> str:
    """Coarse age band — exact age is never stored."""
    try:
        age = int(age)
    except (TypeError, ValueError):
        return "Unknown"
    for lo, hi in ((18, 25), (26, 35), (36, 45), (46, 55)):
        if lo <= age <= hi:
            return f"{lo}-{hi}"
    return "56+" if age > 55 else "Under 18"


def model_version() -> str:
    path = os.path.join(HERE, "..", "model", "xgb_model.json")
    try:
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()[:8]
    except OSError:
        return "unknown"


def _v2_version() -> str:
    """Short id of the frozen v2 artefact set (the SHA-256 values checked at load)."""
    from model.predict_v2 import FROZEN
    joined = "".join(v for _, v in sorted(FROZEN.items()))
    return "v2-" + hashlib.sha256(joined.encode()).hexdigest()[:8]


def _msme_version(version: str) -> str:
    """Short id of the business model file that made the check ('msme-v2-<md5>'),
    so v1 and v2 business rows can be told apart."""
    try:
        from model.predict_msme import PATHS
        with open(PATHS[version][0], "rb") as f:
            return f"msme-{version}-" + hashlib.md5(f.read()).hexdigest()[:6]
    except (KeyError, OSError):
        return f"msme-{version}"


def log_prediction(form_data: dict, result: dict) -> int:
    """Insert one assessment; returns its prediction_id.
    v2: the repayment assessment is advisory, so it never makes the decision
    'Declined' or the decline_reason 'model'. model_approved keeps its column
    (NOT NULL) and records category != Elevated, for history only."""
    v2 = result.get("model_version") == "v2"
    approval_ok = bool(result.get("approval_ok", True))
    model_ok = approval_ok if v2 else (bool(result["model_approved"]) and approval_ok)
    dsr_ok = bool(result["dsr_ok"])
    reason = None if (model_ok and dsr_ok) else (
        "both" if not (model_ok or dsr_ok) else "model" if not model_ok else "dsr"
    )
    row = {
        "created_at":     datetime.now().replace(microsecond=0),
        "gender":         form_data.get("gender"),
        "income_type":    form_data.get("employment_type"),
        "age_band":       age_band(form_data.get("age")),
        "late_payments":  form_data.get("late_payments"),
        "score":          round(float(result["probability"]) * 100, 2),
        "prob_default":   float(result["prob_default"]),
        "dsr":            round(float(result["dsr"]), 4),
        "model_approved": int(bool(result["model_approved"])),
        "dsr_ok":         int(dsr_ok),
        "decision":       "Approved" if result["approved"] else "Declined",
        "decline_reason": reason,
        "threshold":      float(result["threshold"]),
        "model_version":  _v2_version() if v2 else model_version(),
        "approval_chance": (None if result.get("approval_chance") is None
                            else round(float(result["approval_chance"]), 4)),
        "approval_ok":    int(approval_ok),
        "loan_type":      form_data.get("loan_type") or "personal",
        "rule_failed":    ",".join(r["id"] for r in result.get("card_rules", []) if not r["ok"]) or None,
        "model_set":      "v2" if v2 else "v1",
        "repay_category": result.get("repay_category") if v2 else None,
    }
    return _insert(row)


def _insert(row: dict) -> int:
    with get_engine().begin() as conn:
        res = conn.execute(insert(prediction_log).values(**row)
                           .returning(prediction_log.c.prediction_id))
        return int(res.scalar_one())


def log_car_decision(form: dict, res: dict) -> int:
    """Insert one car (hire purchase) check from model/predict_car.assess().
    Same privacy rule: no price, income or loan amount, only bands and ratios."""
    p = res.get("p")
    if p is None:                     # legal rule failed, so the check never ran the model;
        from model.predict_car import model_rows, p_default    # log its risk for monitoring only
        p = float(p_default(model_rows([form], [res["fig"]]))[0])
    thr = float(res["threshold_pct"]) / 100
    flags, reasons = res.get("flags", []), res.get("reasons", [])
    model_ok = not ({"model", "model_high"} & set(flags))
    dsr_ok = "dsr" not in flags and "dsr" not in reasons
    likely = res["outcome"] == "likely"
    reason = None if likely or reasons else (
        "both" if not (model_ok or dsr_ok) else "model" if not model_ok else "dsr" if not dsr_ok else None)
    chance = res.get("analyst_approval_chance")
    row = {
        "created_at":     datetime.now().replace(microsecond=0),
        "gender":         form.get("gender"),
        "income_type":    form.get("employment_type"),
        "age_band":       age_band(form.get("age")),
        "late_payments":  form.get("late_payments"),
        "score":          round((1 - p) * 100, 2),
        "prob_default":   float(p),
        "dsr":            round(float(res["fig"]["dsr_pct"]) / 100, 4),
        "model_approved": int(p < thr),
        "dsr_ok":         int(dsr_ok),
        "decision":       "Approved" if likely else "Declined",
        "decline_reason": reason,
        "threshold":      thr,
        "model_version":  model_version(),
        "approval_chance": None if chance is None else round(float(chance), 4),
        "approval_ok":    None,
        "loan_type":      "car",
        "outcome_band":   res["outcome"],
        "rule_failed":    ",".join(reasons + [f for f in flags if f == "enquiries"]) or None,
        "range_flags":    len(res.get("range_flags", [])),
        "model_set":      "v1",          # the car check keeps the v1 repayment model (Section 4.5.12)
    }
    return _insert(row)


def log_msme_decision(form: dict, res: dict) -> int:
    """Insert one business (MSME) check from model/predict_msme.assess().
    A business has no gender, age or employment type, so those stay NULL and
    business rows are left out of the fairness ratios. No accounts figures or
    loan amount are stored: only the model risk and the repayment ratio.
      score / prob_default : the failure-risk model (P(fail within 3 years))
      dsr                  : yearly loan repayments / operating profit (= 1 / DSCR),
                             the business version of a debt service ratio; 9.99 when
                             operating profit is zero or negative
      dsr_ok               : repayment cover check passed (DSCR >= 1.25)"""
    p = float(res["p_bankrupt"])
    dscr = float(res["dscr"])
    ratio = round(1 / dscr, 4) if dscr > 0 else 9.99
    reason = None if res["approved"] else (
        "both" if not (res["health_ok"] or res["dscr_ok"]) else "model" if not res["health_ok"] else "dsr")
    row = {
        "created_at":     datetime.now().replace(microsecond=0),
        "gender":         None,
        "income_type":    None,
        "age_band":       None,
        "late_payments":  None,
        "score":          round((1 - p) * 100, 2),
        "prob_default":   p,
        "dsr":            min(ratio, 9.99),
        "model_approved": int(bool(res["health_ok"])),
        "dsr_ok":         int(bool(res["dscr_ok"])),
        "decision":       "Approved" if res["approved"] else "Declined",
        "decline_reason": reason,
        "threshold":      float(res["threshold"]),
        "model_version":  _msme_version(res.get("model_version", "v1")),
        "approval_chance": None,
        "approval_ok":    None,
        "loan_type":      "msme",
        "outcome_band":   None,
        "rule_failed":    None,
        "range_flags":    None,
        "model_set":      res.get("model_version", "v1"),
    }
    return _insert(row)


def log_alert(alert_type: str, message: str, attribute: str = None,
              metric_value: float = None, metric_limit: float = None,
              n_predictions: int = None, prediction_id: int = None) -> None:
    with get_engine().begin() as conn:
        conn.execute(insert(fairness_alert).values(
            created_at=datetime.now().replace(microsecond=0),
            alert_type=alert_type, attribute=attribute,
            metric_value=metric_value, metric_limit=metric_limit,
            n_predictions=n_predictions, message=message, prediction_id=prediction_id,
        ))


def last_alert(alert_type: str, attribute: str = None):
    """Most recent alert of this type/attribute, as a dict (or None)."""
    q = (select(fairness_alert)
         .where(fairness_alert.c.alert_type == alert_type)
         .where(fairness_alert.c.attribute.is_(None) if attribute is None
                else fairness_alert.c.attribute == attribute)
         .order_by(fairness_alert.c.alert_id.desc()).limit(1))
    with get_engine().connect() as conn:
        row = conn.execute(q).mappings().first()
    return dict(row) if row else None


def open_alert(alert_type: str, attribute: str):
    """The latest `alert_type` alert for this attribute while it is still
    failing (its stored value is on the wrong side of its limit), else None.
    A resolved alert is updated in place to a passing value, so no new
    alert type (and no change to the table's CHECK constraint) is needed."""
    last = last_alert(alert_type, attribute)
    if not last or last["metric_value"] is None or last["metric_limit"] is None:
        return None
    return last if last["metric_value"] < last["metric_limit"] else None


def update_alert(alert_id: int, **values) -> None:
    """Refresh an open alert in place (latest value and count)."""
    with get_engine().begin() as conn:
        conn.execute(fairness_alert.update().where(fairness_alert.c.alert_id == alert_id).values(**values))


def load_predictions() -> pd.DataFrame:
    with get_engine().connect() as conn:
        return pd.read_sql(select(prediction_log).order_by(prediction_log.c.prediction_id), conn)


def log_guardrail_events(events: list, intent: str = "") -> None:
    """Insert advisor guardrail triggers (agents/graph.py calls this)."""
    if not events:
        return
    now = datetime.now().replace(microsecond=0)
    rows = [{
        "created_at":   now,
        "stage":        e.get("stage", "input"),
        "guardrail_id": e.get("guardrail_id", "?")[:8],
        "intent":       (intent or "")[:30],
        "attempt":      e.get("attempt"),
        "action":       e.get("action", "blocked"),
        "detail":       (e.get("detail") or "")[:200],
    } for e in events]
    with get_engine().begin() as conn:
        conn.execute(insert(guardrail_event), rows)


def log_advisor_reply(source: str, reason: str, intent: str = "", attempts: int = 0,
                      loan_type: str = None, error: str = None) -> None:
    """One row per advisor reply (agents/graph.py calls this). Never the text."""
    with get_engine().begin() as conn:
        conn.execute(insert(advisor_reply).values(
            created_at=datetime.now().replace(microsecond=0),
            source=source if source in ("llm", "template") else "template",
            reason=(reason or "unknown")[:20], intent=(intent or "")[:30],
            attempts=attempts, loan_type=(loan_type or None) and str(loan_type)[:20],
            error=(error or None) and str(error)[:40]))


def load_advisor_replies() -> pd.DataFrame:
    with get_engine().connect() as conn:
        return pd.read_sql(select(advisor_reply).order_by(advisor_reply.c.reply_id.desc()), conn)


def load_guardrail_events() -> pd.DataFrame:
    with get_engine().connect() as conn:
        return pd.read_sql(select(guardrail_event).order_by(guardrail_event.c.event_id.desc()), conn)


def load_alerts() -> pd.DataFrame:
    with get_engine().connect() as conn:
        return pd.read_sql(select(fairness_alert).order_by(fairness_alert.c.alert_id.desc()), conn)


def disparate_impact(df: pd.DataFrame, column: str):
    """
    Approval-rate ratio (lowest group ÷ highest group) over logged decisions.
    Returns (ratio, rates_by_group) or (None, rates) if fewer than two groups.
    """
    data = df.dropna(subset=[column])
    rates = (data["decision"] == "Approved").groupby(data[column]).mean()
    if len(rates) < 2 or rates.max() == 0:
        return None, rates
    return float(rates.min() / rates.max()), rates
