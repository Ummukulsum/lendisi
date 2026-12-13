# ============================================================
# model/predict_msme.py — business (MSME) assessment
#
# Two checks, like the personal loan:
#   1. Financial health (AI): an XGBoost model trained on the Polish
#      Companies Bankruptcy data (model/train_msme_model.py) estimates
#      the risk of business failure within 3 years from 12 ratios of the
#      latest annual accounts. Shown as a risk %, against a limit chosen
#      on validation data (failure is rare, about 5%, so a 0-100 "score"
#      would bunch up between 92 and 99 and confuse applicants).
#      The requested loan is NOT an input, so asking for more money can
#      never lower the risk.
#   2. Affordability (rule): debt service coverage ratio (DSCR) =
#      annual operating profit ÷ annual loan repayments (this loan +
#      existing business loans). Must be at least DSCR_MIN, a common
#      bank benchmark (a prototype assumption; each bank sets its own).
#      The new loan's repayment includes interest at an indicative
#      MSME_FLAT_RATE % a year, flat: Malaysian SME term facilities are
#      typically quoted at about 5-8% a year flat, so 0% would understate
#      the repayment and overstate the DSCR.
#
# Explanations: TreeSHAP computed by XGBoost itself (pred_contribs),
# converted to percentage points of risk that add up to the applicant's risk.
# Recourse: single changes the owner controls; every health option is
# re-scored with the model before it is shown.
#
# Model version: follows the app-wide LENDISI_MODEL_VERSION (default v2,
# model/model_version.py) unless LENDISI_MSME_MODEL is set:
#   LENDISI_MSME_MODEL=v1  the original model (model/msme_model.json, msme_features.pkl)
#   LENDISI_MSME_MODEL=v2  the v2 development candidate (model/v2/msme_v2_candidate_*):
#                          same 12 ratios built by the shared prepare() in
#                          model/v2/msme_features.py, line 0.0775, and grouped
#                          explanations (profitability, liquidity, leverage).
#   Set it as an environment variable, or as a top-level key in
#   .streamlit/secrets.toml (Streamlit exposes those as environment variables).
#   Switched to v2 by default on 13 Dec 2026 (v2 integration).
# ============================================================

import functools
import math
import os

import joblib
import numpy as np
import pandas as pd

from model.train_msme_model import READABLE, ratios_from_accounts

HERE = os.path.dirname(os.path.abspath(__file__))
V2_DIR = os.path.join(HERE, "v2")
PATHS = {
    "v1": (os.path.join(HERE, "msme_model.json"), os.path.join(HERE, "msme_features.pkl")),
    "v2": (os.path.join(V2_DIR, "msme_v2_candidate_model.json"), os.path.join(V2_DIR, "msme_v2_candidate_info.json")),
}
TEST_SAMPLE = {"v1": os.path.join(HERE, "msme_X_test.csv"),
               "v2": os.path.join(V2_DIR, "msme_v2_candidate_X_test.csv")}
GROUP_LABELS = {"Profitability": "Profitability", "Liquidity": "Liquidity", "Leverage": "Borrowing level"}


def model_version() -> str:
    """'v1' or 'v2'. LENDISI_MSME_MODEL decides when it is set; otherwise the
    business model follows the app-wide switch (model/model_version.py, default v2)."""
    v = os.environ.get("LENDISI_MSME_MODEL", "").strip().lower()
    if v in PATHS:
        return v
    from model.model_version import model_version as app_version
    return app_version()


# Kept for code that reads these names; they always point at the selected version
MODEL_PATH, INFO_PATH = PATHS[model_version()]

DSCR_MIN = 1.25
MAX_TERM_YEARS = 7
MSME_FLAT_RATE = 6.5        # % a year, flat: indicative benchmark for the repayment estimate and DSCR


def monthly_instalment(loan: float, term_years: float, rate: float = MSME_FLAT_RATE) -> float:
    """Flat-rate instalment: (principal + principal x rate x years) / months."""
    return loan * (1 + rate / 100 * term_years) / (term_years * 12)

SHORT_LABELS = {
    "NP_TA": "Return on assets", "TL_TA": "Debt ratio", "WC_TA": "Working capital ÷ assets",
    "CA_CL": "Current ratio", "SALES_TA": "Asset turnover", "OP_TA": "Operating profit ÷ assets",
    "NP_SALES": "Net margin", "OP_SALES": "Operating margin", "QUICK": "Quick ratio",
    "CA_TL": "Current assets ÷ liabilities", "CL_TA": "Short-term debt ÷ assets", "INV_DAYS": "Inventory days",
}
PERCENT = {"NP_TA", "TL_TA", "WC_TA", "OP_TA", "NP_SALES", "OP_SALES", "CL_TA"}


def available(version: str = None) -> bool:
    m, i = PATHS[version or model_version()]
    return os.path.exists(m) and os.path.exists(i)


def _v2_info(raw: dict) -> dict:
    """The v2 candidate's JSON in the shape the app reads (features, threshold, metrics).
    Main evidence is cross-validation and validation; the test numbers are exploratory."""
    dev, val = raw["development_evidence"], raw["development_evidence"]["validation_at_line"]
    t, fair = raw["test_exploratory"], raw["fairness"]
    m = {
        "roc_auc": t["at_line"]["ROC-AUC"], "pr_auc": t["at_line"]["PR-AUC"],
        "cv_auc_mean": dev["cv_5x5_roc_auc_mean"], "cv_auc_std": dev["cv_5x5_roc_auc_sd"],
        "cv_pr_auc_mean": dev["cv_5x5_pr_auc_mean"], "cv_pr_auc_std": dev["cv_5x5_pr_auc_sd"],
        "val_roc_auc": val["ROC-AUC"], "val_pr_auc": val["PR-AUC"], "val_recall": val["recall"],
        "val_precision": val["precision"], "val_flagged": val["flagged"],
        "recall": t["at_line"]["recall"], "precision": t["at_line"]["precision"], "f1": t["at_line"]["F1"],
        "accuracy": t["accuracy"], "approval_rate": t["approval_rate"], "bankrupt_rate_test": t["bankrupt_rate"],
        "false_alarms_per_catch": t["at_line"]["false alarms per failure caught"],
        "brier_skill": t["at_line"]["Brier skill score"],
        "DIR_small_large": fair["test"]["DIR"], "EOD_small_large": fair["test"]["EOD"],
        "DIR_small_large_val": fair["validation"]["DIR"], "EOD_small_large_val": fair["validation"]["EOD"],
        "EOD_ci_val": fair["validation"]["EOD_ci95"], "EOD_ci_test": fair["test"]["EOD_ci95"],
    }
    return {**raw, "version": "v2", "metrics": m, "fairness_result": fair["result"]}


@functools.lru_cache(maxsize=4)
def _bundle(version, stamp):
    from xgboost import XGBClassifier
    model_path, info_path = PATHS[version]
    model = XGBClassifier()
    model.load_model(model_path)
    if version == "v2":
        from model.v2.msme_features import load_info
        info = _v2_info(load_info(info_path))
    else:
        info = {**joblib.load(info_path), "version": "v1"}
    return model, info


def load_bundle(version: str = None):
    version = version or model_version()
    model_path, info_path = PATHS[version]
    return _bundle(version, (os.path.getmtime(model_path), os.path.getmtime(info_path)))


def risk_limit_pct(version: str = None) -> float:
    _, info = load_bundle(version)
    return info["threshold"] * 100


def fmt_ratio(name, value) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    if name in PERCENT:
        return f"{value:.0%}"
    if name == "INV_DAYS":
        return f"{value:.0f} days"
    return f"{value:.2f}"


def validate(f: dict) -> list:
    errors = []
    if f["revenue"] <= 0:
        errors.append("Annual revenue must be more than zero.")
    if f["total_assets"] <= 0:
        errors.append("Total assets must be more than zero.")
    if f["current_assets"] > f["total_assets"]:
        errors.append("Current assets cannot be more than total assets.")
    if f["current_liabilities"] > f["total_liabilities"]:
        errors.append("Current liabilities cannot be more than total liabilities.")
    if f["inventory"] > f["current_assets"]:
        errors.append("Inventory is part of current assets, so it cannot be larger.")
    if f["operating_profit"] < f["net_profit"] - 1e-9 and f["net_profit"] > 0:
        pass   # possible (e.g. other income); allowed
    if f["loan_amount"] <= 0:
        errors.append("Enter the loan amount you want.")
    return errors


ACCOUNT_KEYS = ("revenue", "operating_profit", "net_profit", "total_assets", "total_liabilities",
                "current_assets", "current_liabilities", "inventory")


def _ratio_frame(acc: dict, info: dict) -> pd.DataFrame:
    """The model's input row. v2 uses the shared prepare() that training used; v1 its own ratios."""
    if info.get("version") == "v2":
        from model.v2.msme_features import prepare
        return prepare({k: acc[k] for k in ACCOUNT_KEYS}, info)
    r = ratios_from_accounts(*(acc[k] for k in ACCOUNT_KEYS))
    return pd.DataFrame([r])[info["features"]]


def _p_bankrupt(acc: dict, version: str = None) -> float:
    model, info = load_bundle(version)
    return float(model.predict_proba(_ratio_frame(acc, info))[0, 1])


def _grouped(rows: list, info: dict) -> list:
    """Per-ratio SHAP rows → grouped reasons (TreeSHAP values add up). Each group keeps its
    ratios underneath, and says whether they pulled in opposite directions."""
    from model.v2.msme_features import group_contributions
    by_name = {r["feature"]: r for r in rows}
    out = []
    for g in group_contributions({r["feature"]: r["points"] for r in rows}, info["explanation_groups"], tol=0.05):
        members = [by_name[f] for f, _ in g["members"]]
        if g["name"] in info["explanation_groups"]:
            out.append({"feature": g["name"], "label": GROUP_LABELS.get(g["name"], g["name"]), "value": "",
                        "long": "; ".join(m["long"] for m in members), "points": g["value"],
                        "members": members, "mixed": g["mixed"], "group": True})
        else:                       # a ratio shown on its own (revenue ÷ assets, inventory days)
            out.append({**members[0], "members": [members[0]], "mixed": False, "group": False})
    return out


def _shap_points(X: pd.DataFrame, version: str = None):
    """TreeSHAP in percentage points of failure risk (positive = raised the
    risk). base + sum(points) = the applicant's risk %."""
    import xgboost as xgb
    model, info = load_bundle(version)
    booster = model.get_booster()
    # Use the same trees as predict_proba (training stopped early at best_iteration)
    best = getattr(model, "best_iteration", None)
    rng = (0, best + 1) if best is not None else (0, 0)
    contribs = booster.predict(xgb.DMatrix(X, feature_names=booster.feature_names),
                               pred_contribs=True, iteration_range=rng)[0]
    vals = contribs[:-1]
    base_logit = float(contribs[-1])
    total = float(vals.sum())
    base_p = 1 / (1 + math.exp(-base_logit))
    p = 1 / (1 + math.exp(-(base_logit + total)))
    k = (p - base_p) / total if abs(total) > 1e-12 else p * (1 - p)
    pts = vals * k * 100
    rows = []
    for name, v, raw in zip(info["features"], pts, X.iloc[0].values):
        rows.append({"feature": name, "label": SHORT_LABELS.get(name, name), "long": READABLE.get(name, name),
                     "value": fmt_ratio(name, raw), "points": float(v)})
    rows.sort(key=lambda r: -abs(r["points"]))
    return base_p * 100, rows


def dscr_of(acc: dict, loan: float, term_years: float, existing_monthly: float):
    instal = monthly_instalment(loan, term_years)
    annual_service = 12 * (instal + existing_monthly)
    return (acc["operating_profit"] / annual_service if annual_service > 0 else float("inf")), instal


def _health_options(acc: dict, thr: float, version: str = None) -> list:
    """Smallest single change that brings the failure risk under the limit,
    each verified with the model. Holding everything else the same."""
    opts = []

    def first_pass(candidates, apply):
        for x in candidates:
            a = apply(dict(acc), x)
            if a is None:
                continue
            if _p_bankrupt(a, version) < thr:
                return x, a
        return None, None

    # 1. Pay down short-term debt with cash (assets and liabilities both fall)
    cash_like = max(acc["current_assets"] - acc["inventory"], 0)
    cl = acc["current_liabilities"]
    steps = [round(cl * f / 1000) * 1000 for f in np.arange(0.05, 0.96, 0.05)]
    def pay(a, d):
        if d <= 0 or d > cash_like:
            return None
        for k in ("current_liabilities", "total_liabilities", "current_assets", "total_assets"):
            a[k] = a[k] - d
        return a
    x, _ = first_pass(steps, pay)
    if x:
        opts.append({"badge": "Pay down short-term debt", "easy": False,
                     "changes": [{"label": "Current liabilities (RM)", "from": f"{cl:.0f}", "to": f"{cl - x:.0f}"}],
                     "note": f"Using RM {x:,.0f} of cash to repay debt due within 12 months. "
                             "Checked with the model: this alone brings the risk under the limit."})

    # 2. Owner puts in more capital (cash in, no new debt)
    tl = max(acc["total_liabilities"], 1)
    steps = [round(tl * f / 1000) * 1000 for f in np.arange(0.05, 2.01, 0.05)]
    def inject(a, x):
        if x <= 0:
            return None
        a["current_assets"] += x
        a["total_assets"] += x
        return a
    x, _ = first_pass(steps, inject)
    if x:
        opts.append({"badge": "Add owner's capital", "easy": False,
                     "changes": [{"label": "New owner's capital (RM)", "from": "0", "to": f"{x:.0f}"}],
                     "note": f"Putting RM {x:,.0f} of your own money into the business (no new debt). "
                             "Checked with the model: this alone brings the risk under the limit."})

    # 3. Higher profit (operating and net profit both rise)
    rev = acc["revenue"]
    steps = [round(rev * f / 1000) * 1000 for f in np.arange(0.01, 0.41, 0.01)]
    def profit(a, x):
        if x <= 0:
            return None
        a["operating_profit"] += x
        a["net_profit"] += x
        return a
    x, _ = first_pass(steps, profit)
    if x:
        np0 = acc["net_profit"]
        opts.append({"badge": "Improve yearly profit", "easy": False,
                     "changes": [{"label": "Net profit per year (RM)", "from": f"{np0:.0f}", "to": f"{np0 + x:.0f}"}],
                     "note": f"About RM {x:,.0f} more profit a year (operating and net). "
                             "Checked with the model: this alone brings the risk under the limit."})
    return opts


def _dscr_options(acc: dict, loan: float, years: float, existing: float) -> list:
    opts = []
    room_monthly = acc["operating_profit"] / DSCR_MIN / 12 - existing
    months = years * 12
    if room_monthly > 0:
        # the largest loan whose flat-rate instalment fits the room
        max_loan = math.floor(room_monthly * months / (1 + MSME_FLAT_RATE / 100 * years) / 1000) * 1000
        if 0 < max_loan < loan:
            opts.append({"badge": "Borrow less", "easy": True,
                         "changes": [{"label": "Loan amount (RM)", "from": f"{loan:.0f}", "to": f"{max_loan:.0f}"}],
                         "note": f"At RM {max_loan:,.0f} over the same {years:g} years, profit covers repayments "
                                 f"{DSCR_MIN}× or more."})
        # shortest term n with loan (1 + r n) / (12 n) <= room, i.e. n >= loan / (12 room - loan r)
        denom = 12 * room_monthly - loan * MSME_FLAT_RATE / 100
        n = math.ceil(loan / denom) if denom > 0 else None
        if n and years < n <= MAX_TERM_YEARS:
            opts.append({"badge": "Longer repayment period", "easy": True,
                         "changes": [{"label": "Loan term (years)", "from": f"{years:g}", "to": f"{n}"}],
                         "note": f"Spreading RM {loan:,.0f} over {n} years brings the monthly repayment within reach."})
    instal = monthly_instalment(loan, years)
    max_existing = math.floor((acc["operating_profit"] / DSCR_MIN / 12 - instal) / 100) * 100
    if 0 <= max_existing < existing:
        opts.append({"badge": "Clear some existing loans", "easy": False,
                     "changes": [{"label": "Existing monthly loan repayments (RM)", "from": f"{existing:.0f}",
                                  "to": f"{max_existing:.0f}"}],
                     "note": f"With existing repayments at RM {max_existing:,.0f} a month, the new loan is covered {DSCR_MIN}×."})
    need_op = math.ceil(DSCR_MIN * 12 * (instal + existing) / 1000) * 1000
    if need_op > acc["operating_profit"]:
        opts.append({"badge": "Higher operating profit", "easy": False,
                     "changes": [{"label": "Operating profit per year (RM)", "from": f"{acc['operating_profit']:.0f}",
                                  "to": f"{need_op:.0f}"}],
                     "note": f"At RM {need_op:,.0f} operating profit a year, repayments are covered {DSCR_MIN}×."})
    return opts


def assess(f: dict, version: str = None) -> dict:
    """Full MSME assessment for the form values f (all RM, per year except monthly repayments).
    version: 'v1' or 'v2'; None = the switch (LENDISI_MSME_MODEL, default v1)."""
    version = version or model_version()
    model, info = load_bundle(version)
    thr = info["threshold"]
    acc = {k: float(f[k]) for k in ACCOUNT_KEYS}
    X = _ratio_frame(acc, info)
    p = float(model.predict_proba(X)[0, 1])
    health_ok = p < thr

    loan, years, existing = float(f["loan_amount"]), float(f["term_years"]), float(f["existing_monthly"])
    dscr, instal = dscr_of(acc, loan, years, existing)
    dscr_ok = dscr >= DSCR_MIN

    base, ratio_factors = _shap_points(X, version)
    factors = _grouped(ratio_factors, info) if version == "v2" else ratio_factors
    options = []
    if not health_ok:
        options += _health_options(acc, thr, version)
    if not dscr_ok:
        options += _dscr_options(acc, loan, years, existing)
    for i, o in enumerate(options):
        o["badge"] = f"Option {i + 1} — {o['badge']}"

    reasons = (["health"] if not health_ok else []) + (["dscr"] if not dscr_ok else [])
    return {
        "approved": health_ok and dscr_ok, "health_ok": health_ok, "dscr_ok": dscr_ok,
        "p_bankrupt": p, "risk_pct": p * 100, "limit_pct": thr * 100, "threshold": thr,
        "dscr": dscr, "dscr_min": DSCR_MIN, "instalment": instal, "decline_reasons": reasons,
        "shap_base": base, "shap": factors, "shap_ratios": ratio_factors, "options": options,
        "ratios": {c: float(X.iloc[0][c]) for c in info["features"]},
        "metrics": info["metrics"], "model_version": version,
    }
