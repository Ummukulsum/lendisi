# ============================================================
# model/predict_car.py — car financing (hire purchase) eligibility check
#
# An early, indicative check before the applicant goes to a bank.
#
#   Layer 1  rules (model/car_policy.py). A legal failure stops here:
#            "can't be financed as entered". A policy failure gives
#            "Unlikely" whatever the model says.
#   Layer 2  the repayment model (model/predict.py, Home Credit) gives
#            P(default), the main signal. Adapted for car loans:
#              - instalment ÷ loan (ANNUITY_CREDIT_RATIO) is fixed at the
#                training median: its learned effect is jagged and not
#                monotonic (tests/car_model_checks.py, section 3b)
#              - credit enquiries are NOT a model input: more enquiries
#                lower the model's risk, which is backwards (section 4).
#                They are a rule flag instead.
#              - every numeric input is checked against the range the
#                model was trained on; anything outside is flagged/logged
#   Outcome  likely / borderline / unlikely / not_possible
#            The model alone can never give "Unlikely": on held-out data,
#            3 in 4 people it flags at its threshold went on to repay
#            (precision 0.24). High model risk gives "Borderline" with
#            the reasons; "Unlikely" comes only from a rule the applicant
#            can check and act on.
#   Paths    one change each, re-checked against the rules AND the model
#
# Deal features (LTV, tenure, car age) stay in the rules and the
# explanation. They are not model inputs: no available dataset links
# them to repayment outcomes.
# ============================================================

import logging
import os
from functools import lru_cache

import numpy as np
import pandas as pd
import xgboost as xgb

from model import predict as P
from model.car_policy import CAR_POLICY, check_rules, failed, loan_figures, max_tenure, policy

log = logging.getLogger("lendisi.car")
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

from model.outcomes import CAR as _CAR_OUTCOME, LABEL as _OUTCOME_LABEL
# The car bands keep their internal names; applicants see the shared outcome words
OUTCOMES = {band: _OUTCOME_LABEL[o] for band, o in _CAR_OUTCOME.items()}
RANK = {"not_possible": 0, "unlikely": 1, "borderline": 2, "likely": 3}

# SHAP groups: model columns -> one plain label the applicant recognises
GROUPS = [
    ("Late payments (CCRIS/CTOS)", ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_MEAN"]),
    ("Repayments vs income (DSR)", ["DEBT_INCOME_RATIO"]),
    ("Loan vs monthly income", ["LOAN_INCOME_RATIO"]),
    ("Years in current job", ["DAYS_EMPLOYED", "YEARS_EMPLOYED"]),
    ("Employment type", ["NAME_INCOME_TYPE"]),
    ("Age", ["DAYS_BIRTH", "AGE_YEARS"]),
    ("Dependants", ["CNT_FAM_MEMBERS", "CNT_CHILDREN"]),
    ("Education", ["NAME_EDUCATION_TYPE"]),
    ("Repayment speed (fixed for car loans)", ["ANNUITY_CREDIT_RATIO"]),
]
NOT_ASKED = "Miscellaneous (not asked)"        # inputs the form never asks for, set to typical values

# Model inputs that come from the applicant's answers (checked for range)
FROM_ANSWERS = {
    "DEBT_INCOME_RATIO": "Repayments vs income (DSR)",
    "LOAN_INCOME_RATIO": "Loan vs monthly income",
    "AGE_YEARS": "Age",
    "YEARS_EMPLOYED": "Years in current job",
    "CNT_CHILDREN": "Dependants",
    "CNT_FAM_MEMBERS": "Family size",
    "EXT_SOURCE_MEAN": "Credit record (from late payments)",
}


# ── Cached reference data ──────────────────────────────────────
def _stamp():
    p = os.path.join(MODEL_DIR, "X_test.csv")
    return os.path.getmtime(p) if os.path.exists(p) else 0, P._artefact_stamp()


@lru_cache(maxsize=2)
def _reference(stamp):
    """Training-range table, the median repayment speed and the borderline
    band, all from the 30,000-row held-out sample (model/X_test.csv)."""
    b = P.load_model()
    X = pd.read_csv(os.path.join(MODEL_DIR, "X_test.csv"))
    ranges = {c: dict(min=float(X[c].min()), p01=float(X[c].quantile(.01)),
                      p99=float(X[c].quantile(.99)), max=float(X[c].max()))
              for c in b["num_features"] if c in X}
    thr = float(P.load_threshold())
    p = b["model"].predict_proba(b["preprocessor"].transform(X[b["all_features"]]))[:, 1]
    band_lo = float(np.percentile(p[p < thr], policy("borderline_percentile")))
    return dict(ranges=ranges, annuity_median=float(X["ANNUITY_CREDIT_RATIO"].median()),
                threshold=thr, band_lo=band_lo, n=len(X))


def reference():
    return _reference(_stamp())


# ── Model layer ────────────────────────────────────────────────
def _model_form(f, fig):
    """The car form in the shape model/predict.py expects."""
    return {
        "income": f["net_income"], "loan_amount": fig["loan"], "loan_annuity": fig["instalment"],
        "monthly_debt": f["commitments"], "loan_term_years": f["term_years"], "age": f["age"],
        "years_employed": f["years_employed"], "dependants": f["dependants"],
        "employment_type": f["employment_type"], "education": f["education"],
        "late_payments": f["late_payments"],
    }


def model_rows(forms, figs):
    b, ref = P.load_model(), reference()
    rows = [P.build_input_dataframe(_model_form(f, g), b) for f, g in zip(forms, figs)]
    X = pd.concat(rows, ignore_index=True)
    X["ANNUITY_CREDIT_RATIO"] = ref["annuity_median"]        # see header: fixed for car loans
    # Enquiries stay at the training fill value; they are a rule flag here.
    return X


def p_default(X):
    b = P.load_model()
    return b["model"].predict_proba(b["preprocessor"].transform(X))[:, 1]


def range_check(X_row):
    """Every numeric model input against the held-out data's range.
    'outside' = beyond the min/max the model has seen; 'rare' = beyond
    the 1st-99th percentile. Logged so drift can be monitored."""
    ref = reference()["ranges"]
    flags = []
    for c, r in ref.items():
        v = X_row[c].iloc[0]
        if pd.isna(v):
            continue
        v = float(v)
        status = "outside" if (v < r["min"] or v > r["max"]) else "rare" if (v < r["p01"] or v > r["p99"]) else None
        if c == "ANNUITY_CREDIT_RATIO" or not status:
            continue
        flags.append(dict(feature=c, label=FROM_ANSWERS.get(c, c), value=v, status=status,
                          range=f"{r['p01']:.3g} to {r['p99']:.3g} (1st-99th percentile)"))
    for fl in flags:
        log.warning("car input %s=%.4f is %s the training data's range", fl["feature"], fl["value"],
                    "outside" if fl["status"] == "outside" else "at the edge of")
    return flags


def _shap_points(X_row):
    """Grouped SHAP in percentage points of P(default); sums exactly."""
    b = P.load_model()
    Z = b["preprocessor"].transform(X_row)
    contrib = b["model"].get_booster().predict(xgb.DMatrix(Z), pred_contribs=True)[0]
    vals, base_logit = contrib[:-1], float(contrib[-1])
    sig = lambda z: 1 / (1 + np.exp(-z))
    total = float(vals.sum())
    base_p, p = sig(base_logit), sig(base_logit + total)
    k = (p - base_p) / total if abs(total) > 1e-12 else p * (1 - p)
    pts = dict(zip(b["all_features"], vals * k * 100))
    used, rows = set(), []
    for label, cols in GROUPS:
        cols = [c for c in cols if c in pts]
        used.update(cols)
        rows.append(dict(label=label, points=float(sum(pts[c] for c in cols))))
    rows.append(dict(label=NOT_ASKED, points=float(sum(v for c, v in pts.items() if c not in used))))
    rows = sorted(rows, key=lambda r: -abs(r["points"]))
    return float(base_p * 100), rows


# ── Assessment ─────────────────────────────────────────────────
def _decide(f, fig, rules, p):
    """Outcome band and the reasons behind it.
    reasons: rule ids that make it 'unlikely' / 'not_possible'
    flags:   what makes it 'borderline' (dsr, model, model_high, enquiries)"""
    ref = reference()
    reasons, flags, notes = [], [], []
    if failed(rules, "legal"):
        return "not_possible", [r["id"] for r in failed(rules, "legal")], flags, notes
    reasons += [r["id"] for r in failed(rules, "policy")]
    if reasons:
        return "unlikely", reasons, flags, notes

    ok, near = policy("dsr_ok_pct"), policy("dsr_near_points")
    if fig["dsr_pct"] > ok:
        flags.append("dsr")
    elif fig["dsr_pct"] > ok - near:
        notes.append("dsr_near")
    if p is not None and p >= ref["threshold"]:
        flags.append("model_high")      # at/above the model's threshold: caution, never "unlikely"
    elif p is not None and p >= ref["band_lo"]:
        flags.append("model")
    if f.get("enquiries", 0) >= policy("enquiries_flag"):
        flags.append("enquiries")
    return ("borderline" if flags else "likely"), reasons, flags, notes


def evaluate(forms, use_model=True):
    """Rules + model for many forms at once (used by assess and the paths).
    use_model=False gives the rules-only result (tests/car_rules_vs_model.py)."""
    figs = [loan_figures(f) for f in forms]
    rules = [check_rules(f, g) for f, g in zip(forms, figs)]
    run = [i for i, r in enumerate(rules) if not failed(r, "legal")] if use_model else []
    ps = [None] * len(forms)
    if run:
        X = model_rows([forms[i] for i in run], [figs[i] for i in run])
        for i, p in zip(run, p_default(X)):
            ps[i] = float(p)
    out = []
    for f, g, r, p in zip(forms, figs, rules, ps):
        band, reasons, flags, notes = _decide(f, g, r, p)
        out.append(dict(outcome=band, reasons=reasons, flags=flags, notes=notes, fig=g, rules=r, p=p))
    return out


def assess(f):
    ref = reference()
    ev = evaluate([f])[0]
    res = {
        **ev,
        "outcome_label": OUTCOMES[ev["outcome"]],
        "threshold_pct": ref["threshold"] * 100,
        "band_lo_pct": ref["band_lo"] * 100,
        "risk_pct": None if ev["p"] is None else ev["p"] * 100,
        "shap_base": None, "shap": [], "range_flags": [],
        "policy": {k: dict(v) for k, v in CAR_POLICY.items()},
        "metrics": _repayment_metrics(),
    }
    if ev["p"] is not None:
        X = model_rows([f], [ev["fig"]])
        res["shap_base"], res["shap"] = _shap_points(X)
        res["range_flags"] = range_check(X)
        # Reference signal for analysts only, never shown to the applicant
        try:
            res["analyst_approval_chance"] = float(P.approval_chance(_model_form(f, ev["fig"]))[0])
        except Exception:                                    # approval model optional
            res["analyst_approval_chance"] = None
    res["paths"] = paths(f, res)
    return res


@lru_cache(maxsize=1)
def _metrics_cached(stamp):
    path = os.path.join(MODEL_DIR, "training_report.txt")
    m = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            parts = line.strip().split(":")
            if len(parts) == 2 and parts[0].strip() in ("precision", "recall", "roc_auc"):
                try:
                    m[parts[0].strip()] = float(parts[1])
                except ValueError:
                    pass
    return m


def _repayment_metrics():
    return _metrics_cached(P._artefact_stamp())


# ── Paths to a better result ───────────────────────────────────
def _first_reaching(base_f, values, make, target):
    """Smallest change (values in order of size) whose result satisfies
    target(ev). Coarse grid in one batch, then a finer batch in between."""
    if not values:
        return None, None
    forms = [make(base_f, v) for v in values]
    evs = evaluate(forms)
    for i, ev in enumerate(evs):
        if target(ev):
            if i > 0 and isinstance(values[i], (int, float)) and isinstance(values[i - 1], (int, float)):
                fine = list(np.linspace(values[i - 1], values[i], 12)[1:])
                fev = evaluate([make(base_f, v) for v in fine])
                for v, e in zip(fine, fev):
                    if target(e):
                        return v, e
            return values[i], ev
    return None, None


def _round_up(x, step):
    return float(np.ceil(x / step) * step)


def paths(f, res):
    """One change each, re-checked against the rules and the model.
    Aim for 'likely'; if no single change gets there, show changes that
    reach 'borderline' from 'unlikely'. Never age, gender, education or
    employment type."""
    now = RANK[res["outcome"]]
    if res["outcome"] == "likely":
        return []
    out = []
    price, fig = f["car_price"], res["fig"]

    def card(kind, badge, change, ev, note, checked="Re-checked with the rules and the model"):
        out.append(dict(kind=kind, badge=badge, change=change, outcome=ev["outcome"],
                        outcome_label=OUTCOMES[ev["outcome"]], note=note, checked=checked,
                        instalment=ev["fig"]["instalment"], dsr_pct=ev["fig"]["dsr_pct"]))

    reach = lambda rank: (lambda ev: RANK[ev["outcome"]] >= rank)
    targets = [reach(RANK["likely"])] + ([reach(RANK["borderline"])] if now < RANK["borderline"] else [])
    # Borderline for several reasons: no single change may reach Likely, so also
    # show a change that clears the DSR reason on its own.
    other = [x for x in res["flags"] if x != "dsr"]
    if res["outcome"] == "borderline" and "dsr" in res["flags"] and other:
        targets.append(lambda ev: ev["outcome"] == "borderline" and "dsr" not in ev["flags"])
    still = ("" if not other else " Clears the DSR reason; still Borderline because of "
             + ", ".join({"model": "the repayment risk", "model_high": "the repayment risk",
                          "enquiries": "recent credit enquiries"}[x] for x in other) + ".")

    def search(kind, values, make, describe, badge):
        for t in targets:
            v, ev = _first_reaching(f, values, make, t)
            if v is not None:
                change, note = describe(v, ev)
                card(kind, badge, change, ev, note + (still if ev["outcome"] == "borderline" == res["outcome"] else ""))
                return

    # 1. Bigger deposit (up to savings, or half the price if savings not given)
    cap = min(price, f["savings"]) if f.get("savings") else price * 0.5
    start = max(f["deposit"], price * policy("deposit_min_pct") / 100)
    deps = [d for d in np.linspace(start, cap, 40) if d >= f["deposit"]] if cap > f["deposit"] else []
    search("deposit", deps, lambda b, v: {**b, "deposit": _round_up(v, 100)},
           lambda v, ev: (f"Deposit: RM {f['deposit']:,.0f} → **RM {_round_up(v, 100):,.0f}**",
                          f"Loan RM {ev['fig']['loan']:,.0f}; instalment about RM {ev['fig']['instalment']:,.0f} "
                          f"a month; DSR {ev['fig']['dsr_pct']:.0f}%."),
           "A bigger deposit")

    # 2. A cheaper car, same deposit percentage (at least the legal minimum)
    dep_pct = max(fig["deposit_pct"], policy("deposit_min_pct")) / 100
    prices = list(np.linspace(price, max(10_000, price * 0.3), 40)[1:])
    search("price", prices,
           lambda b, v: {**b, "car_price": float(np.floor(v / 100) * 100),
                         "deposit": float(np.ceil(np.floor(v / 100) * 100 * dep_pct / 100) * 100)},
           lambda v, ev: (f"Car price: RM {price:,.0f} → **RM {np.floor(v / 100) * 100:,.0f}**",
                          f"With a {dep_pct * 100:.0f}% deposit: instalment about RM "
                          f"{ev['fig']['instalment']:,.0f} a month; DSR {ev['fig']['dsr_pct']:.0f}%."),
           "A cheaper car")

    # 3. A different tenure, closest to the current one first
    tmax = max_tenure(f.get("is_new", True))
    if not f.get("is_new", True):
        tmax = min(tmax, policy("used_car_age_plus_tenure_years") - f.get("car_age", 0))
    tmax = min(tmax, policy("max_age_at_end") - f["age"])
    years = sorted([y for y in range(1, int(tmax) + 1) if y != f["term_years"]],
                   key=lambda y: (abs(y - f["term_years"]), y))
    if years:
        evs = evaluate([{**f, "term_years": y} for y in years])
        for t in targets:
            hit = next(((y, e) for y, e in zip(years, evs) if t(e)), None)
            if hit:
                y, e = hit
                extra = e["fig"]["total_interest"] - fig["total_interest"]
                card("tenure", "A different tenure",
                     f"Tenure: {f['term_years']:g} → **{y} years**", e,
                     f"Instalment RM {fig['instalment']:,.0f} → RM {e['fig']['instalment']:,.0f} a month. "
                     f"Total interest {'+' if extra >= 0 else '−'}RM {abs(extra):,.0f} "
                     f"({'more' if extra >= 0 else 'less'} over the loan)."
                     + (still if e["outcome"] == "borderline" == res["outcome"] else ""))
                break

    # 4. Clear or reduce existing debts
    if f["commitments"] > 0:
        cuts = list(np.linspace(f["commitments"], 0, 41)[1:])
        search("debt", cuts, lambda b, v: {**b, "commitments": float(np.floor(v / 10) * 10)},
               lambda v, ev: (f"Existing commitments: RM {f['commitments']:,.0f} → "
                              f"**RM {np.floor(v / 10) * 10:,.0f}** a month",
                              f"Clear or settle debts worth RM {f['commitments'] - np.floor(v / 10) * 10:,.0f} "
                              f"a month in repayments; DSR {ev['fig']['dsr_pct']:.0f}%."),
               "Clear a debt")

    # 5. Longer term: a clean repayment record
    if f["late_payments"] != "none" and res["outcome"] != "not_possible":
        for better in [k for k in P.CREDIT_HISTORY_OPTIONS if k != f["late_payments"]][:1]:
            ev = evaluate([{**f, "late_payments": better}])[0]
            if RANK[ev["outcome"]] > now:
                card("history", "Longer term: a clean record",
                     f"Late payments: {P.CREDIT_HISTORY_OPTIONS[f['late_payments']][0]} → "
                     f"**{P.CREDIT_HISTORY_OPTIONS[better][0]}**", ev,
                     "Pay every bill on time for 12 months, then check again.",
                     checked="Re-checked with the model; takes about 12 months")

    # 6. Advice only: recent credit applications
    if "enquiries" in res["flags"]:
        out.append(dict(kind="enquiries", badge="Pause new credit applications",
                        change=f"Credit enquiries: {f['enquiries']} in 12 months",
                        outcome=None, outcome_label=None,
                        note="Each application leaves an enquiry on your report. Avoid new applications for "
                             "about 6 months; banks read many recent enquiries as credit hunger.",
                        checked="Advice only: enquiries are not a model input", instalment=None, dsr_pct=None))

    # Legal fixes when the deal cannot be financed as entered
    if res["outcome"] == "not_possible":
        # Only fixes for the legal rule that failed. A rate above the cap is
        # never "fixed" by changing tenure: the lender must quote a legal rate.
        legal = {r["id"] for r in failed(res["rules"], "legal")}
        keep = {"deposit"} if "deposit" in legal else set()
        keep |= {"tenure"} if "tenure" in legal else set()
        out = [] if "eir" in legal else [o for o in out if o["kind"] in keep]
        for r in failed(res["rules"], "legal"):
            if r["id"] == "deposit" and not any(o["kind"] == "deposit" for o in out):
                need = _round_up(price * policy("deposit_min_pct") / 100, 100)
                ev = evaluate([{**f, "deposit": need}])[0]
                card("deposit", "Meet the legal deposit",
                     f"Deposit: RM {f['deposit']:,.0f} → **RM {need:,.0f}**", ev,
                     "The minimum deposit by law. The result shown is after this change.")
            if r["id"] == "eir":
                out.append(dict(kind="eir", badge="A rate within the legal cap",
                                change=f"EIR {f['eir_pct']:.2f}% → at most {r['limit'].split()[-1]}",
                                outcome=None, outcome_label=None,
                                note="Lenders cannot charge above the cap for new hire-purchase loans. "
                                     "Check the rate you were quoted.", checked="Legal rule",
                                instalment=None, dsr_pct=None))
    return out
