# ============================================================
# model/v2/approval_features.py
#
# Shared feature preparation for the v2 approval models (cash and card).
# Specification: approval_feature_dictionary.md, revision 2, approved 12 Dec 2026.
# Imported by the preprocessing notebook, the training notebooks and,
# once v2 is integrated, the app, so they can never compute inputs differently.
#
# Everything here is deterministic: no step looks at REFUSED or is fitted to data.
# Groupings, the tenure rule and the split are reused from repayment v2
# (repay_features.py, repay_v2_split.json, repay_v2_cv_folds.json), unchanged.
# ============================================================
import json

import numpy as np
import pandas as pd

import repay_features as rf

ID, PREV_ID, TARGET = "SK_ID_CURR", "SK_ID_PREV", "REFUSED"
DAYS_PER_YEAR = rf.DAYS_PER_YEAR
SENTINEL_DAYS_EMPLOYED = rf.SENTINEL_DAYS_EMPLOYED

PREV_COLUMNS = [PREV_ID, ID, "NAME_CONTRACT_TYPE", "NAME_CONTRACT_STATUS", "AMT_APPLICATION", "AMT_CREDIT",
                "AMT_ANNUITY", "CNT_PAYMENT", "DAYS_DECISION"]
EXT_BLOCK = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
APP_COLUMNS = [ID, "DAYS_BIRTH", "DAYS_EMPLOYED", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "CNT_CHILDREN",
               "AMT_INCOME_TOTAL", "CODE_GENDER"] + EXT_BLOCK

PRODUCTS = {"Cash loans": "cash", "Revolving loans": "card"}

# ── Feature sets (specification §6) ──────────────────────────────────────────────────────
EMP = rf._one_hot_names("emp", rf.EMPLOYMENT_LEVELS)
EDU = rf._one_hot_names("edu", rf.EDUCATION_LEVELS)
PROFILE = ["AGE_YEARS", "YEARS_EMPLOYED", "CNT_CHILDREN"] + EMP + EDU
D_CASH = ["LOAN_INCOME_RATIO", "TERM_MONTHS"] + PROFILE            # 14 inputs (§6.1)
D_CARD = ["LOAN_INCOME_RATIO"] + PROFILE                           # 13 inputs (§6.2)
FEATURE_SETS = {
    "cash": {"D": D_CASH,                                          # deployable-equivalent (O12 (c))
             "R0": D_CASH + EXT_BLOCK,                             # research: + external scores (O2)
             "DT": ["TERM_MONTHS", "AGE_YEARS", "YEARS_EMPLOYED", "LOG_REQUESTED_AMOUNT"]},   # research only
    "card": {"D": D_CARD,
             "R0": D_CARD + EXT_BLOCK,
             "DT": ["AGE_YEARS", "YEARS_EMPLOYED", "LOG_REQUESTED_AMOUNT"]},
}
DEPLOYABLE = ("D",)
MONOTONE = {}                    # no monotone constraint on any input (O11)

# Columns that may sit in the saved tables but are never model inputs (§6.4)
NEVER_INPUTS = ["REQUESTED_AMOUNT", "AMOUNT_FROM_LIMIT", "YEARS_BACK", "DAYS_DECISION", "AMT_ANNUITY",
                "AMT_CREDIT", "AMT_APPLICATION", "CNT_PAYMENT", "AMT_INCOME_TOTAL", "tenure_not_started",
                "employment_status", "education", "CODE_GENDER"]


# ── Scope (specification §2–§3) ──────────────────────────────────────────────────────────
def scope(prev: pd.DataFrame) -> pd.DataFrame:
    """Decided cash and revolving applications that state a request, as in the EDA (§3).
    Adds PRODUCT, REFUSED, REQUESTED_AMOUNT and AMOUNT_FROM_LIMIT (1 = substituted AMT_CREDIT)."""
    p = prev[prev["NAME_CONTRACT_STATUS"].isin(["Approved", "Refused"])
             & prev["NAME_CONTRACT_TYPE"].isin(list(PRODUCTS))].copy()
    p[TARGET] = (p["NAME_CONTRACT_STATUS"] == "Refused").astype("int8")
    p["PRODUCT"] = p["NAME_CONTRACT_TYPE"].map(PRODUCTS)
    card = p["PRODUCT"] == "card"
    substituted = card & (p["AMT_APPLICATION"] == 0) & (p["AMT_CREDIT"] > 0)
    p["REQUESTED_AMOUNT"] = p["AMT_APPLICATION"].where(p["AMT_APPLICATION"] > 0)
    p.loc[substituted, "REQUESTED_AMOUNT"] = p.loc[substituted, "AMT_CREDIT"]
    p["AMOUNT_FROM_LIMIT"] = substituted.astype("int8")
    # Inclusion condition inherited from the EDA (§2): a request, an instalment and a term must be recorded.
    # The instalment is NOT a model input.
    keep = p["REQUESTED_AMOUNT"].notna() & p["AMT_ANNUITY"].notna() & p["CNT_PAYMENT"].notna()
    return p[keep]


# ── Features (specification §6) ──────────────────────────────────────────────────────────
def tenure_at_decision(days_employed: pd.Series, days_decision: pd.Series, employment_status: pd.Series):
    """Returns (YEARS_EMPLOYED at the decision, job-not-started flag).
    NaN where the current job started after the decision (A4), for pensioners and people not working, and for the
    365243 placeholder, exactly as repayment (repay_features.years_employed), wound back by DAYS_DECISION."""
    days = days_employed.where(days_employed != SENTINEL_DAYS_EMPLOYED)
    raw = (-days + days_decision) / DAYS_PER_YEAR
    not_started = (raw < 0) & ~employment_status.isin(rf.NO_TENURE)
    years = raw.where(raw >= 0).where(~employment_status.isin(rf.NO_TENURE))
    return years, not_started.astype("int8")


def features(rows: pd.DataFrame) -> pd.DataFrame:
    """Rows in scope joined to the applicant profile → all inputs of all sets, plus bookkeeping columns.
    Index = SK_ID_PREV."""
    r = rows.set_index(PREV_ID)
    if r.index.duplicated().any():
        raise ValueError("duplicate SK_ID_PREV")
    if (r["AMT_INCOME_TOTAL"] <= 0).any():
        raise ValueError("non-positive income")
    emp = rf.map_strict(r["NAME_INCOME_TYPE"], rf.EMPLOYMENT_GROUPS, "NAME_INCOME_TYPE")     # recorded type, all rows (O4)
    edu = rf.map_strict(r["NAME_EDUCATION_TYPE"], rf.EDUCATION_GROUPS, "NAME_EDUCATION_TYPE")
    out = pd.DataFrame(index=r.index)
    out[ID] = r[ID]
    out["PRODUCT"] = r["PRODUCT"]
    out[TARGET] = r[TARGET]
    out["LOAN_INCOME_RATIO"] = r["REQUESTED_AMOUNT"] / r["AMT_INCOME_TOTAL"]
    out["TERM_MONTHS"] = r["CNT_PAYMENT"].astype(float)
    out["AGE_YEARS"] = (-r["DAYS_BIRTH"] + r["DAYS_DECISION"]) / DAYS_PER_YEAR
    out["YEARS_EMPLOYED"], out["tenure_not_started"] = tenure_at_decision(r["DAYS_EMPLOYED"], r["DAYS_DECISION"], emp)
    out["CNT_CHILDREN"] = r["CNT_CHILDREN"].astype(float)
    out = out.join(rf.one_hot(emp, rf.EMPLOYMENT_LEVELS, "emp")).join(rf.one_hot(edu, rf.EDUCATION_LEVELS, "edu"))
    out = out.join(r[EXT_BLOCK])
    out["LOG_REQUESTED_AMOUNT"] = np.log(r["REQUESTED_AMOUNT"])     # A_DT research only: Home Credit currency
    # Bookkeeping and reporting columns (never inputs, §6.4)
    out["REQUESTED_AMOUNT"] = r["REQUESTED_AMOUNT"]
    out["AMOUNT_FROM_LIMIT"] = r["AMOUNT_FROM_LIMIT"]
    out["DAYS_DECISION"] = r["DAYS_DECISION"]
    out["YEARS_BACK"] = np.floor(-r["DAYS_DECISION"] / DAYS_PER_YEAR).astype("int16")      # §8.1
    out["employment_status"] = emp
    out["education"] = edu
    return out


def group_labels(f: pd.DataFrame, gender: pd.Series) -> pd.DataFrame:
    """Fairness labels (§7), never inputs. Index = SK_ID_PREV."""
    g = pd.DataFrame(index=f.index)
    g[ID] = f[ID]
    g["PRODUCT"] = f["PRODUCT"]
    g["gender"] = gender.where(gender.isin(["F", "M"]))      # XNA → missing: out of gender metrics only (A5)
    g["age_band"] = rf.age_band(f["AGE_YEARS"])              # age at the decision
    g["income_type_group"] = f["employment_status"]          # recorded type (later): caveat
    g["education"] = f["education"]
    return g


# ── Split and folds (specification §4) ──────────────────────────────────────────────────
def client_partition(clients: pd.Index, split: dict) -> pd.Series:
    owner = {}
    for part in ("train", "validation", "test"):
        for i in split[part]:
            if i in owner:
                raise ValueError(f"client {i} is in both {owner[i]} and {part}")
            owner[int(i)] = part
    missing = [i for i in clients if i not in owner]
    if missing:
        raise ValueError(f"{len(missing)} clients are not in the repayment split")
    return pd.Series([owner[i] for i in clients], index=clients, name="partition")


def client_folds(path: str) -> pd.Series:
    with open(path, encoding="utf-8") as fh:
        fj = json.load(fh)
    fold = {}
    for k, ids in fj["folds"].items():
        for i in ids:
            if int(i) in fold:
                raise ValueError(f"client {i} is in more than one fold")
            fold[int(i)] = int(k)
    return pd.Series(fold, name="cv_fold")


def build(prev: pd.DataFrame, app: pd.DataFrame, split: dict, folds: pd.Series):
    """Returns (datasets, groups, funnel).
    datasets: {"cash": primary cash, "card": primary card (genuine requested limits, O6 (b)),
               "card_substituted": research-only substituted-limit card rows}."""
    funnel = {"previous_application rows": len(prev), "previous_application clients": int(prev[ID].nunique())}
    decided = prev[prev["NAME_CONTRACT_STATUS"].isin(["Approved", "Refused"])
                   & prev["NAME_CONTRACT_TYPE"].isin(list(PRODUCTS))]
    funnel["decided cash/revolving rows"] = len(decided)
    s = scope(prev)
    funnel["in scope rows"] = len(s)
    funnel["in scope clients"] = int(s[ID].nunique())
    if app[ID].duplicated().any():
        raise ValueError("duplicate SK_ID_CURR in application data")
    has_profile = s[ID].isin(app[ID])
    funnel["no profile rows (excluded, O1)"] = int((~has_profile).sum())
    funnel["no profile clients (excluded, O1)"] = int(s.loc[~has_profile, ID].nunique())
    rows = s[has_profile].merge(app[APP_COLUMNS], on=ID, how="inner", validate="many_to_one")
    f = features(rows)
    funnel["modelling rows"] = len(f)
    funnel["modelling clients"] = int(f[ID].nunique())
    part = client_partition(pd.Index(sorted(f[ID].unique())), split)
    f.insert(1, "partition", f[ID].map(part))
    f.insert(2, "cv_fold", f[ID].map(folds).where(f["partition"] == "train").fillna(-1).astype("int8"))
    groups = group_labels(f, rows.set_index(PREV_ID)["CODE_GENDER"])
    groups.insert(1, "partition", f["partition"])
    groups.insert(2, "dataset", np.where(f["PRODUCT"] == "cash", "cash",
                                         np.where(f["AMOUNT_FROM_LIMIT"] == 1, "card_substituted", "card")))
    datasets = {"cash": f[f["PRODUCT"] == "cash"],
                "card": f[(f["PRODUCT"] == "card") & (f["AMOUNT_FROM_LIMIT"] == 0)],
                "card_substituted": f[(f["PRODUCT"] == "card") & (f["AMOUNT_FROM_LIMIT"] == 1)]}
    return datasets, groups, funnel


def X_y(data: pd.DataFrame, product: str, feature_set: str, partition=None):
    cols = FEATURE_SETS[product][feature_set]
    d = data if partition is None else data[data["partition"] == partition]
    return d[cols], d[TARGET]


# ── Live: one applicant's form → the deployable-equivalent row ───────────────────────────
def prepare(form: dict) -> pd.DataFrame:
    """Form values → one-row DataFrame of the deployable inputs for the applicant's product.
    form keys: loan_type ("credit_line" = card), loan_amount (or card limit), loan_term_years (cash),
               income (monthly), age, employment_type, years_employed, dependants, education.
    The form's card limit is always a requested limit (O6 (b)). No instalment is needed (§2)."""
    card = form.get("loan_type") == rf.CARD_LOAN_TYPE
    emp = rf.FORM_EMPLOYMENT[form["employment_type"]]
    edu = rf.FORM_EDUCATION[form["education"]]
    row = {"LOAN_INCOME_RATIO": float(form["loan_amount"]) / max(float(form["income"]), 1.0),
           "AGE_YEARS": float(form["age"]),
           "YEARS_EMPLOYED": np.nan if emp in rf.NO_TENURE else float(form["years_employed"]),
           "CNT_CHILDREN": float(form["dependants"])}
    if not card:
        row["TERM_MONTHS"] = float(form["loan_term_years"]) * 12
    row.update({f"emp_{lv}": int(emp == lv) for lv in rf.EMPLOYMENT_LEVELS})
    row.update({f"edu_{lv}": int(edu == lv) for lv in rf.EDUCATION_LEVELS})
    cols = FEATURE_SETS["card" if card else "cash"]["D"]
    return pd.DataFrame([row])[cols]
