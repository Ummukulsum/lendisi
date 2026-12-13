# ============================================================
# model/v2/repay_features.py
#
# Shared feature preparation for the v2 repayment model.
# Imported by the preprocessing notebook, the training notebooks and,
# once v2 is approved, the app, so they can never compute inputs
# differently. Specification: repay_feature_dictionary.md (revision 3).
#
# Two kinds of step, kept apart on purpose:
#   * Deterministic (this module builds them): ages, ratios, groupings,
#     one-hot columns with fixed level lists, research history columns.
#     They never look at TARGET or at other applicants.
#   * Learned (fitted later, inside model fitting): QuantileClipper's
#     limits. Fitted on the training rows of each fold, then on the full
#     training partition, stored with the model and applied unchanged to
#     validation, test and live inputs.
#
# The deployable set (D1) and the research sets (R0-R4) are defined in
# FEATURE_SETS. Only D1 may ever be deployed (dictionary section 8.0).
# ============================================================
import json
import os

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold

ID, TARGET = "SK_ID_CURR", "TARGET"
SEED = 42
N_FOLDS = 5
SENTINEL_DAYS_EMPLOYED = 365243          # Home Credit placeholder (~1,000 years) for pensioners / unemployed
DAYS_PER_YEAR = 365.25
CARD_LOAN_TYPE = "credit_line"           # loan_type value for cards on the Lendisi form (model/card_policy.CARD_TYPE)

# ── Groupings (dictionary section 4.2). Fixed in code: nothing is learned. ──────────────
EMPLOYMENT_GROUPS = {                    # Home Credit NAME_INCOME_TYPE → group
    "Working": "Working",
    "Commercial associate": "Commercial associate / self-employed",
    "Businessman": "Commercial associate / self-employed",
    "State servant": "State servant",
    "Pensioner": "Pensioner",
    "Unemployed": "Not working",
    "Student": "Not working",
    "Maternity leave": "Not working",
}
FORM_EMPLOYMENT = {                      # Lendisi form value → group
    "Working": "Working",
    "Businessman": "Commercial associate / self-employed",       # shown as "Self-employed"
    "Commercial associate": "Commercial associate / self-employed",
    "State servant": "State servant",
    "Pensioner": "Pensioner",
    "Unemployed": "Not working",
}
EMPLOYMENT_LEVELS = ["Working", "Commercial associate / self-employed", "State servant", "Pensioner", "Not working"]
NO_TENURE = {"Pensioner", "Not working"}  # YEARS_EMPLOYED is NaN (not applicable) for these groups

EDUCATION_GROUPS = {                     # Home Credit NAME_EDUCATION_TYPE (= form values) → group
    "Lower secondary": "Lower secondary",
    "Secondary / secondary special": "Secondary",
    "Incomplete higher": "Incomplete higher",
    "Higher education": "Higher education",
    "Academic degree": "Higher education",
}
FORM_EDUCATION = dict(EDUCATION_GROUPS)
EDUCATION_LEVELS = ["Lower secondary", "Secondary", "Incomplete higher", "Higher education"]

BUREAU_STATES = ["no_bureau_record", "no_monthly_status", "no_status_in_window", "unusable_window",
                 "clean", "delinquent"]
INST_STATES = ["no_instalment_record", "none_due_in_window", "pending_only", "clean", "late"]
PROXY_LEVELS = ["never_borrowed", "on_time", "late_1_2", "late_3plus", "no_usable_record"]
BAND_LEVELS = ["no usable history", "0", "1-2", "3+"]
AGE_BANDS = ["<25", "25-34", "35-44", "45-54", "55+"]


def _one_hot_names(prefix, levels):
    return [f"{prefix}_{lv}" for lv in levels]


# ── Feature sets (dictionary sections 4 and 8) ───────────────────────────────────────────
RATIOS = ["ANNUITY_INCOME_RATIO", "LOAN_INCOME_RATIO", "ANNUITY_CREDIT_RATIO"]
D1 = (["AGE_YEARS", "YEARS_EMPLOYED", "CNT_CHILDREN", "IS_REVOLVING"] + RATIOS
      + _one_hot_names("emp", EMPLOYMENT_LEVELS) + _one_hot_names("edu", EDUCATION_LEVELS))
EXT_BLOCK = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
BUREAU_BLOCK = (_one_hot_names("bstate", BUREAU_STATES)
                + ["bureau_available", "b_usable_months", "b_usable_account_months", "b_delinquent_months",
                   "b_delinquent_accounts", "b_delinquent_account_months", "b_worst_status"])
INST_BLOCK = (_one_hot_names("istate", INST_STATES)
              + ["inst_available", "i_observed", "i_late", "i_late_rate", "i_max_days_late",
                 "i_avg_days_late", "i_unpaid_overdue"])
PROXY_BLOCK = _one_hot_names("proxy", PROXY_LEVELS)

FEATURE_SETS = {
    "D1": D1,                                    # deployable: the only candidate for Lendisi
    "R0": D1 + EXT_BLOCK,                        # reference: + external scores (not available live)
    "R1": D1 + BUREAU_BLOCK,                     # research: + bureau history
    "R2": D1 + INST_BLOCK,                       # research: + Home Credit instalment history
    "R3": D1 + BUREAU_BLOCK + INST_BLOCK,        # research: + both
    "R4": D1 + PROXY_BLOCK,                      # sensitivity: + bureau proxy for the self-report (never deployed)
}
DEPLOYABLE = ("D1",)

# Monotone directions: +1 risk never falls as the value rises, -1 never rises, 0 none.
# D1 ratios: none (decided 11 Dec 2026). AGE_YEARS / YEARS_EMPLOYED: 0 until decision 8 is taken.
MONOTONE = {c: 0 for c in D1 + EXT_BLOCK + BUREAU_BLOCK + INST_BLOCK + PROXY_BLOCK}
MONOTONE.update({c: +1 for c in ["b_delinquent_months", "b_delinquent_accounts", "b_delinquent_account_months",
                                 "b_worst_status", "i_late", "i_late_rate", "i_max_days_late",
                                 "i_avg_days_late", "i_unpaid_overdue"]})

CLIP_COLUMNS = list(RATIOS)              # learned 1st/99th-percentile clip (inside model fitting)
CLIP_QUANTILES = (0.01, 0.99)

APP_COLUMNS = [ID, TARGET, "DAYS_BIRTH", "DAYS_EMPLOYED", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
               "CNT_CHILDREN", "NAME_CONTRACT_TYPE", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
               "CODE_GENDER"] + EXT_BLOCK


# ── Small helpers ────────────────────────────────────────────────────────────────────────
def map_strict(values: pd.Series, mapping: dict, what: str) -> pd.Series:
    """Map categories with a fixed table; stop with an error on any value the table does not cover."""
    unknown = sorted(set(values.dropna().unique()) - set(mapping))
    if unknown or values.isna().any():
        raise ValueError(f"{what}: values not covered by the fixed mapping: {unknown or ['<missing>']}")
    return values.map(mapping)


def one_hot(values: pd.Series, levels: list, prefix: str) -> pd.DataFrame:
    """One 0/1 column per fixed level. Every value must be one of the levels."""
    bad = sorted(set(values.dropna().unique()) - set(levels))
    if bad or values.isna().any():
        raise ValueError(f"{prefix}: values outside the fixed levels: {bad or ['<missing>']}")
    return pd.DataFrame({f"{prefix}_{lv}": (values == lv).astype("int8") for lv in levels}, index=values.index)


def years_employed(days_employed: pd.Series, employment_status: pd.Series) -> pd.Series:
    """−DAYS_EMPLOYED in years; the 365243 placeholder → NaN; NaN for pensioners and people not working."""
    days = days_employed.where(days_employed != SENTINEL_DAYS_EMPLOYED)
    years = -days / DAYS_PER_YEAR
    return years.where(~employment_status.isin(NO_TENURE))


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, [0, 25, 35, 45, 55, np.inf], labels=AGE_BANDS, right=False).astype("str")


# ── Application features (dictionary 4.1) ────────────────────────────────────────────────
def application_features(app: pd.DataFrame) -> pd.DataFrame:
    """D1 inputs and the R0 external scores, one row per applicant (index = SK_ID_CURR)."""
    a = app.set_index(ID)
    emp = map_strict(a["NAME_INCOME_TYPE"], EMPLOYMENT_GROUPS, "NAME_INCOME_TYPE")
    edu = map_strict(a["NAME_EDUCATION_TYPE"], EDUCATION_GROUPS, "NAME_EDUCATION_TYPE")
    contract = map_strict(a["NAME_CONTRACT_TYPE"], {"Cash loans": 0, "Revolving loans": 1}, "NAME_CONTRACT_TYPE")
    out = pd.DataFrame(index=a.index)
    out["AGE_YEARS"] = -a["DAYS_BIRTH"] / DAYS_PER_YEAR
    out["YEARS_EMPLOYED"] = years_employed(a["DAYS_EMPLOYED"], emp)
    out["CNT_CHILDREN"] = a["CNT_CHILDREN"].astype(float)
    out["IS_REVOLVING"] = contract.astype("int8")
    out["ANNUITY_INCOME_RATIO"] = a["AMT_ANNUITY"] / a["AMT_INCOME_TOTAL"]     # this loan only
    out["LOAN_INCOME_RATIO"] = a["AMT_CREDIT"] / a["AMT_INCOME_TOTAL"]
    out["ANNUITY_CREDIT_RATIO"] = a["AMT_ANNUITY"] / a["AMT_CREDIT"]
    out = out.join(one_hot(emp, EMPLOYMENT_LEVELS, "emp")).join(one_hot(edu, EDUCATION_LEVELS, "edu"))
    out = out.join(a[EXT_BLOCK])
    out["employment_status"] = emp          # kept as text for grouping and reporting, never a model input
    out["education"] = edu
    return out


# ── Research history features (dictionary section 7) ─────────────────────────────────────
def avg_days_late(inst: pd.DataFrame) -> pd.DataFrame:
    """Per applicant, over PAID observed instalments in the window: mean days late (on time = 0).
    Unpaid-overdue instalments are excluded (they are counted in i_unpaid_overdue)."""
    paid = inst[inst["in_window"] & inst["observed"] & inst["status"].isin(["on_time", "late_settled"])]
    days = paid["days_late"].where(paid["status"] == "late_settled", 0.0).clip(lower=0)
    g = days.groupby(paid[ID])
    return pd.DataFrame({"i_avg_days_late": g.mean(), "i_paid_observed": g.size()})


def band(counts: pd.Series, available: pd.Series) -> pd.Series:
    b = pd.cut(counts, [-0.5, 0.5, 2.5, np.inf], labels=BAND_LEVELS[1:]).astype("str")
    return b.where(available, BAND_LEVELS[0])


def history_features(hist: pd.DataFrame, avg: pd.DataFrame) -> pd.DataFrame:
    """Bureau and instalment blocks, bands and the R4 proxy (index = SK_ID_CURR)."""
    h = hist.set_index(ID)
    out = pd.DataFrame(index=h.index)
    out = out.join(one_hot(h["bureau_state"], BUREAU_STATES, "bstate"))
    out["bureau_available"] = h["bureau_state"].isin(["clean", "delinquent"]).astype("int8")
    for c in ["b_usable_months", "b_usable_account_months", "b_delinquent_months", "b_delinquent_accounts",
              "b_delinquent_account_months", "b_worst_status"]:
        out[c] = h[c].astype(float)
    out = out.join(one_hot(h["inst_state"], INST_STATES, "istate"))
    out["inst_available"] = h["inst_state"].isin(["clean", "late"]).astype("int8")
    for c in ["i_observed", "i_late", "i_late_rate", "i_max_days_late", "i_unpaid_overdue"]:
        out[c] = h[c].astype(float)
    a = avg.reindex(out.index)
    out["i_avg_days_late"] = a["i_avg_days_late"].where(out["inst_available"] == 1)
    out["i_paid_observed"] = a["i_paid_observed"].where(out["inst_available"] == 1)    # check column only
    out["b_delinquent_months_band"] = band(out["b_delinquent_months"], out["bureau_available"] == 1)
    out["i_late_band"] = band(out["i_late"], out["inst_available"] == 1)
    state = h["bureau_state"]
    proxy = pd.Series("no_usable_record", index=out.index)
    proxy[state == "no_bureau_record"] = "never_borrowed"
    proxy[state == "clean"] = "on_time"
    dm = out["b_delinquent_months"]
    proxy[(state == "delinquent") & (dm <= 2)] = "late_1_2"
    proxy[(state == "delinquent") & (dm >= 3)] = "late_3plus"
    out["proxy_history"] = proxy
    out = out.join(one_hot(proxy, PROXY_LEVELS, "proxy"))
    out["bureau_state"] = state
    out["inst_state"] = h["inst_state"]
    return out


# ── Fairness and subgroup labels (dictionary 4.3); never model inputs ─────────────────────
def group_labels(app_feats: pd.DataFrame, gender: pd.Series, hist_feats: pd.DataFrame) -> pd.DataFrame:
    g = pd.DataFrame(index=app_feats.index)
    g["gender"] = gender.where(gender.isin(["F", "M"]))        # XNA → missing: out of gender metrics only
    g["age_band"] = age_band(app_feats["AGE_YEARS"])
    g["income_type_group"] = app_feats["employment_status"]
    g["education"] = app_feats["education"]
    g["under_25"] = (app_feats["AGE_YEARS"] < 25).astype("int8")
    g["no_bureau_record"] = (hist_feats["bureau_state"] == "no_bureau_record").astype("int8")
    g["thin_file"] = ((hist_feats["bureau_state"] == "no_bureau_record")
                      & (hist_feats["inst_state"] == "no_instalment_record")).astype("int8")
    return g


# ── Split and folds (dictionary 8.1) ──────────────────────────────────────────────────────
def load_split(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def partition_of(ids: pd.Index, split: dict) -> pd.Series:
    """Partition per applicant; stops if any applicant is in no partition or in more than one."""
    owner = {}
    for part in ("train", "validation", "test"):
        for i in split[part]:
            if i in owner:
                raise ValueError(f"applicant {i} is in both {owner[i]} and {part}")
            owner[i] = part
    missing = [i for i in ids if i not in owner]
    extra = set(owner) - set(ids)
    if missing or extra:
        raise ValueError(f"split does not match the data: {len(missing)} applicants unassigned, "
                         f"{len(extra)} split ids not in the data")
    return pd.Series([owner[i] for i in ids], index=ids, name="partition")


def assign_folds(train_ids: pd.Index, y: pd.Series, n_folds: int = N_FOLDS, seed: int = SEED) -> pd.Series:
    """Stratified folds inside the training partition. Applicants are sorted first, so the result depends only
    on the ids and the target, not on row order."""
    ids = pd.Index(sorted(train_ids))
    yy = y.reindex(ids).to_numpy()
    fold = np.full(len(ids), -1)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, val_idx) in enumerate(skf.split(np.zeros(len(ids)), yy)):
        fold[val_idx] = k
    return pd.Series(fold, index=ids, name="cv_fold")


# ── Build everything ─────────────────────────────────────────────────────────────────────
def build(app: pd.DataFrame, hist: pd.DataFrame, inst: pd.DataFrame, split: dict):
    """Returns (features, groups, folds). `features` holds every column of every feature set plus id
    bookkeeping (partition, cv_fold, TARGET); `groups` holds the fairness/subgroup labels."""
    if app[ID].duplicated().any():
        raise ValueError("duplicate SK_ID_CURR in application data")
    af = application_features(app[APP_COLUMNS])
    if set(hist[ID]) != set(af.index):
        raise ValueError("history table does not cover exactly the applicants in application_train")
    hf = history_features(hist, avg_days_late(inst)).reindex(af.index)
    y = app.set_index(ID)[TARGET]
    part = partition_of(af.index, split)
    folds = assign_folds(part.index[part == "train"], y)
    feats = af.join(hf)
    feats.insert(0, "partition", part)
    feats.insert(1, "cv_fold", folds.reindex(feats.index).fillna(-1).astype("int8"))
    feats.insert(2, TARGET, y.astype("int8"))
    groups = group_labels(af, app.set_index(ID)["CODE_GENDER"], hf)
    groups.insert(0, "partition", part)
    return feats, groups, folds


def X_y(features: pd.DataFrame, feature_set: str, partition=None):
    """Inputs and target for one feature set (and optionally one partition)."""
    cols = FEATURE_SETS[feature_set]
    f = features if partition is None else features[features["partition"] == partition]
    return f[cols], f[TARGET]


# ── Learned step: clipping (fitted inside model fitting) ─────────────────────────────────
class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip the chosen columns to limits learned from the rows it is fitted on. Other columns, and missing
    values, pass through unchanged."""

    def __init__(self, columns=None, quantiles=CLIP_QUANTILES):
        self.columns = columns
        self.quantiles = quantiles

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        cols = [c for c in (self.columns if self.columns is not None else CLIP_COLUMNS) if c in X.columns]
        lo, hi = self.quantiles
        self.lower_ = X[cols].quantile(lo).to_dict()
        self.upper_ = X[cols].quantile(hi).to_dict()
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_in_).copy()
        for c in self.lower_:
            X[c] = X[c].clip(self.lower_[c], self.upper_[c])
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_

    def limits(self) -> dict:
        return {c: [float(self.lower_[c]), float(self.upper_[c])] for c in self.lower_}


# ── Live: one applicant's form → the D1 input row ─────────────────────────────────────────
def prepare(form: dict, clip_limits: dict = None):
    """Form values → (one-row D1 DataFrame, list of inputs outside the training range).

    form keys: age, employment_type, years_employed, dependants, education, loan_type,
               loan_amount, monthly_instalment (THIS loan only), income (monthly).
    The instalment is taken as given: this function does not guess an interest rate
    (dictionary section 5, decision 9). `clip_limits` is the dict saved with the model;
    values outside it are capped and reported."""
    emp = FORM_EMPLOYMENT.get(form["employment_type"])
    edu = FORM_EDUCATION.get(form["education"])
    if emp is None or edu is None:
        raise ValueError(f"unknown form value: employment_type={form['employment_type']!r}, "
                         f"education={form['education']!r}")
    income, loan, instal = float(form["income"]), float(form["loan_amount"]), float(form["monthly_instalment"])
    if income <= 0 or loan <= 0 or instal <= 0:
        raise ValueError("income, loan_amount and monthly_instalment must be positive")
    row = {
        "AGE_YEARS": float(form["age"]),
        "YEARS_EMPLOYED": np.nan if emp in NO_TENURE else float(form["years_employed"]),
        "CNT_CHILDREN": float(form["dependants"]),
        "IS_REVOLVING": int(form.get("loan_type") == CARD_LOAN_TYPE),
        "ANNUITY_INCOME_RATIO": instal / income,
        "LOAN_INCOME_RATIO": loan / income,
        "ANNUITY_CREDIT_RATIO": instal / loan,
    }
    row.update({f"emp_{lv}": int(emp == lv) for lv in EMPLOYMENT_LEVELS})
    row.update({f"edu_{lv}": int(edu == lv) for lv in EDUCATION_LEVELS})
    df = pd.DataFrame([row])[D1]
    capped = []
    for c, (lo, hi) in (clip_limits or {}).items():
        v = df.at[0, c]
        if pd.notna(v) and (v < lo or v > hi):
            capped.append(c)
            df.at[0, c] = min(max(v, lo), hi)
    return df, capped
