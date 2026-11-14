# ============================================================
# model/train_approval_model.py
#
# PURPOSE
#   Train the APPROVAL model: "would a lender accept this application?"
#
#   The repayment model (train_model.py) only ever saw loans Home Credit
#   had already approved, so it cannot know what a lender refuses — a
#   very large loan on a small income can still score 95 there. This
#   model learns refusals directly from previous_application.csv, which
#   records ~1.6 million past applications as Approved or Refused.
#
# DATA
#   previous_application.csv   one row per past application
#                              (amount, instalment, term, product type,
#                              Approved / Refused)
#   application_train.csv      the same applicants' income, age,
#                              employment and bureau scores, joined on
#                              SK_ID_CURR
#   Place both in data/ (previous_application.csv.zip also works).
#
# ASSUMPTIONS (state these in the report)
#   * Only cash loans and revolving credit are used — the two products
#     the app scores. Canceled and unused offers are dropped.
#   * Income, education and bureau scores come from the applicant's
#     LATER application in application_train.csv, not from the time of
#     the past application. Age and years employed are wound back to the
#     decision date using DAYS_DECISION.
#   * Refusal reason codes (HC, LIMIT, SCO, ...) are not explained in the
#     dataset, so the model learns patterns of refusal, not reasons.
#   * Existing debt is not recorded for past applications, so the 60%
#     DSR rule in predict.py stays as a separate hard check.
#
# OUTPUTS (model/)
#   approval_model.json      XGBoost model (JSON — the .pkl format fails
#                            to load on Windows with XGBoost 3.3)
#   approval_preprocessor.pkl
#   approval_features.pkl    feature lists, threshold, fill values,
#                            bureau-score percentiles, metrics
#   approval_X_test.csv      held-out rows + label + gender / income type
#                            (for Fairlearn on the analyst dashboard)
#   approval_report.txt
# ============================================================

import os

import joblib
import numpy as np
import pandas as pd
from fairlearn.metrics import demographic_parity_ratio, equalized_odds_difference
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

from train_model import build_preprocessor, ext_source_percentiles, fill_values

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")

# THRESHOLD (chosen by kulsum, 21 Oct 2026, with per-group lines)
#   The approval line is set so the model approves the same share of
#   applications Home Credit actually approved (~68%). It is picked on a
#   validation split carved out of the training applicants, never on the
#   test set. Alternatives considered: a 50% chance of approval (approves
#   ~85%, far more lenient than reality) and the F1-optimal cut (approves
#   only ~48% and fails the income-type DIR check).
#
# GROUP_THRESHOLDS
#   When True, each employment type gets its own line, chosen on the same
#   validation split so every group has the same true- and false-positive
#   rates as the whole population (equalised-odds post-processing;
#   Hardt, Price & Srebro, 2016). Groups under MIN_GROUP_ROWS validation
#   rows keep the shared line.
GROUP_THRESHOLDS = True
MIN_GROUP_ROWS = 300

PRODUCTS = {"Cash loans": 0, "Revolving loans": 1}

NUMERIC_FEATURES = [
    "LOAN_INCOME_RATIO",      # amount applied for ÷ monthly income
    "INSTAL_INCOME_RATIO",    # monthly instalment ÷ monthly income
    "TERM_MONTHS",            # number of instalments
    "IS_REVOLVING",           # 1 = credit card / revolving credit
    "AGE_YEARS",
    "YEARS_EMPLOYED",
    "CNT_CHILDREN",
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_MEAN",
]
CATEGORICAL_FEATURES = ["NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE"]
SENSITIVE_FEATURES = ["CODE_GENDER", "NAME_INCOME_TYPE"]
TARGET = "REFUSED"                       # 1 = refused, 0 = approved

# Borrowing more relative to income never makes approval MORE likely;
# a better bureau score never makes it LESS likely.
MONOTONE_INCREASING = ["LOAN_INCOME_RATIO", "INSTAL_INCOME_RATIO"]
MONOTONE_DECREASING = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_MEAN"]


def _find(name: str) -> str:
    for folder in (DATA, HERE):
        for candidate in (name, name + ".zip"):
            path = os.path.join(folder, candidate)
            if os.path.exists(path):
                return path
    raise FileNotFoundError(
        f"{name} not found in data/ or model/. Download it from "
        "https://www.kaggle.com/c/home-credit-default-risk/data"
    )


def load_applications() -> pd.DataFrame:
    """Past cash / revolving applications that were Approved or Refused,
    joined to the applicant's profile."""
    print("[1/5] Loading previous applications ...")
    prev = pd.read_csv(_find("previous_application.csv"), usecols=[
        "SK_ID_CURR", "NAME_CONTRACT_TYPE", "NAME_CONTRACT_STATUS",
        "AMT_APPLICATION", "AMT_ANNUITY", "CNT_PAYMENT", "DAYS_DECISION",
        "FLAG_LAST_APPL_PER_CONTRACT", "NFLAG_LAST_APPL_IN_DAY",
    ])
    prev = prev[
        prev["NAME_CONTRACT_STATUS"].isin(["Approved", "Refused"])
        & prev["NAME_CONTRACT_TYPE"].isin(PRODUCTS)
        # one row per real application (drop same-day duplicates)
        & (prev["FLAG_LAST_APPL_PER_CONTRACT"] == "Y")
        & (prev["NFLAG_LAST_APPL_IN_DAY"] == 1)
        & (prev["AMT_APPLICATION"] > 0)
    ].dropna(subset=["AMT_ANNUITY", "CNT_PAYMENT"])

    app = pd.read_csv(_find("application_train.csv"), usecols=[
        "SK_ID_CURR", "AMT_INCOME_TOTAL", "DAYS_BIRTH", "DAYS_EMPLOYED",
        "CNT_CHILDREN", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
        "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "CODE_GENDER",
    ])
    df = prev.merge(app, on="SK_ID_CURR")
    print(f"      {len(df):,} applications from {df['SK_ID_CURR'].nunique():,} applicants")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    income = df["AMT_INCOME_TOTAL"].clip(lower=1)
    # Same monthly/monthly footing as predict.ratio_features()
    df["LOAN_INCOME_RATIO"]   = df["AMT_APPLICATION"] / income
    df["INSTAL_INCOME_RATIO"] = df["AMT_ANNUITY"] / income
    df["TERM_MONTHS"]         = df["CNT_PAYMENT"]
    df["IS_REVOLVING"]        = df["NAME_CONTRACT_TYPE"].map(PRODUCTS)
    # DAYS_* are negative, counted back from the later application;
    # DAYS_DECISION is also negative, so adding it winds the clock back.
    df["AGE_YEARS"] = (-df["DAYS_BIRTH"] + df["DAYS_DECISION"]) / 365.25
    employed = df["DAYS_EMPLOYED"].where(df["DAYS_EMPLOYED"] != 365243)
    df["YEARS_EMPLOYED"] = ((-employed + df["DAYS_DECISION"]) / 365.25).clip(lower=0)
    df["EXT_SOURCE_MEAN"] = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1)
    df[TARGET] = (df["NAME_CONTRACT_STATUS"] == "Refused").astype(int)
    return df


def make_model(feature_order: list) -> XGBClassifier:
    return XGBClassifier(
        monotone_constraints=tuple(
            1 if f in MONOTONE_INCREASING else -1 if f in MONOTONE_DECREASING else 0
            for f in feature_order
        ),
        n_estimators=400,
        learning_rate=0.08,
        max_depth=5,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        eval_metric="auc",
        random_state=42,
        n_jobs=-1,
    )


def choose_thresholds(p_refused: np.ndarray, val: pd.DataFrame, refusal_rate: float):
    """
    Shared line: the P(refused) quantile that refuses the same share of
    validation applications as were really refused. Optional per-group
    lines: the cut that brings each employment type's TPR and FPR closest
    to the shared line's overall rates.
    """
    shared = float(np.quantile(p_refused, 1 - refusal_rate))
    if not GROUP_THRESHOLDS:
        return shared, {}
    approved = 1 - val[TARGET].to_numpy()
    ok = p_refused < shared
    tpr0, fpr0 = ok[approved == 1].mean(), ok[approved == 0].mean()
    groups = {}
    candidates = np.linspace(shared - 0.15, shared + 0.15, 121)
    for name in val["NAME_INCOME_TYPE"].dropna().unique():
        g = (val["NAME_INCOME_TYPE"] == name).to_numpy()
        if g.sum() < MIN_GROUP_ROWS:
            continue
        err = [max(abs((p_refused[g & (approved == 1)] < c).mean() - tpr0),
                   abs((p_refused[g & (approved == 0)] < c).mean() - fpr0)) for c in candidates]
        groups[name] = float(round(candidates[int(np.argmin(err))], 4))
    return round(shared, 4), groups


def fairness(test: pd.DataFrame, approved: np.ndarray) -> dict:
    """DIR and EOD for the approval decision, as in the repayment model."""
    out = {}
    groups = {
        "gender": ("CODE_GENDER", ["M", "F"]),
        "income_type": ("NAME_INCOME_TYPE",
                        ["Working", "Commercial associate", "Pensioner", "State servant"]),
    }
    for name, (col, keep) in groups.items():
        m = test[col].isin(keep).to_numpy()
        y_true = 1 - test[TARGET].to_numpy()[m]          # 1 = actually approved
        out[f"DIR_{name}"] = demographic_parity_ratio(
            y_true, approved[m], sensitive_features=test[col].to_numpy()[m])
        out[f"EOD_{name}"] = equalized_odds_difference(
            y_true, approved[m], sensitive_features=test[col].to_numpy()[m])
    return out


def main():
    df = engineer_features(load_applications())
    num_feats, cat_feats = NUMERIC_FEATURES, CATEGORICAL_FEATURES
    features = num_feats + cat_feats
    print(f"      Refusal rate: {df[TARGET].mean():.1%}")

    # Split by APPLICANT, so no person appears in both train and test
    print("[2/5] Splitting 80/20 by applicant ...")
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr, te = next(split.split(df, groups=df["SK_ID_CURR"]))
    train, test = df.iloc[tr], df.iloc[te]

    print("[3/5] Choosing the approval line on a validation split ...")
    vsplit = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=7)
    vtr, vva = next(vsplit.split(train, groups=train["SK_ID_CURR"]))
    sub, val = train.iloc[vtr], train.iloc[vva]
    vpre = build_preprocessor(num_feats, cat_feats)
    vmodel = make_model(features)
    vmodel.fit(vpre.fit_transform(sub[features]), sub[TARGET])
    threshold, group_thresholds = choose_thresholds(
        vmodel.predict_proba(vpre.transform(val[features]))[:, 1], val, train[TARGET].mean())
    print(f"      Refuse when P(refused) >= {threshold:.3f}"
          + (f"; per employment type: {group_thresholds}" if group_thresholds else ""))

    print("      Training the final model on all training applicants ...")
    preprocessor = build_preprocessor(num_feats, cat_feats)
    X_train = preprocessor.fit_transform(train[features])
    X_test = preprocessor.transform(test[features])
    model = make_model(features)
    model.fit(X_train, train[TARGET])

    print("[4/5] Evaluating ...")
    p_refused = model.predict_proba(X_test)[:, 1]
    cut = test["NAME_INCOME_TYPE"].map(group_thresholds).fillna(threshold).to_numpy()
    refused = (p_refused >= cut).astype(int)
    y = test[TARGET].to_numpy()
    metrics = {
        "roc_auc":       roc_auc_score(y, p_refused),
        "accuracy":      accuracy_score(y, refused),
        "precision":     precision_score(y, refused, zero_division=0),
        "recall":        recall_score(y, refused, zero_division=0),
        "f1":            f1_score(y, refused, zero_division=0),
        "approval_rate": float(1 - refused.mean()),
        "true_approval_rate": float(1 - y.mean()),
    }
    metrics.update(fairness(test, 1 - refused))
    for k, v in metrics.items():
        print(f"      {k:<20}: {v:.4f}")
    cm = confusion_matrix(y, refused)

    print("[5/5] Saving artefacts ...")
    model.save_model(os.path.join(HERE, "approval_model.json"))
    joblib.dump(preprocessor, os.path.join(HERE, "approval_preprocessor.pkl"))
    joblib.dump({
        "all_features":     features,
        "numeric_features": num_feats,
        "cat_features":     cat_feats,
        "threshold":        threshold,
        "group_thresholds": group_thresholds,
        "fill_values":      fill_values(train, num_feats, cat_feats),
        "ext_percentiles":  ext_source_percentiles(train),
        "metrics":          metrics,
        "n_train":          len(train),
        "n_test":           len(test),
    }, os.path.join(HERE, "approval_features.pkl"))
    # A 50,000-row sample is plenty for the dashboard's fairness tab
    test[features + ["CODE_GENDER", TARGET]].assign(P_REFUSED=p_refused) \
        .sample(min(50_000, len(test)), random_state=42) \
        .to_csv(os.path.join(HERE, "approval_X_test.csv"), index=False)

    report = [
        "Lendisi — Approval Model Training Report",
        "=" * 40,
        "Dataset     : Home Credit previous_application.csv joined to application_train.csv",
        "Products    : Cash loans, Revolving loans (Approved vs Refused)",
        f"Applications: {len(df):,} ({df['SK_ID_CURR'].nunique():,} applicants)",
        f"Refusal rate: {df[TARGET].mean():.1%}",
        f"Train / test: {len(train):,} / {len(test):,} (split by applicant)",
        f"Features    : {len(features)} ({', '.join(features)})",
        f"Threshold   : refuse when P(refused) >= {threshold:.3f} "
        f"(matches the real approval rate, chosen on a validation split)",
        f"Per-group   : {group_thresholds or 'none (one line for everyone)'}",
        f"Monotone    : refusal never falls as {', '.join(MONOTONE_INCREASING)} rise; "
        f"never rises as {', '.join(MONOTONE_DECREASING)} rise",
        "",
        "Metrics (held-out test set):",
    ] + [f"  {k:<20}: {v:.4f}" for k, v in metrics.items()] + [
        "",
        "Confusion matrix [[TN FP] [FN TP]] (positive = refused):",
        f"  {cm.tolist()}",
    ]
    with open(os.path.join(HERE, "approval_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    print("\n✅ Approval model saved to model/")


if __name__ == "__main__":
    main()
