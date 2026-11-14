# ============================================================
# model/train_model.py
#
# PURPOSE
#   Train the XGBoost credit scoring model and save it as a .pkl file.
#   Run this ONCE — either in Google Colab or locally.
#   The Streamlit app loads the saved model; it never trains at runtime.
#
# MAPS TO YOUR DOCUMENT
#   Objective 1 : XGBoost binary classifier targeting ≥80% accuracy
#   Sprint 1    : Data pipeline and model development
#   CRISP-DM    : Data Understanding → Data Preparation → Modelling → Evaluation
#
# DATASET
#   Home Credit Default Risk (Kaggle)
#   https://www.kaggle.com/c/home-credit-default-risk/data
#   Download application_train.csv and place it next to this script.
#
# OUTPUTS (all saved to model/ folder)
#   xgb_model.pkl        Trained XGBClassifier
#   preprocessor.pkl     Fitted ColumnTransformer (for inference)
#   feature_names.pkl    Dict of feature lists (for SHAP + DiCE)
#   threshold.pkl        Decision threshold on P(default), chosen on a
#                        validation split (never on the test set)
#   X_test.csv           Held-out test features + sensitive attributes
#                        (CODE_GENDER is kept here for Fairlearn only)
#   y_test.csv           Held-out test labels   (for fairness eval)
#   training_report.txt  Human-readable metrics summary
# ============================================================

from math import sqrt
import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
)
from xgboost import XGBClassifier
from sklearn.metrics import confusion_matrix

# ── Directory this script lives in (model/) ───────────────────
HERE = os.path.dirname(os.path.abspath(__file__))


# ── Feature lists ─────────────────────────────────────────────
# Selected for:
#   1. Domain relevance (standard credit risk factors)
#   2. Low missing-value rate in the Home Credit dataset
#   3. Presence in published XAI credit scoring benchmarks
#      (Misheva et al. 2021; Bücker et al. 2022)

# Raw money amounts (AMT_INCOME_TOTAL, AMT_CREDIT, AMT_ANNUITY,
# AMT_GOODS_PRICE) are deliberately NOT model inputs. They are in Home
# Credit's own currency and annual scale, so a Malaysian applicant's
# monthly RM figures would fall outside anything the model saw. The model
# uses the unit-free ratios in ENGINEERED_FEATURES instead.

NUMERIC_FEATURES = [
    "DAYS_BIRTH",                # Age in days (stored as negative)
    "DAYS_EMPLOYED",             # Days employed (negative = currently working)
    "DAYS_REGISTRATION",         # Days since client changed registration
    "DAYS_ID_PUBLISH",           # Days since ID document was last changed
    "EXT_SOURCE_1",              # External credit score 1 (bureau score)
    "EXT_SOURCE_2",              # External credit score 2 — strongest predictor
    "EXT_SOURCE_3",              # External credit score 3
    "CNT_FAM_MEMBERS",           # Number of family members
    "CNT_CHILDREN",              # Number of children
    "REGION_POPULATION_RELATIVE",# Normalised region population
    "OBS_30_CNT_SOCIAL_CIRCLE",
    "DEF_30_CNT_SOCIAL_CIRCLE",
    "AMT_REQ_CREDIT_BUREAU_YEAR",
    "AMT_REQ_CREDIT_BUREAU_MON",
    "REGION_RATING_CLIENT",
    "REGION_RATING_CLIENT_W_CITY",
    "HOUR_APPR_PROCESS_START",
]

CATEGORICAL_FEATURES = [
    "NAME_INCOME_TYPE",          # Working / Self-employed / Pensioner / etc.
    "NAME_EDUCATION_TYPE",       # Education level
    "NAME_FAMILY_STATUS",        # Married / Single / etc.
    "NAME_HOUSING_TYPE",         # House/apartment type
    "OCCUPATION_TYPE",           # Job type
    "NAME_CONTRACT_TYPE",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "ORGANIZATION_TYPE",
    "WEEKDAY_APPR_PROCESS_START",
]

# Engineered features added by engineer_features()
ENGINEERED_FEATURES = [
    "DEBT_INCOME_RATIO",         # AMT_ANNUITY / AMT_INCOME_TOTAL
    "LOAN_INCOME_RATIO",         # AMT_CREDIT  / AMT_INCOME_TOTAL
    "ANNUITY_CREDIT_RATIO",      # AMT_ANNUITY / AMT_CREDIT (≈ 1 / number of instalments)
    "AGE_YEARS",                 # -DAYS_BIRTH / 365
    "YEARS_EMPLOYED",            # -DAYS_EMPLOYED / 365, clipped ≥ 0
    "EXT_SOURCE_MEAN",           # Mean of the three external scores
]

# Protected attributes. The model never sees CODE_GENDER, but it is kept
# beside the test set so Fairlearn can still measure outcomes by gender
# ("fairness through unawareness" alone does not guarantee fairness,
# because other features can act as proxies).
SENSITIVE_FEATURES = ["CODE_GENDER", "NAME_INCOME_TYPE", "AGE_YEARS"]

TARGET = "TARGET"                # 1 = defaulted, 0 = repaid

# Monotone constraints: a higher debt-to-income or loan-to-income ratio
# may never LOWER the predicted risk. Common practice in credit scoring
# (explanations and recourse stay logical) and costs no ROC-AUC here.
MONOTONE_INCREASING = ["DEBT_INCOME_RATIO", "LOAN_INCOME_RATIO"]
# ...and a better external bureau score may never RAISE it. The app maps
# self-reported late payments onto these scores, so this guarantees that
# reporting fewer late payments can never lower an applicant's score.
MONOTONE_DECREASING = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_MEAN"]


# ── Step 1: Load data ─────────────────────────────────────────

def load_and_sample(csv_path: str, sample_size: int = 150_000) -> pd.DataFrame:
    """
    Load the full dataset and draw a stratified sample.

    We use 150,000 rows (from 307,511) to keep training times
    manageable on Google Colab's free tier and on local machines.
    Stratification on TARGET preserves the original ~8% default rate.

    Parameters
    ----------
    csv_path    : Path to application_train.csv
    sample_size : Number of rows in the sample

    Returns
    -------
    Stratified sample as a pandas DataFrame
    """
    print(f"[1/7] Loading data from {csv_path} ...")
    df = pd.read_csv(csv_path)
    print(f"      Full dataset: {len(df):,} rows, {len(df.columns)} columns")

    # Stratified sample — take proportional rows from each class
    df_sample = df.groupby(TARGET, group_keys=False).sample(
        frac=sample_size / len(df),
        random_state=42,
    )
    df_sample = df_sample.reset_index(drop=True)
    print(f"      Stratified sample: {len(df_sample):,} rows")
    if TARGET in df_sample.columns:
        print(f"      Default rate: {df_sample[TARGET].mean():.2%}")
    else:
        print("      Default rate: unavailable (target column missing after sampling)")
    return df_sample


# ── Step 2: Feature engineering ──────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features that improve predictive performance
    and produce more interpretable SHAP explanations.

    These are standard credit risk ratios used in the literature
    (Ng et al. 2025; Bücker et al. 2022).
    """
    df = df.copy()

    # Debt-to-income ratio — primary credit risk signal.
    # Add 1 to denominator to avoid division-by-zero.
    df["DEBT_INCOME_RATIO"] = df["AMT_ANNUITY"] / (df["AMT_INCOME_TOTAL"] + 1)

    # Loan-to-income ratio — how large the loan is vs annual income
    df["LOAN_INCOME_RATIO"] = df["AMT_CREDIT"] / (df["AMT_INCOME_TOTAL"] + 1)

    # Repayment speed — share of the loan repaid per instalment.
    # AMT_CREDIT / AMT_ANNUITY ranges 8–45 and is exactly 20 for revolving
    # loans (5% minimum payment), so AMT_ANNUITY is a per-month payment.
    # Since AMT_ANNUITY / AMT_INCOME_TOTAL has a median of 0.16, income is
    # on the same monthly footing — predict.py builds the ratios that way.
    df["ANNUITY_CREDIT_RATIO"] = df["AMT_ANNUITY"] / df["AMT_CREDIT"]

    # Age in years (DAYS_BIRTH is negative: days before application)
    df["AGE_YEARS"] = (-df["DAYS_BIRTH"] / 365).round(1)

    # Employment stability: years employed.
    # DAYS_EMPLOYED is negative for currently employed clients.
    # Pensioners/unemployed carry the sentinel 365243 (~1,000 years) —
    # treat them as 0 years employed and mark the raw column as missing
    # so the sentinel does not distort the scaler.
    df["YEARS_EMPLOYED"] = (-df["DAYS_EMPLOYED"] / 365).clip(lower=0).round(1)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)

    # Average of the three external bureau scores.
    # NaN-safe mean: ignores missing scores.
    ext_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    df["EXT_SOURCE_MEAN"] = df[ext_cols].mean(axis=1)

    return df


# ── Step 3: Preprocessor ─────────────────────────────────────

def build_preprocessor(num_features: list, cat_features: list) -> ColumnTransformer:
    """
    Build an sklearn ColumnTransformer:
      - Numeric  : median imputation → StandardScaler
      - Categorical: mode imputation → OrdinalEncoder

    Why median imputation for numeric?
      Robust to outliers — income and score columns are skewed.

    Why StandardScaler even for XGBoost (tree-based)?
      XGBoost doesn't need it for predictions, but DiCE's distance
      calculations need features on the same scale.

    Why OrdinalEncoder not OneHotEncoder?
      XGBoost handles ordinal integers natively. One-hot encoding
      would triple the feature count and make SHAP plots cluttered.
    """
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        # handle_unknown='use_encoded_value' prevents crashes at inference
        # time if the user enters a category not seen during training
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, num_features),
        ("cat", categorical_pipeline, cat_features),
    ])
    return preprocessor


# ── Step 4: Train and evaluate ───────────────────────────────

def make_model(feature_order: list) -> XGBClassifier:
    """
    XGBoost with the tuned hyperparameters.

    No class weighting (scale_pos_weight) and no SMOTE: both were tested
    and neither improved ROC-AUC, while weighting inflated the predicted
    default probability (~0.17 against a true rate of ~0.08). Leaving the
    probabilities unweighted keeps the score shown to applicants honest;
    class imbalance is handled by choosing the decision threshold instead
    (see choose_threshold()).

    feature_order is the column order AFTER preprocessing (numeric then
    categorical), used to line up the monotone constraints.
    """
    return XGBClassifier(
        monotone_constraints=tuple(
            1 if f in MONOTONE_INCREASING else -1 if f in MONOTONE_DECREASING else 0
            for f in feature_order
        ),
        n_estimators=800,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=0.2,
        reg_alpha=0.5,
        reg_lambda=2,
        eval_metric="auc",
        random_state=42,
        n_jobs=-1,
    )


def choose_threshold(y_true, prob_default) -> float:
    """
    Pick the P(default) cut-off that maximises F1 on the default class.

    Must be called on a VALIDATION split carved out of the training data,
    never on the test set, so the reported test metrics stay unbiased.
    """
    candidates = np.arange(0.05, 0.51, 0.01)
    scores = [f1_score(y_true, (prob_default >= t).astype(int), zero_division=0)
              for t in candidates]
    return float(round(candidates[int(np.argmax(scores))], 2))


def train_and_evaluate(X_train, X_test, y_train, y_test, feature_order):
    """
    Train XGBClassifier, choose the decision threshold on a validation
    split, and evaluate against the 80% accuracy baseline (Objective 1).

    Returns
    -------
    model     : Fitted XGBClassifier (trained on the full training set)
    threshold : float — approve when P(default) < threshold
    metrics   : Dict of evaluation scores on the held-out test set
    """
    print("[5/7] Cross-validating XGBoost ...")
    print(f"      Default rate in training data: {np.mean(y_train):.2%}")

    # 5-fold cross-validation on training data to check for overfitting.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(make_model(feature_order), X_train, y_train,
                                cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"      CV ROC-AUC: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    # Choose the threshold on a validation split of the TRAINING data
    print("[6/7] Choosing decision threshold on a validation split ...")
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
    )
    val_model = make_model(feature_order).fit(X_fit, y_fit)
    threshold = choose_threshold(y_val, val_model.predict_proba(X_val)[:, 1])
    print(f"      Threshold (max F1 on validation): P(default) >= {threshold:.2f} → reject")

    # Final fit on the full training set
    model = make_model(feature_order).fit(X_train, y_train)

    # Evaluation on held-out test set at the chosen threshold
    y_pred_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_prob >= threshold).astype(int)

    metrics = {
        "threshold"    : threshold,
        "accuracy"     : accuracy_score(y_test, y_pred),
        "precision"    : precision_score(y_test, y_pred, zero_division=0),
        "recall"       : recall_score(y_test, y_pred, zero_division=0),
        "f1"           : f1_score(y_test, y_pred, zero_division=0),
        "roc_auc"      : roc_auc_score(y_test, y_pred_prob),
        "approval_rate": float((y_pred == 0).mean()),
        "mean_p_default": float(y_pred_prob.mean()),
        "cv_mean"      : float(cv_scores.mean()),
        "cv_std"       : float(cv_scores.std()),
    }
    cm = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix")
    print(cm)
    print("\n── Evaluation Results ──────────────────────")
    for k, v in metrics.items():
        print(f"  {k:<14}: {v:.4f}")

    # Objective 1 baseline check
    if metrics["accuracy"] < 0.80:
        print("\n⚠️  Accuracy below 80% baseline (Objective 1).")
    else:
        print(f"\n✅ Accuracy {metrics['accuracy']:.1%} meets the 80% baseline (Objective 1)")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=["Repaid (0)", "Default (1)"]))

    return model, threshold, metrics, cm


def fill_values(X_train: pd.DataFrame, num_feats: list, cat_feats: list) -> dict:
    """
    Training-set medians (numeric) and modes (categorical).

    predict.py uses these for every feature the applicant form does not
    collect (e.g. EXT_SOURCE bureau scores, region rating), so the app's
    defaults always match the data the model was trained on.
    """
    values = {c: float(X_train[c].median()) for c in num_feats}
    values.update({c: X_train[c].mode(dropna=True).iloc[0] for c in cat_feats})
    return values


def ext_source_percentiles(X_train: pd.DataFrame) -> dict:
    """
    25th / 50th / 75th percentiles of the external bureau scores.

    The app cannot query a credit bureau, so it asks one self-reported
    question instead ("late payments on your CCRIS/CTOS report in the last
    12 months?") and maps the answer to these percentiles in predict.py.
    The mapping is a stated assumption of the prototype.
    """
    cols = [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_MEAN"]
            if c in X_train.columns]
    return {q: {c: float(X_train[c].quantile(q)) for c in cols} for q in (0.25, 0.50, 0.75)}


# ── Main ─────────────────────────────────────────────────────

def main():
    csv_path = os.path.join(HERE, "application_train.csv")
    if not os.path.exists(csv_path):
        csv_path = os.path.join(os.path.dirname(HERE), "data", "application_train.csv")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"\nDataset not found: {csv_path}\n"
            "Download application_train.csv from:\n"
            "https://www.kaggle.com/c/home-credit-default-risk/data\n"
            "Place it in the model/ folder and run this script again."
        )

    # 1. Load
    df = load_and_sample(csv_path, sample_size=150_000)

    # 2. Engineer features
    print("[2/7] Engineering features ...")
    df = engineer_features(df)

    # Build final feature list using only columns that exist in this sample
    all_features = NUMERIC_FEATURES + ENGINEERED_FEATURES + CATEGORICAL_FEATURES
    available_features = [f for f in all_features if f in df.columns]
    num_feats = [f for f in NUMERIC_FEATURES + ENGINEERED_FEATURES
                 if f in available_features]
    cat_feats = [f for f in CATEGORICAL_FEATURES
                 if f in available_features]
    extra_sensitive = [f for f in SENSITIVE_FEATURES
                       if f in df.columns and f not in available_features]

    X = df[available_features].copy()
    y = df[TARGET].copy()

    print(f"      Features used: {len(available_features)}")
    print(f"      Numeric: {len(num_feats)}  Categorical: {len(cat_feats)}")
    print(f"      Kept for fairness only (not model inputs): {extra_sensitive}")

    # 3. Train/test split — 80/20, stratified
    print("[3/7] Splitting data (80/20 stratified) ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"      Train: {len(X_train):,}  Test: {len(X_test):,}")

    # Save raw (un-preprocessed) test set for fairness evaluation.
    # Fairlearn needs original categorical values (e.g. CODE_GENDER = 'F'),
    # so the sensitive columns are saved alongside the model features.
    X_test_out = pd.concat([X_test, df.loc[X_test.index, extra_sensitive]], axis=1)
    X_test_out.to_csv(os.path.join(HERE, "X_test.csv"), index=False)
    y_test.to_csv(os.path.join(HERE, "y_test.csv"), index=False)
    print("      Saved X_test.csv and y_test.csv")

    # 4. Build and fit preprocessor
    print("[4/7] Preprocessing ...")
    preprocessor = build_preprocessor(num_feats, cat_feats)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc  = preprocessor.transform(X_test)

    # 5–6. Train, choose threshold, evaluate
    model, threshold, metrics, cm = train_and_evaluate(
        X_train_proc, X_test_proc, y_train, y_test,
        feature_order=num_feats + cat_feats,
    )

    # 7. Save all artefacts
    print("[7/7] Saving artefacts ...")
    joblib.dump(model,        os.path.join(HERE, "xgb_model.pkl"))
    model.save_model(os.path.join(HERE, "xgb_model.json"))
    joblib.dump(preprocessor, os.path.join(HERE, "preprocessor.pkl"))
    joblib.dump(threshold,    os.path.join(HERE, "threshold.pkl"))
    joblib.dump({
        "all_features":     available_features,
        "numeric_features": num_feats,
        "cat_features":     cat_feats,
        "engineered":       ENGINEERED_FEATURES,
        "sensitive":        SENSITIVE_FEATURES,
        "fill_values":      fill_values(X_train, num_feats, cat_feats),
        "ext_percentiles":  ext_source_percentiles(X_train),
        "n_train":          len(X_train),
        "n_test":           len(X_test),
        "n_sample":         len(df),
    }, os.path.join(HERE, "feature_names.pkl"))

    # Save the *preprocessed* test set (already computed above for scoring).
    # Required by explainability/shap_explainer.py::explain_global() for the
    # analyst dashboard's Global SHAP tab.
    joblib.dump(X_test_proc, os.path.join(HERE, "X_test_processed.pkl"))
    print("      Saved X_test_processed.pkl")

    # Training report — useful for your methodology chapter
    report_lines = [
        "Lendisi — XGBoost Training Report",
        "=" * 40,
        f"Dataset     : Home Credit Default Risk (Kaggle)",
        f"Sample size : {len(df):,}",
        f"Features    : {len(available_features)} "
        f"({len(num_feats)} numeric, {len(cat_feats)} categorical)",
        f"Fairness-only attributes (not model inputs): {', '.join(extra_sensitive)}",
        f"Train size  : {len(X_train):,}",
        f"Test size   : {len(X_test):,}",
        f"Imbalance   : no resampling, no class weighting; "
        f"threshold chosen on a validation split (max F1)",
        f"Threshold   : reject when P(default) >= {threshold:.2f}",
        f"Monotone    : risk never falls as {', '.join(MONOTONE_INCREASING)} rise; "
        f"never rises as {', '.join(MONOTONE_DECREASING)} rise",
        "",
        "Metrics (held-out test set):",
    ] + [f"  {k:<14}: {v:.4f}" for k, v in metrics.items()] + [
        "",
        "Confusion matrix [[TN FP] [FN TP]]:",
        f"  {cm.tolist()}",
    ]

    with open(os.path.join(HERE, "training_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print("\n✅ All artefacts saved to model/")
    print("   Next step: streamlit run app.py")


if __name__ == "__main__":
    main()
