# ============================================================
# model/train_msme_model.py — MSME financial-health model
#
# DATA
#   Polish Companies Bankruptcy (UCI ML Repository #365, CC BY 4.0;
#   Tomczak, Zieba et al., 2016). Financial ratios of Polish companies,
#   2000-2013. File "3year": ratios from the 3rd year of the forecasting
#   period, label = bankrupt within the following 3 years.
#   Not Malaysian data: a stated limitation (see report).
#
# WHY THIS DATASET (and not the others tried)
#   * SBA (U.S. small-business loans): the "Term" field leaks the outcome
#     (AUC 0.96 from Term alone); without it the only strong signal is
#     "bigger loans default less", which lets applicants game the model.
#   * Home Credit vehicle loans: 12-month plans, not 5-9 year car finance.
#   * World Bank Enterprise Survey Malaysia 2015: 2 rejections in 240.
#
# DESIGN
#   * Inputs: 12 ratios computable from 8 figures a business owner has:
#     revenue, operating profit, net profit, total assets, total
#     liabilities, current assets, current (short-term) liabilities,
#     inventory. All currency-free.
#   * Company size (log total assets, Attr29) is NOT an input; it is
#     used only to check fairness between smaller and larger firms.
#   * The requested loan is NOT an input: the health score describes the
#     business today, so asking for more money cannot change it. The
#     loan is judged by a separate affordability check (DSCR) in the app.
#   * Monotone constraints from accounting theory (risk never falls as
#     leverage rises; never rises as profitability or liquidity rise).
#   * Duplicate rows removed before splitting. No resampling; the line
#     is chosen on a validation split (max F1), as in train_model.py.
#
# RUN
#   python model/train_msme_model.py data/polish/3year.arff
# ============================================================
import io, os, sys
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

HERE = os.path.dirname(os.path.abspath(__file__))

# Dataset attribute -> our name, readable label, monotone direction (+1 riskier as it rises)
RATIOS = {
    "Attr1":  ("NP_TA",       "Net profit ÷ total assets (return on assets)",            -1),
    "Attr2":  ("TL_TA",       "Total liabilities ÷ total assets (debt ratio)",           +1),
    "Attr3":  ("WC_TA",       "Working capital ÷ total assets",                          -1),
    "Attr4":  ("CA_CL",       "Current assets ÷ current liabilities (current ratio)",    -1),
    "Attr9":  ("SALES_TA",    "Revenue ÷ total assets (asset turnover)",                  0),
    "Attr22": ("OP_TA",       "Operating profit ÷ total assets",                         -1),
    "Attr23": ("NP_SALES",    "Net profit ÷ revenue (net margin)",                       -1),
    "Attr42": ("OP_SALES",    "Operating profit ÷ revenue (operating margin)",           -1),
    "Attr46": ("QUICK",       "(Current assets − inventory) ÷ current liabilities (quick ratio)", -1),
    "Attr50": ("CA_TL",       "Current assets ÷ total liabilities",                      -1),
    "Attr51": ("CL_TA",       "Current liabilities ÷ total assets",                      +1),
    "Attr20": ("INV_DAYS",    "Inventory days (inventory × 365 ÷ revenue)",               0),
}
FEATURES = [v[0] for v in RATIOS.values()]
READABLE = {v[0]: v[1] for v in RATIOS.values()}
MONOTONE = {v[0]: v[2] for v in RATIOS.values() if v[2]}


def load_arff(path):
    lines = open(path, encoding="utf-8", errors="ignore").read().splitlines()
    start = [k for k, l in enumerate(lines) if l.strip().lower() == "@data"][0]
    cols = [l.split()[1] for l in lines if l.lower().startswith("@attribute")]
    df = pd.read_csv(io.StringIO("\n".join(lines[start + 1:])), header=None, names=cols, na_values="?")
    df["class"] = df["class"].astype(int)
    return df


def ratios_from_accounts(revenue, operating_profit, net_profit, total_assets, total_liabilities,
                         current_assets, current_liabilities, inventory):
    """The same 12 ratios, from figures an applicant enters (any currency)."""
    ta, tl, cl, rev = max(total_assets, 1e-9), max(total_liabilities, 1e-9), max(current_liabilities, 1e-9), max(revenue, 1e-9)
    return {
        "NP_TA": net_profit / ta, "TL_TA": total_liabilities / ta,
        "WC_TA": (current_assets - current_liabilities) / ta, "CA_CL": current_assets / cl,
        "SALES_TA": revenue / ta, "OP_TA": operating_profit / ta, "NP_SALES": net_profit / rev,
        "OP_SALES": operating_profit / rev, "QUICK": (current_assets - inventory) / cl,
        "CA_TL": current_assets / tl, "CL_TA": current_liabilities / ta, "INV_DAYS": inventory * 365 / rev,
    }


def fairness(y_true, pred_bad, group):
    approve = 1 - pred_bad
    r = {g: float(approve[group == g].mean()) for g in (0, 1)}
    dir_ = min(r.values()) / max(r.values())
    def rates(g):
        m = group == g; yt, yp = y_true[m], pred_bad[m]
        return (yp[yt == 1] == 1).mean(), (yp[yt == 0] == 1).mean()
    (t0, f0), (t1, f1) = rates(0), rates(1)
    return round(dir_, 3), round(float(max(abs(t0 - t1), abs(f0 - f1))), 3), {k: round(v, 3) for k, v in r.items()}


def main(path, out_dir=HERE):
    raw = load_arff(path).drop_duplicates().reset_index(drop=True)
    X = raw[list(RATIOS)].rename(columns={k: v[0] for k, v in RATIOS.items()})
    y = raw["class"]
    small = (raw["Attr29"] < raw["Attr29"].median()).astype(int)       # fairness only

    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tmp, y_tmp, test_size=0.2, stratify=y_tmp, random_state=42)

    params = dict(n_estimators=800, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=3, eval_metric="auc", tree_method="hist", monotone_constraints=MONOTONE)
    model = XGBClassifier(**params, early_stopping_rounds=60)
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    n_trees = model.best_iteration + 1

    p_val = model.predict_proba(X_val)[:, 1]
    grid = np.arange(0.02, 0.60, 0.005)
    thr = float(grid[int(np.argmax([f1_score(y_val, (p_val >= t).astype(int)) for t in grid]))])

    p = model.predict_proba(X_test)[:, 1]
    pred = (p >= thr).astype(int)
    dir_s, eod_s, rates_s = fairness(y_test.values, pred, small.loc[X_test.index].values)

    # 5-fold cross-validated AUC (stability) and baselines
    cv, cv_un, cv_lr = [], [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        for store, mdl in ((cv, XGBClassifier(**{**params, "n_estimators": n_trees})),
                           (cv_un, XGBClassifier(**{**params, "n_estimators": n_trees, "monotone_constraints": {}})),
                           (cv_lr, make_pipeline(SimpleImputer(strategy="median"), QuantileTransformer(n_quantiles=200),
                                                 LogisticRegression(max_iter=2000)))):
            mdl.fit(X.iloc[tr], y.iloc[tr]); store.append(roc_auc_score(y.iloc[te], mdl.predict_proba(X.iloc[te])[:, 1]))

    # Other horizons (same companies may appear; indicative only)
    other = {}
    for name in ("1year", "5year"):
        f = os.path.join(os.path.dirname(path), f"{name}.arff")
        if os.path.exists(f):
            o = load_arff(f).drop_duplicates()
            Xo = o[list(RATIOS)].rename(columns={k: v[0] for k, v in RATIOS.items()})
            other[name] = round(roc_auc_score(o["class"], model.predict_proba(Xo)[:, 1]), 4)

    metrics = {
        "roc_auc": round(roc_auc_score(y_test, p), 4),
        "cv_auc_mean": round(float(np.mean(cv)), 4), "cv_auc_std": round(float(np.std(cv)), 4),
        "cv_auc_unconstrained": round(float(np.mean(cv_un)), 4),
        "cv_auc_logistic_baseline": round(float(np.mean(cv_lr)), 4),
        "accuracy": round(accuracy_score(y_test, pred), 4), "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4), "f1": round(f1_score(y_test, pred), 4),
        "approval_rate": round(float(1 - pred.mean()), 4), "bankrupt_rate_test": round(float(y_test.mean()), 4),
        "auc_other_horizons": other,
        "DIR_small_large": dir_s, "EOD_small_large": eod_s, "approval_rate_small_large": rates_s,
    }
    info = {"features": FEATURES, "readable": READABLE, "monotone": MONOTONE, "threshold": thr,
            "metrics": metrics, "n_rows": int(len(X)), "base_rate": round(float(y.mean()), 4),
            "medians": {c: float(X[c].median()) for c in FEATURES},
            "p05_p95": {c: [float(X[c].quantile(0.05)), float(X[c].quantile(0.95))] for c in FEATURES}}
    model.save_model(os.path.join(out_dir, "msme_model.json"))
    joblib.dump(info, os.path.join(out_dir, "msme_features.pkl"))
    sample = X_test.copy(); sample["y"] = y_test; sample["SMALL"] = small.loc[X_test.index]
    sample.to_csv(os.path.join(out_dir, "msme_X_test.csv"), index=False)

    cm = confusion_matrix(y_test, pred)
    lines = ["Lendisi — MSME Financial-Health Model Report", "=" * 46,
             "Dataset     : Polish Companies Bankruptcy (UCI #365, CC BY 4.0), file 3year",
             "Label       : bankrupt within 3 years (1) vs still operating (0)",
             f"Companies   : {len(X):,} after removing duplicates; bankrupt {y.mean():.1%}",
             f"Train/val/test: {len(X_tr):,} / {len(X_val):,} / {len(X_test):,} (stratified)",
             f"Features    : {len(FEATURES)} ratios ({', '.join(FEATURES)})",
             "Not inputs  : company size (fairness only), the requested loan (judged by DSCR in the app)",
             f"Monotone    : {MONOTONE}",
             f"Threshold   : flag when P(bankrupt) >= {thr:.3f} (max F1 on validation); health line {round((1 - thr) * 100)} points",
             "", "Metrics (held-out test set unless stated):"] + [f"  {k:26}: {v}" for k, v in metrics.items()] + [
             "", "Confusion matrix [[TN FP] [FN TP]] (positive = bankrupt):", f"  {cm.tolist()}"]
    open(os.path.join(out_dir, "msme_report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else HERE)
