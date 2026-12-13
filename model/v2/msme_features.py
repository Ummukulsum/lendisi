# ============================================================
# model/v2/msme_features.py
#
# Shared feature preparation for the v2 business (MSME) model.
# Imported by the training notebook AND, once v2 is approved, by the
# app, so the two can never compute the inputs differently.
#
# Two kinds of step, kept apart on purpose:
#   * Deterministic: the ratios, computed the same way from a company's
#     accounts (ratios_from_accounts) or from the dataset (load_dataset).
#   * Learned: the clipping limits. QuantileClipper learns them from the
#     data it is fitted on (each cross-validation fold, then the final
#     training split) and stores them in the model artefact. They are
#     never recalculated from one applicant's input.
# ============================================================
import io
import json
import os

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# Polish Companies Bankruptcy column → (short name, meaning, monotone direction)
# Monotone: +1 risk never falls as the ratio rises, -1 never rises, 0 no constraint.
RATIOS = {
    "Attr1":  ("NP_TA",    "Net profit ÷ total assets (return on assets)",                      -1),
    "Attr2":  ("TL_TA",    "Total liabilities ÷ total assets (debt ratio)",                     +1),
    "Attr3":  ("WC_TA",    "Working capital ÷ total assets",                                    -1),
    "Attr4":  ("CA_CL",    "Current assets ÷ current liabilities (current ratio)",              -1),
    "Attr9":  ("SALES_TA", "Revenue ÷ total assets (asset turnover)",                            0),
    "Attr22": ("OP_TA",    "Operating profit ÷ total assets",                                   -1),
    "Attr23": ("NP_SALES", "Net profit ÷ revenue (net margin)",                                 -1),
    "Attr42": ("OP_SALES", "Operating profit ÷ revenue (operating margin)",                     -1),
    "Attr46": ("QUICK",    "(Current assets − inventory) ÷ current liabilities (quick ratio)",  -1),
    "Attr50": ("CA_TL",    "Current assets ÷ total liabilities",                                -1),
    "Attr51": ("CL_TA",    "Current liabilities ÷ total assets",                                +1),
    "Attr20": ("INV_DAYS", "Inventory days (inventory × 365 ÷ revenue)",                         0),
}
FEATURES_12 = [v[0] for v in RATIOS.values()]
READABLE = {v[0]: v[1] for v in RATIOS.values()}
MONOTONE = {v[0]: v[2] for v in RATIOS.values()}
SIZE_COLUMN = "Attr29"          # log of total assets: fairness grouping only, never an input


def load_arff(path: str) -> pd.DataFrame:
    """Read a Polish bankruptcy .arff file ('?' = missing)."""
    with open(path, encoding="utf-8", errors="ignore") as fh:
        lines = fh.read().splitlines()
    start = [k for k, l in enumerate(lines) if l.strip().lower() == "@data"][0]
    cols = [l.split()[1] for l in lines if l.lower().startswith("@attribute")]
    df = pd.read_csv(io.StringIO("\n".join(lines[start + 1:])), header=None, names=cols, na_values="?")
    df["class"] = df["class"].astype(int)
    return df


def load_dataset(path: str):
    """The 3-year file without exact duplicate rows.
    Returns X (12 named ratios), y (1 = bankrupt within 3 years), size (log total assets), audit dict."""
    raw = load_arff(path)
    dup = raw.duplicated()
    data = raw[~dup].reset_index(drop=True)
    X = data[list(RATIOS)].rename(columns={k: v[0] for k, v in RATIOS.items()})
    audit = {"rows_in_file": int(len(raw)), "exact_duplicates_removed": int(dup.sum()),
             "observations": int(len(data)), "bankrupt": int(data["class"].sum()),
             "bankrupt_rate": round(float(data["class"].mean()), 4)}
    return X, data["class"].rename("bankrupt"), data[SIZE_COLUMN].rename("log_total_assets"), audit


def ratios_from_accounts(revenue, operating_profit, net_profit, total_assets, total_liabilities,
                         current_assets, current_liabilities, inventory) -> dict:
    """The same 12 ratios from the eight figures an applicant enters (any currency).
    Identical to the v1 app's calculation; a near-zero denominator is floored at 1e-9."""
    ta, tl = max(total_assets, 1e-9), max(total_liabilities, 1e-9)
    cl, rev = max(current_liabilities, 1e-9), max(revenue, 1e-9)
    return {
        "NP_TA": net_profit / ta, "TL_TA": total_liabilities / ta,
        "WC_TA": (current_assets - current_liabilities) / ta, "CA_CL": current_assets / cl,
        "SALES_TA": revenue / ta, "OP_TA": operating_profit / ta, "NP_SALES": net_profit / rev,
        "OP_SALES": operating_profit / rev, "QUICK": (current_assets - inventory) / cl,
        "CA_TL": current_assets / tl, "CL_TA": current_liabilities / ta, "INV_DAYS": inventory * 365 / rev,
    }


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip each column to limits learned from the data it is fitted on.
    quantiles=None means no clipping (the column values pass through)."""

    def __init__(self, quantiles=None):
        self.quantiles = quantiles

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        if self.quantiles is None:
            self.lower_ = self.upper_ = None
        else:
            lo, hi = self.quantiles
            self.lower_ = X.quantile(lo).to_dict()
            self.upper_ = X.quantile(hi).to_dict()
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_in_).copy()
        if self.lower_ is not None:
            for c in X.columns:
                X[c] = X[c].clip(self.lower_[c], self.upper_[c])
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_

    def limits(self) -> dict:
        if self.lower_ is None:
            return {}
        return {c: [float(self.lower_[c]), float(self.upper_[c])] for c in self.feature_names_in_}


BASE_PARAMS = dict(tree_method="hist", eval_metric="auc", random_state=42, n_jobs=-1)


def make_pipeline(features, clip=None, scale_pos_weight=1.0, **params) -> Pipeline:
    """Clipper (fitted inside each fold) + XGBoost with the monotone constraints of the chosen features."""
    mono = {f: MONOTONE[f] for f in features if MONOTONE[f] != 0}
    model = XGBClassifier(**{**BASE_PARAMS, **params}, scale_pos_weight=scale_pos_weight,
                          monotone_constraints=mono)
    return Pipeline([("clip", QuantileClipper(clip)), ("model", model)])


def prepare(figures: dict, info: dict) -> pd.DataFrame:
    """One applicant's accounts → the model's input row, with the limits learned in training.
    `info` is the saved msme_v2_info.json."""
    r = ratios_from_accounts(**figures)
    row = pd.DataFrame([{f: r[f] for f in info["features"]}])
    for f, (lo, hi) in info.get("clip_limits", {}).items():
        row[f] = row[f].clip(lo, hi)
    return row


# Groups of highly correlated ratios (|Spearman ρ| 0.82–0.93 on the training split), used to present
# explanations without repeating the same idea. TreeSHAP values are additive, so a group's contribution is the
# sum of its members' contributions. Ratios not listed (SALES_TA, INV_DAYS) are shown on their own.
EXPLANATION_GROUPS = {
    "Profitability": ["NP_TA", "NP_SALES", "OP_TA", "OP_SALES"],
    "Liquidity": ["WC_TA", "CA_CL", "QUICK", "CA_TL"],
    "Leverage": ["TL_TA", "CL_TA"],
}


def group_contributions(contribs: dict, groups: dict = None, tol: float = 0.01) -> list:
    """Per-ratio SHAP values for one firm → grouped reasons, largest first.
    Each item: {"name", "value", "members": [(ratio, value), ...], "mixed": members pull opposite ways}.
    `tol` is the smallest member value (in the units of `contribs`) that counts as pulling one way."""
    groups = groups or EXPLANATION_GROUPS
    member_of = {f: g for g, fs in groups.items() for f in fs}
    out = {}
    for f, v in contribs.items():
        g = member_of.get(f, f)
        item = out.setdefault(g, {"name": g, "value": 0.0, "members": []})
        item["value"] += float(v)
        item["members"].append((f, float(v)))
    for item in out.values():
        item["members"].sort(key=lambda m: -abs(m[1]))
        item["mixed"] = any(v > tol for _, v in item["members"]) and any(v < -tol for _, v in item["members"])
    return sorted(out.values(), key=lambda i: -abs(i["value"]))


def load_info(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
