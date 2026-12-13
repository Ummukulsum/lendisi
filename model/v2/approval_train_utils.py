# ============================================================
# model/v2/approval_train_utils.py
#
# Fitting, line, bootstrap and fairness helpers for the approval v2 training run
# (approval_v2_training_plan.md, revision 2.2, approved 12 Dec 2026). Used by
# train_approval_v2.ipynb (T1b, T2) and later by the test run (T4).
#
# Ranking metrics, threshold counts, group rates and calibration are reused unchanged
# from repay_train_utils.py (checked against scikit-learn / fairlearn in
# tests/test_repay_train_utils.py). What is new here is approval-specific:
#   - several applications per client: client-level inner split and client-level bootstrap (R2);
#   - the approval line (P4): share marked "less likely" matched to the training refusal rate;
#   - client-weighted metrics (O9).
# Feature definitions stay in approval_features.py and are not touched here.
# ============================================================
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import approval_features as af
import repay_features as rf
from repay_train_utils import (Scores, counts_at, threshold_metrics, group_rates, dir_eod,  # noqa: F401
                               calibration_slope, calibration_intercept, calibration_report,
                               recalibration_rule)

CLIP_COLUMNS = ["LOAN_INCOME_RATIO"]          # P5: the only clipped input
BOOTSTRAP_PROCEDURE = "client-level bootstrap v1: draw n clients with replacement; weight = times drawn"


# ── Fitting ──────────────────────────────────────────────────────────────────────────────
def client_split(rows: pd.DataFrame, share: float, seed: int):
    """Split the clients of `rows` into inner-training and early-stopping clients, stratified on whether the
    client has any refusal in `rows`. Returns two sets of SK_ID_CURR. All of a client's applications go with it."""
    per_client = rows.groupby(af.ID)[af.TARGET].max()
    inner, es = train_test_split(per_client.index.to_numpy(), test_size=share, random_state=seed,
                                 stratify=per_client.to_numpy())
    inner, es = set(inner.tolist()), set(es.tolist())
    if inner & es:
        raise AssertionError("a client is in both inner-training and early-stopping sets")
    return inner, es


def make_model(cfg, n_estimators, n_jobs, seed, early_stopping_rounds=None):
    import xgboost as xgb
    return xgb.XGBClassifier(objective="binary:logistic", tree_method="hist", eval_metric="auc",
                             n_estimators=int(n_estimators), early_stopping_rounds=early_stopping_rounds,
                             random_state=seed, n_jobs=n_jobs, scale_pos_weight=1.0, **cfg)   # no monotone (O11)


def fit_with_early_stopping(X_in, y_in, X_es, y_es, cfg, n_jobs, seed, max_trees, es_rounds):
    clip = rf.QuantileClipper(columns=CLIP_COLUMNS).fit(X_in)
    model = make_model(cfg, max_trees, n_jobs, seed, es_rounds)
    model.fit(clip.transform(X_in), y_in, eval_set=[(clip.transform(X_es), y_es)], verbose=False)
    return clip, model


def fit_final(X, y, cfg, n_trees, n_jobs, seed):
    clip = rf.QuantileClipper(columns=CLIP_COLUMNS).fit(X)
    model = make_model(cfg, n_trees, n_jobs, seed, None)
    model.fit(clip.transform(X), y, verbose=False)
    return clip, model


def predict(clip, model, X):
    """P(refused) as XGBoost returns it (32-bit)."""
    return np.asarray(model.predict_proba(clip.transform(X))[:, 1], dtype=np.float32)


# ── The approval line (P4) ───────────────────────────────────────────────────────────────
def share_at_or_above(scores: Scores, w=None):
    """For each distinct score u[j] (ascending), the weighted share of applications with p ≥ u[j]."""
    pos, neg = scores._per_value(w)
    n = pos + neg
    return np.cumsum(n[::-1])[::-1] / n.sum()


def prevalence_line(scores: Scores, q: float, w=None):
    """Lowest distinct score t with share(p ≥ t) ≤ q. Returns (t, t_minus, share_t, share_t_minus);
    t_minus is the next lower distinct score (None if t is the lowest)."""
    share = share_at_or_above(scores, w)
    ok = np.nonzero(share <= q + 1e-15)[0]
    if len(ok) == 0:
        raise ValueError("no distinct score gives a share at or below q")
    j = ok.min()
    t = scores.u[j]
    if j > 0:
        return t, scores.u[j - 1], float(share[j]), float(share[j - 1])
    return t, None, float(share[j]), None


def youden_line(scores: Scores):
    """Distinct score maximising TPR − FPR, marking p ≥ t (context only)."""
    pos, neg = scores._per_value(None)
    tpr = np.cumsum(pos[::-1])[::-1] / pos.sum()
    fpr = np.cumsum(neg[::-1])[::-1] / neg.sum()
    return scores.u[int(np.argmax(tpr - fpr))]


# ── Client-level bootstrap (R2 (a)) ──────────────────────────────────────────────────────
def client_codes(client_ids):
    """Integer code 0..n-1 per application for its client, and the sorted client list."""
    clients, codes = np.unique(np.asarray(client_ids), return_inverse=True)
    return codes, clients


def population_sha(client_ids) -> str:
    ids = np.unique(np.asarray(client_ids)).astype(np.int64)
    return hashlib.sha256(ids.tobytes()).hexdigest()


def bootstrap_weights(codes, n_reps, seed):
    """Yields per-application weights, one array per replicate: the number of times the application's client
    was drawn when n distinct clients are drawn with replacement (n = number of clients)."""
    n = int(codes.max()) + 1
    rng = np.random.default_rng(seed)
    for _ in range(n_reps):
        counts = np.bincount(rng.integers(0, n, n), minlength=n)
        yield counts[codes].astype(float)


def check_replicate(codes, w, seed):
    """Replicate 0 must give every drawn client (times drawn) × (its applications) rows, and no application
    without its client."""
    n = int(codes.max()) + 1
    counts = np.bincount(np.random.default_rng(seed).integers(0, n, n), minlength=n)
    apps = np.bincount(codes, minlength=n)
    rows = np.bincount(codes, weights=w, minlength=n)
    ok_rows = np.allclose(rows, counts * apps)
    ok_tied = np.all(w == counts[codes])
    return bool(ok_rows and ok_tied)


def interval(values, level=0.95):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (np.nan, np.nan)
    a = (1 - level) / 2
    return (float(np.quantile(v, a)), float(np.quantile(v, 1 - a)))


# ── Client weighting (O9) ────────────────────────────────────────────────────────────────
def client_weights(client_ids):
    """1 ÷ (the client's number of applications in this evaluation set)."""
    s = pd.Series(np.asarray(client_ids))
    return (1.0 / s.map(s.value_counts())).to_numpy()


def weighted_brier(p, y, w):
    p, y, w = (np.asarray(a, dtype=float) for a in (p, y, w))
    return float(np.sum(w * (p - y) ** 2) / np.sum(w))
