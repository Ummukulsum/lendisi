# ============================================================
# model/v2/repay_train_utils.py
#
# Fitting and evaluation helpers for the repayment v2 training run
# (repay_v2_training_plan.md, revision 3). Used by
# train_repayment_v2.ipynb (T1b, T2) and later by the test run (T4).
#
# Evaluation is written with numpy so the 2,000-resample bootstrap is
# fast; every function is checked against scikit-learn / fairlearn in
# tests/test_repay_train_utils.py. Feature definitions stay in
# repay_features.py and are not touched here.
# ============================================================
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import repay_features as rf

EPS = 1e-7


# ── Fitting ──────────────────────────────────────────────────────────────────────────────
def inner_split(ids, y, share, seed):
    """Split applicant ids into inner-training and early-stopping ids (stratified). ids must be unique."""
    ids = np.asarray(ids)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("applicant ids are not unique")
    inner, es = train_test_split(ids, test_size=share, random_state=seed, stratify=np.asarray(y))
    if set(inner.tolist()) & set(es.tolist()):
        raise AssertionError("an applicant is in both inner-training and early-stopping sets")
    return np.sort(inner), np.sort(es)


def monotone_for(cols):
    mono = {c: rf.MONOTONE[c] for c in cols if rf.MONOTONE[c] != 0}
    return mono or None


def make_model(cfg, cols, n_estimators, n_jobs, seed, early_stopping_rounds=None):
    import xgboost as xgb
    return xgb.XGBClassifier(objective="binary:logistic", tree_method="hist", eval_metric="auc",
                             n_estimators=int(n_estimators), early_stopping_rounds=early_stopping_rounds,
                             random_state=seed, n_jobs=n_jobs, scale_pos_weight=1.0,
                             monotone_constraints=monotone_for(cols), **cfg)


def fit_with_early_stopping(X_in, y_in, X_es, y_es, cfg, n_jobs, seed, max_trees, es_rounds):
    """Clip fitted on the inner-training rows; XGBoost with early stopping on the early-stopping rows."""
    clip = rf.QuantileClipper().fit(X_in)
    model = make_model(cfg, list(X_in.columns), max_trees, n_jobs, seed, es_rounds)
    model.fit(clip.transform(X_in), y_in, eval_set=[(clip.transform(X_es), y_es)], verbose=False)
    return clip, model


def fit_final(X, y, cfg, n_trees, n_jobs, seed):
    """Clip fitted on all rows given; fixed number of trees; no early stopping."""
    clip = rf.QuantileClipper().fit(X)
    model = make_model(cfg, list(X.columns), n_trees, n_jobs, seed, None)
    model.fit(clip.transform(X), y, verbose=False)
    return clip, model


def predict(clip, model, X):
    """P(default) as XGBoost returns it (32-bit)."""
    p = model.predict_proba(clip.transform(X))[:, 1]
    return np.asarray(p, dtype=np.float32)


# ── Ranking metrics that accept bootstrap weights ───────────────────────────────────────
class Scores:
    """One set-up's predictions on one partition, prepared for fast weighted metrics.
    Weights are resample counts (bootstrap) or a 0/1 subgroup mask, or both multiplied."""

    def __init__(self, p, y):
        self.p = np.asarray(p)
        self.y = np.asarray(y).astype(int)
        self.u, self.inv = np.unique(self.p, return_inverse=True)        # ascending distinct values
        self.k = len(self.u)

    def _per_value(self, w):
        w = np.ones(len(self.p)) if w is None else np.asarray(w, dtype=float)
        pos = np.bincount(self.inv, weights=w * self.y, minlength=self.k)
        neg = np.bincount(self.inv, weights=w * (1 - self.y), minlength=self.k)
        return pos, neg

    def roc_auc(self, w=None):
        pos, neg = self._per_value(w)
        P, N = pos.sum(), neg.sum()
        if P == 0 or N == 0:
            return np.nan
        neg_below = np.concatenate([[0.0], np.cumsum(neg)[:-1]])
        return float((pos * (neg_below + 0.5 * neg)).sum() / (P * N))

    def pr_auc(self, w=None):
        """Average precision, as sklearn.metrics.average_precision_score (one step per distinct score)."""
        pos, neg = self._per_value(w)
        P = pos.sum()
        if P == 0:
            return np.nan
        tp, fp = np.cumsum(pos[::-1]), np.cumsum(neg[::-1])            # thresholds from the top
        keep = (tp + fp) > 0
        precision = np.where(keep, tp / np.where(keep, tp + fp, 1), 0)
        recall = tp / P
        d_recall = np.diff(np.concatenate([[0.0], recall]))
        return float((d_recall * precision).sum())

    def recall_threshold(self, target, w=None):
        """Highest distinct score t with recall(score ≥ t) ≥ target. Returns (t, t_plus, recall_t, recall_t_plus);
        t_plus is the next higher distinct score (None if t is the highest)."""
        pos, _ = self._per_value(w)
        P = pos.sum()
        cum_from_top = np.cumsum(pos[::-1])[::-1]                       # defaulters with score ≥ u[j]
        ok = np.nonzero(cum_from_top / P >= target)[0]
        j = ok.max()                                                     # highest value still reaching target
        t = self.u[j]
        if j + 1 < self.k:
            return t, self.u[j + 1], cum_from_top[j] / P, cum_from_top[j + 1] / P
        return t, None, cum_from_top[j] / P, None

    def max_f1_threshold(self):
        pos, neg = self._per_value(None)
        P = pos.sum()
        tp, fp = np.cumsum(pos[::-1])[::-1], np.cumsum(neg[::-1])[::-1]
        f1 = 2 * tp / (2 * tp + fp + (P - tp))
        j = int(np.nanargmax(f1))
        return self.u[j]


def counts_at(p, y, t, w=None):
    """Weighted confusion counts with flagged = p ≥ t (default = positive class)."""
    w = np.ones(len(p)) if w is None else np.asarray(w, dtype=float)
    flag = np.asarray(p) >= t
    y = np.asarray(y).astype(bool)
    return {"tp": float(w[flag & y].sum()), "fp": float(w[flag & ~y].sum()),
            "fn": float(w[~flag & y].sum()), "tn": float(w[~flag & ~y].sum())}


def threshold_metrics(c):
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    n = tp + fp + fn + tn
    recall = tp / (tp + fn) if tp + fn else np.nan
    precision = tp / (tp + fp) if tp + fp else np.nan
    return {"recall": recall, "precision": precision,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan,
            "specificity": tn / (tn + fp) if tn + fp else np.nan,
            "share_flagged": (tp + fp) / n if n else np.nan,
            "false_alarms_per_default_caught": fp / tp if tp else np.nan}


# ── Fairness (favourable outcome inside the repayment model = not flagged) ─────────────
def group_rates(flag, y, codes, n_groups, w=None):
    """Per group: weight, not-flagged rate, TPR and FPR (positive = default, prediction = flagged)."""
    w = np.ones(len(flag)) if w is None else np.asarray(w, dtype=float)
    flag = np.asarray(flag).astype(float)
    y = np.asarray(y).astype(float)
    n = np.bincount(codes, weights=w, minlength=n_groups)
    fl = np.bincount(codes, weights=w * flag, minlength=n_groups)
    pos = np.bincount(codes, weights=w * y, minlength=n_groups)
    tp = np.bincount(codes, weights=w * y * flag, minlength=n_groups)
    neg = n - pos
    fp = fl - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"n": n, "not_flagged_rate": 1 - fl / n, "tpr": tp / pos, "fpr": fp / neg, "base_rate": pos / n}


def dir_eod(flag, y, codes, n_groups, w=None):
    """DIR = lowest not-flagged rate ÷ highest (fairlearn demographic_parity_ratio on not-flagged);
    EOD = max(TPR range, FPR range) (fairlearn equalized_odds_difference)."""
    r = group_rates(flag, y, codes, n_groups, w)
    nf, tpr, fpr = r["not_flagged_rate"], r["tpr"], r["fpr"]
    dir_ = np.nanmin(nf) / np.nanmax(nf)
    eod = max(np.nanmax(tpr) - np.nanmin(tpr), np.nanmax(fpr) - np.nanmin(fpr))
    return float(dir_), float(eod)


# ── Calibration (section 6A, step 1: report only) ────────────────────────────────────────
def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def calibration_slope(p, y, iters=50):
    """Logistic regression y ~ a + b·logit(p), unpenalised (Newton/IRLS). Returns (a, b)."""
    x = _logit(p)
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones_like(x), x])
    beta = np.array([0.0, 1.0])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(X @ beta)))
        W = mu * (1 - mu)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H, X.T @ (y - mu))
        beta = beta + step
        if np.abs(step).max() < 1e-10:
            break
    return float(beta[0]), float(beta[1])


def calibration_intercept(p, y, iters=50):
    """Calibration-in-the-large: a in logit P(y) = a + logit(p) (slope fixed at 1)."""
    x = _logit(p)
    y = np.asarray(y, dtype=float)
    a = 0.0
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(x + a)))
        step = (y - mu).sum() / (mu * (1 - mu)).sum()
        a += step
        if abs(step) < 1e-12:
            break
    return float(a)


def calibration_report(p, y, bins=10):
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    brier = float(np.mean((p - y) ** 2))
    base = y.mean()
    brier_ref = float(np.mean((base - y) ** 2))
    _, slope = calibration_slope(p, y)
    q = pd.qcut(pd.Series(p), bins, duplicates="drop")
    rel = (pd.DataFrame({"bin": q, "p": p, "y": y}).groupby("bin", observed=True)
           .agg(applicants=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean")).reset_index())
    rel["bin"] = rel["bin"].astype(str)
    return {"brier": brier, "brier_skill": 1 - brier / brier_ref, "intercept": calibration_intercept(p, y),
            "slope": slope, "mean_predicted": float(p.mean()), "observed_rate": float(base)}, rel


def recalibration_rule(val, oof, slope_band=(0.8, 1.2), intercept_band=0.2):
    """Plan section 6A step 2: propose only if validation is outside the bands AND out-of-fold departs the same way."""
    def departures(c):
        d = []
        if c["slope"] < slope_band[0]:
            d.append("slope low")
        if c["slope"] > slope_band[1]:
            d.append("slope high")
        if c["intercept"] < -intercept_band:
            d.append("intercept low")
        if c["intercept"] > intercept_band:
            d.append("intercept high")
        return d
    dv, do = departures(val), departures(oof)
    same = [d for d in dv if d in do]
    return {"validation_departures": dv, "out_of_fold_departures": do, "rule_met": bool(same),
            "basis": same}
