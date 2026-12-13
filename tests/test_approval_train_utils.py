"""Checks for model/v2/approval_train_utils.py. Run: python -m pytest tests/test_approval_train_utils.py -q"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model", "v2"))
import approval_train_utils as atu  # noqa: E402

RNG = np.random.default_rng(0)


def _data(n=3000, ties=True):
    p = RNG.random(n).astype(np.float32)
    if ties:
        p = np.round(p, 2).astype(np.float32)
    y = (RNG.random(n) < p).astype(int)
    return p, y


def test_prevalence_line_matches_brute_force():
    for q in (0.1, 0.3046, 0.4003, 0.77):
        p, y = _data()
        s = atu.Scores(p, y)
        t, t_minus, sh, sh_minus = atu.prevalence_line(s, q)
        u = np.unique(p)
        shares = np.array([(p >= v).mean() for v in u])
        j = np.nonzero(shares <= q)[0].min()
        assert t == u[j] and abs(sh - shares[j]) < 1e-12
        assert sh <= q and (t_minus is None or sh_minus > q)


def test_weighted_line_equals_repeated_rows():
    p, y = _data(500)
    w = RNG.integers(0, 4, len(p)).astype(float)
    a = atu.prevalence_line(atu.Scores(p, y), 0.3, w)
    rep = np.repeat(np.arange(len(p)), w.astype(int))
    b = atu.prevalence_line(atu.Scores(p[rep], y[rep]), 0.3)
    assert a[0] == b[0]


def test_youden_brute_force():
    p, y = _data()
    u = np.unique(p)
    j = [((p >= v) & (y == 1)).sum() / y.sum() - ((p >= v) & (y == 0)).sum() / (y == 0).sum() for v in u]
    assert atu.youden_line(atu.Scores(p, y)) == u[int(np.argmax(j))]


def test_client_bootstrap_keeps_clients_together():
    clients = RNG.integers(0, 400, 2000)
    codes, uniq = atu.client_codes(clients)
    w = next(atu.bootstrap_weights(codes, 1, 42))
    assert atu.check_replicate(codes, w, 42)
    # every application of one client has the same weight
    df = pd.DataFrame({"c": codes, "w": w})
    assert (df.groupby("c")["w"].nunique() == 1).all()
    assert w.sum() > 0


def test_bootstrap_reproducible():
    codes, _ = atu.client_codes(RNG.integers(0, 300, 1500))
    a = [w.sum() for w in atu.bootstrap_weights(codes, 20, 42)]
    b = [w.sum() for w in atu.bootstrap_weights(codes, 20, 42)]
    assert a == b


def test_weighted_auc_equals_repeated_rows():
    p, y = _data(800, ties=False)
    codes, _ = atu.client_codes(RNG.integers(0, 200, 800))
    w = next(atu.bootstrap_weights(codes, 1, 7))
    rep = np.repeat(np.arange(len(p)), w.astype(int))
    assert abs(atu.Scores(p, y).roc_auc(w) - roc_auc_score(y[rep], p[rep])) < 1e-12


def test_client_weights_sum_to_clients():
    ids = RNG.integers(0, 100, 700)
    assert abs(atu.client_weights(ids).sum() - len(np.unique(ids))) < 1e-9


def test_client_split_disjoint():
    df = pd.DataFrame({"SK_ID_CURR": RNG.integers(0, 500, 3000), "REFUSED": RNG.integers(0, 2, 3000)})
    inner, es = atu.client_split(df, 0.1, 42)
    assert not (inner & es) and inner | es == set(df["SK_ID_CURR"])
