

from pathlib import Path

import numpy as np
import pandas as pd


def aging_residual(V, y, t, degree=3):
    V = np.asarray(V, dtype=np.float64)
    if y is None or t is None:
        return V - V.mean(0)
    y = np.asarray(y, dtype=np.float64).ravel()
    t = np.asarray(t, dtype=np.float64).ravel()
    ys = (y - y.mean()) / max(y.std(), 1e-8)
    ts = (t - t.mean()) / max(t.std(), 1e-8)
    cols = (
        [np.ones_like(ys)]
        + [ys**p for p in range(1, degree + 1)]
        + [ts**p for p in range(1, degree + 1)]
        + [ys * ts]
    )
    Phi = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(Phi, V, rcond=None)
    return V - Phi @ coef


def near_duplicate_pairs(R, thr=0.98):
    if thr is None or thr <= 0 or thr >= 1:
        return []
    sd = R.std(0)
    ok = sd > 1e-10
    C = np.zeros((R.shape[1], R.shape[1]))
    if ok.sum() >= 2:
        C[np.ix_(ok, ok)] = np.corrcoef(R[:, ok], rowvar=False)
    iu = np.argwhere(np.triu(np.abs(C) > thr, k=1))
    return [(int(i), int(j), float(C[i, j])) for i, j in iu]


def fit_strengths(R, adj, ridge=0.05, max_abs=0.8):
    K = R.shape[1]
    A = np.zeros((K, K))
    Rc = R - R.mean(0)
    for j in range(K):
        pa = np.where(adj[:, j])[0]
        if pa.size == 0:
            continue
        X = Rc[:, pa]
        XtX = X.T @ X
        reg = ridge * np.maximum(np.diag(XtX), 1e-8)
        G = XtX + np.diag(reg)
        w = np.linalg.solve(G, X.T @ Rc[:, j])
        if max_abs is not None and max_abs > 0:
            w = np.clip(w, -float(max_abs), float(max_abs))
        A[pa, j] = w
    return A


def fit_prior(V, y, t, feature_names, args):
    """Estimate edge weights after removing age effects on the training cells."""
    edges = pd.read_csv(Path(__file__).with_name("prior.csv"))
    adj = np.zeros((len(feature_names), len(feature_names)), dtype=bool)
    for cause, effect in edges.itertuples(index=False, name=None):
        adj[feature_names.index(cause), feature_names.index(effect)] = True
    residuals = aging_residual(V, y, t)
    for i, j, _ in near_duplicate_pairs(residuals, args.dup_thr):
        adj[i, j] = adj[j, i] = False
    weights = fit_strengths(residuals, adj).astype(np.float32)
    return weights, decoupling_stats(V, weights, args.amp_max)


def decoupling_stats(V, A_S, amp_max=0.0):
    V = np.asarray(V, dtype=np.float32)
    K = V.shape[1]
    U0 = V @ (np.eye(K, dtype=np.float32) - np.asarray(A_S, dtype=np.float32))
    sd_v = np.maximum(V.std(0), 1e-6)
    sd_0 = np.maximum(U0.std(0), 1e-6)
    if amp_max and amp_max > 0:
        sd_0 = np.maximum(sd_0, sd_v / amp_max)
    return dict(mu_v=V.mean(0), sd_v=sd_v, mu_0=U0.mean(0), sd_0=sd_0)
