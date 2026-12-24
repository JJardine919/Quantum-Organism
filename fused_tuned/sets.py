"""Shared by setup_circuit.py and score_tuned.py: the sets, the scorer, the recovery score, the scramble."""
import csv
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent

def shapes(seed, n=150):
    rng = np.random.default_rng(seed); x = np.linspace(0, 1, 256); W, y = [], []
    for k in range(n):
        fam = k % 5; a = rng.uniform(0.5, 20)
        base = [x * rng.choice([-1, 1]), np.sin(2 * np.pi * rng.integers(2, 9) * x + rng.uniform(0, 6)),
                (x > rng.uniform(.25, .75)) * rng.choice([-1.0, 1.0]),
                np.exp(-((x - rng.uniform(.15, .85)) / .03) ** 2), np.cumsum(rng.normal(0, .08, 256))][fam]
        W.append(a * (base + rng.normal(0, .08, 256)) + rng.uniform(-50, 50)); y.append(fam)
    o = rng.permutation(n); return [W[i] for i in o], np.array(y)[o]

def many(seeds):
    W, y = [], []
    for s in seeds:
        w, yy = shapes(s); W += w; y += yy.tolist()
    return W, np.array(y)

def service(block):
    rng = np.random.default_rng(block); W, y = [], []
    for lab, svc in enumerate(("code", "conv")):
        v = np.array([float(r["value"]) for r in csv.DictReader((H / f"data/llm_{svc}_block{block}.csv").open())])
        for i in range(len(v) // 256):
            W.append(v[i * 256:(i + 1) * 256]); y.append(lab)
    o = rng.permutation(len(W)); return [W[i] for i in o], np.array(y)[o]

def loo(F, y):
    """Leave-one-out nearest-centroid (cosine). Same rule as before, computed without a Python loop."""
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9); cls = np.array(sorted(set(y.tolist())))
    S = np.array([F[y == c].sum(0) for c in cls]); n = np.array([(y == c).sum() for c in cls])
    C = S / n[:, None]; C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9); sc = F @ C.T
    yi = np.searchsorted(cls, y); own = (S[yi] - F) / (n[yi] - 1)[:, None]
    own = own / (np.linalg.norm(own, axis=1, keepdims=True) + 1e-9); sc[np.arange(len(y)), yi] = np.sum(F * own, axis=1)
    return int((cls[np.argmax(sc, axis=1)] == y).sum())

def recover_r2(R, X, lam=1e-3, folds=5):
    """How well the inputs X can be recovered LINEARLY from the readout R: 5-fold ridge on readout columns
    standardised inside each training fold (so the score does not depend on the readout's scale), R2 pooled over all inputs."""
    n = len(R); idx = np.arange(n) % folds; ss_res = ss_tot = 0.0
    for f in range(folds):
        tr, te = idx != f, idx == f; m, s = R[tr].mean(0), R[tr].std(0) + 1e-9; mu_x = X[tr].mean(0)
        A = (R[tr] - m) / s; Wt = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ (X[tr] - mu_x))
        pred = ((R[te] - m) / s) @ Wt + mu_x; ss_res += float(((X[te] - pred) ** 2).sum()); ss_tot += float(((X[te] - mu_x) ** 2).sum())
    return 1.0 - ss_res / (ss_tot + 1e-12)

_rng = np.random.default_rng(0); _A = _rng.standard_normal((435, 50)); _b = _rng.uniform(0, 2 * np.pi, 435)
def scramble(X, scale):
    """Control with no circuit: cos(scale * A x + b), 435 outputs (same size as the circuit readout), fixed seed 0."""
    return np.cos(scale * (X @ _A.T) + _b)
