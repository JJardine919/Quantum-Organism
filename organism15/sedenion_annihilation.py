"""Sedenion algebraic annihilation.

Sedenions (16D) come from the Cayley-Dickson construction on octonions:
    (a, b)(c, d) = (ac - d* b, d a + b c*)        * = conjugation
Unlike R, C, H and O they have zero divisors: nonzero s, t with s * t = 0.
"Annihilation" here means exactly that: t is in the left annihilator of s.

What this file does:
  mul(x, y)            sedenion (or any 2^n Cayley-Dickson) product
  left_matrix(s)       16x16 matrix L_s with L_s @ t == mul(s, t)
  annihilator(s)       basis of every t with s * t = 0 (null space of L_s)
  find_basis_pairs()   all zero-divisor pairs of the form
                       (e_i +- e_j) * (e_k +- e_l) = 0
  annihilate(s)        projects any t onto the annihilator of s (s * t -> 0)

Standalone: not wired into the organism (all-at-once fusion rule).
Run:  python3 sedenion_annihilation.py
"""
import itertools
import numpy as np

DIM = 16
TOL = 1e-10


def conj(x):
    y = -np.asarray(x, dtype=float)
    y[0] = -y[0]
    return y


def mul(x, y):
    """Cayley-Dickson product, recursive; len must be a power of 2."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n == 1:
        return x * y
    h = n // 2
    a, b = x[:h], x[h:]
    c, d = y[:h], y[h:]
    return np.concatenate([
        mul(a, c) - mul(conj(d), b),
        mul(d, a) + mul(b, conj(c)),
    ])


def basis(i, n=DIM):
    e = np.zeros(n)
    e[i] = 1.0
    return e


def left_matrix(s):
    """L_s such that L_s @ t == mul(s, t)."""
    return np.column_stack([mul(s, basis(j)) for j in range(DIM)])


def annihilator(s, tol=1e-9):
    """Orthonormal basis (rows) of {t : s * t = 0}. Empty if s is not a zero divisor."""
    _, sv, vt = np.linalg.svd(left_matrix(s))
    return vt[sv < tol * max(1.0, sv[0])]


def annihilate(s, t):
    """Project t onto the left annihilator of s, so s * result == 0."""
    A = annihilator(s)
    if len(A) == 0:
        return np.zeros(DIM)
    return A.T @ (A @ np.asarray(t, dtype=float))


def find_basis_pairs():
    """All (e_i + sg1 e_j) * (e_k + sg2 e_l) = 0 with i<j, k<l, indices 1..15."""
    found = []
    idx = range(1, DIM)
    for i, j in itertools.combinations(idx, 2):
        for sg1 in (1, -1):
            s = basis(i) + sg1 * basis(j)
            for k, l in itertools.combinations(idx, 2):
                for sg2 in (1, -1):
                    t = basis(k) + sg2 * basis(l)
                    if np.max(np.abs(mul(s, t))) < TOL:
                        found.append((i, sg1, j, k, sg2, l))
    return found


def fmt(i, sg, j):
    return f"(e{i} {'+' if sg > 0 else '-'} e{j})"


if __name__ == "__main__":
    # sanity: octonions (first 8 dims) have no zero divisors, norms multiply
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=8), rng.normal(size=8)
    err = abs(np.linalg.norm(mul(x, y)) - np.linalg.norm(x) * np.linalg.norm(y))
    print(f"octonion |xy| - |x||y| = {err:.2e}  (should be ~0)")

    # sedenions: norms do NOT multiply
    x, y = rng.normal(size=16), rng.normal(size=16)
    gap = np.linalg.norm(mul(x, y)) - np.linalg.norm(x) * np.linalg.norm(y)
    print(f"sedenion |xy| - |x||y| = {gap:.4f}  (nonzero: not a division algebra)")

    pairs = find_basis_pairs()
    print(f"\nzero-divisor pairs (e_i +- e_j)(e_k +- e_l) = 0 found: {len(pairs)}")
    for p in pairs[:5]:
        print(f"  {fmt(*p[:3])} * {fmt(*p[3:])} = 0")

    i, sg1, j, k, sg2, l = pairs[0]
    s = basis(i) + sg1 * basis(j)
    A = annihilator(s)
    print(f"\nannihilator of {fmt(i, sg1, j)}: dimension {len(A)}")

    t = rng.normal(size=16)
    t0 = annihilate(s, t)
    print(f"random t:      |s*t|  = {np.linalg.norm(mul(s, t)):.4f}")
    print(f"annihilated t: |s*t0| = {np.linalg.norm(mul(s, t0)):.2e}  (|t0| = {np.linalg.norm(t0):.4f})")

    r = rng.normal(size=16)
    print(f"random sedenion annihilator dimension: {len(annihilator(r))}  (0 = not a zero divisor)")
