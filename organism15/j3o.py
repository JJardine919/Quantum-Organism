"""J3(O) engine — verbatim from Big J CLI notebook cell 2 (octonions, eight collapse maps, self_test)."""
# ── J3(O) Engine: Octonion algebra, collapse maps, and self-test ──
import numpy as np

# ── Octonion multiplication (standard Fano plane) ──
# An octonion is 8 reals: [real, e1, e2, e3, e4, e5, e6, e7]
# Fano plane lines (cyclic, 1-indexed): (1,2,3), (1,4,5), (1,7,6), (2,4,6), (2,5,7), (3,4,7), (3,6,5)
# e_i * e_j = +e_k when (i,j,k) is a cyclic line; e_j * e_i = -e_k; e_i * e_i = -1

# 8×8 multiplication table: O_MUL[i][j] = (sign, k) meaning e_i * e_j = sign * e_k
O_MUL = np.zeros((8, 8, 2), dtype=int)
for i in range(8):
    O_MUL[i][0] = [1, i]
    O_MUL[0][i] = [1, i]
for i in range(1, 8):
    O_MUL[i][i] = [-1, 0]

_fano = [(1,2,3), (1,4,5), (1,7,6), (2,4,6), (2,5,7), (3,4,7), (3,6,5)]
for a, b, c in _fano:
    O_MUL[a][b] = [1, c]
    O_MUL[b][c] = [1, a]
    O_MUL[c][a] = [1, b]
    O_MUL[b][a] = [-1, c]
    O_MUL[c][b] = [-1, a]
    O_MUL[a][c] = [-1, b]

def oct_mul(x, y):
    """Multiply two octonions (each a length-8 numpy array)."""
    r = np.zeros(8, dtype=float)
    for i in range(8):
        if x[i] == 0:
            continue
        for j in range(8):
            if y[j] == 0:
                continue
            s, k = O_MUL[i][j]
            r[k] += s * x[i] * y[j]
    return r

def oct_conj(x):
    """Conjugate: negate imaginary parts."""
    r = x.astype(float).copy()
    r[1:] = -r[1:]
    return r

def oct_norm(x):
    """Squared norm: sum of component squares."""
    return float(np.dot(x, x))

def oct_real(x):
    """Real part."""
    return float(x[0])

# Fano plane lines, 0-indexed (for simplicial collapse)
_FANO_0 = [(a-1, b-1, c-1) for a, b, c in _fano]

# ── J3(O) element: 27 reals → 3×3 Hermitian matrix over octonions ──
# Slots 1-3:  diagonal x1, x2, x3
# Slots 4-11: octonion a (off-diag 1,2)
# Slots 12-19: octonion b (off-diag 1,3)
# Slots 20-27: octonion c (off-diag 2,3)

def _parse(v):
    """Parse 27-vector into (x1, x2, x3, a, b, c) where a, b, c are length-8 octonions."""
    v = np.asarray(v, dtype=float)
    return v[0], v[1], v[2], v[3:11].copy(), v[11:19].copy(), v[19:27].copy()

# ── Eight collapse maps ──

def collapse_trace(v):
    """1. Trace: tr(X) = x1 + x2 + x3."""
    x1, x2, x3, _, _, _ = _parse(v)
    return float(x1 + x2 + x3)

def collapse_norm(v):
    """2. Norm: N2(X) = x1²+x2²+x3² + 2(|a|²+|b|²+|c|²)."""
    x1, x2, x3, a, b, c = _parse(v)
    return float(x1**2 + x2**2 + x3**2 + 2*(oct_norm(a) + oct_norm(b) + oct_norm(c)))

def collapse_cubic(v):
    """3. Cubic (Freudenthal determinant)."""
    x1, x2, x3, a, b, c = _parse(v)
    return float(x1*x2*x3 - x1*oct_norm(c) - x2*oct_norm(b) - x3*oct_norm(a)
                 + 2*oct_real(oct_mul(a, oct_mul(b, c))))

def collapse_peirce(v):
    """4. Peirce: three real eigenvalues (roots of the characteristic cubic)."""
    tr = collapse_trace(v)
    n2 = collapse_norm(v)
    det = collapse_cubic(v)
    sigma2 = (tr*tr - n2) / 2.0
    roots = np.roots([1.0, -tr, sigma2, -det])
    return sorted(float(r.real) for r in roots)

def collapse_simplicial(v):
    """5. Simplicial: Euler characteristic χ = V − E + F of active imaginary structure."""
    _, _, _, a, b, c = _parse(v)
    thr = 1e-10
    V = int(np.sum(np.abs(a[1:]) > thr) + np.sum(np.abs(b[1:]) > thr) + np.sum(np.abs(c[1:]) > thr))
    E = F = 0
    for oct_v in [a[1:], b[1:], c[1:]]:
        active = set(int(i) for i in np.where(np.abs(oct_v) > thr)[0])
        for p, q, r in _FANO_0:
            if p in active and q in active:
                E += 1
            if p in active and q in active and r in active:
                F += 1
    return float(V - E + F)

def collapse_svd(v):
    """6. SVD: singular values of the real symmetric norm-matrix."""
    x1, x2, x3, a, b, c = _parse(v)
    na, nb, nc = np.sqrt(oct_norm(a)), np.sqrt(oct_norm(b)), np.sqrt(oct_norm(c))
    M = np.array([[x1, na, nb], [na, x2, nc], [nb, nc, x3]])
    return sorted(np.linalg.svd(M, compute_uv=False).tolist(), reverse=True)

def collapse_wavefunction(v):
    """7. Wave-function: Born-rule readout (argmax of |eigenvalue|² probabilities)."""
    eigs = collapse_peirce(v)
    probs = np.array([e**2 for e in eigs])
    total = probs.sum()
    if total < 1e-30:
        return 0
    return int(np.argmax(probs / total))

def collapse_gravitational(v):
    """8. Gravitational: virial criterion 2K + U (reuses norm + cubic)."""
    K = collapse_norm(v) / 2.0
    U = -collapse_cubic(v)
    return float(2*K + U)

ALL_COLLAPSES = [
    collapse_trace, collapse_norm, collapse_cubic, collapse_peirce,
    collapse_simplicial, collapse_svd, collapse_wavefunction, collapse_gravitational,
]

# ── Self-test ──
def self_test():
    """20 diagonal + 20 general cases.
    Checks: diagonal exact, general Peirce real, all eight maps sane."""
    rng = np.random.default_rng(42)

    # 20 diagonal cases (a=b=c=0)
    for _ in range(20):
        x1, x2, x3 = rng.standard_normal(3)
        v = np.zeros(27)
        v[:3] = [x1, x2, x3]
        assert abs(collapse_trace(v) - (x1+x2+x3)) < 1e-10, "trace exact"
        assert abs(collapse_norm(v) - (x1**2+x2**2+x3**2)) < 1e-10, "norm exact"
        assert abs(collapse_cubic(v) - (x1*x2*x3)) < 1e-10, "cubic exact"
        peirce = collapse_peirce(v)
        expected = sorted([x1, x2, x3])
        for p, e in zip(peirce, expected):
            assert abs(p - e) < 1e-8, f"peirce exact: {p} vs {e}"
        for fn in ALL_COLLAPSES:
            result = fn(v)
            if isinstance(result, list):
                assert all(np.isfinite(x) for x in result), f"{fn.__name__} finite"
            else:
                assert np.isfinite(result), f"{fn.__name__} finite"

    # 20 general cases (random 27-vectors)
    for _ in range(20):
        v = rng.standard_normal(27)
        x1, x2, x3, a, b, c = _parse(v)
        tr = collapse_trace(v)
        n2 = collapse_norm(v)
        det = collapse_cubic(v)
        sigma2 = (tr*tr - n2) / 2.0
        roots = np.roots([1.0, -tr, sigma2, -det])
        for r in roots:
            assert abs(r.imag) < 1e-6 * max(1, abs(r.real)), f"peirce real: {r}"
        peirce = collapse_peirce(v)
        assert all(np.isfinite(p) for p in peirce), "peirce finite"
        for fn in ALL_COLLAPSES:
            result = fn(v)
            if isinstance(result, list):
                assert all(np.isfinite(x) for x in result), f"{fn.__name__} finite"
            else:
                assert np.isfinite(result), f"{fn.__name__} finite"

    print("self_test PASSED: diagonal case exact, general case Peirce eigenvalues real, all eight collapse maps sane on both cases.")
    return True
