"""L9 geometry operators added for the 14-layer build (J3(O), eight collapses,
OQCE 4D->5D and the log lens are in j3o.py / oqce_l9.py).

  exceptional   E8 lattice: the three octonions of J3(O) (its 24 off-diagonal
                numbers) are snapped to the nearest E8 point (Conway & Sloane,
                D8 and D8 + 1/2 decoders); residual = distance from the
                lattice. Gate: the snapped point is a valid E8 vector.
  sacred        golden ratio: alignment of J3(O)'s diagonal (3 reals) with the
                nearest icosahedron vertex axis (0, +-1, +-phi) and cyclic
                permutations (icosahedral symmetry is the phi geometry).
  Jim's Python  Borcherds spectral gate (borcherds_gate.py, Zenodo 21712743,
                unmodified) on the organism's fused 96D field.
                Moonshine grading is NOT used: its own correction (Zenodo
                21941400) measures a 17% held-out false-positive rate.
  values        lexicographic value hierarchy: tiers are checked in order and
                a lower tier can never buy back a failed higher one.
  autopoiesis   closure check: the read/write graph of all 14 layers in one
                tick must be strongly connected (every layer is produced by,
                and produces, the rest).
  Sidonian annihilation: not built, no definition or code found on this
                machine or in the Zenodo records. Needs Jim's definition.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "jim_zenodo"))
from borcherds_gate import borcherds_gate          # noqa: E402

PHI = (1 + 5 ** 0.5) / 2


def _d8(x):
    f = np.round(x)
    if int(f.sum()) % 2:
        i = int(np.argmax(np.abs(x - f)))
        f[i] += 1.0 if x[i] > f[i] else -1.0
    return f


def e8_nearest(x):
    a = _d8(x)
    b = _d8(x - 0.5) + 0.5
    return a if np.sum((x - a) ** 2) <= np.sum((x - b) ** 2) else b


def e8_valid(p):
    two = 2 * p
    if not np.allclose(two, np.round(two)):
        return False
    ints = np.allclose(p, np.round(p))
    halves = np.allclose(p - 0.5, np.round(p - 0.5))
    return (ints or halves) and abs(p.sum() - round(p.sum())) < 1e-9 and int(round(p.sum())) % 2 == 0


def e8_snap(X, scale=4.0):
    """X: J3(O) 27-vector (3 diagonal + 3 octonions). Snap each octonion*scale."""
    pts, res = [], []
    for k in range(3):
        o = X[3 + 8 * k: 3 + 8 * (k + 1)] * scale
        p = e8_nearest(o); pts.append(p)
        res.append(float(np.linalg.norm(o - p)))
    return dict(points=pts, residual=float(np.mean(res)),
                valid=all(e8_valid(p) for p in pts),
                norms2=[float(p @ p) for p in pts])


_ICO = []
for s1 in (1, -1):
    for s2 in (1, -1):
        v = np.array([0, s1, s2 * PHI])
        for r in range(3):
            _ICO.append(np.roll(v, r) / np.linalg.norm(v))
_ICO = np.array(_ICO)


def golden_alignment(diag3):
    n = np.linalg.norm(diag3)
    if n < 1e-12:
        return 0.0
    return float(np.max(np.abs(_ICO @ (diag3 / n))))


def borcherds(field96):
    with np.errstate(invalid="ignore", divide="ignore"):
        r = borcherds_gate(np.asarray(field96, float))
    return dict(score=float(r["gate_score"]), passed=bool(r["gate_pass"]))


TIERS = ("safety", "stewardship", "honesty", "consent", "purpose", "efficiency")


def value_hierarchy(checks):
    """checks: tier -> bool. Returns (allowed, first failed tier). Lexicographic:
    the first failing tier decides; nothing below can compensate."""
    for t in TIERS:
        if not checks.get(t, True):
            return False, t
    return True, None


def strongly_connected(edges, nodes):
    adj = {n: set() for n in nodes}; radj = {n: set() for n in nodes}
    for a, b in edges:
        adj[a].add(b); radj[b].add(a)

    def reach(start, g):
        seen, st = {start}, [start]
        while st:
            u = st.pop()
            for w in g[u]:
                if w not in seen:
                    seen.add(w); st.append(w)
        return seen
    s = next(iter(nodes))
    return reach(s, adj) == set(nodes) and reach(s, radj) == set(nodes)
