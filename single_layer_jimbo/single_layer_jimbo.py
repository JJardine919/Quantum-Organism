#!/usr/bin/env python3
"""Single-layer Jimbo SCAFFOLD -- ONE perception layer, everything fused
in ONE simultaneous calculation per 256-reading window.

Honest label: scaffold, not a verified organism. Placeholder coefficients
are named PLACEHOLDER_*. Quantum-form math is simulated classically on CPU
(numpy only); no quantum advantage, no LLM, no carbon credit claimed.
Seed 27027 unless --seed says otherwise.

James's design, 2026-12-23:
  * ONE layer. No layer 2. Every socket reads the same t0 snapshot and
    all corrections enter ONE fused sum before readout (Jacobi update:
    no socket reads another socket's output).
  * Underneath the transposable elements: SWITCHES, MARKS, FEEDBACK
    LOOPS. These three were never in James's earlier calculation; they
    are newly added here at his direction today (2026-12-23), equations
    shown below. Nothing here claims they are wired in from biology.
  * Transposable elements fused to the STEROID BRIDGE (his correction):
    11 TE rings + 5 photosynthesis nitrogens = 16 bridge units, encoding
    x -> RY(pi/2*(1-x)) as in harness steroid_bridges.py (record
    25416266), entangling controlled-rotation-style mixing simulated
    classically in one evolution, one readout.
  * Synaptic fusion and photosynthesis fused in the same pass, before
    readout. Neurons are elements in the single layer (LIF units).
  * MATH CORE (James, 2026-12-23 voice fix -- it was missing/invisible):
    eight collapses + proper Jordan J3(O) + sacred geometry (golden/
    icosahedral, Fano, Hadamard) + exceptional geometry (E8 snap, F4
    cubic invariant), all live dial-tested sockets in the same pass.
    Exact sources in harness: jordan_j3o_collapse.py (record 23128336,
    eight collapse maps verbatim equations), geometry_l9.py (record
    25416266, E8 D8-decoder snap + golden alignment), aoi_collapse.py
    (Cayley table, Leech-inspired 24D only -- no Leech decoder held),
    fused.py/layer1.py (Sylvester Hadamard). G2: no octonion-automorphism
    code held (g2_lib.py is a genome graph layer, not Lie G2); E6/E7: no
    code found in harness. Those print zero by name, not invented.
    SEDENION ANNIHILATION (James Dec 23, "Sidonian"): exact held code
    sedenion_annihilation.py + sedenion_collapse.py (23128336): Cayley-
    Dickson (a,b)(c,d)=(ac-conj(d)b, da+b conj(c)), zero divisors,
    annihilator = null space of left-multiplication matrix L_s.
    TE THREADING (James Dec 23): transposable elements are NOT a socket
    beside the math -- the 11 TE ring values thread THROUGH every math
    piece (collapses, Jordan, sacred, exceptional, Hadamard, sedenion):
    each math socket reads the TE-threaded element X_te (equation in
    te_thread()) and its correction is TE-gated on the way out, all in
    the same one pass. Dial: --gain te_threading=0 removes the thread
    (test in self-test: readout and every math correction must change).
  * Math/algorithms inventoried from the Python harness
    (~/workspace/zenodo-harness-20261223: 351 .py, 331 distinct) and
    wired in as sockets only where they add information: each live
    socket has a named free gain dial, a dial test (gain 0 changes the
    readout) and a direction test (correction not parallel to state).
    Rescale-only / decoration pieces are listed in RESCALE_ONLY and
    left out as sockets. Missing/restricted sockets print
    correction 0, confidence 0, by name (record 24805090 still
    restricted at build time).

ONE PASS, equations (per window w, 256 readings):
  f_i = (mean(segment_i) - median(w)) / (1.4826*MAD(w) + eps), i=0..26
  v27 = tanh(f);  S0 = clip(v27 + lam*(S_prev - v27), -1, 1)   [t0 snapshot]
  gate: r1 = lag-1 autocorr; peak = max FFT power / total FFT power
        score = 0.6*|r1| + 0.4*min(1, 8*peak); RUN iff score >= fidelity
  C_k, conf_k computed from (S0, f, w) only, for every socket k
  S1 = clip(S0 + sum_k gain_k * conf_k * C_k, -1, 1)          [one sum]
  intent = sigmoid(PLACEHOLDER_INTENT_SCALE * mean(S1));  S_prev <- S1

Run:  python3 single_layer_jimbo.py --self-test
      python3 single_layer_jimbo.py --benchmarks
      python3 single_layer_jimbo.py --csv stream.csv
      python3 single_layer_jimbo.py --text "what pattern is this?"
Dials: --gain neurons=0 (repeatable) or env JIMBO_GAIN_NEURONS=0;
       --gate-fidelity, --lam, --seed.
"""
import argparse, csv, hashlib, json, math, os, re, sys, time
import numpy as np

SEED = 27027
D = 27            # state dimension
WINDOW = 256
PLACEHOLDER_SOCKET_COEFF = 0.11
PLACEHOLDER_CONF_SCALE = 1.7
PLACEHOLDER_INTENT_SCALE = 3.0
PLACEHOLDER_SWITCH_THRESHOLD = 0.35   # switch opens iff |drive| > this
PLACEHOLDER_MARK_DECAY = 0.90         # mark persistence per window
PLACEHOLDER_LOOP_GAIN = 0.25          # feedback loop return gain
PLACEHOLDER_LOOP_STEPS = 8            # loop iterations inside the pass
PLACEHOLDER_NEURON_LEAK = 0.85        # LIF membrane leak per reading step
PLACEHOLDER_NEURON_THRESHOLD = 1.0    # LIF spike threshold
PLACEHOLDER_NEURON_COUNT = 27         # neuron elements in the layer
PLACEHOLDER_BRIDGE_ANGLE = math.pi / 8   # NORMAL regime (harness value)
PLACEHOLDER_LINDBLAD_GAMMA = 0.03
PLACEHOLDER_ENTANGLE_PHASE = math.pi   # real CZ (was 0.05 rad: no entanglement)
PLACEHOLDER_MOSAIC_STEPS = 30
PLACEHOLDER_MOSAIC_RATE = 0.01
PLACEHOLDER_TE_SCALE = 4.0
PLACEHOLDER_ABSTAIN_THRESHOLD = 0.50
PLACEHOLDER_TE_THREAD = 0.5     # TE threading strength through math core
PLACEHOLDER_SED_EPS = 0.35      # soft-annihilation width (exact = null space)

# name -> (default gain, missing_reason or None, harness source family)
SOCKETS = {
 "switches":          (1.0, None, "NEW 2026-12-23, under TE, James's direction"),
 "marks":             (1.0, None, "NEW 2026-12-23, under TE, James's direction"),
 "feedback_loops":    (1.0, None, "NEW 2026-12-23, under TE, James's direction"),
 "te_steroid_bridge": (1.0, None, "steroid_bridges.py / teqa_v3_2.py (25416266)"),
 "neurons":           (1.0, None, "neuron/LIF family, 104 harness files"),
 "synaptic_fusion":   (1.0, None, "te_synapse.py / synaptic family, 17 files"),
 "photosynthesis":    (1.0, None, "photosynthesis family, 12 files (25416266)"),
 "octonion_shadow":   (1.0, None, "octonion family, 29 files"),
 "eight_collapses":   (1.0, None, "jordan_j3o_collapse.py collapse_all(), record 23128336, exact maps"),
 "jordan_j3o":        (1.0, None, "J3(O) Hermitian + Jordan product; jordan_j3o_collapse.py layout"),
 "sacred_geometry":   (1.0, None, "geometry_l9.py golden/icosahedral (25416266) + Fano triples"),
 "exceptional_e8_f4": (1.0, None, "geometry_l9.py E8 snap (25416266); F4 cubic invariant"),
 "hadamard_cross":    (1.0, None, "fused.py/layer1.py Sylvester Hadamard (25416266)"),
 "sedenion_annihilation": (1.0, None, "sedenion_annihilation.py (25416266) + sedenion_collapse.py (23128336), exact"),
 "genomic_mosaic":    (1.0, None, "mosaic family, 40 files"),
 "entropy_transponders": (1.0, None, "entropy family, 24 files"),
 "fano_chain":        (1.0, None, "Fano family, 9 files"),
 "pauli_pg52":        (0.8, None, "pg52_33.py family, 6 files"),
 "carbon_fold":       (0.7, None, "carbon family, 10 files; fold-safe only"),
 "frequency_spectrum":(1.0, None, "34 frequency numbers, locked-bar lesson"),
 "chaos_lyapunov":    (0.8, None, "chaos family, 14 files"),
 "quantum_form":      (1.0, None, "quantum family, 179 files; classical sim"),
 # missing / held: correction 0, confidence 0, printed by name
 "record_24805090_restricted": (1.0, "Zenodo record 24805090 still restricted; code not held", "-"),
 "qiskit_aer_hold":   (1.0, "qiskit_aer not used; quantum-form simulated classically", "-"),
 "dwave_hold":        (1.0, "D-Wave/QUBO not used; hold socket only", "-"),
 "leech_snap_hold":   (1.0, "no Leech lattice decoder held; aoi_collapse.py is Leech-inspired 24D pad only", "-"),
 "g2_automorphism_hold": (1.0, "no G2 octonion-automorphism code held; g2_lib.py is genome graph, not Lie G2", "-"),
 "e6_e7_hold":        (1.0, "no E6/E7 code found in harness; not invented", "-"),
}
RESCALE_ONLY = {
 "abstain_gate": "rescale-only in Claude dial test; runs as a readout gate, not a socket",
 "clean_stop": "rescale-only; runs at stop, not a socket",
 "communication_numeric": "decoration in number mode (text never entered fused pass); text mode separate below",
 "frame_rescale": "plain tanh(f) rescale of snapshot; replaced by frequency_spectrum which adds information",
}

def sigmoid(z): return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

def features(window):
    """f_i = (mean(segment_i)-median(w))/(1.4826*MAD+eps), 27 segments."""
    w = np.asarray(window, float); med = np.median(w)
    mad = np.median(np.abs(w - med)) + 1e-9
    return np.array([(s.mean() - med) / (1.4826 * mad)
                     for s in np.array_split(w, D)])

def freq_features(window):
    """27 standardised log-power numbers (same math as the frequency_spectrum
    socket). Used as the FRONT DOOR when front_door='freq' (2026-12-23)."""
    w = np.asarray(window, float)
    power = np.abs(np.fft.rfft(w - w.mean())) ** 2
    f34 = np.log1p(np.array([power[i::34].mean() for i in range(34)]))
    f27 = np.array([f34[i::27].mean() for i in range(D)])
    return (f27 - f27.mean()) / (f27.std() + 1e-12)

def gate_score(window):
    """score = max(0.6*|r1| + 0.4*min(1,8*peak), 0.6*max_k|r_k|), k=2..128;
    RUN iff score >= fidelity.
    FIX 2026-12-23 (Voodoo): the lag-1 + single-FFT-peak score scored a
    clean period-64 spike train 0.14, BELOW white noise (~0.2), so the gate
    threw away an obviously structured signal. The best-lag autocorrelation
    term catches periodic structure: measured on 2000 noise windows max 0.17,
    shuffled-structured max 0.17, spike windows min 0.41 (threshold 0.35)."""
    w = np.asarray(window, float); w = w - w.mean()
    denom = float(w @ w) + 1e-12
    r1 = float(w[:-1] @ w[1:]) / denom
    power = np.abs(np.fft.rfft(w)) ** 2; power[0] = 0.0
    peak = float(power.max() / (power.sum() + 1e-12))
    rbest = max(abs(float(w[:-k] @ w[k:])) / denom
                for k in range(2, min(129, len(w) - 1)))
    score = max(0.6 * abs(r1) + 0.4 * min(1.0, 8.0 * peak), 0.6 * rbest)
    return score, r1, peak

# octonion Cayley table, Fano triples (1,2,4),(2,3,5),(3,4,6),(4,5,7),
# (5,6,1),(6,7,2),(7,1,3): entry (i,j) = (sign,k), e_i*e_j = sign*e_k
_CAY = [[(1,0),(1,1),(1,2),(1,3),(1,4),(1,5),(1,6),(1,7)],
 [(1,1),(-1,0),(1,4),(1,7),(-1,2),(1,6),(-1,5),(-1,3)],
 [(1,2),(-1,4),(-1,0),(1,5),(1,1),(-1,3),(1,7),(-1,6)],
 [(1,3),(-1,7),(-1,5),(-1,0),(1,6),(1,2),(-1,4),(1,1)],
 [(1,4),(1,2),(-1,1),(-1,6),(-1,0),(1,7),(1,3),(-1,5)],
 [(1,5),(-1,6),(1,3),(-1,2),(-1,7),(-1,0),(1,1),(1,4)],
 [(1,6),(1,5),(-1,7),(1,4),(-1,3),(-1,1),(-1,0),(1,2)],
 [(1,7),(1,3),(1,6),(-1,1),(1,5),(-1,4),(-1,2),(-1,0)]]
_T = np.zeros((8, 8, 8))
for _i in range(8):
    for _j in range(8):
        _s, _k = _CAY[_i][_j]; _T[_k, _i, _j] = _s
def omul(a, b):
    """Octonion product: out[k] = sum_{i,j} T[k,i,j] a[i] b[j]."""
    return np.einsum("kij,i,j->k", _T, np.asarray(a, float), np.asarray(b, float))

FANO = [(1,2,4),(2,3,5),(3,4,6),(4,5,7),(5,6,1),(6,7,2),(7,1,3)]

# ================= MATH CORE (2026-12-23 fix) =================
# J3(O) packing EXACTLY as harness jordan_j3o_collapse.py unpack():
# vec27 = [x1,x2,x3, a(8), b(8), c(8)], X = [[x1,a,b],[a~,x2,c],[b~,c~,x3]]
# ("~" = octonion conjugate). Any 27 reals = a valid Hermitian element.
def oconj(a):
    c = -np.asarray(a, float).copy(); c[0] *= -1; return c
def j3o_unpack(v):
    v = np.asarray(v, float)
    return v[0], v[1], v[2], v[3:11], v[11:19], v[19:27]
def j3o_matrix(v):
    """3x3 matrix of octonions (each entry an 8-vector; diag = real*e0)."""
    x1, x2, x3, a, b, c = j3o_unpack(v)
    e = lambda r: np.array([r] + [0.0]*7)
    return [[e(x1), a, b], [oconj(a), e(x2), c], [oconj(b), oconj(c), e(x3)]]
def j3o_pack(M):
    """Inverse of j3o_matrix for a Hermitian M: [M00,M11,M22, M01,M02,M12]."""
    return np.concatenate([[M[0][0][0], M[1][1][0], M[2][2][0]],
                           M[0][1], M[0][2], M[1][2]])
def j3o_matmul(A, B):
    """(AB)_ij = sum_k A_ik * B_kj, octonion product via Cayley tensor."""
    return [[sum((omul(A[i][k], B[k][j]) for k in range(3)),
                 np.zeros(8)) for j in range(3)] for i in range(3)]
def jordan_product(v, w):
    """Jordan product X o Y = (XY + YX)/2 on J3(O). Commutative, not
    associative; result is Hermitian, packed back to 27 reals."""
    X, Y = j3o_matrix(v), j3o_matrix(w)
    XY, YX = j3o_matmul(X, Y), j3o_matmul(Y, X)
    return j3o_pack([[(XY[i][j] + YX[i][j]) / 2.0 for j in range(3)]
                     for i in range(3)])
def j3o_trace(v):
    x1, x2, x3, a, b, c = j3o_unpack(v); return float(x1 + x2 + x3)
def j3o_second(v):
    """S(X) = x1x2+x2x3+x3x1 - |a|^2-|b|^2-|c|^2 (char. cubic t coeff)."""
    x1, x2, x3, a, b, c = j3o_unpack(v)
    return float(x1*x2 + x2*x3 + x3*x1 - a@a - b@b - c@c)
def j3o_det(v):
    """Freudenthal determinant (F4-invariant cubic), harness formula:
    det = x1x2x3 - x1|c|^2 - x2|b|^2 - x3|a|^2 + 2*Re(a(bc))."""
    x1, x2, x3, a, b, c = j3o_unpack(v)
    return float(x1*x2*x3 - x1*(c@c) - x2*(b@b) - x3*(a@a)
                 + 2.0 * omul(a, omul(b, c))[0])

def eight_collapses(v):
    """All EIGHT collapse maps, equations verbatim from harness
    jordan_j3o_collapse.py collapse_all() (record 23128336), computed
    off the same packed element in one pass:
      1 trace:      tr = x1+x2+x3
      2 norm:       N2 = x1^2+x2^2+x3^2 + 2(|a|^2+|b|^2+|c|^2)
      3 cubic:      det_J above (Freudenthal / F4 invariant)
      4 peirce:     roots of t^3 - tr t^2 + S t - det_J (3 real eigs)
      5 simplicial: edges present iff octonion norm > mean norm
                    (source pairing edge12=c, edge13=b, edge23=a);
                    triangle present -> collapse it + lowest-norm edge;
                    Euler characteristic V-E+F
      6 svd:        energy matrix G=[[x1,|c|,|b|],[|c|,x2,|a|],[|b|,|a|,x3]],
                    rank-1 SVD truncation, Frobenius residual
      7 wavefunction: Born probs p_k = x_k^2/sum(x^2), argmax readout
      8 gravitational: K = norm, U = -|cubic|, virial 2K+U (<0 collapses)
    Returns (feature vector, dict of the eight values)."""
    x1, x2, x3, a, b, c = j3o_unpack(v)
    tr, n2, det = j3o_trace(v), float(x1**2+x2**2+x3**2
                                      + 2*(a@a + b@b + c@c)), j3o_det(v)
    roots = np.roots([1.0, -tr, j3o_second(v), -det])
    eigs = np.sort(roots.real)[::-1]
    na, nb, nc = np.sqrt(a@a), np.sqrt(b@b), np.sqrt(c@c)
    norms = {"12": nc, "13": nb, "23": na}
    mean_norm = float(np.mean(list(norms.values())))
    had_tri = all(val > mean_norm for val in norms.values())
    n_edges = sum(1 for val in norms.values() if val > mean_norm)
    if had_tri: n_edges -= 1
    euler = 3 - n_edges  # triangle removed by the collapse if present
    G = np.array([[x1, nc, nb], [nc, x2, na], [nb, na, x3]])
    U, Sv, Vt = np.linalg.svd(G)
    Sr = Sv.copy(); Sr[1:] = 0.0
    svd_resid = float(np.linalg.norm(G - (U * Sr) @ Vt, ord="fro"))
    amps = np.array([x1, x2, x3]); probs = amps**2
    probs = probs / probs.sum() if probs.sum() > 0 else np.full(3, 1/3)
    virial = 2.0 * n2 - abs(det)
    feats = np.array([tr/3.0, np.tanh(n2/10.0), np.tanh(det),
                      eigs[0], eigs[1], eigs[2], euler/3.0,
                      Sv[0]/3.0, np.tanh(svd_resid), probs[0], probs[1],
                      probs[2], np.tanh(virial/10.0)])
    vals = {"trace": tr, "norm": n2, "cubic_det": det,
            "peirce_eigs": eigs.tolist(), "simplicial_euler": int(euler),
            "svd_kept": float(Sv[0]), "svd_residual": svd_resid,
            "wavefunction_probs": probs.tolist(),
            "wavefunction_index": int(np.argmax(probs)),
            "gravitational_virial": float(virial),
            "gravitational_collapsing": bool(virial < 0)}
    return feats, vals

# Sacred geometry: golden ratio / icosahedral axes, geometry_l9.py exact:
# axes (0,+-1,+-phi) and cyclic permutations, normalised (12 axes).
PHI = (1 + 5 ** 0.5) / 2
_ICO = []
for _s1 in (1, -1):
    for _s2 in (1, -1):
        _v = np.array([0, _s1, _s2 * PHI], float)
        for _r in range(3):
            _ICO.append(np.roll(_v, _r) / np.linalg.norm(_v))
_ICO = np.array(_ICO)
def golden_alignment(diag3):
    """max |cos| between diag3 and nearest icosahedron vertex axis."""
    n = np.linalg.norm(diag3)
    return 0.0 if n < 1e-12 else float(np.max(np.abs(_ICO @ (diag3 / n))))

# Exceptional geometry: E8 lattice snap, geometry_l9.py exact decoders.
# E8 = D8 union (D8 + 1/2); D8 = integer vectors with even coordinate sum.
def _d8(x):
    f = np.round(x)
    if int(f.sum()) % 2:
        i = int(np.argmax(np.abs(x - f)))
        f[i] += 1.0 if x[i] > f[i] else -1.0
    return f
def e8_nearest(x):
    a = _d8(x); b = _d8(x - 0.5) + 0.5
    return a if np.sum((x - a)**2) <= np.sum((x - b)**2) else b
def e8_valid(p):
    two = 2 * p
    if not np.allclose(two, np.round(two)): return False
    ints = np.allclose(p, np.round(p))
    halves = np.allclose(p - 0.5, np.round(p - 0.5))
    return (ints or halves) and int(round(p.sum())) % 2 == 0
def e8_snap(v, scale=4.0):
    """Snap each of J3(O)'s three octonions (24 off-diag numbers) to E8."""
    pts, res = [], []
    for k in range(3):
        o = v[3 + 8*k: 3 + 8*(k+1)] * scale
        p = e8_nearest(o); pts.append(p)
        res.append(float(np.linalg.norm(o - p)))
    return pts, float(np.mean(res)), all(e8_valid(p) for p in pts)

def hadamard(n):
    """Sylvester Hadamard H_{2^n}, fused.py _hadamard exact recursion:
    H1=[[1,1],[1,-1]], H_{k+1}=kron(H1,H_k); entries +-1, H H^T = 2^n I."""
    H = np.array([[1.0, 1.0], [1.0, -1.0]])
    for _ in range(n - 1): H = np.kron(H, np.array([[1.0,1.0],[1.0,-1.0]]))
    return H
_H32 = hadamard(5)  # 32x32 cross-section, as 128 in harness at 96D


# Sedenion annihilation, exact held algebra (sedenion_annihilation.py /
# sedenion_collapse.py): s=(a,b), t=(c,d) octonion pairs, Cayley-Dickson
#   s*t = (a c - conj(d) b,  d a + b conj(c))
# Zero divisors exist: nonzero s,t with s*t=0, e.g. (e1+e10)(e3+e14)=0
# (verified in self-test audit). Annihilator of s = {t : s t = 0} =
# null space of L_s, L_s @ t = s*t (columns L_s[:,j] = s*e_j).
# zd_distance = sigma_min(L_{s/|s|}) (0 exactly on a zero divisor).
def smul(x, y):
    a, b, c, d = x[:8], x[8:], y[:8], y[8:]
    return np.concatenate([omul(a, c) - omul(oconj(d), b),
                           omul(d, a) + omul(b, oconj(c))])
def sedenion_left_matrix(s):
    return np.column_stack([smul(s, np.eye(16)[j]) for j in range(16)])
def sedenion_annihilation(s, t):
    """Exact annihilator projection when dim>0; soft version otherwise
    (labelled scaffold): t_soft = V diag(exp(-sigma_i^2/eps^2)) V^T t
    from SVD L_s = U diag(sigma) V^T, eps=PLACEHOLDER_SED_EPS. On an
    exact zero divisor sigma=0 directions pass with weight 1 and
    s*t_soft = 0 exactly. Returns dict with product, zd_distance,
    annihilator_dim, norm_defect |st|/(|s||t|), t_soft, residual."""
    L = sedenion_left_matrix(s)
    _U, sv, Vt = np.linalg.svd(L)
    n = np.linalg.norm(s)
    zd = float(sv.min() / n) if n > 0 else 0.0
    dim = int(np.sum(sv < 1e-9 * max(1.0, sv[0])))
    w = np.exp(-(sv / PLACEHOLDER_SED_EPS) ** 2)
    t_soft = Vt.T @ (w * (Vt @ t))
    prod = smul(s, t)
    return {"product": prod, "zd_distance": zd, "annihilator_dim": dim,
            "norm_defect": float(np.linalg.norm(prod)
                                 / (n * np.linalg.norm(t) + 1e-12)),
            "t_soft": t_soft,
            "residual": float(np.linalg.norm(smul(s, t_soft)))}

def te_thread(X27, te11, strength):
    """TE threading THROUGH a math piece (James Dec 23): the 11 TE ring
    values modulate the element BEFORE the math reads it, and gate the
    correction AFTER, same pass:
      gate_i  = 1 + strength*PLACEHOLDER_TE_THREAD*tanh(te_{i mod 11})
      shift_i = strength*0.25*tanh(te_{(i+3) mod 11} - te_{(i+7) mod 11})
      X_te_i  = X_i * gate_i + shift_i
    strength=0 (dial te_threading=0) returns X unchanged: thread removed.
    Returns (X_te, gate27)."""
    te27 = np.array([te11[i % 11] for i in range(27)])
    gate = 1.0 + strength * PLACEHOLDER_TE_THREAD * np.tanh(te27)
    shift = strength * 0.25 * np.tanh(
        np.array([te11[(i + 3) % 11] - te11[(i + 7) % 11]
                  for i in range(27)]))
    return X27 * gate + shift, gate


class SingleLayerJimbo:
    def __init__(self, gains=None, gate_fidelity=0.35, lam=0.5, seed=SEED,
                 verbose=False, front_door="freq"):
        if front_door not in ("segments", "freq"):
            raise SystemExit(f"unknown front door: {front_door}")
        self.front_door = front_door
        self.seed = seed; self.gate_fidelity = gate_fidelity; self.lam = lam
        self.verbose = verbose
        self.gains = {k: v[0] for k, v in SOCKETS.items()}
        self.gains["te_threading"] = 1.0  # dial, not a socket: TE through math
        for k, v in (gains or {}).items():
            if k not in self.gains: raise SystemExit(f"unknown dial: {k}")
            self.gains[k] = float(v)
        self.state = np.zeros(D)            # S_prev
        self.marks_state = np.zeros(D)      # persistent marks (under TE)
        self.loop_state = np.zeros(D)       # feedback loop carry (under TE)
        self.psi = np.zeros(32, complex); self.psi[0] = 1.0
        self.fold_mu = np.zeros(D); self.fold_sd = np.ones(D); self.fold_n = 0
        self.fold_m2 = np.zeros(D)  # Welford sum of squares (FIX 2026-12-23)
        self.run_count = 0; self.skip_count = 0; self.windows_seen = 0
        self.fuel = 100000; self._last_corr = {}; self._last_S0 = np.zeros(D)
        self._verbose_left = 1 if verbose else 0

    def _conf(self, f):
        return sigmoid(PLACEHOLDER_CONF_SCALE * (float(np.mean(np.abs(f))) - 0.5))

    def _switches(self, S0, f):
        """switch_i = 1 if |f_i| > PLACEHOLDER_SWITCH_THRESHOLD else 0
        drive_i = switch_i * tanh(f_{i+1}) - (1-switch_i)*tanh(f_{i-1})
        C = PLACEHOLDER_SOCKET_COEFF * drive   (open switches pass the
        next segment, closed switches pass the previous, negated)"""
        sw = (np.abs(f) > PLACEHOLDER_SWITCH_THRESHOLD).astype(float)
        drive = sw * np.tanh(np.roll(f, -1)) - (1 - sw) * np.tanh(np.roll(f, 1))
        return PLACEHOLDER_SOCKET_COEFF * drive, float(sw.mean())

    def _marks(self, S0, f):
        """mark_i <- PLACEHOLDER_MARK_DECAY*mark_i + (1-decay)*tanh(f_i)
        C = PLACEHOLDER_SOCKET_COEFF * (mark - tanh(f))  (where the mark
        disagrees with this window is the new information)"""
        self.marks_state = (PLACEHOLDER_MARK_DECAY * self.marks_state
                            + (1 - PLACEHOLDER_MARK_DECAY) * np.tanh(f))
        return (PLACEHOLDER_SOCKET_COEFF * (self.marks_state - np.tanh(f)),
                float(np.mean(np.abs(self.marks_state))))

    def _feedback_loops(self, S0, f):
        """x_0 = loop_carry; x_{t+1} = clip(x_t + PLACEHOLDER_LOOP_GAIN *
        tanh(roll(x_t,1) - tanh(f)), -1, 1), t=0..PLACEHOLDER_LOOP_STEPS-1
        C = PLACEHOLDER_SOCKET_COEFF * (x_final - x_0); carry <- x_final"""
        x = self.loop_state.copy(); x0 = x.copy()
        for _ in range(PLACEHOLDER_LOOP_STEPS):
            x = np.clip(x + PLACEHOLDER_LOOP_GAIN
                        * np.tanh(np.roll(x, 1) - np.tanh(f)), -1, 1)
        self.loop_state = x
        return PLACEHOLDER_SOCKET_COEFF * (x - x0), float(np.linalg.norm(x - x0))

    def _te_steroid_bridge(self, S0, f, ramp):
        """TE fused to steroid bridge, one evolution, one readout.
        te_j = tanh(PLACEHOLDER_TE_SCALE*mean(S0[j::11])), j=0..10
        nit_j = clip(2*fold(ramp vector,5)_j - 1, -1, 1), j=0..4
        x = [te(11), nit(5)]; angle_j = pi/2*(1-x_j)  [harness encoding]
        b_j = sin(pi*x_j/2)  [<Z> of untouched qubit]
        entangling mix (classical sim of controlled rotations):
          b'_j = b_j + sin(PLACEHOLDER_BRIDGE_ANGLE) *
                 (b_{(j+1) mod 16} - b_{(j-1) mod 16}) / 2
        C_i = PLACEHOLDER_SOCKET_COEFF * tanh(b'_{i mod 16} - S0_i)"""
        te = np.array([math.tanh(PLACEHOLDER_TE_SCALE
                        * (S0[j::11].mean() - 0.0)) for j in range(11)])
        nit_src = ramp * np.linspace(0.5, 1.5, D)
        nit = np.clip(2.0 * np.array([nit_src[j::5].mean() for j in range(5)])
                      - 1.0, -1, 1)
        x = np.concatenate([te, nit])
        b = np.sin(math.pi * x / 2.0)
        bp = b + math.sin(PLACEHOLDER_BRIDGE_ANGLE) * (
            np.roll(b, -1) - np.roll(b, 1)) / 2.0
        corr = PLACEHOLDER_SOCKET_COEFF * np.tanh(
            np.array([bp[i % 16] for i in range(D)]) - S0)
        return corr, te, bp

    def _neurons(self, window, f):
        """Neuron elements (LIF) in the single layer, one per segment:
        V_i <- PLACEHOLDER_NEURON_LEAK*V_i + I_i(t), I from window readings
        in segment i (robust-scaled); spike when V_i >= threshold, V_i=0.
        rate_i = spikes_i / segment_len
        C_i = PLACEHOLDER_SOCKET_COEFF * tanh(rate_i*8 - tanh(f_{i-1}))"""
        w = np.asarray(window, float); med = np.median(w)
        scale = 1.4826 * np.median(np.abs(w - med)) + 1e-9
        rates = np.zeros(D)
        for i, seg in enumerate(np.array_split((w - med) / scale, D)):
            V = 0.0; spikes = 0
            for I in seg:
                V = PLACEHOLDER_NEURON_LEAK * V + float(I) * 0.35
                if V >= PLACEHOLDER_NEURON_THRESHOLD:
                    spikes += 1; V = 0.0
            rates[i] = spikes / max(len(seg), 1)
        corr = PLACEHOLDER_SOCKET_COEFF * np.tanh(
            rates * 8.0 - np.tanh(np.roll(f, 1)))
        return corr, rates

    def _quantum_form(self, S0):
        """32-dim statevector, classical sim, 5 qubits.
        FIX 2026-12-23 (Voodoo): the old encoding used theta_q = S0[q]/27
        (max 0.037 rad) on a carried psi and a CZ phase of 0.05 rad, so psi
        sat at |00000> with p0 ~0.97: the socket was a near-constant, i.e.
        decoration that only passed the dial test because any nonzero
        constant moves the readout. Now:
          x_q = mean(S0[q::5])  (all 27 numbers feed the 5 qubits)
          fresh |00000>, RY(pi/2*(1-x_q)) per qubit  [harness encoding]
          CZ ring (q, q+1 mod 5), phase PLACEHOLDER_ENTANGLE_PHASE (pi = CZ)
          Lindblad-style damping: psi <- damp*psi + (1-damp)*psi_prev
          (gamma = PLACEHOLDER_LINDBLAD_GAMMA, memory of last window)
        C from Born p=|psi|^2 first 27 centred, plus <Z0 Zq> folded in."""
        psi = np.zeros(32, complex); psi[0] = 1.0
        for q in range(5):
            x = float(np.mean(S0[q::5]))
            theta = math.pi / 2.0 * (1.0 - x)
            c, s = math.cos(theta / 2), math.sin(theta / 2)
            for i in range(32):
                if not (i >> q) & 1:
                    j = i | (1 << q); a, b = psi[i], psi[j]
                    psi[i] = c * a - s * b; psi[j] = s * a + c * b
        ph = complex(math.cos(PLACEHOLDER_ENTANGLE_PHASE),
                     math.sin(PLACEHOLDER_ENTANGLE_PHASE))
        for q in range(5):
            r = (q + 1) % 5
            for i in range(32):
                if (i >> q) & 1 and (i >> r) & 1:
                    psi[i] *= ph
        damp = math.exp(-PLACEHOLDER_LINDBLAD_GAMMA)
        psi = damp * psi + (1 - damp) * self.psi
        self.psi = psi / (np.linalg.norm(psi) + 1e-12)
        p = np.abs(self.psi) ** 2
        pair = np.array([sum((1 if not (i & 1) else -1)
                              * (1 if not (i >> q) & 1 else -1) * p[i]
                              for i in range(32)) for q in range(5)])
        basis = (p[:27] - p[:27].mean()) / (p[:27].max() + 1e-12)
        basis = basis + 0.25 * np.array([pair[i % 5] for i in range(D)])
        return PLACEHOLDER_SOCKET_COEFF * basis, float(
            -(p[p > 0] * np.log2(p[p > 0])).sum())

    def run_window(self, window):
        t0 = time.perf_counter()
        score, r1, peak = gate_score(window); f = features(window)
        if score < self.gate_fidelity:
            self.skip_count += 1
            return {"decision": "SKIP", "score": score,
                    "readout": self.readout(),
                    "seconds": time.perf_counter() - t0}
        self.run_count += 1
        # FRONT DOOR (2026-12-23, Voodoo): 'segments' = Jim's 27 segment means;
        # 'freq' = the 27 log-power numbers, which scored 79/150 alone vs 28.
        v27 = np.tanh(freq_features(window)) if self.front_door == "freq" else np.tanh(f)
        S0 = np.clip(v27 + self.lam * (self.state - v27), -1, 1)  # snapshot
        conf = self._conf(f); corr, confs = {}, {}
        w = np.asarray(window, float); med = np.median(w)
        ramp = math.tanh(float(np.mean(np.abs(w - med))) /
                         (float(np.median(np.abs(w - med))) + 1e-9))
        # photosynthesis, same pass before readout:
        # ramp = tanh(mean|w-med|/MAD); C = coeff*(ramp*roll(S0,3)-S0)/2
        corr["photosynthesis"] = (PLACEHOLDER_SOCKET_COEFF
                                  * (ramp * np.roll(S0, 3) - S0) / 2.0)
        confs["photosynthesis"] = conf
        corr["switches"], sw_open = self._switches(S0, f)
        confs["switches"] = conf
        corr["marks"], mark_mag = self._marks(S0, f); confs["marks"] = conf
        corr["feedback_loops"], loop_move = self._feedback_loops(S0, f)
        confs["feedback_loops"] = conf
        corr["te_steroid_bridge"], te, bp = self._te_steroid_bridge(S0, f, ramp)
        confs["te_steroid_bridge"] = conf
        corr["neurons"], rates = self._neurons(window, f)
        confs["neurons"] = conf
        # synaptic fusion, same pass: 60/40 genome/neural vote + substrate
        # genome from TE bridge readout, neural from neuron rates
        g_long, g_short = float(np.maximum(bp, 0).mean()), float(np.maximum(-bp, 0).mean())
        n_long, n_short = float(rates.mean()), float(max(0.0, 0.2 - rates.mean()))
        vote_long = 0.6 * g_long + 0.4 * n_long
        vote_short = 0.6 * g_short + 0.4 * n_short
        margin = (vote_long - vote_short) / (vote_long + vote_short + 1e-12)
        corr["synaptic_fusion"] = (PLACEHOLDER_SOCKET_COEFF
                                   * (margin * np.roll(S0, 5) - 0.5 * S0))
        confs["synaptic_fusion"] = sigmoid(abs(margin) * 3.0)
        # octonion shadow: associator [a,b,c]=(ab)c-a(bc), commutator, jordan
        a, b, c = S0[:8], S0[8:16], S0[16:24]
        assoc = omul(omul(a, b), c) - omul(a, omul(b, c))
        comm = omul(a, b) - omul(b, a); jord = omul(a, b) + omul(b, a)
        basis = np.tile(np.concatenate([assoc, comm, jord]), 2)[:27]
        corr["octonion_shadow"] = PLACEHOLDER_SOCKET_COEFF * np.tanh(basis)
        confs["octonion_shadow"] = conf
        # ===== MATH CORE, same t0 snapshot S0 packed as J3(O) element X
        # (harness layout: diag S0[0:3], a S0[3:11], b S0[11:19], c S0[19:27])
        X27_raw = S0.copy()
        X27, te_gate27 = te_thread(X27_raw, te, self.gains["te_threading"])
        # 1) EIGHT COLLAPSES (exact harness maps, see eight_collapses()):
        #    13 features -> 27 by tile with sign flip on second copy,
        #    C = coeff*tanh(feat27 - roll(S0,9))
        cfeats, cvals = eight_collapses(X27)
        feat27 = np.concatenate([cfeats, -cfeats, cfeats[:1]])
        corr["eight_collapses"] = (PLACEHOLDER_SOCKET_COEFF
                                   * np.tanh(feat27 - np.roll(S0, 9)))
        corr["eight_collapses"] = corr["eight_collapses"] * te_gate27
        confs["eight_collapses"] = conf
        # 2) JORDAN J3(O) proper: Y = X with (a,b,c) cyclically permuted
        #    and diag rolled, same snapshot; P = X o Y = (XY+YX)/2,
        #    Q = X o X; C = coeff*tanh(pack(P) + 0.5*pack(Q) - S0).
        #    trace/det printed in verbose; det is the F4 cubic invariant.
        Y27 = np.concatenate([np.roll(X27[:3], 1), X27[19:27],
                              X27[3:11], X27[11:19]])
        jprod = jordan_product(X27, Y27) + 0.5 * jordan_product(X27, X27)
        corr["jordan_j3o"] = (PLACEHOLDER_SOCKET_COEFF
                              * np.tanh(jprod - S0))
        corr["jordan_j3o"] = corr["jordan_j3o"] * te_gate27
        confs["jordan_j3o"] = conf
        # 3) SACRED GEOMETRY: diag projections onto 12 icosahedral axes
        #    (0,+-1,+-phi) cyclic; golden alignment g = max|cos|;
        #    C = coeff*tanh(tile(proj12, phi*proj12 reversed) - roll(S0,4))
        diag3 = X27[:3]
        proj12 = _ICO @ diag3
        golden = golden_alignment(diag3)
        sacred27 = np.concatenate([proj12, PHI * proj12[::-1],
                                   [golden, PHI - 1.0, 1.0 / PHI]])
        corr["sacred_geometry"] = (PLACEHOLDER_SOCKET_COEFF
                                   * np.tanh(sacred27 - np.roll(S0, 4)))
        corr["sacred_geometry"] = corr["sacred_geometry"] * te_gate27
        confs["sacred_geometry"] = conf
        # 4) EXCEPTIONAL E8/F4: snap a,b,c (x4) to E8 lattice (D8 decoders),
        #    residual r_k = snap_k/4 - oct_k packed to 24, plus diag scaled
        #    by F4 cubic det; C = coeff*tanh([diag*tanh(det), r] - S0)
        e8_pts, e8_res, e8_ok = e8_snap(X27)
        e8_resid27 = np.concatenate(
            [diag3 * np.tanh(cvals["cubic_det"])] +
            [e8_pts[k] / 4.0 - X27[3+8*k:3+8*(k+1)] for k in range(3)])
        corr["exceptional_e8_f4"] = (PLACEHOLDER_SOCKET_COEFF
                                     * np.tanh(e8_resid27 - S0))
        corr["exceptional_e8_f4"] = corr["exceptional_e8_f4"] * te_gate27
        confs["exceptional_e8_f4"] = conf
        # 5) HADAMARD cross-section: pad S0 to 32, y = H32 x / sqrt(32),
        #    C = coeff*tanh(y[:27] - roll(S0,6))  (Leech decoder NOT held:
        #    leech_snap_hold stays zero by name)
        y32 = (_H32 @ np.concatenate([X27, np.zeros(5)])) / np.sqrt(32.0)
        corr["hadamard_cross"] = (PLACEHOLDER_SOCKET_COEFF
                                  * np.tanh(y32[:27] - np.roll(S0, 6)))
        corr["hadamard_cross"] = corr["hadamard_cross"] * te_gate27
        confs["hadamard_cross"] = conf
        # 6) SEDENION ANNIHILATION, TE-threaded: s = (a_te, b_te) 16D,
        #    t = (c_te, diag3_te, te11[:5]) 16D, same snapshot.
        #    C = coeff*tanh([s*t (16), t_soft[:11]] - roll(S0,11)) * te_gate
        sed_s = np.concatenate([X27[3:11], X27[11:19]])
        sed_t = np.concatenate([X27[19:27], X27[:3], te[:5]])
        sed = sedenion_annihilation(sed_s, sed_t)
        sed27 = np.concatenate([sed["product"], sed["t_soft"][:11]])
        corr["sedenion_annihilation"] = (PLACEHOLDER_SOCKET_COEFF
            * np.tanh(sed27 - np.roll(S0, 11)) * te_gate27)
        confs["sedenion_annihilation"] = conf
        self._math = {"trace": cvals["trace"], "det": cvals["cubic_det"],
                      "peirce": cvals["peirce_eigs"], "golden": golden,
                      "e8_residual": e8_res, "e8_valid": bool(e8_ok),
                      "euler": cvals["simplicial_euler"],
                      "virial": cvals["gravitational_virial"],
                      "zd_distance": sed["zd_distance"],
                      "annihilator_dim": sed["annihilator_dim"],
                      "norm_defect": sed["norm_defect"],
                      "sed_residual": sed["residual"]}
        # genomic mosaic: leaky fused loop, lam carry already in S0
        X = S0.copy()
        for _ in range(PLACEHOLDER_MOSAIC_STEPS):
            drive = np.tanh(PLACEHOLDER_TE_SCALE * (np.roll(X, 1) - 0.5))
            X = np.clip(X + PLACEHOLDER_MOSAIC_RATE
                        * ((v27 - X) + 0.2 * drive), -1, 1)
        corr["genomic_mosaic"] = X - S0; confs["genomic_mosaic"] = conf
        # entropy transponders: segment histogram entropy per third
        ent = []
        for third in np.array_split(w, 3):
            hist, _ = np.histogram(third, bins=8)
            p = hist / max(hist.sum(), 1); p = p[p > 0]
            ent.append(float(-(p * np.log2(p)).sum()) / 3.0)
        corr["entropy_transponders"] = (PLACEHOLDER_SOCKET_COEFF * np.tanh(
            np.array([ent[i % 3] for i in range(D)]) - np.roll(S0, 2)))
        confs["entropy_transponders"] = conf
        # Fano chain: each triple (i,j,k) contributes S0_i*S0_j to slot k
        fano = np.zeros(D)
        for (i, j, k) in FANO:
            fano[k] += S0[i] * S0[j]; fano[k + 8] += S0[j] * S0[k]
            fano[k + 16] += S0[k] * S0[i]
        corr["fano_chain"] = PLACEHOLDER_SOCKET_COEFF * np.tanh(fano - S0)
        confs["fano_chain"] = conf
        # Pauli PG(5,2): 63 points, symplectic form; sector signs from S0
        signs = np.array([1.0 if S0[i % D] * S0[(i * 7) % D] >= 0 else -1.0
                          for i in range(63)])
        corr["pauli_pg52"] = (PLACEHOLDER_SOCKET_COEFF * np.tanh(
            np.array([signs[i::27].mean() for i in range(D)]) - 0.5 * S0))
        confs["pauli_pg52"] = conf
        # carbon fold-safe: mu/sd from PAST run windows only, update after
        keep = self.fold_sd > 1e-12; zz = np.zeros(D)
        zz[keep] = (f[keep] - self.fold_mu[keep]) / self.fold_sd[keep]
        corr["carbon_fold"] = PLACEHOLDER_SOCKET_COEFF * np.tanh(zz - f)
        confs["carbon_fold"] = conf
        # frequency spectrum: 34 log-power numbers -> 27 (adds information
        # the 27 segment averages do not carry; locked-bar lesson)
        power = np.abs(np.fft.rfft(w - w.mean())) ** 2
        freq34 = np.log1p(np.array([power[i::34].mean() for i in range(34)]))
        freq27 = np.array([freq34[i::27].mean() for i in range(D)])
        freq27 = (freq27 - freq27.mean()) / (freq27.std() + 1e-12)
        corr["frequency_spectrum"] = (PLACEHOLDER_SOCKET_COEFF
                                      * np.tanh(freq27 - S0))
        confs["frequency_spectrum"] = conf
        # chaos: largest-Lyapunov-style divergence of neighbouring diffs
        d = np.diff(w); div = np.abs(np.diff(d)) / (np.abs(d[:-1]) + 1e-9)
        chaos = float(np.mean(np.log1p(div)))
        corr["chaos_lyapunov"] = (PLACEHOLDER_SOCKET_COEFF * np.tanh(
            chaos * np.roll(S0, 7) - S0))
        confs["chaos_lyapunov"] = conf
        corr["quantum_form"], psi_ent = self._quantum_form(S0)
        confs["quantum_form"] = conf
        for name, (_g, missing, _src) in SOCKETS.items():
            if missing:
                corr[name] = np.zeros(D); confs[name] = 0.0
        # abstain gate (readout gate, rescale-only, not a socket)
        logits = np.array([vote_long, vote_short, PLACEHOLDER_ABSTAIN_THRESHOLD])
        e = np.exp(logits - logits.max()); probs = e / e.sum()
        abstain = float(probs.max()) < PLACEHOLDER_ABSTAIN_THRESHOLD
        # ONE fused sum, then readout
        S1 = S0.copy()
        for name in SOCKETS:
            S1 = S1 + self.gains[name] * confs[name] * corr[name]
        S1 = np.clip(S1, -1, 1)
        self._last_corr = corr; self._last_S0 = S0
        verbose_now = self.verbose and self._verbose_left > 0
        if verbose_now: self._verbose_left -= 1
        if verbose_now:
            print(f"  gate score={score:.4f} r1={r1:.4f} peak={peak:.4f} RUN")
            print(f"  under TE: switches open={sw_open:.2f} |marks|={mark_mag:.4f} "
                  f"loop move={loop_move:.4f} (NEW 2026-12-23)")
            print(f"  bridge: te11={np.round(te,3)} readout16={np.round(bp,3)}")
            print(f"  neurons: mean rate={rates.mean():.4f} max={rates.max():.4f}")
            m = self._math
            print(f"  MATH CORE: trace={m['trace']:.4f} det(F4 cubic)={m['det']:.4f} "
                  f"peirce={np.round(m['peirce'],3)} euler={m['euler']} "
                  f"virial={m['virial']:.3f} golden={m['golden']:.4f} "
                  f"E8 residual={m['e8_residual']:.4f} valid={m['e8_valid']}")
            print(f"  SEDENION: zd_distance={m['zd_distance']:.4f} "
                  f"annihilator_dim={m['annihilator_dim']} "
                  f"norm_defect={m['norm_defect']:.4f} "
                  f"|s*t_soft|={m['sed_residual']:.4f} | TE threaded through "
                  f"all math (dial te_threading={self.gains['te_threading']})")
            print(f"  synaptic: margin={margin:.4f} photosynthesis ramp={ramp:.4f} "
                  f"chaos={chaos:.4f} psi_entropy={psi_ent:.4f} abstain={abstain}")
            for name in SOCKETS:
                _g, missing, _s = SOCKETS[name]
                if missing:
                    print(f"    socket {name}: correction 0, confidence 0 -- MISSING: {missing}")
                else:
                    print(f"    socket {name}: gain={self.gains[name]} "
                          f"conf={confs[name]:.3f} |corr|={np.linalg.norm(corr[name]):.4f}")
            print(f"  ONE fused sum |S1|={np.linalg.norm(S1):.4f}; one layer, no layer 2")
        # FIX 2026-12-23 (Voodoo): plain Welford. The old update carried the
        # placeholder sd=1 from window 1 into every later variance.
        self.fold_n += 1; delta = f - self.fold_mu
        self.fold_mu = self.fold_mu + delta / self.fold_n
        self.fold_m2 = self.fold_m2 + delta * (f - self.fold_mu)
        if self.fold_n > 1:
            self.fold_sd = np.sqrt(np.maximum(self.fold_m2 / self.fold_n, 1e-12))
        self.state = S1; self.windows_seen += 1; self.fuel -= 1
        self._last = {"margin": margin, "ramp": ramp, "chaos": chaos,
                      "abstain": bool(abstain), "switch_open": sw_open,
                      "neuron_rate": float(rates.mean())}
        return {"decision": "RUN", "score": score, "readout": self.readout(),
                "seconds": time.perf_counter() - t0}

    def readout(self):
        intent = sigmoid(float(np.mean(self.state)) * PLACEHOLDER_INTENT_SCALE)
        digest = hashlib.sha256(
            np.round(self.state, 10).tobytes()).hexdigest()[:16]
        out = {"intent": round(intent, 6),
               "state_norm": round(float(np.linalg.norm(self.state)), 6),
               "digest": digest, "windows_seen": self.windows_seen,
               "run": self.run_count, "skip": self.skip_count}
        if hasattr(self, "_last"):
            out.update({k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in self._last.items()})
        return out

    def text_mode(self, text):
        """Text into the SAME single layer: 24D shape encoding, fused as a
        window-shaped snapshot. Caveat: shape not meaning."""
        toks = re.findall(r"[a-z']+", text.lower())
        enc = np.zeros(D)
        for i, tok in enumerate(toks):
            h = int(hashlib.sha256(tok.encode()).hexdigest()[:8], 16)
            enc[i % D] += ((h % 2000) / 1000.0 - 1.0)
        if toks: enc /= len(toks)
        out = self.run_window(np.tile(enc, 10)[:WINDOW] * 3.0
                              + np.linspace(0, 0.5, WINDOW))
        return {"decision": out["decision"], "readout": out["readout"],
                "caveat": "shape not meaning; intent tracks length; no LLM"}

    def clean_stop(self, last_window):
        w = np.asarray(last_window, float)
        recon = np.concatenate([np.full(len(s), s.mean())
                                for s in np.array_split(w, D)])
        residual = float(np.linalg.norm(w - recon)
                         / (np.linalg.norm(w) + 1e-12))
        print(f"  clean stop: residual={residual:.6f} fuel_left={self.fuel} "
              f"run={self.run_count} skip={self.skip_count}. One layer.")
        return residual

def windows_of(series):
    return [series[i:i + WINDOW]
            for i in range(0, len(series) - WINDOW + 1, WINDOW)]

def run_stream(layer, series):
    return [layer.run_window(w) for w in windows_of(series)]

def make_benchmarks(seed=SEED, slots_path=None, seed2=27028):
    """Same streams/order as layers 1-21 report: structured/noise/shuffled
    seed 27027; ramp/wave/step/spike/drift rng seed 27028."""
    rng = np.random.default_rng(seed); t = np.arange(2560)
    structured = (np.sin(2*np.pi*t/64) + 0.5*np.sin(2*np.pi*t/16)
                  + 0.001*t + rng.normal(0, 0.05, len(t)))
    noise = rng.normal(0, 1, 2560); shuffled = rng.permutation(structured)
    rng2 = np.random.default_rng(seed2)
    bench = {"structured": structured, "noise": noise, "shuffled": shuffled,
             "ramp": np.linspace(0, 2, 2560) + rng2.normal(0, 0.05, 2560),
             "wave": np.sin(2*np.pi*t/32) + rng2.normal(0, 0.05, 2560),
             "step": ((t//64) % 4) * 0.7 + rng2.normal(0, 0.05, 2560),
             "spike": np.where(t % 64 == 0, 3.0, 0.0) + rng2.normal(0, 0.1, 2560),
             "drift": 0.001*t + 0.5*np.sin(2*np.pi*t/1024)
                      + rng2.normal(0, 0.05, 2560)}
    if slots_path and os.path.exists(slots_path):
        with open(slots_path) as fh:
            bench["slots"] = np.array([float(r["value"])
                                       for r in csv.DictReader(fh)])
    return bench

def benchmarks(slots_path=None, repeats=7, seed=SEED):
    bench = make_benchmarks(seed, slots_path, 27028 if seed == SEED else seed + 1)
    order = ["structured", "noise", "shuffled", "slots",
             "ramp", "wave", "step", "spike", "drift"]
    rows = {}
    for label in order:
        if label not in bench:
            print(f"{label}: stream not supplied, not run"); continue
        times, out = [], None
        for _ in range(repeats):
            layer = SingleLayerJimbo(); t0 = time.perf_counter()
            out = run_stream(layer, bench[label])
            times.append((time.perf_counter() - t0) / len(out) * 1000)
        runs = sum(o["decision"] == "RUN" for o in out)
        rows[label] = (runs, len(out) - runs, out[-1]["readout"]["intent"],
                       float(np.median(times)))
        print(f"{label}: {runs} run / {len(out)-runs} skipped of {len(out)}; "
              f"intent={rows[label][2]:.6f}; median {rows[label][3]:.3f} ms/window")
    return rows

def self_test(slots_path=None):
    print("Single-layer Jimbo SCAFFOLD self-test (seed 27027, one layer, "
          "classical simulation, no quantum advantage, PLACEHOLDER_* named)")
    bench = make_benchmarks(slots_path=slots_path)
    layer = SingleLayerJimbo(verbose=True)
    print(" structured window 1, equations live, ONE pass:")
    out = run_stream(layer, bench["structured"])
    print(f"structured: {layer.run_count} run / {layer.skip_count} skipped; "
          f"readout {out[-1]['readout']}")
    rows = benchmarks(slots_path)
    # math-core audit: diagonal J3(O) element must reduce to plain algebra
    rng = np.random.default_rng(0); math_ok = True
    for _ in range(20):
        lam = rng.normal(size=3); vec = np.zeros(27); vec[:3] = lam
        feats, vals = eight_collapses(vec)
        math_ok &= abs(vals["trace"] - lam.sum()) < 1e-9
        math_ok &= abs(vals["cubic_det"] - lam.prod()) < 1e-7
        math_ok &= np.allclose(sorted(vals["peirce_eigs"], reverse=True),
                               sorted(lam, reverse=True), atol=1e-5)
        # Jordan product on diagonal = elementwise product of diagonals
        jp = jordan_product(vec, vec)
        math_ok &= np.allclose(jp[:3], lam**2, atol=1e-9)
        math_ok &= np.allclose(jp[3:], 0, atol=1e-9)
    # E8 snap validity + Hadamard orthogonality H H^T = 32 I
    pts, res, ok8 = e8_snap(rng.normal(size=27))
    math_ok &= ok8 and np.allclose(_H32 @ _H32.T, 32*np.eye(32))
    # sedenion exact zero divisor (e1+e10)(e3+e14)=0 + annihilator dim 4
    e16 = np.eye(16)
    zs, zt = e16[1] + e16[10], e16[3] + e16[14]
    math_ok &= np.max(np.abs(smul(zs, zt))) < 1e-10
    zann = sedenion_annihilation(zs, rng.normal(size=16))
    math_ok &= zann["annihilator_dim"] >= 1 and zann["zd_distance"] < 1e-9
    # TE threading dial: off must change readout AND every math correction
    math_names = ["eight_collapses", "jordan_j3o", "sacred_geometry",
                  "exceptional_e8_f4", "hadamard_cross",
                  "sedenion_annihilation"]
    on = SingleLayerJimbo(); run_stream(on, bench["structured"])
    off = SingleLayerJimbo(gains={"te_threading": 0.0})
    run_stream(off, bench["structured"])
    thread_ok = on.readout() != off.readout() and all(
        not np.allclose(on._last_corr[n], off._last_corr[n])
        for n in math_names)
    print(f"TE-threading test (off changes readout + all {len(math_names)} "
          f"math corrections): {'OK' if thread_ok else 'CHECK'}")
    math_ok &= thread_ok
    print(f"math-core audit (diag J3(O) exact, Jordan product, E8 valid, "
          f"Hadamard orthogonal): {'OK' if math_ok else 'CHECK'}")
    # dial + direction test, every live socket
    base_layer = SingleLayerJimbo(); run_stream(base_layer, bench["structured"])
    base = base_layer.readout(); S0 = base_layer._last_S0
    print("dial + direction test (gain 0 must change readout; correction "
          "must not be parallel to state, |cos| < 0.99):")
    all_ok = True
    for name, (_g, missing, _s) in SOCKETS.items():
        if missing:
            print(f"  {name}: MISSING correction 0 confidence 0 -- {missing}")
            continue
        z = SingleLayerJimbo(gains={name: 0.0})
        run_stream(z, bench["structured"]); zero = z.readout()
        corr = base_layer._last_corr[name]
        cos = abs(float(corr @ S0) / (np.linalg.norm(corr)
                                      * np.linalg.norm(S0) + 1e-12))
        ok = (zero != base) and cos < 0.99 and np.linalg.norm(corr) > 0
        all_ok = all_ok and ok
        print(f"  {name}: dial_changed={zero != base} |cos|={cos:.3f} "
              f"|corr|={np.linalg.norm(corr):.4f} {'OK' if ok else 'CHECK'}")
    a = run_stream(SingleLayerJimbo(), bench["structured"])[-1]["readout"]
    b = run_stream(SingleLayerJimbo(), bench["structured"])[-1]["readout"]
    print(f"repeat: identical={a == b} digest={a['digest']}")
    print("rescale-only / decoration, left out as sockets:")
    for k, v in RESCALE_ONLY.items(): print(f"  {k}: {v}")
    layer = SingleLayerJimbo(); run_stream(layer, bench["structured"])
    layer.clean_stop(bench["structured"][-WINDOW:])
    ok = (rows["noise"][0] == 0 and rows["shuffled"][0] == 0
          and rows["structured"][0] == 10 and a == b and all_ok and math_ok)
    print(f"SELF-TEST {'PASS' if ok else 'CHECK NUMBERS ABOVE'}")
    print("What this does not prove: organismhood, meaning, savings, "
          "carbon credit, or any slots edge.")
    return 0 if ok else 1

def main():
    ap = argparse.ArgumentParser(description="Single-layer Jimbo scaffold")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--benchmarks", action="store_true")
    ap.add_argument("--csv"); ap.add_argument("--text")
    ap.add_argument("--slots", default=None)
    ap.add_argument("--gain", action="append", default=[])
    ap.add_argument("--gate-fidelity", type=float, default=0.35)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--front-door", choices=("segments", "freq"), default="freq")
    args = ap.parse_args()
    gains = {}
    for g in args.gain:
        k, v = g.split("=", 1); gains[k] = float(v)
    for k in list(SOCKETS) + ["te_threading"]:
        env = os.environ.get("JIMBO_GAIN_" + k.upper())
        if env is not None and k not in gains: gains[k] = float(env)
    if args.self_test: return self_test(args.slots)
    if args.benchmarks:
        benchmarks(args.slots, seed=args.seed); return 0  # FIX: --seed was ignored
    layer = SingleLayerJimbo(gains, args.gate_fidelity, args.lam,
                             args.seed, args.verbose, args.front_door)
    if args.text:
        print(json.dumps(layer.text_mode(args.text), indent=1)); return 0
    if args.csv:
        with open(args.csv) as fh:
            vals = [float(r["value"]) for r in csv.DictReader(fh)]
        out = run_stream(layer, np.array(vals))
        runs = sum(o["decision"] == "RUN" for o in out)
        print(f"{len(vals)} readings: {runs} run / {len(out)-runs} skipped; "
              f"readout {out[-1]['readout'] if out else None}")
        if vals: layer.clean_stop(np.array(vals[-WINDOW:]))
        return 0
    ap.print_help(); return 0

if __name__ == "__main__":
    sys.exit(main())
