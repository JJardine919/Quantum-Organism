#!/usr/bin/env python3
"""Single perception layer SCAFFOLD -- all sockets fused in ONE pass.

Honest label: scaffold, not a verified organism. Every equation is shown
in-file with intermediates printed in --verbose / --self-test. Placeholder
coefficients are named PLACEHOLDER_*. Missing/restricted sockets return
correction 0, confidence 0 and say so in plain print. Quantum-form math
(statevector, Ry rotations, CZ-style phase, Lindblad-style damping, Pauli
symplectic structure) is simulated classically with numpy/math only.
No LLM, no quantum advantage claimed, no carbon credit claimed.
Deterministic seed 27027 (dial: --seed). All randomness is seeded.

ONE PASS, timing equations (per 256-reading window):
  t0 snapshot:  v27 = tanh(f);  S0 = clip(v27 + lam*(S_prev - v27), -1, 1)
  Every socket correction C_k and confidence conf_k is computed from the
  SAME snapshot (S0, f, window) -- Jacobi simultaneous update, no socket
  reads another socket's output (disjoint-slice pattern). Synaptic fusion
  (60/40 vote AND substrate correction) and photosynthesis (ramp from this
  window's own energy) are both evaluated at t0 and included in the same
  sum, before readout:
  S1 = clip(S0 + sum_k gain_k * conf_k * C_k, -1, 1)  (single fused sum)
  readout = f(S1)                                 (after the one pass)
  S_prev <- S1 for the next window (lam carry).

Run:  python3 single_layer.py --self-test
      python3 single_layer.py --csv your_stream.csv   (timestamp,value)
      python3 single_layer.py --text "hello, what pattern is this?"
Dials (all free, nothing frozen): --gain synaptic_fusion=0  (repeatable)
      or env SINGLE_GAIN_SYNAPTIC_FUSION=0; --gate-fidelity, --lam,
      --coverage, --seed.
"""
import argparse, csv, hashlib, json, math, os, re, sys, time
import numpy as np

SEED = 27027
D = 27            # state dimension (27 readings per frame)
Q = 32            # statevector dimension (5-qubit Hilbert space, simulated)
WINDOW = 256      # scheduler window: gate decides run/skip per 256 readings
PLACEHOLDER_SOCKET_COEFF = 0.11    # per-socket correction scale
PLACEHOLDER_CONF_SCALE = 1.7       # confidence sigmoid scale
PLACEHOLDER_LINDBLAD_GAMMA = 0.03  # damping rate, one step per window
PLACEHOLDER_ENTANGLE_PHASE = 0.05  # CZ-style phase, one step per window
PLACEHOLDER_MOSAIC_STEPS = 30      # leaky-feedback steps inside the pass
PLACEHOLDER_MOSAIC_RATE = 0.01     # leaky rate (source fused_loop rate)
PLACEHOLDER_TE_ACTIVATION_SCALE = 4.0  # sigmoid scale, TE unit activation
PLACEHOLDER_ABSTAIN_THRESHOLD = 0.50   # softmax confidence gate threshold
PLACEHOLDER_INTENT_SCALE = 3.0     # readout intent sigmoid scale
PLACEHOLDER_CHAOS_SCALE = 5.0      # chaos normalisation (source _CHAOS_SCALE)

# name -> (default gain, missing_reason or None). All in the ONE layer.
SOCKETS = {
 "frame": (1.0, None),
 "octonion_shadow": (1.0, None),
 "j3o_collapse": (1.0, None),
 "te_chain": (1.0, None),
 "genomic_mosaic": (1.0, None),
 "synaptic_fusion": (1.0, None),
 "photosynthesis": (1.0, None),
 "pauli_pg52": (0.8, None),
 "carbon_fold": (0.7, None),
 "abstain_gate": (0.8, None),
 "communication": (0.6, None),
 "quantum_form": (1.0, None),
 "clean_stop": (1.0, None),
 # missing sockets: correction 0, confidence 0, printed plainly
 "doi_gates": (1.0, "22 restricted Zenodo records are metadata-only; code not held"),
 "voodoo_voice_restricted": (1.0, "record 24453911 restricted; Voodoo voice code not held"),
 "restricted_bigj_teqa_code": (1.0, "Big J / TEQA restricted records, metadata-only"),
 "photosynthesis_science": (1.0, "record 25416266 restricted; real photosynthesis science not held, ramp below is placeholder only"),
 "second_bridge": (1.0, "second bridge code not held"),
 "bigj_engine_dbx": (1.0, "Big J engine (Databricks) code not held in this file"),
 "switches_marks_loops_below_te": (1.0, "switches/marks/loops below transposable elements were never in the earlier calculation; contribution = 0"),
 "qiskit_aer_hold": (1.0, "qiskit_aer not used; quantum-form math simulated classically here"),
 "dwave_hold": (1.0, "D-Wave/QUBO not used; hold socket only"),
}

def sigmoid(z): return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

# ---------------------------------------------------------------- frame --
def features(window):
    """27-frame robust normalisation. Equation:
    f_i = (mean(segment_i) - median(window)) / (1.4826*MAD + eps),
    window split into 27 segments."""
    w = np.asarray(window, dtype=float)
    med = np.median(w); mad = np.median(np.abs(w - med)) + 1e-9
    return np.array([(s.mean() - med) / (1.4826 * mad)
                     for s in np.array_split(w, D)])

def gate_score(window):
    """Scheduler gate score in [0,1]. Equations:
    r1 = lag-1 autocorrelation; peak = max FFT power / total FFT power
    score = 0.6*|r1| + 0.4*min(1, 8*peak).  RUN iff score >= fidelity dial."""
    w = np.asarray(window, dtype=float); w = w - w.mean()
    denom = float(w @ w) + 1e-12
    r1 = float(w[:-1] @ w[1:]) / denom
    power = np.abs(np.fft.rfft(w)) ** 2; power[0] = 0.0
    peak = float(power.max() / (power.sum() + 1e-12))
    return 0.6 * abs(r1) + 0.4 * min(1.0, 8.0 * peak), r1, peak

# ------------------------------------------------------------- octonions --
# Cayley table: entry (i,j) = (sign, k) for e_i * e_j. Fano triples
# (1,2,4),(2,3,5),(3,4,6),(4,5,7),(5,6,1),(6,7,2),(7,1,3).
_CAY = [
 [(1,0),(1,1),(1,2),(1,3),(1,4),(1,5),(1,6),(1,7)],
 [(1,1),(-1,0),(1,4),(1,7),(-1,2),(1,6),(-1,5),(-1,3)],
 [(1,2),(-1,4),(-1,0),(1,5),(1,1),(-1,3),(1,7),(-1,6)],
 [(1,3),(-1,7),(-1,5),(-1,0),(1,6),(1,2),(-1,4),(1,1)],
 [(1,4),(1,2),(-1,1),(-1,6),(-1,0),(1,7),(1,3),(-1,5)],
 [(1,5),(-1,6),(1,3),(-1,2),(-1,7),(-1,0),(1,1),(1,4)],
 [(1,6),(1,5),(-1,7),(1,4),(-1,3),(-1,1),(-1,0),(1,2)],
 [(1,7),(1,3),(1,6),(-1,1),(1,5),(-1,4),(-1,2),(-1,0)],
]
T = np.zeros((8, 8, 8))            # T[k,i,j] = sign if e_i*e_j = sign*e_k
for _i in range(8):
    for _j in range(8):
        _s, _k = _CAY[_i][_j]; T[_k, _i, _j] = _s

def omul(a, b):
    """Octonion product: result[k] = sum_{i,j} T[k,i,j] * a[i] * b[j]."""
    return np.einsum("kij,i,j->k", T, np.asarray(a, float), np.asarray(b, float))

def oconj(a):
    c = -np.asarray(a, dtype=float).copy(); c[0] *= -1; return c

def onorm2(a): return float(np.dot(a, a))

def entropy_transponders(state_vec):
    """9 foundational + 17 adaptive + 6 evolutionary entropy gating.
    p = softmax(state); H_i = -p_i*log2(p_i); gate_i = 1 if H_i <= median(H)
    else exp(-(H_i-median(H))); gated = state*gate; then Givens rotation of
    adjacent pairs by phase = (sum H)*pi/n."""
    state = np.asarray(state_vec, dtype=np.float64).ravel(); n = len(state)
    shifted = state - np.max(state)
    probs = np.exp(shifted) / np.sum(np.exp(shifted))
    probs = np.clip(probs, 1e-12, None)
    ent = -probs * np.log2(probs); global_ent = float(np.sum(ent))
    median_ent = np.median(ent)
    gate = np.where(ent <= median_ent, 1.0, np.exp(-(ent - median_ent)))
    gated = state * gate
    if n >= 2:
        phase = global_ent * np.pi / n
        cos_p, sin_p = np.cos(phase), np.sin(phase)
        evolved = gated.copy()
        for k in range(0, n - 1, 2):
            a, b = evolved[k], evolved[k + 1]
            evolved[k] = cos_p * a - sin_p * b
            evolved[k + 1] = sin_p * a + cos_p * b
        return evolved, global_ent
    return gated, global_ent

def octonion_shadow(state24):
    """Octonion shadow + entropy transponders -> chaos/intent/control.
    gated = entropy_transponders(state24); A=gated[:8], B=gated[8:16] scaled
    by ctx_scale = 1 + 0.1*||gated[16:24]||; J=(AB+BA)/2 (intent),
    C=(AB-BA)/2 (control), associator = J*C (chaos).
    chaos=||associator||, intent=mean|J.vec|, control=C.vec[:3]."""
    gated, global_ent = entropy_transponders(state24)
    A = gated[:8]; ctx = gated[16:24]
    ctx_scale = 1.0 + np.linalg.norm(ctx) * 0.1
    B = gated[8:16] * ctx_scale
    AB, BA = omul(A, B), omul(B, A)
    J = (AB + BA) / 2; C = (AB - BA) / 2; assoc = omul(J, C)
    return {"jordan": J, "commutator": C, "associator": assoc,
            "chaos": float(np.linalg.norm(assoc)),
            "normalized_chaos": min(float(np.linalg.norm(assoc)) /
                                    PLACEHOLDER_CHAOS_SCALE, 10.0),
            "intent": float(np.mean(np.abs(J[1:]))),
            "control": C[1:4].copy(),
            "control_norm": float(np.linalg.norm(C[1:4])),
            "entropy": global_ent, "ctx_scale": float(ctx_scale)}

# ------------------------------------------------------------------ J3(O) --
def j3o_unpack(v):
    """27 reals -> (x1,x2,x3, a,b,c): first 3 diagonal, then 8+8+8."""
    v = np.asarray(v, dtype=float)
    return v[0], v[1], v[2], v[3:11], v[11:19], v[19:27]

def j3o_collapse_all(vec27):
    """Eight J3(O) collapse maps off the SAME packed element, one pass:
    trace tr=x1+x2+x3; norm <X,X>=sum x_i^2+2*(|a|^2+|b|^2+|c|^2);
    cubic det_J = x1x2x3 - x1|c|^2 - x2|b|^2 - x3|a|^2 + 2*Re(a(bc));
    peirce: roots of t^3 - tr*t^2 + S*t - det_J, S=x1x2+x2x3+x3x1-|a|^2-|b|^2-|c|^2;
    simplicial: edges present iff octonion norm > mean norm, Euler V-E+F;
    svd: rank-1 SVD of energy matrix G (diag x, off-diag norms), residual;
    wavefunction: Born probs amp_k^2/sum amp^2 on diagonal, argmax readout;
    gravitational: virial 2K+U, K=norm, U=-|cubic|, collapsing iff 2K+U<0."""
    x1, x2, x3, a, b, c = j3o_unpack(vec27)
    tr = float(x1 + x2 + x3)
    norm = float(x1**2 + x2**2 + x3**2 + 2 * (onorm2(a) + onorm2(b) + onorm2(c)))
    S = float(x1*x2 + x2*x3 + x3*x1 - onorm2(a) - onorm2(b) - onorm2(c))
    triple = float(omul(a, omul(b, c))[0])
    cubic = float(x1*x2*x3 - x1*onorm2(c) - x2*onorm2(b) - x3*onorm2(a) + 2*triple)
    roots = np.roots([1.0, -tr, S, -cubic])
    eigs = np.sort(roots.real)[::-1]
    imag_res = float(np.max(np.abs(roots.imag)))
    na, nb, nc = (math.sqrt(onorm2(a)), math.sqrt(onorm2(b)), math.sqrt(onorm2(c)))
    norms = {"12": nc, "13": nb, "23": na}
    mean_norm = float(np.mean(list(norms.values())))
    had_tri = all(v > mean_norm for v in norms.values())
    n_edges = sum(1 for v in norms.values() if v > mean_norm)
    dropped = None
    if had_tri:
        dropped = min(norms, key=lambda e: norms[e]); n_edges -= 1
    euler = 3 - n_edges + (1 if (had_tri and n_edges == 3) else 0)
    G = np.array([[x1, nc, nb], [nc, x2, na], [nb, na, x3]])
    U, Sv, Vt = np.linalg.svd(G); Sr = Sv.copy(); Sr[1:] = 0.0
    svd_resid = float(np.linalg.norm(G - (U * Sr) @ Vt, ord="fro"))
    amps = np.array([x1, x2, x3]); probs = amps ** 2; tot = probs.sum()
    probs = probs / tot if tot > 0 else np.full(3, 1.0 / 3)
    virial = 2.0 * norm - abs(cubic)
    return {"trace": tr, "norm": norm, "cubic": cubic, "S": S,
            "peirce": eigs, "peirce_imag_residual": imag_res,
            "simplicial": {"had_2simplex": bool(had_tri), "dropped_edge": dropped,
                           "euler_characteristic": int(euler)},
            "svd_kept": Sv[:1].tolist(), "svd_residual": svd_resid,
            "wavefunction_probs": probs, "wavefunction_index": int(np.argmax(probs)),
            "virial": float(virial), "collapsing": bool(virial < 0)}

# --------------------------------------------------------------- TE chain --
# 33 TE families, Fano triples, enhance/disrupt/invert (source table).
TE_CHAIN = [
 (0,"LTR_Chromatin","enhance",(1,2,4)),(1,"DIRS1","enhance",(1,2,4)),
 (2,"SINE_B1","invert",(1,2,4)),(3,"Ty3_gypsy","enhance",(1,2,4)),
 (4,"L1_Ancestral","disrupt",(1,2,4)),(5,"Alu","enhance",(2,3,5)),
 (6,"DNA_hAT","invert",(2,3,5)),(7,"Penelope","enhance",(2,3,5)),
 (8,"RTE","enhance",(2,3,5)),(9,"SINE","disrupt",(2,3,5)),
 (10,"Mariner","invert",(3,4,6)),(11,"TcMar","enhance",(3,4,6)),
 (12,"Helitron","disrupt",(3,4,6)),(13,"MuDR","enhance",(3,4,6)),
 (14,"Polinton","enhance",(3,4,6)),(15,"Copia","enhance",(4,5,7)),
 (16,"DIRS2","invert",(4,5,7)),(17,"BEL","disrupt",(4,5,7)),
 (18,"Ngaro","enhance",(4,5,7)),(19,"LINE2","disrupt",(4,5,7)),
 (20,"RTE2","enhance",(5,6,1)),(21,"SINE2","enhance",(5,6,1)),
 (22,"ERV1","invert",(5,6,1)),(23,"ERVL","disrupt",(5,6,1)),
 (24,"ERVK","enhance",(5,6,1)),(25,"L1_Neuronal","enhance",(6,7,2)),
 (26,"L1_Somatic","enhance",(6,7,2)),(27,"HERV_Synapse","invert",(6,7,2)),
 (28,"SVA_Regulatory","enhance",(6,7,2)),(29,"Alu_Exonization","disrupt",(6,7,2)),
 (30,"TRIM28_Silencer","disrupt",(7,1,3)),(31,"piwiRNA_Neural","enhance",(7,1,3)),
 (32,"Arc_Capsid","invert",(7,1,3)),
]
def _mod_factor(mod_type, activation):
    """enhance: x1.15; disrupt: x0.85; invert: -x0.9."""
    if mod_type == "enhance": return activation * 1.15
    if mod_type == "disrupt": return activation * 0.85
    if mod_type == "invert": return -activation * 0.9
    return activation

def te_transponder_chain(field96):
    """33-TE Fano chain on a 96D field: TE i touches dims (3i)%96 + {0,1,2}
    with weights (1.0,0.7,0.4): field[d] = mod(field[d])*w + field[d]*(1-w);
    then renormalise field to amplitude 4.0."""
    field = list(np.asarray(field96, float))
    for te_idx, _name, mod_type, _triple in TE_CHAIN:
        base = (te_idx * 3) % 96
        for offset, weight in [(0, 1.0), (1, 0.7), (2, 0.4)]:
            d = base + offset
            field[d] = _mod_factor(mod_type, field[d]) * weight + field[d] * (1 - weight)
    norm = math.sqrt(sum(x * x for x in field))
    if norm > 0: field = [x * 4.0 / norm for x in field]
    return np.array(field)

# ------------------------------------------------- genomic shock / mosaic --
def genomic_shock(stress, te_class):
    """Inverted-U thresholds, stress = J3(O) norm / 51:
    <0.30 normal theta=1; <0.50 lowered theta=0.8; <0.70 genomic shock
    theta=0.8 (class I theta=0.5); else TRIM28 suppression theta=3."""
    if stress < 0.30: return "normal", np.ones(len(te_class))
    if stress < 0.50: return "lowered", np.full(len(te_class), 0.8)
    if stress < 0.70:
        theta = np.full(len(te_class), 0.8); theta[te_class == "I"] = 0.5
        return "genomic shock", theta
    return "TRIM28 suppression", np.full(len(te_class), 3.0)

# TE class labels for the shock tiers (I = the families the source marks I;
# here derived deterministically from mod type: enhance->I is a PLACEHOLDER
# labelling, stated plainly -- the restricted class table is not held).
TE_CLASS = np.array(["I" if m == "enhance" else "II" for _i, _n, m, _t in TE_CHAIN])

def genomic_mosaic(S0, v27, steps=PLACEHOLDER_MOSAIC_STEPS):
    """Fused genomic-shock mosaic, leaky feedback, inside the one pass.
    Each step: stress=norm_J3O(X)/51 -> theta (genomic_shock); drive for
    neuron r, TE i: X[(7r+i) mod 27]*0.5, mod factor applied; activation
    out = 2*sigmoid(PLACEHOLDER_TE_ACTIVATION_SCALE*(drive-theta*sign)) - 1
    (placeholder unit update; exact te_synapse code is restricted);
    o[j] = mean over neurons/TEs reading slot j of out;
    X = clip(X + rate*((v27-X) + 0.2*o), -1, 1), rate=0.01.
    Returns final X, level counts, mean output per TE (33)."""
    X = S0.copy(); levels = {}; te_out = np.zeros(33)
    slot = np.array([[(7 * r + i) % 27 for i in range(33)] for r in range(7)])
    mods = np.array([1.15 if m == "enhance" else 0.85 if m == "disrupt" else -0.9
                     for _i, _n, m, _t in TE_CHAIN])
    for _step in range(steps):
        stress = j3o_collapse_all(X)["norm"] / 51.0
        level, theta = genomic_shock(stress, TE_CLASS)
        levels[level] = levels.get(level, 0) + 1
        drive = X[slot] * 0.5 * mods[None, :]              # (7 neurons, 33 TE)
        act = 2.0 / (1.0 + np.exp(-PLACEHOLDER_TE_ACTIVATION_SCALE *
                                  (drive - theta[None, :] * np.sign(drive + 1e-12)))) - 1.0
        te_out = act.mean(axis=0)
        o = np.zeros(27); counts = np.zeros(27)
        np.add.at(o, slot.ravel(), act.ravel()); np.add.at(counts, slot.ravel(), 1)
        o = o / np.maximum(counts, 1)
        X = np.clip(X + PLACEHOLDER_MOSAIC_RATE * ((v27 - X) + 0.2 * o), -1, 1)
    return X, levels, te_out

# ------------------------------------------------------------- PG(5,2) -----
def _bits6(p): return tuple((p >> i) & 1 for i in range(6))
def _sympl6(u, v):
    """Symplectic form: sum_q x_q*z'_q + z_q*x'_q (mod 2) = Pauli phase."""
    return sum(u[2*q] * v[2*q+1] + u[2*q+1] * v[2*q] for q in range(3)) & 1

def pauli_pg52():
    """PG(5,2)/W(5,2): 63 nonzero 3-qubit Pauli points mod center.
    Lines {a,b,a^b}=651, isotropic lines=315, Lagrangians=135,
    commuting pairs=945, anticommuting=1008, total C(63,2)=1953.
    Sector matrix = symplectic form on axes X1,Z1,X2,Z2,X3,Z3."""
    import itertools
    points = list(range(1, 64))
    lines = {frozenset((a, b, a ^ b)) for a, b in itertools.combinations(points, 2) if a ^ b}
    iso = [sorted(l) for l in lines
           if all(_sympl6(_bits6(a), _bits6(b)) == 0
                  for a, b in itertools.combinations(sorted(l), 2))]
    comm = sum(1 for a, b in itertools.combinations(points, 2)
               if _sympl6(_bits6(a), _bits6(b)) == 0)
    anti = 1953 - comm
    axes = [1, 2, 4, 8, 16, 32]
    sector = np.array([[_sympl6(_bits6(a), _bits6(b)) for b in axes] for a in axes])
    return {"points": 63, "lines": len(lines), "isotropic_lines": len(iso),
            "commuting_pairs": comm, "anticommuting_pairs": anti,
            "anticommuting_fraction": anti / 1953.0, "sector_matrix": sector}
PAULI = pauli_pg52()   # computed once, deterministic, no randomness

# ---------------------------------------------------------- communication --
_POS = frozenset("good great excellent wonderful amazing awesome fantastic perfect love happy beautiful brilliant helpful thank thanks appreciate nice best yes agree correct right exactly sure absolutely definitely works solved fixed success impressive".split())
_NEG = frozenset("bad terrible awful horrible wrong fail failed error bug broken hate ugly stupid useless problem issue crash stuck confused frustrated annoying worse unfortunately sadly impossible".split())
_UNC = frozenset("maybe perhaps might could possibly probably uncertain unsure unclear wonder guess think seems appears likely unlikely suppose assume".split())
_IMP = frozenset("do make create build fix change update add remove delete show tell explain help run stop start open close write read check verify test deploy install configure set get find search implement refactor".split())
_NEGATION = frozenset(["no","not","never","neither","nor","nobody","nothing","nowhere","none","don't","doesn't","didn't","won't","wouldn't","couldn't","shouldn't","isn't","aren't","wasn't","weren't","can't","hasn't","haven't","hadn't"])
_ABSTRACT = frozenset("concept idea theory principle philosophy meaning purpose reason logic truth reality consciousness intelligence knowledge understanding perspective approach strategy pattern structure system framework architecture design model abstract general fundamental essential inherent".split())
_TECH = frozenset("voodoo collapse qwen openclaw etare lattice aoi octonion jordan fano quantum entropy carbon gpu code python model system data".split())
_QUESTION_WORDS = frozenset("what why how when where who which is are do does can could would should".split())

def _clamp(v, lo=-3.0, hi=3.0): return max(lo, min(hi, float(v)))
def _tokenize(text): return re.findall(r"[a-z']+", text.lower())

def encode_text_features(text, prev_text=None):
    """16 semantic features (dims 0-7 content, 8-15 structural), each
    clamped to [-3,3]. Equations per dim are the source formulas:
    [0] vocab richness (unique/total-0.5)*4; [1] (avg sent len-15)/10;
    [2] question density*3; [3] (negation/sent-0.5)*3;
    [4] tech density*10-1; [5] uncertainty/sent*3;
    [6] (imperative/sent-0.3)*4; [7] valence (pos-neg)/(pos+neg)*3;
    [8] (n_words-30)/30; [9] topic overlap (jaccard-0.2)*5;
    [12] code ratio; [13] list density; [14] abstraction density.
    Dims 10,11,15 filled by encode_text_24 with conversation context."""
    words = _tokenize(text)
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    n_words = max(len(words), 1); n_sent = max(len(sentences), 1)
    f = np.zeros(16)
    f[0] = _clamp((len(set(words)) / n_words - 0.5) * 4)
    f[1] = _clamp((n_words / n_sent - 15) / 10)
    f[2] = _clamp((text.count("?") / n_sent) * 3)
    f[3] = _clamp((sum(w in _NEGATION for w in words) / n_sent - 0.5) * 3)
    tech = (len(re.findall(r"```", text)) / 2 * 5
            + len(re.findall(r"\b\d+\.?\d*\b", text))
            + len(re.findall(r"[=<>+\-*/&|^~{}()\[\]]", text)) * 0.5) / n_words
    f[4] = _clamp(tech * 10 - 1)
    f[5] = _clamp((sum(w in _UNC for w in words) / n_sent) * 3)
    f[6] = _clamp((sum(w in _IMP for w in words) / n_sent - 0.3) * 4)
    pos = sum(w in _POS for w in words); neg = sum(w in _NEG for w in words)
    if pos + neg > 0: f[7] = _clamp(((pos - neg) / (pos + neg)) * 3)
    f[8] = _clamp((n_words - 30) / 30)
    if prev_text:
        pw, cw = set(_tokenize(prev_text)), set(words)
        if pw and cw: f[9] = _clamp((len(pw & cw) / max(len(pw | cw), 1) - 0.2) * 5)
    code_chars = sum(len(m) for m in re.findall(r"```[\s\S]*?```", text))
    f[12] = _clamp((code_chars / max(len(text), 1) - 0.1) * 10)
    bullets = len(re.findall(r"^\s*[-*]\s", text, re.M))
    numbered = len(re.findall(r"^\s*\d+[.)]\s", text, re.M))
    f[13] = _clamp((bullets + numbered) / n_sent * 2)
    f[14] = _clamp((sum(w in _ABSTRACT for w in words) / n_words - 0.02) * 50)
    return f

def encode_text_24(text, prev_text=None, seed=SEED):
    """16 features + 8 temporal/meta = 24D, normalised to norm 4.0.
    Temporal dims here are zero-context defaults (no conversation history
    held): momentum/volatility/trend/intent-stability/direction = 0-ish
    source formulas evaluated at empty history; phase = 1 message.
    If norm < 0.1, seeded noise (deterministic) is added, per source."""
    feats = encode_text_features(text, prev_text)
    feats[10] = _clamp(math.log1p(1) - 1.5)          # depth, 1 message
    feats[15] = _clamp((1.0 - 0.5) * 4)              # dialogue balance, all user
    temporal = np.zeros(8)
    temporal[0] = _clamp(0.0 - 3.0)                  # momentum, empty history
    temporal[3] = _clamp(0.0 * 3 - 1.0)              # intent stability
    temporal[5] = _clamp((min(1 / 40.0, 1.0) - 0.5) * 4)  # phase
    temporal[7] = _clamp(0.0 / 10.0 - 1.0)           # associator drift
    state = np.concatenate([feats, temporal])
    norm = np.linalg.norm(state)
    if norm < 0.1:
        state = state + np.random.default_rng(seed).standard_normal(24) * 0.3
        norm = np.linalg.norm(state)
    return state * (4.0 / max(norm, 1e-10))

def map_reasoning_mode(normalized_chaos, intent):
    """Reasoning mode bands: chaos<2 DIRECT/OBSERVE, 2-5 INVESTIGATE/EXPLORE,
    5-8 SYNTHESIZE/HEDGE, >8 PAUSE; high intent = intent > 0.7."""
    high = intent > 0.7
    if normalized_chaos > 8.0: return "PAUSE"
    if normalized_chaos > 5.0: return "SYNTHESIZE" if high else "HEDGE"
    if normalized_chaos > 2.0: return "INVESTIGATE" if high else "EXPLORE"
    return "DIRECT" if high else "OBSERVE"

_QTYPES = {
 "semantic": ({"believe","think","feel","opinion","meaning","interpret","value",
   "philosophy","purpose","why is","what does","is it","wisdom","truth",
   "consciousness","soul","spirit","essence"}, False),
 "structural": ({"pattern","signal","noise","structure","shape","form","order",
   "chaos","entropy","symmetry","align","correlate","drift","diverge",
   "converge","distribute","cluster","boundary"}, True),
 "factual": ({"did","does","is","have","has","exist","found","published","when",
   "where","who","which","what is the","what are the","record","evidence",
   "source","reference","citation","doi"}, True),
 "analytical": ({"why","how","what if","cause","effect","reason","mechanism",
   "lead to","result in","because","therefore","imply","infer","deduce",
   "derive","explain","analyze","break down","examine"}, True),
}
def classify_question(text):
    """Question classify gate: score_type = |markers found| / |markers|;
    dominant type wins; confidence < 0.3 -> mixed, confidence 0."""
    low = text.lower(); words = set(re.findall(r"\b\w+\b", low))
    scores = {}
    for qtype, (markers, answerable) in _QTYPES.items():
        # FIX 2026-12-23: whole words / whole phrases only. The old test matched inside words, so "is" hit
        # every "this" and nearly everything came out "factual".
        found = [m for m in markers if (m in words if " " not in m else re.search(r"\b" + re.escape(m) + r"\b", low))]
        scores[qtype] = (len(found) / max(len(markers), 1), found, answerable)
    dominant = max(scores.items(), key=lambda x: x[1][0])
    if dominant[1][0] < 0.3:
        return {"type": "mixed", "confidence": 0.0, "markers_found": [],
                "answerable": True,
                "all_scores": {k: round(v[0], 4) for k, v in scores.items()}}
    return {"type": dominant[0], "confidence": min(dominant[1][0], 1.0),
            "markers_found": dominant[1][1], "answerable": dominant[1][2],
            "all_scores": {k: round(v[0], 4) for k, v in scores.items()}}

def template_voice(text, mode, chaos, intent):
    """Template voice function (synthetic_adaptive_text shape, deterministic:
    first template, no random choice). Domain by keyword sets; opening by
    chaos band. This is shape, not meaning -- see caveat in text mode."""
    words = text.lower().split()
    is_greeting = any(w.strip(".,!?") in {"hey","hi","hello","yo","sup"} for w in words)
    is_question = any(w.strip(".,!?") in _QUESTION_WORDS for w in words[:3]) \
        or text.strip().endswith("?")
    is_technical = any(w.strip(".,!?") in _TECH for w in words)
    if is_greeting:
        opening = "Here." if chaos < 2.0 else "Hey. I see you." if chaos < 5.0 \
            else "Here. Signal's moving."
    elif is_technical:
        opening = "Reading the structure of that."
    elif is_question:
        opening = "I see the question."
    else:
        opening = {"DIRECT": "Reading clearly.", "OBSERVE": "I see it.",
                   "INVESTIGATE": "Digging in.", "EXPLORE": "Multiple angles.",
                   "SYNTHESIZE": "Connections forming.", "HEDGE": "This is layered.",
                   "PAUSE": "Need clarification."}.get(mode, "Processing.")
    return (f"{opening} Mode {mode}, chaos {chaos:.2f}, intent {intent:.3f} "
            f"(template voice, smoke only).")

# ------------------------------------------------------------- the layer ---
class SingleLayer:
    def __init__(self, gains=None, gate_fidelity=0.35, lam=0.5, seed=SEED,
                 coverage=0.85, verbose=False):
        self.seed = seed; self.rng = np.random.default_rng(seed)
        self.gains = {k: v[0] for k, v in SOCKETS.items()}
        for k, v in (gains or {}).items():
            if k not in self.gains: raise SystemExit(f"unknown dial: {k}")
            self.gains[k] = float(v)
        self.gate_fidelity = gate_fidelity; self.lam = lam
        self.coverage = coverage; self.verbose = verbose
        self.state = np.zeros(D)                 # S_prev
        self.psi = np.zeros(Q, dtype=complex); self.psi[0] = 1.0
        self.fold_mu = np.zeros(D); self.fold_var = np.zeros(D); self.fold_n = 0
        self.windows_seen = 0; self.run_count = 0; self.skip_count = 0
        self.answered = 0; self.abstained = 0; self.fuel = 100000
        self.text_state = np.zeros(24); self.prev_response_enc = np.zeros(24)
        self.margin_hist = []            # past |margin| values, for the coverage dial (past windows only)
        self.last_corr = {}; self.last_S0 = np.zeros(D)   # kept for the dial test / inspection
        self._verbose_left = 1 if verbose else 0

    def _conf(self, f):
        return sigmoid(PLACEHOLDER_CONF_SCALE * (float(np.mean(np.abs(f))) - 0.5))

    def quantum_step(self, S0):
        """One quantum-form step, simulated classically:
        psi' = U psi, U = Ry(theta_q) on 5 qubits, theta_q = S0[q]/27, then
        CZ-style phase exp(i*phi) on amplitudes with bits 0,1 set, then
        Lindblad-style damping psi *= exp(-gamma) toward |0>; renormalise.
        Correction basis = Born probabilities p=|psi|^2, first 27, centred."""
        psi = self.psi.copy()
        for q in range(5):
            theta = float(S0[q % D]) / D
            c, s = math.cos(theta / 2), math.sin(theta / 2)
            for i in range(Q):
                if not (i >> q) & 1:
                    j = i | (1 << q); a, b = psi[i], psi[j]
                    psi[i] = c * a - s * b; psi[j] = s * a + c * b
        phi = PLACEHOLDER_ENTANGLE_PHASE
        for i in range(Q):
            if (i & 1) and ((i >> 1) & 1):
                psi[i] *= complex(math.cos(phi), math.sin(phi))
        damp = math.exp(-PLACEHOLDER_LINDBLAD_GAMMA)
        psi = damp * psi; psi[0] += (1 - damp)
        self.psi = psi / (np.linalg.norm(psi) + 1e-12)
        p = np.abs(self.psi) ** 2
        entropy = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
        return p, entropy

    def run_window(self, window):
        t0 = time.perf_counter()
        verbose, self.verbose = self.verbose, (self.verbose and self._verbose_left > 0)
        if verbose: self._verbose_left -= 1
        score, r1, peak = gate_score(window)
        f = features(window)
        run = score >= self.gate_fidelity
        if self.verbose:
            print(f"  gate: score={score:.4f} = 0.6*|r1={r1:.4f}| + "
                  f"0.4*min(1,8*peak={peak:.4f}); fidelity_dial="
                  f"{self.gate_fidelity} -> {'RUN' if run else 'SKIP'} "
                  f"(scheduler: one decision per 256-reading window)")
        if not run:
            self.verbose = verbose
            self.skip_count += 1
            return {"decision": "SKIP", "score": score, "readout": self.readout(),
                    "seconds": time.perf_counter() - t0}
        self.run_count += 1
        # ---- t0 snapshot; every socket reads ONLY this snapshot ----
        v27 = np.tanh(f)
        S0 = np.clip(v27 + self.lam * (self.state - v27), -1, 1)
        conf = self._conf(f)
        corr, confs, inter = {}, {}, {}

        # simultaneous disjoint slices of one 96D vector (pattern only:
        # slices computed independently, none reads another's output)
        field96 = np.tile(v27, 4)[:96]
        slices = {"frame27": v27, "shadow24": S0[:24],
                  "te33": np.array([S0[i % 27] for i in range(33)]),
                  "pauli6": S0[:6], "scalars6": np.array(
                      [score, r1, peak, float(np.mean(f)), float(np.std(f)), self.lam])}
        fused96 = np.concatenate([slices["frame27"], slices["shadow24"],
                                  slices["te33"], slices["pauli6"],
                                  slices["scalars6"]])
        n96 = np.linalg.norm(fused96)
        if n96 > 0: fused96 = fused96 * (8.0 / n96)   # target norm 8.0
        inter["fused96_norm"] = float(np.linalg.norm(fused96))

        # frame
        corr["frame"] = PLACEHOLDER_SOCKET_COEFF * np.tanh(f); confs["frame"] = conf
        # octonion shadow + entropy transponders (chaos/intent/control)
        s24 = S0[:24]; n24 = np.linalg.norm(s24)
        sh = octonion_shadow(s24 * (4.0 / n24) if n24 > 0 else s24)  # norm 4.0
        basis = np.concatenate([sh["associator"], sh["jordan"], sh["commutator"],
                                sh["control"]])[:27]
        corr["octonion_shadow"] = PLACEHOLDER_SOCKET_COEFF * np.tanh(basis)
        confs["octonion_shadow"] = conf; inter["shadow"] = sh
        # J3(O) eight collapse maps on S0
        j3 = j3o_collapse_all(S0)
        jbasis = np.tile(np.concatenate([j3["peirce"],
                                         [j3["trace"], j3["norm"], j3["cubic"],
                                          j3["virial"], j3["svd_residual"],
                                          j3["wavefunction_probs"][0]]]), 3)[:27]
        corr["j3o_collapse"] = PLACEHOLDER_SOCKET_COEFF * np.tanh(jbasis) * np.tanh(S0)
        confs["j3o_collapse"] = conf; inter["j3o"] = j3
        # 33 TE Fano chain
        te_field = te_transponder_chain(field96)
        corr["te_chain"] = PLACEHOLDER_SOCKET_COEFF * np.tanh(te_field[:27] - field96[:27])
        confs["te_chain"] = conf; inter["te_field_norm"] = float(np.linalg.norm(te_field))
        # genomic-shock mosaic, leaky feedback, lam carry is in S0
        X_final, levels, te_out = genomic_mosaic(S0, v27)
        corr["genomic_mosaic"] = X_final - S0
        confs["genomic_mosaic"] = conf
        inter["mosaic_levels"] = levels; inter["te_out"] = te_out
        # synaptic fusion: 60/40 vote AND substrate, same pass, from snapshot.
        # genome signal from TE slice outputs; neural from shadow slice.
        genome_long = float(np.sum(np.maximum(te_out, 0)) / 33.0)
        genome_short = float(np.sum(np.maximum(-te_out, 0)) / 33.0)
        neural_long = float(max(sh["intent"], 0.0))
        neural_short = float(max(-sh["intent"], 0.0) + 0.1 * sh["control_norm"])
        vote_long = 0.6 * genome_long + 0.4 * neural_long
        vote_short = 0.6 * genome_short + 0.4 * neural_short
        vote = 1 if vote_long > vote_short * 1.1 else \
            (-1 if vote_short > vote_long * 1.1 else 0)
        margin = (vote_long - vote_short) / (vote_long + vote_short + 1e-12)
        corr["synaptic_fusion"] = PLACEHOLDER_SOCKET_COEFF * margin * np.tanh(S0)
        confs["synaptic_fusion"] = sigmoid(abs(margin) * 3.0)
        inter["synaptic"] = {"genome_long": genome_long, "genome_short": genome_short,
                             "neural_long": neural_long, "neural_short": neural_short,
                             "vote_long": vote_long, "vote_short": vote_short,
                             "vote": vote, "margin": margin}
        # photosynthesis ramp, same pass, before readout (PLACEHOLDER science;
        # real record 25416266 restricted, socket zero below):
        # ramp = tanh(mean(|w-median(w)|) / (MAD+eps)); correction = ramp*S0
        w = np.asarray(window, float); med = np.median(w)
        ramp = math.tanh(float(np.mean(np.abs(w - med))) /
                         (float(np.median(np.abs(w - med))) + 1e-9))
        corr["photosynthesis"] = PLACEHOLDER_SOCKET_COEFF * ramp * S0
        confs["photosynthesis"] = conf; inter["photosynthesis_ramp"] = ramp
        # PG(5,2) Pauli symplectic substrate
        sector_signs = np.where(PAULI["sector_matrix"].sum(axis=1) > 0, 1.0, -1.0)
        corr["pauli_pg52"] = (PLACEHOLDER_SOCKET_COEFF *
                              PAULI["anticommuting_fraction"] *
                              np.tile(sector_signs, 5)[:27] * np.tanh(S0))
        confs["pauli_pg52"] = conf
        # carbon fold-safe variance scaling: mu/sd fit on PAST run windows
        # only (training fold), applied to this window, updated AFTER use.
        # zz = (f-mu)/sd where sd>1e-12 else 0. No lookahead, no credit claim.
        # FIX 2026-12-23: with fewer than 2 past windows there is no spread to scale by, so zz = f (correction
        # 0). The old code carried a made-up sd of 1 into the variance as if it were a real first sample.
        if self.fold_n < 2:
            zz = f.copy()
        else:
            sd = np.sqrt(self.fold_var); keep = sd > 1e-12
            zz = np.zeros(D); zz[keep] = (f[keep] - self.fold_mu[keep]) / sd[keep]
        corr["carbon_fold"] = PLACEHOLDER_SOCKET_COEFF * np.tanh(zz - f)
        confs["carbon_fold"] = conf; inter["fold_zz_norm"] = float(np.linalg.norm(zz))
        # abstain/confidence gate: softmax over [long, short, abstain] logits;
        # confidence = max prob; ABSTAIN iff confidence < threshold dial.
        logits = np.array([vote_long, vote_short, PLACEHOLDER_ABSTAIN_THRESHOLD])
        e = np.exp(logits - logits.max()); probs = e / e.sum()
        # FIX 2026-12-23: the old rule (abstain iff max softmax prob < 0.50) abstained on EVERY window: three
        # small logits cannot push one probability past 0.5 (it sat near 0.37). And the coverage dial was never
        # read. Now: confidence = sigmoid(3*|margin|); abstain iff the vote is 0, or |margin| is below the
        # (1-coverage) quantile of |margin| over PAST windows only (no lookahead; needs 5 past windows).
        gate_conf = sigmoid(3.0 * abs(margin))
        thr = float(np.quantile(self.margin_hist, 1.0 - self.coverage)) if len(self.margin_hist) >= 5 else 0.0
        abstain = (vote == 0) or (abs(margin) < thr)
        self.margin_hist.append(abs(margin))
        corr["abstain_gate"] = (PLACEHOLDER_SOCKET_COEFF *
                                (gate_conf - PLACEHOLDER_ABSTAIN_THRESHOLD) * np.tanh(S0))
        confs["abstain_gate"] = gate_conf
        inter["abstain"] = {"probs": probs, "confidence": gate_conf,
                            "abstain": bool(abstain)}
        if abstain: self.abstained += 1
        else: self.answered += 1
        # communication socket (numeric mode): state-blend-shaped correction
        corr["communication"] = PLACEHOLDER_SOCKET_COEFF * np.tanh(
            np.concatenate([self.text_state, [0, 0, 0]])[:27])
        confs["communication"] = conf
        # quantum-form step (simulated classically), feeds the same sum
        p, psi_ent = self.quantum_step(S0)
        corr["quantum_form"] = PLACEHOLDER_SOCKET_COEFF * (p[:27] - p[:27].mean()) / (p[:27].max() + 1e-12)
        confs["quantum_form"] = conf; inter["psi_entropy"] = psi_ent
        # clean stop inside the layer: residual-shaped correction
        recon = np.concatenate([np.full(len(s), s.mean())
                                for s in np.array_split(w, D)])
        residual = float(np.linalg.norm(w - recon) / (np.linalg.norm(w) + 1e-12))
        corr["clean_stop"] = -PLACEHOLDER_SOCKET_COEFF * residual * np.tanh(S0)
        confs["clean_stop"] = conf; inter["residual"] = residual
        # missing sockets: correction 0, confidence 0
        for name, (_g, missing) in SOCKETS.items():
            if missing:
                corr[name] = np.zeros(D); confs[name] = 0.0
        # ---- ONE fused sum, then readout ----
        S1 = S0.copy()
        for name in SOCKETS:
            S1 = S1 + self.gains[name] * confs[name] * corr[name]
        S1 = np.clip(S1, -1, 1)  # bounded state, as mosaic X clip
        if self.verbose:
            print(f"  t0 snapshot |S0|={np.linalg.norm(S0):.4f} lam={self.lam} "
                  f"fused96 |v|={inter['fused96_norm']:.4f} (disjoint slices, "
                  f"target norm 8.0)")
            print(f"  shadow: chaos={sh['chaos']:.4f} normalized={sh['normalized_chaos']:.4f} "
                  f"intent={sh['intent']:.4f} control_norm={sh['control_norm']:.4f} "
                  f"entropy={sh['entropy']:.4f} ctx_scale={sh['ctx_scale']:.4f}")
            print(f"  J3(O): trace={j3['trace']:.4f} norm={j3['norm']:.4f} "
                  f"cubic={j3['cubic']:.4f} peirce={np.round(j3['peirce'],4)} "
                  f"imag_resid={j3['peirce_imag_residual']:.2e} "
                  f"euler={j3['simplicial']['euler_characteristic']} "
                  f"svd_resid={j3['svd_residual']:.4f} "
                  f"born={np.round(j3['wavefunction_probs'],4)} virial={j3['virial']:.4f}")
            print(f"  TE chain: |field96|={inter['te_field_norm']:.4f} (renorm 4.0); "
                  f"mosaic levels={levels}")
            s = inter["synaptic"]
            print(f"  synaptic fusion (same pass): vote_long=0.6*{s['genome_long']:.4f}"
                  f"+0.4*{s['neural_long']:.4f}={s['vote_long']:.4f}; "
                  f"vote_short=0.6*{s['genome_short']:.4f}+0.4*{s['neural_short']:.4f}"
                  f"={s['vote_short']:.4f}; 1.1x vote={s['vote']} margin={s['margin']:.4f}")
            print(f"  photosynthesis (same pass, PLACEHOLDER ramp, before readout): "
                  f"ramp=tanh(mean|w-med|/MAD)={ramp:.4f}")
            print(f"  Pauli PG(5,2): points={PAULI['points']} lines={PAULI['lines']} "
                  f"isotropic={PAULI['isotropic_lines']} commuting={PAULI['commuting_pairs']} "
                  f"anticommuting={PAULI['anticommuting_pairs']}/1953="
                  f"{PAULI['anticommuting_fraction']:.4f}")
            print(f"  carbon fold-safe: |zz|={inter['fold_zz_norm']:.4f} "
                  f"(mu/sd from {self.fold_n} past run windows only); "
                  f"skip accounting: skipped={self.skip_count} run={self.run_count} "
                  f"skip_fraction={self.skip_count/max(self.run_count+self.skip_count,1):.4f} "
                  f"(ETARE equation only, no credit claim)")
            print(f"  abstain gate: softmax probs={np.round(probs,4)} (shown only) "
                  f"confidence=sigmoid(3|margin|)={gate_conf:.4f} margin_threshold={thr:.4f} "
                  f"-> {'ABSTAIN' if abstain else 'ANSWER'} coverage_dial={self.coverage}")
            print(f"  quantum-form: psi_entropy={psi_ent:.4f} bits |psi|="
                  f"{np.linalg.norm(self.psi):.6f} (classical simulation)")
            for name in SOCKETS:
                _g, missing = SOCKETS[name]
                if missing:
                    print(f"    socket {name}: correction 0, confidence 0 "
                          f"-- MISSING: {missing}")
                else:
                    print(f"    socket {name}: gain={self.gains[name]} "
                          f"conf={confs[name]:.3f} |corr|={np.linalg.norm(corr[name]):.4f}")
            print(f"  ONE fused sum: S1=S0+sum(gain*conf*corr), |S1|="
                  f"{np.linalg.norm(S1):.4f}; readout after the pass")
        # fold-safe update AFTER use (this window joins the training fold)
        self.fold_n += 1
        delta = f - self.fold_mu
        self.fold_mu = self.fold_mu + delta / self.fold_n
        self.fold_var = self.fold_var * (self.fold_n - 1) / self.fold_n + delta * (f - self.fold_mu) / self.fold_n
        self.last_corr = {k: confs[k] * corr[k] for k in corr}; self.last_S0 = S0
        self.state = S1; self.windows_seen += 1; self.fuel -= 1
        self.verbose = verbose
        self._last = {"chaos": sh["normalized_chaos"], "intent_shadow": sh["intent"],
                      "control_norm": sh["control_norm"], "vote": vote,
                      "margin": margin, "abstain": bool(abstain),
                      "gate_confidence": gate_conf, "ramp": ramp,
                      "residual": residual}
        return {"decision": "RUN", "score": score, "readout": self.readout(),
                "seconds": time.perf_counter() - t0}

    def readout(self):
        intent = sigmoid(float(np.mean(self.state)) * PLACEHOLDER_INTENT_SCALE)
        digest = hashlib.sha256(np.round(self.state, 10).tobytes()).hexdigest()[:16]
        out = {"intent": round(intent, 6),
               "state_norm": round(float(np.linalg.norm(self.state)), 6),
               "digest": digest, "windows_seen": self.windows_seen,
               "run": self.run_count, "skip": self.skip_count}
        if hasattr(self, "_last"): out.update(
            {k: (round(v, 6) if isinstance(v, float) else v)
             for k, v in self._last.items()})
        return out

    def text_mode(self, text):
        """Communication in the same single layer: encode 16+8=24D, state
        blend 0.60*prev + 0.25*user + 0.15*prev_response, shadow collapse,
        reasoning mode bands, question classify gate, template voice.
        Caveat printed: shape not meaning; intent tracks length."""
        user_enc = encode_text_24(text, seed=self.seed)
        blended = 0.60 * self.text_state + 0.25 * user_enc + 0.15 * self.prev_response_enc
        sh = octonion_shadow(blended)
        mode = map_reasoning_mode(sh["normalized_chaos"], sh["intent"])
        qc = classify_question(text)
        voice = template_voice(text, mode, sh["normalized_chaos"], sh["intent"])
        self.prev_response_enc = encode_text_24(voice, seed=self.seed)
        self.text_state = blended
        return {"mode": mode, "chaos": round(sh["normalized_chaos"], 4),
                "intent": round(sh["intent"], 4),
                "control_norm": round(sh["control_norm"], 4),
                "question_type": qc["type"],
                "question_confidence": round(qc["confidence"], 4),
                "answerable": qc["answerable"], "voice": voice,
                "caveat": "shape not meaning; intent tracks length; "
                          "template voice is smoke only, no LLM"}

    def clean_stop(self, last_window):
        """Clean stop inside the single layer: drain, checkpoint,
        residual = ||w-recon||/||w||, recon from 27 segment means."""
        w = np.asarray(last_window, float)
        recon = np.concatenate([np.full(len(s), s.mean())
                                for s in np.array_split(w, D)])
        residual = float(np.linalg.norm(w - recon) / (np.linalg.norm(w) + 1e-12))
        total = self.run_count + self.skip_count
        checkpoint = {"seed": self.seed, "windows_seen": self.windows_seen,
                      "fuel_left": self.fuel, "readout": self.readout(),
                      "gains": self.gains,
                      "skip_fraction": self.skip_count / max(total, 1),
                      "coverage_answered": self.answered /
                      max(self.answered + self.abstained, 1)}
        print(f"  clean stop: drained, checkpoint={json.dumps(checkpoint)[:200]}...")
        print(f"  clean stop: residual={residual:.6f} "
              f"(||window-recon||/||window||), fuel_left={self.fuel}, exit. "
              f"One layer, no layer 2.")
        return residual

def windows_of(series):
    return [series[i:i + WINDOW] for i in range(0, len(series) - WINDOW + 1, WINDOW)]

def run_stream(layer, series):
    return [layer.run_window(w) for w in windows_of(series)]

def make_streams(seed=SEED):
    """Identical streams/order to jimbo.py self-test, seed 27027."""
    rng = np.random.default_rng(seed); t = np.arange(2560)
    structured = (np.sin(2*np.pi*t/64) + 0.5*np.sin(2*np.pi*t/16)
                  + 0.001*t + rng.normal(0, 0.05, len(t)))
    noise = rng.normal(0, 1, 2560)
    shuffled = rng.permutation(structured)
    return structured, noise, shuffled

def self_test(slots_path=None):
    print("Single perception layer SCAFFOLD self-test (seed 27027, classical "
          "simulation, no quantum advantage, no LLM, placeholder coefficients "
          "named PLACEHOLDER_*)")
    structured, noise, shuffled = make_streams()
    results = {}
    for label, series in [("noise", noise), ("shuffled", shuffled),
                          ("structured", structured)]:
        layer = SingleLayer(verbose=(label == "structured"))
        if label == "structured":
            print(" structured window 1, equations live, ONE pass:")
        out = run_stream(layer, series)
        runs = sum(o["decision"] == "RUN" for o in out)
        secs = [o["seconds"] for o in out]; results[label] = (runs, len(out))
        print(f"{label}: {runs} run / {len(out)-runs} skipped of {len(out)} "
              f"windows; mean {1000*np.mean(secs):.2f} ms/window, "
              f"max {1000*np.max(secs):.2f} ms; readout {out[-1]['readout']}")
    a = run_stream(SingleLayer(), structured)[-1]["readout"]
    b = run_stream(SingleLayer(), structured)[-1]["readout"]
    print(f"repeat: identical={a == b} digest={a['digest']}")
    base = run_stream(SingleLayer(), structured)[-1]["readout"]
    zero = run_stream(SingleLayer(gains={"synaptic_fusion": 0.0}),
                      structured)[-1]["readout"]
    back = run_stream(SingleLayer(gains={"synaptic_fusion": 1.0}),
                      structured)[-1]["readout"]
    print(f"dial synaptic_fusion: base intent={base['intent']} gain0 intent="
          f"{zero['intent']} changed={base != zero} restored_identical={base == back}")
    if slots_path and os.path.exists(slots_path):
        vals = []
        with open(slots_path) as fh:
            for row in csv.DictReader(fh): vals.append(float(row["value"]))
        out = run_stream(SingleLayer(), np.array(vals))
        runs = sum(o["decision"] == "RUN" for o in out)
        print(f"slots: {len(vals)} spins, {runs} run / {len(out)-runs} skipped "
              f"of {len(out)} windows (honest score; each spin independent, "
              f"no edge claimed)")
    else:
        print("slots: stream file not supplied/found, not run in this folder")
    print("text mode smoke (smoke only; shape not meaning; intent tracks length):")
    layer = SingleLayer()
    for text in ["hello", "what pattern do you see in this signal?",
                 "explain the octonion collapse entropy in the quantum model"]:
        r = layer.text_mode(text)
        print(f"  text {text!r}: mode={r['mode']} chaos={r['chaos']} "
              f"intent={r['intent']} question={r['question_type']}"
              f"({r['question_confidence']}) voice={r['voice']!r}")
    layer = SingleLayer(); run_stream(layer, structured)
    layer.clean_stop(structured[-WINDOW:])
    ok = (results["noise"][0] == 0 and results["shuffled"][0] == 0
          and results["structured"][0] == results["structured"][1]
          and a == b and base != zero and base == back)
    print(f"SELF-TEST {'PASS' if ok else 'CHECK NUMBERS ABOVE'}: "
          f"noise/shuffled skipped, structured ran, repeat identical, "
          f"dial moves readout and restores, clean stop printed residual.")
    print("What this does not prove: organismhood, meaning, savings, carbon "
          "credit, or any edge on slots. Missing/restricted sockets "
          "contributed correction 0, confidence 0.")
    return 0 if ok else 1

def dial_test():
    """Every socket, not just one: gain 0 must change the state, gain back must restore it bit for bit.
    Also reports whether a socket adds a NEW direction or only rescales the state it was given:
    cos = |cosine(correction, S0)|; near 1.00 means it only makes the same state bigger or smaller."""
    structured, _noise, _shuf = make_streams()
    def states(gains=None):
        L = SingleLayer(gains); out = []
        for w in windows_of(structured):
            L.run_window(w); out.append(L.state.copy())
        return np.array(out), L
    base, L = states()
    cosv = {}
    Lc = SingleLayer(); acc = {k: [] for k in SOCKETS}
    for w in windows_of(structured):
        Lc.run_window(w)
        for k, c in Lc.last_corr.items():
            n = np.linalg.norm(c) * np.linalg.norm(Lc.last_S0)
            if n > 1e-12: acc[k].append(abs(float(c @ Lc.last_S0)) / n)
    print(f"{'socket':32} {'verdict':14} {'change':>9}  {'restores':8}  {'|cos| with state':16}")
    rows = []
    for k, (_g, missing) in SOCKETS.items():
        off, _ = states({k: 0.0}); back, _ = states({k: SOCKETS[k][0]})
        ch = float(np.max(np.linalg.norm(base - off, axis=1) / (np.linalg.norm(base, axis=1) + 1e-12)))
        restores = bool(np.array_equal(base, back)); c = float(np.mean(acc[k])) if acc[k] else float("nan")
        verdict = ("missing" if missing else "DECORATION" if ch <= 1e-4 or not restores
                   else "RESCALE-ONLY" if c > 0.98 else "ATTACHED")
        rows.append(dict(socket=k, verdict=verdict, change=ch, restores=restores, cos=c))
        print(f"{k:32} {verdict:14} {ch:9.2e}  {str(restores):8}  {c:.3f}")
    return rows


def main():
    ap = argparse.ArgumentParser(description="Single perception layer scaffold")
    ap.add_argument("--dial-test", action="store_true", help="gain-to-0 test on every socket")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--csv"); ap.add_argument("--text")
    ap.add_argument("--slots", default=None,
                    help="optional slots csv (timestamp,value)")
    ap.add_argument("--gain", action="append", default=[],
                    help="name=value, repeatable")
    ap.add_argument("--gate-fidelity", type=float, default=0.35)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--coverage", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    gains = {}
    for g in args.gain:
        k, v = g.split("=", 1); gains[k] = float(v)
    for k in SOCKETS:
        env = os.environ.get("SINGLE_GAIN_" + k.upper())
        if env is not None and k not in gains: gains[k] = float(env)
    if args.self_test: return self_test(args.slots)
    if args.dial_test: dial_test(); return 0
    layer = SingleLayer(gains, args.gate_fidelity, args.lam, args.seed,
                        args.coverage, args.verbose)
    if args.text:
        print(json.dumps(layer.text_mode(args.text), indent=1)); return 0
    if args.csv:
        vals = []
        with open(args.csv) as fh:
            for row in csv.DictReader(fh): vals.append(float(row["value"]))
        if len(vals) < WINDOW:
            print(f"{len(vals)} readings: fewer than one {WINDOW}-reading window, nothing was run"); return 0
        out = run_stream(layer, np.array(vals))
        runs = sum(o["decision"] == "RUN" for o in out)
        print(f"{len(vals)} readings: {runs} run / {len(out)-runs} skipped; "
              f"readout {out[-1]['readout'] if out else None}")
        if vals: layer.clean_stop(np.array(vals[-WINDOW:]))
        return 0
    ap.print_help(); return 0

if __name__ == "__main__":
    sys.exit(main())
