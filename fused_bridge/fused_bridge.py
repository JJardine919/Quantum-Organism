#!/usr/bin/env python3
"""Fused perception layer, build 5 (2026-12-23): the transposable elements fused to the steroid bridge.

Honest label: scaffold, not a verified organism. A 16-qubit circuit (65,536 amplitudes) simulated classically with
numpy on this CPU. No quantum advantage claimed. No LLM. Seed 27027. LOCAL ONLY: this file re-expresses parts of the
restricted release (bridge roles, switch/mark/loop gate forms); it falls under the same restriction. Do not share.

THE CIRCUIT IS THE BRIDGE. The Stanozolol-DMT bridge wiring (11 ring qubits carry the transposable elements, 5
nitrogen qubits carry photosynthesis, 11 layers of three controlled-RY gates: ring->next ring, nitrogen->ring,
ring->nitrogen) is READ AT RUN TIME from organism15/steroid_bridges.py where it sits. It is not copied here.
That file says its gate wiring is Claude's reading of Jim's spec (AOI framework v3 s4-5); Jim's original bridge
sources are not on this machine. If the file is absent the layer has no circuit and says so.

ONE PASS per 256-reading window (optional text in the same window), all from one snapshot (window, text):
  input      fq = 34 frequency numbers: tanh(8*p_1..32), tanh(jump), lag1
  scale      z_i = clip((fq_i - mu_i)/sd_i, -c, c)/c  in [-1, 1]      (mu, sd, c in tuned.json; identity = mu 0, sd 1/c)
  vector     x = [ z (34) | text (16) ] + sum_k gain_k K_k conf_k C_k          (50 numbers; text = communication socket)
  TE field   F_d = x[d mod 50], d = 0..95        (frequency numbers enter twice, in different places)
  TE fusion  U_d = F_d * (1 + g_te*(M_d - 1))    M = the 33-TE chain's multipliers (enhance 1.15, disrupt 0.85,
             invert -0.9, weights 1/0.7/0.4 on dims 3i..3i+2). The chain's renormalisation to amplitude 4 is
             dropped here: it erases the size of the frequency vector. Stated change.
  angles     slot d sits on ring qubit d mod 11 in upload round r = d // 11 (9 rounds, before bridge layers 0..8):
             theta_d = beta_r - alpha_r*(pi/2)*clip(U_d, -1, 1)       |alpha_r| <= 1, so no angle wraps
             (round 0 with alpha 1, beta pi/2 is the bridge's own encoding RY(pi/2*(1-x)))
  nitrogens  theta_n = pi/2*(1 - K_p*n_j), n = 2*fold5(FMO populations) - 1   (photosynthesis; pi/2 if missing)
  loops      RY(pi*K_l*loop_j) on ring j;  loop_j = running mean over PAST windows of fold11(TE potential)
  switches   controlled-RY(pi*K_s*drive_j) nitrogen (j mod 5) -> ring j;  drive = fold11( s_i * (1 - m_i) * p_i )
             p_i = mean of U over TE i's three dims; s_i = sigmoid(4*(|p_i| - 0.5*theta_i)), theta = genomic-shock
             thresholds from the window's J3(O) stress; m_i = tanh(running mean of |p_i| over PAST windows) (marks)
  evolve ONCE  encodings -> loops, switches -> for k = 0..10: [upload round k if 1 <= k <= 8] then bridge layer k
               (three controlled-RY(a_k) on the wiring read from the release file)
  readout    R = [ <Z_q> 16, <X_q> 16, <Z_q Z_r> 120 pairs ] = 152 numbers (input: 34). All gates are real
             rotations, so every <Y_q> is exactly 0 and is not listed.
  alpha (9), beta (9), a (11) and the socket coefficients K are TUNED on the practice set and frozen in tuned.json.
  Nothing passes window to window except statistics of PAST windows (carbon fold, marks, loops, past vote margins).

Run:  PY=~/.voodoo/hive-venv/bin/python      (system python3 on this machine has no numpy)
      $PY fused_bridge.py --self-test | --dial-test | --csv data/llm_code_block1.csv | --text "..."
"""
import argparse, csv, hashlib, json, math, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

SEED = 27027
WINDOW = 256
D = 27            # state dimension (27 readings per frame)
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

# ===== parts copied from single_layer.py (Jim's 12-23 scaffold, with fixes) =====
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


# =============================================================== build 5: TE + steroid bridge ================
NQ, DIM, NX, NF, NTH, NR = 16, 1 << 16, 50, 96, 126, 152
RINGS, NITS, ROUNDS, LAYERS = 11, 5, 9, 11
PLACEHOLDER_CLIP = 2.5
PLACEHOLDER_FREQ_SCALE = 8.0
PLACEHOLDER_GAMMA_MIN, PLACEHOLDER_GAMMA_SPAN = 10.0, 300.0
PLACEHOLDER_SWITCH_SLOPE, PLACEHOLDER_SWITCH_HALF = 4.0, 0.5
HERE = os.path.dirname(os.path.abspath(__file__))
REL = os.environ.get("FUSED_FMO_PATH", os.path.expanduser("~/organism_src/organism15"))
SCAF = "single_layer.py (Jim's 12-23 scaffold, copied with the 12-23 fixes)"
SOCKETS = {   # name -> (default gain, missing reason or None, where it writes, source)
 "bridge_te": (1.0, None, "ring upload angles", "TE table: " + SCAF + "; wiring: organism15/steroid_bridges.py, read in place"),
 "switches": (1.0, None, "11 switch gates at the bridge", "new here on the bridge qubits; thresholds from " + SCAF + " genomic_shock"),
 "marks": (1.0, None, "the same 11 switch gates", "new here: past-window TE activity damps the switches"),
 "loops": (1.0, None, "11 loop gates at the bridge", "new here: past-window TE potential fed back to the rings"),
 "photosynthesis": (1.0, None, "5 nitrogen angles", "organism15/l3_quantum.py lindblad_fmo (restricted; used in place, never copied)"),
 "octonion_shadow": (1.0, None, "x", SCAF), "j3o_collapse": (1.0, None, "x", SCAF),
 "genomic_mosaic": (1.0, None, "x", SCAF), "carbon_fold": (1.0, None, "x", SCAF),
 "synaptic_fusion": (1.0, None, "x", "new here: ramp only (input energy -> one ramp)"),
 "communication": (1.0, None, "x[34:50]", SCAF + " encode_text_features"),
 "testosterone_bridge": (1.0, "second bridge: code is held (steroid_bridges.py) but it reads 7 neuron vote margins this layer does not have", "-", "-"),
 "doi_gates": (1.0, "22 restricted Zenodo records are metadata-only; code not held", "-", "-"),
 "voodoo_voice_restricted": (1.0, "record 24453911 restricted; Voodoo voice code not held", "-", "-"),
 "restricted_bigj_teqa_code": (1.0, "Big J / TEQA restricted sources; not used or copied here", "-", "-"),
 "bigj_engine_dbx": (1.0, "Big J engine (Databricks) code not held in this file", "-", "-"),
 "qiskit_aer_hold": (1.0, "qiskit Aer shots not used; the circuit is simulated exactly with numpy", "-", "-"),
 "dwave_hold": (1.0, "D-Wave/QUBO not used; hold socket only", "-", "-"),
}
REMOVED = {"te_chain (old form)": "replaced by bridge_te", "frame": "not an input any more", "quantum_form": "replaced by the bridge circuit",
           "pauli_pg52": "rescale-only on 12-23: removed", "abstain_gate": "kept as the readout-side decision",
           "clean_stop": "kept as the stop routine"}
LIVE = [k for k, v in SOCKETS.items() if not v[1]]
XSOCK = ["octonion_shadow", "j3o_collapse", "genomic_mosaic", "carbon_fold", "synaptic_fusion", "communication"]
SCORED = [k for k in LIVE if k != "communication"]

# ---- the 33-TE chain as multipliers on the 96-field (same table and weights as te_transponder_chain, no renormalisation)
TE_MULT = np.ones(NF)
for _i, _n, _m, _t in TE_CHAIN:
    for _o, _w in ((0, 1.0), (1, 0.7), (2, 0.4)):
        _d = (_i * 3) % NF + _o; TE_MULT[_d] = TE_MULT[_d] * (_w * {"enhance": 1.15, "disrupt": 0.85, "invert": -0.9}[_m] + (1 - _w))
TE_DIMS = np.array([[(i * 3) % NF + o for o in range(3)] for i in range(33)])
FIELD_IN = np.arange(NF) % NX; SLOT_ROUND = np.arange(99) // RINGS
_FOLD11 = np.zeros((33, RINGS)); _FOLD11[np.arange(33), np.arange(33) % RINGS] = 1.0 / 3.0

# ---- the bridge wiring, read in place from the restricted release (never copied)
_WIRING = None; _WIRING_ERR = None; _FMO = None; _FMO_ERR = None
def bridge_wiring():
    """Calls the release's own stanozolol() with a probe input, catches the circuit it builds before any shots are run,
    and reads the list of controlled-RY (control, target) pairs from it: 33 pairs, 3 per layer."""
    global _WIRING, _WIRING_ERR
    if _WIRING is None and _WIRING_ERR is None:
        try:
            if not os.path.exists(os.path.join(REL, "steroid_bridges.py")): raise FileNotFoundError("steroid_bridges.py")
            if REL not in sys.path: sys.path.insert(0, REL)
            import steroid_bridges as SB
            cap = {}
            class _Stop(Exception): pass
            def _grab(qc, shots, seed): cap["qc"] = qc; raise _Stop
            keep = SB.run_counts; SB.run_counts = _grab
            try: SB.stanozolol(np.zeros(42), np.full(7, 1 / 7), "NORMAL_230C", 0)
            except _Stop: pass
            finally: SB.run_counts = keep
            qc = cap["qc"]; ops = [(i.operation.name, [qc.find_bit(q).index for q in i.qubits]) for i in qc.data if i.operation.name != "measure"]
            assert qc.num_qubits == NQ and [o[0] for o in ops[:NQ]] == ["ry"] * NQ
            body = ops[NQ:]; assert len(body) == 4 * 3 * LAYERS; pairs = []
            for g in range(0, len(body), 4):
                (n1, q1), (n2, q2), (n3, q3), (n4, q4) = body[g:g + 4]
                assert (n1, n2, n3, n4) == ("ry", "cx", "ry", "cx") and q2 == q4 and q1 == q3 == [q2[1]]
                pairs.append((q2[0], q2[1]))
            _WIRING = pairs
        except Exception as e:
            _WIRING_ERR = f"steroid bridge wiring not available at {REL} ({type(e).__name__}: {e}); the layer has no circuit"
    return _WIRING

def _load_fmo():
    global _FMO, _FMO_ERR
    if _FMO is None and _FMO_ERR is None:
        try:
            if not os.path.exists(os.path.join(REL, "l3_quantum.py")): raise FileNotFoundError
            if REL not in sys.path: sys.path.insert(0, REL)
            import l3_quantum; _FMO = l3_quantum.lindblad_fmo
        except Exception as e:
            _FMO_ERR = f"real photosynthesis science (restricted record 25416266) is not held at {REL} ({type(e).__name__}); contributes 0"
    return _FMO

def default_tuned():
    return dict(mu=[0.0] * 34, sd=[1.0 / PLACEHOLDER_CLIP] * 34, alpha=[0.5] * ROUNDS, beta=[math.pi / 2] + [math.pi / 4] * (ROUNDS - 1),
                a=[math.pi / 8] * LAYERS, K=dict({k: PLACEHOLDER_SOCKET_COEFF for k in XSOCK}, communication=1.0, photosynthesis=1.0,
                                                 switches=0.25, marks=1.0, loops=0.25, bridge_te=1.0), tuned=False)

def load_tuned(path=None):
    path = path or os.path.join(HERE, "tuned.json")
    if os.path.exists(path):
        with open(path) as fh: t = json.load(fh)
        t["tuned"] = True; return t
    return default_tuned()

def freq_features(window):
    """34 numbers. z=(w-mean)/sd; p_k=|FFT(z)|_k/sum_{1..32}; jump=max|dz|/sd(dz)/20; lag1=sum z_t z_{t+1}/sum z^2."""
    w = np.asarray(window, float); sd = w.std()
    if sd < 1e-12: return np.zeros(34)
    z = (w - w.mean()) / sd; p = np.abs(np.fft.rfft(z))[1:33]; p = p / (p.sum() + 1e-12)
    d = np.diff(z); jump = float(np.abs(d).max() / (d.std() + 1e-12) / 20.0)
    return np.concatenate([np.tanh(PLACEHOLDER_FREQ_SCALE * p), [math.tanh(jump), float(z[:-1] @ z[1:] / (z @ z + 1e-12))]])

def scale_freq(fq, T):
    return np.clip((np.asarray(fq) - np.asarray(T["mu"])) / np.asarray(T["sd"]), -PLACEHOLDER_CLIP, PLACEHOLDER_CLIP) / PLACEHOLDER_CLIP

# ---- exact simulation: real statevector, batch of windows at once
def _ry(psi, q, th):
    B = psi.shape[0]; v = psi.reshape(B, -1, 2, 1 << q); c = np.cos(th / 2).reshape(-1, 1, 1); s = np.sin(th / 2).reshape(-1, 1, 1)
    a0 = v[:, :, 0, :]; b0 = v[:, :, 1, :]; na = c * a0 - s * b0; b0 *= c; b0 += s * a0; v[:, :, 0, :] = na

def _cry(psi, cq, tq, th):
    B = psi.shape[0]; hi, lo = max(cq, tq), min(cq, tq); v = psi.reshape(B, -1, 2, 1 << (hi - lo - 1), 2, 1 << lo)
    c = np.cos(th / 2).reshape(-1, 1, 1, 1); s = np.sin(th / 2).reshape(-1, 1, 1, 1)
    if cq == hi: a0 = v[:, :, 1, :, 0, :]; b0 = v[:, :, 1, :, 1, :]
    else: a0 = v[:, :, 0, :, 1, :]; b0 = v[:, :, 1, :, 1, :]
    na = c * a0 - s * b0; nb = s * a0 + c * b0; a0[...] = na; b0[...] = nb

_ZS = None; _ZZ = None
def _obs():
    global _ZS, _ZZ
    if _ZS is None:
        bits = (np.arange(DIM)[:, None] >> np.arange(NQ)) & 1; zs = (1.0 - 2.0 * bits)
        _ZZ = np.stack([zs[:, i] * zs[:, j] for i in range(NQ) for j in range(i + 1, NQ)], axis=1); _ZS = zs
    return _ZS, _ZZ

def _evolve(TH, a, entangle):
    """ONE evolution for each row of TH (B, 126). Returns the 152-number readout per row."""
    W = bridge_wiring(); B = TH.shape[0]; psi = np.zeros((B, DIM)); psi[:, 0] = 1.0; one = np.ones(B)
    for j in range(RINGS): _ry(psi, j, TH[:, j])                                   # ring encodings (upload round 0)
    for j in range(NITS): _ry(psi, RINGS + j, TH[:, 99 + j])                       # nitrogen encodings (photosynthesis)
    for j in range(RINGS):                                                          # attached at the bridge socket
        if np.any(TH[:, 104 + j] != 0.0): _ry(psi, j, TH[:, 104 + j])              # feedback loops
        if entangle and np.any(TH[:, 115 + j] != 0.0): _cry(psi, RINGS + j % NITS, j, TH[:, 115 + j])   # switches x (1 - marks)
    for k in range(LAYERS):
        if 1 <= k <= ROUNDS - 1:
            for j in range(RINGS):
                d = RINGS * k + j
                if d < NF: _ry(psi, j, TH[:, d])                                   # upload round k
        if entangle and a[k] != 0.0:
            for cq, tq in W[3 * k:3 * k + 3]: _cry(psi, cq, tq, a[k] * one)        # bridge layer k (wiring read in place)
    zs, zz = _obs(); p = psi * psi
    X = np.stack([2.0 * np.einsum("bhl,bhl->b", *(lambda v: (v[:, :, 0, :], v[:, :, 1, :]))(psi.reshape(B, -1, 2, 1 << q))) for q in range(NQ)], axis=1)
    return np.concatenate([p @ zs, X, p @ zz], axis=1)

_POOL = ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 1))
def evaluate(TH, T, entangle=True, chunk=12):
    TH = np.atleast_2d(TH); a = np.asarray(T["a"], float)
    if bridge_wiring() is None: return np.zeros((len(TH), NR))
    _obs()
    if len(TH) <= chunk: return _evolve(TH, a, entangle)
    return np.concatenate(list(_POOL.map(lambda i: _evolve(TH[i:i + chunk], a, entangle), range(0, len(TH), chunk))), axis=0)

# ---- the classical side of the same pass: everything the circuit's 126 angles are made of
class Reader:
    """One window at a time: frequency numbers and every socket's raw correction, all from the same snapshot (window, text).
    Keeps only statistics of PAST windows."""
    def __init__(self):
        self.fold_mu = np.zeros(34); self.fold_var = np.zeros(34); self.n = 0
        self.mark_sum = np.zeros(33); self.loop_sum = np.zeros(RINGS); self.margin_hist = []; self.notes = {}

    def read(self, window, text, T):
        w = np.asarray(window, float); fq = freq_features(w); f = features(w); seg = np.tanh(f)
        conf0 = sigmoid(PLACEHOLDER_CONF_SCALE * (float(np.mean(np.abs(f))) - 0.5))
        C = {k: np.zeros(NX) for k in XSOCK}; notes = {}
        n24 = np.linalg.norm(seg[:24]); sh = octonion_shadow(seg[:24] * (4.0 / n24) if n24 > 0 else seg[:24])
        octo = np.tanh(np.concatenate([sh["associator"], sh["jordan"], sh["commutator"], sh["control"]]))
        C["octonion_shadow"][:27] = conf0 * octo
        j3 = j3o_collapse_all(seg)
        jv = np.concatenate([j3["peirce"], [j3["trace"], j3["norm"], j3["cubic"], j3["virial"], j3["svd_residual"], j3["S"]],
                             j3["wavefunction_probs"]])
        C["j3o_collapse"][:34] = conf0 * np.tanh(np.tile(jv, 3)[:34] / 5.0)
        Xf, _levels, te_out = genomic_mosaic(seg, seg)
        C["genomic_mosaic"][:27] = conf0 * (Xf - seg) / PLACEHOLDER_SOCKET_COEFF
        if self.n >= 2:
            sd = np.sqrt(self.fold_var); keep = sd > 1e-12; zz = np.zeros(34); zz[keep] = (fq[keep] - self.fold_mu[keep]) / sd[keep]
            C["carbon_fold"][:34] = conf0 * np.tanh(zz - fq)
        else: notes["carbon_fold"] = "fewer than 2 past windows: contributes 0"
        med = np.median(w); ramp = math.tanh(float(np.mean(np.abs(w - med))) / (float(np.median(np.abs(w - med))) + 1e-9))
        C["synaptic_fusion"][:34] = ramp * ramp                       # ramp only: one ramp, confidence = the ramp
        if text and text.strip(): C["communication"][34:50] = np.tanh(encode_text_features(text) / 3.0)
        else: notes["communication"] = "no text in this window: contributes 0"
        nit = np.zeros(NITS); fmo = _load_fmo()
        if fmo is not None:
            gamma = 5.0 * round((PLACEHOLDER_GAMMA_MIN + PLACEHOLDER_GAMMA_SPAN * ramp) / 5.0); res = fmo(gamma)
            pops = np.real(np.diag(res["rho"]))[:7]; pops = pops / (pops.sum() + 1e-12)
            fold5 = np.array([pops[np.arange(7) % NITS == j].mean() for j in range(NITS)])
            nit = float(np.clip(res["efficiency"], 0, 1)) * np.clip(2.0 * fold5 - 1.0, -1, 1)
            notes["photosynthesis"] = f"FMO Lindblad, gamma={gamma:.0f} cm^-1, sink yield={res['efficiency']:.4f}"
        else: notes["photosynthesis"] = "MISSING: " + _FMO_ERR
        _level, theta = genomic_shock(j3["norm"] / 51.0, TE_CLASS)
        # past-window statistics for marks and loops, taken on the base TE potential (frequency numbers only, TE applied)
        base = np.zeros(NX); base[:34] = scale_freq(fq, T); p0 = (base[FIELD_IN] * TE_MULT)[TE_DIMS].mean(1)
        marks = np.tanh(self.mark_sum / self.n) if self.n >= 1 else np.zeros(33)
        loop = np.clip(self.loop_sum / self.n, -1, 1) if self.n >= 1 else np.zeros(RINGS)
        if self.n < 1: notes["marks"] = notes["loops"] = "no past window yet: contributes 0"
        for name, (_g, missing, _w, _s) in SOCKETS.items():
            if missing: notes[name] = "MISSING: " + missing
        g_long = float(np.sum(np.maximum(te_out, 0)) / 33.0); g_short = float(np.sum(np.maximum(-te_out, 0)) / 33.0)
        v_long = 0.6 * g_long + 0.4 * float(max(sh["intent"], 0.0)); v_short = 0.6 * g_short + 0.4 * 0.1 * sh["control_norm"]
        vote = 1 if v_long > 1.1 * v_short else (-1 if v_short > 1.1 * v_long else 0)
        margin = (v_long - v_short) / (v_long + v_short + 1e-12)
        self.n += 1; d = fq - self.fold_mu; self.fold_mu = self.fold_mu + d / self.n
        self.fold_var = self.fold_var * (self.n - 1) / self.n + d * (fq - self.fold_mu) / self.n
        self.mark_sum += np.abs(p0); self.loop_sum += p0 @ _FOLD11; self.notes = notes
        return dict(fq=fq, C=C, nit=nit, theta=theta, marks=marks, loop=loop, octo=octo, vote=vote, margin=margin, ramp=ramp)

def stack(rows):
    return dict(fq=np.array([r["fq"] for r in rows]), C={k: np.array([r["C"][k] for r in rows]) for k in XSOCK},
                nit=np.array([r["nit"] for r in rows]), theta=np.array([r["theta"] for r in rows]),
                marks=np.array([r["marks"] for r in rows]), loop=np.array([r["loop"] for r in rows]), octo=np.array([r["octo"] for r in rows]))

def table(W, T, texts=None):
    rd = Reader(); return stack([rd.read(w, texts[i % len(texts)] if texts else None, T) for i, w in enumerate(W)])

def theta_of(tab, T, on, gains=None):
    """The ONE fused sum: all 126 circuit angles for every row, from the sockets in `on` (gain 1 unless given)."""
    g = lambda k: (gains or {}).get(k, 1.0) if k in on else 0.0
    K = T["K"]; B = len(tab["fq"]); X = np.zeros((B, NX)); X[:, :34] = scale_freq(tab["fq"], T)
    for k in XSOCK: X = X + g(k) * K.get(k, PLACEHOLDER_SOCKET_COEFF) * tab["C"][k]
    F = X[:, FIELD_IN]; U = F * (1.0 + g("bridge_te") * K.get("bridge_te", 1.0) * (TE_MULT - 1.0))
    TH = np.zeros((B, NTH)); al = np.asarray(T["alpha"])[SLOT_ROUND[:NF]]; be = np.asarray(T["beta"])[SLOT_ROUND[:NF]]
    TH[:, :NF] = be - al * (math.pi / 2) * np.clip(U, -1, 1)
    TH[:, 99:104] = math.pi / 2 * (1.0 - g("photosynthesis") * K.get("photosynthesis", 1.0) * tab["nit"])
    p = U[:, TE_DIMS].mean(2)                                                     # TE potential, 33 per row
    TH[:, 104:115] = math.pi * g("loops") * K.get("loops", 0.25) * tab["loop"]
    s = 1.0 / (1.0 + np.exp(-PLACEHOLDER_SWITCH_SLOPE * (np.abs(p) - PLACEHOLDER_SWITCH_HALF * tab["theta"])))
    drive = (s * (1.0 - g("marks") * K.get("marks", 1.0) * tab["marks"]) * p) @ _FOLD11
    TH[:, 115:126] = math.pi * g("switches") * K.get("switches", 0.25) * np.clip(drive, -1, 1)
    return TH

class FusedLayer:
    def __init__(self, gains=None, gate_fidelity=0.35, coverage=0.85, verbose=False, tuned=None):
        self.T = tuned or load_tuned(); self.gains = {k: v[0] for k, v in SOCKETS.items()}
        for k, v in (gains or {}).items():
            if k not in self.gains: raise SystemExit(f"unknown dial: {k}")
            self.gains[k] = float(v)
        self.gate_fidelity, self.coverage, self.verbose = gate_fidelity, coverage, verbose
        self.rd = Reader(); self.run_count = self.skip_count = self.answered = self.abstained = 0
        self.R = np.zeros(NR); self.last_TH = np.zeros(NTH); self.last_corr = {}

    def run_window(self, window, text=None, force=False):
        t0 = time.perf_counter(); w = np.asarray(window, float); score, r1, peak = gate_score(w)
        if not (force or score >= self.gate_fidelity):
            self.skip_count += 1; return {"decision": "SKIP", "score": score, "seconds": time.perf_counter() - t0}
        self.run_count += 1; r = self.rd.read(w, text, self.T); tab = stack([r])
        TH = theta_of(tab, self.T, LIVE, self.gains)[0]
        corr = {k: (TH - theta_of(tab, self.T, [j for j in LIVE if j != k], self.gains)[0]) if k in LIVE else np.zeros(NTH) for k in SOCKETS}
        R = evaluate(TH, self.T)[0]
        thr = float(np.quantile(self.rd.margin_hist, 1.0 - self.coverage)) if len(self.rd.margin_hist) >= 5 else 0.0
        abstain = (r["vote"] == 0) or (abs(r["margin"]) < thr); self.rd.margin_hist.append(abs(r["margin"]))
        if abstain: self.abstained += 1
        else: self.answered += 1
        if self.verbose:
            print(f"  gate: score={score:.4f} = 0.6*|r1={r1:.4f}| + 0.4*min(1, 8*peak={peak:.4f}) vs dial {self.gate_fidelity} -> RUN")
            print(f"  circuit: {'Stanozolol bridge wiring read in place, 33 controlled-RY pairs' if bridge_wiring() else 'NO CIRCUIT: ' + _WIRING_ERR}; "
                  f"coefficients {'TUNED on practice, frozen' if self.T.get('tuned') else 'UNTUNED defaults (tuned.json not found)'}")
            for name in SOCKETS:
                print(f"    socket {name:26} gain={self.gains[name]:.2f} |change to the 126 angles|={np.linalg.norm(corr[name]):.4f}"
                      + (f"   {self.rd.notes[name]}" if name in self.rd.notes else ""))
            print(f"  ONE fused sum: 126 angles in [{TH.min():.3f}, {TH.max():.3f}] rad (limit +-pi); ONE evolution of 16 qubits; "
                  f"readout 152 numbers |R|={np.linalg.norm(R):.4f}")
            print(f"  decision: vote={r['vote']} margin={r['margin']:.4f} bar={thr:.4f} (coverage dial {self.coverage}) -> "
                  f"{'ABSTAIN' if abstain else 'ANSWER'}")
        self.R, self.last_TH, self.last_corr = R, TH, corr
        return {"decision": "RUN", "score": score, "R": R, "seconds": time.perf_counter() - t0, "vote": r["vote"],
                "margin": round(r["margin"], 6), "abstain": bool(abstain), "ramp": round(r["ramp"], 6),
                "digest": hashlib.sha256(np.round(R, 10).tobytes()).hexdigest()[:16]}

    def run_text(self, text):
        out = self.run_window(np.zeros(WINDOW), text=text, force=True); qc = classify_question(text)
        return {"digest": out["digest"], "question_type": qc["type"], "question_confidence": round(qc["confidence"], 4),
                "caveat": "shape not meaning; no LLM; the readout is 152 numbers, not an answer"}

    def clean_stop(self, last_window):
        w = np.asarray(last_window, float); recon = np.concatenate([np.full(len(s), s.mean()) for s in np.array_split(w, D)])
        residual = float(np.linalg.norm(w - recon) / (np.linalg.norm(w) + 1e-12)); tot = self.run_count + self.skip_count
        print(f"  clean stop: run={self.run_count} skip={self.skip_count} skip_fraction={self.skip_count / max(tot, 1):.4f} "
              f"answered={self.answered} abstained={self.abstained}; residual={residual:.6f}. One layer, no layer 2.")
        return residual

def windows_of(series): return [series[i:i + WINDOW] for i in range(0, len(series) - WINDOW + 1, WINDOW)]

def make_streams(seed=SEED):
    rng = np.random.default_rng(seed); t = np.arange(2560)
    structured = np.sin(2 * np.pi * t / 64) + 0.5 * np.sin(2 * np.pi * t / 16) + 0.001 * t + rng.normal(0, 0.05, len(t))
    return structured, rng.normal(0, 1, 2560), rng.permutation(structured)

SLOTS_SEED = 4242
def simulated_slots(seed=SLOTS_SEED):
    """SIMULATED slots stream (no real file is held): 2,560 independent spins, payout drawn from a fixed table."""
    rng = np.random.default_rng(seed)
    return rng.choice([0.0, 1.0, 2.0, 5.0, 20.0, 100.0], size=2560, p=[0.70, 0.15, 0.09, 0.045, 0.012, 0.003])

TEXTS = ["hello", "what pattern do you see in this signal?", "explain the octonion collapse entropy in the quantum model"]

def stream_report(slots_path=None):
    rows = []; structured, noise, shuffled = make_streams()
    streams = [("noise", noise), ("shuffled", shuffled), ("structured", structured)]
    if slots_path and os.path.exists(slots_path):
        with open(slots_path) as fh: streams.append(("slots (file)", np.array([float(r["value"]) for r in csv.DictReader(fh)])))
    else: streams.append((f"slots (SIMULATED, 2,560 spins, seed {SLOTS_SEED})", simulated_slots()))
    for label, series in streams:
        L = FusedLayer(); errors = 0; out = []
        for w in windows_of(series):
            try: out.append(L.run_window(w))
            except Exception: errors += 1
        runs = sum(o["decision"] == "RUN" for o in out); secs = [o["seconds"] for o in out] or [0.0]
        rows.append(dict(stream=label, windows=len(out), run=runs, skipped=len(out) - runs, errors=errors,
                         ms_mean=1000 * float(np.mean(secs)), ms_max=1000 * float(np.max(secs))))
    return rows

def dial_test(quiet=False):
    """Every socket. DIAL: gain 0 changes the readout (max relative change > 1e-4) and gain back restores it bit for bit.
    DIRECTION: mean |cos| between the socket's change to the 126 circuit angles and the angles without it, < 0.98.
    Sockets are tested one at a time with all the others on (marks needs switches on: it acts through them)."""
    structured, _n, _s = make_streams(); W = windows_of(structured)
    def run(gains=None):
        L = FusedLayer(gains); Rs, cs = [], {k: [] for k in SOCKETS}
        for i, w in enumerate(W):
            L.run_window(w, text=TEXTS[i % 3], force=True); Rs.append(L.R.copy())
            for k in SOCKETS:
                c = L.last_corr[k]; rest = L.last_TH - c; n = np.linalg.norm(c) * np.linalg.norm(rest)
                if n > 1e-12: cs[k].append(abs(float(c @ rest)) / n)
        return np.array(Rs), cs, L
    base, cs, L = run(); rows = []
    for k, (g, missing, _w, _src) in SOCKETS.items():
        off, _, _ = run({k: 0.0}); back, _, _ = run({k: g})
        ch = float(np.max(np.linalg.norm(base - off, axis=1) / (np.linalg.norm(base, axis=1) + 1e-12)))
        restores = bool(np.array_equal(base, back)); c = float(np.mean(cs[k])) if cs[k] else float("nan")
        zero = missing or (k in L.rd.notes and L.rd.notes[k].startswith("MISSING"))
        verdict = ("missing (0)" if zero else "DECORATION" if ch <= 1e-4 or not restores else "RESCALE-ONLY" if c >= 0.98 else "ATTACHED")
        rows.append(dict(socket=k, verdict=verdict, change=ch, restores=restores, cos=c, note=L.rd.notes.get(k, "")))
    if not quiet:
        print(f"{'socket':26} {'verdict':13} {'dial change':>11} {'restores':>8} {'|cos| with state':>17}")
        for r in rows:
            print(f"{r['socket']:26} {r['verdict']:13} {r['change']:11.2e} {str(r['restores']):>8} {r['cos']:17.3f}  {r['note'][:70]}")
    return rows

def self_test(slots_path=None):
    T = load_tuned()
    print("Fused perception layer build 5 SCAFFOLD self-test (TE + steroid bridge; 16 qubits simulated classically; no quantum advantage; "
          f"coefficients: {'TUNED on practice set, frozen (tuned.json)' if T.get('tuned') else 'UNTUNED defaults'})")
    if bridge_wiring() is None:
        print("NO CIRCUIT: " + _WIRING_ERR + ". Readout is zero. SELF-TEST CANNOT RUN."); return 1
    structured, noise, shuffled = make_streams()
    print(" structured window 2, ONE pass:"); L = FusedLayer(); L.run_window(windows_of(structured)[0]); L.verbose = True
    L.run_window(windows_of(structured)[1], text=TEXTS[1])
    rows = stream_report(slots_path)
    for r in rows:
        print(f"{r['stream']}: {r['run']} run / {r['skipped']} skipped of {r['windows']} windows; errors {r['errors']}; "
              f"mean {r['ms_mean']:.2f} ms/window, max {r['ms_max']:.2f} ms")
    def digests():
        L = FusedLayer(); return [L.run_window(w, text=TEXTS[i % 3])["digest"] for i, w in enumerate(windows_of(structured))]
    a, b = digests(), digests(); print(f"repeat: identical={a == b} last digest={a[-1]}")
    w0 = windows_of(structured)[0]; rn = FusedLayer().run_window(w0)["R"]
    r1, r2 = FusedLayer().run_window(w0, text=TEXTS[1])["R"], FusedLayer().run_window(w0, text=TEXTS[2])["R"]
    ti, td = float(np.linalg.norm(r1 - rn) / np.linalg.norm(rn)), float(np.linalg.norm(r1 - r2) / np.linalg.norm(r1))
    print(f"text enters the fused pass: readout change with vs without text = {ti:.4f}; between two different texts = {td:.4f}")
    rows_d = dial_test(); bad = [r["socket"] for r in rows_d if r["verdict"] in ("DECORATION", "RESCALE-ONLY")]
    print("text-only:", json.dumps(FusedLayer().run_text(TEXTS[1])))
    L = FusedLayer()
    for w in windows_of(structured): L.run_window(w)
    L.clean_stop(structured[-WINDOW:]); by = {r["stream"].split(" ")[0]: r for r in rows}
    ok = (by["noise"]["run"] == 0 and by["shuffled"]["run"] == 0 and by["structured"]["run"] == by["structured"]["windows"]
          and all(r["errors"] == 0 for r in rows) and a == b and ti > 1e-4 and td > 1e-4 and not bad)
    print(f"SELF-TEST {'PASS' if ok else 'CHECK NUMBERS ABOVE'}: noise/shuffled skipped, structured ran, no errors, repeat identical, "
          f"text changes the readout, every live socket passes dial + direction" + ("" if not bad else f" EXCEPT {bad}"))
    print("What this does not prove: organismhood, meaning, savings, carbon credit, quantum advantage, any edge on slots, or "
          "that the readout is useful (see the scored test). Missing sockets contributed 0.")
    return 0 if ok else 1

def main():
    ap = argparse.ArgumentParser(description="Fused perception layer, build 5 (TE + steroid bridge)")
    ap.add_argument("--self-test", action="store_true"); ap.add_argument("--dial-test", action="store_true")
    ap.add_argument("--csv"); ap.add_argument("--text"); ap.add_argument("--slots", default=None)
    ap.add_argument("--gain", action="append", default=[]); ap.add_argument("--gate-fidelity", type=float, default=0.35)
    ap.add_argument("--coverage", type=float, default=0.85); ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(); gains = {}
    for g in args.gain:
        k, v = g.split("=", 1); gains[k] = float(v)
    for k in SOCKETS:
        env = os.environ.get("FUSED_GAIN_" + k.upper())
        if env is not None and k not in gains: gains[k] = float(env)
    if args.self_test: return self_test(args.slots)
    if args.dial_test: dial_test(); return 0
    if bridge_wiring() is None: print("NO CIRCUIT: " + _WIRING_ERR); return 1
    layer = FusedLayer(gains, args.gate_fidelity, args.coverage, args.verbose)
    if args.csv:
        with open(args.csv) as fh: vals = [float(r["value"]) for r in csv.DictReader(fh)]
        if len(vals) < WINDOW:
            print(f"{len(vals)} readings: fewer than one {WINDOW}-reading window, nothing was run"); return 0
        out = [layer.run_window(w, text=args.text) for w in windows_of(np.array(vals))]; runs = [o for o in out if o["decision"] == "RUN"]
        print(f"{len(vals)} readings, {len(out)} windows: {len(runs)} run / {len(out) - len(runs)} skipped; last run window: "
              f"{json.dumps({k: v for k, v in runs[-1].items() if k not in ('R', 'seconds')}) if runs else None}")
        layer.clean_stop(np.array(vals[-WINDOW:])); return 0
    if args.text:
        print(json.dumps(layer.run_text(args.text), indent=1)); return 0
    ap.print_help(); return 0

if __name__ == "__main__":
    sys.exit(main())
