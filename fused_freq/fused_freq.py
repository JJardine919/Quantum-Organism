#!/usr/bin/env python3
"""Fused perception layer SCAFFOLD (2026-12-23) -- ONE layer, ONE quantum-form circuit per window.

Honest label: scaffold, not a verified organism. The circuit is simulated classically on this CPU with numpy
(a 10-qubit statevector, 1,024 amplitudes). No quantum advantage is claimed. No LLM. Seed 27027.

ONE PASS, timing equations (per 256-reading window, optional text in the same window):
  t0 snapshot  INPUT IS THE FREQUENCY DESCRIPTION ALONE (build 3, 2026-12-23):
               fq = [tanh(8*p_1..p_32), tanh(jump), lag-1 autocorrelation]      34 numbers
               P[27:61] = fq;  re-uploaded so every block of the circuit sees it: P[0:27] = fq[0:27],
               P[77:80] = fq[31:34]. The 27 segment averages are NOT fed in; sockets may still read the
               window and write corrections, which is how they have to earn their place.
  sockets      every socket k reads ONLY the snapshot (P, window, text) and writes a correction C_k (80 numbers)
               and a confidence conf_k. No socket reads another socket's output. Text enters here:
               C_communication[61:77] = tanh(text features / 3), the same parameter vector as the numbers.
               Photosynthesis is evaluated at t0 from this window's own energy and is in the same sum.
  fuse         theta = P + sum_k gain_k * conf_k * C_k                 (one sum, before anything evolves)
  evolve ONCE  |psi> = prod_{l=1..4} [ CZ-ring * prod_q RZ(a*theta[20l+2q+1]) RY(a*theta[20l+2q]) ] |0...0>
               a = PLACEHOLDER_ANGLE_SCALE
  readout      R = [ <Z_q> (10), <Z_q Z_r> all pairs (45), <X_q> (10) ]  from that one evolution
  Nothing is carried from window to window except statistics fitted on PAST windows only (carbon fold mean and
  spread, past vote margins for the coverage dial).

Run:  python3 fused_freq.py --self-test
      python3 fused_freq.py --dial-test
      python3 fused_freq.py --csv data/llm_code_block1.csv        (columns: timestamp,value)
      python3 fused_freq.py --text "what pattern do you see in this signal?"
Dials: --gain name=value (repeatable) or env FUSED_GAIN_<NAME>=value; --gate-fidelity; --coverage; --seed.
"""
import argparse, csv, hashlib, json, math, os, re, sys, time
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

# =============================================================== parts copied from single_layer.py (12-23, with fixes)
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


# =============================================================== the fused layer (new in this build) ==========
NQ, DIM, NP, N_LAYERS = 10, 1024, 80, 4
SEG, FREQ, TEXT, SCAL = slice(0, 27), slice(27, 61), slice(61, 77), slice(77, 80)
PLACEHOLDER_ANGLE_SCALE = math.pi / 2     # theta 1.0 -> a quarter turn
PLACEHOLDER_FREQ_SCALE = 8.0              # spectral shares are ~1/32; x8 puts them on the scale of the others
PLACEHOLDER_GAMMA_MIN, PLACEHOLDER_GAMMA_SPAN = 10.0, 300.0   # FMO dephasing rate (cm^-1) = min + span*ramp
FMO_PATH = os.environ.get("FUSED_FMO_PATH", os.path.expanduser("~/organism_src/organism15"))
THIS, SCAF = "fused_freq.py (new, this build)", "single_layer.py (Jim's 12-23 scaffold, copied with the 12-23 fixes)"

# name -> (default gain, missing reason or None, source of the part)
SOCKETS = {
 "octonion_shadow": (1.0, None, SCAF), "j3o_collapse": (1.0, None, SCAF), "te_chain": (1.0, None, SCAF),
 "genomic_mosaic": (1.0, None, SCAF), "carbon_fold": (1.0, None, SCAF), "synaptic_fusion": (1.0, None, SCAF),
 "photosynthesis": (1.0, None, "organism15/l3_quantum.py lindblad_fmo (restricted release 12-19; used in place, never copied)"),
 "communication": (1.0, None, SCAF + " encode_text_features"),
 "doi_gates": (1.0, "22 restricted Zenodo records are metadata-only; code not held", "-"),
 "voodoo_voice_restricted": (1.0, "record 24453911 restricted; Voodoo voice code not held", "-"),
 "restricted_bigj_teqa_code": (1.0, "Big J / TEQA restricted records; not copied into this file", "-"),
 "second_bridge": (1.0, "second bridge code not held", "-"),
 "bigj_engine_dbx": (1.0, "Big J engine (Databricks) code not held in this file", "-"),
 "switches_marks_loops_below_te": (1.0, "switches/marks/loops below transposable elements: no code held", "-"),
 "qiskit_aer_hold": (1.0, "qiskit_aer not used; the circuit is simulated with numpy here", "-"),
 "dwave_hold": (1.0, "D-Wave/QUBO not used; hold socket only", "-"),
}
REMOVED = {  # sockets of the 12-23 scaffold that are NOT sockets here, and why
 "frame": "it is the input now (P[0:27]), not a correction",
 "quantum_form": "it is the fused core now, not a correction",
 "pauli_pg52": "rescale-only in the 12-23 dial test (|cos| 0.999): removed",
 "abstain_gate": "rescale-only as a correction (0.999): kept as a decision on the readout side, not a socket",
 "clean_stop": "rescale-only as a correction (0.999): kept as the stop routine, not a socket",
}
LIVE = [k for k, v in SOCKETS.items() if not v[1]]

_IDX = np.arange(DIM); _BITS = (_IDX[:, None] >> np.arange(NQ)) & 1
_I0 = [_IDX[_BITS[:, q] == 0] for q in range(NQ)]; _I1 = [i | (1 << q) for q, i in enumerate(_I0)]
_CZ = np.ones(DIM)
for _q in range(NQ):
    _CZ *= np.where(_BITS[:, _q] & _BITS[:, (_q + 1) % NQ], -1.0, 1.0)
_ZS = 1.0 - 2.0 * _BITS
_PAIRS = [(a, b) for a in range(NQ) for b in range(a + 1, NQ)]
_ZZ = np.stack([_ZS[:, a] * _ZS[:, b] for a, b in _PAIRS], axis=1)
_FMO = None; _FMO_ERR = None

def _load_fmo():
    """Real photosynthesis math (FMO complex, Lindblad) is in a restricted release. It is used where it sits if
    this machine holds it; it is never copied here. Not held -> the socket is zero and named missing."""
    global _FMO, _FMO_ERR
    if _FMO is None and _FMO_ERR is None:
        try:
            if not os.path.exists(os.path.join(FMO_PATH, "l3_quantum.py")): raise FileNotFoundError
            sys.path.insert(0, FMO_PATH); import l3_quantum; _FMO = l3_quantum.lindblad_fmo
        except Exception as e:
            _FMO_ERR = (f"real photosynthesis science is in restricted record 25416266 and is not held at "
                        f"{FMO_PATH} ({type(e).__name__}); socket contributes 0")
    return _FMO

def freq_features(window):
    """34 numbers. z = (w-mean)/sd; p_k = |FFT(z)|_k / sum_{1..32}|FFT(z)| for k = 1..32;
    jump = max|dz| / sd(dz) / 20; lag1 = sum z_t z_{t+1} / sum z^2. Out: tanh(8 p), tanh(jump), lag1."""
    w = np.asarray(window, float); sd = w.std()
    if sd < 1e-12: return np.zeros(34)
    z = (w - w.mean()) / sd; p = np.abs(np.fft.rfft(z))[1:33]; p = p / (p.sum() + 1e-12)
    d = np.diff(z); jump = float(np.abs(d).max() / (d.std() + 1e-12) / 20.0)
    lag1 = float(z[:-1] @ z[1:] / (z @ z + 1e-12))
    return np.concatenate([np.tanh(PLACEHOLDER_FREQ_SCALE * p), [math.tanh(jump), lag1]])

def circuit(theta):
    """ONE evolution of 10 simulated qubits, 4 re-uploading blocks, 80 parameters (see timing equations)."""
    psi = np.zeros(DIM, complex); psi[0] = 1.0; a = PLACEHOLDER_ANGLE_SCALE
    for l in range(N_LAYERS):
        for q in range(NQ):
            ry, rz = a * theta[20 * l + 2 * q], a * theta[20 * l + 2 * q + 1]
            c, s = math.cos(ry / 2), math.sin(ry / 2); i0, i1 = _I0[q], _I1[q]
            x0, x1 = psi[i0], psi[i1]
            psi[i0] = (c * x0 - s * x1) * complex(math.cos(rz / 2), -math.sin(rz / 2))
            psi[i1] = (s * x0 + c * x1) * complex(math.cos(rz / 2), math.sin(rz / 2))
        psi = psi * _CZ
    return psi

def readout_of(psi):
    """R = [<Z_q> 10, <Z_q Z_r> 45, <X_q> 10] = 65 numbers, all from the one evolved state."""
    p = np.abs(psi) ** 2
    x = np.array([2.0 * float(np.real(np.vdot(psi[_I0[q]], psi[_I1[q]]))) for q in range(NQ)])
    return np.concatenate([p @ _ZS, p @ _ZZ, x]), p

class FusedLayer:
    def __init__(self, gains=None, gate_fidelity=0.35, coverage=0.85, seed=SEED, verbose=False):
        self.seed = seed
        self.gains = {k: v[0] for k, v in SOCKETS.items()}
        for k, v in (gains or {}).items():
            if k not in self.gains: raise SystemExit(f"unknown dial: {k}")
            self.gains[k] = float(v)
        self.gate_fidelity, self.coverage, self.verbose = gate_fidelity, coverage, verbose
        self.fold_mu = np.zeros(61); self.fold_var = np.zeros(61); self.fold_n = 0   # past windows only
        self.margin_hist = []                                                       # past windows only
        self.run_count = self.skip_count = self.answered = self.abstained = 0
        self.R = np.zeros(65); self.last = {}; self.last_corr = {}; self.last_P = np.zeros(NP); self.notes = {}

    def run_window(self, window, text=None, force=False):
        t0 = time.perf_counter()
        w = np.asarray(window, float)
        score, r1, peak = gate_score(w)
        if not (force or score >= self.gate_fidelity):
            self.skip_count += 1
            return {"decision": "SKIP", "score": score, "seconds": time.perf_counter() - t0}
        self.run_count += 1
        # ---------------- t0 snapshot: every socket below reads ONLY f, P, w, text ----------------
        f = features(w); seg = np.tanh(f); fq = freq_features(w)
        P = np.zeros(NP); P[SEG] = fq[:27]; P[FREQ] = fq; P[SCAL] = fq[31:34]   # frequency numbers alone, re-uploaded
        conf0 = sigmoid(PLACEHOLDER_CONF_SCALE * (float(np.mean(np.abs(f))) - 0.5))
        k_ = PLACEHOLDER_SOCKET_COEFF
        C = {k: np.zeros(NP) for k in SOCKETS}; cf = {k: 0.0 for k in SOCKETS}; notes = {}
        # octonion shadow + entropy transponders: C[0:27] = k*tanh([associator, Jordan, commutator, control])
        n24 = np.linalg.norm(seg[:24]); sh = octonion_shadow(seg[:24] * (4.0 / n24) if n24 > 0 else seg[:24])
        C["octonion_shadow"][SEG] = k_ * np.tanh(np.concatenate([sh["associator"], sh["jordan"], sh["commutator"], sh["control"]]))
        cf["octonion_shadow"] = conf0
        # J3(O) eight collapse maps of the 27 segment values: C[27:61] = k*tanh(collapse numbers / 5), tiled
        j3 = j3o_collapse_all(seg)
        jv = np.concatenate([j3["peirce"], [j3["trace"], j3["norm"], j3["cubic"], j3["virial"], j3["svd_residual"], j3["S"]],
                             j3["wavefunction_probs"]])
        C["j3o_collapse"][FREQ] = k_ * np.tanh(np.tile(jv, 3)[:34] / 5.0); cf["j3o_collapse"] = conf0
        # 33-TE Fano chain on the 96-field: C = k*tanh(direction change), d = chain(field)/|.| - field/|.|
        field = np.tile(seg, 4)[:96]; te = te_transponder_chain(field); nf = np.linalg.norm(field)
        if nf > 0:
            C["te_chain"][:] = k_ * np.tanh(4.0 * (te / (np.linalg.norm(te) + 1e-12) - field / nf))[:NP]
            cf["te_chain"] = conf0
        # genomic-shock mosaic (30 leaky steps inside this one evaluation): C[0:27] = X_final - seg
        Xf, levels, te_out = genomic_mosaic(seg, seg)
        C["genomic_mosaic"][SEG] = Xf - seg; cf["genomic_mosaic"] = conf0
        # carbon fold-safe scaling on the 61 numeric inputs, statistics from PAST run windows only
        x61 = P[:61]
        if self.fold_n >= 2:
            sd = np.sqrt(self.fold_var); keep = sd > 1e-12; zz = np.zeros(61)
            zz[keep] = (x61[keep] - self.fold_mu[keep]) / sd[keep]
            C["carbon_fold"][:61] = k_ * np.tanh(zz - x61); cf["carbon_fold"] = conf0
        else:
            notes["carbon_fold"] = "fewer than 2 past windows: nothing to scale by, contributes 0 (no invented first reading)"
        # synaptic fusion, same pass: 60/40 vote of genome (TE outputs) and neural (shadow) AND a correction
        g_long = float(np.sum(np.maximum(te_out, 0)) / 33.0); g_short = float(np.sum(np.maximum(-te_out, 0)) / 33.0)
        n_long = float(max(sh["intent"], 0.0)); n_short = float(0.1 * sh["control_norm"])
        v_long, v_short = 0.6 * g_long + 0.4 * n_long, 0.6 * g_short + 0.4 * n_short
        vote = 1 if v_long > 1.1 * v_short else (-1 if v_short > 1.1 * v_long else 0)
        margin = (v_long - v_short) / (v_long + v_short + 1e-12)
        C["synaptic_fusion"][27:60] = k_ * margin * np.tanh(PLACEHOLDER_TE_ACTIVATION_SCALE * te_out)
        cf["synaptic_fusion"] = sigmoid(3.0 * abs(margin))
        # photosynthesis, same pass, before the evolution. ramp = tanh(mean|w-med| / MAD);
        # gamma = min + span*ramp (rounded to 5 cm^-1); rho = Lindblad FMO evolution of 7 sites + sink;
        # C[20:27] = k*tanh(7*population_i - 1), confidence = sink yield (efficiency).
        med = np.median(w); ramp = math.tanh(float(np.mean(np.abs(w - med))) / (float(np.median(np.abs(w - med))) + 1e-9))
        fmo = _load_fmo()
        if fmo is not None:
            gamma = 5.0 * round((PLACEHOLDER_GAMMA_MIN + PLACEHOLDER_GAMMA_SPAN * ramp) / 5.0)
            res = fmo(gamma); pops = np.real(np.diag(res["rho"]))[:7]
            C["photosynthesis"][20:27] = k_ * np.tanh(7.0 * pops - 1.0); cf["photosynthesis"] = float(np.clip(res["efficiency"], 0, 1))
            notes["photosynthesis"] = f"FMO Lindblad, gamma={gamma:.0f} cm^-1, sink yield={res['efficiency']:.4f}, trace={res['trace']:.6f}"
        else:
            notes["photosynthesis"] = "MISSING: " + _FMO_ERR
        # communication: text features into the SAME parameter vector, slots 61..76
        if text and text.strip():
            C["communication"][TEXT] = np.tanh(encode_text_features(text) / 3.0); cf["communication"] = 1.0
        else:
            notes["communication"] = "no text in this window: contributes 0"
        for name, (_g, missing, _s) in SOCKETS.items():
            if missing: notes[name] = "MISSING: " + missing
        # ---------------- ONE fused sum, ONE evolution, readout ----------------
        theta = P.copy()
        for name in SOCKETS:
            theta += self.gains[name] * cf[name] * C[name]
        psi = circuit(theta); R, p = readout_of(psi)
        ent = float(-(p[p > 1e-15] * np.log2(p[p > 1e-15])).sum())
        # readout-side decision (not a socket): abstain iff vote is 0 or |margin| below the (1-coverage)
        # quantile of PAST |margin| (needs 5 past windows). The coverage dial is read here.
        thr = float(np.quantile(self.margin_hist, 1.0 - self.coverage)) if len(self.margin_hist) >= 5 else 0.0
        abstain = (vote == 0) or (abs(margin) < thr); self.margin_hist.append(abs(margin))
        if abstain: self.abstained += 1
        else: self.answered += 1
        if self.verbose:
            print(f"  gate: score={score:.4f} = 0.6*|r1={r1:.4f}| + 0.4*min(1, 8*peak={peak:.4f}) vs dial {self.gate_fidelity} -> RUN")
            print(f"  t0 snapshot: |P|={np.linalg.norm(P):.4f}  (34 frequency numbers, re-uploaded; text slots filled by the communication socket)")
            for name in SOCKETS:
                print(f"    socket {name:30} gain={self.gains[name]:.2f} conf={cf[name]:.3f} |C|={np.linalg.norm(C[name]):.4f}"
                      + (f"   {notes[name]}" if name in notes else ""))
            print(f"  synaptic fusion: vote_long=0.6*{g_long:.4f}+0.4*{n_long:.4f}={v_long:.4f}; vote_short=0.6*{g_short:.4f}"
                  f"+0.4*{n_short:.4f}={v_short:.4f}; vote={vote} margin={margin:.4f}")
            print(f"  ONE fused sum: |theta|={np.linalg.norm(theta):.4f}; ONE evolution: |psi|={np.linalg.norm(psi):.6f}, "
                  f"entropy of |psi|^2 = {ent:.4f} bits of 10 (classical simulation)")
            print(f"  readout: <Z>={np.round(R[:10], 3)}  |R|={np.linalg.norm(R):.4f}")
            print(f"  decision: confidence=sigmoid(3|margin|)={sigmoid(3 * abs(margin)):.4f}, margin bar={thr:.4f} "
                  f"(coverage dial {self.coverage}) -> {'ABSTAIN' if abstain else 'ANSWER'}")
        # past-only statistics are updated AFTER use
        self.fold_n += 1; d = x61 - self.fold_mu; self.fold_mu = self.fold_mu + d / self.fold_n
        self.fold_var = self.fold_var * (self.fold_n - 1) / self.fold_n + d * (x61 - self.fold_mu) / self.fold_n
        self.R = R; self.last_P = P; self.last_corr = {k: cf[k] * C[k] for k in SOCKETS}; self.notes = notes
        self.last = {"vote": vote, "margin": round(margin, 6), "abstain": bool(abstain), "ramp": round(ramp, 6),
                     "psi_entropy_bits": round(ent, 6), "chaos": round(sh["normalized_chaos"], 6),
                     "digest": hashlib.sha256(np.round(R, 10).tobytes()).hexdigest()[:16]}
        return {"decision": "RUN", "score": score, "R": R, "seconds": time.perf_counter() - t0, **self.last}

    def run_text(self, text):
        """Text with no numbers: the numeric slots are zero, the gate is bypassed (there is no stream to gate),
        and the text goes through the same fused sum and the same one evolution."""
        out = self.run_window(np.zeros(WINDOW), text=text, force=True)
        qc = classify_question(text)
        return {"digest": out["digest"], "psi_entropy_bits": out["psi_entropy_bits"], "question_type": qc["type"],
                "question_confidence": round(qc["confidence"], 4), "readout_Z": np.round(out["R"][:10], 4).tolist(),
                "caveat": "shape not meaning; no LLM; the readout is 65 numbers, not an answer"}

    def clean_stop(self, last_window):
        w = np.asarray(last_window, float)
        recon = np.concatenate([np.full(len(s), s.mean()) for s in np.array_split(w, D)])
        residual = float(np.linalg.norm(w - recon) / (np.linalg.norm(w) + 1e-12)); tot = self.run_count + self.skip_count
        print(f"  clean stop: run={self.run_count} skip={self.skip_count} skip_fraction={self.skip_count / max(tot, 1):.4f} "
              f"answered={self.answered} abstained={self.abstained}; residual={residual:.6f} "
              f"(||window - 27 segment means|| / ||window||). One layer, no layer 2.")
        return residual

def windows_of(series): return [series[i:i + WINDOW] for i in range(0, len(series) - WINDOW + 1, WINDOW)]

def make_streams(seed=SEED):
    rng = np.random.default_rng(seed); t = np.arange(2560)
    structured = np.sin(2 * np.pi * t / 64) + 0.5 * np.sin(2 * np.pi * t / 16) + 0.001 * t + rng.normal(0, 0.05, len(t))
    return structured, rng.normal(0, 1, 2560), rng.permutation(structured)

TEXTS = ["hello", "what pattern do you see in this signal?", "explain the octonion collapse entropy in the quantum model"]

def stream_report(slots_path=None):
    rows = []; structured, noise, shuffled = make_streams()
    streams = [("noise", noise), ("shuffled", shuffled), ("structured", structured)]
    if slots_path and os.path.exists(slots_path):
        with open(slots_path) as fh: streams.append(("slots", np.array([float(r["value"]) for r in csv.DictReader(fh)])))
    for label, series in streams:
        L = FusedLayer(); errors = 0; out = []
        for w in windows_of(series):
            try: out.append(L.run_window(w))
            except Exception: errors += 1
        runs = sum(o["decision"] == "RUN" for o in out); secs = [o["seconds"] for o in out] or [0.0]
        rows.append(dict(stream=label, windows=len(out), run=runs, skipped=len(out) - runs, errors=errors,
                         ms_mean=1000 * float(np.mean(secs)), ms_max=1000 * float(np.max(secs))))
    if not (slots_path and os.path.exists(slots_path)):
        rows.append(dict(stream="slots", windows=0, run=0, skipped=0, errors=0, ms_mean=0.0, ms_max=0.0,
                         note="no slots stream file was supplied or found: NOT RUN"))
    return rows

def dial_test(quiet=False):
    """Every socket. DIAL: gain 0 must change the readout (max relative change over windows > 1e-4) and gain back
    must restore it bit for bit. DIRECTION: |cos(C_k, theta - C_k)| averaged over windows must be < 0.98, i.e.
    the correction is not parallel to the parameter state it corrects. Text is attached to every window so the
    communication socket is exercised."""
    structured, _n, _s = make_streams(); W = windows_of(structured)
    def run(gains=None):
        L = FusedLayer(gains); Rs, cs = [], {k: [] for k in SOCKETS}
        for i, w in enumerate(W):
            L.run_window(w, text=TEXTS[i % 3], force=True); Rs.append(L.R.copy())
            tot = L.last_P + sum(L.gains[k] * L.last_corr[k] for k in SOCKETS)
            for k in SOCKETS:
                c = L.last_corr[k]; rest = tot - L.gains[k] * c; n = np.linalg.norm(c) * np.linalg.norm(rest)
                if n > 1e-12: cs[k].append(abs(float(c @ rest)) / n)
        return np.array(Rs), cs, L
    base, cs, L = run(); rows = []
    for k, (g, missing, _src) in SOCKETS.items():
        off, _, _ = run({k: 0.0}); back, _, _ = run({k: g})
        ch = float(np.max(np.linalg.norm(base - off, axis=1) / (np.linalg.norm(base, axis=1) + 1e-12)))
        restores = bool(np.array_equal(base, back)); c = float(np.mean(cs[k])) if cs[k] else float("nan")
        zero = (k in L.notes and L.notes[k].startswith("MISSING"))
        verdict = ("missing (0)" if missing or zero else "DECORATION" if ch <= 1e-4 or not restores
                   else "RESCALE-ONLY" if c >= 0.98 else "ATTACHED")
        rows.append(dict(socket=k, verdict=verdict, change=ch, restores=restores, cos=c, note=L.notes.get(k, "")))
    if not quiet:
        print(f"{'socket':30} {'verdict':13} {'dial change':>11} {'restores':>8} {'|cos| with state':>17}")
        for r in rows:
            print(f"{r['socket']:30} {r['verdict']:13} {r['change']:11.2e} {str(r['restores']):>8} {r['cos']:17.3f}  {r['note'][:70]}")
    return rows

def self_test(slots_path=None):
    print("Fused perception layer SCAFFOLD self-test (seed 27027; 10-qubit circuit simulated classically with numpy; "
          "no quantum advantage, no LLM; placeholder coefficients are named PLACEHOLDER_*)")
    structured, noise, shuffled = make_streams()
    print(" structured window 1, equations live, ONE pass:")
    FusedLayer(verbose=True).run_window(windows_of(structured)[0], text=TEXTS[1])
    rows = stream_report(slots_path)
    for r in rows:
        print(f"{r['stream']}: " + (r["note"] if "note" in r else f"{r['run']} run / {r['skipped']} skipped of {r['windows']} windows; "
              f"errors {r['errors']}; mean {r['ms_mean']:.2f} ms/window, max {r['ms_max']:.2f} ms"))
    def digests():
        L = FusedLayer(); return [L.run_window(w, text=TEXTS[i % 3])["digest"] for i, w in enumerate(windows_of(structured))]
    a, b = digests(), digests(); print(f"repeat: identical={a == b} last digest={a[-1]}")
    L1, L2 = FusedLayer(), FusedLayer(); w0 = windows_of(structured)[0]
    r_txt, r_no = L1.run_window(w0, text=TEXTS[1])["R"], L2.run_window(w0)["R"]
    r_t2 = FusedLayer().run_window(w0, text=TEXTS[2])["R"]
    text_in = float(np.linalg.norm(r_txt - r_no) / np.linalg.norm(r_no)); text_diff = float(np.linalg.norm(r_txt - r_t2) / np.linalg.norm(r_txt))
    print(f"text enters the fused pass: readout change with vs without text = {text_in:.4f}; between two different texts = {text_diff:.4f}")
    rows_d = dial_test()
    live_bad = [r["socket"] for r in rows_d if r["verdict"] in ("DECORATION", "RESCALE-ONLY")]
    print("text-only:", json.dumps(FusedLayer().run_text(TEXTS[1])))
    L = FusedLayer()
    for w in windows_of(structured): L.run_window(w)
    L.clean_stop(structured[-WINDOW:])
    by = {r["stream"]: r for r in rows}
    ok = (by["noise"]["run"] == 0 and by["shuffled"]["run"] == 0 and by["structured"]["run"] == by["structured"]["windows"]
          and all(r["errors"] == 0 for r in rows) and a == b and text_in > 1e-4 and text_diff > 1e-4 and not live_bad)
    print(f"SELF-TEST {'PASS' if ok else 'CHECK NUMBERS ABOVE'}: noise/shuffled skipped, structured ran, no errors, repeat identical, "
          f"text changes the readout, every live socket passes dial + direction" + ("" if not live_bad else f" EXCEPT {live_bad}"))
    print("What this does not prove: organismhood, meaning, savings, carbon credit, quantum advantage, or that the "
          "readout is useful (see the scored test). Missing sockets contributed 0.")
    return 0 if ok else 1

def main():
    ap = argparse.ArgumentParser(description="Fused perception layer scaffold")
    ap.add_argument("--self-test", action="store_true"); ap.add_argument("--dial-test", action="store_true")
    ap.add_argument("--csv"); ap.add_argument("--text"); ap.add_argument("--slots", default=None)
    ap.add_argument("--gain", action="append", default=[], help="name=value, repeatable")
    ap.add_argument("--gate-fidelity", type=float, default=0.35); ap.add_argument("--coverage", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=SEED); ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(); gains = {}
    for g in args.gain:
        k, v = g.split("=", 1); gains[k] = float(v)
    for k in SOCKETS:
        env = os.environ.get("FUSED_GAIN_" + k.upper())
        if env is not None and k not in gains: gains[k] = float(env)
    if args.self_test: return self_test(args.slots)
    if args.dial_test: dial_test(); return 0
    layer = FusedLayer(gains, args.gate_fidelity, args.coverage, args.seed, args.verbose)
    if args.csv:
        with open(args.csv) as fh: vals = [float(r["value"]) for r in csv.DictReader(fh)]
        if len(vals) < WINDOW:
            print(f"{len(vals)} readings: fewer than one {WINDOW}-reading window, nothing was run"); return 0
        out = [layer.run_window(w, text=args.text) for w in windows_of(np.array(vals))]
        runs = [o for o in out if o["decision"] == "RUN"]
        print(f"{len(vals)} readings, {len(out)} windows: {len(runs)} run / {len(out) - len(runs)} skipped; "
              f"last run window: {json.dumps({k: v for k, v in runs[-1].items() if k not in ('R', 'seconds')}) if runs else None}")
        layer.clean_stop(np.array(vals[-WINDOW:])); return 0
    if args.text:
        print(json.dumps(layer.run_text(args.text), indent=1)); return 0
    ap.print_help(); return 0

if __name__ == "__main__":
    sys.exit(main())
