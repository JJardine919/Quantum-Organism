#!/usr/bin/env python3
"""Fused perception layer, build 4 (2026-12-23): the circuit is SET UP before it is judged.

Honest label: scaffold, not a verified organism. A 10-qubit circuit simulated classically with numpy on this CPU.
No quantum advantage claimed. No LLM. Seed 27027.

ONE PASS per 256-reading window (optional text in the same window):
  input        x_raw = 34 frequency numbers: tanh(8*p_1..32), tanh(jump), lag1        (freq_features)
  scale        z_i = clip((x_raw_i - mu_i) / sd_i, -c, c) / c        mu, sd fitted on the practice set only; c = 2.5
               so every z_i is in [-1, 1]: no raw magnitude ever becomes an angle
  vector       x = [ z (34) | text (16) ]  +  sum_k gain_k * conf_k * K_k * C_k       (50 numbers, ONE fused sum;
               every socket reads only the window and the text, never another socket; text is the
               communication socket writing tanh(text features / 3) into x[34:50])
  re-upload    80 circuit slots, slot s takes x[s mod 50]: inputs 0..29 enter TWICE (blocks 1-2 and 3-4),
               inputs 30..49 once. Still one evolution.
  angles       theta_s = alpha_block(s) * (pi/2) * clip(x[s mod 50], -1, 1) + beta_s      |alpha| <= 1: no wrapping
  evolve ONCE  |psi> = prod_{l=1..4} [ CPhase-ring(phi_l) * prod_q RZ(theta[20l+2q+1]) RY(theta[20l+2q]) ] |0..0>
  readout      R = every one-qubit expectation <X>,<Y>,<Z> (30) and every two-qubit Pauli product for all 45 pairs
               (405) = 435 numbers, against 34 input numbers. (A first setup with a 75-number readout failed the
               information check, so the readout was widened before any socket was tested.)
  alpha (4), phi (4), beta (80) and K_k are TUNED on the practice set and frozen in tuned.json (setup_circuit.py).
  Nothing passes window to window except statistics fitted on past windows (carbon fold, past vote margins).

Run:  PY=~/.voodoo/hive-venv/bin/python      (system python3 on this machine has no numpy)
      $PY fused_tuned.py --self-test | --dial-test | --csv data/llm_code_block1.csv | --text "..."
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

# ===== parts copied from single_layer.py (12-23, with fixes) =====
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


# =============================================================== build 4: the fused layer ====================
NQ, DIM, NSLOT, NBLOCK, NX, NR = 10, 1024, 80, 4, 50, 435
PLACEHOLDER_CLIP = 2.5                    # z-score clip before scaling to [-1, 1]
PLACEHOLDER_FREQ_SCALE = 8.0
PLACEHOLDER_GAMMA_MIN, PLACEHOLDER_GAMMA_SPAN = 10.0, 300.0
HERE = os.path.dirname(os.path.abspath(__file__))
FMO_PATH = os.environ.get("FUSED_FMO_PATH", os.path.expanduser("~/organism_src/organism15"))
SCAF = "single_layer.py (Jim's 12-23 scaffold, copied with the 12-23 fixes)"
SOCKETS = {   # name -> (default gain, missing reason or None, source)
 "octonion_shadow": (1.0, None, SCAF), "j3o_collapse": (1.0, None, SCAF), "te_chain": (1.0, None, SCAF),
 "genomic_mosaic": (1.0, None, SCAF), "carbon_fold": (1.0, None, SCAF),
 "synaptic_fusion": (1.0, None, "new here: ramp only (input energy -> one ramp), as Jim's socket note asks"),
 "photosynthesis": (1.0, None, "organism15/l3_quantum.py lindblad_fmo (restricted release; used in place, never copied)"),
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
REMOVED = {"frame": "it is not an input any more (frequency numbers only)", "quantum_form": "it is the fused core",
           "pauli_pg52": "rescale-only (|cos| 0.999 on 12-23): removed",
           "abstain_gate": "rescale-only as a correction: kept as the readout-side decision",
           "clean_stop": "rescale-only as a correction: kept as the stop routine"}
LIVE = [k for k, v in SOCKETS.items() if not v[1]]
NUMERIC = [k for k in LIVE if k != "communication"]

_IDX = np.arange(DIM); _BITS = (_IDX[:, None] >> np.arange(NQ)) & 1
_I0 = [_IDX[_BITS[:, q] == 0] for q in range(NQ)]; _I1 = [i | (1 << q) for q, i in enumerate(_I0)]
_NPAIR = sum((_BITS[:, q] & _BITS[:, (q + 1) % NQ]) for q in range(NQ)).astype(float)   # ring pairs with both bits 1
_ZS = 1.0 - 2.0 * _BITS
_ZZ = np.stack([_ZS[:, a] * _ZS[:, b] for a in range(NQ) for b in range(a + 1, NQ)], axis=1)
SLOT_IN = np.arange(NSLOT) % NX; SLOT_BLOCK = np.arange(NSLOT) // 20
_FMO = None; _FMO_ERR = None

def default_tuned():
    """Untuned starting point (used only if tuned.json is absent, and said so)."""
    return dict(alpha=[0.5] * 4, phi=[math.pi / 2] * 4, beta=[0.0] * NSLOT, mu=[0.0] * 34, sd=[1.0] * 34,
                K={k: PLACEHOLDER_SOCKET_COEFF for k in LIVE}, tuned=False)

def load_tuned(path=None):
    path = path or os.path.join(HERE, "tuned.json")
    if os.path.exists(path):
        with open(path) as fh: t = json.load(fh)
        t["tuned"] = True; return t
    return default_tuned()

def _load_fmo():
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
    """34 numbers. z=(w-mean)/sd; p_k=|FFT(z)|_k/sum_{1..32}; jump=max|dz|/sd(dz)/20; lag1=sum z_t z_{t+1}/sum z^2."""
    w = np.asarray(window, float); sd = w.std()
    if sd < 1e-12: return np.zeros(34)
    z = (w - w.mean()) / sd; p = np.abs(np.fft.rfft(z))[1:33]; p = p / (p.sum() + 1e-12)
    d = np.diff(z); jump = float(np.abs(d).max() / (d.std() + 1e-12) / 20.0)
    return np.concatenate([np.tanh(PLACEHOLDER_FREQ_SCALE * p), [math.tanh(jump), float(z[:-1] @ z[1:] / (z @ z + 1e-12))]])

def scale_freq(fq, T):
    """z_i = clip((x_i - mu_i)/sd_i, -c, c)/c  in [-1, 1]."""
    return np.clip((np.asarray(fq) - np.asarray(T["mu"])) / np.asarray(T["sd"]), -PLACEHOLDER_CLIP, PLACEHOLDER_CLIP) / PLACEHOLDER_CLIP

def angles(X, T):
    """theta_s = alpha_block(s) * (pi/2) * clip(x[s mod 50], -1, 1) + beta_s.   X: (B, 50) -> (B, 80)."""
    return np.asarray(T["alpha"])[SLOT_BLOCK] * (math.pi / 2) * np.clip(X[:, SLOT_IN], -1, 1) + np.asarray(T["beta"])

def circuit_batch(TH, phi):
    """ONE evolution per row. TH: (B, 80) angles. phi: 4 ring phases (pi = CZ ring, 0 = no entanglement)."""
    B = TH.shape[0]; psi = np.zeros((B, DIM), complex); psi[:, 0] = 1.0
    for l in range(NBLOCK):
        for q in range(NQ):
            ry, rz = TH[:, 20 * l + 2 * q], TH[:, 20 * l + 2 * q + 1]
            c, s, e = np.cos(ry / 2)[:, None], np.sin(ry / 2)[:, None], np.exp(-0.5j * rz)[:, None]
            x0, x1 = psi[:, _I0[q]], psi[:, _I1[q]]
            psi[:, _I0[q]] = (c * x0 - s * x1) * e; psi[:, _I1[q]] = (s * x0 + c * x1) * np.conj(e)
        if phi[l] != 0.0: psi = psi * np.exp(1j * phi[l] * _NPAIR)[None, :]
    return psi

_PA = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex), np.array([[1, 0], [0, -1]], complex)]
_P2 = np.array([np.kron(a, b) for a in _PA for b in _PA])          # the 9 two-qubit Pauli products XX, XY, ... ZZ
_PAIRS = [(a, b) for a in range(NQ) for b in range(a + 1, NQ)]

def readout_batch(psi):
    """R = [<X_q>, <Y_q>, <Z_q> for all 10 qubits (30)] + [all 9 Pauli products <s_a s_b> for all 45 pairs (405)]
    = 435 numbers per row: every one- and two-qubit expectation of the one evolved state."""
    B = psi.shape[0]; p = np.abs(psi) ** 2
    xy = np.stack([2.0 * np.sum(np.conj(psi[:, _I0[q]]) * psi[:, _I1[q]], axis=1) for q in range(NQ)], axis=1)
    out = [xy.real, xy.imag, p @ _ZS]; t = psi.reshape((B,) + (2,) * NQ)
    for a, b in _PAIRS:
        m = np.moveaxis(t, (NQ - a, NQ - b), (1, 2)).reshape(B, 4, -1); rho = m @ np.conj(np.transpose(m, (0, 2, 1)))
        out.append(np.einsum("bij,kji->bk", rho, _P2).real)
    return np.concatenate(out, axis=1)

def evaluate(X, T, entangle=True):
    phi = T["phi"] if entangle else [0.0] * 4
    return readout_batch(circuit_batch(angles(np.atleast_2d(X), T), phi))

class Reader:
    """Computes, for one window at a time, the frequency numbers and every socket's raw correction (50 numbers,
    before gain and K) and confidence, all from the same snapshot (window, text). Keeps only past-window statistics."""
    def __init__(self):
        self.fold_mu = np.zeros(34); self.fold_var = np.zeros(34); self.fold_n = 0
        self.margin_hist = []; self.notes = {}

    def read(self, window, text=None):
        w = np.asarray(window, float); fq = freq_features(w); f = features(w); seg = np.tanh(f)
        conf0 = sigmoid(PLACEHOLDER_CONF_SCALE * (float(np.mean(np.abs(f))) - 0.5))
        C = {k: np.zeros(NX) for k in SOCKETS}; cf = {k: 0.0 for k in SOCKETS}; notes = {}
        n24 = np.linalg.norm(seg[:24]); sh = octonion_shadow(seg[:24] * (4.0 / n24) if n24 > 0 else seg[:24])
        octo = np.tanh(np.concatenate([sh["associator"], sh["jordan"], sh["commutator"], sh["control"]]))
        C["octonion_shadow"][:27] = octo; cf["octonion_shadow"] = conf0
        j3 = j3o_collapse_all(seg)
        jv = np.concatenate([j3["peirce"], [j3["trace"], j3["norm"], j3["cubic"], j3["virial"], j3["svd_residual"], j3["S"]],
                             j3["wavefunction_probs"]])
        C["j3o_collapse"][:34] = np.tanh(np.tile(jv, 3)[:34] / 5.0); cf["j3o_collapse"] = conf0
        field = np.tile(seg, 4)[:96]; te = te_transponder_chain(field); nf = np.linalg.norm(field)
        if nf > 0:
            C["te_chain"][:34] = np.tanh(4.0 * (te / (np.linalg.norm(te) + 1e-12) - field / nf))[:34]; cf["te_chain"] = conf0
        Xf, levels, te_out = genomic_mosaic(seg, seg)
        C["genomic_mosaic"][:27] = (Xf - seg) / PLACEHOLDER_SOCKET_COEFF; cf["genomic_mosaic"] = conf0
        if self.fold_n >= 2:                      # carbon fold: statistics from PAST windows only
            sd = np.sqrt(self.fold_var); keep = sd > 1e-12; zz = np.zeros(34)
            zz[keep] = (fq[keep] - self.fold_mu[keep]) / sd[keep]
            C["carbon_fold"][:34] = np.tanh(zz - fq); cf["carbon_fold"] = conf0
        else:
            notes["carbon_fold"] = "fewer than 2 past windows: nothing to scale by, contributes 0"
        # synaptic fusion, RAMP ONLY: ramp = tanh(mean|w-med| / MAD) from this window's own energy; it writes that
        # one ramp across the frequency inputs (a uniform lift), before the evolution. Confidence = ramp.
        med = np.median(w); ramp = math.tanh(float(np.mean(np.abs(w - med))) / (float(np.median(np.abs(w - med))) + 1e-9))
        C["synaptic_fusion"][:34] = ramp; cf["synaptic_fusion"] = ramp
        fmo = _load_fmo()
        if fmo is not None:                       # photosynthesis: gamma = min + span*ramp; rho = FMO Lindblad evolution
            gamma = 5.0 * round((PLACEHOLDER_GAMMA_MIN + PLACEHOLDER_GAMMA_SPAN * ramp) / 5.0)
            res = fmo(gamma); pops = np.real(np.diag(res["rho"]))[:7]
            C["photosynthesis"][20:27] = np.tanh(7.0 * pops - 1.0); cf["photosynthesis"] = float(np.clip(res["efficiency"], 0, 1))
            notes["photosynthesis"] = f"FMO Lindblad, gamma={gamma:.0f} cm^-1, sink yield={res['efficiency']:.4f}"
        else:
            notes["photosynthesis"] = "MISSING: " + _FMO_ERR
        if text and text.strip():
            C["communication"][34:50] = np.tanh(encode_text_features(text) / 3.0); cf["communication"] = 1.0
        else:
            notes["communication"] = "no text in this window: contributes 0"
        for name, (_g, missing, _s) in SOCKETS.items():
            if missing: notes[name] = "MISSING: " + missing
        # readout-side decision inputs (60/40 vote), not a socket
        g_long = float(np.sum(np.maximum(te_out, 0)) / 33.0); g_short = float(np.sum(np.maximum(-te_out, 0)) / 33.0)
        v_long = 0.6 * g_long + 0.4 * float(max(sh["intent"], 0.0)); v_short = 0.6 * g_short + 0.4 * 0.1 * sh["control_norm"]
        vote = 1 if v_long > 1.1 * v_short else (-1 if v_short > 1.1 * v_long else 0)
        margin = (v_long - v_short) / (v_long + v_short + 1e-12)
        self.fold_n += 1; d = fq - self.fold_mu; self.fold_mu = self.fold_mu + d / self.fold_n
        self.fold_var = self.fold_var * (self.fold_n - 1) / self.fold_n + d * (fq - self.fold_mu) / self.fold_n
        self.notes = notes
        return dict(fq=fq, C={k: cf[k] * C[k] for k in SOCKETS}, conf=cf, octo=octo, vote=vote, margin=margin, ramp=ramp,
                    chaos=sh["normalized_chaos"])

def table(W, texts=None):
    """Read a whole set once: frequency numbers, every socket's conf*C, octonion numbers."""
    rd = Reader(); rows = [rd.read(w, texts[i % len(texts)] if texts else None) for i, w in enumerate(W)]
    return dict(fq=np.array([r["fq"] for r in rows]), C={k: np.array([r["C"][k] for r in rows]) for k in SOCKETS},
                octo=np.array([r["octo"] for r in rows]), notes=rd.notes)

def x_of(tab, T, on=(), gains=None):
    """x = [scaled frequency | zeros] + sum_k gain_k * K_k * conf_k*C_k  over the sockets in `on`."""
    X = np.zeros((len(tab["fq"]), NX)); X[:, :34] = scale_freq(tab["fq"], T)
    for k in on:
        X = X + (gains or {}).get(k, SOCKETS[k][0]) * T["K"].get(k, PLACEHOLDER_SOCKET_COEFF) * tab["C"][k]
    return X

class FusedLayer:
    def __init__(self, gains=None, gate_fidelity=0.35, coverage=0.85, verbose=False, tuned=None):
        self.T = tuned or load_tuned(); self.gains = {k: v[0] for k, v in SOCKETS.items()}
        for k, v in (gains or {}).items():
            if k not in self.gains: raise SystemExit(f"unknown dial: {k}")
            self.gains[k] = float(v)
        self.gate_fidelity, self.coverage, self.verbose = gate_fidelity, coverage, verbose
        self.rd = Reader(); self.run_count = self.skip_count = self.answered = self.abstained = 0
        self.R = np.zeros(NR); self.last_x = np.zeros(NX); self.last_corr = {}

    def run_window(self, window, text=None, force=False):
        t0 = time.perf_counter(); w = np.asarray(window, float); score, r1, peak = gate_score(w)
        if not (force or score >= self.gate_fidelity):
            self.skip_count += 1; return {"decision": "SKIP", "score": score, "seconds": time.perf_counter() - t0}
        self.run_count += 1; r = self.rd.read(w, text)
        base = np.zeros(NX); base[:34] = scale_freq(r["fq"], self.T)
        corr = {k: self.gains[k] * self.T["K"].get(k, PLACEHOLDER_SOCKET_COEFF) * r["C"][k] for k in SOCKETS}
        x = base + sum(corr.values()); R = evaluate(x, self.T)[0]
        thr = float(np.quantile(self.rd.margin_hist, 1.0 - self.coverage)) if len(self.rd.margin_hist) >= 5 else 0.0
        abstain = (r["vote"] == 0) or (abs(r["margin"]) < thr); self.rd.margin_hist.append(abs(r["margin"]))
        if abstain: self.abstained += 1
        else: self.answered += 1
        if self.verbose:
            print(f"  gate: score={score:.4f} = 0.6*|r1={r1:.4f}| + 0.4*min(1, 8*peak={peak:.4f}) vs dial {self.gate_fidelity} -> RUN")
            print(f"  input: 34 frequency numbers, scaled to [-1,1]: min {base[:34].min():.3f} max {base[:34].max():.3f} "
                  f"(circuit coefficients {'TUNED on practice, frozen' if self.T.get('tuned') else 'UNTUNED defaults: tuned.json not found'})")
            for name in SOCKETS:
                print(f"    socket {name:30} gain={self.gains[name]:.2f} K={self.T['K'].get(name, 0):.2f} conf={r['conf'][name]:.3f} "
                      f"|correction|={np.linalg.norm(corr[name]):.4f}" + (f"   {self.rd.notes[name]}" if name in self.rd.notes else ""))
            th = angles(x[None, :], self.T)[0]
            print(f"  ONE fused sum |x|={np.linalg.norm(x):.4f}; angles in [{th.min():.3f}, {th.max():.3f}] rad (no wrapping: limit +-pi); "
                  f"ONE evolution, ring phases phi={np.round(self.T['phi'], 3).tolist()}; readout 435 numbers |R|={np.linalg.norm(R):.4f}")
            print(f"  decision: vote={r['vote']} margin={r['margin']:.4f} bar={thr:.4f} (coverage dial {self.coverage}) -> "
                  f"{'ABSTAIN' if abstain else 'ANSWER'}")
        self.R, self.last_x, self.last_corr = R, x, corr
        return {"decision": "RUN", "score": score, "R": R, "seconds": time.perf_counter() - t0, "vote": r["vote"],
                "margin": round(r["margin"], 6), "abstain": bool(abstain), "ramp": round(r["ramp"], 6),
                "digest": hashlib.sha256(np.round(R, 10).tobytes()).hexdigest()[:16]}

    def run_text(self, text):
        out = self.run_window(np.zeros(WINDOW), text=text, force=True); qc = classify_question(text)
        return {"digest": out["digest"], "question_type": qc["type"], "question_confidence": round(qc["confidence"], 4),
                "caveat": "shape not meaning; no LLM; the readout is 435 numbers, not an answer"}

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
    else:
        streams.append((f"slots (SIMULATED, seed {SLOTS_SEED})", simulated_slots()))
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
    DIRECTION: mean |cos(correction_k, x - correction_k)| < 0.98: not parallel to the state it corrects."""
    structured, _n, _s = make_streams(); W = windows_of(structured)
    def run(gains=None):
        L = FusedLayer(gains); Rs, cs = [], {k: [] for k in SOCKETS}
        for i, w in enumerate(W):
            L.run_window(w, text=TEXTS[i % 3], force=True); Rs.append(L.R.copy())
            for k in SOCKETS:
                c = L.last_corr[k]; rest = L.last_x - c; n = np.linalg.norm(c) * np.linalg.norm(rest)
                if n > 1e-12: cs[k].append(abs(float(c @ rest)) / n)
        return np.array(Rs), cs, L
    base, cs, L = run(); rows = []
    for k, (g, missing, _src) in SOCKETS.items():
        off, _, _ = run({k: 0.0}); back, _, _ = run({k: g})
        ch = float(np.max(np.linalg.norm(base - off, axis=1) / (np.linalg.norm(base, axis=1) + 1e-12)))
        restores = bool(np.array_equal(base, back)); c = float(np.mean(cs[k])) if cs[k] else float("nan")
        zero = k in L.rd.notes and L.rd.notes[k].startswith("MISSING")
        verdict = ("missing (0)" if missing or zero else "DECORATION" if ch <= 1e-4 or not restores
                   else "RESCALE-ONLY" if c >= 0.98 else "ATTACHED")
        rows.append(dict(socket=k, verdict=verdict, change=ch, restores=restores, cos=c, note=L.rd.notes.get(k, "")))
    if not quiet:
        print(f"{'socket':30} {'verdict':13} {'dial change':>11} {'restores':>8} {'|cos| with state':>17}")
        for r in rows:
            print(f"{r['socket']:30} {r['verdict']:13} {r['change']:11.2e} {str(r['restores']):>8} {r['cos']:17.3f}  {r['note'][:60]}")
    return rows

def self_test(slots_path=None):
    T = load_tuned()
    print("Fused perception layer build 4 SCAFFOLD self-test (seed 27027; 10 qubits simulated classically; no quantum advantage; "
          f"circuit coefficients: {'TUNED on practice set, frozen (tuned.json)' if T.get('tuned') else 'UNTUNED defaults'})")
    structured, noise, shuffled = make_streams()
    print(" structured window 1, ONE pass:"); FusedLayer(verbose=True).run_window(windows_of(structured)[0], text=TEXTS[1])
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
    ap = argparse.ArgumentParser(description="Fused perception layer, build 4")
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
