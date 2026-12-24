#!/usr/bin/env python3
"""Fused perception layer, build 6 (2026-12-23): the transposable element circuit built from Jim's TEQA v3.0 design
spec (2026-02-07), fused in one pass with the steroid bridge register of build 5.

Honest label: scaffold, not a verified organism. Simulated classically with numpy on this CPU, exactly (no shots).
No quantum advantage claimed. No LLM. Seed 27027. LOCAL ONLY (the bridge register reads the restricted release in place).

FROM THE SPEC (section numbers are the spec's):
  3.1/4.1  33 TE families on 33 qubits: q0-10 Class I, q11-24 Class II, q25-32 neural (L1_Neuronal, L1_Somatic,
           HERV_Synapse, SVA_Regulatory, Alu_Exonization, TRIM28_Silencer, piwiRNA_Neural, Arc_Capsid).
  4.1      entanglement: CNOT q25-q6, q26-q25, q27-q3, q28-q5, q29-q5, q32-q3; CZ q30 with every other neural qubit;
           CZ q31 with q25 and q26.
  3.2/4.2  neural mosaic: 7 neurons, each with 2-5 L1 insertions on random TEs: enhance (angle x1.5),
           disrupt (x0.3), invert (x-1), rewire (one extra CNOT to a random partner).
  3.3      genomic shock: stress level moves the TE activation thresholds (normal; -20%; shock = every Class I TE
           active and L1 x1.5; extreme = TRIM28 suppresses everything).
  5.1      neural consensus: answer only if 70% or more of the neurons vote the same way.
NOT IN THE SPEC, CHOSEN HERE AND NAMED: which qubit of each CNOT is the control (the neural one); the v2.0 CNOTs
between "related TEs" among the first 25 (not listed in the spec: MISSING, zero); the stress measure for a plain
window (the spec's ATR and volume need market bars); every number called PLACEHOLDER.

ONE PASS per 256-reading window (optional text in the same window), everything from one snapshot (window, text):
  x        = [ z (34 frequency numbers scaled to [-1,1]) | text (16) ] + sum_k gain_k K_k conf_k C_k        (50 numbers)
  TE i     activation u_i = x_i, i = 0..32;  the other 17 numbers of x are uploaded a second time on q0-16
  shock    f_i = sigmoid(8(|u_i| - theta_i)) with theta from the stress level (see genomic_factor)
  neuron n angle on qubit i:  theta = clip( m_{n,i} * f_i * (beta + alpha*(pi/2)*clip(u_i,-1,1)), -pi, pi )
           m = L1 insertion multiplier of that neuron (1 where it has none)
  evolve   RY(theta) on 33 qubits -> the spec's CNOT/CZ map (+ the neuron's rewire CNOTs) -> RY(alpha*(pi/2)*x_{33+j}) on q0-16
           The 7 neurons are 7 registers evolved side by side from the same snapshot; they do not entangle with each
           other, so their joint state is a product and each is simulated exactly by its entangled blocks.
           The steroid bridge (16 qubits, build 5: TE field on 11 rings, photosynthesis on 5 nitrogens, switches,
           marks, loops) is an eighth register in the same pass, fed by the same snapshot.
  readout  per neuron: <Z_q> 33, <X_q> 33, <Z Z> on the 17 entangled pairs the spec names = 83; x 7 neurons = 581
           (+152 from the bridge register when that socket is on) against 34 input numbers. <Y> is exactly 0.
  decision neuron vote = sign(mean_q <X_q>); answer iff 70%+ of the 7 agree AND |margin| clears the coverage quantile
           of PAST margins; otherwise abstain.

Run:  PY=~/.voodoo/hive-venv/bin/python     (system python3 here has no numpy)
      $PY fused_teqa.py --self-test | --dial-test | --csv data/llm_code_block1.csv | --text "..."
"""
import argparse, csv, hashlib, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fused_bridge as FB          # build 5: scaffold parts (features, sockets) and the bridge register

SEED, WINDOW, NQ, NN, NX = 27027, 256, 33, 7, 50
TE_NAMES = ["BEL_Pao", "DIRS1", "Ty1_copia", "Ty3_gypsy", "Ty5", "Alu", "LINE", "Penelope", "RTE", "SINE", "VIPER_Ngaro",
            "CACTA", "Crypton", "Helitron", "hobo", "I_element", "Mariner_Tc1", "Mavericks_Polinton", "Mutator", "P_element",
            "PIF_Harbinger", "piggyBac", "pogo", "Rag_like", "Transib",
            "L1_Neuronal", "L1_Somatic", "HERV_Synapse", "SVA_Regulatory", "Alu_Exonization", "TRIM28_Silencer", "piwiRNA_Neural", "Arc_Capsid"]
CLASS_I = np.zeros(NQ, bool); CLASS_I[:11] = True; CLASS_I[[25, 26]] = True      # retrotransposons, incl. the two L1 neural families
L1 = [25, 26]
SPEC_ENT = [("cx", 25, 6), ("cx", 26, 25), ("cx", 27, 3), ("cx", 28, 5), ("cx", 29, 5)] + \
           [("cz", 30, q) for q in (25, 26, 27, 28, 29, 31, 32)] + [("cz", 31, 25), ("cz", 31, 26), ("cx", 32, 3)]
PAIRS = [(a, b) for _g, a, b in SPEC_ENT]                                          # 17 pairs read out as <Z Z>
NR_TE = NN * (2 * NQ + len(PAIRS)); NR_BR = FB.NR
PLACEHOLDER_THETA0, PLACEHOLDER_SHOCK_SLOPE = 0.10, 8.0
PLACEHOLDER_STRESS_CUTS = (1.25, 1.75, 2.5)          # stress score: below = normal / medium / genomic shock / above = TRIM28
PLACEHOLDER_VOTE_DEAD = 0.02
MULT = {"enhance": 1.5, "disrupt": 0.3, "invert": -1.0}                            # the spec's numbers

def make_mosaic(seed=SEED):
    """Spec 3.2: each neuron gets 2-5 L1 insertions on random TEs; effect drawn from enhance/disrupt/invert/rewire."""
    rng = np.random.default_rng(seed); M = np.ones((NN, NQ)); rewires = [[] for _ in range(NN)]; log = []
    for n in range(NN):
        for t in rng.choice(NQ, int(rng.integers(2, 6)), replace=False):
            eff = ["enhance", "disrupt", "invert", "rewire"][int(rng.integers(4))]
            if eff == "rewire":
                p = int(rng.choice([q for q in range(NQ) if q != t])); rewires[n].append((int(t), p)); log.append((n, TE_NAMES[t], f"rewire->{TE_NAMES[p]}"))
            else: M[n, t] = MULT[eff]; log.append((n, TE_NAMES[t], eff))
    return M, rewires, log
MOS_M, MOS_RW, MOS_LOG = make_mosaic()

SOCKETS = {  # name -> (default gain, missing reason or None, source)
 "neural_mosaic": (1.0, None, "spec 3.2 / 4.2"), "genomic_shock": (1.0, None, "spec 3.3 (stress measure is a placeholder)"),
 "steroid_bridge": (1.0, None, "build 5 bridge register; wiring read in place from organism15/steroid_bridges.py"),
 "octonion_shadow": (1.0, None, "Jim's 12-23 scaffold"), "j3o_collapse": (1.0, None, "Jim's 12-23 scaffold"),
 "genomic_mosaic": (1.0, None, "Jim's 12-23 scaffold"), "carbon_fold": (1.0, None, "Jim's 12-23 scaffold"),
 "synaptic_fusion": (1.0, None, "build 4: ramp only"), "communication": (1.0, None, "scaffold encode_text_features"),
 "v2_related_te_cnots": (1.0, "the v2.0 CNOTs between related TEs among q0-24 are not listed in the spec", "-"),
 "te_domestication": (1.0, "spec 3.4 / G10: needs a trade history; none here", "-"),
 "cross_instrument_invasion": (1.0, "spec 3.5 / 6 / G9: needs several instruments; one stream here", "-"),
 "stdp_learning": (1.0, "spec 3.6: needs trade outcomes; none here", "-"),
 "volume_shock": (1.0, "spec 3.3 metric 4: the window has no volume", "-"),
 "testosterone_bridge": (1.0, "second bridge: reads 7 neuron vote margins in the release's own form; not wired here", "-"),
 "doi_gates": (1.0, "restricted Zenodo records are metadata-only; code not held", "-"),
 "voodoo_voice_restricted": (1.0, "record 24453911 restricted; code not held", "-"),
 "restricted_bigj_teqa_code": (1.0, "Big J / TEQA restricted sources; not used or copied here", "-"),
}
LIVE = [k for k, v in SOCKETS.items() if not v[1]]
XSOCK = ["octonion_shadow", "j3o_collapse", "genomic_mosaic", "carbon_fold", "synaptic_fusion", "communication"]
_BT = None
def bridge_T():
    global _BT
    if _BT is None: _BT = FB.load_tuned(os.path.join(HERE, "bridge_tuned.json"))
    return _BT

def default_tuned():
    return dict(mu=[0.0] * 34, sd=[0.4] * 34, alpha=1.0, beta=math.pi / 4, K=dict({k: 0.11 for k in XSOCK}, communication=1.0), tuned=False)
def load_tuned(path=None):
    path = path or os.path.join(HERE, "tuned.json")
    if os.path.exists(path):
        with open(path) as fh: t = json.load(fh)
        t["tuned"] = True; return t
    return default_tuned()

def stress_score(window):
    """PLACEHOLDER for the spec's ATR expansion ratio: mean|step| over the last quarter / mean|step| over the window."""
    d = np.abs(np.diff(np.asarray(window, float))); return float(d[-len(d) // 4:].mean() / (d.mean() + 1e-12))

def genomic_factor(U, stress, g):
    """Spec 3.3. theta_i: normal = theta0; medium = 0.8*theta0; genomic shock = 0 for Class I (all active), L1 x1.5;
    extreme = TRIM28: everything x0.3. f_i = sigmoid(8(|u_i| - theta_i)). Dial g: factor = 1 + g*(f - 1)."""
    c1, c2, c3 = PLACEHOLDER_STRESS_CUTS; s = np.asarray(stress)[:, None]; B = len(U)
    th = np.where(s < c1, PLACEHOLDER_THETA0, 0.8 * PLACEHOLDER_THETA0) * np.ones((B, NQ)); shock = (s >= c2) & (s < c3)
    f = 1.0 / (1.0 + np.exp(-PLACEHOLDER_SHOCK_SLOPE * (np.abs(U) - th)))
    f = np.where(shock & CLASS_I[None, :], 1.0, f); l1 = np.zeros(NQ, bool); l1[L1] = True
    f = np.where(shock & l1[None, :], 1.5, f); f = np.where(s >= c3, 0.3, f)
    return 1.0 + g * (f - 1.0)

# ---- exact simulation by entangled blocks (real amplitudes: RY, CNOT, CZ only)
def _blocks(ent):
    par = list(range(NQ))
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for _g, a, b in ent: par[find(a)] = find(b)
    comp = {}
    for q in range(NQ): comp.setdefault(find(q), []).append(q)
    return list(comp.values())

def _neuron(TH1, TH2, ent):
    """One neuron, a batch of windows. TH1 (B,33): first rotations. TH2 (B,17): second upload on q0-16. Returns (B, 83)."""
    B = len(TH1); Z = np.zeros((B, NQ)); X = np.zeros((B, NQ)); ZZ = {}
    for qs in _blocks(ent):
        k = len(qs); loc = {q: i for i, q in enumerate(qs)}; idx = np.arange(1 << k); bit = lambda i: (idx >> i) & 1
        psi = np.zeros((B, 1 << k)); psi[:, 0] = 1.0
        def ry(i, th):
            i0 = idx[bit(i) == 0]; i1 = i0 | (1 << i); c = np.cos(th / 2)[:, None]; s = np.sin(th / 2)[:, None]
            a, b = psi[:, i0], psi[:, i1]; psi[:, i0] = c * a - s * b; psi[:, i1] = s * a + c * b
        for q in qs: ry(loc[q], TH1[:, q])
        for g, a, b in ent:
            if a not in loc: continue
            if g == "cx":
                m = idx[(bit(loc[a]) == 1) & (bit(loc[b]) == 0)]; m1 = m | (1 << loc[b]); t = psi[:, m].copy(); psi[:, m] = psi[:, m1]; psi[:, m1] = t
            else: psi[:, idx[(bit(loc[a]) == 1) & (bit(loc[b]) == 1)]] *= -1.0
        for q in qs:
            if q < 17: ry(loc[q], TH2[:, q])
        p = psi * psi
        for q in qs:
            i0 = idx[bit(loc[q]) == 0]; Z[:, q] = p @ (1.0 - 2.0 * bit(loc[q])); X[:, q] = 2.0 * np.sum(psi[:, i0] * psi[:, i0 | (1 << loc[q])], axis=1)
        for a, b in PAIRS:
            if a in loc and b in loc: ZZ[(a, b)] = p @ ((1.0 - 2.0 * bit(loc[a])) * (1.0 - 2.0 * bit(loc[b])))
    zz = np.stack([ZZ[pr] if pr in ZZ else Z[:, pr[0]] * Z[:, pr[1]] for pr in PAIRS], axis=1)
    return np.concatenate([Z, X, zz], axis=1), X

def te_angles(X, stress, T, g_mos=1.0, g_shock=1.0):
    """The fused angles of the TE registers: (B, 7, 33) first rotations and (B, 17) second upload."""
    U = np.clip(X[:, :NQ], -1, 1); base = T["beta"] + T["alpha"] * (math.pi / 2) * U
    f = genomic_factor(U, stress, g_shock); M = 1.0 + g_mos * (MOS_M - 1.0)
    TH1 = np.clip(M[None, :, :] * (f * base)[:, None, :], -math.pi, math.pi)
    return TH1, T["alpha"] * (math.pi / 2) * np.clip(X[:, NQ:], -1, 1)

def te_readout(X, stress, T, g_mos=1.0, g_shock=1.0, entangle=True):
    """ONE evolution of the 7 neuron registers for every row. Returns readout (B, 581) and neuron votes (B, 7)."""
    TH1, TH2 = te_angles(X, stress, T, g_mos, g_shock); out, votes = [], []
    for n in range(NN):
        ent = (SPEC_ENT + [("cx", a, b) for a, b in (MOS_RW[n] if g_mos != 0 else [])]) if entangle else []
        r, Xq = _neuron(TH1[:, n, :], TH2, ent); out.append(r); m = Xq.mean(1); votes.append(np.where(np.abs(m) < PLACEHOLDER_VOTE_DEAD, 0, np.sign(m)))
    return np.concatenate(out, axis=1), np.stack(votes, axis=1)

# ---- the classical side of the same pass
def build(W, texts=None):
    """Reads every window once: frequency numbers, socket corrections, stress, and the bridge register's angles."""
    BT = bridge_T(); rd = FB.Reader(); rows = [rd.read(w, texts[i % len(texts)] if texts else None, BT) for i, w in enumerate(W)]
    tab = FB.stack(rows); tab["stress"] = np.array([stress_score(w) for w in W]); tab["notes"] = rd.notes
    tab["rows"] = rows; return tab

def x_of(tab, T, on, gains=None):
    X = np.zeros((len(tab["fq"]), NX)); X[:, :34] = FB.scale_freq(tab["fq"], T)
    for k in XSOCK:
        if k in on: X = X + (gains or {}).get(k, 1.0) * T["K"].get(k, 0.11) * tab["C"][k]
    return X

_TH0 = None
def bridge_angles(tab, g=1.0):
    """Bridge register (build 5 as frozen: TE field, switches, marks, loops, photosynthesis). Dial g scales how far its
    126 angles move from their no-input values."""
    global _TH0
    BT = bridge_T(); on = ["bridge_te", "switches", "marks", "loops", "photosynthesis", "communication"]
    if _TH0 is None:
        z = dict(fq=np.zeros((1, 34)), C={k: np.zeros((1, 50)) for k in FB.XSOCK}, nit=np.zeros((1, 5)), theta=np.ones((1, 33)),
                 marks=np.zeros((1, 33)), loop=np.zeros((1, 11)))
        z["fq"] = np.asarray(BT["mu"])[None, :] * 1.0; _TH0 = FB.theta_of(z, BT, on)
    return _TH0 + g * (FB.theta_of(tab, BT, on) - _TH0)

def readout(tab, T, on, gains=None, entangle=True):
    g = lambda k: (gains or {}).get(k, 1.0) if k in on else 0.0
    R, votes = te_readout(x_of(tab, T, on, gains), tab["stress"], T, g("neural_mosaic"), g("genomic_shock"), entangle)
    if "steroid_bridge" in on and FB.bridge_wiring() is not None:
        R = np.concatenate([R, FB.evaluate(bridge_angles(tab, g("steroid_bridge")), bridge_T())], axis=1)
    return R, votes

def params(tab, T, on, gains=None):
    """Every circuit angle of the pass in one vector (7x33 + 17 + 126), for the direction test."""
    g = lambda k: (gains or {}).get(k, 1.0) if k in on else 0.0
    TH1, TH2 = te_angles(x_of(tab, T, on, gains), tab["stress"], T, g("neural_mosaic"), g("genomic_shock"))
    br = bridge_angles(tab, g("steroid_bridge")) if "steroid_bridge" in on and FB.bridge_wiring() is not None else np.zeros((len(TH2), FB.NTH))
    return np.concatenate([TH1.reshape(len(TH2), -1), TH2, br], axis=1)

class FusedLayer:
    def __init__(self, gains=None, gate_fidelity=0.35, coverage=0.85, verbose=False):
        self.T = load_tuned(); self.gains = {k: v[0] for k, v in SOCKETS.items()}
        for k, v in (gains or {}).items():
            if k not in self.gains: raise SystemExit(f"unknown dial: {k}")
            self.gains[k] = float(v)
        self.gate_fidelity, self.coverage, self.verbose = gate_fidelity, coverage, verbose
        self.rd = FB.Reader(); self.margins = []; self.run_count = self.skip_count = self.answered = self.abstained = 0
        self.R = None; self.last_P = None; self.last_corr = {}

    def run_window(self, window, text=None, force=False):
        t0 = time.perf_counter(); w = np.asarray(window, float); score, r1, peak = FB.gate_score(w)
        if not (force or score >= self.gate_fidelity):
            self.skip_count += 1; return {"decision": "SKIP", "score": score, "seconds": time.perf_counter() - t0}
        self.run_count += 1; tab = FB.stack([self.rd.read(w, text, bridge_T())]); tab["stress"] = np.array([stress_score(w)])
        on = [k for k in LIVE]; R, votes = readout(tab, self.T, on, self.gains); R = R[0]; v = votes[0]
        P = params(tab, self.T, on, self.gains)[0]
        corr = {k: (P - params(tab, self.T, [j for j in on if j != k], self.gains)[0]) if k in LIVE else np.zeros_like(P) for k in SOCKETS}
        lo, sh = int((v > 0).sum()), int((v < 0).sum()); consensus = max(lo, sh) / NN; margin = abs(lo - sh) / NN
        thr = float(np.quantile(self.margins, 1.0 - self.coverage)) if len(self.margins) >= 5 else 0.0
        abstain = consensus < 0.70 or margin < thr; self.margins.append(margin)
        if abstain: self.abstained += 1
        else: self.answered += 1
        if self.verbose:
            c1, c2, c3 = PLACEHOLDER_STRESS_CUTS; s = float(tab["stress"][0])
            print(f"  gate: score={score:.4f} vs dial {self.gate_fidelity} -> RUN;  stress={s:.3f} -> "
                  f"{'normal' if s < c1 else 'medium' if s < c2 else 'GENOMIC SHOCK' if s < c3 else 'TRIM28 suppression'}")
            for name in SOCKETS:
                note = self.rd.notes.get(name, "") or ("MISSING: " + SOCKETS[name][1] if SOCKETS[name][1] else "")
                print(f"    socket {name:26} gain={self.gains[name]:.2f} |change to the circuit angles|={np.linalg.norm(corr[name]):.4f}   {note}")
            print(f"  ONE fused sum: {len(P)} angles in [{P.min():.3f}, {P.max():.3f}] rad; 7 neuron registers + bridge register evolved once; "
                  f"readout {len(R)} numbers |R|={np.linalg.norm(R):.4f}")
            print(f"  decision: neuron votes long={lo} short={sh} consensus={consensus:.2f} (needs 0.70) margin={margin:.2f} bar={thr:.2f} "
                  f"(coverage dial {self.coverage}) -> {'ABSTAIN' if abstain else 'ANSWER'}")
        self.R, self.last_P, self.last_corr = R, P, corr
        return {"decision": "RUN", "score": score, "R": R, "seconds": time.perf_counter() - t0, "long": lo, "short": sh,
                "consensus": round(consensus, 4), "abstain": bool(abstain), "stress": round(float(tab["stress"][0]), 4),
                "digest": hashlib.sha256(np.round(R, 10).tobytes()).hexdigest()[:16]}

    def run_text(self, text):
        out = self.run_window(np.zeros(WINDOW), text=text, force=True); qc = FB.classify_question(text)
        return {"digest": out["digest"], "question_type": qc["type"], "question_confidence": round(qc["confidence"], 4),
                "caveat": f"shape not meaning; no LLM; the readout is {len(out['R'])} numbers, not an answer"}

    def clean_stop(self):
        tot = self.run_count + self.skip_count
        print(f"  clean stop: run={self.run_count} skip={self.skip_count} skip_fraction={self.skip_count / max(tot, 1):.4f} "
              f"answered={self.answered} abstained={self.abstained}. One layer, no layer 2.")

windows_of = FB.windows_of; TEXTS = FB.TEXTS

def stream_report(slots_path=None):
    rows = []; structured, noise, shuffled = FB.make_streams(); streams = [("noise", noise), ("shuffled", shuffled), ("structured", structured)]
    if slots_path and os.path.exists(slots_path):
        with open(slots_path) as fh: streams.append(("slots (file)", np.array([float(r["value"]) for r in csv.DictReader(fh)])))
    else: streams.append((f"slots (SIMULATED, 2,560 spins, seed {FB.SLOTS_SEED})", FB.simulated_slots()))
    for label, series in streams:
        L = FusedLayer(); errors = 0; out = []
        for w in windows_of(series):
            try: out.append(L.run_window(w))
            except Exception: errors += 1
        runs = sum(o["decision"] == "RUN" for o in out); secs = [o["seconds"] for o in out] or [0.0]
        rows.append(dict(stream=label, windows=len(out), run=runs, skipped=len(out) - runs, errors=errors, answered=L.answered, abstained=L.abstained,
                         ms_mean=1000 * float(np.mean(secs)), ms_max=1000 * float(np.max(secs))))
    return rows

def dial_test(quiet=False):
    """Every socket. DIAL: gain 0 changes the readout (max relative change > 1e-4), gain back restores it bit for bit.
    DIRECTION: mean |cos| between the socket's change to the circuit angles and the angles without it, < 0.98."""
    structured, _n, _s = FB.make_streams(); W = windows_of(structured)
    def run(gains=None):
        L = FusedLayer(gains); Rs, cs = [], {k: [] for k in SOCKETS}
        for i, w in enumerate(W):
            L.run_window(w, text=TEXTS[i % 3], force=True); Rs.append(L.R.copy())
            for k in SOCKETS:
                c = L.last_corr[k]; rest = L.last_P - c; n = np.linalg.norm(c) * np.linalg.norm(rest)
                if n > 1e-12: cs[k].append(abs(float(c @ rest)) / n)
        return np.array(Rs), cs
    base, cs = run(); rows = []
    for k, (g, missing, _src) in SOCKETS.items():
        off, _ = run({k: 0.0}); back, _ = run({k: g})
        ch = float(np.max(np.linalg.norm(base - off, axis=1) / (np.linalg.norm(base, axis=1) + 1e-12)))
        restores = bool(np.array_equal(base, back)); c = float(np.mean(cs[k])) if cs[k] else float("nan")
        verdict = "missing (0)" if missing else "DECORATION" if ch <= 1e-4 or not restores else "RESCALE-ONLY" if c >= 0.98 else "ATTACHED"
        rows.append(dict(socket=k, verdict=verdict, change=ch, restores=restores, cos=c))
    if not quiet:
        print(f"{'socket':28} {'verdict':13} {'dial change':>11} {'restores':>8} {'|cos| with state':>17}")
        for r in rows: print(f"{r['socket']:28} {r['verdict']:13} {r['change']:11.2e} {str(r['restores']):>8} {r['cos']:17.3f}")
    return rows

def self_test(slots_path=None):
    T = load_tuned()
    print(f"Fused perception layer build 6 SCAFFOLD self-test (TEQA v3.0 TE circuit: 7 neurons x 33 qubits, + 16-qubit bridge register; "
          f"simulated classically, exactly; no quantum advantage; coefficients: {'TUNED on practice, frozen' if T.get('tuned') else 'UNTUNED defaults'})")
    print(f" bridge register: {'wiring read in place' if FB.bridge_wiring() else 'MISSING (0): ' + str(FB._WIRING_ERR)}")
    print(" mosaic (seed 27027): " + "; ".join(f"n{n} {te} {e}" for n, te, e in MOS_LOG))
    print(" largest entangled block per neuron: " + str([max(len(b) for b in _blocks(SPEC_ENT + [('cx', a, b) for a, b in MOS_RW[n]])) for n in range(NN)]) + " qubits")
    structured, noise, shuffled = FB.make_streams(); L = FusedLayer(); L.run_window(windows_of(structured)[0]); L.verbose = True
    print(" structured window 2, ONE pass:"); L.run_window(windows_of(structured)[1], text=TEXTS[1])
    rows = stream_report(slots_path)
    for r in rows:
        print(f"{r['stream']}: {r['run']} run / {r['skipped']} skipped of {r['windows']}; answered {r['answered']}, abstained {r['abstained']}; "
              f"errors {r['errors']}; mean {r['ms_mean']:.2f} ms/window, max {r['ms_max']:.2f} ms")
    def digests():
        L = FusedLayer(); return [L.run_window(w, text=TEXTS[i % 3])["digest"] for i, w in enumerate(windows_of(structured))]
    a, b = digests(), digests(); print(f"repeat: identical={a == b} last digest={a[-1]}")
    w0 = windows_of(structured)[0]; rn = FusedLayer().run_window(w0)["R"]
    r1, r2 = FusedLayer().run_window(w0, text=TEXTS[1])["R"], FusedLayer().run_window(w0, text=TEXTS[2])["R"]
    ti, td = float(np.linalg.norm(r1 - rn) / np.linalg.norm(rn)), float(np.linalg.norm(r1 - r2) / np.linalg.norm(r1))
    print(f"text enters the fused pass: readout change with vs without text = {ti:.4f}; between two different texts = {td:.4f}")
    rows_d = dial_test(); bad = [r["socket"] for r in rows_d if r["verdict"] in ("DECORATION", "RESCALE-ONLY")]
    print("text-only:", json.dumps(FusedLayer().run_text(TEXTS[1]))); L = FusedLayer()
    for w in windows_of(structured): L.run_window(w)
    L.clean_stop(); by = {r["stream"].split(" ")[0]: r for r in rows}
    ok = (by["noise"]["run"] == 0 and by["shuffled"]["run"] == 0 and by["structured"]["run"] == by["structured"]["windows"]
          and all(r["errors"] == 0 for r in rows) and a == b and ti > 1e-4 and td > 1e-4 and not bad)
    print(f"SELF-TEST {'PASS' if ok else 'CHECK NUMBERS ABOVE'}: noise/shuffled skipped, structured ran, no errors, repeat identical, "
          f"text changes the readout, every live socket passes dial + direction" + ("" if not bad else f" EXCEPT {bad}"))
    print("What this does not prove: organismhood, meaning, savings, carbon credit, quantum advantage, any edge on slots or markets, or "
          "that the readout is useful (see the scored test). Missing sockets contributed 0.")
    return 0 if ok else 1

def main():
    ap = argparse.ArgumentParser(description="Fused perception layer, build 6 (TEQA v3.0 TE circuit)")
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
        layer.clean_stop(); return 0
    if args.text:
        print(json.dumps(layer.run_text(args.text), indent=1)); return 0
    ap.print_help(); return 0

if __name__ == "__main__":
    sys.exit(main())
