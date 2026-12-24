"""ONE simultaneous calculation — the whole organism evolves together.

Like Big J's fused_readout: one shared state, one time loop. At every tick
EVERY layer reads the same snapshot S_t and writes S_{t+1} together (Jacobi
update): no layer waits for another to finish, and later layers feed back
into earlier ones on the next tick.

Per tick, all at once, from S_t:
  L1  photosynthesis (light -> 128 Hadamard -> 96D)            [environment]
      regulatory switches  <- photosynthesis, genomic-shock thresholds from
                              J3(O) stress (Big J's rule), top-down bias
                              from the brain (bridge)
      epigenetic marks     <- switches
      feedback loops / TEs <- G @ TE + switches*(1-marks)*potential
                              + 0.2 * X[i mod 27]   (Big J's drive from J3(O))
      Genome Lab           <- TEs measured on the 42-qubit biology wiring
                              (exact <Z>, see genome_lab_exact)
  L2  TEQA 7 neurons       <- measured TEs
      bridge (encoding)    <- neuron margins + consensus
  L3  density matrix, compression, recognition <- measured TEs
  L4  agency body takes one step in the world drawn from the fused vector
  L9  J3(O) element X <- measured TEs (TE i <-> slot i mod 27); all eight
      collapses; stress = norm(X)/51 feeds the switches next tick
  Voice (claude_collapse.py + aoi_collapse.py): a 24D perception state v
      <- 0.60 v + 0.25 message + 0.15 body (TEs folded to 16D, 8 neurons);
      the same 60/25/15 blend as CollapseState.perceive, with the organism's
      own body where Claude's reply used to be (no API is called). v goes
      through the octonion collapse: chaos, intent, control, reasoning mode.
      control[0] ("steer") feeds the switches' top-down bias next tick.
  L12 renewal = the loop itself: everything returns to L1 each tick
Gates are checked on every tick, not once at the end.
"""
import sys, types
import numpy as np
from qiskit_aer import AerSimulator

sys.modules.setdefault("anthropic", types.ModuleType("anthropic"))  # the voice never calls an API
import claude_collapse as CC
from aoi_collapse import aoi_collapse

import genome_lab as GL
import j3o
from oqce_l9 import l9_oqce
from layer2 import build_layer2
from bridge import encode_bridge
from agency import Body

N_TE, DIM = 42, 32
V_NORM = 4.0  # claude_collapse's target norm for the 24D perception state
STEER = 0.1   # weight of the voice's steer in the switches' top-down bias
FOLD16 = np.arange(N_TE) % 16
LEAK = 0.3   # brain -> body feedback moves 30% of the way per tick (damps vote flips, shot noise)
CLASS_I = np.arange(N_TE) >= 19   # GL.NAMES[0:19] are DNA transposons (class II)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _hadamard(n):
    h = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
    H = h
    for _ in range(n - 1):
        H = np.kron(H, h)
    return H


def _z_sets():
    """Heisenberg picture of the CX network: Z_q at the end = product of Z_j
    at the start over the set S_q (CX(c,t) maps Z_t -> Z_c Z_t)."""
    sets = []
    for q in range(N_TE):
        S = {q}
        for c, t in reversed(GL.BIO):
            if t in S:
                S ^= {c}
        sets.append(sorted(S))
    return sets


Z_SETS = _z_sets()


def genome_lab_exact(te):
    """Exact <Z_q> of GL.circuit(min|te|,1, sign te, BIO): RY(theta) then H
    gives <Z> = sin(theta) per qubit; the CX network multiplies them."""
    theta = np.minimum(np.abs(te), 1.0) * np.pi * np.sign(te)
    z0 = np.sin(theta)
    return np.array([np.prod(z0[S]) for S in Z_SETS])


def genome_lab_shots(te, shots=4096):
    qc = GL.circuit(np.minimum(np.abs(te), 1.0), np.sign(te), GL.BIO)
    sim = AerSimulator(method="matrix_product_state",
                       seed_simulator=GL.SIM_SEED["direction"], max_parallel_threads=1)
    counts = sim.run(qc, shots=shots).result().get_counts()
    n = sum(counts.values())
    z = np.zeros(N_TE)
    for b, c in counts.items():
        z += c / n * np.array([1 - 2 * int(b[-1 - q]) for q in range(N_TE)])
    return z


def genomic_shock(stress):
    """Big J's inverted-U threshold response (cell 21, _genomic_shock)."""
    if stress < 0.30:
        return "normal", np.ones(N_TE)
    if stress < 0.50:
        return "lowered", np.full(N_TE, 0.8)
    if stress < 0.70:
        th = np.full(N_TE, 0.8); th[CLASS_I] = 0.5
        return "genomic shock", th
    return "TRIM28 suppression", np.full(N_TE, 3.0)


SHOCK_EDGES = (0.30, 0.50, 0.70)   # Big J's stress boundaries (unchanged)
HYST = 0.03                         # band around each edge: no flip-flop on the line


def shock_band(stress, prev_band):
    """Hysteresis wrapper around Big J's rule. The band only moves up once stress
    is HYST past the edge, and only moves down once it is HYST below it. Inside
    the dead zone the previous level is kept. Far from the edges it is exactly
    Big J's rule."""
    band = prev_band
    while band < 3 and stress >= SHOCK_EDGES[band] + HYST:
        band += 1
    while band > 0 and stress < SHOCK_EDGES[band - 1] - HYST:
        band -= 1
    return band


def to_v27(te):
    return np.array([te[np.arange(N_TE) % 27 == j].mean() for j in range(27)])


def quantum_l3(te_q, phi):
    """Density matrix of the TE ensemble, Schumacher compression, PGM recognition."""
    w = te_q ** 2 + 1e-12; w /= w.sum()
    rho = (phi.T * w) @ phi
    ev, V = np.linalg.eigh(rho); ev, V = ev[::-1], V[:, ::-1]
    pos = ev[ev > 1e-12]
    k = int(np.searchsorted(np.cumsum(ev), 0.99) + 1)

    def pgm(vecs, wts, R):
        e, U = np.linalg.eigh(R)
        inv = np.where(e > 1e-12, e, np.inf) ** -0.5
        Rm = (U * inv) @ U.T
        amps = (vecs @ Rm) * np.sqrt(wts)[:, None]
        return float(np.sum(wts * np.einsum("ij,ij->i", amps, vecs) ** 2))

    pc = phi @ V[:, :k]; nrm = np.linalg.norm(pc, axis=1)
    wc = w * nrm ** 2; wc /= wc.sum(); pcn = pc / nrm[:, None]
    return dict(rho=rho, purity=float(np.trace(rho @ rho)),
                entropy_bits=float(-np.sum(pos * np.log2(pos))),
                compress_k=k, compress_qubits=int(np.ceil(np.log2(max(k, 2)))),
                compress_fidelity=float(ev[:k].sum()),
                recog_full=pgm(phi, w, rho), recog_compressed=pgm(pcn, wc, (pcn.T * wc) @ pcn),
                recog_guess=float(w.max()))


def eri_window(te_window):
    """Entanglement Risk Index (QUANTUM_MARKET_INFRASTRUCTURE.md sec. 2) over
    the organism's own recent ticks. Fix: amplitudes are sqrt(softmax) so each
    state has unit norm and Tr(rho) = 1 (plain softmax sums to 1, not its squares)."""
    psis = []
    for te in te_window:
        p = np.exp(te - te.max()); p /= p.sum()
        psis.append(np.sqrt(p))
    P = np.array(psis)
    rho = P.T @ P / len(P)
    ev = np.linalg.eigvalsh(rho); ev = ev[ev > 1e-12]
    return 1.0 - float(np.trace(rho @ rho)), float(-np.sum(ev * np.log(ev)))


def entropy_regime(te_window, bins=10):
    """Shannon entropy gate (sec. 4) on the ticks' TE changes: change-size
    entropy and direction entropy, 0.5/0.5 (no volume in an organism)."""
    d = np.diff(np.array(te_window), axis=0).ravel()
    if d.size == 0:
        return 1.0, "chaotic"
    h, _ = np.histogram(d, bins=bins); p = h[h > 0] / h.sum()
    h_change = float(-np.sum(p * np.log2(p)) / np.log2(bins))
    dirs = np.array([np.mean(d > 1e-9), np.mean(d < -1e-9), np.mean(np.abs(d) <= 1e-9)])
    dirs = dirs[dirs > 0]
    h_dir = float(-np.sum(dirs * np.log2(dirs)) / np.log2(3))
    H = 0.5 * h_change + 0.5 * h_dir
    regime = ("trending" if H < 0.45 else "transitioning" if H < 0.65
              else "ranging" if H < 0.80 else "chaotic")
    return H, regime


def _to_norm(v, target=V_NORM):
    n = np.linalg.norm(v)
    return v * (target / n) if n > 0.1 else v


def build_fusion(seed=42, ticks=30, teqa_shots=1024, window=8, message="hello"):
    rng = np.random.default_rng(seed)
    # Fixed environment and genome, drawn once (seeded, not measured biology).
    light = rng.standard_normal(N_TE)
    W = rng.standard_normal((N_TE, 96)) / np.sqrt(96)
    base_marks = rng.standard_normal(N_TE)
    potential = rng.standard_normal(N_TE)
    G = rng.standard_normal((N_TE, N_TE))
    G *= 0.8 / np.max(np.abs(np.linalg.eigvals(G)))
    phi = rng.standard_normal((N_TE, DIM)); phi /= np.linalg.norm(phi, axis=1, keepdims=True)
    H128 = _hadamard(7)
    slot = np.arange(N_TE) % 27
    # The message is part of the fixed environment, like the light (encoded once).
    # A whole conversation (list of {role, content}) is encoded the same way, as one environment.
    convo = message if isinstance(message, list) else [{"role": "user", "content": message or "hello"}]
    text24 = CC.encode_conversation(convo)

    S = dict(switches=np.full(N_TE, 0.5), marks=np.full(N_TE, 0.5), te=np.zeros(N_TE),
             te_q=np.zeros(N_TE), z=np.zeros(8), X=np.zeros(27), stress=0.0,
             v=np.zeros(24), steer=0.0, band=0)
    body = Body(obs_noise=0.1, seed=seed)
    history, gate_log, te_hist, chaos_hist = [], [], [], []
    eri_prev = None

    for t in range(ticks):
        # ---- every layer reads S (tick t) and writes N (tick t+1) ----
        photo_in = np.zeros(128); photo_in[:N_TE] = light
        photosynthesis = (H128 @ photo_in)[:96]
        band = shock_band(S["stress"], S["band"])
        level, theta = genomic_shock((0.0, 0.40, 0.60, 0.80)[band])   # Big J's rule at that band
        brain_bias = float(S["z"].mean())
        switches = _sigmoid(4.0 * (W @ photosynthesis) - 4.0 * (theta - 1.0) + 0.5 * brain_bias
                            + STEER * S["steer"])
        marks = _sigmoid(base_marks - 3.0 * S["switches"])
        te = np.tanh(G @ S["te"] + S["switches"] * (1 - S["marks"]) * potential + 0.2 * S["X"][slot])
        te_q = genome_lab_exact(S["te"])
        l2 = build_layer2(S["te_q"], shots=teqa_shots)
        bridge = encode_bridge(l2)
        l3 = quantum_l3(S["te_q"], phi)
        X = to_v27(S["te_q"])
        coll = {f.__name__.replace("collapse_", ""): f(X) for f in j3o.ALL_COLLAPSES}
        stress = coll["norm"] / 51.0
        oq = l9_oqce(X)                                  # L9: 4D quaternion -> 5th direction
        te_hist.append(S["te_q"]); win = te_hist[-window:]
        eri, s_vn = eri_window(win)                       # skin: entanglement risk
        qews = 0.0 if eri_prev is None else eri - eri_prev  # early warning
        eri_prev = eri
        H_skin, regime = entropy_regime(win)              # skin: regime recognition
        body24 = _to_norm(np.concatenate([[S["te_q"][FOLD16 == j].mean() for j in range(16)], S["z"]]))
        v = _to_norm(0.60 * S["v"] + 0.25 * text24 + 0.15 * body24)
        voice = aoi_collapse(v)                           # voice: octonion perception
        mode = CC.map_reasoning_mode(voice)
        steer = float(np.tanh(voice["control_vec"][0]))
        chaos_hist.append(voice["normalized_chaos"])
        psi = np.concatenate([S["te_q"], photosynthesis[:24], S["z"]])
        act = body.tick(psi)

        tr, n2, det = coll["trace"], coll["norm"], coll["cubic"]
        roots = np.roots([1.0, -tr, (tr * tr - n2) / 2.0, -det])
        gates = {
            "L4 agency safety": body.log["boundary_moves"] == 0,
            "L9 J3(O) sane": bool(np.all(np.abs(roots.imag) < 1e-6 * np.maximum(1, np.abs(roots.real)))
                                  and all(np.all(np.isfinite(v)) for v in coll.values())
                                  and abs(np.trace(l3["rho"]) - 1) < 1e-9),
            "L9 Theorem 7' (4D->5D) exact": oq["theorem7_holds"],
            "Voice chaos not pegged": not (len(chaos_hist) >= 3 and min(chaos_hist[-3:]) > 9.0),
        }
        gate_log.append(gates)

        z = S["z"] + LEAK * (bridge["z"] - S["z"])      # leaky, as in Big J's fused_readout
        X_next = S["X"] + LEAK * (X - S["X"])            # J3(O) element moves leakily too (Big J)
        N = dict(switches=switches, marks=marks, te=te, te_q=te_q, z=z, X=X_next, stress=stress, v=v, steer=steer, band=band)
        delta_by = {k: float(np.max(np.abs(N[k] - S[k]))) for k in ("switches", "marks", "te", "te_q", "z", "X", "steer")}
        delta = max(delta_by.values())
        history.append(dict(tick=t, delta=delta, delta_by=delta_by, level=level, stress=stress,
                            teqa=l2["direction"], bias=bridge["bias"], action=act["action"],
                            chaos=voice["normalized_chaos"], intent=voice["intent_magnitude"],
                            mode=mode["name"], steer=steer,
                            eri=eri, qews=qews, entropy=H_skin, regime=regime,
                            fifth=np.mean([p["fifth_share"] for p in oq["pairs"].values()]),
                            dims=[p["dim_with_S"] for p in oq["pairs"].values()]))
        S = N

    return dict(S=S, oqce=oq, l2=l2, bridge=bridge, l3=l3, collapses=coll, level=level,
                photosynthesis=photosynthesis, history=history,
                voice=dict(result=voice, mode=mode, v=v, message=convo[-1]["content"]), agency=body.summary(),
                gates={k: all(g[k] for g in gate_log) for k in gate_log[0]})
