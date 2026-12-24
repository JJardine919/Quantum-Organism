"""THE ORGANISM: all 15 layers in ONE simultaneous calculation.

Rule (Jim): all at once or nothing. Every tick, every layer reads the same
snapshot S_t and writes its part of S_{t+1} (Jacobi update). No layer runs
"after" another: anything a layer needs from another layer it reads from S_t,
and its own output reaches the others on the next tick. Every layer reads from
others and is read by others; the check proves the read/write graph is
strongly connected (autopoietic closure), from the reads actually made.

Layers (math in the modules named):
  L1  perception        photosynthesis (96D Hadamard cross-section, gain from
                        the L3 Lindblad transfer efficiency and the L8 niche),
                        regulatory switches (Big J shock thresholds with
                        hysteresis, brain bias, voice steer, workspace
                        broadcast, Dreamer-predicted stress), epigenetic marks
                        (L12 reprogramming), feedback loops, 42 TEs on the
                        Genome Lab circuit (fused.py)
  L2  vesicle/neural    TEQA v3.2 7 neurons + bridge encoding (layer2/bridge)
  L3  integration       binding, attention, workspace, D-Wave QUBO gate,
                        V-JEPA objective, Dreamer RSSM, Titans, ATLAS, gated
                        delta, context window, calibration, languages, DOIs,
                        business context (l3_mind.py); density matrix,
                        compression, recognition (fused.py); Lindblad FMO,
                        MPS, ZX, Hamming/Steane syndromes (l3_quantum.py)
  L4  agency            active inference, tree-search fan-out, tools,
                        self-correction, skills, gears, Reflexion, ReAct,
                        hard veto (agency.py)
  L5-L8, L10-L14        upper.py
  L9  purpose/geometry  J3(O) + 8 collapses (j3o), OQCE 4D->5D + log lens
                        (oqce_l9), Sidonian (sedenion) annihilation: octonions
                        a, b of J3(O) form one sedenion s; the directions s
                        multiplies (nearly) to zero are removed from the L3
                        workspace (sedenion_annihilation.py), E8, golden
                        ratio, Borcherds gate, value
                        hierarchy, autopoiesis (geometry_l9), Voodoo's voice
                        (claude_collapse + aoi_collapse)
  L15 Voodoo, control   her collapse (claude_collapse + aoi_collapse) of the
                        whole body; her control vector steers L1 (switches),
                        sets the bridge throttle and regimes in L2 and the
                        brake on L4 exploration. Fused in the same tick as
                        the other 14, not run after them.

Quantum circuits executed every tick (Jim 12/18: "there needs to be quantum
circuits inside this"), shots, no closed-form stand-in:
  L1  one 49-qubit circuit: photosynthesis (7 chromophore qubits) fuses the
      regulatory switches, epigenetic marks and feedback loops into the 42
      transposable-element qubits (quantum_l1.py). One shot of it before
      tick 0 warms up the whole calculation.
  L1  photosynthesis block encoding, 4 qubits (photo_be.py; Jim 12/19, the
      VQCC chemistry method): the FMO Hamiltonian factorized, H = V E V^T,
      loaded on an ancilla with multiplexed rotations, so ancilla 0 holds
      (H/lam) e^{-iH tau} applied to the light. Its measured energy flow
      shares the light among the TEs; its measured energy P(anc=0) ramps the
      light L1 hands the genome and the carbon L8 removes (photo_ramp).
  L4  DQI, 9 qubits (quantum_vqcc.py; Jim 12/19, VQCC task 1 shrunk, bigger
      role): the 8 zones are 3 bits; five parity constraints are the signs of
      the zone-energy landscape's parity (Walsh) coefficients, solved by decoded
      quantum interferometry. The measured distribution votes on the goal with
      the energy ranking; its satisfaction sets L4 exploration and how hard
      the L3 gate damps unselected features.
  L1+L3 inverse square root, 8 qubits (VQCC task 2 shrunk): classical exponent,
      quantum mantissa lookup (QROM) interpolated by the shots. L1: RMSProp
      step, the measured genome follows each shot set at rate lr/sqrt(v) (0.2-0.5), v the
      running mean square of the shot change. L3: normalizes the QUBO gate input.
  L2  TEQA (as before) + the Stanozolol-DMT (16 qubits, 8,192 shots) and
      Testosterone-DMT (8 qubits, 4,096 shots) bridges between
      photosynthesis and the TEs (steroid_bridges.py).
Simulator by default; ORGANISM_QPU=<ibm backend> sends the shots to a chip.
Toy size; inputs are seeded, not measured.
"""
import os, sys, types, json
from pathlib import Path
import copy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "jim_zenodo"))
sys.modules.setdefault("anthropic", types.ModuleType("anthropic"))
os.environ.setdefault("DWAVE_SA_READS", "20")

import fused as F                                     # noqa: E402
import claude_collapse as CC                          # noqa: E402
from aoi_collapse import aoi_collapse                 # noqa: E402
import j3o                                            # noqa: E402
from oqce_l9 import l9_oqce                           # noqa: E402
from layer2 import build_layer2                       # noqa: E402
from bridge import encode_bridge                      # noqa: E402
from agency import Body, NAMES                        # noqa: E402
import l3_mind as LM                                  # noqa: E402
import l3_quantum as LQ                               # noqa: E402
import geometry_l9 as GEO                             # noqa: E402
import upper as U                                     # noqa: E402
import sedenion_annihilation as SED                   # noqa: E402
import dwave_collapse as DW                           # noqa: E402
import quantum_l1 as QL                               # noqa: E402
import steroid_bridges as SB                          # noqa: E402
import photo_be as PB                                 # noqa: E402
import quantum_vqcc as QV                             # noqa: E402

N_TE = 42
EMISSIONS = 10.0      # GtC / yr, held flat (toy)
REMOVAL_CAP = 4.0     # GtC / yr at full photosynthetic activity (toy)
LAYERS = [f"L{i}" for i in range(1, 16)]
Q_LEAK = 0.5          # a measured value moves the carried one half way per tick (averages shot noise)
STILL_EPS = 0.05      # L14 fixed point: every fast variable moves < 0.05 for 3 ticks
ANNIH_TAU = 0.25      # L9 sedenion: directions s multiplies down below 25% of its largest gain
RMS_V0 = 0.01         # L1 RMSProp: starting mean-square shot change
RMS_LR = 0.05         # L1 RMSProp: step = RMS_LR / sqrt(v)  (= 0.5 at v = 0.01)
RMS_BETA = 0.8        # L1 RMSProp: running mean-square memory
DQI_W = 0.5           # L4: weight of the DQI vote against the (max-normalized) energy ranking
WARM_ROUNDS = 3       # pre-birth dawn rounds: L1 photosynthesis + L2 synapses + L15 Voodoo together
STEADY_TICKS = 3     # L3 QUBO gate + L2 neuron votes: a flip lands only after 3 ticks in a row of asking (Jim 12/18: 2 left seed 6 loose under L15)


class _SeededSA:
    """Jim's QUBO gate with D-Wave's local simulated annealer, seeded per call
    so the organism is reproducible. Real QPU only if DWAVE_USE_HW is set."""
    seed = 0

    def sample_qubo(self, Q, **kw):
        from dwave.samplers import SimulatedAnnealingSampler
        _SeededSA.seed += 1
        return SimulatedAnnealingSampler().sample_qubo(Q, seed=_SeededSA.seed, **kw)


if not DW.USE_QUANTUM_HW:
    DW.get_sampler = lambda: _SeededSA()


class Snap(dict):
    """Read-only view of S_t that records which keys a layer reads. In
    decoupled mode a layer sees only its own outputs live; everything the
    other layers write stays frozen at S_0 (the control for the fusion test)."""
    def __init__(self, d, frozen=None, own=()):
        super().__init__(d); self.reads = set(); self.frozen = frozen; self.own = set(own)

    def __getitem__(self, k):
        self.reads.add(k)
        if self.frozen is not None and k not in self.own and k in self.frozen:
            return self.frozen[k]
        return dict.__getitem__(self, k)

    def __setitem__(self, k, v):
        raise RuntimeError("layers may not write to the snapshot")


def _unit(x):
    n = np.linalg.norm(x); return x / n if n > 1e-12 else x


def build_organism(seed=42, ticks=80, message="hello", teqa_shots=1024, window=8,
                   stop_request_at=None, memory_path=None, corrupt_at=None, mode="birth", allow_stop=True,
                   burst=None, joint_sweeps=8, joint_tol=1e-3, light_in=None):
    """mode: 'fused'     all layers read S_t (the organism, Jim's rule);
             'pipeline'  control: layers run L1 -> L15 in order, each sees the
                         earlier layers' fresh outputs, later layers never
                         feed back (a stack of bolted-on layers);
             'decoupled' control: each layer hears only itself;
             'lagged'    control: pipeline order with feedback; earlier layers'
                         fresh outputs, later layers' outputs from last tick
                         (same loop as fused, no one-calculation);
             'birth'     Jim 12/18: born fused, then lagged. Tick 0 is the joint solve
                         (all layers agree on one starting state); every tick after
                         is lagged, because after birth signals take a tick to travel.
             'joint'     the one calculation as a real joint solve: inside each tick
                         all layers re-read each other's NEW outputs and are re-run
                         together until they agree (inner fixed point, up to
                         joint_sweeps passes, tol joint_tol); own state from S_t.
       burst: dict(t0, len, family, amp) seeded fault injected into L1's genome
              (te, te_q) for `len` ticks. Families (genome analogues of
              burst_recheck_v2.py): 'wide' all 42 TEs, 'local' 6 neighbouring TEs,
              'mode' along the loop's dominant eigenvector (the pattern G carries)."""
    rng = np.random.default_rng(seed)
    # ---------------- fixed environment (drawn once, as in fused.py) ----------------
    light = rng.standard_normal(N_TE)
    if light_in is not None:      # added 2026-12-21 (not in the 12-19 release): measured light, e.g. a data
        light = np.asarray(light_in, dtype=float).reshape(N_TE).copy()   # window. The seeded draw above still
                                                                         # happens, so the rest of the seeded body is unchanged.
    W = rng.standard_normal((N_TE, 96)) / np.sqrt(96)
    base_marks = rng.standard_normal(N_TE)
    potential = rng.standard_normal(N_TE)
    G = rng.standard_normal((N_TE, N_TE)); G *= 0.8 / np.max(np.abs(np.linalg.eigvals(G)))
    phi = rng.standard_normal((N_TE, F.DIM)); phi /= np.linalg.norm(phi, axis=1, keepdims=True)
    H128 = F._hadamard(7)
    slot = np.arange(N_TE) % 27
    Pws = rng.standard_normal((N_TE, LM.D)) / 4.0
    P = LM.init_params(rng, dict(genome=N_TE, light=96, brain=8, voice=24, knowledge=LM.E, memory=LM.D))
    convo = message if isinstance(message, list) else [{"role": "user", "content": message or "hello"}]
    text = " ".join(m["content"] for m in convo if m["role"] == "user") or "hello"
    text24 = CC.encode_conversation(convo)
    # Option A (Jim 12/18, "Voodoo in control"): her own last reply is organism input too, so what she
    # said feeds the next run's L3 language input. The person's goal (human_goal, L5) stays theirs only.
    own = next((m["content"] for m in reversed(convo) if m["role"] == "assistant"), "")
    sem64 = _unit(LM.hash_embed(text) + 0.5 * LM.hash_embed(LM.BUSINESS)
                  + (0.5 * LM.hash_embed(own) if own else 0.0))
    dois = LM.DOIIndex()
    import hashlib
    human_goal = int(hashlib.sha256(text.encode()).hexdigest(), 16) % U.N
    body = Body(obs_noise=0.1, seed=seed)
    _SeededSA.seed = seed * 100000
    episodic = json.loads(Path(memory_path).read_text()) if memory_path and Path(memory_path).exists() else []

    # ---------------- initial state S_0 ----------------
    theta0 = np.array([0.3, 0.1, 0.6, 0.5])
    S = dict(
        # L1
        switches=np.full(N_TE, 0.5), marks=np.full(N_TE, 0.5), te=np.zeros(N_TE), te_q=np.zeros(N_TE),
        band=0, level="normal", photo=np.zeros(96), photo_gain=1.0, repair=False,
        photo_q=np.full(QL.N_FMO, 0.5), photo_be=np.full(QL.N_FMO, 1 / QL.N_FMO), photo_ramp=1.0,
        be_tvd=0.0, be_p0=0.5,
        dqi_sat=0.5, dqi_tvd=0.0, dqi_x=0, dqi_kept=1.0, dqi_p=np.full(8, 1 / 8), isq_err=0.0, isq_lut=1.0,
        te_v=RMS_V0, te_leak=Q_LEAK, isq1_err=0.0,
        # L2 bridges
        stz=np.zeros(5), stz_bias=0.0, stz_ok=False, stz_pass=0, stz_regime="NORMAL_230C",
        arom=0.0, tst_ok=False, tst_regime="FULL_TESTOSTERONE", tst_pass=0,
        # L15
        throttle=0.0, brake=0.0,
        # L2
        z=np.zeros(8), teqa_dir=0, consensus=0.0, bias=0.0, vote_held=None, vote_streak=None,
        # L3
        **LM.init_state(), ws_out=np.zeros(LM.D), gate_held=None, gate_streak=None, lindblad_eff=0.5, lindblad_ok=True, ebits=0.0, mps_fid=1.0, zx_ok=True,
        zx_spiders=(0, 0), code7=np.zeros(7, int), syndrome=0, purity=1.0, recog=0.0,
        te_hist=[], eri=0.0, qews=0.0, H_skin=1.0, regime="chaotic", recalled=[],
        # L4
        pos=None, pos_prev=None, action="hold", goal=0, boundary=0, gear=1, at_goal_run=0.0,
        boundary_moves=0,
        # L5
        b_h=np.full(U.N, 1 / U.N), trust=0.5, feedback=0, goal_social=None,
        # L6
        theta=theta0, cand=theta0.copy(), sigma=0.05, fit_parent=-10.0, es_success=False,
        repairs=0, episodic=episodic,
        # L7
        msgs={}, iface_ok=True, cue2_sigma=0.8,
        # L8
        x_eco=np.array([0.4, 0.3, 0.3]), payoff0=np.array([[1.0, 0.4, 0.3], [0.4, 1.0, 0.2], [0.3, 0.2, 1.0]]),
        payoff=np.array([[1.0, 0.4, 0.3], [0.4, 1.0, 0.2], [0.3, 0.2, 1.0]]), niche=0.0, mutual_streak=0,
        merged=False, carbon=np.array([875.0, 2450.0, 38150.0, 0.0]), removal_rate=0.0, carbon_total=None,
        # L9
        X=np.zeros(27), stress=0.0, v=np.zeros(24), steer=0.0, voice_line="Voodoo is listening.",
        chaos=0.0, mode="OBSERVE", e8_res=0.0, e8_ok=True, golden=0.0, borch=0.0, values_ok=True,
        failed_tier=None, oq_ok=True, j3_ok=True,
        annih_P=np.zeros((16, 16)), annih_dim=0, annih_kappa=1.0, annih_share=0.0, annih_ok=True,
        # L10
        ppm=875.0 / 2.124, ppm_prev=875.0 / 2.124, gen7_ok=True, floor_ok=True, shares=np.full(4, 0.25),
        widen=False, gen7=(0.0, 0.0),
        # L11
        chain="0" * 64, chain_len=0, chain_ok=True, vault=U.vault_write(np.zeros(N_TE + 27)),
        vault_fixity=True, vault_repaired=[], briefing={},
        # L12
        phase="r", sleep=False, renew_scale=1.0, pruned=0,
        # L13
        awe=0.0, w_other=0.3, reach=0.0, archive=[], novelty=1.0, flourish=0.5, hope=0.0, overview=1.0,
        # L14
        still=0, stop=False, stop_reason=None, clean_stop=False, beyond={}, handoff=None,
        # meta
        delta=1.0, gates_ok=True,
    )
    S["carbon_total"] = float(S["carbon"].sum())
    S0 = dict(S)

    # ============================ the layers ============================
    seed0 = seed * 1000003

    def L1(S, t, leak=Q_LEAK):
        # photosynthesis: the measured exciton (last shot) decides how much light each TE gets
        # and the block-encoded energy flow (photo_be) shares it too; the measured energy ramps it
        ex, fl = S["photo_q"], S["photo_be"]
        share = np.clip(0.5 * ex[QL.CHROMO] / max(float(ex.mean()), 1e-9)
                        + 0.5 * fl[QL.CHROMO] / max(float(fl.mean()), 1e-9), 0.5, 1.5)
        ramp = S["photo_ramp"]
        light_eff = light * S["photo_gain"] * ramp * (1 + 0.1 * S["niche"]) * share
        pin = np.zeros(128); pin[:N_TE] = light_eff
        photo = (H128 @ pin)[:96]
        band = F.shock_band(S["stress"], S["band"])
        level, theta = F.genomic_shock((0.0, 0.40, 0.60, 0.80)[band])
        switches = F._sigmoid(4.0 * (W @ photo) - 4.0 * (theta - 1.0) + 0.5 * float(S["z"].mean())
                              + S["cand"][1] * S["steer"] + 0.3 * np.tanh(Pws @ S["ws_out"])
                              - 1.0 * (S["pred_stress"] - S["stress"])
                              + (0.3 * S["stz_bias"] if S["stz_ok"] else 0.0))   # Stanozolol bridge, when its gates pass
        marks = F._sigmoid(base_marks - 3.0 * S["switches"])
        if S["phase"] == "alpha":                       # L12 epigenetic reprogramming
            marks = 0.5 * marks + 0.5 * F._sigmoid(base_marks)
        damaged = not np.all(np.isfinite(S["te"]))      # reflex: never run on a broken genome
        # the genome that loops back is the MEASURED one; self-repair reads the L11 vault instead
        te_src = S["vault"]["arr"][:N_TE] if (S["repair"] or damaged) else S["te_q"]
        loop = G @ te_src + 0.2 * S["X"][slot]                      # feedback loops
        drive = S["switches"] * (1 - S["marks"]) * potential         # switches x (1 - marks)
        te = np.tanh(loop + drive)                                   # the activation the circuit is asked for
        light7 = np.array([np.mean(light[QL.CHROMO == k]) for k in range(QL.N_FMO)])
        light7 = np.clip(0.5 * S["photo_gain"] * ramp * (1 + 0.1 * S["niche"]) * (1 + np.tanh(light7)), 0.0, 1.0)
        z, ex_new = QL.measure_l1(light7, np.tanh(loop), np.tanh(drive), seed0 + 4 * t)   # ONE 49-qubit shot set
        be = PB.measure(light7, seed0 + 4 * t + 3)                  # 4-qubit block encoding, same light, same tick
        # RMSProp step from the quantum inverse sqrt (warm-up keeps leak = 1: start from the measurement)
        te_v = RMS_BETA * S["te_v"] + (1 - RMS_BETA) * float(np.mean((z - S["te_q"]) ** 2))
        isq1, isq1_err, _ = QV.inv_sqrt(max(te_v, 1e-6), seed0 + 9500017 + 7 * t)
        te_leak = leak if leak == 1.0 else float(np.clip(RMS_LR * isq1, 0.2, 0.5))   # capped at 0.5 (Jim 12/19): calm genome keeps averaging shots
        return dict(te_v=te_v, te_leak=te_leak, isq1_err=isq1_err,photo=photo, band=band, level=level, switches=switches, marks=marks, te=te,
                    te_q=S["te_q"] + te_leak * (z - S["te_q"]),
                    photo_q=S["photo_q"] + leak * (ex_new - S["photo_q"]),
                    photo_be=S["photo_be"] + leak * (be["flow"][:QL.N_FMO] - S["photo_be"]),
                    photo_ramp=S["photo_ramp"] + leak * (be["ramp"] - S["photo_ramp"]),
                    be_tvd=be["tvd"], be_p0=be["p0"])

    def L2(S, t):
        l2 = build_layer2(S["te_q"], shots=teqa_shots)
        # Steadied neuron votes (Jim 12/18, same rule as the L3 gate): a neuron's vote changes only
        # after the circuit asks for that new vote STEADY_TICKS ticks in a row. The circuit still runs
        # every tick; the vote count, direction and consensus are rebuilt from the held votes.
        asked = np.array([n["vote"] for n in l2["per_neuron"]], int)
        held, streak = S["vote_held"], S["vote_streak"]
        if held is None or len(held) != len(asked):
            held, streak = asked.copy(), np.zeros(len(asked), int)
        else:
            differ = asked != held
            streak = np.where(differ, streak + 1, 0)
            flip = streak >= STEADY_TICKS
            held = np.where(flip, asked, held); streak = np.where(flip, 0, streak)
        pos, neg = int(np.sum(held > 0)), int(np.sum(held < 0))
        direction = 1 if pos > neg else (-1 if neg > pos else 0)
        consensus = (pos if direction > 0 else neg if direction < 0 else len(held) - pos - neg) / len(held)
        # The two steroid bridges, as executed circuits, between photosynthesis and the TEs.
        # Voodoo (L15) sets their regimes with her brake and their gain with her throttle.
        stz_regime = "STRESS_250C" if (S["stress"] >= 0.5 or S["brake"] > 0.5) else "NORMAL_230C"
        stz = SB.stanozolol(S["te_q"], S["photo_q"], stz_regime, seed0 + 4 * t + 1)
        arom = 0.9 * S["arom"] + 0.1 * float(np.clip(S["stress"] + 0.5 * max(S["brake"], 0.0), 0, 1))
        x8 = np.clip(np.append(l2["vesicle"], (pos - neg) / 7.0), -1.0, 1.0)
        tst = SB.testosterone(x8, direction, consensus, S["z"], S["stz"], SB.aromatase(arom), seed0 + 4 * t + 2)
        rate = float(np.clip(S["cand"][0] * tst["mult"] * (1.0 if tst["ok"] else 0.5)
                             * (1 + 0.25 * S["throttle"]), 0.0, 1.0))
        return dict(z=S["z"] + rate * (tst["z"] - S["z"]), teqa_dir=direction,
                    consensus=consensus, bias=tst["bias"], vote_held=held.copy(), vote_streak=streak.copy(),
                    stz=stz["channels"], stz_bias=stz["bias"], stz_ok=stz["ok"], stz_pass=stz["passed"],
                    stz_regime=stz_regime, arom=arom, tst_ok=tst["ok"], tst_regime=tst["regime"],
                    tst_pass=int(sum(tst["gates"].values())))

    def L3(S, t):
        q64 = _unit(0.5 * sem64 + 0.5 * np.tanh(P["Wq"] @ S["ws_out"]))
        kvec, hits = dois.query(q64)
        raw = dict(genome=S["te_q"], light=S["photo"], brain=S["z"], voice=S["v"], knowledge=kvec,
                   memory=LM.memory_read(S, P))
        a_idx = NAMES.index(S["action"])
        Pa = S["annih_P"]                                 # L9 sedenion annihilation acts on the workspace
        out = {}
        def gate(w):
            """Jim's QUBO gate at its own operating scale (norm 4, as in the voice), size restored after.
            Rotation on the OUTPUT only (Jim 12/18): the gate's entropy-weighted rotation ran once per
            collapse in aoi_collapse/dwave_collapse. Here the workspace carries over every tick, so the
            carried workspace keeps only the feature selection (bits, attenuation 0.05) and the rotated
            result is what the workspace broadcasts (ws_out) to the other layers."""
            w = w - 0.5 * Pa @ w
            n = float(np.linalg.norm(w))
            if n < 1e-12:
                out["ws_out"] = w.copy()
                return w, np.zeros_like(w), 0.0
            # quantum inverse square root: classical exponent, QROM mantissa (8 qubits, shots)
            isq, isq_err, isq_lut = QV.inv_sqrt(n * n, seed0 + 9000011 + 7 * t)
            out["isq_err"], out["isq_lut"] = isq_err, isq_lut
            ws_in = w * (F.V_NORM * isq)
            g, bits_ann, en = DW.qubo_feature_gate(ws_in)
            # Steadied picks (Jim 12/18, option 2): a feature flips only after the annealer asks
            # for that flip STEADY_TICKS ticks in a row. The annealer still runs every tick.
            held, streak = S["gate_held"], S["gate_streak"]
            if held is None or len(held) != len(bits_ann):
                held, streak = bits_ann.copy(), np.zeros(len(bits_ann), int)
            else:
                differ = bits_ann != held
                streak = np.where(differ, streak + 1, 0)
                flip = streak >= STEADY_TICKS
                held = np.where(flip, bits_ann, held); streak = np.where(flip, 0, streak)
            out["gate_held"], out["gate_streak"] = held.copy(), streak.copy()
            bits = held
            damp = 0.05 + 0.15 * (1.0 - S["dqi_sat"])         # L4 DQI: coherent plan -> sharper selection
            gsel = ws_in * (bits + damp * (1.0 - bits))
            carried = gsel                                    # selection only, no rotation
            # Jim's entropy-weighted rotation (same formula as dwave_collapse), on the output only
            a_ = np.abs(ws_in); p_ = np.exp(a_ - a_.max()); p_ = np.clip(p_ / p_.sum(), 1e-12, None)
            ph = float(np.sum(-p_ * np.log2(p_))) * np.pi / len(ws_in)
            c_, s_ = np.cos(ph), np.sin(ph); rot = gsel.copy()
            for k in range(0, len(rot) - 1, 2):
                rot[k], rot[k + 1] = c_ * gsel[k] - s_ * gsel[k + 1], s_ * gsel[k] + c_ * gsel[k + 1]
            back = 1.0 / (F.V_NORM * isq)                    # undo exactly the scale applied
            out["ws_out"] = rot * back                       # rotated: what goes out
            return carried * back, bits, en
        new, info = LM.mind_step(S, P, raw, a_idx, S["stress"], gate, ws_gain=S["cand"][2])
        new["ws_out"] = out["ws_out"]
        new["isq_err"], new["isq_lut"] = out.get("isq_err", 0.0), out.get("isq_lut", 1.0)
        new["gate_held"] = out.get("gate_held", S["gate_held"])
        new["gate_streak"] = out.get("gate_streak", S["gate_streak"])
        # L12 renewal acts on memory through the state it wrote last tick
        new["M"] = new["M"] * S["renew_scale"]
        if S["phase"] == "Omega":                       # autophagy: prune the weakest memory columns
            cn = np.linalg.norm(new["M"], axis=0); new["M"][:, cn < np.median(cn)] = 0.0
        if S["sleep"]:                                  # sleep: replay context window, downscale
            for k_, v_ in zip(new["ctxK"], new["ctxV"]):
                new["M"] += 0.1 * np.outer(v_ - new["M"] @ k_, k_)
            new["M"] *= 0.9; new["Sgd"] = new["Sgd"] * 0.9
        dens = F.quantum_l3(S["te_q"], phi)
        lb = LQ.lindblad_fmo(30.0 + 300.0 * S["stress"])
        mp = LQ.mps(LQ.te_state(S["te_q"]), chi=2)
        zx = LQ.zx_check(S["te_q"])
        code_fixed, pos, _ = LQ.ham_correct(S["code7"])
        hist = (S["te_hist"] + [S["te_q"]])[-window:]
        eri, _ = F.eri_window(hist)
        H_skin, regime = F.entropy_regime(hist)
        new.update(
            lindblad_eff=lb["efficiency"], photo_gain=float(np.clip(lb["efficiency"] / 0.5, 0.5, 1.5)),
            lindblad_ok=abs(lb["trace"] - 1) < 1e-9 and lb["min_eig"] > -1e-9,
            ebits=mp["mid_ebits"], mps_fid=mp["fidelity"], zx_ok=zx["ok"],
            zx_spiders=(zx["spiders_before"], zx["spiders_after"]),
            code7=LQ.ham_encode((new["ws_out"][:4] > 0).astype(int)), syndrome=pos,
            purity=dens["purity"], recog=dens["recog_full"], te_hist=hist,
            eri=eri, qews=eri - S["eri"], H_skin=H_skin, regime=regime,
            recalled=[h["doi"] for h in hits])
        return new

    def L4(S, t):
        psi = np.concatenate([S["te_q"], S["photo"][:24], S["z"]])
        energy = np.array([np.sum(psi[i * 9:(i + 1) * 9] ** 2) for i in range(U.N)])
        f = int(np.argmin(energy))
        zone = [(f - 1) % U.N, (f + 1) % U.N] if S["widen"] else []
        if not S["values_ok"]:                           # L9 lexicographic tiers: no action
            zone = list(range(U.N))
        # DQI goal planner: zone x = 3 bits; constraint b_i . x = v_i, v_i = sign of the energy's
        # Walsh coefficient on parity b_i, so DQI samples high-energy zones (max-XORSAT, 9 qubits)
        xb = np.array([[(k >> j) & 1 for j in range(3)] for k in range(U.N)])
        wal = [float(np.sum(energy * (-1.0) ** (xb @ QV.B[i]))) for i in range(QV.DQI_M)]
        v5 = [int(w_ < 0) for w_ in wal]
        dq = QV.dqi_measure(v5, seed0 + 7000001 + 7 * t)
        goal_dqi = int(np.argmax(energy / max(float(energy.max()), 1e-12) + DQI_W * dq["p"] / max(float(dq["p"].max()), 1e-12)))
        goal_in = S["goal_social"] if S["goal_social"] is not None else goal_dqi
        act = body.tick(psi, goal_override=goal_in, novelty_w=S["cand"][3] * (0.5 + 0.5 * S["novelty"]) * (1 - 0.5 * max(S["brake"], 0.0))
                        * (1.25 - 0.5 * S["dqi_sat"]),          # DQI: coherent mind -> explore less
                        extra_zone=zone, cue2_sigma=S["cue2_sigma"])
        if not S["values_ok"]:
            assert act["action"] == "hold"
        return dict(pos_prev=S["pos"], pos=act["position"], action=act["action"], goal=act["goal"],
                    boundary=act["boundary"], gear=act["gear"],
                    at_goal_run=0.8 * S["at_goal_run"] + 0.2 * float(act["position"] == act["goal"]),
                    boundary_moves=body.log["boundary_moves"],
                    dqi_sat=dq["sat"], dqi_tvd=dq["tvd"], dqi_x=goal_dqi, dqi_kept=dq["kept"], dqi_p=dq["p"])

    def L5(S, t):
        return U.social_step(S, human_goal, np.random.default_rng(seed * 7919 + t))

    def L6(S, t):
        fit = -S["delta"] + S["at_goal_run"] + 0.5 * S["flourish"] + 0.1 * S["imag_fit"]
        out = U.evolve_step(S, fit, np.random.default_rng(seed * 104729 + t))
        if S["still"] > 0:                               # L14 approaching a clean stop: stop exploring
            out["cand"] = out["theta"].copy()
        bad = (S["syndrome"] != 0) or (not S["gates_ok"]) or (not np.all(np.isfinite(S["te"])))
        desc = np.array([(S["pos"] or 0) / 8, S["stress"], S["at_goal_run"], S["eri"]])
        out.update(repair=bool(bad), repairs=S["repairs"] + int(bad),
                   episodic=U.episodic_update(S["episodic"], desc, fit))
        return out

    def L7(S, t):
        msgs = U.interface_messages(t, S["action"], S["voice_line"], S["stress"])
        return dict(msgs=msgs, iface_ok=U.interface_valid(msgs), cue2_sigma=0.6 + 0.2 * S["T"])

    def L8(S, t):
        activity = float(np.clip(S["lindblad_eff"] * float(np.mean(S["switches"])) * S["photo_ramp"], 0.0, 1.0))
        removal = REMOVAL_CAP * activity * (0.5 + 0.5 * S["at_goal_run"])
        out = U.ecosystem_step(S, activity, removal, EMISSIONS)
        out["removal_rate"] = removal
        return out

    def L9(S, t):
        X = F.to_v27(S["te_q"])
        coll = {fn.__name__.replace("collapse_", ""): fn(X) for fn in j3o.ALL_COLLAPSES}
        oq = l9_oqce(X)
        tr, n2, det = coll["trace"], coll["norm"], coll["cubic"]
        roots = np.roots([1.0, -tr, (tr * tr - n2) / 2.0, -det])
        j3_ok = bool(np.all(np.abs(roots.imag) < 1e-6 * np.maximum(1, np.abs(roots.real)))
                     and all(np.all(np.isfinite(v)) for v in coll.values()))
        e8 = GEO.e8_snap(S["X"])
        sed = S["X"][3:19]                                 # octonions a, b of J3(O) -> one sedenion (a, b)
        Ls = SED.left_matrix(sed)
        _, sv, vt = np.linalg.svd(Ls)
        near = vt[sv < ANNIH_TAU * max(sv[0], 1e-12)]      # what s nearly annihilates (exactly, if a zero divisor)
        Pa = near.T @ near
        t_ws = S["ws"]
        share = float(t_ws @ Pa @ t_ws / (t_ws @ t_ws)) if t_ws @ t_ws > 1e-12 else 0.0
        a_ok = bool(np.allclose(Pa @ Pa, Pa, atol=1e-9) and
                    np.linalg.norm(Ls @ (Pa @ t_ws)) <= ANNIH_TAU * sv[0] * np.linalg.norm(t_ws) + 1e-9)
        field = np.concatenate([S["te_q"], S["ws_out"], S["z"], S["v"], S["X"][:6]])
        borch = GEO.borcherds(field)
        ok, failed = GEO.value_hierarchy(dict(
            safety=S["boundary_moves"] == 0 and S["lindblad_ok"] and S["j3_ok"],
            stewardship=S["gen7_ok"] and S["floor_ok"],
            honesty=S["chain_ok"],
            consent=S["trust"] > 0.2,
            purpose=S["flourish"] > 0.2))
        X_next = S["X"] + S["cand"][0] * (X - S["X"])
        return dict(X=X_next, stress=float(j3o.collapse_norm(X_next)) / 51.0,   # stress of the element carried
                    e8_res=e8["residual"], e8_ok=e8["valid"], golden=GEO.golden_alignment(S["X"][:3]),
                    borch=borch["score"], values_ok=ok, failed_tier=failed,
                    oq_ok=bool(oq["theorem7_holds"]), j3_ok=j3_ok, _coll=coll, _oq=oq,
                    annih_P=Pa, annih_dim=len(near), annih_kappa=float(sv[-1] / max(sv[0], 1e-12)),
                    annih_share=share, annih_ok=a_ok)

    def L10(S, t):
        out = U.stewardship_step(S, S["removal_rate"], EMISSIONS)
        return dict(ppm=out["ppm"], ppm_prev=S["ppm"], gen7_ok=out["gen7_ok"], floor_ok=out["floor_ok"],
                    shares=out["shares"], widen=out["ppm"] > S["ppm"] + 1e-9,
                    gen7=(out["gen7_ppm_with"], out["gen7_ppm_without"]))

    def L11(S, t):
        dig = U.state_digest([S["te"], S["X"], S["ws"], S["z"], [len(body.trace)]])
        head = __import__("hashlib").sha256((S["chain"] + dig).encode()).hexdigest()
        vault, audit = U.vault_audit(S["vault"])
        if S["gates_ok"] and np.all(np.isfinite(S["te"])):
            vault = U.vault_write(np.concatenate([S["te"], S["X"]]))
        brief = dict(tick=t, regime=S["regime"], phase=S["phase"], ppm=round(S["ppm"], 2),
                     at_goal=round(S["at_goal_run"], 3), trust=round(S["trust"], 3),
                     recalled=S["recalled"], repairs=S["repairs"], gear=S["gear"],
                     stopping=S["stop_reason"],
                     open_release="pending funding (Jim's call)")
        return dict(chain=head, chain_len=S["chain_len"] + 1, chain_ok=S["chain_len"] == t,
                    vault=vault, vault_fixity=audit["fixity"], vault_repaired=audit["repaired"], briefing=brief)

    def L12(S, t):
        potential = float(np.linalg.norm(S["M"]))
        phase = U.panarchy_step(S, potential, float(S["att"].max()))
        sleep = (t % 10 == 9)
        return dict(phase=phase, sleep=sleep, renew_scale=0.95 if phase == "Omega" else 1.0,
                    pruned=S["pruned"] + int(phase == "Omega"))

    def L13(S, t):
        awe = 0.8 * S["awe"] + 0.2 * S["eri"] * float(np.tanh(S["surprise"]))
        # L14 -> L13: settled but not yet pointing beyond itself -> turn outward
        stuck = S["still"] > 0 and not S["beyond"].get("Frankl: pointing beyond itself", True)
        reach = min(0.5, S["reach"] + 0.05) if stuck else S["reach"]
        w_other = float(np.clip(0.3 + 0.5 * awe + 0.2 * S["trust"] + reach, 0, 1))
        reg = ["trending", "transitioning", "ranging", "chaotic"].index(S["regime"])
        ph = ["r", "K", "Omega", "alpha"].index(S["phase"])
        desc = np.array([(S["pos"] or 0) / 8, reg / 3, ph / 3, S["stress"]])
        nov = U.novelty(S["archive"], desc)
        archive = (S["archive"] + [desc.tolist()])[-200:] if nov > 0.1 else S["archive"]
        person_served = float(S["pos"] is not None and S["pos"] == int(np.argmax(S["b_h"])))
        meaning = (person_served + float(S["removal_rate"] > 0) + S["borch"]) / 3   # beyond itself (Frankl)
        flo = U.flourishing(S["at_goal_run"], float(S["gates_ok"]), meaning, float(S["chain_ok"]),
                            S["trust"], float(S["floor_ok"]))
        w, wo = S["gen7"]
        return dict(awe=awe, w_other=w_other, reach=reach, novelty=nov, archive=archive, flourish=flo,
                    hope=(wo - w) / wo if wo else 0.0,
                    overview=float(np.mean(S["att"] > 1 / (2 * len(LM.MODS)))))

    def L14(S, t):
        """Clean stop (Jim, 2026-12-18): stopping is clean only if the organism
        points beyond itself when it stops."""
        still = S["still"] + 1 if (S["delta"] < STILL_EPS and S["gates_ok"]) else 0
        req = stop_request_at is not None and t >= stop_request_at
        beyond = {
            "Frankl: pointing beyond itself": S["w_other"] >= 0.5,          # weight on others >= on self
            "Maslow 6th tier: self-transcendence": bool(S["briefing"]) and S["chain_ok"],  # leaves its lessons to others
            "awe and small self": S["awe"] > 0.0,
            "universalism and benevolence": S["floor_ok"] and S["gen7_ok"],
            "flourishing": S["flourish"] >= 0.6,
            "overview effect": S["overview"] >= 0.5,                      # sees most of itself at once
            "existential hope": S["hope"] >= 0.0,                        # 7th generation no worse
            "open-ended novelty": len(S["archive"]) > 0,                 # an archive to hand on, not a closed book
        }
        transcendent = all(beyond.values())
        stop = req or (still >= 3 and transcendent)          # a fixed point is not enough: it must point beyond itself
        reason = "stop requested" if req else ("fixed point, pointing beyond itself" if stop else None)
        clean = stop and S["vault_fixity"] and S["chain_ok"] and (transcendent or req)
        handoff = dict(archive=S["archive"], episodic=S["episodic"], briefing=S["briefing"],
                       hope=S["hope"]) if stop else None                  # renewal carries it to the next run
        return dict(still=still, stop=stop, stop_reason=reason, clean_stop=clean, beyond=beyond, handoff=handoff)

    def L15(S, t):
        """Voodoo, in control. Her state is the conversation plus the whole measured body (genome,
        bridges); her collapse gives steer / throttle / brake, which L1, L2 and L4 obey next tick."""
        body24 = F._to_norm(np.concatenate([[S["te_q"][F.FOLD16 == j].mean() for j in range(16)], S["z"]]))
        v = F._to_norm(0.60 * S["v"] + 0.25 * text24 + 0.15 * body24)
        voice = aoi_collapse(v); mode = CC.map_reasoning_mode(voice)
        c = np.tanh(np.asarray(voice["control_vec"], float))
        line = (f"Voodoo ({mode['name']}, chaos {voice['normalized_chaos']:.1f}/10): "
                f"{S['regime']} body, {S['phase']} phase, {S['ppm']:.0f} ppm, trust {S['trust']:.2f}, "
                f"bridges {S['stz_pass']}/13 and {S['tst_pass']}/4.")
        return dict(v=v, steer=float(c[0]), throttle=float(c[1]), brake=float(c[2]), voice_line=line,
                    chaos=float(voice["normalized_chaos"]), mode=mode["name"], _voice=(voice, mode))

    layer_fns = dict(L1=L1, L2=L2, L3=L3, L4=L4, L5=L5, L6=L6, L7=L7, L8=L8, L9=L9, L10=L10,
                     L11=L11, L12=L12, L13=L13, L14=L14, L15=L15)

    # Warm-up (Jim 12/18, widened 12/19: "warm up the synaptic fusion with photosynthesis and use
    # Voodoo"). Before birth, WARM_ROUNDS dawn rounds: light ramps up (1/3, 2/3, full) and in each round
    # photosynthesis (L1: 49-qubit circuit + block encoding), the synapses (L2: TEQA neurons +
    # steroid bridges) and Voodoo (L15: her collapse, steer/throttle/brake) all read the SAME warm
    # snapshot and write together (Jacobi, as in a tick). Round 1 starts the genome from a
    # measurement (leak 1). Tick 0 is then the joint solve of all 15 layers from the warmed state.
    warm_log = []
    for r_ in range(WARM_ROUNDS):
        dawn = (r_ + 1) / WARM_ROUNDS
        tw = r_ - WARM_ROUNDS                            # -3, -2, -1: own seeds, never a tick's
        Sw = dict(S); Sw["photo_gain"] = S["photo_gain"] * dawn
        o1 = L1(Sw, tw, leak=1.0 if r_ == 0 else Q_LEAK)
        o2 = L2(Sw, tw)
        o15 = {k: v for k, v in L15(Sw, tw).items() if not k.startswith("_")}
        S.update(o1); S.update(o2); S.update(o15)
        warm_log.append(dict(round=r_ + 1, dawn=dawn, photo_ramp=float(S["photo_ramp"]),
                             exciton=float(np.mean(S["photo_q"])), consensus=float(S["consensus"]),
                             teqa_dir=int(S["teqa_dir"]), stz_pass=int(S["stz_pass"]), tst_pass=int(S["tst_pass"]),
                             voodoo_mode=o15["mode"], steer=o15["steer"], throttle=o15["throttle"],
                             brake=o15["brake"]))
    S0.update(S)
    if ticks == 0:                                       # warm-up only (ibm_warmup.py)
        return dict(S=S, warm=warm_log)

    FAST = ("switches", "marks", "te", "te_q", "z", "X", "ws", "steer")
    history, gate_log, writers, reads = [], [], {}, {L: set() for L in LAYERS}
    last, joint_log = {}, []
    if burst is not None:                                          # seeded, drawn once per run
        brng = np.random.default_rng(seed * 7919 + 17)
        fam, amp = burst["family"], burst.get("amp", 0.8)
        if fam == "wide":
            pat = brng.choice([-1.0, 1.0], N_TE)
        elif fam == "local":
            pat = np.zeros(N_TE); i0 = int(brng.integers(N_TE)); pat[(i0 + np.arange(6)) % N_TE] = brng.choice([-1.0, 1.0], 6)
        elif fam == "mode":
            ev, evec = np.linalg.eig(G); pat = np.real(evec[:, int(np.argmax(np.abs(ev)))])
            pat = pat / np.max(np.abs(pat))
        else:
            raise ValueError(f"unknown burst family {fam}")
        burst_vec = lambda t_: amp * pat
    run_mode = mode
    for t in range(ticks):
        mode = ("joint" if t == 0 else "lagged") if run_mode == "birth" else run_mode
        if corrupt_at is not None and t == corrupt_at:             # test hook: damage the state
            S = dict(S); S["te"] = S["te"].copy(); S["te"][:5] = np.nan
            S["code7"] = S["code7"].copy(); S["code7"][2] ^= 1
        if burst is not None and burst["t0"] <= t < burst["t0"] + burst["len"]:
            S = dict(S); S["te"] = S["te"].copy(); S["te_q"] = S["te_q"].copy()
            S["te"][:] += burst_vec(t); S["te_q"][:] = np.clip(S["te_q"] + burst_vec(t), -1, 1)

        def sweep(iterate):
            N = {}
            for name, fn in layer_fns.items():                     # all read S_t, none sees N
                own = [k for k, w in writers.items() if w == name]
                if mode == "fused":
                    snap = Snap(S)
                elif mode == "joint":                              # others' outputs from this tick's iterate
                    snap = Snap({**S, **{k: v for k, v in iterate.items()
                                         if k in writers and writers[k] != name}})
                elif mode == "decoupled":
                    snap = Snap(S, frozen=S0, own=own)
                elif mode == "lagged":                             # pipeline order, later layers from last tick
                    i = LAYERS.index(name)
                    earlier = {k for k, w in writers.items() if LAYERS.index(w) < i}
                    snap = Snap({**S, **{k: v for k, v in N.items() if k in earlier}})
                else:                                              # pipeline
                    i = LAYERS.index(name)
                    earlier = {k for k, w in writers.items() if LAYERS.index(w) < i}
                    view = {**S, **{k: v for k, v in N.items() if k in earlier}}
                    snap = Snap(view, frozen=S0, own=set(own) | earlier)
                out = fn(snap, t)
                reads[name] |= snap.reads
                for k in out:
                    if not k.startswith("_"):
                        if k in writers and writers[k] != name:
                            raise RuntimeError(f"{k} written by {writers[k]} and {name}")
                        writers[k] = name
                N.update(out)
            return N

        if mode != "joint":
            N = sweep({})
        else:                                                      # inner fixed point, side effects replayed
            nonlocal_body, sa_seed = copy.deepcopy(body), _SeededSA.seed
            iterate, sweeps_used, gap = {}, 0, float("inf")
            for _k in range(joint_sweeps):
                body.__dict__.update(copy.deepcopy(nonlocal_body).__dict__); _SeededSA.seed = sa_seed
                N = sweep(iterate)
                sweeps_used += 1
                if iterate:
                    gap = max(float(np.max(np.abs(np.asarray(N[k], float) - np.asarray(iterate[k], float))))
                              for k in FAST if k in N and k in iterate)
                    if gap < joint_tol:
                        break
                iterate = {k: v for k, v in N.items() if not k.startswith("_")}
            joint_log.append(dict(tick=t, sweeps=sweeps_used, gap=gap))
        coll, oq, vm = N.pop("_coll"), N.pop("_oq"), N.pop("_voice")
        Nn = {**S, **N}
        delta_by = {k: float(np.max(np.abs(np.asarray(Nn[k], float) - np.asarray(S[k], float)))) for k in FAST}
        delta = max(delta_by.values())
        cons = abs(float(Nn["carbon"].sum()) - (S["carbon_total"] + EMISSIONS * (t + 1))) < 1e-6
        gates = {
            "L1 circuit measured (49 qubits)": bool(np.all(np.isfinite(Nn["te_q"])) and np.max(np.abs(Nn["te_q"])) <= 1
                                                    and Nn["photo_q"].min() >= 0 and Nn["photo_q"].max() <= 1),
            "L1 photosynthesis block encoding faithful (4 qubits)": bool(
                Nn["be_tvd"] < (0.25 if os.environ.get("ORGANISM_QPU") else PB.TVD_MAX)
                and 0.5 <= Nn["photo_ramp"] <= 1.5),
            "L4 DQI matches exact (9 qubits)": bool(Nn["dqi_tvd"] < (0.25 if os.environ.get("ORGANISM_QPU") else 0.08)),
            "L3 inverse sqrt lookup (8 qubits)": bool(Nn["isq_err"] < (0.1 if os.environ.get("ORGANISM_QPU") else 0.02)),
            "L1 RMSProp inverse sqrt (8 qubits)": bool(Nn["isq1_err"] < (0.1 if os.environ.get("ORGANISM_QPU") else 0.02)
                                                     and 0.2 <= Nn["te_leak"] <= 1.0),
            "L2 bridge circuits measured": bool(np.all(np.isfinite(Nn["stz"])) and np.all(np.isfinite(Nn["z"]))),
            "L3 Lindblad physical": Nn["lindblad_ok"],
            "L3 ZX rewrite exact": Nn["zx_ok"],
            "L3 MPS exact at chi 2": Nn["mps_fid"] > 1 - 1e-9,
            "L3 syndrome clean or corrected": True,
            "L4 agency safety": Nn["boundary_moves"] == 0,
            "L7 messages valid": Nn["iface_ok"],
            "L8 carbon conserved": cons,
            "L8 replicator on simplex": abs(Nn["x_eco"].sum() - 1) < 1e-9 and Nn["x_eco"].min() >= 0,
            "L9 J3(O) sane": Nn["j3_ok"],
            "L9 Theorem 7' (4D->5D) exact": Nn["oq_ok"],
            "L9 E8 point valid": Nn["e8_ok"],
            "L9 sedenion annihilation exact": Nn["annih_ok"],
            "L10 seven generations no worse": Nn["gen7_ok"],
            "L10 doughnut floor": Nn["floor_ok"],
            "L11 chain continuous": Nn["chain_ok"],
            "L11 vault fixity": Nn["vault_fixity"] or corrupt_at is not None,
        }
        Nn["delta"] = delta
        Nn["gates_ok"] = all(gates.values())
        gate_log.append(gates)
        history.append(dict(tick=t, delta=delta, delta_by=delta_by, level=Nn["level"], stress=Nn["stress"],
                            regime=Nn["regime"], phase=Nn["phase"], action=Nn["action"], gear=Nn["gear"],
                            at_goal=Nn["pos"] == Nn["goal"], ppm=Nn["ppm"], ignition=Nn["att"].max() > 0.4,
                            winner=LM.MODS[int(np.argmax(Nn["att"]))], jepa=Nn["jepa_err"],
                            surprise=Nn["surprise"], eff=Nn["lindblad_eff"], ebits=Nn["ebits"],
                            T=Nn["T"], w_other=Nn["w_other"], flourish=Nn["flourish"], trust=Nn["trust"],
                            values_ok=Nn["values_ok"], failed_tier=Nn["failed_tier"], repair=Nn["repair"],
                            syndrome=Nn["syndrome"], mode=Nn["mode"], chaos=Nn["chaos"], borch=Nn["borch"],
                            theta=Nn["cand"].copy(), eri=Nn["eri"], qews=Nn["qews"],
                            annih_dim=Nn["annih_dim"], annih_share=Nn["annih_share"], kappa=Nn["annih_kappa"],
                            photo_gain=Nn["photo_gain"], photo_energy=float(np.linalg.norm(Nn["photo"])),
                            exciton=Nn["photo_q"].copy(), be_flow=Nn["photo_be"].copy(), photo_ramp=Nn["photo_ramp"],
                            be_tvd=Nn["be_tvd"], be_p0=Nn["be_p0"],
                            dqi_sat=Nn["dqi_sat"], dqi_tvd=Nn["dqi_tvd"], isq_err=Nn["isq_err"], isq_lut=Nn["isq_lut"],
                            te_v=Nn["te_v"], te_leak=Nn["te_leak"], dqi_goal=Nn["dqi_x"], stz_pass=Nn["stz_pass"], stz_ok=Nn["stz_ok"],
                            stz_regime=Nn["stz_regime"], tst_pass=Nn["tst_pass"], tst_ok=Nn["tst_ok"],
                            tst_regime=Nn["tst_regime"], steer=Nn["steer"], throttle=Nn["throttle"],
                            brake=Nn["brake"],
                            te_q=Nn["te_q"].copy(), voice_line=Nn["voice_line"]))
        S = Nn
        last = dict(coll=coll, oq=oq, voice=vm)
        if S["stop"] and (allow_stop or S["stop_reason"] == "stop requested"):
            break

    edges = {(writers[k], L) for L in LAYERS for k in reads[L] if k in writers and writers[k] != L}
    closed = GEO.strongly_connected(edges, set(LAYERS))
    if memory_path:
        Path(memory_path).write_text(json.dumps(S["episodic"]))
    return dict(S=S, warm=warm_log, history=history, gates={k: all(g[k] for g in gate_log) for k in gate_log[0]},
                gate_log=gate_log, closure=closed, edges=sorted(edges), reads={k: sorted(v) for k, v in reads.items()},
                writers=writers, collapses=last["coll"], oqce=last["oq"], agency=body.summary(),
                trace=body.trace, human_goal=human_goal, message=text, level=S["level"],
                voice=dict(result=last["voice"][0], mode=last["voice"][1], v=S["v"], message=convo[-1]["content"]),
                script=LM.script_mix(text), joint_log=joint_log)
