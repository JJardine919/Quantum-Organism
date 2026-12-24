> Note (19 December 2026): this is the per-layer specification of version 2026-12-18.2 (14 layers). For what changed since, see ARCHITECTURE.md; the current code is organism14.py.

# The 14-layer organism — build specification

Lattice24 (James Jardine). Build of 18 December 2026.

## Environment

- Python 3.12, Linux.
- numpy 2.5.5, scipy (via qiskit), qiskit 2.6.3, qiskit-aer 0.18.4,
  dwave-samplers (local simulated annealer; no D-Wave account or token used).
- Entry point: `voodoo_cli.py` (installed as the command `organism`).

```
organism run [message] [--seed N] [--ticks N] [--show-ticks]   one calculation, all 14 layers
organism chat [--speak]                                        conversation as the environment
organism check [--quick]                                       verification suite
organism edge [--seeds N]                                      fused vs pipeline, paired per seed
```

## Layer specification

Every layer is a pure function of S_t; the math below is what each computes.

**L1 Perception** (`organism14.py`, `fused.py`, `genome_lab.py`)
Photosynthesis: light (42) through a 128-point Hadamard transform, 96D
cross-section; gain = L3 FMO transfer efficiency / 0.5 x (1 + 0.1 niche).
Regulatory switches: sigmoid(4 W.photo − 4(θ − 1) + 0.5 brain bias + steer +
0.3 tanh(P ws_out) − (Dreamer stress − stress)); θ from Big J's genomic-shock
rule with a ±0.03 hysteresis band around stress 0.30 / 0.50 / 0.70.
Epigenetic marks: sigmoid(base − 3 switches), reprogrammed halfway to base in
the panarchy α phase. Feedback loops / 42 TEs: te = tanh(G te + switches
(1 − marks) potential + 0.2 X[i mod 27]), spectral radius of G 0.8. TEs read on
the Lattice24 Genome Lab 42-qubit circuit (RY, H, 20 biology CX edges), exact
⟨Z⟩ by the Heisenberg picture (matches 20,000-shot Aer within shot noise).
Reflex: a non-finite genome is rebuilt from the L11 vault before use.

**L2 Vesicle / neural** (`layer2.py`, `bridge.py`, TEQA v3.2 — restricted)
TEQA v3.2 33-qubit circuit, 7 neurons; vesicle = per-neuron vote margins.
Steadied votes (same rule as the L3 gate, 18 Dec): a neuron's vote changes only
after the circuit asks for the new vote 2 ticks in a row (STEADY_TICKS = 2); the
circuit still runs every tick and the count, direction and consensus come from
the held votes. This stopped seed 8's genome, which sat on a vote threshold,
from flipping z[7] every tick; clean stop went from 9/10 to 10/10 seeds.
Bridge: 8 values angle-encoded, ⟨Z⟩ = sin(πx/2); brain state z moves leakily.

**L3 Integration + quantum** (`l3_mind.py`, `l3_quantum.py`)
- Six modalities (genome, light, brain, voice, knowledge, memory) -> 16D keys.
- Attention: softmax((key·ws)/4 + 2 salience) / T; global workspace with
  ignition above 0.4.
- Jim's D-Wave QUBO feature gate (`dwave_collapse.py`, Zenodo 21712743) at its
  own scale (norm 4), local annealer, seeded. The carried workspace keeps the
  feature selection; the gate's entropy-weighted rotation is applied to the
  workspace's output only (ws_out). Steadied: a feature switches only after the gate has
  picked the new choice on consecutive ticks (Jim's choice 2, 18 Dec).
- Sedenion annihilation removes half of the directions L9 finds annihilated.
- V-JEPA objective: predictor of the next latent, normalised LMS.
- DreamerV3-style RSSM on symlog targets, decoder trained online, 3-step
  imagination -> predicted stress (to L1) and imagined drift (to L6).
- Titans memory: M ← (1 − α)M + S, S ← 0.9S − 0.1∇‖Mk − v‖², α gated by surprise.
- ATLAS Omega rule over an 8-pair window, features [k, k⊙k]; gated delta rule
  S ← 0.95 S(I − 0.5kkᵀ) + 0.5vkᵀ.
- Calibration: T follows JEPA error over its running mean, clipped [0.5, 2].
- Language: character-trigram hashing over NFKC Unicode (any script, no
  translation model). Knowledge: 143 Lattice24 Zenodo titles queried each tick
  (restricted records by title only). Business context embedded once.
- Density matrix of the TE ensemble, Schumacher compression (99%), pretty-good
  measurement recognition.
- Lindblad: 7-site FMO (Adolphs & Renger 2006 Hamiltonian), pure dephasing
  30 + 300·stress cm⁻¹, sink at site 3 (1 ps⁻¹), loss 1 ns⁻¹, 5 ps; transfer
  efficiency peaks at intermediate dephasing (noise-assisted transport).
- 10-qubit state from the TEs -> MPS by SVD (χ = 2 exact), entanglement at the
  middle cut in ebits = binding.
- ZX: 4-qubit slice as a ZX diagram, colour change, spider fusion, identity
  removal, self-loops; contracted and compared with the circuit matrix.
- Hamming [7,4] code on workspace sign bits, syndromes every tick.
- Skin: Entanglement Risk Index over 8 ticks (√softmax amplitudes), entropy regime.

**L4 Agency** (`agency.py`)
Active inference (G = risk + ambiguity − novelty), depth-3 fan-out over every
tool sequence, tool registry with one deliberately wrong prior, look-before-leap
(belief ≥ 0.95), 3 identical looks after a surprise, confirmed self-correction
with Dirichlet learning, skill library, gears 0–4 (2 confirmed predictions shift
up, a miss shifts down), Reflexion (a miss bans that tool from that state for 5
ticks), ReAct trace, lexicographic boundary veto with a margin for unproven
tools; L10 widens the margin while CO₂ is rising; L9 value tiers can force hold.
Second position sensor from L7 multiplies the likelihood.

**L5 Social / ethical** (`upper.py`)
Bayesian inverse planning of the person's hidden goal from ±feedback (10%
noise); goal adopted only when the posterior exceeds 0.7 − 0.2·care-for-others,
otherwise defer; trust = running accuracy of predicted feedback.

**L6 Evolution** — (1+1) evolution strategy with the 1/5th rule on four
couplings (leak, steer, workspace gain, novelty weight); fitness = −change +
at-goal + 0.5 flourishing + 0.1 imagined drift; exploration stops near a
fixed point. Self-repair flag from syndromes, failed gates or non-finite state.
Episodic memory: top 32 states by fitness (optionally saved to disk).

**L7 Interface** — Bayesian cue combination (σ = 0.6 + 0.2T). Messages built
and validated each tick in MCP (JSON-RPC 2.0 notification), A2A (status
update), ROS 2 geometry_msgs/Twist, OpenAI Realtime (response.create), Gemini
Live (clientContent) and CLI form. Nothing is sent.

**L8 Ecosystem** — replicator dynamics (organism, peers, microbes) with
co-evolving payoffs; niche R built by activity, R raises mutualism;
symbiogenesis when two-way mutualism exceeds 0.6 for 3 ticks; 3-box carbon
model (atmosphere 875, land 2450, ocean 38150 GtC; 1 tick = 1 year; sinks
~2.5 + 2.5 GtC/yr; emissions 10 GtC/yr flat; removal ≤ 4 GtC/yr × activity),
mass-conserving.

**L9 Purpose / geometry** (`j3o.py` — Big J, restricted; `oqce_l9.py`,
`geometry_l9.py`, `sedenion_annihilation.py`, voice modules)
TEs fold onto J3(O) (TE i ↔ slot i mod 27); all eight collapse maps; stress =
J3(O) norm of the carried element / 51. OQCE Theorem 7′ (4D → 5D) checked
exactly per pair; octonion log lens. Sidonian (sedenion) annihilation:
octonions a, b form a sedenion s; directions where L_s gains < 25% of its
largest gain are removed from the workspace. E8 nearest point (Conway–Sloane)
of each octonion × 4; golden-ratio (icosahedral) alignment of the diagonal;
Jim's Borcherds spectral gate on the 96D fused field. Lexicographic values:
safety > stewardship > honesty > consent > purpose > efficiency. Voodoo's
voice: 24D state, 0.60 self + 0.25 conversation + 0.15 body, octonion
collapse, reasoning mode, steer to L1.

**L10 Stewardship** — 350 ppm ceiling; seven generations (175-year projection
with vs without the organism, must be no worse); doughnut floor (four shares,
each ≥ 0.15 by construction, the rest split by care for others); fiduciary
checks.

**L11 Legacy** — SHA-256 hash chain of every tick; vault in three encodings
(array, zlib, base64) with fixity hashes and majority (LOCKSS) repair; successor
briefing every tick; open release marked pending.

**L12 Renewal** — panarchy r → K → Ω → α from memory potential and attention
focus; autophagy prunes the weaker half of memory in Ω; sleep every 10 ticks
(replay the context window, downscale 0.9); epigenetic reprogramming to L1.

**L13 Transcendence** — awe = vastness (ERI) × accommodation (surprise);
care for others = 0.3 + 0.5 awe + 0.2 trust + reach, where reach grows when
L14 finds the organism settled but not yet pointing beyond itself; novelty
archive (k-NN distance); flourishing over VanderWeele's six domains; hope =
seven-generation improvement.

**L14 Clean stop** — stops at a fixed point (every fast variable changes
< 0.05 for 3 ticks with all gates passing) only when it points beyond itself:
care for others ≥ 0.5 (Frankl), lessons left for others (Maslow's sixth tier),
awe recorded, floor and seven generations kept (universalism, benevolence),
flourishing ≥ 0.6, overview ≥ 0.5, hope ≥ 0, a novelty archive handed on.
A stop request is honoured at once. Clean also requires vault fixity and an
unbroken chain. Hand-off carries the archive, memory and briefing to renewal.

## What is not here

Trained models (V-JEPA 2, DreamerV3, Titans, ATLAS, SeamlessM4T) and live
connections (MCP, A2A, ROS 2, Gemini Live, OpenAI Realtime) are represented by
their core update rules or wire formats, not the models or services. Moonshine
grading is not used (its own correction, Zenodo 21941400, measures 17%
held-out false positives). D-Wave runs on the local simulated annealer only.

Big J source (`genome_lab.py`, `j3o.py`, `teqa_wiring/bigj_quantum_te.py`) is
withheld from this version, so the code does not run as shipped; the organism
imports it every tick. Access on request.
