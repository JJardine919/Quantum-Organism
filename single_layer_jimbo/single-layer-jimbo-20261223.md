# Single-layer Jimbo — 2026-12-23

Honest label: **scaffold, never a verified organism.** Placeholder
coefficients named `PLACEHOLDER_*`, quantum-form math simulated
classically on CPU, no quantum advantage, no LLM, no carbon credit.
Code: `~/workspace/jimbo/single_layer_jimbo.py` (new file;
`single_layer.py` untouched). Zip:
`~/workspace/proactivity/single-layer-jimbo-20261223.zip`.

Exact command:
```
cd ~/workspace/jimbo && python3 single_layer_jimbo.py --self-test --slots ~/workspace/proactivity/slots-stream-20261222.csv
```
Dials free: `--gain neurons=0` (repeatable) or `JIMBO_GAIN_NEURONS=0`;
`--gate-fidelity`, `--lam`, `--seed`. Also `--benchmarks`, `--csv`,
`--text`.

## Design (James's direction, 2026-12-23)
ONE perception layer, everything fused in one simultaneous calculation
per 256-reading window. No layer 2. Every socket reads the same t0
snapshot; no socket reads another socket's output; one fused sum, then
readout.

- **Underneath transposable elements: switches, marks, feedback
  loops** — the three James corrected Muse on Dec 23. These were never
  in his earlier calculation; newly added today at his direction,
  equations shown, not claimed wired-in from biology.
- **Transposable elements fused to the steroid bridge** (his Dec 23
  correction): 11 TE rings + 5 photosynthesis nitrogens = 16 bridge
  units, harness encoding `x -> RY(pi/2*(1-x))`
  (`steroid_bridges.py`, record 25416266), one evolution, one readout.
- **Synaptic fusion + photosynthesis** fused in the same pass, before
  readout. **Neurons** are elements in the single layer (27 LIF units).
- Python harness inventoried: `~/workspace/zenodo-harness-20261223/`,
  351 .py / 331 distinct. Math families found (distinct files):
  quantum 179, neurons 104, gate 99, TEQA 48, mosaic 40, Jordan J3(O)
  31, octonion 29, entropy 24, synaptic 17, chaos 14, photosynthesis
  12, transposable 10, carbon 10, Fano 9, sedenion 9, Hadamard 7,
  Pauli 6, Leech 4. Usable ones wired in as sockets below; each live
  socket has a named free gain dial, dial test (gain 0 changes readout)
  and direction test (correction not parallel to state, |cos| < 0.99).

## Equations (every one, as in code)
```
f_i = (mean(segment_i) - median(w)) / (1.4826*MAD(w) + eps), i=0..26
v27 = tanh(f);  S0 = clip(v27 + lam*(S_prev - v27), -1, 1)     [snapshot]
gate: r1 = lag-1 autocorr; peak = max FFT power / total FFT power
      score = 0.6*|r1| + 0.4*min(1, 8*peak); RUN iff score >= fidelity (0.35)
conf = sigmoid(PLACEHOLDER_CONF_SCALE * (mean|f| - 0.5))
S1 = clip(S0 + sum_k gain_k * conf_k * C_k, -1, 1)             [one sum]
intent = sigmoid(PLACEHOLDER_INTENT_SCALE * mean(S1)); S_prev <- S1

switches (NEW): switch_i = 1 if |f_i| > PLACEHOLDER_SWITCH_THRESHOLD else 0
  C = coeff * (switch*tanh(roll(f,-1)) - (1-switch)*tanh(roll(f,1)))
marks (NEW): mark <- PLACEHOLDER_MARK_DECAY*mark + (1-decay)*tanh(f)
  C = coeff * (mark - tanh(f))
feedback_loops (NEW): x0 = carry;
  x <- clip(x + PLACEHOLDER_LOOP_GAIN*tanh(roll(x,1)-tanh(f)), -1, 1) x8
  C = coeff * (x_final - x0); carry <- x_final
te_steroid_bridge: te_j = tanh(PLACEHOLDER_TE_SCALE*mean(S0 slice j)), j=0..10
  nit_j = clip(2*fold(ramp vector,5)_j - 1, -1, 1), j=0..4
  x = [te, nit]; b_j = sin(pi*x_j/2)            [<Z>, harness encoding]
  b'_j = b_j + sin(PLACEHOLDER_BRIDGE_ANGLE)*(b_{j+1}-b_{j-1})/2
  C_i = coeff * tanh(b'_{i mod 16} - S0_i)
neurons (LIF): V_i <- PLACEHOLDER_NEURON_LEAK*V_i + 0.35*I_i(t);
  spike at V_i >= PLACEHOLDER_NEURON_THRESHOLD, V_i = 0
  rate_i = spikes_i/segment_len; C_i = coeff*tanh(8*rate_i - tanh(f_{i-1}))
photosynthesis: ramp = tanh(mean|w-med|/MAD)
  C = coeff * (ramp*roll(S0,3) - S0)/2         [same pass, before readout]
synaptic_fusion: vote_long = 0.6*genome_long + 0.4*neural_long (genome =
  bridge readout, neural = neuron rates); margin likewise;
  C = coeff * (margin*roll(S0,5) - 0.5*S0)     [same pass]
octonion_shadow: associator (ab)c-a(bc), commutator ab-ba, jordan ab+ba
  on S0 thirds, Cayley/Fano table in code; C = coeff*tanh(basis)
j3o_collapse: trace, norm, cubic, peirce diag scalars;
  C = coeff*tanh(jbasis - roll(S0,9))
genomic_mosaic: X <- clip(X + PLACEHOLDER_MOSAIC_RATE*((v27-X)
  + 0.2*tanh(PLACEHOLDER_TE_SCALE*(roll(X,1)-0.5))), -1, 1) x30; C = X-S0
entropy_transponders: histogram entropy per window third;
  C = coeff*tanh(ent[i mod 3] - roll(S0,2))
fano_chain: triples (1,2,4)(2,3,5)(3,4,6)(4,5,7)(5,6,1)(6,7,2)(7,1,3),
  S0_i*S0_j into slot k (+8, +16); C = coeff*tanh(fano - S0)
pauli_pg52: 63 points, sector signs sign(S0_i*S0_{7i mod 27});
  C = coeff*tanh(sector means - 0.5*S0)
carbon_fold: zz = (f-mu)/sd, mu/sd from PAST run windows only,
  updated after use (no lookahead); C = coeff*tanh(zz - f)
frequency_spectrum: 34 log-power FFT numbers -> 27, standardised;
  C = coeff*tanh(freq27 - S0)
chaos_lyapunov: chaos = mean(log1p(|diff(diff w)|/(|diff w|+eps)));
  C = coeff*tanh(chaos*roll(S0,7) - S0)
quantum_form: 32-dim statevector, Ry(theta_q), theta_q = S0[q]/27,
  CZ-style phase, Lindblad-style damping, renormalise; C from Born
  probabilities centred + pair correlations <Z0 Zq> folded in
abstain gate (readout gate, not a socket): softmax over
  [vote_long, vote_short, PLACEHOLDER_ABSTAIN_THRESHOLD]
clean stop: residual = ||w - recon||/||w||, recon = 27 segment means
```
`coeff = PLACEHOLDER_SOCKET_COEFF` throughout.

## Socket ledger
Live, dial + direction tested OK (gain 0 changed readout, |cos| < 0.99):
switches (0.581), marks (0.986), feedback_loops (0.201),
te_steroid_bridge (0.366), neurons (0.344), synaptic_fusion (0.807),
photosynthesis (0.976), octonion_shadow (0.027), j3o_collapse (0.305),
genomic_mosaic (0.562), entropy_transponders (0.173), fano_chain
(0.938), pauli_pg52 (0.004), carbon_fold (0.983),
frequency_spectrum (0.722), chaos_lyapunov (0.680), quantum_form
(0.209). 17 live sockets.

Rescale-only / decoration, left out as sockets: abstain_gate (runs as
readout gate), clean_stop (runs at stop), communication_numeric
(decoration in number mode; text mode separate, shape not meaning),
frame_rescale (plain tanh(f); replaced by frequency_spectrum).

Missing / held, correction 0 / confidence 0 by name:
record_24805090_restricted (still restricted, code not held),
qiskit_aer_hold, dwave_hold, leech_snap_hold, sedenion_hold.

## Benchmarks (10x256, seed 27027; extra kinds seed 27028; 7 repeats,
median ms/window; errors 0)
| benchmark | run/skip | intent | ms/window | 1-layer Jimbo baseline (layers 1-21 report) |
|---|---|---|---|---|
| structured | 10/0 | 0.557290 | 2.92 | 10/0, intent 0.511795, 1.325 ms |
| noise | 0/10 | 0.500000 | 0.25 | 0/10, 0.500000, 0.252 ms |
| shuffled | 0/10 | 0.500000 | 0.23 | 0/10, 0.500000, 0.278 ms |
| slots | 0/10 | 0.500000 | 0.23 | 0/10, 0.500000, 0.227 ms |
| ramp | 10/0 | 0.572681 | 2.87 | 10/0, 0.468538, 1.279 ms |
| wave | 10/0 | 0.560557 | 2.79 | 10/0, 0.471644, 1.263 ms |
| step | 10/0 | 0.603341 | 2.77 | 10/0, 0.592281, 1.216 ms |
| spike | 0/10 | 0.500000 | 0.23 | 0/10, 0.500000, 0.260 ms |
| drift | 10/0 | 0.575173 | 2.75 | 10/0, 0.426449, 1.211 ms |

Discrimination +50, same as 1-layer baseline (gate in front, same
equation): signal benchmarks run, noise/shuffled/slots skip, spike
still missed by the gate. Slower on run windows (~2.8 vs ~1.3 ms)
because real socket math (neurons, bridge, mosaic, quantum-form) runs
in the pass. Intent differs because sockets now feed state; intent is
a placeholder sigmoid map, not accuracy.

Self-test from clean copy: PASS, exit 0, repeat identical
(digest 124e044d11260136), clean-stop residual 0.142853.
Text smoke: RUN, intent 0.581195, caveat printed.

## What this does not prove
Organismhood, meaning, savings, carbon credit, or any slots edge.
Switches/marks/loops equations are new today, not James's earlier
calculation and not biology-derived wiring. Bridge entangling mix is a
classical simulation of the harness circuit form, not the original
bridge files. Coefficients are placeholders, untuned.

## MATH CORE FIX — 2026-12-23 voice (James: collapses / sacred /
## exceptional / Jordan missing; then sedenion annihilation + TE
## threading through every math piece)

James was right: the first build had only a `j3o_collapse` name with
trace/norm/cubic scalars tiled — no eight collapses, no Jordan product,
no sacred/exceptional geometry. Fixed in the same one fused pass.
Backup of pre-fix build:
`~/workspace/jimbo/single_layer_jimbo_backup_20261223_pre_mathcore.py`.

### TE threading (not a socket beside the math)
The 11 TE ring values thread THROUGH every math piece: each math socket
reads the TE-threaded element and its correction is TE-gated out, same
pass, same t0 snapshot:
```
gate_i  = 1 + strength*PLACEHOLDER_TE_THREAD(0.5)*tanh(te_{i mod 11})
shift_i = strength*0.25*tanh(te_{(i+3) mod 11} - te_{(i+7) mod 11})
X_te_i  = X_i*gate_i + shift_i        (X = S0 packed as J3(O) element)
C_math *= gate                        (on the way out)
```
Dial `--gain te_threading=0` removes the thread. Self-test proves it:
threading off changes the readout AND all 6 math corrections. OK.

### Ledger — every math piece in / out / zero + harness source
IN, live, dial + direction tested OK (|cos| from self-test):
- `eight_collapses` (0.177) — EXACT maps from
  `jordan_j3o_collapse.py` `collapse_all()`, record 23128336:
  1 trace tr=x1+x2+x3; 2 norm x1²+x2²+x3²+2(|a|²+|b|²+|c|²);
  3 cubic/Freudenthal det=x1x2x3−x1|c|²−x2|b|²−x3|a|²+2Re(a(bc));
  4 Peirce roots of t³−tr·t²+S·t−det, S=x1x2+x2x3+x3x1−|a|²−|b|²−|c|²;
  5 simplicial free-face collapse, Euler V−E+F (source pairing
  edge12=c, edge13=b, edge23=a — note: differs from cubic pairing,
  kept as written in source); 6 SVD rank-1 truncation of energy matrix
  G=[[x1,|c|,|b|],[|c|,x2,|a|],[|b|,|a|,x3]], Frobenius residual;
  7 wave-function Born probs p_k=x_k²/Σx², argmax; 8 gravitational
  virial 2K+U, K=norm, U=−|det|. Packing exact harness layout:
  diag S0[0:3], a S0[3:11], b S0[11:19], c S0[19:27].
- `jordan_j3o` (0.287) — proper J3(O): X=[[x1,a,b],[a~,x2,c],[b~,c~,x3]]
  Hermitian octonion matrix, Jordan product X∘Y=(XY+YX)/2 with full
  3x3 octonion matmul via Cayley table; Y = same snapshot with
  (a,b,c) cyclically permuted; C from pack(X∘Y)+0.5·pack(X∘X).
  Trace/determinant above. Audit: diagonal element reduces exactly
  (trace=Σλ, det=Πλ, Peirce=λ sorted, X∘X diag=λ²).
- `sacred_geometry` (0.663) — golden/icosahedral from `geometry_l9.py`
  record 25416266: diag projections on 12 axes (0,±1,±φ) cyclic,
  φ=(1+√5)/2, golden alignment=max|cos|. Fano plane triples stay live
  in `fano_chain` (0.935) + Cayley table in `octonion_shadow` (0.037).
- `exceptional_e8_f4` (0.954) — E8 lattice snap exact from
  `geometry_l9.py`: each octonion ×4 snapped via D8 / D8+½ decoders
  (Conway–Sloane), residual vector + validity check; F4 = automorphism
  group of J3(O), its invariant is the cubic det above, diag scaled by
  tanh(det) in the correction.
- `hadamard_cross` (0.013) — Sylvester Hadamard from `fused.py`/
  `layer1.py` record 25416266 (128×128/96D there; H32 here on padded
  threaded element, y=H32·x/√32). Audit H·Hᵀ=32I exact.
- `sedenion_annihilation` (0.246) — EXACT held algebra:
  `sedenion_annihilation.py` record 25416266 +
  `sedenion_collapse.py` record 23128336. Cayley–Dickson
  (a,b)(c,d)=(ac−conj(d)b, da+b·conj(c)); s=(a_te,b_te),
  t=(c_te,diag3_te,te11[:5]); annihilator={t: s·t=0}=null space of
  L_s (L_s[:,j]=s·e_j); zd_distance=σ_min(L_{s/|s|});
  norm_defect=|st|/(|s||t|). Soft projection
  t_soft=V·diag(exp(−σ²/PLACEHOLDER_SED_EPS²))·Vᵀt is labelled
  scaffold; on an exact zero divisor it is exact. Audit:
  (e1+e10)(e3+e14)=0 verified, annihilator dim ≥1, zd<1e-9.
  (Harness file itself: 336 zero-divisor basis pairs, annihilator
  dim 4 for e1+e10.)

ZERO by name, correction 0 / confidence 0 — not held, not invented:
- `leech_snap_hold` — no Leech lattice decoder in harness;
  `aoi_collapse.py` is "Leech-inspired" 24D pad/truncate only.
- `g2_automorphism_hold` — no G2 octonion-automorphism code held;
  `g2_lib.py` (23665952) is a genome graph layer, not Lie G2.
- `e6_e7_hold` — no E6/E7 code found in harness.
- `record_24805090_restricted`, `qiskit_aer_hold`, `dwave_hold` as before.
- `sedenion_hold` removed — sedenion is live now. Old `j3o_collapse`
  socket removed, replaced by the six math sockets above.

Live sockets now 22 (was 17): previous 16 non-J3O + 6 math core.
All dial + direction OK in self-test; rescale-only list unchanged.

### Benchmarks after fix (10x256, seed 27027/27028, median ms, errors 0)
| benchmark | run/skip | intent | ms | before fix | 1-layer baseline |
|---|---|---|---|---|---|
| structured | 10/0 | 0.573439 | 5.47 | 0.557290, 2.92 ms | 0.511795, 1.325 ms |
| noise | 0/10 | 0.500000 | 0.24 | 0.500000 | 0.500000 |
| shuffled | 0/10 | 0.500000 | 0.23 | 0.500000 | 0.500000 |
| slots | 0/10 | 0.500000 | 0.23 | 0.500000 | 0.500000 |
| ramp | 10/0 | 0.552722 | 5.29 | 0.572681 | 0.468538 |
| wave | 10/0 | 0.567168 | 5.35 | 0.560557 | 0.471644 |
| step | 10/0 | 0.574181 | 5.32 | 0.603341 | 0.592281 |
| spike | 0/10 | 0.500000 | 0.23 | 0.500000 | 0.500000 |
| drift | 10/0 | 0.556253 | 5.44 | 0.575173 | 0.426449 |

Discrimination +50, unchanged (gate in front; spike still missed).
Intent is a placeholder sigmoid map, not accuracy — it moved because
real math now feeds state. Slower on run windows (~5.4 vs ~2.8 ms):
Jordan 3x3 octonion matmul + sedenion 16x16 SVD in the pass.
Self-test from clean copy: PASS exit 0, repeat identical
digest c4a07c43cc896b45, clean-stop residual 0.142853,
math-core audit OK, TE-threading test OK.
First structured window math readout: trace 0.6250, det(F4) −0.7952,
Peirce [1.878, 0.277, −1.530], Euler 2, virial 11.091, golden 0.8625,
E8 residual 0.6965 valid, sedenion zd_distance 0.5006,
annihilator_dim 0, norm_defect 1.0079, |s·t_soft| 0.0209.
Scaffold label plain: placeholder coefficients, classical simulation,
no organismhood/savings/slots claim.
