# Fused layer, build 5: transposable elements fused to the steroid bridge (23 December 2026)

**Label: scaffold, not a verified organism.** A 16-qubit circuit simulated classically with numpy on this CPU.
No quantum advantage is claimed. No LLM. **Local only:** this build reads restricted release code in place and
re-expresses the bridge roles; keep it out of anything shared.

## Result

1. The fusion is built as ordered: one snapshot, one sum into 126 circuit angles, one evolution, one readout.
   All 11 live sockets pass the dial and direction tests.
2. The bridge circuit **fails information check v2** and is **worse than the bar** on all five splits
   (108 of 150 against 125; 11 points).
3. One socket earned a place by the locked rule: **synaptic fusion**, +13 points over the core on every split.
4. Looked at afterwards, that lift is one number (the ramp) that helps just as much with no circuit at all.
5. Nothing beat the bar and both controls. No "helps" verdict.

## Run it (tested from a clean folder holding `fused_bridge.py`, `tuned.json`, `sets.py`, `score_bridge.py`, `data/`)

```
P=~/.voodoo/hive-venv/bin/python      # system python3 here has no numpy
$P fused_bridge.py --self-test
$P fused_bridge.py --dial-test
$P fused_bridge.py --csv data/llm_code_block1.csv
$P fused_bridge.py --text "what pattern do you see in this signal?"
$P score_bridge.py                     # about 5.5 minutes
$P posthoc.py                          # no-circuit controls, looked at afterwards
```
It needs the release folder at `~/organism_src/organism15` (or `FUSED_FMO_PATH`). Without it the layer prints
"NO CIRCUIT" and stops; tested.

## The one pass (equations)

```
input      fq = 34 frequency numbers: tanh(8 p_1..32), tanh(jump), lag1
scale      z = clip((fq - mu)/sd, -c, c)/c in [-1, 1]            tuned choice: identity (mu 0, sd 1/c), c = 2.5
vector     x = [ z (34) | text (16) ] + sum_k gain_k K_k conf_k C_k       text = tanh(text features / 3)
TE field   F_d = x[d mod 50], d = 0..95                          frequency numbers enter twice
TE fusion  U_d = F_d (1 + g_te (M_d - 1))                        M: 33-TE chain multipliers (1.15 / 0.85 / -0.9)
angles     theta_d = beta_r - alpha_r (pi/2) clip(U_d, -1, 1)    slot d on ring qubit d mod 11, round r = d // 11
nitrogens  theta_n = pi/2 (1 - K_p n_j),  n = yield x (2 fold5(FMO populations) - 1)
loops      RY(pi K_l loop_j) on ring j;  loop = mean over PAST windows of fold11(TE potential)
switches   controlled-RY(pi K_s drive_j), nitrogen (j mod 5) -> ring j
           drive = fold11( s_i (1 - m_i) p_i ),  s_i = sigmoid(4(|p_i| - 0.5 theta_i)),  m_i = tanh(past mean |p_i|)
evolve ONCE  encodings -> loops, switches -> for k = 0..10: [upload round k, k = 1..8] then bridge layer k:
             three controlled-RY(a_k): ring k -> ring k+1, nitrogen -> ring, ring -> nitrogen
readout    R = [ <Z_q> 16, <X_q> 16, <Z_q Z_r> 120 ] = 152 numbers, against 34 input numbers
```
Angles stay inside +-pi (largest seen 2.3 rad). All gates are real rotations, so every <Y> is exactly 0.
The TE chain's renormalisation to amplitude 4 is dropped: it erases the size of the frequency vector.
Simulator checked against qiskit's exact statevector: largest difference 6e-17.

## Parts ledger

| Part | Writes to | Source | Dial change | \|cos\| | Own effect, 5 splits | Kept? |
|---|---|---|---|---|---|---|
| Bridge wiring (core) | the circuit | `organism15/steroid_bridges.py`, read at run time, not copied | n/a | n/a | core is 11 points under the bar | no |
| bridge_te | ring angles | TE table from Jim's 12-23 scaffold | 1.28 | 0.155 | -4.6 windows against the plain bridge | no |
| switches | 11 switch gates | new here; thresholds from scaffold `genomic_shock` | 0.028 | 0.000 | 0, -2, 0, 0, 0 | no |
| marks | same gates | new here; past-window TE activity | 0.012 | 0.006 | 0 beyond switches | no |
| loops | 11 loop gates | new here; past-window TE potential | 0.044 | 0.000 | -1, -3, 0, 0, 0 | no |
| photosynthesis | 5 nitrogen angles | `organism15/l3_quantum.py` `lindblad_fmo`, in place | 0.346 | 0.230 | changes sign: luck | no |
| octonion_shadow | x | scaffold | 0.172 | 0.195 | changes sign: luck | no |
| j3o_collapse | x | scaffold | 0.445 | 0.058 | -4, -5, -2, -5, -7 | no |
| genomic_mosaic | x | scaffold | 0.035 | 0.098 | changes sign: luck | no |
| carbon_fold | x | scaffold | 0.226 | 0.085 | changes sign: luck | no |
| synaptic_fusion (ramp only) | x | new here | 0.877 | 0.480 | **+17, +19, +20, +19, +24** | **yes** |
| communication | x[34:50] | scaffold `encode_text_features` | 0.994 | 0.102 | not scored (jobs carry no text) | n/a |

All dial tests restored bit for bit. None is rescale-only.

**Honest notes on sources.** `steroid_bridges.py` says its gate wiring is Claude's reading of Jim's spec and that
Jim's original bridge sources are not on this machine. The switch, mark and loop forms here are new, written for
the bridge qubits; the release's own versions (`organism15/quantum_l1.py`) import a restricted Big J source and
are not called. Marks and loops read past windows only; inside one window nothing is staged.

**Missing, contributing exactly 0:** testosterone_bridge (code held, but it reads 7 neuron vote margins this
layer does not have), doi_gates, voodoo_voice_restricted, restricted_bigj_teqa_code, bigj_engine_dbx,
qiskit_aer_hold, dwave_hold. **Removed:** old te_chain socket, frame, quantum_form, pauli_pg52, abstain_gate and
clean_stop as sockets (the decision and the stop routine still run). No restricted record was copied or made public.

## Tuned and placeholder coefficients

Tuned on practice seeds 101, 104, 105 only, then frozen in `tuned.json` (grid of 36, then a (1+1) evolution
strategy, 60 steps, seed 27027; two rounds): alpha (9 upload scales, 0.89 to 1.0), beta (9 offsets, 1.25 to
2.08), a (11 bridge angles, 1.37 to 1.75), socket K (octonion 0.11, J3(O) 0.3, mosaic 0.11, carbon 0.11,
synaptic 0.3, photosynthesis 0.5, switches 0.1, loops 0.1), scramble scale 2.0.
Placeholders, not tuned: `PLACEHOLDER_CLIP` 2.5, `_FREQ_SCALE` 8, `_GAMMA_MIN` 10, `_GAMMA_SPAN` 300,
`_SWITCH_SLOPE` 4, `_SWITCH_HALF` 0.5, `_CONF_SCALE` 1.7, `_MOSAIC_STEPS` 30, `_MOSAIC_RATE` 0.01,
`_TE_ACTIVATION_SCALE` 4, marks K 1.0, the TE class table.

## Information check v2 (practice B, 300 windows, on the scored job; pass = within 5 points of bar and scramble)

| | Bar | Scramble | Core (bridge + TE) | No entanglement | Plain bridge | |
|---|---|---|---|---|---|---|
| Round 1 | 89.0% | 90.7% | 79.0% | 77.3% | 81.0% | FAIL |
| Round 2 (wider grid, the one extra round allowed) | 89.0% | 90.7% | 75.7% | 79.7% | 79.7% | FAIL |

Per the rules written beforehand, the scored run went ahead with every circuit row carrying that failure.

## Scored test (rules `PREREG.md`, hashes `LOCK.txt`, locked 04:00 before any test set was scored)

Five signal kinds, right of 150 per split, chance 30.

| | seed 2 | seed 3 | seed 11 | seed 12 | seed 13 | Mean | Against the bar |
|---|---|---|---|---|---|---|---|
| **Bar: 34 frequency numbers** | 126 | 118 | 126 | 133 | 124 | 125.4 | |
| Scramble, no circuit | 125 | 122 | 133 | 129 | 129 | 127.6 | matches (sign changes) |
| Core, no entanglement | 110 | 112 | 111 | 111 | 110 | 110.8 | worse, -9.7 points |
| Plain bridge, TE off | 112 | 117 | 115 | 111 | 110 | 113.0 | worse, -8.3 |
| Core = bridge + TE | 110 | 106 | 109 | 109 | 108 | 108.4 | worse, -11.3 |
| Core + switches | 110 | 104 | 109 | 109 | 108 | 108.0 | worse, -11.6 |
| Core + switches + marks | 110 | 104 | 109 | 109 | 108 | 108.0 | worse, -11.6 |
| Core + loops | 109 | 103 | 109 | 109 | 108 | 107.6 | worse, -11.9 |
| Core + photosynthesis | 110 | 103 | 111 | 109 | 106 | 107.8 | worse, -11.7 |
| Core + octonion shadow | 112 | 107 | 110 | 95 | 100 | 104.8 | worse, -13.7 |
| Core + J3(O) collapse | 106 | 101 | 107 | 104 | 101 | 103.8 | worse, -14.4 |
| Core + genomic mosaic | 111 | 103 | 106 | 109 | 104 | 106.6 | worse, -12.5 |
| Core + carbon fold | 106 | 101 | 105 | 111 | 107 | 106.0 | worse, -12.9 |
| Core + synaptic fusion | 127 | 125 | 129 | 128 | 132 | 128.2 | matches, +1.9 (sign changes) |
| Octonion numbers appended, no circuit (unscaled: see below) | 85 | 84 | 89 | 87 | 72 | 83.4 | worse, -28 |

Entanglement: the core with its controlled gates on scores 108.4, with them at zero 110.8. It adds nothing.

Microsoft, block 2, right of 30 (chance 15): bar 16, scramble 13, core 17, core + synaptic fusion 20, range
13 to 20. One window is 3.3 points; **no signal** that 30 windows can support.

**An error of mine in the locked script.** It appended the octonion numbers unscaled, which swamps the
frequency numbers; build 3's lean was seen with them scaled by 0.11 x confidence. So the locked octonion verdict
(864 against 585 on the fresh 1,000, NOT CONFIRMED) tested the wrong form. The right form is in the next table
and is post-hoc.

## Looked at afterwards (`POSTHOC.txt`; no circuit; not part of the locked rules)

| Right answers | seed 2 | seed 3 | seed 11 | seed 12 | seed 13 | Fresh 1,000 |
|---|---|---|---|---|---|---|
| Bar | 126 | 118 | 126 | 133 | 124 | 864 |
| Bar + octonion numbers, build-3 form | 131 | 124 | 130 | 133 | 129 | 910 |
| Bar + the ramp (1 number) | 132 | 129 | 129 | 137 | 128 | 915 |
| The ramp alone (1 number) | 133 | 133 | 137 | 123 | 132 | 870 |
| Scramble | 125 | 122 | 133 | 129 | 129 | 888 |
| Scramble of (input + synaptic fusion) | 136 | 135 | 136 | 135 | 138 | 919 |

- Synaptic fusion's lift is the ramp, `tanh(mean|w - median| / MAD)`. That single number scores as well as all
  34 frequency numbers, and adding it to them gives +5 points on the fresh 1,000 with no circuit.
- The octonion lean in its build-3 form is +46 windows on the fresh 1,000 (+4.6 points) and positive on four
  splits, zero on one. Promising, but post-hoc and one split short of the rule.

## Streams (frozen coefficients)

| Stream | Run | Skipped | Errors | ms per window (mean / max) |
|---|---|---|---|---|
| noise | 0 | 10 | 0 | 0.02 / 0.08 |
| shuffled | 0 | 10 | 0 | 0.02 / 0.03 |
| structured | 10 | 0 | 0 | 52 / 162 |
| slots, SIMULATED (2,560 spins, seed 4242; no real file held) | 0 | 10 | 0 | 0.02 / 0.05 |

Repeat run identical. Text changes the readout by 1.17 against no text and 0.38 between two texts.

## What this does not prove

Organismhood, meaning, savings, carbon credit, quantum advantage, any edge on slots, or that Voodoo's answers
improve. It does not show Jim's original bridge would lose information: the wiring tested is a reading of the
spec, the upload scheme (96 numbers onto 11 qubits) is mine, and the tuning was 120 steps. The five signal kinds
are synthetic; the ramp's strength may be specific to them. Originals untouched (single-layer file byte-identical;
nothing written in `organism15/`).
