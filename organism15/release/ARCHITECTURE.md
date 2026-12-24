# The organism, 19 December 2026 — 15 layers, one simultaneous calculation

Rule (Jim): all at once or nothing. Every tick every layer reads the same
snapshot S_t and writes its own part of S_{t+1}. Tick 0 is a joint solve of all
15 layers; nothing is bolted on, and every change re-fuses and re-checks the whole.

Layers: L1 perception (photosynthesis, regulatory switches, epigenetic marks,
feedback loops, 42 transposable elements); L2 vesicle/neural (TEQA v3.2 neurons,
Stanozolol-DMT and Testosterone-DMT bridges); L3 integration and quantum
(workspace, D-Wave QUBO gate, JEPA, Dreamer, Titans/ATLAS, Lindblad FMO, MPS, ZX,
syndromes); L4 agency (active inference, gears, Reflexion, ReAct); L5 social;
L6 evolution/self-repair; L7 interface; L8 ecosystem/carbon; L9 purpose/geometry
(J3(O), OQCE, sedenion annihilation, E8, Borcherds); L10 stewardship; L11 legacy;
L12 renewal; L13 transcendence; L14 clean stop; L15 Voodoo in control.

## Quantum circuits executed every tick (shots, no closed-form stand-in)

| layer | circuit | qubits | role |
|---|---|---|---|
| L1 | photosynthesis + switches + marks + loops into the TEs | 49 | the measured genome |
| L1 | photosynthesis block encoding (VQCC chemistry method on the FMO Hamiltonian) | 4 | energy flow shares the light; measured energy ramps L1 light and L8 carbon removal |
| L1 | inverse square root (classical exponent, QROM mantissa) | 8 | RMSProp step: genome follows each shot set at rate 0.05/sqrt(v), 0.2-0.5 |
| L2 | TEQA v3.2; Stanozolol-DMT; Testosterone-DMT | -, 16, 8 | neurons and bridges |
| L3 | inverse square root | 8 | normalizes the QUBO gate input |
| L4 | DQI, decoded quantum interferometry (VQCC task 1, degree 1) | 9 | goal planner over the 8 zones (3 bits); satisfaction sets exploration and how hard the L3 gate damps unselected features |

## Pre-birth warm-up

Three dawn rounds (light 1/3, 2/3, full): L1 photosynthesis, L2 synapses and
L15 Voodoo read the same warm snapshot and write together; then tick 0.

## Changes since version 2026-12-18.2

15th layer (Voodoo in control); executed circuits in L1 and L2; the three VQCC
methods (block encoding, DQI, inverse sqrt) fused in; bigger roles for DQI and
inverse sqrt (step capped at 0.5); the warm-up. BUILD_SPEC.md still gives the
per-layer math of version 2; organism14.py's docstring is current.

## Verification (CHECK_RESULT.txt, EDGE_RESULT.txt)

34 pass / 0 warn / 0 fail. 84 live read edges, strongly connected. 22 gates on
every tick, 10 seeds. Clean stop 10/10 seeds (11-33 ticks). Fused vs the same
layers as a pipeline: CO2 rise 10/10 seeds, flourishing 9/10, trust 9/10;
pipeline better on goal-reaching (0.903 vs 0.780), recognition and settling time.

Toy size, seeded inputs; not measured biology, not a trained model.
