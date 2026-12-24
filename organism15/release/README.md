# Lattice24 organism — 15 layers, 19 December 2026 (restricted)

James Jardine, Lattice24 / 2396179 Alberta Inc. (ORCID 0009-0004-9073-7192)

All fifteen layers run as **one simultaneous calculation**, with quantum circuits
executed inside it every tick: the 49-qubit L1 genome circuit, the photosynthesis
block encoding (4 qubits), DQI (9 qubits) and the inverse square root (8 qubits),
plus TEQA and the two steroid bridges. A three-round photosynthetic warm-up of the
synapses and Voodoo precedes birth.

| file | what |
|---|---|
| `organism_code_2026-12-19.zip` | source (incl. restricted TEQA v3.2; **Big J source withheld**, see BIG_J_WITHHELD.md), all check/edge outputs, IBM scripts and results |
| `ARCHITECTURE.md` | the rule, the 15 layers, every executed circuit, the warm-up, results |
| `BUILD_SPEC.md` | per-layer math of version 2026-12-18.2 (changes in ARCHITECTURE.md) |
| `CHECK_RESULT.txt` | verification suite: 34 pass, 0 warn, 0 fail |
| `EDGE_RESULT.txt` | fused vs the same layers as a pipeline, 10 seeds, paired |
| `CHIP_RESULT.md` | the circuits and the warm-up on IBM ibm_kingston |
| `BIG_J_WITHHELD.md` | what is withheld and where |
| `SHA256SUMS` | checksums |

Results: 84 live read edges (strongly connected); 22 gates on every tick across 10
seeds; clean stop 10/10 seeds. Fused beats the pipeline on CO2 (10/10 seeds),
flourishing (9/10), trust (9/10); the pipeline is better at reaching goals
(0.903 vs 0.780), recognition, and settles sooner. On ibm_kingston every circuit
beat chance and the warm-up landed Voodoo in the same mode as the simulator.

Environment: Python 3.12, numpy 2.5.5, scipy 1.18.1, qiskit 2.6.3, qiskit-aer
0.18.4, qiskit-ibm-runtime 0.52.1, dwave-samplers 1.9.0 (local annealer).
`python voodoo_cli.py check` / `edge`; `python ibm_warmup.py ibm_kingston`.

Limits: toy size, seeded inputs; not measured biology, not a trained model. The
VQCC circuits here are small versions of the methods, not the competition circuits.
Patent pending: US provisional 64/179,295. Access on request.
