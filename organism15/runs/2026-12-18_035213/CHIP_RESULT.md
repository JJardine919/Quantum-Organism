# Organism genome on a real IBM quantum chip — 18 December 2026

Run: `runs/2026-12-18_035213` (final build: steadied QUBO gate, rotation on
output, sedenion annihilation, L14 = Jim's list). 40 ticks, clean stop pointing
beyond itself, all 16 gates on every tick. Photosynthesis gain 1.141 (FMO
transfer 0.571). Voodoo: INVESTIGATE, chaos 2.4/10.

Circuit: the organism's final 42-TE genome on the Lattice24 Genome Lab circuit
(RY, H, 20 biology CX edges), plan hash 811b404f verified.
Chip: **ibm_kingston** (156 qubits). Job **dcig4sss3rfc73b9itq0**, 4,096 shots.
Transpiled depth 28, 38 two-qubit gates. No error mitigation.

| measure | chip vs the organism's exact values |
|---|---|
| correlation r (42 qubits) | **0.999** |
| p vs 10,000 shuffled genomes | 0.0001 (none of 10,000 came close) |
| signal kept | 0.96 |
| mean abs difference | 0.032 |
| sign right, 32 strongly polarised qubits | 32 / 32 |

The organism's quantum readout of its genome is a real circuit and a real chip
reproduces it. This is a check of that readout, not of the whole organism (the
rest of the calculation is classical).
