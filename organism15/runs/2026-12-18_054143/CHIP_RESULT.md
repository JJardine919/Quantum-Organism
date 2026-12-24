# Organism genome on a real IBM quantum chip — 18 December 2026

Run: `runs/2026-12-18_054143` (final build: steadied L2 neuron votes and
steadied QUBO gate, rotation on output, sedenion annihilation, L14 = Jim's
list). Seed 42, "hello Voodoo". 22 ticks, clean stop pointing beyond itself,
all 16 gates on every tick, all 8 L14 conditions met. Photosynthesis gain
1.142 (FMO transfer 0.571). Voodoo: OBSERVE, chaos 1.8/10.

Circuit: the organism's final 42-TE genome on the Lattice24 Genome Lab circuit
(RY, H, 20 biology CX edges).
Chip: **ibm_kingston** (156 qubits). Job **dciho2ss3rfc73b9lkc0**, 4,096 shots.
Transpiled depth 28, 38 two-qubit gates. No error mitigation.

| measure | chip vs the organism's exact values |
|---|---|
| correlation r (42 qubits) | **0.999** |
| p vs 10,000 shuffled genomes | 0.0001 (none of 10,000 came close) |
| signal kept | 0.97 |
| mean abs difference | 0.024 |
| sign right, 29 strongly polarised qubits | 29 / 29 |

Noiseless simulator (sim_result.json) on the same circuit: r = 1.000.

The organism's quantum readout of its genome is a real circuit and a real chip
reproduces it. This is a check of that readout, not of the whole organism (the
rest of the calculation is classical).
