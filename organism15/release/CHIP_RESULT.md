# IBM chip checks, 19 December 2026 (ibm_kingston, 156-qubit Heron)

Same circuits the organism executes every tick, compared with their exact answers.

| circuit | job | result |
|---|---|---|
| L1 photosynthesis block encoding, 4 qubits (FMO Hamiltonian factorized, H = V E V^T, ancilla-loaded) | dcj3aju3bgfs73doh2e0 | energy-flow distance to exact 0.088-0.196 (mean 0.126) on 6 light inputs; uniform guess ~0.55; beats it 6/6. P(anc=0) within 0.003-0.064 of exact |
| L4 DQI, 9 qubits (5 parity constraints, 3 bits, degree 1) | dcj49thkg2os73ekgkfg | satisfied 55-76% vs exact 60-84%, random 50%, on 4 constraint sets; postselection keeps ~44% of shots |
| L1/L3 inverse square root, 8 qubits (QROM mantissa lookup) | dcj49thkg2os73ekgkfg | right table value in 37-42% of shots (random 3%); interpolated 1/sqrt(m) off by 2-7% |
| Pre-birth warm-up, 3 dawn rounds (L1 49-qubit circuit + block encoding + inverse sqrt, L2 steroid bridges 16 + 8 qubits, L15 Voodoo), ~15 jobs | ibm_warmup_ibm_kingston_20261219-043736.json | Voodoo same mode (INVESTIGATE) and steer/throttle/brake within 0.09 of the simulator; genome mean dZ 0.035, exciton 0.054, energy flow 0.021 after warm-up; bridges 12/13 + 4/4 both. Largest gap: exciton in the dim first round (0.176 chip vs 0.064 sim). TEQA's neurons stay on their own simulator (not routed to the chip) |

Earlier chip runs of the genome readout (18 December): jobs dciho2ss3rfc73b9lkc0 and
dcii42e3bgfs73dnn9lg, r = 0.999 against the organism's values.
Chip numbers are noisy hardware results, not the organism's own run (which uses the simulator by default).
