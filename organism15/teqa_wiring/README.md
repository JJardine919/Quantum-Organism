# Big J — TEQA v3.2 quantum circuit wired into the J3(O) fused readout (restricted)

Saves out the integration of Lattice24's quantum TE circuit (TEQA v3.2) into Big J's
exceptional-Jordan-algebra J3(O) engine, dated 10 December 2026.

## Files
- `teqa_v3_2.py`        TEQA v3.2 quantum circuit (Qiskit). 33 qubits = 33 TE families,
                        split 25 genome + 8 neural; 7 mosaic neurons; synaptic fusion 60/40.
                        `circuit_readout(acts)` -> direction / consensus / gated_direction.
- `bigj_quantum_te.py`  Non-destructive wiring: runs the classical J3(O) `fused_readout`,
                        then runs the SAME 33-TE/7-neuron structure as the quantum circuit
                        on the J3(O) element, and returns BOTH readouts for comparison.
- `proof_of_run.json`   One reading showing classical and quantum signal directions agree.
- `engine_hash.txt`     SHA-256 of the J3(O) engine (engine_dbx.py, stage4_dbx.py,
                        constants.json). Engine source is in bigj_engine/ (engine_dbx.py, stage4_dbx.py); hashes match.

## Run
    pip install qiskit qiskit-aer numpy
    BIGJ_ENGINE_DIR=/path/to/bigj_engine python bigj_quantum_te.py

## Honest scope
TEQA runs on `AerSimulator` (matrix_product_state) and has also run on real IBM hardware
(ibm_kingston; Zenodo 23605629 / 23608123 / 23608363). The MPS simulation is fast because
the wiring is low-entanglement. Classical simulator; NO claim of quantum advantage. The
quantum layer is returned ALONGSIDE the classical one, not asserted to be better.

Patent pending: US provisional application 64/179,295, filed 19 October 2026. Further rights reserved.
