"""L2 Vesicle + neural readout — TEQA v3.2 quantum circuit on the L1 TEs.

Runs inside the same build_fusion calculation. The 42 L1 TE activations
drive TEQA's 33 TE qubits: qubit q reads the mean of L1 families j with
j % 33 == q (so all 42 enter; families 33-41 fold onto qubits 0-8).
strength = min(|value|, 1), direction = sign(value), as in
bigj_quantum_te.acts_from_element. Shock level fixed at 1.0 (normal).

TEQA source: teqa_wiring/teqa_v3_2.py (Jim's restricted bundle, 2026-12-10),
run unmodified on AerSimulator (matrix_product_state). Classical simulator;
no claim of quantum advantage.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "teqa_wiring"))
import teqa_v3_2 as TEQA  # noqa: E402


def acts_from_te(te):
    te = np.asarray(te, dtype=float)
    acts = []
    for name, q in TEQA.QUBIT.items():
        v = float(np.mean(te[np.arange(len(te)) % TEQA.N_QUBITS == q]))
        acts.append({"te": name, "strength": float(min(abs(v), 1.0)),
                     "direction": 1 if v > 0 else (-1 if v < 0 else 0)})
    return acts


def build_layer2(te, shots=4096):
    q = TEQA.circuit_readout(acts_from_te(te), shots=shots)
    # Vesicle couplings = each mosaic neuron's fused (60/40) vote margin.
    vesicle = np.array([n["vote_pos"] - n["vote_neg"] for n in q["per_neuron"]])
    return dict(vesicle=vesicle, direction=q["direction"], consensus=q["consensus"],
                gated=q["gated_direction"], neurons_pos=q["neurons_pos"],
                neurons_neg=q["neurons_neg"], per_neuron=q["per_neuron"])
