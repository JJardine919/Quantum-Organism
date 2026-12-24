"""bigj_quantum_te: wire TEQA v3.2 (the quantum TE circuit) into Big J's J3(O)
fused_readout as the 33-TE / 7-neuron layer.

Non-destructive by design: it runs the existing CLASSICAL fused_readout, then runs the
SAME 33-TE / 7-neuron architecture as an actual quantum circuit (TEQA, Qiskit) on the
J3(O) element, and returns BOTH readouts so the quantum call can be compared to the
classical one rather than silently replacing it.

Engine source (engine_dbx.py, stage4_dbx.py) is loaded from BIGJ_ENGINE_DIR (default: ./bigj_engine) at run time;
it is Jim's IP and is NOT redistributed with this module (the Zenodo deposit carries only
its SHA-256, following the established restricted pattern).
"""
import os
import numpy as np
import teqa_v3_2 as TEQA

ENGINE_DIR = os.environ.get("BIGJ_ENGINE_DIR",
                            os.path.join(os.path.dirname(os.path.abspath(__file__)), "bigj_engine"))

_ns = {}
exec(open(os.path.join(ENGINE_DIR, "engine_dbx.py")).read(), _ns)
exec(open(os.path.join(ENGINE_DIR, "stage4_dbx.py")).read(), _ns)
fused_readout = _ns["fused_readout"]

# shock level (classical genomic-shock label) -> TEQA shock_level multiplier
_SHOCK = {"normal": 1.0, "lowered": 1.1, "genomic shock": 1.3, "TRIM28 suppression": 1.5}


def acts_from_element(X):
    """Map a 27-number J3(O) element to TEQA's 33-TE activations: each TE reads the
    element slot X[qubit_index % 27]; strength = |value| clipped to [0,1],
    direction = sign(value). Mirrors how the classical layer drives TE i from X."""
    X = np.asarray(X, dtype=float)
    acts = []
    for name, q in TEQA.QUBIT.items():
        val = float(X[q % 27])
        acts.append({"te": name,
                     "strength": float(min(abs(val), 1.0)),
                     "direction": 1 if val > 0 else (-1 if val < 0 else 0)})
    return acts


def fused_readout_quantum(v27, shots=4096, shock_from_classical=True, **kw):
    """Classical fused_readout, then TEQA on the SAME final J3(O) element.
    Returns the classical result dict plus quantum_* keys (the circuit's reading
    of the identical 33-TE / 7-neuron structure)."""
    r = fused_readout(v27, **kw)
    X = r["final_X"]
    shock = _SHOCK.get(r.get("level"), 1.0) if shock_from_classical else 1.0
    q = TEQA.circuit_readout(acts_from_element(X), shots=shots, shock_level=shock)
    qdir = {1: "positive", -1: "negative", 0: "none"}[q["direction"]]
    r.update(
        quantum_signal_dir=qdir,
        quantum_direction=q["direction"],
        quantum_consensus=q["consensus"],
        quantum_gated=q["gated_direction"],
        quantum_neurons_pos=q["neurons_pos"],
        quantum_neurons_neg=q["neurons_neg"],
        quantum_per_neuron=q["per_neuron"],
    )
    return r


def read_both(v27, **kw):
    """Compact comparison: classical vs quantum reading of the TE layer."""
    r = fused_readout_quantum(v27, **kw)
    return {
        "classical_signal_dir": r["signal_dir"],
        "classical_decision": r["decision"],
        "classical_neurons_agree": r["neurons_agree"],
        "classical_active_tes": r["active_tes"],
        "quantum_signal_dir": r["quantum_signal_dir"],
        "quantum_consensus": r["quantum_consensus"],
        "quantum_gated": r["quantum_gated"],
        "quantum_pos_neg": [r["quantum_neurons_pos"], r["quantum_neurons_neg"]],
        "agree": r["signal_dir"] == r["quantum_signal_dir"],
        "trace": r["trace"], "norm": r["norm"], "grav": r["grav"],
    }


if __name__ == "__main__":
    import json, sys
    rng = np.random.default_rng(27027)
    v = np.clip(rng.standard_normal(27) * 0.5, -1, 1)
    print(json.dumps(read_both(v, steps=400), indent=2, default=float))
