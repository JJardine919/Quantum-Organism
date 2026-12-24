"""L2 -> L3 bridge: simple encoding (replaces the Stanozolol/Testosterone-DMT
bridges, per Jim 2026-12-17).

Input: the 7 TEQA neuron vote margins + signed fraction of voting neurons,
(pos - neg)/7, which moves in steps of 1/7 instead of jumping 0 <-> 1.
Each value x is angle-encoded on its own qubit: RY(pi/2 * (1 - x))|0>, so
<Z> = sin(pi * x / 2) -- monotone and sign-preserving (+1 -> +1, 0 -> 0,
-1 -> -1). The 8 qubits form a product state, so <Z> is computed exactly;
no shots, no entanglement, nothing hidden.
"""
import numpy as np


def encode_bridge(l2):
    x = np.clip(np.append(l2["vesicle"], (l2["neurons_pos"] - l2["neurons_neg"]) / 7.0), -1.0, 1.0)
    theta = np.pi / 2 * (1.0 - x)
    z = np.cos(theta)                                   # = sin(pi x / 2)
    p1 = np.sin(theta / 2) ** 2                         # P(measure 1) per qubit
    h = -(p1 * np.log2(p1 + 1e-15) + (1 - p1) * np.log2(1 - p1 + 1e-15))
    return dict(inputs=x, z=z, bias=float(z.mean()), entropy_bits=float(h.sum()))
