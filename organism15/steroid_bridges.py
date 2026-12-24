"""The two Transposable Edge Bridges as executed quantum circuits (Jim, 2026-12-18).

They bridge photosynthesis and the transposable elements. Sizes are Jim's
(AOI framework v3, sections 4 and 5):

  Stanozolol-DMT    16 qubits (11 rings + 5 nitrogens), 8,192 shots,
                    11 processing layers, 5 signal channels,
                    13 decision gates of which 9 must pass,
                    two regimes: NORMAL_230C / STRESS_250C.
  Testosterone-DMT  8 qubits (4 rings + 4 functional groups), 4,096 shots,
                    4 processing layers, 4 gates that ALL must pass,
                    aromatase: FULL_TESTOSTERONE / AROMATIZING / FULL_ESTROGEN.

Jim's original bridge sources (stanozolol_dmt_bridge.py, testosterone_dmt_bridge.py)
are not on this machine. The gate-by-gate wiring inside each circuit below and
the organism meaning of each decision gate are Claude's reading of that spec,
not a copy of those files. Replace them with the originals when they are here.

Input encoding is the one bridge.py used: x in [-1, 1] -> RY(pi/2 * (1 - x)),
so an untouched qubit reads <Z> = sin(pi x / 2). Unlike bridge.py the qubits
are then entangled (controlled rotations along the rings and across the
nitrogen relay), so the readout is no longer a product state.
"""
import math
import numpy as np
from quantum_l1 import run_counts, z_from_counts

STZ_Q, STZ_SHOTS, STZ_LAYERS, STZ_GATES, STZ_NEED = 16, 8192, 11, 13, 9
TST_Q, TST_SHOTS, TST_LAYERS = 8, 4096, 4
STZ_ANGLE = {"NORMAL_230C": math.pi / 8, "STRESS_250C": math.pi / 16}     # stress: smaller adjustments
TST_ANGLE = {"FULL_TESTOSTERONE": math.pi / 6, "AROMATIZING": math.pi / 8, "FULL_ESTROGEN": math.pi / 16}
TST_MULT = {"FULL_TESTOSTERONE": 1.5, "AROMATIZING": 1.0, "FULL_ESTROGEN": 0.65}
QUIET = 0.05          # below this an input or readout counts as "no signal"


def _enc(qc, x, q):
    qc.ry(float(math.pi / 2 * (1.0 - np.clip(x, -1, 1))), q)


def _cry(qc, a, c, t):
    """controlled-RY(a) written in gates every backend has"""
    qc.ry(a / 2, t); qc.cx(c, t); qc.ry(-a / 2, t); qc.cx(c, t)


def _fold(x, n):
    x = np.asarray(x, float)
    return np.array([x[np.arange(len(x)) % n == j].mean() for j in range(n)])


def stanozolol(te_q, exciton, regime, seed):
    """Rings carry the transposable elements (42 folded onto 11), nitrogens
    carry photosynthesis (7 chromophore populations folded onto 5)."""
    from qiskit import QuantumCircuit
    rings = np.clip(_fold(te_q, 11), -1, 1)
    nit = np.clip(2.0 * _fold(exciton, 5) - 1.0, -1, 1)
    a = STZ_ANGLE[regime]
    qc = QuantumCircuit(STZ_Q, STZ_Q)
    for j in range(11): _enc(qc, rings[j], j)
    for j in range(5): _enc(qc, nit[j], 11 + j)
    for k in range(STZ_LAYERS):                       # one layer per fused ring
        n = 11 + k % 5
        _cry(qc, a, k, (k + 1) % 11)                    # along the fused rings
        _cry(qc, a, n, k)                               # photosynthesis -> TE
        _cry(qc, a, k, n)                               # TE -> photosynthesis
    qc.measure(range(STZ_Q), range(STZ_Q))
    z = z_from_counts(run_counts(qc, STZ_SHOTS, seed), STZ_Q)
    zr, ch = z[:11], z[11:]
    gates = [bool(abs(rings[j]) < QUIET or np.sign(zr[j]) == np.sign(rings[j])) for j in range(11)]  # 11: each ring kept its sign
    maj = max(int(np.sum(ch > 0)), int(np.sum(ch < 0)))
    gates.append(maj >= 4)                            # 12: the 5-nitrogen relay agrees
    gates.append(bool(np.mean(np.abs(ch)) > QUIET))   # 13: the relay carries a signal
    passed = int(sum(gates))
    return dict(rings=zr, channels=ch, passed=passed, ok=passed >= STZ_NEED, regime=regime,
                bias=float(ch.mean()))


def aromatase(level):
    return "FULL_TESTOSTERONE" if level < 0.25 else ("AROMATIZING" if level < 0.50 else "FULL_ESTROGEN")


def testosterone(x8, direction, consensus, z_prev, channels, regime, seed):
    """x8: the 7 neuron vote margins + signed fraction of voting neurons (the
    same 8 inputs bridge.py encoded). channels: the Stanozolol bridge's 5."""
    from qiskit import QuantumCircuit
    x8 = np.clip(np.asarray(x8, float), -1, 1)
    a = TST_ANGLE[regime]
    qc = QuantumCircuit(TST_Q, TST_Q)
    for j in range(8): _enc(qc, x8[j], j)
    for l in range(TST_LAYERS):                       # one layer per steroid ring
        _cry(qc, a, l, (l + 1) % 4)                     # ring junction
        _cry(qc, a, l, 4 + l)                           # ring -> its functional group
        _cry(qc, a, 4 + l, (l + 1) % 4)                 # functional group -> next ring
    qc.measure(range(TST_Q), range(TST_Q))
    z = z_from_counts(run_counts(qc, TST_SHOTS, seed), TST_Q)
    d = int(direction)
    move = float(z.mean() - np.mean(z_prev))
    ch = np.asarray(channels, float)
    gates = {
        "A trend": consensus >= 0.5 and d != 0,                               # the neurons agree on a direction
        "B momentum": abs(move) < QUIET or np.sign(move) == d,                 # the bridge is not moving against it
        "C quantum consensus": d != 0 and np.sign(z[:4].mean()) == d,          # the measured rings confirm it
        "D DMT pattern": bool(np.all(ch > 0) or np.all(ch < 0)),               # all 5 channels agree
    }
    gates = {k: bool(v) for k, v in gates.items()}
    return dict(z=z, bias=float(z.mean()), gates=gates, ok=all(gates.values()), regime=regime,
                mult=TST_MULT[regime])
