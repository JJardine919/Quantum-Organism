"""Photosynthesis block encoding (Jim 12/19: "use photosynthesys to ramp the
equation into hyper fusion"; the VQCC chemistry method applied to L1).

The VQCC chemistry task (dfthcsos) block-encodes a molecular Hamiltonian by
FACTORIZING it, then loading the factors with multiplexed rotations on an
ancilla. Same method here, on the 7-site FMO light-harvesting Hamiltonian
(l3_quantum.FMO_CM), padded to 8 sites (site 8 uncoupled, energy 0):

    H = V diag(E) V^T                 (factorization; V real orthogonal)
    U = V . D(tau) . UCRY(E/lam) . V^T   on 3 system qubits + 1 ancilla
    <0_anc| U |0_anc> = (H / lam) exp(-i H tau)

so with the ancilla measured 0 the system holds the energy flow of the
exciton after it has moved for tau, and P(anc = 0) = <psi|H^2|psi> / lam^2.
4 qubits: small enough to run meaningfully on an IBM chip and be checked
against the exact answer (ibm_check_photo_be.py).

Organism use (L1 writes, L1 + L8 read):
  photo_be    8 numbers: where the energy flows (ancilla-0 branch, normalized)
  photo_ramp  0.5 + P(anc = 0): the measured photosynthetic energy ramps the
              light L1 hands the genome and the carbon L8 removes.
"""
import math
import numpy as np
from l3_quantum import FMO_CM, CM_TO_RAD_PER_PS
import quantum_l1 as QL

NS, NQ = 3, 4                    # 3 system qubits (8 sites), 1 ancilla (qubit 3)
SHOTS = 4096
TAU_PS = 0.5                     # exciton transport time per tick (FMO moves on ~ps scales)
TVD_MAX = 0.08                   # simulator: measured vs exact flow (4096 shots -> noise ~0.02)

H8 = np.zeros((8, 8))
H8[:7, :7] = FMO_CM - np.mean(np.diag(FMO_CM)) * np.eye(7)      # cm^-1, centred
E, V = np.linalg.eigh(H8)
LAM = float(np.max(np.abs(E)))                                    # block-encoding scale


def light_state(light7):
    a = np.zeros(8); a[:7] = np.sqrt(np.clip(np.asarray(light7, float), 0, None))
    n = np.linalg.norm(a)
    if n < 1e-12:
        a[:7] = 1.0; n = math.sqrt(7)
    return a / n


def circuit(light7, tau=TAU_PS, measure=True):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation, UnitaryGate, UCRYGate
    sys_q = [0, 1, 2]; anc = 3
    qc = QuantumCircuit(NQ, NQ) if measure else QuantumCircuit(NQ)
    # light, taken into the eigenbasis and moved for tau: V^T and the transport phases act on a
    # known input, so they are folded into one state preparation (same state, fewer gates on a chip)
    phi = np.exp(-1j * E * CM_TO_RAD_PER_PS * tau) * (V.T @ light_state(light7))
    qc.append(StatePreparation(phi / np.linalg.norm(phi)), sys_q)
    qc.append(UCRYGate(list(2 * np.arccos(np.clip(E / LAM, -1, 1)))), [anc] + sys_q)  # load E/lam
    qc.append(UnitaryGate(V, label="V"), sys_q)                             # back to sites
    if measure:
        qc.measure(range(NQ), range(NQ))
    return qc


def exact(light7, tau=TAU_PS):
    """Closed form, used ONLY to check the circuit (gate + IBM check), never as organism input."""
    psi = light_state(light7)
    out = V @ (np.exp(-1j * E * CM_TO_RAD_PER_PS * tau) * (E / LAM) * (V.T @ psi))
    p0 = float(np.sum(np.abs(out) ** 2))
    return np.abs(out) ** 2 / max(p0, 1e-15), p0


def from_counts(counts):
    flow = np.zeros(8); tot = sum(counts.values()); n0 = 0
    for b, c in counts.items():
        b = b.replace(" ", "")
        if b[-1 - 3] == "0":                     # ancilla (qubit 3) measured 0
            flow[int(b[-3:], 2)] += c; n0 += c
    return (flow / n0 if n0 else np.full(8, 1 / 8)), n0 / tot


def measure(light7, seed, shots=SHOTS):
    """Executed with shots (simulator, or the chip if ORGANISM_QPU is set)."""
    from qiskit import transpile
    qc = transpile(circuit(light7), basis_gates=["rz", "sx", "x", "cx"], optimization_level=1)
    flow, p0 = from_counts(QL.run_counts(qc, shots, seed))
    ex_flow, ex_p0 = exact(light7)
    tvd = 0.5 * float(np.sum(np.abs(flow - ex_flow)))
    return dict(flow=flow, p0=p0, ramp=0.5 + p0, tvd=tvd, p0_err=abs(p0 - ex_p0))
