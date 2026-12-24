"""Layer 1 as ONE executed quantum circuit (Jim, 2026-12-18).

49 qubits: 7 photosynthesis qubits (the 7 FMO chromophores) + 42 TE qubits
(the Genome Lab lineages). Order inside the circuit is Jim's layer-1 order:

  photosynthesis      light excites the 7 chromophores (RY), then the exciton
                      hops between them (FMO couplings from l3_quantum.FMO_CM,
                      Trotter steps of XX+YY hopping + site-energy phases)
  feedback loops      each TE qubit is first turned by what the genome did
                      last tick (the recurrent term G @ te + 0.2 X)
  regulatory switches + epigenetic marks, FUSED IN BY PHOTOSYNTHESIS:
                      the chromophore that feeds a TE turns it by
                      switch * (1 - mark) * potential, as a controlled
                      rotation. No exciton on that chromophore -> the switch
                      does nothing in that shot.
  transposable elements   H, then the 20 biology CX edges (Genome Lab, as is)
  loop back           one CZ from each chromophore's lead TE to the chromophore
  measure everything.

Each chromophore feeds 2 of the 14 Genome Lab blocks (6 TEs). Nothing here
has a closed-form answer inside the organism: the numbers come from shots.
Runs on the Aer simulator (matrix product state) by default. Set
ORGANISM_QPU=<ibm backend name> to send every shot to a real IBM chip
instead (slow: one queued job per circuit; uses the account in ~/.qiskit).
"""
import math, os
import numpy as np
import genome_lab as GL
from l3_quantum import FMO_CM, CM_TO_RAD_PER_PS

N_TE, N_FMO, NQ = 42, 7, 49
SHOTS = 4096
DT_PS, STEPS = 0.02, 3            # coarse Trotter: 0.06 ps of hopping (toy)
J_MIN = 25.0                      # cm^-1: couplings weaker than this are left out
C_LOOP, C_SWITCH = 0.5, 0.5       # share of a half turn (pi) each term can give

CHROMO = np.zeros(N_TE, int)      # which chromophore feeds each TE
for _b, _blk in enumerate(GL.BLOCKS_Q):
    for _q in _blk:
        CHROMO[_q] = _b // 2
LEAD = [int(np.where(CHROMO == k)[0][0]) for k in range(N_FMO)]

# physical order: chromophore k, then its 6 TEs (keeps the simulator's bonds short)
_ORDER = []
for _k in range(N_FMO):
    _ORDER.append(("f", _k)); _ORDER += [("t", int(q)) for q in np.where(CHROMO == _k)[0]]
POS_F = {k: i for i, (kind, k) in enumerate(_ORDER) if kind == "f"}
POS_T = {q: i for i, (kind, q) in enumerate(_ORDER) if kind == "t"}

_E = (np.diag(FMO_CM) - np.mean(np.diag(FMO_CM))) * CM_TO_RAD_PER_PS
HOPS = [(i, j, FMO_CM[i, j] * CM_TO_RAD_PER_PS) for i in range(N_FMO) for j in range(i + 1, N_FMO)
        if abs(FMO_CM[i, j]) >= J_MIN]


def circuit(light7, loop, drive):
    """light7: 7 values in [0, 1] (how hard light drives each chromophore).
    loop, drive: 42 values in [-1, 1] (feedback term; switch*(1-mark)*potential)."""
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(NQ, NQ)
    f, tq = POS_F, POS_T
    for k in range(N_FMO):                                   # photosynthesis: light in
        qc.ry(float(math.pi * np.clip(light7[k], 0, 1)), f[k])
    for _ in range(STEPS):                                   # exciton hopping
        for i, j, J in HOPS:
            th = float(J * DT_PS)                            # exp(-i J dt (XX+YY)/2)
            qc.rxx(th, f[i], f[j]); qc.ryy(th, f[i], f[j])
        for k in range(N_FMO):
            qc.p(float(-_E[k] * DT_PS), f[k])
    for q in range(N_TE):
        a = float(math.pi * C_LOOP * np.clip(loop[q], -1, 1))    # feedback loop
        b = float(math.pi * C_SWITCH * np.clip(drive[q], -1, 1)) # switch x (1 - mark), light-gated
        qc.ry(a + b / 2, tq[q]); qc.cx(f[CHROMO[q]], tq[q]); qc.ry(-b / 2, tq[q]); qc.cx(f[CHROMO[q]], tq[q])
        # the four gates above = RY(a) then controlled-RY(b) from the chromophore
        qc.h(tq[q])
    for a_, b_ in GL.BIO:                                    # transposable elements: biology wiring
        qc.cx(tq[a_], tq[b_])
    for k in range(N_FMO):                                   # loop back onto photosynthesis
        qc.cz(tq[LEAD[k]], f[k])
    for q in range(N_TE):
        qc.measure(tq[q], q)
    for k in range(N_FMO):
        qc.measure(f[k], N_TE + k)
    return qc


def z_from_counts(counts, n):
    z = np.zeros(n); tot = sum(counts.values())
    for b, c in counts.items():
        b = b.replace(" ", "")
        z += c * np.array([1 - 2 * (b[-1 - i] == "1") for i in range(n)])
    return z / tot


_SIM = {}


def run_counts(qc, shots, seed):
    """One place every circuit of the organism is executed."""
    name = os.environ.get("ORGANISM_QPU")
    if name:
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
        from qiskit.transpiler import generate_preset_pass_manager
        backend = QiskitRuntimeService().backend(name)
        isa = generate_preset_pass_manager(optimization_level=3, backend=backend).run(qc)
        res = SamplerV2(mode=backend).run([isa], shots=shots).result()[0]
        return res.join_data().get_counts()
    from qiskit_aer import AerSimulator
    if "mps" not in _SIM:
        # truncation 1e-6 changes <Z> by ~0.0015, ten times under the shot noise at 4096 shots
        _SIM["mps"] = AerSimulator(method="matrix_product_state", max_parallel_threads=1,
                                   mps_sample_measure_algorithm="mps_probabilities",
                                   matrix_product_state_truncation_threshold=1e-6)
    return _SIM["mps"].run(qc, shots=shots, seed_simulator=int(seed) % (2 ** 31)).result().get_counts()


def measure_l1(light7, loop, drive, seed, shots=SHOTS):
    """Returns (te_z: 42 <Z>, exciton: 7 chromophore populations in [0, 1])."""
    z = z_from_counts(run_counts(circuit(light7, loop, drive), shots, seed), NQ)
    return z[:N_TE], (1 - z[N_TE:]) / 2
