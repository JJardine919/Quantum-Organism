"""DQI and inverse square root as executed circuits inside L3 (Jim 12/19: "fuse
DQI and inverse sqrt in too"). Shrunk versions of the two VQCC tasks, same
methods, small enough to run on an IBM chip and be checked exactly.

DQI (Decoded Quantum Interferometry), 9 qubits, degree l = 1
  max-XORSAT: m = 5 parity constraints b_i . x = v_i on n = 3 bits,
  B rows 100, 010, 001, 110, 011 (distinct, so weight-1 errors decode).
  1. token chain over 6 qubits (w, y1..y5): cos(th)|w> + sin(th)/sqrt5 sum_i |y_i>
  2. Z on y_i where v_i = 1               (phase (-1)^(v . y))
  3. syndrome s = B^T y                   (7 CNOTs)
  4. decode: clear y_i when s = b_i; clear w when s = 000
     (only 000 and the five rows can occur, so 4 of the 6 lookups need 2 controls)
  5. H on s, measure -> x.  y and w are measured too: on a chip, shots where
     they are not all 0 are dropped (postselection; on a perfect machine none are).
  P(x) = (cos th + sin th f(x)/sqrt5)^2 / 8 with f(x) = sum_i (-1)^(v_i + b_i.x);
  th = pi/4: E[satisfied] 60-84% depending on v (random guessing 50%).

Inverse square root, 8 qubits
  1/sqrt(n2): the exponent is split off classically (n2 = 2^e m, m in [1, 2)),
  the mantissa is looked up quantumly: 3 input qubits hold m on the grid
  m_k = 1 + k/7 as sqrt(1-f)|k> + sqrt(f)|k+1>, a QROM (Reed-Muller / ANF
  form: X, CX, CCX, CCCX) writes 1/sqrt(m_k) into 5 output qubits, and the
  shots average the two neighbours: linear interpolation by measurement.
"""
import math
import numpy as np
import quantum_l1 as QL

# ------------------------------------------------------------------ DQI
DQI_M, DQI_N = 5, 3
B = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1]])
THETA = math.pi / 4
DQI_SHOTS = 4096
W_Q, Y_Q, S_Q = 0, [1, 2, 3, 4, 5], [6, 7, 8]          # 9 qubits


def _token_chain(qc, amps, qubits):
    """sum_k amps[k] |e_k> over `qubits` (exactly one of them 1). amps real, >= 0."""
    a = np.asarray(amps, float); a = a / np.linalg.norm(a)
    qc.x(qubits[0])
    rest = 1.0
    for k in range(len(qubits) - 1):
        stay = a[k] / math.sqrt(rest) if rest > 1e-15 else 1.0
        ang = 2 * math.acos(float(np.clip(stay, -1, 1)))
        qc.cry(ang, qubits[k], qubits[k + 1]); qc.cx(qubits[k + 1], qubits[k])
        rest -= a[k] ** 2


def _mcx_on(qc, pattern, controls, target):
    """flip target when controls equal pattern (dict qubit -> bit)."""
    neg = [q for q in controls if pattern[q] == 0]
    for q in neg: qc.x(q)
    qc.mcx(list(controls), target)
    for q in neg: qc.x(q)


def dqi_circuit(v, theta=THETA):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(9, 9)
    amps = [math.cos(theta)] + [math.sin(theta) / math.sqrt(DQI_M)] * DQI_M
    _token_chain(qc, amps, [W_Q] + Y_Q)
    for i in range(DQI_M):
        if v[i]: qc.z(Y_Q[i])
    for i in range(DQI_M):
        for j in range(DQI_N):
            if B[i, j]: qc.cx(Y_Q[i], S_Q[j])
    s0, s1, s2 = S_Q
    # decode with don't-cares (101 and 111 never occur)
    _mcx_on(qc, {s0: 1, s1: 0}, [s0, s1], Y_Q[0])               # 100
    _mcx_on(qc, {s0: 0, s1: 1, s2: 0}, [s0, s1, s2], Y_Q[1])    # 010
    _mcx_on(qc, {s1: 0, s2: 1}, [s1, s2], Y_Q[2])               # 001
    _mcx_on(qc, {s0: 1, s1: 1}, [s0, s1], Y_Q[3])               # 110
    _mcx_on(qc, {s1: 1, s2: 1}, [s1, s2], Y_Q[4])               # 011
    _mcx_on(qc, {s0: 0, s1: 0, s2: 0}, [s0, s1, s2], W_Q)       # 000 -> vacuum
    for q in S_Q: qc.h(q)
    qc.measure(range(9), range(9))
    return qc


def dqi_f(x, v):
    return sum((-1) ** ((v[i] + int(B[i] @ x)) % 2) for i in range(DQI_M))


def _xbits(k):
    return np.array([(k >> j) & 1 for j in range(DQI_N)])    # s_j = bit j of x


def dqi_exact(v, theta=THETA):
    """Closed form, used ONLY to check the circuit."""
    p = np.array([(math.cos(theta) + math.sin(theta) * dqi_f(_xbits(k), v) / math.sqrt(DQI_M)) ** 2 / 8
                  for k in range(8)])
    return p / p.sum()


def dqi_from_counts(counts):
    p = np.zeros(8); kept = 0; tot = 0
    for b, c in counts.items():
        b = b.replace(" ", ""); tot += c
        if b[-6:] != "000000":            # w and y must be back to 0 (qubits 0..5)
            continue
        p[int(b[:3], 2)] += c; kept += c  # qubits 8,7,6 = s2 s1 s0
    return (p / kept if kept else np.full(8, 1 / 8)), (kept / tot if tot else 0.0)


def sat_fraction(p, v):
    return float(sum(p[k] * (DQI_M + dqi_f(_xbits(k), v)) / 2 for k in range(8)) / DQI_M)


def dqi_measure(v, seed, shots=DQI_SHOTS):
    from qiskit import transpile
    qc = transpile(dqi_circuit(v), basis_gates=["rz", "sx", "x", "cx"], optimization_level=1)
    p, kept = dqi_from_counts(QL.run_counts(qc, shots, seed))
    ex = dqi_exact(v)
    return dict(p=p, kept=kept, sat=sat_fraction(p, v), exact_sat=sat_fraction(ex, v),
                tvd=0.5 * float(np.abs(p - ex).sum()), x=int(np.argmax(p)))


# ------------------------------------------------------------ inverse sqrt
ISQ_IN, ISQ_OUT = 3, 5
ISQ_SHOTS = 4096
GRID = 1 + np.arange(8) / 7.0
Y_LO, Y_SPAN = 0.70, 0.30
LUT = np.array([int(round((1 / math.sqrt(m) - Y_LO) / Y_SPAN * (2 ** ISQ_OUT - 1))) for m in GRID])


def _yval(y):
    return Y_LO + Y_SPAN * y / (2 ** ISQ_OUT - 1)


def _anf(bits):
    """Moebius transform: truth table over 3 inputs -> ANF coefficient per monomial mask."""
    a = list(bits)
    for j in range(ISQ_IN):
        for k in range(8):
            if k >> j & 1:
                a[k] ^= a[k ^ (1 << j)]
    return a


ANF = [_anf([(LUT[k] >> o) & 1 for k in range(8)]) for o in range(ISQ_OUT)]


def isq_circuit(m):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation
    u = (float(np.clip(m, 1.0, 2.0)) - 1.0) * 7.0
    k = min(int(math.floor(u)), 7); f = u - k
    amp = np.zeros(8); amp[k] = math.sqrt(1 - f)
    if k < 7: amp[k + 1] = math.sqrt(f)
    else: amp[k] = 1.0
    qc = QuantumCircuit(ISQ_IN + ISQ_OUT, ISQ_IN + ISQ_OUT)
    qc.append(StatePreparation(amp / np.linalg.norm(amp)), list(range(ISQ_IN)))
    for o in range(ISQ_OUT):                                  # QROM, one output bit at a time
        tgt = ISQ_IN + o
        for mask in range(8):
            if not ANF[o][mask]: continue
            ctl = [j for j in range(ISQ_IN) if mask >> j & 1]
            if not ctl: qc.x(tgt)
            elif len(ctl) == 1: qc.cx(ctl[0], tgt)
            else: qc.mcx(ctl, tgt)
    qc.measure(range(ISQ_IN + ISQ_OUT), range(ISQ_IN + ISQ_OUT))
    return qc


def isq_from_counts(counts):
    est = 0.0; good = 0; tot = 0
    for b, c in counts.items():
        b = b.replace(" ", ""); tot += c
        x = int(b[-ISQ_IN:], 2); y = int(b[:ISQ_OUT], 2)
        est += c * _yval(y); good += c * (y == LUT[x])
    return est / tot, good / tot


def isq_mantissa_exact_interp(m):
    u = (float(np.clip(m, 1.0, 2.0)) - 1.0) * 7.0
    k = min(int(math.floor(u)), 7); f = u - k
    return (1 - f) * _yval(LUT[k]) + (f * _yval(LUT[k + 1]) if k < 7 else f * _yval(LUT[k]))


def inv_sqrt(n2, seed, shots=ISQ_SHOTS):
    """1/sqrt(n2): classical exponent, quantum mantissa. Returns (value, relative error vs exact, lookup ok share)."""
    from qiskit import transpile
    e = int(math.floor(math.log2(n2))); m = n2 / 2.0 ** e
    qc = transpile(isq_circuit(m), basis_gates=["rz", "sx", "x", "cx"], optimization_level=1)
    est, good = isq_from_counts(QL.run_counts(qc, shots, seed))
    val = est * 2.0 ** (-e / 2.0)
    return val, abs(val * math.sqrt(n2) - 1.0), good
