"""L3 quantum math, run every tick inside the fused calculation.

  Lindblad   FMO light-harvesting complex (7 sites, Adolphs & Renger 2006
             Hamiltonian as used by Ishizaki & Fleming 2009) with pure
             dephasing, a sink at site 3 and recombination loss. Transfer
             efficiency vs dephasing is environment-assisted quantum transport
             (Rebentrost, Mohseni, Aspuru-Guzik 2009; Plenio & Huelga 2008).
             The organism's stress sets the dephasing; the efficiency sets
             photosynthesis gain in L1 next tick.
  Hilbert    10-qubit state from the measured TEs (RY layer, CZ chain, RY
             layer), exact state vector.
  MPS        that state as a matrix product state by successive SVD, bond
             dimension chi; truncation fidelity; entanglement entropy at
             every cut (ebits) = binding; mutual information of the halves.
  ZX         a 4-qubit slice of the circuit as a ZX diagram; rewrite
             (graph-like colour change, spider fusion, identity removal,
             self-loops) before run; the rewritten diagram is contracted and
             must equal the original circuit's matrix up to a scalar.
  Stabilizer Hamming [7,4] code (the classical code behind the Steane code):
             workspace sign bits are encoded, syndromes checked every tick,
             single flips corrected.
"""
import numpy as np
from scipy.linalg import expm

# ---------------------------------------------------------------- Lindblad
FMO_CM = np.array([
    [12410, -87.7, 5.5, -5.9, 6.7, -13.7, -9.9],
    [-87.7, 12530, 30.8, 8.2, 0.7, 11.8, 4.3],
    [5.5, 30.8, 12210, -53.5, -2.2, -9.6, 6.0],
    [-5.9, 8.2, -53.5, 12320, -70.7, -17.0, -63.3],
    [6.7, 0.7, -2.2, -70.7, 12480, 81.1, -1.3],
    [-13.7, 11.8, -9.6, -17.0, 81.1, 12630, 39.7],
    [-9.9, 4.3, 6.0, -63.3, -1.3, 39.7, 12440]])
CM_TO_RAD_PER_PS = 2 * np.pi * 2.99792458e-2      # 1 cm^-1 = 0.18836 rad/ps
KAPPA_SINK = 1.0      # ps^-1, site 3 -> reaction centre
GAMMA_LOSS = 1e-3     # ps^-1, exciton recombination (1 ns)
T_PS = 5.0


def _liouvillian(gamma_cm):
    n = 9                                   # 7 sites, ground (loss), sink
    H = np.zeros((n, n), complex)
    H[:7, :7] = (FMO_CM - np.mean(np.diag(FMO_CM)) * np.eye(7)) * CM_TO_RAD_PER_PS
    Ls = []
    g = gamma_cm * CM_TO_RAD_PER_PS
    for j in range(7):
        P = np.zeros((n, n)); P[j, j] = 1; Ls.append(np.sqrt(g) * P)            # dephasing
        Lg = np.zeros((n, n)); Lg[7, j] = 1; Ls.append(np.sqrt(2 * GAMMA_LOSS) * Lg)
    Lk = np.zeros((n, n)); Lk[8, 2] = 1; Ls.append(np.sqrt(2 * KAPPA_SINK) * Lk)  # site 3 -> sink
    I = np.eye(n)
    # vec(A rho B) = (B^T kron A) vec(rho), column stacking
    L = -1j * (np.kron(I, H) - np.kron(H.T, I))
    for Lj in Ls:
        LdL = Lj.conj().T @ Lj
        L += np.kron(Lj.conj(), Lj) - 0.5 * np.kron(I, LdL) - 0.5 * np.kron(LdL.T, I)
    return L


_PROP_CACHE = {}


def lindblad_fmo(gamma_cm, t_ps=T_PS):
    """Exciton starts on site 1. Returns sink yield after t_ps, trace, min eigenvalue."""
    key = round(float(gamma_cm), 3)
    if key not in _PROP_CACHE:
        _PROP_CACHE[key] = expm(_liouvillian(key) * t_ps)
    rho0 = np.zeros((9, 9), complex); rho0[0, 0] = 1
    rho = (_PROP_CACHE[key] @ rho0.reshape(-1, order="F")).reshape(9, 9, order="F")
    ev = np.linalg.eigvalsh((rho + rho.conj().T) / 2)
    return dict(efficiency=float(rho[8, 8].real), trace=float(np.trace(rho).real),
                min_eig=float(ev.min()), rho=rho)


# ------------------------------------------------------------- Hilbert/MPS
NQ = 10


def te_state(te_q):
    """10 qubits: RY(pi/2 * x) layer, CZ chain, RY(pi/2 * y) layer, exact."""
    a = np.resize(te_q, 2 * NQ)
    psi = np.array([1.0])
    for x in a[:NQ]:
        t = np.pi / 2 * x
        psi = np.kron(psi, [np.cos(t / 2), np.sin(t / 2)])
    psi = psi.reshape([2] * NQ)
    for q in range(NQ - 1):                  # CZ on (q, q+1)
        idx = [slice(None)] * NQ; idx[q] = 1; idx[q + 1] = 1
        psi[tuple(idx)] *= -1
    for q, y in enumerate(a[NQ:]):
        t = np.pi / 2 * y
        R = np.array([[np.cos(t / 2), -np.sin(t / 2)], [np.sin(t / 2), np.cos(t / 2)]])
        psi = np.moveaxis(np.tensordot(R, psi, axes=([1], [q])), 0, q)
    return psi.reshape(-1)


def mps(psi, chi=4):
    """Left-canonical MPS by successive SVD with bond dimension chi."""
    n = int(np.log2(psi.size))
    cores, ent, kept = [], [], 1.0
    M = psi.reshape(1, -1); r = 1
    for q in range(n - 1):
        M = M.reshape(r * 2, -1)
        U, s, Vh = np.linalg.svd(M, full_matrices=False)
        p = s ** 2 / np.sum(s ** 2); p = p[p > 1e-15]
        ent.append(float(-np.sum(p * np.log2(p))))
        k = min(chi, len(s))
        kept *= float(np.sum(s[:k] ** 2) / np.sum(s ** 2))
        cores.append(U[:, :k].reshape(r, 2, k))
        M = s[:k, None] * Vh[:k]; r = k
    cores.append(M.reshape(r, 2, 1))
    out = cores[0]
    for c in cores[1:]:
        out = np.tensordot(out, c, axes=([-1], [0]))
    approx = out.reshape(-1)
    fid = float(abs(np.vdot(psi, approx)) ** 2 / (np.vdot(approx, approx).real + 1e-300))
    mid = ent[n // 2 - 1]
    return dict(fidelity=fid, ebits=ent, mid_ebits=mid, mutual_info=2 * mid, chi=chi)


# ------------------------------------------------------------------- ZX
class ZX:
    """Tiny ZX-diagram: spiders (Z/X with phase), boundaries, simple or Hadamard
    edges. Rewrites are only the sound ones listed in the module docstring."""

    def __init__(self):
        self.v = {}      # id -> [kind, phase]; kind in Z, X, B
        self.e = []      # [u, w, hadamard?]
        self.inputs, self.outputs = [], []
        self._n = 0

    def add(self, kind, phase=0.0):
        self._n += 1; self.v[self._n] = [kind, phase % (2 * np.pi)]; return self._n

    def edge(self, u, w, h=False):
        self.e.append([u, w, h])

    def tensor(self):
        """Contract to the matrix <outputs| D |inputs> (column = inputs bits)."""
        idx = {}
        ops = []
        H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        legs = {u: [] for u in self.v}
        nxt = [0]

        def new():
            nxt[0] += 1; return nxt[0]
        for (u, w, h) in self.e:
            if u == w:                                   # self-loop
                a, b = new(), new(); legs[u] += [a, b]
                if h:
                    ops += [H, [a, b]]
                else:
                    ops += [np.eye(2), [a, b]]
                continue
            a = new(); legs[u].append(a)
            if h:
                b = new(); legs[w].append(b); ops += [H, [a, b]]
            else:
                legs[w].append(a)
        for u, (kind, ph) in self.v.items():
            n = len(legs[u])
            if kind == "B":
                continue
            T = np.zeros([2] * n, complex)
            T[(0,) * n] = 1; T[(1,) * n] = np.exp(1j * ph)
            if kind == "X":
                for k in range(n):
                    T = np.moveaxis(np.tensordot(H, T, axes=([1], [k])), 0, k)
            ops += [T, legs[u]]
        out_legs = [legs[b][0] for b in self.outputs] + [legs[b][0] for b in self.inputs]
        res = np.einsum(*ops, out_legs, optimize="greedy")
        k = len(self.outputs)
        return res.reshape(2 ** k, -1)

    def simplify(self):
        n0 = sum(1 for k in self.v.values() if k[0] != "B")
        # colour change: X spider -> Z spider, toggle Hadamard on its edges
        for u, vv in self.v.items():
            if vv[0] == "X":
                vv[0] = "Z"
                for ed in self.e:
                    if u in ed[:2] and ed[0] != ed[1]:
                        ed[2] = not ed[2]
        changed = True
        while changed:
            changed = False
            for i, (u, w, h) in enumerate(self.e):    # fuse Z-Z on simple edges
                if u != w and not h and self.v[u][0] == "Z" and self.v[w][0] == "Z":
                    self.v[u][1] = (self.v[u][1] + self.v[w][1]) % (2 * np.pi)
                    del self.e[i]
                    for ed in self.e:
                        if ed[0] == w: ed[0] = u
                        if ed[1] == w: ed[1] = u
                    del self.v[w]; changed = True; break
            if changed:
                continue
            for i, (u, w, h) in enumerate(self.e):    # self-loops
                if u == w:
                    if h:
                        self.v[u][1] = (self.v[u][1] + np.pi) % (2 * np.pi)
                    del self.e[i]; changed = True; break
            if changed:
                continue
            for u, (kind, ph) in list(self.v.items()):  # identity removal
                inc = [ed for ed in self.e if u in ed[:2]]
                if kind == "Z" and abs(ph) < 1e-12 and len(inc) == 2 and all(ed[0] != ed[1] for ed in inc):
                    a = inc[0][0] if inc[0][1] == u else inc[0][1]
                    b = inc[1][0] if inc[1][1] == u else inc[1][1]
                    h = inc[0][2] ^ inc[1][2]
                    self.e = [ed for ed in self.e if u not in ed[:2]] + [[a, b, h]]
                    del self.v[u]; changed = True; break
        n1 = sum(1 for k in self.v.values() if k[0] != "B")
        return n0, n1


def zx_circuit(phases, cx_pairs, nq=4):
    """RZ(phase_q) on each wire, H on each wire, then CX gates. Returns the ZX
    diagram and the circuit's own matrix (built with numpy, independently)."""
    D = ZX()
    ins = [D.add("B") for _ in range(nq)]; D.inputs = ins
    last = list(ins); pend_h = [False] * nq
    for q in range(nq):
        z = D.add("Z", phases[q]); D.edge(last[q], z); last[q] = z
        pend_h[q] = True                         # H on the next edge of this wire
    for c, t in cx_pairs:
        zc = D.add("Z"); D.edge(last[c], zc, pend_h[c]); pend_h[c] = False; last[c] = zc
        xt = D.add("X"); D.edge(last[t], xt, pend_h[t]); pend_h[t] = False; last[t] = xt
        D.edge(zc, xt)
    outs = [D.add("B") for _ in range(nq)]; D.outputs = outs
    for q in range(nq):
        D.edge(last[q], outs[q], pend_h[q])
    # independent matrix: qubit 0 = most significant bit
    Hm = np.array([[1, 1], [1, -1]]) / np.sqrt(2)

    def on(q, G):
        ops = [np.eye(2)] * nq; ops[q] = G
        M = ops[0]
        for o in ops[1:]:
            M = np.kron(M, o)
        return M
    U = np.eye(2 ** nq, dtype=complex)
    for q in range(nq):
        U = on(q, np.diag([1, np.exp(1j * phases[q])])) @ U
    for q in range(nq):
        U = on(q, Hm) @ U
    for c, t in cx_pairs:
        C = np.zeros((2 ** nq, 2 ** nq))
        for i in range(2 ** nq):
            bits = [(i >> (nq - 1 - k)) & 1 for k in range(nq)]
            if bits[c]:
                bits[t] ^= 1
            C[sum(b << (nq - 1 - k) for k, b in enumerate(bits)), i] = 1
        U = C @ U
    return D, U


def _equal_up_to_scalar(A, B):
    i = np.unravel_index(np.argmax(np.abs(B)), B.shape)
    if abs(A[i]) < 1e-12:
        return False, np.inf
    err = float(np.max(np.abs(A / A[i] * B[i] - B)))
    return err < 1e-9, err


def zx_check(te_q, cx_pairs=((0, 1), (1, 2), (2, 3), (0, 2))):
    phases = np.pi * np.asarray(te_q[:4])
    D, U = zx_circuit(phases, cx_pairs)
    before = D.tensor()
    ok0, e0 = _equal_up_to_scalar(before, U)
    n0, n1 = D.simplify()
    after = D.tensor()
    ok1, e1 = _equal_up_to_scalar(after, U)
    return dict(ok=ok0 and ok1, err=max(e0, e1), spiders_before=n0, spiders_after=n1)


# ------------------------------------------------------------- Stabilizer
HAM_G = np.array([[1, 1, 0, 1], [1, 0, 1, 1], [1, 0, 0, 0], [0, 1, 1, 1],
                  [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
HAM_H = np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]])


def ham_encode(bits4):
    return HAM_G @ np.asarray(bits4, int) % 2


def ham_correct(code7):
    c = np.asarray(code7, int).copy()
    s = HAM_H @ c % 2
    pos = int(s[0] + 2 * s[1] + 4 * s[2])
    if pos:
        c[pos - 1] ^= 1
    return c, pos, c[[2, 4, 5, 6]]
