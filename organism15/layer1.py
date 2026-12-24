"""L1 Perception foundation — one ordered chain inside the fused build:

  photosynthesis -> regulatory switches -> epigenetic marks -> feedback loops
  -> transposable elements -> quantum compression -> quantum recognition

Classical simulation of the math (no quantum hardware):
  photosynthesis   light drive spread by a 128x128 Hadamard, 96D cross-section
  switches         sigmoid gates: each TE family's switch reads the light field
  marks            epigenetic silencing; an open switch demethylates its family
  feedback loops   TE activity solves x = tanh(G x + u) by fixed-point iteration
                   (G = coupling between families, spectral radius < 1)
  TEs              the converged activity per family, named as the 42 human
                   Dfam lineages, then MEASURED on the Lattice24 Genome Lab
                   42-qubit circuit (verbatim genome_lab.py: RY(strength*pi*dir),
                   H, 20 biology CX edges in firing order). <Z_q> per lineage is
                   the TE value passed on; block parity <Z_a Z_b Z_c> per
                   biology block is reported (my definition, not the lab's ZB).
  density matrix   rho = sum_i w_i |phi_i><phi_i|, w_i ~ activity^2, phi_i a
                   fixed 5-qubit signature per family -> a real mixed state
  compression      Schumacher: keep the typical subspace holding 99% of rho;
                   qubits needed vs 5, fidelity = weight kept, S(rho) = limit
  recognition      pretty-good measurement in the compressed space: probability
                   of naming which TE family produced a state, vs best guess

Honest status: the light drive, couplings and family signatures are seeded
random numbers, not measured biology. N_TE is 42 here; your notebook says 33.
"""
import numpy as np
from qiskit_aer import AerSimulator
import genome_lab as GL

N_TE = 42
QUBITS = 5
DIM = 2 ** QUBITS


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _hadamard(n_qubits):
    h = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
    H = h
    for _ in range(n_qubits - 1):
        H = np.kron(H, h)
    return H


def _psd_power(M, p, tol=1e-12):
    w, V = np.linalg.eigh(M)
    w = np.where(w > tol, w, 0.0)
    wp = np.where(w > 0, w ** p, 0.0)
    return (V * wp) @ V.T


def build_layer1(rng):
    # 1 photosynthesis
    light = rng.standard_normal(N_TE)
    photo_in = np.zeros(128); photo_in[:N_TE] = light
    photosynthesis = (_hadamard(7) @ photo_in)[:96]
    # 2 regulatory switches
    W = rng.standard_normal((N_TE, 96)) / np.sqrt(96)
    switches = _sigmoid(4.0 * (W @ photosynthesis))
    # 3 epigenetic marks (1 = silenced)
    base_marks = rng.standard_normal(N_TE)
    marks = _sigmoid(base_marks - 3.0 * switches)
    # 4 feedback loops -> 5 transposable elements
    potential = rng.standard_normal(N_TE)
    G = rng.standard_normal((N_TE, N_TE))
    G *= 0.8 / np.max(np.abs(np.linalg.eigvals(G)))      # contraction
    u = switches * (1.0 - marks) * potential
    te = np.zeros(N_TE)
    for it in range(1, 501):
        nxt = np.tanh(G @ te + u)
        if np.max(np.abs(nxt - te)) < 1e-10:
            te = nxt; break
        te = nxt
    feedback = G @ te                                    # loop signal at fixed point
    feedback_iters = it
    te_classical = te.copy()

    # 5b Genome Lab circuit: the TEs are measured on the 42-qubit biology wiring
    qc = GL.circuit(np.minimum(np.abs(te), 1.0), np.sign(te), GL.BIO)
    sim = AerSimulator(method="matrix_product_state",
                       seed_simulator=GL.SIM_SEED["direction"], max_parallel_threads=1)
    counts = sim.run(qc, shots=4096).result().get_counts()
    shots = sum(counts.values())
    bits = np.array([[1 - 2 * int(b[-1 - q]) for q in range(N_TE)] for b in counts])
    freq = np.array(list(counts.values())) / shots
    z1 = freq @ bits                                     # <Z_q> per lineage
    zb = np.array([freq @ (bits[:, a] * bits[:, b] * bits[:, c]) for a, b, c in GL.BLOCKS_Q])
    te = z1

    # 6 density matrix of the TE ensemble
    phi = rng.standard_normal((N_TE, DIM))
    phi /= np.linalg.norm(phi, axis=1, keepdims=True)
    w = te ** 2 + 1e-12; w /= w.sum()
    rho = (phi.T * w) @ phi
    evals, evecs = np.linalg.eigh(rho)
    evals, evecs = evals[::-1], evecs[:, ::-1]
    pos = evals[evals > 1e-12]
    entropy_bits = float(-np.sum(pos * np.log2(pos)))
    purity = float(np.trace(rho @ rho))

    # 7 quantum compression (Schumacher typical subspace)
    k = int(np.searchsorted(np.cumsum(evals), 0.99) + 1)
    P = evecs[:, :k]
    fidelity = float(evals[:k].sum())
    comp_qubits = int(np.ceil(np.log2(max(k, 2))))
    phi_c = phi @ P                                      # signatures in compressed space
    rho_c = (phi_c.T * w) @ phi_c; rho_c /= np.trace(rho_c)

    # 8 quantum recognition (pretty-good measurement)
    def pgm_success(vecs, weights, R):
        Rm = _psd_power(R, -0.5)
        amps = (vecs @ Rm) * np.sqrt(weights)[:, None]   # <phi_i| R^-1/2 sqrt(w_i)
        overlaps = np.einsum("ij,ij->i", amps, vecs)
        return float(np.sum(weights * overlaps ** 2))
    phi_cn = phi_c / np.linalg.norm(phi_c, axis=1, keepdims=True)
    wc = w * np.linalg.norm(phi_c, axis=1) ** 2; wc /= wc.sum()
    rho_cn = (phi_cn.T * wc) @ phi_cn
    recog_full = pgm_success(phi, w, rho)
    recog_comp = pgm_success(phi_cn, wc, rho_cn)
    guess = float(w.max())

    return dict(
        light=light, photosynthesis=photosynthesis, switches=switches, marks=marks,
        feedback=feedback, feedback_iters=feedback_iters, te=te,
        te_classical=te_classical, lineages=list(GL.NAMES), block_parity=zb,
        circuit_depth=qc.depth(), circuit_outcomes=len(counts),
        rho=rho, purity=purity, entropy_bits=entropy_bits,
        compress_k=k, compress_qubits=comp_qubits, compress_fidelity=fidelity,
        rho_compressed=rho_c,
        recog_full=recog_full, recog_compressed=recog_comp, recog_guess=guess,
    )
