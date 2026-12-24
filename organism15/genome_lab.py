"""Lattice24 Genome Lab — 42 qubits = 42 human TE lineages in Dfam.
Verbatim from Big J CLI notebook cell 72 (genome_lab.py, prereg sha256 811b404f...).
Only addition: the numpy/hashlib imports the notebook had from earlier cells."""
import hashlib
import numpy as np
import math
from collections import defaultdict, deque
# (imports as in genome_lab.py; everything below is verbatim)

PLAN_TEXT = "Version 2 of the Lattice24 Genome Lab plan. Version 1 (sha256 d8442cd4...) was too small to resolve the ZB minus Z1 difference (interval -0.015 to 0.213 at 300 sealed trials); this version changes only the trial counts and uses fresh seeds. Arms: BIO = biology wiring; NONE = no edges; RAND = 20 degree-preserving random rewirings (seed 4100). Encoding per qubit: RY(strength*pi*direction) then H, then CX gates in topo_order, then measure all in Z. Direction task: hidden s = +1 or -1; per qubit z = 0.3*s + 0.6*N(0,1); strength = min(|z|,1); direction = sign(z); seed 4002. Stress task: calm or stressed; strength = clip(0.35 + 0.04*h + 0.1*N(0,1), 0, 1); direction +1; seed 4003. Each task: 4000 trials, split DEV 2000 (fitting) and SEALED 2000 (scored once); 400 shots per trial. Readouts, all from the same shots: VOTE = sign(P(more ones) - P(more zeros)) for direction, mean number of ones vs a DEV midpoint threshold for stress; Z1 = the 42 single-qubit Z averages; ZB = the 7 Z-type averages inside each of the 14 blocks (Z_a, Z_b, Z_c, Z_aZ_b, Z_aZ_c, Z_bZ_c, Z_aZ_bZ_c), 98 features; ZBr = ZB computed on 20 random partitions of the 42 lineages into triples (seed 6100). Z1, ZB and ZBr use one classifier: features standardized with DEV mean and sd, L2 logistic regression C = 1.0, fit on DEV, scored once on SEALED. Metric everywhere: mutual information in bits between SEALED label and prediction. Controls beside every result: shuffled labels (95th percentile over 500 permutations, seed 4200) and bootstrap 95% interval (1000 resamples, seed 4300). Pass bar for ZB on BIO direction: ZB minus Z1 has a paired bootstrap interval above 0, AND ZB beats at least 19 of the 20 ZBr partitions. Reported without a pass bar: BIO vs NONE vs RAND, and the stress task. Simulation only; no medical claims."
PLAN_HASH = "811b404fa720d1c8f8feac77888bfef395f5ba2f7eaab278bf93809216df0884"

NAMES = ("Helitron-1 Kolobok Merlin MuDR Harbinger PiggyBac Mariner Tc1 Pogo Tc2 Tigger Activator Blackjack "
         "Charlie Tag1 Tip100 hAT19 Crypton Crypton-A SVA SINE_5S-RNA_Promoter_Deu-core_L2-end Alu "
         "SINE_tRNA_Promoter_Deu-core_L2-end SINE_tRNA_Promoter_Deu-core_Unknown_LINE-dependent "
         "SINE_tRNA_Promoter_MIR-core_L2-end SINE_tRNA_Promoter_No_or_Unknown_Core_RTE-end "
         "SINE_tRNA_Promoter_No_or_Unknown_Core_Unknown_LINE-dependent L1 Tx1 Dong-R4 CR1 L2 Jockey BovB RTE-X "
         "Gypsy ERV1 ERV2 ERV3 MaLR Penelope-like_Elements DIRS").split()
N_FAM = [5, 2, 3, 7, 6, 6, 6, 5, 1, 8, 79, 5, 6, 81, 2, 54, 1, 7, 2, 7, 1, 50, 1, 1, 5, 1, 1, 145, 1, 1, 26, 14, 1, 2, 4, 25, 334, 49, 130, 57, 1, 3]
Q = {n: i for i, n in enumerate(NAMES)}

EDGES = [  # control, target, type, evidence
    ("L1", "Alu", "mobilization", "L1 ORF2p mobilizes Alu (Dewannieux et al. 2003)"),
    ("L1", "SVA", "mobilization", "L1 mobilizes SVA (Hancks et al. 2011)"),
    ("L2", "SINE_tRNA_Promoter_MIR-core_L2-end", "mobilization", "MIR shares L2 3' end (Smit & Riggs 1995)"),
    ("L2", "SINE_tRNA_Promoter_Deu-core_L2-end", "mobilization", "Deu SINE with L2 3' end"),
    ("L2", "SINE_5S-RNA_Promoter_Deu-core_L2-end", "mobilization", "Deu SINE with L2 3' end"),
    ("RTE-X", "SINE_tRNA_Promoter_No_or_Unknown_Core_RTE-end", "mobilization", "SINE with RTE 3' end"),
    ("ERV3", "MaLR", "mobilization", "MaLR non-autonomous ERV3-like (Smit 1993)"),
    ("Tigger", "Pogo", "superfamily", "Tc2 group"),
    ("Tigger", "Tc2", "superfamily", "Tc2 group"),
    ("Mariner", "Tc1", "superfamily", "Tc1-Mariner"),
    ("Charlie", "Tip100", "superfamily", "hAT"),
    ("Charlie", "Blackjack", "superfamily", "hAT"),
    ("Charlie", "Activator", "superfamily", "hAT"),
    ("Charlie", "Tag1", "superfamily", "hAT"),
    ("Charlie", "hAT19", "superfamily", "hAT"),
    ("Crypton", "Crypton-A", "superfamily", "Crypton"),
    ("ERV2", "ERV3", "superfamily", "ERV2 group"),
    ("CR1", "L2", "superfamily", "CR1 group"),
    ("L1", "Tx1", "superfamily", "L1 group"),
    ("RTE-X", "BovB", "superfamily", "RTE group"),
]
BLOCKS = [
    ("ERV2", "ERV3", "MaLR"), ("CR1", "L2", "SINE_tRNA_Promoter_MIR-core_L2-end"), ("L1", "Alu", "SVA"),
    ("RTE-X", "SINE_tRNA_Promoter_No_or_Unknown_Core_RTE-end", "BovB"), ("Tigger", "Pogo", "Tc2"),
    ("Charlie", "Tip100", "Blackjack"), ("Activator", "Tag1", "hAT19"),
    ("SINE_5S-RNA_Promoter_Deu-core_L2-end", "SINE_tRNA_Promoter_Deu-core_L2-end", "SINE_tRNA_Promoter_Deu-core_Unknown_LINE-dependent"),
    ("Mariner", "Tc1", "Kolobok"), ("Crypton", "Crypton-A", "DIRS"), ("Tx1", "Dong-R4", "Jockey"),
    ("Gypsy", "ERV1", "Penelope-like_Elements"), ("Merlin", "MuDR", "Harbinger"),
    ("Helitron-1", "PiggyBac", "SINE_tRNA_Promoter_No_or_Unknown_Core_Unknown_LINE-dependent"),
]
BLOCKS_Q = [tuple(Q[n] for n in b) for b in BLOCKS]

N_TRIALS, N_DEV, SHOTS = 4000, 2000, 400
SEED_DIR, SEED_STRESS, SEED_RAND, SEED_SHUF, SEED_BOOT, SEED_ZBR = 4002, 4003, 4100, 4200, 4300, 6100
SIM_SEED = {"direction": 40020000, "stress": 40030000}  # simulator seed = base + trial index

def topo_order(edges):
    """Kahn from the heads, ties by qubit number. Returns edges in firing order, or None if there is a cycle."""
    nodes = sorted({a for a, b in edges} | {b for a, b in edges})
    indeg = {n: 0 for n in nodes}; adj = defaultdict(list)
    for a, b in edges: adj[a].append(b); indeg[b] += 1
    ready = sorted(n for n in nodes if indeg[n] == 0); order = []
    while ready:
        n = ready.pop(0); order.append(n)
        for m in sorted(adj[n]):
            indeg[m] -= 1
            if indeg[m] == 0: ready.append(m); ready.sort()
    if len(order) != len(nodes): return None
    pos = {n: i for i, n in enumerate(order)}
    return sorted(edges, key=lambda e: (pos[e[0]], e[1]))


BIO = topo_order([(Q[a], Q[b]) for a, b, *_ in EDGES])


def rewire(edges, rng, n_swaps=500):
    """Degree-preserving target swaps: no self-loops, no duplicate edges."""
    p = [list(e) for e in edges]
    for _ in range(n_swaps):
        i, j = int(rng.integers(len(p))), int(rng.integers(len(p)))
        if i == j: continue
        (a1, b1), (a2, b2) = p[i], p[j]
        if a1 == b2 or a2 == b1: continue
        rest = {tuple(x) for k, x in enumerate(p) if k not in (i, j)}
        if (a1, b2) in rest or (a2, b1) in rest: continue
        p[i][1], p[j][1] = b2, b1
    return [tuple(x) for x in p]


def make_rand():
    rng = np.random.default_rng(SEED_RAND); out, rejected = [], 0
    while len(out) < 20:
        e = topo_order(rewire(BIO, rng))
        if e is None: rejected += 1
        else: out.append(e)
    return out, rejected


def task_inputs(task):
    if task == "direction":
        rng = np.random.default_rng(SEED_DIR)
        y = rng.choice([-1, 1], N_TRIALS)
        z = 0.3 * y[:, None] + 0.6 * rng.standard_normal((N_TRIALS, 42))
        return y, np.minimum(np.abs(z), 1.0), np.sign(z)
    rng = np.random.default_rng(SEED_STRESS)
    y = rng.integers(0, 2, N_TRIALS)
    st = np.clip(0.35 + 0.04 * y[:, None] + 0.1 * rng.standard_normal((N_TRIALS, 42)), 0, 1)
    return y, st, np.ones((N_TRIALS, 42))


def circuit(strength, direction, edges):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(42, 42)
    for q in range(42):
        qc.ry(float(strength[q] * math.pi * direction[q]), q); qc.h(q)
    for a, b in edges: qc.cx(a, b)
    qc.measure(range(42), range(42))
    return qc
