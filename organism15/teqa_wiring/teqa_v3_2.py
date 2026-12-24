"""TEQA v3.2 quantum circuit layer, ported exactly from aoi_engine_v3_2/teqa_v3_2.py
(TEQAQuantumEngine + NeuralMosaicEngine) for Big J. Domain-agnostic: the only change
is naming (votes are 'pos'/'neg', counted from 1s vs 0s exactly as before).

Split architecture (33 qubits in one statevector needs ~128 GB, so):
  genome circuit  25 qubits: RY(strength*pi*sign) -> CNOT chains q0..q10 and q11..q24
                  (+ bridges 6->16, 3->13) -> neuron rewires -> second RY(0.3*...) -> measure
  neural circuit   8 qubits: RY per neural TE, plus RY(genome_signal*pi/2) on L1_Neuronal,
                  CX/CZ wiring (TRIM28 CZ to all, piwiRNA CZ to L1s, Arc_Capsid CX) -> measure
  synaptic fusion: the genome result is injected into the neural circuit, then the
                  two votes are merged 60% genome / 40% neural.
7 mosaic neurons (L1 insertions: enhance/disrupt/invert/rewire), each runs both circuits;
a neuron votes +1 if pos > 1.1 x neg, -1 if neg > 1.1 x pos, else 0.
"""
import math, random
from dataclasses import dataclass
from typing import Dict, List
import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

N_QUBITS = 33
N_QUBITS_GENOME = 25
N_QUBITS_NEURAL = 8
DEFAULT_SHOTS = 8192
SHOCK_NORMAL = 1.2
NEURAL_CONSENSUS_THRESHOLD = 0.70

# (name, v3.2 qubit, L1 can insert) in the original ALL_TE_FAMILIES order; the order
# matters because the mosaic's random draws walk this list.
TE_FAMILIES = [
    ("BEL_Pao", 3, False), ("DIRS1", 11, False), ("Ty1_copia", 14, False), ("Ty3_gypsy", 0, False),
    ("Ty5", 13, False), ("Alu", 6, False), ("LINE", 4, False), ("Penelope", 16, False), ("RTE", 2, False),
    ("SINE", 7, False), ("VIPER_Ngaro", 8, False), ("CACTA", 12, False), ("Crypton", 10, False),
    ("Helitron", 18, False), ("hobo", 5, False), ("I_element", 1, False), ("Mariner_Tc1", 9, False),
    ("Mavericks_Polinton", 15, False), ("Mutator", 19, False), ("P_element", 17, False),
    ("PIF_Harbinger", 20, False), ("piggyBac", 21, False), ("pogo", 22, False), ("Rag_like", 24, False),
    ("Transib", 23, False), ("L1_Neuronal", 25, False), ("L1_Somatic", 29, False), ("HERV_Synapse", 27, True),
    ("SVA_Regulatory", 28, True), ("Alu_Exonization", 26, True), ("TRIM28_Silencer", 30, False),
    ("piwiRNA_Neural", 31, False), ("Arc_Capsid", 32, True),
]
QUBIT = {n: q for n, q, _ in TE_FAMILIES}
ORIGINAL_ORDER = ["BEL_Pao", "DIRS1", "Ty1_copia", "Ty3_gypsy", "Ty5", "Alu", "LINE", "Penelope", "RTE", "SINE",
    "VIPER_Ngaro", "CACTA", "Crypton", "Helitron", "hobo", "I_element", "Mariner_Tc1", "Mavericks_Polinton",
    "Mutator", "P_element", "PIF_Harbinger", "piggyBac", "pogo", "Rag_like", "Transib", "L1_Neuronal",
    "L1_Somatic", "HERV_Synapse", "SVA_Regulatory", "Alu_Exonization", "TRIM28_Silencer", "piwiRNA_Neural",
    "Arc_Capsid"]   # v3.0: qubit i holds ORIGINAL_ORDER[i]
V32_ORDER = sorted(QUBIT, key=QUBIT.get)   # v3.2: qubit i holds V32_ORDER[i]


def set_order(order):
    """Rewire in place: qubit i now holds TE order[i]. The family list order (which the
    mosaic's random draws walk) and each TE's L1 flag stay with the name."""
    global TE_FAMILIES, QUBIT
    assert sorted(order) == sorted(QUBIT) and len(order) == N_QUBITS
    pos = {n: i for i, n in enumerate(order)}
    TE_FAMILIES = [(n, pos[n], nt) for n, _, nt in TE_FAMILIES]
    QUBIT = {n: q for n, q, _ in TE_FAMILIES}


@dataclass
class L1Insertion:
    target_qubit: int
    effect: str
    rewire_target: int
    magnitude: float


@dataclass
class NeuralGenome:
    neuron_id: int
    insertions: List[L1Insertion]
    activation_modifiers: Dict[int, float]
    vote: int = 0
    confidence: float = 0.0


def make_mosaic(n_neurons=7, seed=1234):
    rng = random.Random(seed)
    neurons = []
    for i in range(n_neurons):
        n_jumps = rng.randint(2, 5)
        eligible = [q for _, q, nt in TE_FAMILIES if nt or rng.random() < 0.15]
        targets = rng.sample(eligible, min(n_jumps, len(eligible)))
        insertions, modifiers = [], {}
        for target in targets:
            effect = rng.choice(["enhance", "disrupt", "invert", "rewire"])
            magnitude = rng.uniform(0.3, 0.8)
            rewire_target = target
            if effect == "rewire":
                rewire_target = rng.choice([q for q in range(N_QUBITS) if q != target])
            insertions.append(L1Insertion(target, effect, rewire_target, magnitude))
            if effect == "enhance":
                modifiers[target] = 1.0 + magnitude
            elif effect == "disrupt":
                modifiers[target] = 1.0 - magnitude * 0.7
            elif effect == "invert":
                modifiers[target] = -1.0
            else:
                modifiers[target] = 1.0
        neurons.append(NeuralGenome(i, insertions, modifiers))
    return neurons


def neuron_activations(master, neuron):
    out = []
    for act in master:
        a = dict(act)
        qi = QUBIT.get(a["te"])
        if qi is not None and qi in neuron.activation_modifiers:
            mod = neuron.activation_modifiers[qi]
            if mod < 0:
                a["direction"] = -a["direction"]
                a["strength"] = abs(a["strength"])
            else:
                a["strength"] = float(np.clip(a["strength"] * mod, 0.0, 1.0))
        out.append(a)
    return out


def _angle(act, qi, neuron, shock_level):
    angle = act["strength"] * math.pi * (1 if act["direction"] >= 0 else -1)
    if neuron and qi in neuron.activation_modifiers:
        mod = neuron.activation_modifiers[qi]
        angle = -angle if mod < 0 else angle * mod
    if shock_level > SHOCK_NORMAL:
        angle *= min(1.5, shock_level / SHOCK_NORMAL)
    return angle


def build_genome_circuit(acts, neuron=None, shock_level=1.0):
    qc = QuantumCircuit(N_QUBITS_GENOME, N_QUBITS_GENOME)
    for act in acts:
        qi = QUBIT.get(act["te"])
        if qi is None or qi >= N_QUBITS_GENOME:
            continue
        qc.ry(_angle(act, qi, neuron, shock_level), qi)
    for i in range(10):
        qc.cx(i, i + 1)
    for i in range(11, 24):
        qc.cx(i, i + 1)
    qc.cx(6, 16)
    qc.cx(3, 13)
    if neuron:
        for ins in neuron.insertions:
            if ins.effect == "rewire" and ins.target_qubit < N_QUBITS_GENOME and ins.rewire_target < N_QUBITS_GENOME:
                qc.cx(ins.target_qubit, ins.rewire_target)
    for act in acts:
        qi = QUBIT.get(act["te"])
        if qi is None or qi >= N_QUBITS_GENOME:
            continue
        qc.ry(act["strength"] * math.pi * 0.3 * (1 if act["direction"] >= 0 else -1), qi)
    qc.measure(range(N_QUBITS_GENOME), range(N_QUBITS_GENOME))
    return qc


def build_neural_circuit(acts, neuron=None, shock_level=1.0, genome_signal=0.0):
    qc = QuantumCircuit(N_QUBITS_NEURAL, N_QUBITS_NEURAL)
    for act in acts:
        qi = QUBIT.get(act["te"])
        if qi is None or qi < N_QUBITS_GENOME:
            continue
        qc.ry(_angle(act, qi, neuron, shock_level), qi - N_QUBITS_GENOME)
    qc.ry(genome_signal * math.pi * 0.5, 0)
    qc.cx(0, 1)
    qc.cx(2, 0)
    qc.cx(3, 4)
    for nq in range(N_QUBITS_NEURAL):
        if nq != 5:
            qc.cz(5, nq)
    qc.cz(6, 0)
    qc.cz(6, 1)
    qc.cx(7, 0)
    qc.cx(7, 2)
    if neuron:
        for ins in neuron.insertions:
            src, tgt = ins.target_qubit - N_QUBITS_GENOME, ins.rewire_target - N_QUBITS_GENOME
            if ins.effect == "rewire" and 0 <= src < N_QUBITS_NEURAL and 0 <= tgt < N_QUBITS_NEURAL:
                qc.cx(src, tgt)
    for act in acts:
        qi = QUBIT.get(act["te"])
        if qi is None or qi < N_QUBITS_GENOME:
            continue
        qc.ry(act["strength"] * math.pi * 0.3 * (1 if act["direction"] >= 0 else -1), qi - N_QUBITS_GENOME)
    qc.measure(range(N_QUBITS_NEURAL), range(N_QUBITS_NEURAL))
    return qc


def analyze(counts, shots, n_qubits):
    probs = np.array(list(counts.values())) / shots
    pos = neg = 0.0
    for bits, c in counts.items():
        ones = bits.count("1")
        zeros = bits.count("0")
        if ones > zeros:
            pos += c / shots
        elif zeros > ones:
            neg += c / shots
    return {"vote_pos": float(pos), "vote_neg": float(neg),
            "shannon_entropy": float(-np.sum(probs * np.log2(probs + 1e-20))), "n_unique_states": len(counts)}


def fuse(g, n):
    """Synaptic fusion of the two compartments: 60% genome, 40% neural."""
    return {"vote_pos": g["vote_pos"] * 0.6 + n["vote_pos"] * 0.4,
            "vote_neg": g["vote_neg"] * 0.6 + n["vote_neg"] * 0.4}


def circuit_readout(acts, shots=DEFAULT_SHOTS, seed=27027, mosaic_seed=1234, shock_level=1.0):
    """Run the 7-neuron split circuit on one set of TE activations
    (list of {"te", "strength" in [0,1], "direction" in {-1,0,+1}}). Deterministic for a seed."""
    sim = AerSimulator(method="matrix_product_state", seed_simulator=seed)
    neurons = make_mosaic(7, mosaic_seed)
    spn = max(512, shots // 7)
    gs, ns = int(spn * 0.6), int(spn * 0.4)
    per = []
    for nr in neurons:
        na = neuron_activations(acts, nr)
        g = analyze(sim.run(build_genome_circuit(na, nr, shock_level), shots=gs).result().get_counts(), gs, N_QUBITS_GENOME)
        k = analyze(sim.run(build_neural_circuit(na, nr, shock_level, g["vote_pos"] - g["vote_neg"]), shots=ns).result().get_counts(), ns, N_QUBITS_NEURAL)
        f = fuse(g, k)
        nr.vote = 1 if f["vote_pos"] > f["vote_neg"] * 1.1 else (-1 if f["vote_neg"] > f["vote_pos"] * 1.1 else 0)
        per.append({"neuron": nr.neuron_id, "vote": nr.vote, **{k2: round(v, 6) for k2, v in f.items()}})
    pos = sum(1 for n in neurons if n.vote > 0)
    neg = sum(1 for n in neurons if n.vote < 0)
    direction = 1 if pos > neg else (-1 if neg > pos else 0)
    consensus = (pos if direction > 0 else neg if direction < 0 else 7 - pos - neg) / 7
    return {"direction": direction, "consensus": consensus, "neurons_pos": pos, "neurons_neg": neg,
            "gated_direction": direction if consensus >= NEURAL_CONSENSUS_THRESHOLD else 0, "per_neuron": per}
