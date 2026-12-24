#!/usr/bin/env python3
"""Looked at AFTERWARDS (not part of the locked rules): controls that could explain the shapes result away."""
import sys, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import fused_layer as FL, score_fused as S
(Wd, yd), (Wt, yt) = S.shapes(1), S.shapes(2)
def circ(W, cz=True, sock=()):
    old = FL._CZ.copy()
    if not cz: FL._CZ[:] = 1.0
    try: return S.readouts(W, list(sock))
    finally: FL._CZ[:] = old
rng = np.random.default_rng(0); A = rng.standard_normal((65, 80)) * 0.5; b = rng.uniform(0, 2 * np.pi, 65)
def P80(W):
    out = []
    for w in W:
        sc, r1, pk = FL.gate_score(w); out.append(np.concatenate([np.tanh(FL.features(w)), FL.freq_features(w), np.zeros(16), [sc, r1, pk]]))
    return np.array(out)
rows = [("raw input, 61 numbers (locked baseline)", S.raw61),
        ("frequency numbers only, 34, as fed", lambda W: np.array([FL.freq_features(w) for w in W])),
        ("circuit, no sockets (locked)", lambda W: circ(W)),
        ("circuit with the entangling step removed", lambda W: circ(W, cz=False)),
        ("random scramble: cos(A x + b), 65 outputs, no circuit", lambda W: np.cos(P80(W) @ A.T + b)),
        ("circuit + synaptic fusion (locked greedy)", lambda W: circ(W, sock=["synaptic_fusion"])),
        ("no-entangling circuit + synaptic fusion", lambda W: circ(W, cz=False, sock=["synaptic_fusion"]))]
L = ["Looked at afterwards, 2026-12-23. Job: five signal kinds, chance 20%. Same scorer as the locked test.", ""]
for nm, fn in rows:
    L.append(f"  {nm:55} dev {S.loo(fn(Wd), yd):3d}/150   test {S.loo(fn(Wt), yt):3d}/150")
print("\n".join(L)); (H / "POSTHOC.txt").write_text("\n".join(L) + "\n")
