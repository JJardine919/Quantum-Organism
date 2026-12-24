#!/usr/bin/env python3
"""Looked at AFTERWARDS (not part of the locked rules). No circuit is run here.
1. The locked script appended the octonion numbers UNSCALED (my error); build 3's lean was seen with them scaled
   by 0.11 x confidence. This reruns the octonion test in the build-3 form.
2. Synaptic fusion lifted the circuit by 13 points. It carries one number, the ramp = tanh(mean|w-med| / MAD).
   Does that one number help the plain frequency numbers, with no circuit?"""
import sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import fused_bridge as FB, sets as S
T = FB.load_tuned(); SETS = [("seed 2", 2, 150), ("seed 3", 3, 150), ("seed 11", 11, 150), ("seed 12", 12, 150), ("seed 13", 13, 150), ("fresh 1,000", 1000, 1000)]
rows = {k: [] for k in ("bar", "bar + octonion numbers scaled 0.11 x conf (build-3 form)", "bar + ramp (1 number)", "bar + 0.3 x ramp",
                        "ramp alone", "scramble", "scramble of (input + synaptic fusion)")}
for name, seed, n in SETS:
    W, y = S.shapes(seed, n); tab = FB.table(W, T); fq = tab["fq"]; ramp = np.sqrt(tab["C"]["synaptic_fusion"][:, :1])
    X = np.zeros((n, 50)); X[:, :34] = FB.scale_freq(fq, T); Xs = X + T["K"]["synaptic_fusion"] * tab["C"]["synaptic_fusion"]
    rows["bar"].append(S.loo(fq, y))
    rows["bar + octonion numbers scaled 0.11 x conf (build-3 form)"].append(S.loo(np.concatenate([fq, 0.11 * tab["C"]["octonion_shadow"][:, :27]], 1), y))
    rows["bar + ramp (1 number)"].append(S.loo(np.concatenate([fq, ramp], 1), y)); rows["bar + 0.3 x ramp"].append(S.loo(np.concatenate([fq, 0.3 * ramp], 1), y))
    rows["ramp alone"].append(S.loo(np.concatenate([ramp, np.ones_like(ramp)], 1), y))
    rows["scramble"].append(S.loo(S.scramble(X, T["scramble_scale"]), y)); rows["scramble of (input + synaptic fusion)"].append(S.loo(S.scramble(Xs, T["scramble_scale"]), y))
L = [__doc__.strip(), "", f"{'right answers':58}" + "".join(f"{n:>12}" for n, _, _ in SETS)]
L += [f"{k:58}" + "".join(f"{v:12d}" for v in vals) for k, vals in rows.items()]
(H / "POSTHOC.txt").write_text("\n".join(L) + "\n"); print("\n".join(L[-8:]))
