#!/usr/bin/env python3
"""Setup on PRACTICE seeds only (101, 104, 105), then frozen in tuned.json. See PREREG.md."""
import itertools, json, math, sys, time
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import fused_teqa as FT, fused_bridge as FB, sets as S
t0 = time.time(); WA, yA = S.shapes(101); WB, yB = S.many([104, 105]); tabA, tabB = FT.build(WA), FT.build(WB)
acc = lambda T, tab, y, on=(), ent=True: S.loo(FT.readout(tab, T, list(on), entangle=ent)[0], y) / len(y)
SCAL = {"identity": ([0.0] * 34, [0.4] * 34), "z-score": (tabA["fq"].mean(0).tolist(), (tabA["fq"].std(0) + 1e-6).tolist())}
grid = []
for (sn, (mu, sd)), al, be in itertools.product(SCAL.items(), (0.5, 1.0), (0.0, math.pi / 4)):
    T = FT.default_tuned(); T.update(mu=mu, sd=sd, alpha=al, beta=be); grid.append((acc(T, tabA, yA), sn, al, be, T))
grid.sort(key=lambda g: -g[0]); g_acc, sn, al, be, T = grid[0]; K = dict(T["K"]); ks = {}
for k in ("octonion_shadow", "j3o_collapse", "genomic_mosaic", "carbon_fold", "synaptic_fusion"):
    sc = {}
    for kk in (0.11, 0.3):
        T["K"] = dict(K, **{k: kk}); sc[kk] = acc(T, tabA, yA, [k])
    K[k] = max(sc, key=lambda q: (sc[q], -q)); ks[k] = {str(a): b for a, b in sc.items()}
T["K"] = K; XA, XB = FT.x_of(tabA, T, []), FT.x_of(tabB, T, [])
T["scramble_scale"] = max((0.1, 0.25, 0.5, 1.0, 2.0), key=lambda s: S.loo(S.scramble(XA, s), yA))
chk = dict(bar=S.loo(tabB["fq"], yB) / 300, scramble=S.loo(S.scramble(XB, T["scramble_scale"]), yB) / 300, master=acc(T, tabB, yB),
           no_entangle=acc(T, tabB, yB, ent=False))
chk["passed"] = bool(chk["master"] >= chk["bar"] - 0.05 and chk["master"] >= chk["scramble"] - 0.05)
T["setup"] = dict(method="grid of 8 on practice A, K grid, no optimizer steps", scaling=sn, grid=[(round(g[0], 4), g[1], g[2], round(g[3], 3)) for g in grid],
                  K_scores=ks, info_check_v2=chk, seconds=round(time.time() - t0, 1))
(H / "tuned.json").write_text(json.dumps({k: v for k, v in T.items() if k != "tuned"}, indent=1) + "\n")
print("grid (practice A accuracy, scaling, alpha, beta):", T["setup"]["grid"]); print("K:", K, "scramble scale", T["scramble_scale"])
print(f"INFORMATION CHECK v2 (practice B, 300 windows): bar {chk['bar']:.3f}  scramble {chk['scramble']:.3f}  master circuit {chk['master']:.3f}  "
      f"no entanglement {chk['no_entangle']:.3f} -> {'PASS' if chk['passed'] else 'FAIL'}   [{T['setup']['seconds']} s]")
