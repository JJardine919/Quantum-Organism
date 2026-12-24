#!/usr/bin/env python3
"""Sets the bridge circuit up on PRACTICE seeds only, then freezes everything in tuned.json. See PREREG.md."""
import itertools, json, math, sys, time
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import fused_bridge as FB, sets as S
t0 = time.time(); assert FB.bridge_wiring() is not None, FB._WIRING_ERR
WA, yA = S.shapes(101); WB1, yB1 = S.shapes(104); WB2, yB2 = S.shapes(105); WB, yB = WB1 + WB2, np.concatenate([yB1, yB2])
CORE = ["bridge_te"]
def acc(T, W, y, on=CORE, entangle=True, tab=None):
    tab = tab or FB.table(W, T); return S.loo(FB.evaluate(FB.theta_of(tab, T, on), T, entangle), y) / len(y)
fqA = np.array([FB.freq_features(w) for w in WA])
SCAL = {"identity": ([0.0] * 34, [1.0 / FB.PLACEHOLDER_CLIP] * 34), "z-score": (fqA.mean(0).tolist(), (fqA.std(0) + 1e-6).tolist())}
grid = []
for (sn, (mu, sd)), al, a, be in itertools.product(SCAL.items(), (0.6, 1.0), (math.pi / 8, math.pi / 4, math.pi / 2), (math.pi / 8, math.pi / 4, math.pi / 2)):
    T = FB.default_tuned(); T.update(mu=mu, sd=sd, alpha=[al] * 9, beta=[math.pi / 2] + [be] * 8, a=[a] * 11)
    grid.append((acc(T, WA, yA), sn, al, a, be, T))
grid.sort(key=lambda g: -g[0]); g_acc, sn, al0, a0, be0, T = grid[0]
print(f"grid best on practice A: {g_acc:.3f}  scaling {sn}, alpha {al0}, a {a0:.3f}, beta {be0:.3f}   (worst {grid[-1][0]:.3f})", flush=True)
tabA, tabB1 = FB.table(WA, T), FB.table(WB1, T)
def unpack(v):
    t = dict(T); t["alpha"] = np.clip(v[:9], 0.05, 1.0).tolist(); t["beta"] = v[9:18].tolist(); t["a"] = v[18:].tolist(); return t
rng = np.random.default_rng(27027); v = np.concatenate([T["alpha"], T["beta"], T["a"]]); sig = np.concatenate([[0.15] * 9, [0.3] * 9, [0.15] * 11])
cur = acc(unpack(v), WA, yA, tab=tabA); best_v, best_B, accepted, STEPS = v.copy(), acc(unpack(v), WB1, yB1, tab=tabB1), 0, 60
startA, startB = cur, best_B
for step in range(STEPS):
    cand = v + sig * rng.standard_normal(len(v)); cand[:9] = np.clip(cand[:9], 0.05, 1.0); jc = acc(unpack(cand), WA, yA, tab=tabA)
    if jc >= cur:
        v, cur = cand, jc; accepted += 1; jb = acc(unpack(v), WB1, yB1, tab=tabB1)
        if jb >= best_B: best_v, best_B = v.copy(), jb
T = unpack(best_v); print(f"evolution strategy: {accepted}/{STEPS} accepted; practice A {startA:.3f} -> {acc(T, WA, yA, tab=tabA):.3f}; B1 {startB:.3f} -> {best_B:.3f}", flush=True)
KG = dict(octonion_shadow=(0.11, 0.3), j3o_collapse=(0.11, 0.3), genomic_mosaic=(0.11, 0.3), carbon_fold=(0.11, 0.3), synaptic_fusion=(0.11, 0.3),
          photosynthesis=(0.5, 1.0), switches=(0.1, 0.25), loops=(0.1, 0.25))
K = dict(T["K"]); ktab = {}
for k, vals in KG.items():
    sc = {}
    for kk in vals:
        T["K"] = dict(K, **{k: kk}); sc[kk] = acc(T, WA, yA, CORE + [k], tab=tabA)
    K[k] = max(sc, key=lambda q: (sc[q], -q)); ktab[k] = sc
T["K"] = K
XA = np.zeros((len(WA), 50)); XA[:, :34] = FB.scale_freq(tabA["fq"], T)
T["scramble_scale"] = max((0.1, 0.25, 0.5, 1.0, 2.0), key=lambda s: S.loo(S.scramble(XA, s), yA))
tabB = FB.table(WB, T); XB = np.zeros((len(WB), 50)); XB[:, :34] = FB.scale_freq(tabB["fq"], T)
chk = dict(bar=S.loo(tabB["fq"], yB) / 300, scramble=S.loo(S.scramble(XB, T["scramble_scale"]), yB) / 300, core=acc(T, WB, yB, tab=tabB),
           no_entangle=acc(T, WB, yB, entangle=False, tab=tabB), plain_bridge=acc(T, WB, yB, on=[], tab=tabB))
chk["passed"] = bool(chk["core"] >= chk["bar"] - 0.05 and chk["core"] >= chk["scramble"] - 0.05)
T["setup"] = dict(optimizer="round 2: wider 36-point grid, then (1+1) evolution strategy with doubled step sizes", steps=STEPS, accepted=accepted, seed=27027, scaling=sn,
                  grid_best=g_acc, grid_worst=grid[-1][0], start=dict(alpha=al0, a=a0, beta=be0), practice_A=acc(T, WA, yA, tab=tabA),
                  practice_B1=best_B, K_scores={k: {str(a): b for a, b in v.items()} for k, v in ktab.items()}, info_check_v2=chk,
                  seconds=round(time.time() - t0, 1))
(H / "tuned.json").write_text(json.dumps({k: v for k, v in T.items() if k != "tuned"}, indent=1) + "\n")
print(f"alpha={np.round(T['alpha'], 2).tolist()}\nbeta={np.round(T['beta'], 2).tolist()}\na={np.round(T['a'], 2).tolist()}\nK={K} scramble_scale={T['scramble_scale']}")
print(f"INFORMATION CHECK v2 (practice B, 300 windows, scored job): bar {chk['bar']:.3f}  scramble {chk['scramble']:.3f}  "
      f"core (bridge + TE) {chk['core']:.3f}  no-entanglement {chk['no_entangle']:.3f}  plain bridge {chk['plain_bridge']:.3f}  -> "
      f"{'PASS' if chk['passed'] else 'FAIL'} (rule: core within 5 points of bar and of scramble)   [{T['setup']['seconds']} s]")
