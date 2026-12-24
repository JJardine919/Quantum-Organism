#!/usr/bin/env python3
"""Sets the circuit up on the PRACTICE set only, then freezes everything in tuned.json. See PREREG.md."""
import json, math, sys, time
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import fused_tuned as FL, sets as S
t0 = time.time()
WA, yA = S.many([101, 102, 103]); WB, yB = S.many([104, 105])
tabA, tabB = FL.table(WA), FL.table(WB)
def J(T, X, y, entangle=True):
    R = FL.evaluate(X, T, entangle); acc = S.loo(R, y) / len(y); r2 = max(0.0, min(1.0, S.recover_r2(R, X[:, :34])))
    return acc + 0.5 * r2, acc, r2

# step 1: starting design, chosen on practice A from a small stated grid
SCALINGS = {"identity (numbers are already in [-1,1])": ([0.0] * 34, [1.0 / FL.PLACEHOLDER_CLIP] * 34),
            "z-score (practice A mean and spread)": (tabA["fq"].mean(0).tolist(), (tabA["fq"].std(0) + 1e-6).tolist())}
grid = []
for sname, (mu, sd) in SCALINGS.items():
    for alpha in (0.05, 0.1, 0.15, 0.3, 0.6):
        for phi in (math.pi / 2, math.pi):
            t = FL.default_tuned(); t.update(mu=mu, sd=sd, alpha=[alpha] * 4, phi=[phi] * 4, beta=[math.pi / 4] * 80)
            grid.append((J(t, FL.x_of(tabA, t), yA)[0], sname, alpha, phi, t))
grid.sort(key=lambda g: -g[0]); _, sname, a0, p0, T = grid[0]
XA, XB = FL.x_of(tabA, T), FL.x_of(tabB, T)

def unpack(v):
    t = dict(T); t["alpha"] = np.clip(v[:4], 0.02, 1.0).tolist(); t["phi"] = v[4:8].tolist(); t["beta"] = v[8:].tolist(); return t

# step 2: (1+1) evolution strategy from that start
rng = np.random.default_rng(27027)
v = np.concatenate([T["alpha"], T["phi"], T["beta"]]); sig = np.concatenate([[0.03] * 4, [0.2] * 4, [0.08] * 80])
cur = J(unpack(v), XA, yA)[0]; start = (J(unpack(v), XA, yA), J(unpack(v), XB, yB))
best_v, best_B, accepted, STEPS = v.copy(), J(unpack(v), XB, yB)[0], 0, 400
for step in range(STEPS):
    cand = v + sig * rng.standard_normal(len(v)); cand[:4] = np.clip(cand[:4], 0.02, 1.0)
    jc = J(unpack(cand), XA, yA)[0]
    if jc >= cur:
        v, cur = cand, jc; accepted += 1; jb = J(unpack(v), XB, yB)[0]
        if jb >= best_B: best_v, best_B = v.copy(), jb
T = unpack(best_v)
# socket coefficients, one socket at a time, practice A
K = {}
for k in FL.NUMERIC:
    sc = {}
    for kk in (0.11, 0.3, 1.0):
        T["K"] = dict(T["K"], **{k: kk}); sc[kk] = S.loo(FL.evaluate(FL.x_of(tabA, T, [k]), T), yA)
    K[k] = max(sc, key=lambda q: (sc[q], -q))
T["K"] = dict({k: FL.PLACEHOLDER_SOCKET_COEFF for k in FL.LIVE}, **K); T["K"]["communication"] = 1.0
# scramble control tuned with the same objective on practice A
def Jscr(scale, X, y):
    R = S.scramble(X, scale); return S.loo(R, y) / len(y) + 0.5 * max(0.0, min(1.0, S.recover_r2(R, X[:, :34])))
T["scramble_scale"] = max((0.05, 0.1, 0.25, 0.5, 1.0, 2.0), key=lambda s: Jscr(s, XA, yA))
# information check on practice B
RB = FL.evaluate(XB, T); r2_c = S.recover_r2(RB, XB[:, :34]); r2_n = S.recover_r2(FL.evaluate(XB, T, False), XB[:, :34])
r2_s = S.recover_r2(S.scramble(XB, T["scramble_scale"]), XB[:, :34])
T["setup"] = dict(optimizer="grid of 20 starting designs, then (1+1) evolution strategy", scaling=sname, start_alpha=a0, start_phi=p0, steps=STEPS, accepted=accepted, seed=27027,
                  objective="accuracy + 0.5*R2 on practice A; kept the accepted step with the best objective on practice B",
                  start_A=dict(objective=start[0][0], accuracy=start[0][1], r2=start[0][2]),
                  start_B=dict(objective=start[1][0], accuracy=start[1][1], r2=start[1][2]),
                  final_A=dict(zip(("objective", "accuracy", "r2"), J(T, XA, yA))),
                  final_B=dict(zip(("objective", "accuracy", "r2"), J(T, XB, yB))),
                  bar_A=S.loo(tabA["fq"], yA) / len(yA), bar_B=S.loo(tabB["fq"], yB) / len(yB),
                  scramble_B=S.loo(S.scramble(XB, T["scramble_scale"]), yB) / len(yB),
                  info_check=dict(r2_circuit=r2_c, r2_no_entangle=r2_n, r2_scramble=r2_s, passed=bool(r2_c > r2_s)),
                  seconds=round(time.time() - t0, 1))
(H / "tuned.json").write_text(json.dumps({k: v for k, v in T.items() if k != "tuned"}, indent=1) + "\n")
s = T["setup"]
print(f"tuned in {s['seconds']} s: start = {sname}, alpha {a0}, phi {p0:.2f}; {accepted}/{STEPS} steps accepted")
print(f"alpha={np.round(T['alpha'], 3).tolist()} phi={np.round(T['phi'], 3).tolist()} |beta|={np.linalg.norm(T['beta']):.3f} K={T['K']} scramble_scale={T['scramble_scale']}")
print(f"practice A: accuracy {s['start_A']['accuracy']:.3f} -> {s['final_A']['accuracy']:.3f}, R2 {s['start_A']['r2']:.3f} -> {s['final_A']['r2']:.3f} (bar {s['bar_A']:.3f})")
print(f"practice B: accuracy {s['start_B']['accuracy']:.3f} -> {s['final_B']['accuracy']:.3f}, R2 {s['start_B']['r2']:.3f} -> {s['final_B']['r2']:.3f} (bar {s['bar_B']:.3f}, scramble {s['scramble_B']:.3f})")
print(f"INFORMATION CHECK (practice B, linear recovery of the 34 inputs from the readout): circuit R2={r2_c:.4f}, "
      f"no-entanglement R2={r2_n:.4f}, scramble R2={r2_s:.4f} -> {'PASS' if r2_c > r2_s else 'FAIL'}")
