#!/usr/bin/env python3
"""Scored test of single-layer Jimbo v2 (22 sockets), 2026-12-23, rules written BEFORE first run (hash in LOCK.txt).

JOB shapes : 150 windows x 256 readings, 5 kinds (ramp, wave, step, spike, drift), 30 each. Generator = the one in
             ../single_layer/score_single.py. NEW never-used seeds: 41 = DEV, 42 = TEST. Reported on TEST.
JOB service: Azure LLM 2024 code vs conversation, block1 = DEV, block2 = TEST (30 windows each). Data ALREADY USED in
             the 02:52 run, so it is reported only, not part of the verdict. 30 windows is too few anyway.
Gate forced open (gate_fidelity 0): every window is processed, in a seeded shuffled order, one layer per arm.

SCORE: leave-one-out nearest-centroid cosine accuracy (same scorer as score_single.py).
ARMS (no tuning after the lock):
  RAW        tanh(f), 27 segment means, no layer
  FREQ       the 27 standardised log-power numbers the frequency_spectrum socket computes, no layer
  RAW+FREQ   both, 54 numbers, no layer  (best plain-number bar)
  NONE       layer, every socket gain 0 (carry only)
  AS_RECEIVED  James's file as received, all 22 sockets on
  FIXED      the fixed file, all 22 sockets on
  FIXED_NO_MATH  fixed, the 6 math-core sockets at 0
  SCRAMBLE   fixed file, but every live socket's correction is replaced by a random cosine map
             cos(R [S0,f] + b) (fixed seed 777, one R per socket) rescaled to the SAME norm as the real
             correction. Same plumbing, same push size, junk math.
VERDICT on shapes TEST, fixed now:
  SOCKETS EARN THEIR PLACE  iff FIXED >= max(RAW, FREQ, RAW+FREQ) + 8 windows (about 5 points) AND FIXED >= SCRAMBLE + 8
  otherwise                 THE GAIN IS THE INPUT NUMBERS, NOT THE SOCKETS
  MATH CORE EARNS           iff FIXED >= FIXED_NO_MATH + 8
One test seed: a first measurement, not a distribution."""
import csv, json, sys, importlib.util
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; ROOT = H.parent
def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
J = load("jfix", ROOT / "single_layer_jimbo.py"); JR = load("jraw", ROOT / "single_layer_jimbo_as_received.py")
LIVE = [k for k, v in J.SOCKETS.items() if not v[1]]
MATH = ["eight_collapses", "jordan_j3o", "sacred_geometry", "exceptional_e8_f4", "hadamard_cross", "sedenion_annihilation"]

def shapes(seed):
    rng = np.random.default_rng(seed); x = np.linspace(0, 1, 256); W, y = [], []
    for k in range(150):
        fam = k % 5; a = rng.uniform(0.5, 20)
        base = [x * rng.choice([-1, 1]), np.sin(2 * np.pi * rng.integers(2, 9) * x + rng.uniform(0, 6)),
                (x > rng.uniform(.25, .75)) * rng.choice([-1.0, 1.0]),
                np.exp(-((x - rng.uniform(.15, .85)) / .03) ** 2), np.cumsum(rng.normal(0, .08, 256))][fam]
        W.append(a * (base + rng.normal(0, .08, 256)) + rng.uniform(-50, 50)); y.append(fam)
    o = rng.permutation(150); return [W[i] for i in o], np.array(y)[o]
def service(block):
    rng = np.random.default_rng(block); W, y = [], []
    for lab, svc in enumerate(("code", "conv")):
        f = ROOT.parent / f"data_runs/azure_llm_20261221/series/llm_{svc}_block{block}.csv"
        v = np.array([float(r["value"]) for r in csv.DictReader(f.open())])
        for i in range(len(v) // 256): W.append(v[i * 256:(i + 1) * 256]); y.append(lab)
    o = rng.permutation(len(W)); return [W[i] for i in o], np.array(y)[o]
def loo(F, y):
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9); ok = 0; cls = sorted(set(y.tolist()))
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        C = np.array([F[m & (y == c)].mean(0) for c in cls]); C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
        ok += int(cls[int(np.argmax(C @ F[i]))] == y[i])
    return ok
def freq27(w):
    w = np.asarray(w, float); p = np.abs(np.fft.rfft(w - w.mean())) ** 2
    f34 = np.log1p(np.array([p[i::34].mean() for i in range(34)])); f = np.array([f34[i::27].mean() for i in range(27)])
    return (f - f.mean()) / (f.std() + 1e-12)
RAW = lambda W: np.array([np.tanh(J.features(w)) for w in W])
FRQ = lambda W: np.array([freq27(w) for w in W])
def layer_states(mod, W, gains):
    L = mod.SingleLayerJimbo(gains=gains, gate_fidelity=0.0); out = []
    for w in W: L.run_window(w); out.append(L.state.copy())
    return np.array(out)
RS = np.random.default_rng(777); RMAP = {k: (RS.normal(0, 1, (27, 54)), RS.uniform(0, 2 * np.pi, 27)) for k in LIVE}
def scramble_states(W):
    L = J.SingleLayerJimbo(gate_fidelity=0.0); out = []
    for w in W:
        prev = L.state.copy(); L.run_window(w); S0, f = L._last_S0, J.features(w); conf = L._conf(f)
        S1 = S0.copy(); x = np.concatenate([S0, np.tanh(f)])
        for k in LIVE:
            R, b = RMAP[k]; r = np.cos(R @ x + b); r *= np.linalg.norm(L._last_corr[k]) / (np.linalg.norm(r) + 1e-12)
            S1 = S1 + L.gains[k] * conf * r
        L.state = np.clip(S1, -1, 1); out.append(L.state.copy())
    return np.array(out)
def arms(W):
    zero = {k: 0.0 for k in LIVE}
    return {"RAW": RAW(W), "FREQ": FRQ(W), "RAW+FREQ": np.hstack([RAW(W), FRQ(W)]),
            "NONE": layer_states(J, W, zero), "AS_RECEIVED": layer_states(JR, W, None),
            "FIXED": layer_states(J, W, None), "FIXED_NO_MATH": layer_states(J, W, {k: 0.0 for k in MATH}),
            "SCRAMBLE": scramble_states(W)}
if __name__ == "__main__":
    res = {}
    for job, (dev, test) in {"shapes": (shapes(41), shapes(42)), "service": (service(1), service(2))}.items():
        (Wd, yd), (Wt, yt) = dev, test; Ad, At = arms(Wd), arms(Wt)
        res[job] = {"n_dev": len(yd), "n_test": len(yt), **{k: (loo(Ad[k], yd), loo(At[k], yt)) for k in Ad}}
    s = res["shapes"]; bar = max(s[k][1] for k in ("RAW", "FREQ", "RAW+FREQ"))
    earn = s["FIXED"][1] >= bar + 8 and s["FIXED"][1] >= s["SCRAMBLE"][1] + 8
    math_earn = s["FIXED"][1] >= s["FIXED_NO_MATH"][1] + 8
    res["verdict"] = "SOCKETS EARN THEIR PLACE" if earn else "THE GAIN IS THE INPUT NUMBERS, NOT THE SOCKETS"
    res["math_core"] = "MATH CORE EARNS" if math_earn else "MATH CORE DOES NOT EARN"
    (H / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    L = ["Single-layer Jimbo v2 scored test, 2026-12-23 (rules: score_jimbo.py, hash: LOCK.txt)", ""]
    for job in ("shapes", "service"):
        r = res[job]; pc = lambda t, n: f"{t:3d}/{n} ({100*t/n:5.1f}%)"
        L += [f"JOB {job} (chance {100/(5 if job=='shapes' else 2):.0f}%)      dev                test"]
        L += [f"  {k:14} {pc(r[k][0], r['n_dev'])}   {pc(r[k][1], r['n_test'])}" for k in
              ("RAW", "FREQ", "RAW+FREQ", "NONE", "AS_RECEIVED", "FIXED", "FIXED_NO_MATH", "SCRAMBLE")]; L.append("")
    L += [f"VERDICT (shapes test): {res['verdict']}", f"MATH CORE: {res['math_core']}", "service: reported only (reused data, 30 windows)"]
    (H / "RESULT.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))
