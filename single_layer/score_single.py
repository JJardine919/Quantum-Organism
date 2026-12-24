#!/usr/bin/env python3
"""Scored test of the single layer: start from the raw input, add ONE socket at a time, keep it only if the
score goes up. Rules written 2026-12-23 before the first run (hash in LOCK.txt).

JOBS (each has a known right answer)
  shapes : 150 made-up windows of 256 readings, 5 kinds (ramp, wave, step, spike, drifting noise), 30 each.
           Two independent sets: seed 1 = DEV (used to choose sockets), seed 2 = TEST (reported).
  service: real Azure LLM traffic 2024, 256-reading windows; which service was it, code or conversation?
           block1 files = DEV, block2 files = TEST (30 windows each, 15 per service).
  Windows are fed in a seeded shuffled order through one layer; the scheduler gate is forced open
  (gate-fidelity 0) so every window is processed.

SCORE  leave-one-out nearest-centroid (cosine) accuracy on 27 numbers:
  RAW      tanh(f), the layer's own input, no layer
  CARRY    the layer with every socket at gain 0 (only the carry from the last window, lam 0.5)
  NO-CARRY same with lam 0 (equals RAW by construction; shown as a check)
  ALL      every socket at its default gain
  ONE(k)   only socket k on
  GREEDY   start with no sockets; repeatedly add the socket that raises the DEV score most; stop when the best
           addition gains fewer than 2 windows. Done for lam 0.5 and lam 0; the better DEV setting is reported.

VERDICT per job, on TEST, fixed now
  LAYER HELPS    if GREEDY beats RAW by 5 points or more
  NO DIFFERENCE  if within 5 points
  LAYER HURTS    if 5 points or more below RAW
A socket is KEPT only if GREEDY chose it on DEV for at least one job. Everything else is "not earning its place
on these jobs". Two jobs, one seed each for test: a first measurement, not a distribution."""
import csv, json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import single_layer as SL
LIVE = [k for k, (_g, m) in SL.SOCKETS.items() if not m]
KINDS = ["ramp", "wave", "step", "spike", "drift"]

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
        f = H.parent / f"data_runs/azure_llm_20261221/series/llm_{svc}_block{block}.csv"
        v = np.array([float(r["value"]) for r in csv.DictReader(f.open())])
        for i in range(len(v) // 256):
            W.append(v[i * 256:(i + 1) * 256]); y.append(lab)
    o = rng.permutation(len(W)); return [W[i] for i in o], np.array(y)[o]

def loo(F, y):
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9); ok = 0; cls = sorted(set(y.tolist()))
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        C = np.array([F[m & (y == c)].mean(0) for c in cls]); C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
        ok += int(cls[int(np.argmax(C @ F[i]))] == y[i])
    return ok

def states(W, on, lam=0.5):
    L = SL.SingleLayer({k: (SL.SOCKETS[k][0] if k in on else 0.0) for k in SL.SOCKETS}, gate_fidelity=0.0, lam=lam)
    out = []
    for w in W:
        L.run_window(w); out.append(L.state.copy())
    return np.array(out)

raw = lambda W: np.array([np.tanh(SL.features(w)) for w in W])
res = {}
for job, (dev, test) in {"shapes": (shapes(1), shapes(2)), "service": (service(1), service(2))}.items():
    (Wd, yd), (Wt, yt) = dev, test; n_d, n_t = len(yd), len(yt)
    r = dict(n_dev=n_d, n_test=n_t, RAW=(loo(raw(Wd), yd), loo(raw(Wt), yt)),
             CARRY=(loo(states(Wd, []), yd), loo(states(Wt, []), yt)),
             NO_CARRY=(loo(states(Wd, [], 0.0), yd), loo(states(Wt, [], 0.0), yt)),
             ALL=(loo(states(Wd, LIVE), yd), loo(states(Wt, LIVE), yt)),
             ONE={k: (loo(states(Wd, [k]), yd), loo(states(Wt, [k]), yt)) for k in LIVE})
    best = None
    for lam in (0.5, 0.0):
        chosen, cur, path = [], loo(states(Wd, [], lam), yd), []
        while True:
            cand = {k: loo(states(Wd, chosen + [k], lam), yd) for k in LIVE if k not in chosen}
            if not cand: break
            k = max(cand, key=lambda k: (cand[k], -LIVE.index(k)))
            if cand[k] - cur < 2: break
            chosen.append(k); path.append((k, cand[k] - cur)); cur = cand[k]
        if best is None or cur > best["dev"]:
            best = dict(lam=lam, chosen=chosen, path=path, dev=cur, test=loo(states(Wt, chosen, lam), yt))
    r["GREEDY"] = best
    d = (best["test"] - r["RAW"][1]) / n_t * 100
    r["verdict"] = "LAYER HELPS" if d >= 5 else "LAYER HURTS" if d <= -5 else "NO DIFFERENCE"
    res[job] = r
kept = sorted({k for r in res.values() for k in r["GREEDY"]["chosen"]})
(H / "score_results.json").write_text(json.dumps(dict(jobs=res, kept=kept), indent=1, default=float) + "\n")
L = ["Scored test of the single layer, 2026-12-23 (rules in score_single.py, hash in LOCK.txt)", ""]
for job, r in res.items():
    pc = lambda t, n: f"{t:3d}/{n} ({t / n * 100:5.1f}%)"
    L += [f"JOB {job}: chance {100 / (5 if job == 'shapes' else 2):.0f}%      dev              test",
          *(f"  {nm:22} {pc(r[key][0], r['n_dev'])}   {pc(r[key][1], r['n_test'])}" for nm, key in
            (("raw input, no layer", "RAW"), ("carry only, no sockets", "CARRY"), ("no carry, no sockets", "NO_CARRY"), ("all sockets on", "ALL"))),
          "  one socket on at a time:"]
    L += [f"    {k:20} {pc(v[0], r['n_dev'])}   {pc(v[1], r['n_test'])}" for k, v in sorted(r["ONE"].items(), key=lambda kv: -kv[1][0])]
    g = r["GREEDY"]
    L += [f"  greedy (carry {g['lam']}): " + (" -> ".join(f"+{k} (+{d})" for k, d in g["path"]) or "no socket raised the dev score by 2 windows"),
          f"  greedy result          {pc(g['dev'], r['n_dev'])}   {pc(g['test'], r['n_test'])}", f"  VERDICT: {r['verdict']}", ""]
L.append("Sockets that earned a place on at least one job: " + (", ".join(kept) or "none"))
(H / "SCORE_REPORT.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))
