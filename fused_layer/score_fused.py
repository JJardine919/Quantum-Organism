#!/usr/bin/env python3
"""Scored test of the fused layer. Rules written 2026-12-23 BEFORE the first run (hashes in LOCK.txt).

JOBS (known right answers; same two jobs as the 12-23 single-layer test)
  shapes : 150 made-up windows of 256 readings, 5 kinds (ramp, wave, step, spike, drifting noise), 30 each.
           seed 1 = DEV (used to choose sockets), seed 2 = TEST (reported). Chance 20%.
  service: real Azure LLM traffic 2024, 256-reading windows: code service or conversation service?
           block1 files = DEV, block2 files = TEST (30 windows each). Chance 50%.
  Windows are fed in a seeded shuffled order; the scheduler gate is forced open so every window is processed.
  These jobs carry no text, so the communication socket is zero in them; it is proven by the dial test instead.

SCORE  leave-one-out nearest-centroid (cosine) accuracy:
  RAW61    the layer's own input: 27 segment averages + 34 frequency numbers, no layer
  RAW27    the 27 segment averages alone (the old input), for reference only
  CIRCUIT  readout of the fused circuit with every socket at gain 0
  ALL      every live socket at its default gain
  ONE(k)   circuit plus only socket k
  GREEDY   start from CIRCUIT; add the socket that raises the DEV score most; stop when the best addition gains
           fewer than 2 windows. A socket is KEPT only if GREEDY chose it on DEV for at least one job.

VERDICT per job on TEST, fixed now. Compare GREEDY with RAW61:
  LAYER HELPS    5 points or more above     NO DIFFERENCE  within 5 points     LAYER HURTS  5 points or more below
  If RAW61 and GREEDY are both at or below chance + 5 points, the job verdict is NO SIGNAL instead.
Two jobs, one test set each: a first measurement, not a distribution."""
import csv, json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import fused_layer as FL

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
        v = np.array([float(r["value"]) for r in csv.DictReader((H / f"data/llm_{svc}_block{block}.csv").open())])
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

def readouts(W, on):
    L = FL.FusedLayer({k: (FL.SOCKETS[k][0] if k in on else 0.0) for k in FL.SOCKETS}); out = []
    for w in W:
        L.run_window(w, force=True); out.append(L.R.copy())
    return np.array(out)

raw61 = lambda W: np.array([np.concatenate([np.tanh(FL.features(w)), FL.freq_features(w)]) for w in W])
raw27 = lambda W: np.array([np.tanh(FL.features(w)) for w in W])
SOCK = [k for k in FL.LIVE if k != "communication"]

def main():
    res = {}
    for job, chance, (dev, test) in (("shapes", 20.0, (shapes(1), shapes(2))), ("service", 50.0, (service(1), service(2)))):
        (Wd, yd), (Wt, yt) = dev, test; nd, nt = len(yd), len(yt)
        r = dict(n_dev=nd, n_test=nt, chance=chance, RAW61=(loo(raw61(Wd), yd), loo(raw61(Wt), yt)),
                 RAW27=(loo(raw27(Wd), yd), loo(raw27(Wt), yt)), CIRCUIT=(loo(readouts(Wd, []), yd), loo(readouts(Wt, []), yt)),
                 ALL=(loo(readouts(Wd, SOCK), yd), loo(readouts(Wt, SOCK), yt)),
                 ONE={k: (loo(readouts(Wd, [k]), yd), loo(readouts(Wt, [k]), yt)) for k in SOCK})
        chosen, cur, path = [], r["CIRCUIT"][0], []
        while True:
            cand = {k: loo(readouts(Wd, chosen + [k]), yd) for k in SOCK if k not in chosen}
            if not cand: break
            k = max(cand, key=lambda k: (cand[k], -SOCK.index(k)))
            if cand[k] - cur < 2: break
            chosen.append(k); path.append((k, cand[k] - cur)); cur = cand[k]
        r["GREEDY"] = dict(chosen=chosen, path=path, dev=cur, test=loo(readouts(Wt, chosen), yt))
        a, b = r["GREEDY"]["test"] / nt * 100, r["RAW61"][1] / nt * 100
        r["verdict"] = ("NO SIGNAL" if max(a, b) <= chance + 5 else "LAYER HELPS" if a - b >= 5
                        else "LAYER HURTS" if a - b <= -5 else "NO DIFFERENCE")
        res[job] = r
    kept = sorted({k for r in res.values() for k in r["GREEDY"]["chosen"]})
    (H / "score_results.json").write_text(json.dumps(dict(jobs=res, kept=kept), indent=1, default=float) + "\n")
    L = []
    for job, r in res.items():
        pc = lambda t, n: f"{t:3d}/{n} ({t / n * 100:5.1f}%)"
        L += [f"JOB {job} (chance {r['chance']:.0f}%)        dev               test"]
        L += [f"  {nm:30} {pc(r[key][0], r['n_dev'])}   {pc(r[key][1], r['n_test'])}" for nm, key in
              (("raw input (61 numbers), no layer", "RAW61"), ("old input (27 numbers), ref.", "RAW27"),
               ("circuit readout, no sockets", "CIRCUIT"), ("circuit + all sockets", "ALL"))]
        L += ["  circuit + one socket:"] + [f"    {k:28} {pc(v[0], r['n_dev'])}   {pc(v[1], r['n_test'])}"
                                            for k, v in sorted(r["ONE"].items(), key=lambda kv: -kv[1][0])]
        g = r["GREEDY"]
        L += ["  greedy: " + (" -> ".join(f"+{k} (+{d})" for k, d in g["path"]) or "no socket raised the dev score by 2 windows"),
              f"  {'greedy result':30} {pc(g['dev'], r['n_dev'])}   {pc(g['test'], r['n_test'])}", f"  VERDICT: {r['verdict']}", ""]
    L.append("Sockets that earned a place on at least one job: " + (", ".join(kept) or "none"))
    (H / "SCORE_REPORT.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__":
    main()
