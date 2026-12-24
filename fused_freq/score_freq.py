#!/usr/bin/env python3
"""Scored test, build 3: the bar is the best plain description. Rules written 2026-12-23 BEFORE the first run
of any candidate (hashes in LOCK.txt).

THE BAR  the 34 frequency numbers alone, no layer, scored by leave-one-out nearest-centroid (cosine).
         On the five-signal-kinds TEST set (seed 2) this was already measured: 126/150. That number is the bar.

SETS     shapes: seed 1 = DEV (choosing only), seed 2 = TEST (the 126 set; it has been looked at before),
         seed 3 = FRESH (never generated or scored before this run; this is the one that confirms).
         service (Microsoft Azure LLM 2024, code or conversation): block1 = DEV, block2 = TEST. No fresh set
         exists for it, so it is reported as secondary and cannot make anything "count" on its own.

CANDIDATES
  CIRCUIT        readout of the fused circuit fed the frequency numbers alone, every socket at gain 0
  CIRCUIT+k      the same with only socket k on
  GREEDY         from CIRCUIT, add the socket that raises DEV most; stop when the best gain is under 2 windows
  PLAIN+k        no circuit: the 34 frequency numbers with socket k's correction numbers appended
                 (so a socket can earn its place without the circuit)
  controls       NO-ENTANGLE (circuit with the CZ step removed), SCRAMBLE (cos(A x + b), 65 outputs, seed 0)

WHAT COUNTS, fixed now
  A candidate COUNTS only if it beats the bar by 5 points or more (8 windows of 150) on TEST **and** on FRESH,
  each against the bar measured on that same set (TEST bar = 126; FRESH bar = whatever the 34 numbers score there).
  The circuit additionally has to beat both controls by 5 points on FRESH, or the credit goes to "any mixing".
  Within 5 points of the bar = MATCHES THE BAR (does not count). 5 or more below = WORSE THAN THE BAR.
  PLAIN+k and CIRCUIT+k are each judged on their own; no picking the best of many after the fact:
  with 7 sockets x 2 routes there are 14 chances, so a single narrow pass is reported as "one of 14, weak"."""
import csv, json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import fused_freq as FL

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

SOCK = [k for k in FL.LIVE if k != "communication"]
freq = lambda W: np.array([FL.freq_features(w) for w in W])
def run(W, on, cz=True):
    old = FL._CZ.copy()
    if not cz: FL._CZ[:] = 1.0
    try:
        L = FL.FusedLayer({k: (FL.SOCKETS[k][0] if k in on else 0.0) for k in FL.SOCKETS}); R, P, C = [], [], {k: [] for k in SOCK}
        for w in W:
            L.run_window(w, force=True); R.append(L.R.copy()); P.append(L.last_P.copy())
            for k in SOCK: C[k].append(L.last_corr[k].copy())
        return np.array(R), np.array(P), {k: np.array(v) for k, v in C.items()}
    finally: FL._CZ[:] = old
_rng = np.random.default_rng(0); _A = _rng.standard_normal((65, 80)) * 0.5; _b = _rng.uniform(0, 2 * np.pi, 65)

def score_set(W, y, chosen=None):
    n = len(y); R0, P, C = run(W, [])
    r = dict(n=n, BAR=loo(freq(W), y), CIRCUIT=loo(R0, y), NO_ENTANGLE=loo(run(W, [], cz=False)[0], y),
             SCRAMBLE=loo(np.cos(P @ _A.T + _b), y),
             CIRCUIT_plus={k: loo(run(W, [k])[0], y) for k in SOCK},
             PLAIN_plus={k: loo(np.concatenate([freq(W), C[k][:, np.abs(C[k]).sum(0) > 0]], axis=1), y) for k in SOCK})
    if chosen is not None: r["GREEDY"] = loo(run(W, chosen)[0], y)
    return r

def greedy(W, y):
    chosen, cur, path = [], loo(run(W, [])[0], y), []
    while True:
        cand = {k: loo(run(W, chosen + [k])[0], y) for k in SOCK if k not in chosen}
        if not cand: break
        k = max(cand, key=lambda k: (cand[k], -SOCK.index(k)))
        if cand[k] - cur < 2: break
        chosen.append(k); path.append((k, cand[k] - cur)); cur = cand[k]
    return chosen, path

def judge(v, bar, n):
    d = (v - bar) / n * 100
    return "beats" if d >= 5 else "worse" if d <= -5 else "matches"

def main():
    out = {}
    Wd, yd = shapes(1); chosen, path = greedy(Wd, yd)
    sets = {"dev": score_set(Wd, yd, chosen), "test": score_set(*shapes(2), chosen), "fresh": score_set(*shapes(3), chosen)}
    assert sets["test"]["BAR"] == 126, f"bar on the test set is {sets['test']['BAR']}, not 126: stop"
    cands = {"CIRCUIT": lambda s: s["CIRCUIT"], "GREEDY": lambda s: s["GREEDY"]}
    cands.update({f"CIRCUIT+{k}": (lambda s, k=k: s["CIRCUIT_plus"][k]) for k in SOCK})
    cands.update({f"PLAIN+{k}": (lambda s, k=k: s["PLAIN_plus"][k]) for k in SOCK})
    verdicts = {}
    for name, get in cands.items():
        jt, jf = judge(get(sets["test"]), sets["test"]["BAR"], 150), judge(get(sets["fresh"]), sets["fresh"]["BAR"], 150)
        counts = jt == "beats" and jf == "beats"
        if counts and name.startswith(("CIRCUIT", "GREEDY")):
            f = sets["fresh"]; counts = all((get(f) - f[c]) / 150 * 100 >= 5 for c in ("NO_ENTANGLE", "SCRAMBLE")) or "mixing"
        verdicts[name] = dict(dev=get(sets["dev"]), test=get(sets["test"]), fresh=get(sets["fresh"]), vs_bar_test=jt, vs_bar_fresh=jf,
                              counts=counts)
    Sd, yS = service(1); St, ySt = service(2); ch2, path2 = greedy(Sd, yS)
    svc = {"dev": score_set(Sd, yS, ch2), "test": score_set(St, ySt, ch2)}
    out = dict(shapes=sets, greedy_path=path, verdicts=verdicts, service=svc, service_greedy=path2,
               counted=[k for k, v in verdicts.items() if v["counts"] is True])
    (H / "score_results.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    L = ["Five signal kinds (chance 20%)                 dev   test  fresh   vs bar (test / fresh)   counts?",
         f"  THE BAR: 34 frequency numbers alone     {sets['dev']['BAR']:5d}  {sets['test']['BAR']:5d}  {sets['fresh']['BAR']:5d}",
         f"  control: circuit, no entangling step    {sets['dev']['NO_ENTANGLE']:5d}  {sets['test']['NO_ENTANGLE']:5d}  {sets['fresh']['NO_ENTANGLE']:5d}",
         f"  control: random scramble, no circuit    {sets['dev']['SCRAMBLE']:5d}  {sets['test']['SCRAMBLE']:5d}  {sets['fresh']['SCRAMBLE']:5d}"]
    for name, v in verdicts.items():
        L.append(f"  {name:38} {v['dev']:5d}  {v['test']:5d}  {v['fresh']:5d}   {v['vs_bar_test']:8} / {v['vs_bar_fresh']:8}   "
                 f"{'YES' if v['counts'] is True else 'credit to mixing' if v['counts'] == 'mixing' else 'no'}")
    L += ["  greedy on dev: " + (" -> ".join(f"+{k} (+{d})" for k, d in path) or "no socket raised the dev score by 2 windows"), "",
          "Microsoft service (chance 50%; secondary, 30 windows, no fresh set)     dev   test",
          f"  THE BAR: 34 frequency numbers alone     {svc['dev']['BAR']:5d}  {svc['test']['BAR']:5d}",
          f"  circuit, no sockets                     {svc['dev']['CIRCUIT']:5d}  {svc['test']['CIRCUIT']:5d}",
          f"  greedy ({', '.join(ch2) or 'no socket chosen'})".ljust(42) + f"{svc['dev']['GREEDY']:5d}  {svc['test']['GREEDY']:5d}",
          f"  best PLAIN+socket on dev: " + max(SOCK, key=lambda k: svc['dev']['PLAIN_plus'][k]) +
          f"  dev {max(svc['dev']['PLAIN_plus'].values())}  test {svc['test']['PLAIN_plus'][max(SOCK, key=lambda k: svc['dev']['PLAIN_plus'][k])]}", "",
          "COUNTED (beat the bar by 5 points on test AND fresh): " + (", ".join(out["counted"]) or "nothing")]
    (H / "SCORE_REPORT.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__":
    main()
