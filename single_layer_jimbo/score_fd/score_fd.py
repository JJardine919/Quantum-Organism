#!/usr/bin/env python3
"""Front-door rebuild test, single-layer Jimbo v2, 2026-12-23. Rules written and hashed (LOCK.txt) BEFORE first run.

QUESTION: with the starting state built from the 27 frequency numbers (front_door='freq') instead of the 27 segment
means, do the 22 sockets add anything ON TOP of the plain frequency numbers?
DATA: shapes job (same generator as ../score/score_jimbo.py), NEW never-used seeds 43 = DEV, 44 = TEST. Verdict on TEST.
Gate forced open, every window processed in the generator's shuffled order. One layer per arm.
SCORE: leave-one-out nearest-centroid cosine accuracy, out of 150 (chance 30). Same scorer as before.
ARMS (no tuning after the lock):
  FREQ         27 plain frequency numbers, no layer             (THE BAR)
  RAW+FREQ     segment means + frequency, 54 numbers, no layer
  OLD_DOOR     fixed file, front_door='segments', all sockets on (last build, re-measured on new seeds)
  FD_NONE      front_door='freq', every socket gain 0            (carry only: what lam=0.5 carry does to the bar)
  FD_ALL       front_door='freq', all sockets on                 (THE CANDIDATE)
  FD_NO_MATH   front_door='freq', 6 math-core sockets at 0
  FD_SCRAMBLE  front_door='freq', each live socket's correction replaced by a random cosine map of [S0, tanh(freq)]
               (seed 777), rescaled to the real correction's norm. Same plumbing, same push, junk math.
  FD_ALL_LAM0  front_door='freq', all sockets on, lam=0 (no carry between windows). DIAGNOSTIC ONLY, not in verdict.
VERDICT (TEST):
  SOCKETS EARN THEIR PLACE  iff FD_ALL >= max(FREQ, RAW+FREQ) + 8  AND  FD_ALL >= FD_SCRAMBLE + 8
  else if FD_ALL >= OLD_DOOR + 8:  FRONT DOOR FIXED, SOCKETS STILL DON'T EARN
  else                              NOTHING EARNS
  MATH CORE EARNS iff FD_ALL >= FD_NO_MATH + 8
One test seed: a first measurement, not a distribution."""
import json, importlib.util
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; ROOT = H.parent
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
J = load("jfix", ROOT / "single_layer_jimbo.py"); SC = load("sc", ROOT / "score" / "score_jimbo.py")
LIVE = [k for k, v in J.SOCKETS.items() if not v[1]]; MATH = SC.MATH
def states(W, gains=None, door="freq", lam=0.5):
    L = J.SingleLayerJimbo(gains=gains, gate_fidelity=0.0, lam=lam, front_door=door); out = []
    for w in W: L.run_window(w); out.append(L.state.copy())
    return np.array(out)
RS = np.random.default_rng(777); RMAP = {k: (RS.normal(0, 1, (27, 54)), RS.uniform(0, 2 * np.pi, 27)) for k in LIVE}
def scramble(W):
    L = J.SingleLayerJimbo(gate_fidelity=0.0, front_door="freq"); out = []
    for w in W:
        L.run_window(w); S0 = L._last_S0; conf = L._conf(J.features(w))
        S1 = S0.copy(); x = np.concatenate([S0, np.tanh(J.freq_features(w))])
        for k in LIVE:
            R, b = RMAP[k]; r = np.cos(R @ x + b); r *= np.linalg.norm(L._last_corr[k]) / (np.linalg.norm(r) + 1e-12)
            S1 = S1 + L.gains[k] * conf * r
        L.state = np.clip(S1, -1, 1); out.append(L.state.copy())
    return np.array(out)
ORDER = ("FREQ", "RAW+FREQ", "OLD_DOOR", "FD_NONE", "FD_ALL", "FD_NO_MATH", "FD_SCRAMBLE", "FD_ALL_LAM0")
def arms(W):
    return {"FREQ": SC.FRQ(W), "RAW+FREQ": np.hstack([SC.RAW(W), SC.FRQ(W)]), "OLD_DOOR": states(W, door="segments"),
            "FD_NONE": states(W, {k: 0.0 for k in LIVE}), "FD_ALL": states(W), "FD_NO_MATH": states(W, {k: 0.0 for k in MATH}),
            "FD_SCRAMBLE": scramble(W), "FD_ALL_LAM0": states(W, lam=0.0)}
if __name__ == "__main__":
    (Wd, yd), (Wt, yt) = SC.shapes(43), SC.shapes(44); Ad, At = arms(Wd), arms(Wt)
    r = {k: (SC.loo(Ad[k], yd), SC.loo(At[k], yt)) for k in ORDER}; t = {k: v[1] for k, v in r.items()}
    bar = max(t["FREQ"], t["RAW+FREQ"])
    if t["FD_ALL"] >= bar + 8 and t["FD_ALL"] >= t["FD_SCRAMBLE"] + 8: v = "SOCKETS EARN THEIR PLACE"
    elif t["FD_ALL"] >= t["OLD_DOOR"] + 8: v = "FRONT DOOR FIXED, SOCKETS STILL DON'T EARN"
    else: v = "NOTHING EARNS"
    m = "MATH CORE EARNS" if t["FD_ALL"] >= t["FD_NO_MATH"] + 8 else "MATH CORE DOES NOT EARN"
    (H / "result.json").write_text(json.dumps({"arms": r, "verdict": v, "math_core": m}, indent=1) + "\n")
    L = ["Front-door rebuild test, 2026-12-23 (rules: score_fd.py, hash: LOCK.txt). shapes, chance 30/150", "",
         "  arm            dev(43)   test(44)"] + [f"  {k:13} {r[k][0]:4d}/150  {r[k][1]:4d}/150" for k in ORDER]
    L += ["", f"VERDICT: {v}", f"MATH CORE: {m}", "FD_ALL_LAM0 is diagnostic only."]
    (H / "RESULT.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))
