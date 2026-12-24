#!/usr/bin/env python3
"""Stream job (leak / drift) locked test of CARRY, single-layer Jimbo v2 (SCAFFOLD, not a verified organism), 2026-12-23.
Rules written and hashed (LOCK.txt) BEFORE test data is generated or any Jimbo arm is run. One run, no retuning.

LABEL: scaffold. Exact classical numpy simulation. No quantum advantage, organismhood or meaning claimed.
CODE UNDER TEST: ../single_layer_jimbo.py, read-only (hash in LOCK). Front door 'freq', spike-gate fix, real quantum_form,
  TE threaded through the math core. Mosaic steps 6 (Jim 12-23, same as score_5seed). Original as_received untouched.

WHY: the 5-seed run said carry 0.5 is wrong for SHAPES (each window is its own thing). Carry exists for STREAMS, where the
  evidence for "what is happening" builds up over many windows. This job is built so one window alone is weak evidence.

JOB (3 classes, chance 50 of 150):
  15 streams per seed, 5 per class, class order shuffled. Each stream = 10 consecutive 256-reading windows (2560 readings).
  Every class shares a base: AR(1) noise (phi 0.5, sd 1) + a stream-constant sine (period 20-60, amp 0.3).
  STEADY  base only.
  LEAK    base minus a steady decline, total drop per window U(1.5, 3.0) (deterministic, one direction, never recovers).
  DRIFT   base plus a random walk, step sd U(0.06, 0.10) per reading (wanders, no fixed direction).
  Then a stream-wide scale U(0.5, 20) and offset U(-50, 50). Both front doors normalise each window (median/MAD, z-scored
  log power), so level does not carry across windows: only memory can stack the weak per-window evidence.
  The layer runs ALL 150 windows back to back in stream order WITHOUT reset (as deployed), so carry also bleeds across
  stream boundaries. That cost is part of the test.
SEEDS: calibration 6200 (bars only, no Jimbo arm, done before the lock, CALIBRATION.txt). Attempt 1 (amp 0.8,
  drop 0.6-1.2, step 0.03-0.05) was below chance on every bar (CAL_attempt1.txt): signal raised to the values above,
  chosen on seed 6200 bars only, because no-memory 84 vs running-average 94 makes it a real carry job, not at ceiling.
  NOTE: FREQ alone sits near chance here (log power loses the direction of a leak); the freq door is handicapped on this
  job by design of the door, not of the test. Test 6211-6215, never used.
  Junk map seed 779 (new). Gate forced open (gate_fidelity 0). One fresh layer per arm per seed.
SCORE: leave-one-STREAM-out nearest-centroid cosine accuracy, out of 150. All 10 windows of a window's own stream are held
  out of the centroids, so no stream can vote for itself.

ARMS (L = carry lam; S0 = v27 + L*(S_prev - v27)):
  bars, no Jimbo   FREQ, RAW+FREQ                          (no memory)
                   EMA_L_FREQ, EMA_L_RAW+FREQ, L in .25 .5 (plain running average, same formula as Jimbo's carry)
                   BAR_NOCARRY = max(FREQ, RAW+FREQ); BAR_EMA_L = max(EMA_L_*); BAR_ALL = max of all six, per seed.
  Jimbo            ALL_L, NOMATH_L, JUNK_L for L in 0 .25 .5
                   OFF_<piece>_L for hadamard_cross, sedenion_annihilation, exceptional_e8_f4 (the three on trial), all L
                   SOCK0_L0.5 (every socket 0), OLDDOOR_L0.5 (segment door)

VERDICTS (fixed now). M = 5, PM = 3. "on 4/5" = on at least 4 of 5 seeds. No averaging in any verdict.
  V0 IS THIS A CARRY JOB: AVERAGING HELPS iff max(BAR_EMA_.25, BAR_EMA_.5) >= BAR_NOCARRY + M on 4/5. Else the job did
     not need memory and V1/V2 are void (reported, not trusted).
  V1 CARRY FOR JIMBO: L in {.25,.5} WINS iff ALL_L >= ALL_L0 + M on 4/5 (both may win). Else CARRY HURTS iff ALL_L0 >= both
     ALL_.25 and ALL_.5 + M on 4/5. Else NO CLEAR CARRY SETTING.
  V2 WHO OWNS THE CARRY GAIN: for each winning L, JIMBO'S CARRY ADDS iff ALL_L >= BAR_EMA_L + M AND >= JUNK_L + M on 4/5.
     Else PLAIN AVERAGING DOES IT.
  V3 SOCKETS (stream job): EARN iff some candidate (ALL_*, NOMATH_*, OFF_*) >= BAR_ALL + M AND >= JUNK_(same L) + M on 4/5.
     ~18 candidates tried: a pass is a lead to confirm on new seeds, not the design.
  V4 PIECES: delta = OFF_piece_L - ALL_L. DRAGS iff delta >= +PM on 4/5; EARNS iff <= -PM on 4/5; else UNDETERMINED.
  These verdicts cover the STREAM job only. The shape-job verdicts in ../score_5seed stand separately."""
import json, sys, importlib.util
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; ROOT = H.parent
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
J = load("jfix", ROOT / "single_layer_jimbo.py"); SC = load("sc", ROOT / "score" / "score_jimbo.py")
J.PLACEHOLDER_MOSAIC_STEPS = 6
CAL_SEED = 6200; SEEDS = [6211, 6212, 6213, 6214, 6215]; LAMS = [0.0, 0.25, 0.5]; M = 5; PM = 3
NS, NW, WL = 15, 10, 256
LIVE = [k for k, v in J.SOCKETS.items() if not v[1]]
MATH = ["eight_collapses", "jordan_j3o", "sacred_geometry", "exceptional_e8_f4", "sedenion_annihilation", "hadamard_cross"]
TRIAL = ["hadamard_cross", "sedenion_annihilation", "exceptional_e8_f4"]
RS = np.random.default_rng(779); RMAP = {k: (RS.normal(0, 1, (27, 54)), RS.uniform(0, 2 * np.pi, 27)) for k in LIVE}

def streams(seed):
    rng = np.random.default_rng(seed); cls = rng.permutation(np.repeat([0, 1, 2], NS // 3)); n = NW * WL
    W, y, g = [], [], []
    for s, c in enumerate(cls):
        e = rng.normal(0, 1, n); ar = np.zeros(n)
        for t in range(n): ar[t] = (0.5 * ar[t - 1] if t else 0.0) + np.sqrt(0.75) * e[t]
        t = np.arange(n); x = ar + 0.3 * np.sin(2 * np.pi * t / rng.uniform(20, 60) + rng.uniform(0, 6))
        if c == 1: x = x - rng.uniform(1.5, 3.0) * t / WL
        if c == 2: x = x + np.cumsum(rng.normal(0, rng.uniform(0.06, 0.10), n))
        x = rng.uniform(0.5, 20) * x + rng.uniform(-50, 50)
        for i in range(NW): W.append(x[i * WL:(i + 1) * WL]); y.append(int(c)); g.append(s)
    return W, np.array(y), np.array(g)

def loso(F, y, g):
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9); ok = 0; cls = sorted(set(y.tolist()))
    for i in range(len(y)):
        m = g != g[i]
        C = np.array([F[m & (y == c)].mean(0) for c in cls]); C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
        ok += int(cls[int(np.argmax(C @ F[i]))] == y[i])
    return ok

def ema(F, lam):
    out = np.zeros_like(F); s = np.zeros(F.shape[1])
    for i, f in enumerate(F): s = f + lam * (s - f) if i else f.copy(); out[i] = s
    return out
def states(W, gains=None, door="freq", lam=0.5):
    L = J.SingleLayerJimbo(gains=gains, gate_fidelity=0.0, lam=lam, front_door=door); out = []
    for w in W: L.run_window(w); out.append(L.state.copy())
    return np.array(out)
def junk(W, lam):
    L = J.SingleLayerJimbo(gate_fidelity=0.0, lam=lam, front_door="freq"); out = []
    for w in W:
        L.run_window(w); S0 = L._last_S0; conf = L._conf(J.features(w))
        S1 = S0.copy(); x = np.concatenate([S0, np.tanh(J.freq_features(w))])
        for k in LIVE:
            R, b = RMAP[k]; r = np.cos(R @ x + b); r *= np.linalg.norm(L._last_corr[k]) / (np.linalg.norm(r) + 1e-12)
            S1 = S1 + L.gains[k] * conf * r
        L.state = np.clip(S1, -1, 1); out.append(L.state.copy())
    return np.array(out)
def lt(l): return f"L{l:g}"
def bars(W):
    F = SC.FRQ(W); RF = np.hstack([SC.RAW(W), F]); A = {"FREQ": F, "RAW+FREQ": RF}
    for l in LAMS[1:]: A[f"EMA_{lt(l)}_FREQ"] = ema(F, l); A[f"EMA_{lt(l)}_RAW+FREQ"] = ema(RF, l)
    return A
def arms(W):
    A = bars(W)
    for l in LAMS:
        A[f"ALL_{lt(l)}"] = states(W, lam=l); A[f"NOMATH_{lt(l)}"] = states(W, {k: 0.0 for k in MATH}, lam=l)
        A[f"JUNK_{lt(l)}"] = junk(W, l)
        for p in TRIAL: A[f"OFF_{p}_{lt(l)}"] = states(W, {p: 0.0}, lam=l)
    A["SOCK0_L0.5"] = states(W, {k: 0.0 for k in LIVE}); A["OLDDOOR_L0.5"] = states(W, door="segments")
    return A

def calibrate():
    W, y, g = streams(CAL_SEED); S = {k: loso(F, y, g) for k, F in bars(W).items()}
    L = [f"CALIBRATION seed {CAL_SEED} (bars only, no Jimbo arm, before the lock). Chance 50/150."]
    L += [f"  {k:22} {v:4d}" for k, v in S.items()]
    (H / "CALIBRATION.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))

def main():
    S = {}
    for sd in SEEDS:
        W, y, g = streams(sd); S[sd] = {k: loso(F, y, g) for k, F in arms(W).items()}
    names = list(S[SEEDS[0]]); on4 = lambda c: sum(c(sd) for sd in SEEDS) >= 4
    bnc = {sd: max(S[sd]["FREQ"], S[sd]["RAW+FREQ"]) for sd in SEEDS}
    bema = {l: {sd: max(S[sd][f"EMA_{l}_FREQ"], S[sd][f"EMA_{l}_RAW+FREQ"]) for sd in SEEDS} for l in ("L0.25", "L0.5")}
    ball = {sd: max(bnc[sd], bema["L0.25"][sd], bema["L0.5"][sd]) for sd in SEEDS}
    v0 = on4(lambda sd: max(bema["L0.25"][sd], bema["L0.5"][sd]) >= bnc[sd] + M)
    V0 = "AVERAGING HELPS: this is a carry job" if v0 else "AVERAGING DOES NOT HELP: job did not need memory, V1/V2 void"
    win = [l for l in ("L0.25", "L0.5") if on4(lambda sd, l=l: S[sd][f"ALL_{l}"] >= S[sd]["ALL_L0"] + M)]
    if win: V1 = "CARRY WINS (stream job): " + ", ".join(win)
    elif on4(lambda sd: all(S[sd]["ALL_L0"] >= S[sd][f"ALL_{l}"] + M for l in ("L0.25", "L0.5"))): V1 = "CARRY HURTS (stream job)"
    else: V1 = "NO CLEAR CARRY SETTING (stream job)"
    V2 = {l: ("JIMBO'S CARRY ADDS" if on4(lambda sd: S[sd][f"ALL_{l}"] >= bema[l][sd] + M and S[sd][f"ALL_{l}"] >= S[sd][f"JUNK_{l}"] + M)
              else "PLAIN AVERAGING DOES IT") for l in win}
    cand = [k for k in names if k.startswith(("ALL_", "NOMATH_", "OFF_"))]
    jk = lambda k: "JUNK_" + k.rsplit("_", 1)[1]
    passing = {k: sum(S[sd][k] >= ball[sd] + M and S[sd][k] >= S[sd][jk(k)] + M for sd in SEEDS) for k in cand}
    winners = [k for k, n in passing.items() if n >= 4]
    V3 = "SOCKETS EARN (lead, confirm on new seeds): " + ", ".join(winners) if winners else "SOCKETS DO NOT EARN (stream job)"
    piece = {}
    for l in LAMS:
        for p in TRIAL:
            d = [S[sd][f"OFF_{p}_{lt(l)}"] - S[sd][f"ALL_{lt(l)}"] for sd in SEEDS]
            v = "DRAGS" if sum(x >= PM for x in d) >= 4 else "EARNS" if sum(x <= -PM for x in d) >= 4 else "UNDETERMINED"
            piece[f"{p}_{lt(l)}"] = {"delta_per_seed": d, "sum": sum(d), "verdict": v}
    (H / "result.json").write_text(json.dumps({"scores": S, "bar_nocarry": bnc, "bar_ema": bema, "bar_all": ball,
        "passing_seeds": passing, "V0": V0, "V1": V1, "V2": V2, "V3": V3, "pieces": piece}, indent=1) + "\n")
    L = ["Stream job (leak/drift) locked carry test, single-layer Jimbo v2 (SCAFFOLD), 2026-12-23. rules: score_stream.py, hash: LOCK.txt",
         "3 classes (steady/leak/drift), 15 streams x 10 windows per seed, chance 50/150, leave-one-stream-out.", "",
         "  arm                              " + "".join(f"{sd:>7}" for sd in SEEDS) + "    sum"]
    for k in names: L.append(f"  {k:33}" + "".join(f"{S[sd][k]:7d}" for sd in SEEDS) + f"  {sum(S[sd][k] for sd in SEEDS):5d}")
    for lab, b in (("BAR_NOCARRY", bnc), ("BAR_EMA_L0.25", bema["L0.25"]), ("BAR_EMA_L0.5", bema["L0.5"]), ("BAR_ALL", ball)):
        L.append(f"  {lab:33}" + "".join(f"{b[sd]:7d}" for sd in SEEDS))
    L += ["", f"seeds (of 5) where candidate beat BAR_ALL+{M} AND same-carry JUNK+{M}:"]
    L += [f"  {k:33} {n}/5" for k, n in sorted(passing.items(), key=lambda t: -t[1])]
    L += ["", "pieces on trial: delta = piece off minus all on (positive = piece costs points)"]
    L += [f"  {k:33} {v['delta_per_seed']}  sum {v['sum']:+d}  {v['verdict']}" for k, v in piece.items()]
    L += ["", f"V0 {V0}", f"V1 {V1}"] + [f"V2 {l}: {v}" for l, v in V2.items()] + [f"V3 {V3}",
          "These verdicts cover the stream job only; shape verdicts in ../score_5seed stand separately."]
    (H / "RESULT.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__":
    calibrate() if "--calibrate" in sys.argv else main()
