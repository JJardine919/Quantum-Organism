#!/usr/bin/env python3
"""Five-seed locked ablation, single-layer Jimbo v2 (scaffold, not a verified organism), 2026-12-23.
Rules written and hashed (LOCK.txt) BEFORE any data is generated or any arm is run. One run, no retuning.

LABEL: scaffold. Exact classical numpy simulation. No quantum advantage, organismhood or meaning claimed.
CODE UNDER TEST: ../single_layer_jimbo.py, read-only (hash in LOCK). Front door 'freq', spike-gate fix, real
quantum_form, TE threaded through the math core (te_threading=1). Original ../single_layer_jimbo_as_received.py untouched.
CONSTANTS: PLACEHOLDER_MOSAIC_STEPS set to 6 at run time from this script (Jim's 12-23 addendum: "mosaic steps 6 held").
  The file itself says 30 and no held source for 6 was found on this box; MOSAIC30 arm below is a side check only.
JOB COVERED: SHAPES ONLY (5 classes: ramp, sine, step, spike, random walk; 256 readings; same generator as ../score).
  No stream job (leak, drift) exists on this box; every carry verdict below covers the shape job only.
SEEDS: 5101 5102 5103 5104 5105, never used before (grep of ~/organism_src: no hits). 150 windows each.
  Scramble map seed 778 (new). Gate forced open (gate_fidelity 0). One fresh layer per arm per seed.
SCORE: leave-one-out nearest-centroid cosine accuracy, out of 150 (chance 30). Same scorer as ../score.

ARMS (L = carry lam):
  bars       FREQ (27 frequency numbers, no Jimbo), RAW+FREQ (segment means + frequency, no Jimbo). BAR = max of the two, per seed.
  main       ALL_L{0,0.25,0.5}      new door, all 22 sockets on
             NOMATH_L{0,0.25,0.5}   new door, the 6 math-core sockets at 0
             SOCK0_L0.5             new door, every socket gain 0
             JUNK_L{0,0.25,0.5}     new door, each live socket's correction swapped for a random cosine map of [S0, tanh(freq)],
                                    rescaled to the real correction's norm (same plumbing, same push, junk math)
             OLDDOOR_L0.5           front_door='segments', all on
  one-off    OFF_<piece>_L{0,0.5}   one math piece at 0, everything else on. Pieces: eight_collapses, jordan_j3o,
                                    sacred_geometry, exceptional_e8_f4, sedenion_annihilation, hadamard_cross
  side check MOSAIC30_ALL_L0.5      file's own 30 mosaic steps. Not in any verdict.
  ("no carry" = L0; "no carry + math off" = NOMATH_L0.)

VERDICTS (fixed now):
  M = 5 windows of 150.
  SOCKETS EARN THEIR PLACE iff at least one candidate arm (ALL_*, NOMATH_*, OFF_*) scores >= BAR + M AND >= JUNK_(same L) + M
    on at least 4 of 5 seeds. Else: SOCKETS DO NOT EARN. ~20 candidates are tried, so a passing arm is a lead to confirm on new
    seeds, not the design.
  PIECE: delta = OFF_piece - ALL at the same L, per seed.  DRAGS iff delta >= +3 on >= 4/5 seeds.  EARNS iff delta <= -3 on >= 4/5.
    Else UNDETERMINED. Reported for L0 and L0.5 separately. The piece with the largest summed delta is named, every seed shown.
  CARRY (shape job): an L WINS iff ALL_L beats both other ALL_L' by >= 3 on >= 4/5 seeds. Else NO CLEAR CARRY SETTING.
  Every seed and exact count is printed. No averaging used for any verdict; sums shown only as a label."""
import json, importlib.util
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; ROOT = H.parent
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
J = load("jfix", ROOT / "single_layer_jimbo.py"); SC = load("sc", ROOT / "score" / "score_jimbo.py")
J.PLACEHOLDER_MOSAIC_STEPS = 6
SEEDS = [5101, 5102, 5103, 5104, 5105]; LAMS = [0.0, 0.25, 0.5]; M = 5; PM = 3
LIVE = [k for k, v in J.SOCKETS.items() if not v[1]]
MATH = ["eight_collapses", "jordan_j3o", "sacred_geometry", "exceptional_e8_f4", "sedenion_annihilation", "hadamard_cross"]
assert set(MATH) == set(SC.MATH) and all(k in LIVE for k in MATH)
RS = np.random.default_rng(778); RMAP = {k: (RS.normal(0, 1, (27, 54)), RS.uniform(0, 2 * np.pi, 27)) for k in LIVE}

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
def arms(W):
    A = {"FREQ": SC.FRQ(W), "RAW+FREQ": np.hstack([SC.RAW(W), SC.FRQ(W)])}
    for l in LAMS:
        A[f"ALL_{lt(l)}"] = states(W, lam=l); A[f"NOMATH_{lt(l)}"] = states(W, {k: 0.0 for k in MATH}, lam=l)
        A[f"JUNK_{lt(l)}"] = junk(W, l)
    A["SOCK0_L0.5"] = states(W, {k: 0.0 for k in LIVE}); A["OLDDOOR_L0.5"] = states(W, door="segments")
    for p in MATH:
        for l in (0.0, 0.5): A[f"OFF_{p}_{lt(l)}"] = states(W, {p: 0.0}, lam=l)
    J.PLACEHOLDER_MOSAIC_STEPS = 30; A["MOSAIC30_ALL_L0.5"] = states(W); J.PLACEHOLDER_MOSAIC_STEPS = 6
    return A

if __name__ == "__main__":
    S = {}
    for sd in SEEDS:
        W, y = SC.shapes(sd); S[sd] = {k: SC.loo(F, y) for k, F in arms(W).items()}
    names = list(S[SEEDS[0]]); bar = {sd: max(S[sd]["FREQ"], S[sd]["RAW+FREQ"]) for sd in SEEDS}
    cand = [k for k in names if k.startswith(("ALL_", "NOMATH_", "OFF_"))]
    def jk(k): return "JUNK_" + k.rsplit("_", 1)[1]
    passing = {k: sum(S[sd][k] >= bar[sd] + M and S[sd][k] >= S[sd][jk(k)] + M for sd in SEEDS) for k in cand}
    winners = [k for k, n in passing.items() if n >= 4]
    sock = "SOCKETS EARN THEIR PLACE (lead, confirm on new seeds): " + ", ".join(winners) if winners else "SOCKETS DO NOT EARN"
    piece = {}
    for l in ("L0", "L0.5"):
        for p in MATH:
            d = [S[sd][f"OFF_{p}_{l}"] - S[sd][f"ALL_{l}"] for sd in SEEDS]
            v = "DRAGS" if sum(x >= PM for x in d) >= 4 else "EARNS" if sum(x <= -PM for x in d) >= 4 else "UNDETERMINED"
            piece[f"{p}_{l}"] = {"delta_per_seed": d, "sum": sum(d), "verdict": v}
    worst = {l: max(MATH, key=lambda p: piece[f"{p}_{l}"]["sum"]) for l in ("L0", "L0.5")}
    carry = "NO CLEAR CARRY SETTING (shape job)"
    for l in LAMS:
        o = [x for x in LAMS if x != l]
        if sum(all(S[sd][f"ALL_{lt(l)}"] >= S[sd][f"ALL_{lt(x)}"] + PM for x in o) for sd in SEEDS) >= 4:
            carry = f"CARRY {l:g} WINS (shape job only)"
    (H / "result.json").write_text(json.dumps({"scores": S, "bar": bar, "passing_seeds": passing, "sockets": sock,
                                               "pieces": piece, "worst_piece": worst, "carry": carry}, indent=1) + "\n")
    hdr = "  arm                              " + "".join(f"{sd:>7}" for sd in SEEDS) + "    sum"
    L = ["Five-seed locked ablation, single-layer Jimbo v2 (SCAFFOLD), 2026-12-23. rules: score_5seed.py, hash: LOCK.txt",
         "Job: shapes only, 150 windows/seed, chance 30. Mosaic steps 6 (MOSAIC30 = side check).", "", hdr]
    for k in names:
        L.append(f"  {k:33}" + "".join(f"{S[sd][k]:7d}" for sd in SEEDS) + f"  {sum(S[sd][k] for sd in SEEDS):5d}")
    L.append(f"  {'BAR = max(FREQ, RAW+FREQ)':33}" + "".join(f"{bar[sd]:7d}" for sd in SEEDS))
    L += ["", f"seeds (of 5) where candidate beat BAR+{M} AND same-carry JUNK+{M}:"]
    L += [f"  {k:33} {n}/5" for k, n in sorted(passing.items(), key=lambda t: -t[1])]
    L += ["", "math pieces: delta = piece off minus all on, per seed (positive = piece costs points)"]
    for k, v in piece.items(): L.append(f"  {k:33} {v['delta_per_seed']}  sum {v['sum']:+d}  {v['verdict']}")
    L += ["", f"VERDICT SOCKETS: {sock}", f"COSTLIEST PIECE: carry 0 -> {worst['L0']}; carry 0.5 -> {worst['L0.5']}",
          f"VERDICT CARRY: {carry}", "Stream job (leak/drift): NOT TESTED, no generator on this box."]
    (H / "RESULT.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))
