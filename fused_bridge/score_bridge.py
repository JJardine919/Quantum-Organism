#!/usr/bin/env python3
"""Scored test for build 5 (TE + steroid bridge). Rules: PREREG.md. Hashes: LOCK.txt. Uses tuned.json as frozen."""
import json, sys, time
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import fused_bridge as FB, sets as S
T = FB.load_tuned(); assert T.get("tuned") and FB.bridge_wiring() is not None
CORE = ["bridge_te"]
SOCK = {"switches": ["switches"], "switches+marks": ["switches", "marks"], "loops": ["loops"], "photosynthesis": ["photosynthesis"],
        "octonion_shadow": ["octonion_shadow"], "j3o_collapse": ["j3o_collapse"], "genomic_mosaic": ["genomic_mosaic"],
        "carbon_fold": ["carbon_fold"], "synaptic_fusion": ["synaptic_fusion"]}

def score_set(W, y, circuit=True):
    tab = FB.table(W, T); X = np.zeros((len(W), 50)); X[:, :34] = FB.scale_freq(tab["fq"], T)
    r = {"n": len(y), "bar": S.loo(tab["fq"], y), "octonion appended, no circuit": S.loo(np.concatenate([tab["fq"], tab["octo"]], axis=1), y)}
    if not circuit: return r
    ev = lambda on, ent=True: S.loo(FB.evaluate(FB.theta_of(tab, T, on), T, ent), y)
    r["scramble, no circuit"] = S.loo(S.scramble(X, T["scramble_scale"]), y)
    r["core, no entanglement"] = ev(CORE, False); r["plain bridge (no sockets, TE off)"] = ev([]); r["core = bridge + TE"] = ev(CORE)
    for name, on in SOCK.items(): r["core + " + name] = ev(CORE + on)
    return r

def main():
    t0 = time.time(); SEEDS = [2, 3, 11, 12, 13]; splits = {s: score_set(*S.shapes(s)) for s in SEEDS}
    assert splits[2]["bar"] == 126 and splits[3]["bar"] == 118, "the bar did not reproduce: stop"
    fresh = score_set(*S.shapes(1000, 1000), circuit=False); ms = score_set(*S.service(2))
    rows = [k for k in splits[2] if k not in ("n",)]; bar = np.array([splits[s]["bar"] for s in SEEDS], float)
    mean = {k: float(np.mean([splits[s][k] for s in SEEDS])) for k in rows}; core = np.array([splits[s]["core = bridge + TE"] for s in SEEDS], float)
    V = {}
    for k in rows:
        if k == "bar": continue
        v = np.array([splits[s][k] for s in SEEDS], float); gain = v - bar; pts = gain.mean() / 150 * 100
        flips = bool((gain > 0).any() and (gain < 0).any())
        if pts >= 5 and (gain > 0).all():
            ok = all((mean[k] - mean[c]) / 150 * 100 >= 5 for c in ("scramble, no circuit", "core, no entanglement"))
            verdict = "HELPS" if ok else "beats the bar but not both controls"
        elif pts <= -5: verdict = "WORSE"
        else: verdict = "MATCHES" + (" (gain changes sign: luck)" if flips else "")
        V[k] = dict(gain=gain.tolist(), mean_points=pts, verdict=verdict)
        if k.startswith("core + "):
            eff = v - core; kept = bool((eff > 0).all() and eff.mean() / 150 * 100 >= 3)
            V[k].update(effect_vs_core=eff.tolist(), effect_points=eff.mean() / 150 * 100, kept=kept,
                        effect_note="KEPT" if kept else "luck (changes sign)" if (eff > 0).any() and (eff < 0).any() else "no effect" if not eff.any() else "not kept")
    og = np.array([splits[s]["octonion appended, no circuit"] for s in SEEDS]) - bar; fg = fresh["octonion appended, no circuit"] - fresh["bar"]
    lean = "REAL" if fg >= 30 and (og > 0).all() else "NOT CONFIRMED"
    out = dict(splits={str(s): splits[s] for s in SEEDS}, fresh_1000=fresh, microsoft=ms, verdicts=V, octonion_lean=lean,
               kept=[k for k, v in V.items() if v.get("kept")], seconds=round(time.time() - t0, 1), info_check_v2=T["setup"]["info_check_v2"])
    (H / "score_results.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    ic = T["setup"]["info_check_v2"]
    L = [f"INFORMATION CHECK v2 (practice B): core {ic['core']:.3f}, bar {ic['bar']:.3f}, scramble {ic['scramble']:.3f} -> {'PASS' if ic['passed'] else 'FAIL'}", "",
         "Five signal kinds, right of 150 on each split (chance 30)", f"{'':38}" + "".join(f"{'seed ' + str(s):>9}" for s in SEEDS) + f"{'mean':>8}   verdict against the bar"]
    for k in rows:
        L.append(f"{k:38}" + "".join(f"{splits[s][k]:9d}" for s in SEEDS) + f"{mean[k]:8.1f}   " + (V[k]["verdict"] + f" ({V[k]['mean_points']:+.1f} points)" if k in V else "THE BAR"))
    L += ["", "Each socket's own effect = (core + socket) minus core, windows per split"]
    for k in rows:
        if k.startswith("core + "):
            L.append(f"{k:38}" + "".join(f"{int(e):+9d}" for e in V[k]["effect_vs_core"]) + f"{V[k]['effect_points']:+7.1f}p   {V[k]['effect_note']}")
    L += ["", f"Octonion lean, fresh 1,000 (never seen): bar {fresh['bar']}, with octonion numbers appended {fresh['octonion appended, no circuit']} "
          f"({fg:+d} windows; needs +30). Gain on the five splits: {[int(g) for g in og]}. -> {lean}", "",
          "Microsoft service, block 2, right of 30 (chance 15; secondary)"]
    L += [f"  {k:38}{ms[k]:4d}" for k in rows]
    vals = [ms[k] for k in rows]; L += [f"  -> {'NO SIGNAL' if max(vals) - min(vals) <= 1.5 or max(abs(v - 15) for v in vals) <= 1.5 else 'see numbers: 30 windows, 1 window = 3.3 points'}", "",
          "KEPT sockets (positive on all five splits and +3 points over the core): " + (", ".join(out["kept"]) or "none"), f"[{out['seconds']} s]"]
    (H / "SCORE_REPORT.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__":
    main()
