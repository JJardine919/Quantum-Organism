#!/usr/bin/env python3
"""Scored test for build 6. Rules: PREREG.md. Hashes: LOCK.txt. Uses tuned.json as frozen."""
import json, sys, time
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import fused_teqa as FT, sets as S
T = FT.load_tuned(); assert T.get("tuned")
SOCK = ["neural_mosaic", "genomic_shock", "steroid_bridge", "octonion_shadow", "j3o_collapse", "genomic_mosaic", "carbon_fold", "synaptic_fusion"]
PLAIN = ["bar + ramp (1 number)", "bar + octonion numbers (scaled)", "bar + ramp + octonion numbers"]

def score_set(W, y, circuit=True):
    tab = FT.build(W); fq = tab["fq"]; ramp = np.sqrt(tab["C"]["synaptic_fusion"][:, :1]); octo = 0.11 * tab["C"]["octonion_shadow"][:, :27]
    r = {"bar": S.loo(fq, y), PLAIN[0]: S.loo(np.concatenate([fq, ramp], 1), y), PLAIN[1]: S.loo(np.concatenate([fq, octo], 1), y),
         PLAIN[2]: S.loo(np.concatenate([fq, ramp, octo], 1), y)}
    if not circuit: return r, None
    ev = lambda on, ent=True: FT.readout(tab, T, on, entangle=ent)
    r["scramble, no circuit"] = S.loo(S.scramble(FT.x_of(tab, T, []), T["scramble_scale"]), y)
    r["master circuit, no entanglement"] = S.loo(ev([], False)[0], y); R, votes = ev([]); r["master circuit (spec wiring)"] = S.loo(R, y)
    for k in SOCK: r["master + " + k] = S.loo(ev([k])[0], y)
    R, votes = ev(SOCK); r["everything on"] = S.loo(R, y)
    lo, sh = (votes > 0).sum(1), (votes < 0).sum(1); answered = int((np.maximum(lo, sh) / FT.NN >= 0.70).sum())
    return r, dict(answered=answered, abstained=len(y) - answered)

def main():
    t0 = time.time(); assert S.loo(np.array([FT.FB.freq_features(w) for w in S.shapes(2)[0]]), S.shapes(2)[1]) == 126, "bar check failed"
    SEEDS = [21, 22, 23, 24, 25]; res = {s: score_set(*S.shapes(s)) for s in SEEDS}; splits = {s: res[s][0] for s in SEEDS}
    fresh, _ = score_set(*S.shapes(2000, 1000), circuit=False); ms, ms_c = score_set(*S.service(2))
    rows = list(splits[21]); bar = np.array([splits[s]["bar"] for s in SEEDS], float); mean = {k: float(np.mean([splits[s][k] for s in SEEDS])) for k in rows}
    master = np.array([splits[s]["master circuit (spec wiring)"] for s in SEEDS], float); V = {}
    for k in rows:
        if k == "bar": continue
        v = np.array([splits[s][k] for s in SEEDS], float); gain = v - bar; pts = gain.mean() / 150 * 100; flips = bool((gain > 0).any() and (gain < 0).any())
        if k in PLAIN:
            fg = fresh[k] - fresh["bar"]; verdict = ("REAL" if fg >= 30 and (gain > 0).all() else "NOT CONFIRMED") + f" (fresh 1,000: {fresh['bar']} -> {fresh[k]}, {fg:+d})"
        elif pts >= 5 and (gain > 0).all():
            ok = all((mean[k] - mean[c]) / 150 * 100 >= 5 for c in ("scramble, no circuit", "master circuit, no entanglement"))
            verdict = "HELPS" if ok else "beats the bar but not both controls"
        elif pts <= -5: verdict = "WORSE"
        else: verdict = "MATCHES" + (" (gain changes sign: luck)" if flips else "")
        V[k] = dict(gain=gain.tolist(), mean_points=pts, verdict=verdict)
        if k.startswith("master + "):
            eff = v - master; kept = bool((eff > 0).all() and eff.mean() / 150 * 100 >= 3)
            V[k].update(effect=eff.tolist(), effect_points=eff.mean() / 150 * 100, kept=kept,
                        note="KEPT" if kept else "luck (changes sign)" if (eff > 0).any() and (eff < 0).any() else "no effect" if not eff.any() else "not kept")
    ic = T["setup"]["info_check_v2"]
    out = dict(splits={str(s): splits[s] for s in SEEDS}, consensus={str(s): res[s][1] for s in SEEDS}, fresh_1000=fresh, microsoft=ms, microsoft_consensus=ms_c,
               verdicts=V, kept=[k for k, v in V.items() if v.get("kept")], info_check_v2=ic, seconds=round(time.time() - t0, 1))
    (H / "score_results.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    L = [f"INFORMATION CHECK v2 (practice B): master circuit {ic['master']:.3f}, bar {ic['bar']:.3f}, scramble {ic['scramble']:.3f} -> {'PASS' if ic['passed'] else 'FAIL'}", "",
         "Five signal kinds, right of 150 on each split (chance 30)", f"{'':36}" + "".join(f"{'seed ' + str(s):>9}" for s in SEEDS) + f"{'mean':>8}   verdict"]
    for k in rows:
        L.append(f"{k:36}" + "".join(f"{splits[s][k]:9d}" for s in SEEDS) + f"{mean[k]:8.1f}   " + (V[k]["verdict"] + ("" if k in PLAIN else f" ({V[k]['mean_points']:+.1f} points)") if k in V else "THE BAR"))
    L += ["", "Each socket's own effect = (master + socket) minus master, windows per split"]
    L += [f"{k:36}" + "".join(f"{int(e):+9d}" for e in V[k]["effect"]) + f"{V[k]['effect_points']:+7.1f}p   {V[k]['note']}" for k in rows if k.startswith("master + ")]
    L += ["", "Neural consensus (70% rule), everything on: answered / abstained per split: " + ", ".join(f"{res[s][1]['answered']}/{res[s][1]['abstained']}" for s in SEEDS),
          "", "Microsoft service, block 2, right of 30 (chance 15; secondary)"] + [f"  {k:36}{ms[k]:4d}" for k in rows]
    L += ["", "KEPT sockets: " + (", ".join(out["kept"]) or "none"), f"[{out['seconds']} s]"]
    (H / "SCORE_REPORT.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__":
    main()
