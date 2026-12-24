"""Joint solve vs lagged (and fused for reference). Rules: FAULT_PREREG.md, fixed before running.
Run: OMP_NUM_THREADS=1 ~/.venvs/voodoo/bin/python joint_fault_test.py [--jobs 6]"""
import os, sys, json, argparse
from multiprocessing import Pool
import numpy as np

MODES = ("joint", "lagged", "fused")
FAMS = ("wide", "local", "mode")
T0, BLEN, AMP, FT = 15, 3, 0.8, 40


def edge_metrics(r):
    h = r["history"]
    return {"at goal": r["agency"]["at_goal_frac"],
            "CO2 rise ppm/yr": (r["S"]["carbon"][0] - 875) / 2.124 / len(h),
            "recognition": r["S"]["recog"], "flourishing": r["S"]["flourish"], "trust": r["S"]["trust"],
            "found person's goal": float(int(np.argmax(r["S"]["b_h"])) == r["human_goal"]),
            "first fixed-point tick": next((x["tick"] for i, x in enumerate(h) if i >= 2 and
                                            all(y["delta"] < 0.05 for y in h[i - 2:i + 1])), 60)}


def fault_metrics(clean, hit):
    hc, hb = clean["history"], hit["history"]
    n = min(len(hc), len(hb)); end = T0 + BLEN
    dev = [float(np.max(np.abs(hb[t]["te_q"] - hc[t]["te_q"]))) for t in range(n)]
    rec = FT - end
    for t in range(end, n - 2):
        if all(d < 0.05 for d in dev[t:t + 3]):
            rec = t - end; break
    gfail = sum(1 for g in hit["gate_log"] if not all(g.values()))
    floss = float(np.mean([hc[t]["flourish"] - hb[t]["flourish"] for t in range(T0, n)]))
    return {"recovery ticks": rec, "gate-failure ticks": gfail, "flourishing loss": floss}


def job(task):
    import organism14 as O
    kind, seed, mode = task
    if kind == "edge":
        return task, edge_metrics(O.build_organism(seed=seed, mode=mode, ticks=60, allow_stop=False))
    clean = O.build_organism(seed=seed, mode=mode, ticks=FT, allow_stop=False)
    out = {}
    for fam in FAMS:
        hit = O.build_organism(seed=seed, mode=mode, ticks=FT, allow_stop=False,
                               burst=dict(t0=T0, len=BLEN, family=fam, amp=AMP))
        out[fam] = fault_metrics(clean, hit)
    return task, out


def table(vals, a, b, keys, signs, seeds):
    lines = [f"{'metric':26s} {a:>9s} {b:>9s}  {a} better on"]
    for k in keys:
        x, y = np.array(vals[a][k], float), np.array(vals[b][k], float)
        w = int(np.sum(signs[k] * (x - y) > 1e-9)); ti = int(np.sum(np.abs(x - y) <= 1e-9))
        lines.append(f"{k:26s} {x.mean():9.3f} {y.mean():9.3f}  {w}/{len(seeds)}" + (f" ({ti} ties)" if ti else ""))
    return lines


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=10); a = ap.parse_args()
    seeds = list(range(a.seeds))
    tasks = [("faults", s, m) for s in seeds for m in MODES] + [("edge", s, m) for s in seeds for m in MODES]
    tasks.sort(key=lambda t: t[2] != "joint")             # slow joint runs first
    res = {}
    with Pool(a.jobs) as p:
        for task, out in p.imap_unordered(job, tasks):
            res[task] = out; print("done", task, flush=True)
            json.dump({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in res.items()}, open("joint_results.json", "w"), indent=1)
    # edge
    ek = list(res[("edge", 0, "joint")].keys())
    es = {k: (-1 if k in ("CO2 rise ppm/yr", "first fixed-point tick") else 1) for k in ek}
    ev = {m: {k: [res[("edge", s, m)][k] for s in seeds] for k in ek} for m in MODES}
    L = ["Test A: edge, no faults, 60 ticks, seeds 0-%d" % (len(seeds) - 1), ""]
    for other in ("lagged", "fused"):
        L += table(ev, "joint", other, ek, es, seeds) + [""]
    open("joint_edge.txt", "w").write("\n".join(L)); print("\n".join(L))
    # faults
    fk = ["recovery ticks", "gate-failure ticks", "flourishing loss"]; fs = {k: -1 for k in fk}
    F = [f"Test B: faults, burst ticks {T0}-{T0 + BLEN - 1}, amp {AMP}, {FT} ticks, seeds 0-{len(seeds) - 1}", ""]
    verdict = {}
    for fam in FAMS:
        fv = {m: {k: [res[("faults", s, m)][fam][k] for s in seeds] for k in fk} for m in MODES}
        F.append(f"== {fam} ==")
        for other in ("lagged", "fused"):
            F += table(fv, "joint", other, fk, fs, seeds)
        x, y = np.array(fv["joint"]["recovery ticks"]), np.array(fv["lagged"]["recovery ticks"])
        fx, fy = np.array(fv["joint"]["flourishing loss"]), np.array(fv["lagged"]["flourishing loss"])
        verdict[fam] = dict(joint_wins=int(np.sum(x < y)), lagged_ties_or_wins=int(np.sum(y <= x)),
                            flourish_not_worse=int(np.sum(fx <= fy + 1e-9)))
        F.append("")
    n = len(seeds)
    earn = sum(1 for v in verdict.values() if v["joint_wins"] >= 0.8 * n and v["flourish_not_worse"] > n / 2) >= 2
    dead = sum(1 for v in verdict.values() if v["lagged_ties_or_wins"] >= 0.5 * n) >= 2
    F.append("Per family (recovery ticks, joint vs lagged): " + json.dumps(verdict))
    F.append("VERDICT (preregistered rule): " + ("FUSION EARNS ITS PLACE" if earn else
             "FUSION NOT WORTH IT, lagged is the build" if dead else "INCONCLUSIVE"))
    open("joint_faults.txt", "w").write("\n".join(F)); print("\n".join(F))


if __name__ == "__main__":
    main()
