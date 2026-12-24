"""Birth (joint tick 0, lagged after) vs lagged and joint. Lagged/joint numbers reused from
joint_results.json (same build, same seeds, same metrics). Rule written before running:
birth is kept if it ties or beats lagged on most metrics (no seed-majority loss on >1 metric)."""
import json, sys
from multiprocessing import Pool
import numpy as np
import joint_fault_test as J

def job(task):
    import organism14 as O
    J.O = O
    kind, seed, mode = task
    return J.job(task)

if __name__ == "__main__":
    seeds = list(range(10))
    old = {tuple([k.split("|")[0], int(k.split("|")[1]), k.split("|")[2]]): v
           for k, v in json.load(open("joint_results.json")).items()}
    tasks = [(k, s, "birth") for k in ("faults", "edge") for s in seeds]
    res = dict(old)
    with Pool(6) as p:
        for task, out in p.imap_unordered(J.job, tasks):
            res[task] = out; print("done", task, flush=True)
    json.dump({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in res.items() if k[2] == "birth"}, open("birth_results.json", "w"), indent=1)
    ek = list(res[("edge", 0, "birth")].keys())
    es = {k: (-1 if k in ("CO2 rise ppm/yr", "first fixed-point tick") else 1) for k in ek}
    ev = {m: {k: [res[("edge", s, m)][k] for s in seeds] for k in ek} for m in ("birth", "lagged", "joint", "fused")}
    L = ["Birth vs others, edge, no faults, 60 ticks, seeds 0-9", ""]
    for o in ("lagged", "joint", "fused"):
        L += J.table(ev, "birth", o, ek, es, seeds) + [""]
    fk = ["recovery ticks", "gate-failure ticks", "flourishing loss"]; fs = {k: -1 for k in fk}
    for fam in J.FAMS:
        fv = {m: {k: [res[("faults", s, m)][fam][k] for s in seeds] for k in fk} for m in ("birth", "lagged")}
        L += [f"== faults: {fam} =="] + J.table(fv, "birth", "lagged", fk, fs, seeds) + [""]
    open("birth_edge.txt", "w").write("\n".join(L)); print("\n".join(L))
