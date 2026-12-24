"""Warm-up on an IBM chip (Jim 12/19): the three pre-birth dawn rounds of
organism14 (L1 photosynthesis 49-qubit circuit + 4-qubit block encoding +
8-qubit RMSProp inverse sqrt, L2 steroid bridges 16 + 8 qubits, L15 Voodoo)
run once on the simulator and once with every routed circuit on the chip
(ORGANISM_QPU). TEQA's own neurons stay on its simulator (restricted module,
not routed). Same seeds, so the two warm-ups can be compared round by round.
Usage: ibm_warmup.py [backend] [seed]
"""
import json, os, sys, time
from pathlib import Path
backend = sys.argv[1] if len(sys.argv) > 1 else "ibm_kingston"
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
import organism14 as O

def run(label):
    t0 = time.time(); r = O.build_organism(seed=seed, ticks=0)
    print(f"--- {label} ({time.time() - t0:.0f}s)")
    for w in r["warm"]:
        print(f"  round {w['round']} dawn {w['dawn']:.2f}: exciton {w['exciton']:.3f}, ramp {w['photo_ramp']:.3f}, "
              f"bridges {w['stz_pass']}/13 {w['tst_pass']}/4, Voodoo {w['voodoo_mode']} "
              f"steer {w['steer']:+.2f} throttle {w['throttle']:+.2f} brake {w['brake']:+.2f}")
    S = r["S"]
    return dict(warm=r["warm"], te_q=S["te_q"].tolist(), photo_q=S["photo_q"].tolist(),
                photo_be=S["photo_be"].tolist(), be_tvd=float(S["be_tvd"]), isq1_err=float(S["isq1_err"]))

sim = run("simulator")
os.environ["ORGANISM_QPU"] = backend
chip = run(f"chip {backend}")
import numpy as np
d = lambda k: float(np.mean(np.abs(np.array(sim[k]) - np.array(chip[k]))))
print(f"chip vs simulator after warm-up: genome |dZ| {d('te_q'):.3f}, exciton {d('photo_q'):.3f}, "
      f"energy flow {d('photo_be'):.3f}; chip block-encoding TVD {chip['be_tvd']:.3f}, inverse-sqrt error {chip['isq1_err']:.3f}")
out = Path(__file__).with_name(f"ibm_warmup_{backend}_{time.strftime('%Y%m%d-%H%M%S')}.json")
out.write_text(json.dumps(dict(backend=backend, seed=seed, simulator=sim, chip=chip), indent=1, default=str))
print("saved", out.name)
