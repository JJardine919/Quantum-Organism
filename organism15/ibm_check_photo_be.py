"""IBM chip check of the L1 photosynthesis block encoding (photo_be.py).

Runs the same 4-qubit circuit the organism runs every tick, for several light
inputs (seeded, plus the organism's own last-tick light if given), on a real
IBM backend in ONE job, and compares each result with the exact answer:
  flow TVD   measured vs exact energy flow (ancilla-0 branch), 0 = perfect
  P(anc=0)   measured vs exact <psi|H^2|psi>/lam^2
A uniform-guess baseline is printed next to it: the chip has to beat it.
Usage: ibm_check_photo_be.py [backend] [shots]   (default ibm_kingston 8192)
"""
import json, sys, time
from pathlib import Path
import numpy as np
import photo_be as PB

backend_name = sys.argv[1] if len(sys.argv) > 1 else "ibm_kingston"
shots = int(sys.argv[2]) if len(sys.argv) > 2 else 8192
rng = np.random.default_rng(20261219)
lights = [rng.random(7) for _ in range(4)] + [np.eye(7)[0], np.full(7, 1.0)]   # 4 seeded + site 1 + even
names = [f"seeded_{i}" for i in range(4)] + ["site1_only", "even"]

from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
from qiskit.transpiler import generate_preset_pass_manager
svc = QiskitRuntimeService()
backend = svc.backend(backend_name)
pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
isa = [pm.run(PB.circuit(l)) for l in lights]
sampler = SamplerV2(mode=backend)
sampler.options.dynamical_decoupling.enable = True
sampler.options.twirling.enable_gates = True
job = sampler.run(isa, shots=shots)
print(f"job {job.job_id()} on {backend_name}, {len(isa)} circuits x {shots} shots"); sys.stdout.flush()
t0 = time.time(); res = job.result()
rows = []
for nm, l, qc, r in zip(names, lights, isa, res):
    counts = r.join_data().get_counts()
    flow, p0 = PB.from_counts(counts)
    ex_flow, ex_p0 = PB.exact(l)
    tvd = 0.5 * float(np.sum(np.abs(flow - ex_flow)))
    base = 0.5 * float(np.sum(np.abs(np.full(8, 1 / 8) - ex_flow)))
    rows.append(dict(name=nm, tvd=tvd, uniform_tvd=base, p0=p0, exact_p0=ex_p0,
                     depth=qc.depth(), cx=int(sum(v for k, v in qc.count_ops().items() if k in ("cx", "cz", "ecr"))),
                     flow=flow.round(4).tolist(), exact_flow=ex_flow.round(4).tolist()))
    print(f"{nm:11s} flow TVD {tvd:.3f} (uniform guess {base:.3f}) | P(anc=0) {p0:.3f} vs exact {ex_p0:.3f} "
          f"| 2q gates {rows[-1]['cx']}, depth {rows[-1]['depth']}")
win = sum(r["tvd"] < r["uniform_tvd"] for r in rows)
print(f"chip beats the uniform guess on {win}/{len(rows)}; mean TVD {np.mean([r['tvd'] for r in rows]):.3f}")
out = Path(__file__).with_name(f"ibm_photo_be_{backend_name}_{time.strftime('%Y%m%d-%H%M%S')}.json")
out.write_text(json.dumps(dict(backend=backend_name, job=job.job_id(), shots=shots, rows=rows), indent=1))
print("saved", out.name)
