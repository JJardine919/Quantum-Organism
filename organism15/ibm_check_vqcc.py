"""IBM chip check of the L3 DQI (9 qubits) and inverse sqrt (8 qubits) circuits
(quantum_vqcc.py), the same circuits the organism runs every tick, one job.
DQI: measured satisfied fraction vs exact vs random guessing (50%), TVD vs exact.
     Shots where the w/y registers did not return to 0 are dropped (postselection).
Inverse sqrt: share of shots whose output equals the table value for the input
     read (random 1/32), and the interpolated 1/sqrt(m) vs exact.
Usage: ibm_check_vqcc.py [backend] [shots]   (default ibm_kingston 8192)
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import quantum_vqcc as QV

backend_name = sys.argv[1] if len(sys.argv) > 1 else "ibm_kingston"
shots = int(sys.argv[2]) if len(sys.argv) > 2 else 8192
vs = [[0, 0, 0, 0, 0], [1, 0, 1, 1, 0], [0, 1, 1, 0, 1], [1, 1, 1, 1, 1]]
ms = [1.0, 1.3, 1.62, 1.95]

from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
from qiskit.transpiler import generate_preset_pass_manager
backend = QiskitRuntimeService().backend(backend_name)
pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
circs = [QV.dqi_circuit(v) for v in vs] + [QV.isq_circuit(m) for m in ms]
isa = [pm.run(c) for c in circs]
sampler = SamplerV2(mode=backend)
sampler.options.dynamical_decoupling.enable = True
sampler.options.twirling.enable_gates = True
job = sampler.run(isa, shots=shots)
print(f"job {job.job_id()} on {backend_name}, {len(isa)} circuits x {shots} shots"); sys.stdout.flush()
res = job.result()
twoq = lambda qc: int(sum(n for k, n in qc.count_ops().items() if k in ("cx", "cz", "ecr")))
rows = []
for v, qc, r in zip(vs, isa[:4], res[:4]):
    p, kept = QV.dqi_from_counts(r.join_data().get_counts())
    ex = QV.dqi_exact(v)
    row = dict(task="DQI", v=v, sat=QV.sat_fraction(p, v), exact_sat=QV.sat_fraction(ex, v), kept=kept,
               tvd=0.5 * float(np.abs(p - ex).sum()), twoq=twoq(qc))
    rows.append(row)
    print(f"DQI v={''.join(map(str, v))}: satisfied {row['sat']:.3f} (exact {row['exact_sat']:.3f}, random 0.500) "
          f"| TVD {row['tvd']:.3f} | kept {kept:.2f} | 2q {row['twoq']}")
for m, qc, r in zip(ms, isa[4:], res[4:]):
    est, good = QV.isq_from_counts(r.join_data().get_counts())
    row = dict(task="invsqrt", m=m, est=est, exact=1 / math.sqrt(m), interp=QV.isq_mantissa_exact_interp(m),
               lut_ok=good, twoq=twoq(qc))
    rows.append(row)
    print(f"invsqrt m={m}: estimate {est:.4f} vs 1/sqrt {row['exact']:.4f} (perfect machine {row['interp']:.4f}) "
          f"| table hit {good:.3f} (random 0.031) | 2q {row['twoq']}")
out = Path(__file__).with_name(f"ibm_vqcc_{backend_name}_{time.strftime('%Y%m%d-%H%M%S')}.json")
out.write_text(json.dumps(dict(backend=backend_name, job=job.job_id(), shots=shots, rows=rows), indent=1, default=float))
print("saved", out.name)
