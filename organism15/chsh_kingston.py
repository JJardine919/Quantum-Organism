#!/home/jimmy/.venvs/voodoo/bin/python
"""CHSH Bell test on a real IBM chip.

Bell state (|00>+|11>)/sqrt2 on two neighbouring qubits, each measured in the
X-Z plane at angle t (RY(-t) then Z). For this state E(a,b) = cos(a-b).
Angles a=0, a'=pi/2, b=pi/4, b'=-pi/4:
    S = E(a,b) + E(a,b') + E(a',b) - E(a',b')
Classical (local hidden variable) limit |S| <= 2. Quantum max 2*sqrt2 = 2.828.
Readout mitigation: 4 extra circuits prepare 00/01/10/11, the 4x4 confusion
matrix is inverted on this computer (no plan-gated feature).

  chsh_kingston.py --sim       local noiseless check
  chsh_kingston.py             pick pair, print plan, submit nothing
  chsh_kingston.py --go        submit to the chip and score it
  chsh_kingston.py --job ID    fetch a finished job and score it
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit, transpile

HERE = Path(__file__).resolve().parent
A = {"a": 0.0, "a'": np.pi / 2}
B = {"b": np.pi / 4, "b'": -np.pi / 4}
SETTINGS = [("a", "b"), ("a", "b'"), ("a'", "b"), ("a'", "b'")]
SIGN = {("a", "b"): 1, ("a", "b'"): 1, ("a'", "b"): 1, ("a'", "b'"): -1}


def bell(ta, tb):
    qc = QuantumCircuit(2, 2)
    qc.h(0); qc.cx(0, 1)
    qc.ry(-ta, 0); qc.ry(-tb, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def cal(bits):
    qc = QuantumCircuit(2, 2)
    if bits[1] == "1": qc.x(0)        # bitstring is c1 c0
    if bits[0] == "1": qc.x(1)
    qc.measure([0, 1], [0, 1])
    return qc


def circuits():
    return [bell(A[x], B[y]) for x, y in SETTINGS] + [cal(s) for s in ("00", "01", "10", "11")]


ORDER = ["00", "01", "10", "11"]


def probs(counts):
    tot = sum(counts.values())
    return np.array([counts.get(k, 0) / tot for k in ORDER]), tot


def score(all_counts):
    bell_c, cal_c = all_counts[:4], all_counts[4:]
    M = np.column_stack([probs(c)[0] for c in cal_c])   # M[measured, prepared]
    Minv = np.linalg.inv(M)
    parity = np.array([1, -1, -1, 1])                    # (-1)^(b0+b1)
    out = {"settings": {}, "readout_matrix": M.round(4).tolist()}
    S_raw = S_mit = 0.0; var_raw = var_mit = 0.0
    for (x, y), c in zip(SETTINGS, bell_c):
        p, n = probs(c)
        pm = np.clip(Minv @ p, 0, None); pm /= pm.sum()
        e_raw, e_mit = float(parity @ p), float(parity @ pm)
        s = SIGN[(x, y)]
        S_raw += s * e_raw; S_mit += s * e_mit
        var_raw += (1 - e_raw ** 2) / n; var_mit += (1 - e_mit ** 2) / n
        out["settings"][f"{x},{y}"] = {"E_raw": round(e_raw, 4), "E_mit": round(e_mit, 4),
                                       "ideal": round(float(np.cos(A[x] - B[y])), 4), "shots": n}
    out.update(S_raw=round(S_raw, 4), S_raw_err=round(var_raw ** .5, 4),
               S_mit=round(S_mit, 4), S_mit_err=round(var_mit ** .5, 4),
               classical_limit=2.0, quantum_max=round(2 * 2 ** .5, 4))
    out["sigmas_over_2_raw"] = round((S_raw - 2) / var_raw ** .5, 1)
    out["sigmas_over_2_mit"] = round((S_mit - 2) / var_mit ** .5, 1)
    return out


def best_pair(backend):
    t = backend.target
    op = "cz" if "cz" in t.operation_names else "ecr"
    best = None
    for (q0, q1), props in t[op].items():
        if props is None or props.error is None: continue
        r0 = t["measure"][(q0,)].error or 1; r1 = t["measure"][(q1,)].error or 1
        sc = props.error + r0 + r1
        if best is None or sc < best[0]:
            best = (sc, q0, q1, props.error, r0, r1)
    return best, op


def counts_of(res):
    return [r.data.c.get_counts() for r in res]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true"); ap.add_argument("--go", action="store_true")
    ap.add_argument("--job"); ap.add_argument("--backend", default="ibm_kingston")
    ap.add_argument("--shots", type=int, default=4096)
    a = ap.parse_args()
    circs = circuits()

    if a.sim:
        from qiskit_aer import AerSimulator
        sim = AerSimulator(seed_simulator=7)
        res = sim.run(transpile(circs, sim), shots=a.shots).result()
        print(json.dumps(score([res.get_counts(i) for i in range(len(circs))]), indent=1)); return

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    svc = QiskitRuntimeService()
    if a.job:
        job = svc.job(a.job); res = job.result()
        out = score(counts_of(res)); out["job_id"] = a.job; out["backend"] = job.backend().name
        meta = HERE / "runs" / "chsh_last_plan.json"
        if meta.exists(): out["plan"] = json.loads(meta.read_text())
        d = HERE / "runs" / f"chsh_{time.strftime('%Y-%m-%d_%H%M%S')}"; d.mkdir(parents=True)
        (d / "chsh_result.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1)); print("saved", d); return

    be = svc.backend(a.backend)
    (sc, q0, q1, e2, r0, r1), op = best_pair(be)
    isa = transpile(circs, be, initial_layout=[q0, q1], optimization_level=1)
    execs = len(circs) * a.shots
    plan = {"backend": be.name, "pair": [q0, q1], "gate": op, "gate_error": e2,
            "readout_error": [r0, r1], "circuits": len(circs), "shots": a.shots,
            "executions": execs, "est_qpu_s": round(2 + 0.00035 * execs, 1),
            "pending_jobs": be.status().pending_jobs,
            "depths": [c.depth() for c in isa]}
    try: plan["usage"] = svc.usage()
    except Exception as ex: plan["usage"] = f"n/a ({ex.__class__.__name__})"
    print(json.dumps(plan, indent=1, default=str))
    if not a.go: return
    (HERE / "runs").mkdir(exist_ok=True)
    (HERE / "runs" / "chsh_last_plan.json").write_text(json.dumps(plan, indent=1, default=str))
    job = SamplerV2(mode=be).run(isa, shots=a.shots)
    print("JOB", job.job_id())


if __name__ == "__main__":
    main()
