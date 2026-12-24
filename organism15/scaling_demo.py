#!/home/jimmy/.venvs/voodoo/bin/python
"""Scaling demo: how hard is the organism's genome circuit for THIS box as it gets deeper?

Takes the organism's recorded 42-TE genome (chip_input.json from a run) and builds
deeper versions of the Genome Lab circuit:

  depth 1  = exactly the circuit that ran on ibm_kingston (RY, H, 20 biology CX edges)
  depth L  = that block L times, with a CX "brickwork" between neighbouring TEs
             (0-1, 2-3, ... then 1-2, 3-4, ...) after each block. The brickwork is an
             addition for this demo: it spreads entanglement across the whole genome.
             The biology edges alone never tie more than a few TEs together.

Two measurements, all exact (no truncation, no approximation):
  A. width: full statevector, 16..MAX qubits of the genome (memory = 16 bytes x 2^n)
  B. depth: all 42 qubits, matrix-product-state simulation, depth 1, 2, 3 ... until
     this box runs out of the time or memory budget.

What this can show: where this machine stops being able to compute the exact answer.
What it cannot show: that no classical computer can. Bigger machines and smarter
methods (light-cone tricks, tensor-network contraction) go further. No quantum
advantage claim is made or implied.

  scaling_demo.py RUN_DIR [--max-width 26] [--max-depth 12] [--budget 240] [--mem-gb 2.5]
"""
import argparse, json, math, os, resource, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PY = sys.executable


def build(strengths, directions, edges, depth, n=42, measure=False):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(n)
    edges = [(a, b) for a, b in edges if a < n and b < n]
    for layer in range(depth):
        for q in range(n):
            qc.ry(float(strengths[q] * math.pi * directions[q]), q); qc.h(q)
        for a, b in edges: qc.cx(a, b)
        if depth > 1:
            for q in range(layer % 2, n - 1, 2): qc.cx(q, q + 1)
    return qc


def worker(args):
    """Runs one simulation in a child process so a blow-up can't take the demo down."""
    chip = json.loads(Path(args.run_dir, "chip_input.json").read_text())
    s, d, e = np.array(chip["strengths"]), np.array(chip["directions"]), [tuple(x) for x in chip["cx_edges"]]
    from qiskit_aer import AerSimulator
    qc = build(s, d, e, args.depth, n=args.width)
    if args.method == "statevector":
        qc.save_statevector()
    else:
        qc.save_matrix_product_state()
    sim = AerSimulator(method=args.method, max_parallel_threads=os.cpu_count())
    t = time.perf_counter(); res = sim.run(qc).result(); dt = time.perf_counter() - t
    out = dict(method=args.method, width=args.width, depth=args.depth, seconds=dt,
               twoq=sum(v for k, v in qc.count_ops().items() if k == "cx"))
    if args.method == "statevector":
        sv = np.asarray(res.data(0)["statevector"]); out["bytes"] = int(sv.nbytes)
    else:
        gammas, lambdas = res.data(0)["matrix_product_state"]
        bonds = [len(l) for l in lambdas]
        nbytes = sum(sum(np.asarray(m).nbytes for m in g) for g in gammas)
        out.update(max_bond=max(bonds) if bonds else 1, bytes=int(nbytes))
        if args.depth == 1:   # check depth 1 against the organism's own exact values
            from qiskit.quantum_info import SparsePauliOp
            qc2 = build(s, d, e, 1);
            for q in range(42): qc2.save_expectation_value(SparsePauliOp("I" * (41 - q) + "Z" + "I" * q), [*range(42)], label=f"z{q}")
            r2 = AerSimulator(method="matrix_product_state").run(qc2).result().data(0)
            z = np.array([r2[f"z{q}"] for q in range(42)])
            out["max_diff_vs_organism"] = float(np.max(np.abs(z - np.array(chip["exact_z"]))))
    print(json.dumps(out))


def run_child(run_dir, method, width, depth, budget, mem_gb):
    def limit():
        b = int(mem_gb * 2**30); resource.setrlimit(resource.RLIMIT_AS, (b + 2**30, b + 2**30))
    cmd = [PY, "-I", str(HERE / "scaling_demo.py"), str(run_dir), "--worker", "--method", method,
           "--width", str(width), "--depth", str(depth)]
    env = dict(os.environ, PYTHONPATH=str(HERE))
    t = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=budget, preexec_fn=limit, env=env)
    except subprocess.TimeoutExpired:
        return dict(method=method, width=width, depth=depth, fail=f"over {budget}s time budget")
    if p.returncode != 0 or not p.stdout.strip():
        tail = (p.stderr.strip().splitlines() or ["?"])[-1][:160]
        return dict(method=method, width=width, depth=depth, fail=f"out of memory or crashed ({tail})",
                    seconds=time.perf_counter() - t)
    return json.loads(p.stdout.strip().splitlines()[-1])


def human(b):
    for u in ("B", "KB", "MB", "GB", "TB", "PB"):
        if b < 1024: return f"{b:.1f} {u}"
        b /= 1024
    return f"{b:.1f} EB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir"); ap.add_argument("--worker", action="store_true")
    ap.add_argument("--method"); ap.add_argument("--width", type=int, default=42); ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--max-width", type=int, default=26); ap.add_argument("--max-depth", type=int, default=14)
    ap.add_argument("--budget", type=int, default=240); ap.add_argument("--mem-gb", type=float, default=2.5)
    a = ap.parse_args()
    if a.worker: return worker(a)
    run = Path(a.run_dir); rows_w, rows_d = [], []
    print(f"A. width: exact statevector, depth 1 (the chip circuit, cut to n qubits); budget {a.budget}s, {a.mem_gb} GB")
    for n in range(16, a.max_width + 1, 2):
        r = run_child(run, "statevector", n, 1, a.budget, a.mem_gb); rows_w.append(r); print(" ", r if "fail" in r else
              f"{n} qubits: {r['seconds']:.2f}s, state {human(r['bytes'])}", flush=True)
        if "fail" in r: break
    print(f"B. depth: all 42 qubits, exact MPS; budget {a.budget}s, {a.mem_gb} GB")
    for L in range(1, a.max_depth + 1):
        r = run_child(run, "matrix_product_state", 42, L, a.budget, a.mem_gb); rows_d.append(r)
        print(" ", r if "fail" in r else f"depth {L}: {r['twoq']} CX, {r['seconds']:.2f}s, max bond {r['max_bond']}, "
              f"MPS {human(r['bytes'])}" + (f", max diff vs organism {r['max_diff_vs_organism']:.1e}" if "max_diff_vs_organism" in r else ""), flush=True)
        if "fail" in r: break
    out = dict(made=time.strftime("%Y-%m-%d %H:%M"), budget_s=a.budget, mem_gb=a.mem_gb, cpus=os.cpu_count(),
               width=rows_w, depth=rows_d)
    (run / "scaling_result.json").write_text(json.dumps(out, indent=1)); print(f"saved {run / 'scaling_result.json'}")


if __name__ == "__main__":
    main()
