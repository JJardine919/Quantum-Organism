#!/home/jimmy/.venvs/voodoo/bin/python
"""Hardware check: run the organism's recorded genome on an IBM quantum chip.

The organism measures its 42 TEs on the Lattice24 Genome Lab circuit (RY, H,
20 biology CX edges) and computes the exact <Z> per qubit. This script writes
that same circuit, with the genome from a recorded run (chip_input.json), onto
a real IBM device, runs it, and compares the chip's <Z> with the organism's.

What it can show: the organism's quantum readout is a real circuit that a real
chip reproduces, up to the chip's noise. What it cannot show: that the organism
as a whole "works" in the world; the rest of the calculation is classical.

  ibm_prove.py RUN_DIR --sim            dry run on the local Aer simulator
  ibm_prove.py RUN_DIR                  show backend, depth, 2-qubit count; submit nothing
  ibm_prove.py RUN_DIR --go [--backend NAME] [--shots N]   submit to IBM hardware
  ibm_prove.py RUN_DIR --job JOB_ID     fetch a finished job and score it

IBM account: saved once by you with QiskitRuntimeService.save_account(...);
the key is never read, printed or stored by this script.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import genome_lab as GL                       # noqa: E402


def build(chip):
    return GL.circuit(np.array(chip["strengths"]), np.array(chip["directions"]), [tuple(e) for e in chip["cx_edges"]])


def z_from_counts(counts, n=42):
    tot = sum(counts.values()); z = np.zeros(n)
    for b, c in counts.items():
        b = b.replace(" ", "")
        z += c / tot * np.array([1 - 2 * int(b[-1 - q]) for q in range(n)])
    return z


def score(z_hw, exact, rng=np.random.default_rng(0)):
    r = float(np.corrcoef(z_hw, exact)[0, 1])
    a = float(z_hw @ exact / (exact @ exact))            # signal kept by the chip (1 = perfect)
    strong = np.abs(exact) > 0.3
    sign = float(np.mean(np.sign(z_hw[strong]) == np.sign(exact[strong]))) if strong.any() else float("nan")
    null = np.array([np.corrcoef(z_hw, rng.permutation(exact))[0, 1] for _ in range(10000)])
    p = float((np.sum(null >= r) + 1) / (len(null) + 1))
    return dict(pearson_r=r, signal_kept=a, mae=float(np.mean(np.abs(z_hw - exact))),
                sign_agreement_strong=sign, n_strong=int(strong.sum()), p_value_vs_shuffled=p)


def report(name, s):
    print(f"{name}: r = {s['pearson_r']:.3f} (p = {s['p_value_vs_shuffled']:.4f} vs shuffled), "
          f"signal kept {s['signal_kept']:.2f}, mean |diff| {s['mae']:.3f}, "
          f"sign right on {s['sign_agreement_strong']:.0%} of {s['n_strong']} strong qubits")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir"); ap.add_argument("--sim", action="store_true"); ap.add_argument("--go", action="store_true")
    ap.add_argument("--backend"); ap.add_argument("--shots", type=int, default=4096); ap.add_argument("--job")
    a = ap.parse_args()
    run = Path(a.run_dir); chip = json.loads((run / "chip_input.json").read_text())
    exact = np.array(chip["exact_z"]); qc = build(chip)
    import hashlib
    assert hashlib.sha256(GL.PLAN_TEXT.encode()).hexdigest() == chip["plan_hash"], "Genome Lab plan changed"

    if a.sim:
        from qiskit_aer import AerSimulator
        counts = AerSimulator(method="matrix_product_state", seed_simulator=1).run(qc, shots=a.shots).result().get_counts()
        s = score(z_from_counts(counts), exact); report("Aer (ideal, no noise)", s)
        (run / "sim_result.json").write_text(json.dumps(dict(shots=a.shots, score=s), indent=1)); return

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    from qiskit.transpiler import generate_preset_pass_manager
    try:
        service = QiskitRuntimeService()
    except Exception as e:
        sys.exit(f"No IBM Quantum account saved on this machine ({type(e).__name__}). Save it once, yourself.")
    if a.job:
        job = service.job(a.job); res = job.result()
        counts = res[0].data.c.get_counts()
        s = score(z_from_counts(counts), exact); report(f"IBM {job.backend().name}", s)
        out = dict(job_id=a.job, backend=job.backend().name, shots=sum(counts.values()), score=s,
                   z_hw=z_from_counts(counts).tolist(), exact_z=exact.tolist(), finished=time.strftime("%Y-%m-%d %H:%M"))
        (run / "ibm_result.json").write_text(json.dumps(out, indent=1)); print(f"saved {run / 'ibm_result.json'}"); return
    backend = service.backend(a.backend) if a.backend else service.least_busy(operational=True, simulator=False, min_num_qubits=42)
    isa = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=7).run(qc)
    ops = isa.count_ops(); twoq = sum(v for k, v in ops.items() if k in ("cx", "ecr", "cz", "rzz"))
    print(f"backend {backend.name} ({backend.num_qubits} qubits, pending jobs {backend.status().pending_jobs}); "
          f"transpiled depth {isa.depth()}, two-qubit gates {twoq}, shots {a.shots}")
    if not a.go:
        print("Nothing submitted. Add --go to run it on the chip."); return
    job = SamplerV2(mode=backend).run([isa], shots=a.shots)
    (run / "ibm_job.json").write_text(json.dumps(dict(job_id=job.job_id(), backend=backend.name, shots=a.shots,
                                                       submitted=time.strftime("%Y-%m-%d %H:%M")), indent=1))
    print(f"submitted job {job.job_id()} on {backend.name}; when done: ibm_prove.py {run} --job {job.job_id()}")


if __name__ == "__main__":
    main()
