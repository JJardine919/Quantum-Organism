#!/home/jimmy/.venvs/voodoo/bin/python
"""Depth sweep on real IBM hardware: the organism's genome circuit at depth 1..MAX.

Same circuits as scaling_demo.py (depth 1 = the Genome Lab circuit that ran on ibm_kingston;
depth L adds L-1 repeats plus a neighbour CX brickwork, which is a demo addition, not the design).

  chip_depth.py RUN_DIR --exact [--max-exact 5]   exact <Z> per qubit on this box (MPS, no approximation)
  chip_depth.py RUN_DIR --go [--max-depth 8] [--shots 4096] [--backend ibm_kingston]   one job, all depths
  chip_depth.py RUN_DIR --job JOB_ID              fetch, score each depth against the exact values we have

Scores use ibm_prove.score (correlation, signal kept, shuffle p-value). Depths with no exact
answer get no score: the chip's numbers are reported as-is, and nothing claims they're right.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scaling_demo import build            # noqa: E402
from ibm_prove import z_from_counts, score  # noqa: E402


def load(run):
    c = json.loads((run / "chip_input.json").read_text())
    return np.array(c["strengths"]), np.array(c["directions"]), [tuple(e) for e in c["cx_edges"]], np.array(c["exact_z"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir"); ap.add_argument("--exact", action="store_true"); ap.add_argument("--go", action="store_true")
    ap.add_argument("--job"); ap.add_argument("--max-exact", type=int, default=5); ap.add_argument("--max-depth", type=int, default=8)
    ap.add_argument("--shots", type=int, default=4096); ap.add_argument("--backend", default="ibm_kingston")
    a = ap.parse_args()
    run = Path(a.run_dir); s, d, e, z1 = load(run)
    out_dir = run / "chip_depth"; out_dir.mkdir(exist_ok=True)

    if a.exact:
        from qiskit_aer import AerSimulator
        from qiskit.quantum_info import SparsePauliOp
        ex = json.loads((out_dir / "exact.json").read_text()) if (out_dir / "exact.json").exists() else {}
        for L in range(1, a.max_exact + 1):
            if str(L) in ex: continue
            qc = build(s, d, e, L)
            for q in range(42):
                qc.save_expectation_value(SparsePauliOp("I" * (41 - q) + "Z" + "I" * q), list(range(42)), label=f"z{q}")
            t = time.perf_counter()
            r = AerSimulator(method="matrix_product_state").run(qc).result().data(0)
            z = [float(r[f"z{q}"]) for q in range(42)]; dt = time.perf_counter() - t
            if L == 1: print(f"depth 1 vs organism: max diff {np.max(np.abs(np.array(z) - z1)):.2e}")
            ex[str(L)] = dict(z=z, seconds=dt); print(f"exact depth {L}: {dt:.1f}s", flush=True)
            (out_dir / "exact.json").write_text(json.dumps(ex, indent=1))
        return

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    from qiskit.transpiler import generate_preset_pass_manager
    service = QiskitRuntimeService()

    if a.job:
        job = service.job(a.job); res = job.result(); meta = json.loads((out_dir / "job.json").read_text())
        ex = json.loads((out_dir / "exact.json").read_text())
        rows = []
        for i, L in enumerate(meta["depths"]):
            z = z_from_counts(res[i].data.meas.get_counts())
            row = dict(depth=L, twoq=meta["twoq"][i], isa_depth=meta["isa_depth"][i], z_hw=z.tolist(),
                       mean_abs_z_hw=float(np.mean(np.abs(z))))
            if str(L) in ex:
                exz = np.array(ex[str(L)]["z"]); row.update(score=score(z, exz), mean_abs_z_exact=float(np.mean(np.abs(exz))))
            rows.append(row)
            sc = row.get("score")
            print(f"depth {L}: 2q gates {row['twoq']}, " + (
                f"r {sc['pearson_r']:.3f}, kept {sc['signal_kept']:.2f}, mae {sc['mae']:.3f}, signs {sc['sign_agreement_strong']:.0%} of {sc['n_strong']}, p {sc['p_value_vs_shuffled']:.4f}"
                if sc else "no exact answer to check against") + f", mean|Z| chip {row['mean_abs_z_hw']:.3f}")
        try: usage = res.metadata.get("execution", {}) if hasattr(res, "metadata") else {}
        except Exception: usage = {}
        (out_dir / "result.json").write_text(json.dumps(dict(job_id=a.job, backend=meta["backend"], shots=meta["shots"],
            rows=rows, usage_seconds=job.usage() if hasattr(job, "usage") else None,
            finished=time.strftime("%Y-%m-%d %H:%M")), indent=1))
        print(f"saved {out_dir / 'result.json'}"); return

    backend = service.backend(a.backend)
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=7)
    isas, twoq, dep = [], [], []
    for L in range(1, a.max_depth + 1):
        qc = build(s, d, e, L); qc.measure_all()
        isa = pm.run(qc); ops = isa.count_ops()
        twoq.append(int(sum(v for k, v in ops.items() if k in ("cx", "ecr", "cz", "rzz")))); dep.append(isa.depth()); isas.append(isa)
        print(f"depth {L}: transpiled depth {dep[-1]}, two-qubit gates {twoq[-1]}", flush=True)
    job = SamplerV2(mode=backend).run(isas, shots=a.shots)
    (out_dir / "job.json").write_text(json.dumps(dict(job_id=job.job_id(), backend=backend.name, shots=a.shots,
        depths=list(range(1, a.max_depth + 1)), twoq=twoq, isa_depth=dep, submitted=time.strftime("%Y-%m-%d %H:%M")), indent=1))
    print(f"submitted {job.job_id()} on {backend.name}")


if __name__ == "__main__":
    main()
