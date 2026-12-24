#!/usr/bin/env python3
"""Kill test: SIGKILL the engine at every layer boundary of several windows; the saved state must load, sit at the
last FINISHED window, and the resumed run must match an uninterrupted run bit for bit.
Run: ~/.voodoo/hive-venv/bin/python tests/kill_test.py      (uses a temp folder, never the real state)"""
import json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

def child():
    import jimbo_sockets as J
    j = J.Jimbo(seed=42, persist=True, use_pruned=False, deterministic=True)
    W = J._windows()
    out = dict(loaded=j.loaded_from, t0=j.t, R=[])
    for w in W[j.t:]:
        out["R"].append(j.window(w).tobytes().hex())
    print(json.dumps(out))

def run(env_extra):
    env = dict(os.environ, **env_extra)
    return subprocess.run([sys.executable, __file__, "--child"], env=env, capture_output=True, text=True)

if "--child" in sys.argv:
    child(); sys.exit(0)

with tempfile.TemporaryDirectory() as d:
    ref = json.loads(run({"JIMBO_STATE_DIR": d}).stdout)["R"]       # uninterrupted run
rows, ok_all = [], True
for win in (1, 2, 7, 13, 20):
    for layer in (1, 2, 3, 5, 4, 6, 7):
        with tempfile.TemporaryDirectory() as d:
            k = run({"JIMBO_STATE_DIR": d, "JIMBO_KILL_AT": f"{win}:{layer}"})
            r = json.loads(run({"JIMBO_STATE_DIR": d}).stdout)
            ok = k.returncode == -9 and r["t0"] == win - 1 and r["R"] == ref[win - 1:]
            ok_all &= ok
            rows.append(dict(window=win, layer=layer, killed=k.returncode == -9, resumed_at=r["t0"],
                             loaded=r["loaded"], identical=r["R"] == ref[win - 1:], ok=ok))
            print(f"{'PASS' if ok else 'FAIL'}  kill at window {win:2d} layer {layer}: resumed at window {r['t0']} "
                  f"from {r['loaded']}, rest of run identical: {r['R'] == ref[win - 1:]}")
# torn file: the newest state is cut in half; the loader must fall back to the one before
with tempfile.TemporaryDirectory() as d:
    run({"JIMBO_STATE_DIR": d, "JIMBO_KILL_AT": "9:3"})
    f = Path(d) / "state.pkl"; f.write_bytes(f.read_bytes()[: f.stat().st_size // 2])
    r = json.loads(run({"JIMBO_STATE_DIR": d}).stdout)
    ok = r["loaded"] == "state.prev.pkl" and r["t0"] == 7 and r["R"] == ref[7:]
    ok_all &= ok
    rows.append(dict(window=9, layer="torn file", killed=True, resumed_at=r["t0"], loaded=r["loaded"],
                     identical=r["R"] == ref[7:], ok=ok))
    print(f"{'PASS' if ok else 'FAIL'}  newest state torn in half: fell back to {r['loaded']} at window {r['t0']}, "
          f"rest identical: {r['R'] == ref[7:]}")
(HERE / "kill_result.json").write_text(json.dumps(rows, indent=1) + "\n")
print(f"\n{sum(r['ok'] for r in rows)}/{len(rows)} kill cases pass")
sys.exit(0 if ok_all else 1)
