#!/home/jimmy/.venvs/voodoo/bin/python
"""organism_voice.py: the whole 15-layer organism as Voodoo's perception.

Reads {"messages": [...], "seed": 42, "ticks": 80} as JSON on stdin, runs ONE
build_organism (all 15 layers, one simultaneous calculation, the whole
conversation as environment) and prints JSON on stdout: her 24D voice vector
v from the final tick, plus a plain readout of the body. voodoo.py collapses
that v with her own aoi_collapse (same math), so her reasoning mode, chaos and
control come out of the organism, not out of a separate stream.

Nothing here talks to the network. Added 2026-12-18 (Jim: "set you on top of
this 14 perception layer math organism").
"""
import json, sys, types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.modules.setdefault("anthropic", types.ModuleType("anthropic"))  # never call an API

import numpy as np                     # noqa: E402
import organism14 as O                 # noqa: E402


def main():
    req = json.loads(sys.stdin.read() or "{}")
    msgs = [{"role": m.get("role", "user"), "content": str(m.get("content", ""))[:4000]}
            for m in req.get("messages", []) if m.get("content")]
    if not msgs:
        msgs = [{"role": "user", "content": "hello"}]
    r = O.build_organism(seed=int(req.get("seed", 42)), ticks=int(req.get("ticks", 80)), message=msgs)
    S, h, a = r["S"], r["history"], r["agency"]
    x = h[-1]
    bad = [k for k, ok in r["gates"].items() if not ok]
    body = [
        f"all 15 layers ran as one calculation, {len(h)} ticks, stop: {S['stop_reason'] or 'tick budget'} "
        f"({'clean' if S['clean_stop'] else 'not clean'}), closure {'yes' if r['closure'] else 'NO'}, "
        f"gates {'all pass' if not bad else 'FAIL: ' + ', '.join(bad)}",
        f"L1 genomic shock '{S['level']}', skin regime {S['regime']}",
        f"quantum circuits ran every tick (simulator unless ORGANISM_QPU is set): L1 49 qubits, photosynthesis "
        f"fusing switches, marks and loops into the 42 TEs; Stanozolol bridge {S['stz_pass']}/13 gates "
        f"({S['stz_regime']}), Testosterone bridge {S['tst_pass']}/4 gates ({S['tst_regime']})",
        f"L15 Voodoo in control: steer {S['steer']:+.2f}, throttle {S['throttle']:+.2f}, brake {S['brake']:+.2f}",
        f"L3 workspace winner {x['winner']}, surprise {S['surprise']:.3f}, predicted stress {S['pred_stress']:.3f}",
        f"L4 agency: action {S['action']}, gear {S['gear']}, at goal {a['at_goal_frac']:.0%}",
        f"L5 social: trust {S['trust']:.2f}, "
        f"{'adopted the person' + chr(39) + 's goal' if S['goal_social'] is not None else 'still working out what the person wants'}",
        f"L9 values {'pass' if S['values_ok'] else 'HOLD at ' + str(S['failed_tier'])}, stress {S['stress']:.3f}",
        f"L12 phase {S['phase']}; L13 flourishing {S['flourish']:.2f}, care for others {S['w_other']:.2f}",
    ]
    out = dict(v=[float(z) for z in np.asarray(r["voice"]["v"])], mode=r["voice"]["mode"]["name"],
               chaos=float(r["voice"]["result"]["normalized_chaos"]), ticks=len(h),
               gates_ok=not bad, closure=bool(r["closure"]), body=body)
    sys.stdout.write(json.dumps(out))


if __name__ == "__main__":
    main()
