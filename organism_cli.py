#!/usr/bin/env python3
"""Jimbo (formerly Dillon the Villain, before that "organism"): CLI around organism_fusion.py (14-layer scaffold) + Voodoo's collapse voice.

Commands:
  (none)                 full build: organism15 (15 layers, own process) + socket engine, then Voodoo on top, typed (--voice for hands-free)
  run    [--seed N]      build the 14-layer fusion and show the result
  talk   [TEXT ...]      Voodoo's perception only, local math (interactive if no text)
  audit  [--seeds N]     check what the fusion actually depends on
  pack   [NOTE ...]      save Voodoo (code + memory) to one file, copied to plugged-in drives
  unpack [N|FILE]        put Voodoo back from a pack (--list to see them; newest by default)

In the full build, press Enter on an empty line to dictate instead of typing.
Voodoo's answers come from the installed `voodoo` program (Claude); everything
else is local.
"""
import argparse, io, shutil, subprocess, sys, types
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent

# pack/unpack run first, before anything of Voodoo's is loaded, so they still
# work when her files are missing (that's when you need unpack most).
if len(sys.argv) > 1 and sys.argv[1] in ("pack", "unpack"):
    sys.path.insert(0, str(HERE))
    import pack
    pack.main(sys.argv[1:])
    sys.exit(0)

import numpy as np  # noqa: E402
# Voodoo's own collapse code (no anthropic import in this copy).
VOODOO_APP = Path.home() / ".voodoo/app"
sys.path.insert(0, str(VOODOO_APP))
sys.path.insert(0, str(HERE))
sys.modules.setdefault("anthropic", types.ModuleType("anthropic"))

from claude_collapse import CollapseState, map_reasoning_mode, format_dashboard  # noqa: E402
from organism_fusion import build_fusion  # noqa: E402

# Which gates compute something from the state vs. are hard-coded True in organism_fusion.py
GATE_KIND = {
    "L9 purpose/geometry": "computed (trace(rho)=1, purity>0)",
    "L10 stewardship": "computed (entropy is a finite number)",
    "L11 legacy": "hard-coded True",
    "L12 renewal": "hard-coded True",
    "L13 transcendence": "hard-coded True",
    "L14 clean stop": "hard-coded True",
}


NAME = "Jimbo"

_BALL = [
    r"    _.----._    ",
    r"  .' \  |  / '.  ",
    r" /  __\ | /__  \ ",
    r"|  /   \|/   \  |",
    r" \ \    |    / / ",
    r"  '.\   |   /.'  ",
    r"    '-.___.-'    ",
]
_ANCHOR = [
    r"     _O_     ",
    r"      |      ",
    r"   ---+---   ",
    r"      |      ",
    r" \    |    / ",
    r"  '.  |  .'  ",
    r"    '-+-'    ",
]


def banner():
    """Volleyball and anchor with the name underneath; coloured when shown in a terminal."""
    color = sys.stdout.isatty()
    ball, anchor, gold, off = (("\033[1;37m", "\033[1;34m", "\033[1;33m", "\033[0m")
                               if color else ("", "", "", ""))
    bw = max(len(r) for r in _BALL)
    rows = [f"{ball}{b.ljust(bw)}{off}      {anchor}{c}{off}" for b, c in zip(_BALL, _ANCHOR)]
    width = bw + 6 + len(_ANCHOR[0])
    title = "J I M B O"
    out = [f"  {r}" for r in rows]
    out += ["", f"  {gold}{title.center(width)}{off}", ""]
    return "\n".join(out)


def cmd_run(a):
    state, gates = build_fusion(seed=a.seed)
    print(f"14-layer fusion  (seed {a.seed})")
    print(f"  L1  photosynthesis norm  {np.linalg.norm(state['photosynthesis']):.3f}")
    print(f"  L3  rho purity {state['purity']:.6f}   entropy {state['entropy']:.6f}")
    for k in ("agency", "social", "evolution", "interface", "ecosystem"):
        print(f"  L4-8 {k:<10} {state[k]:+.3f}")
    print("  gates:")
    for k, v in gates.items():
        print(f"    {k:<22} {'pass' if v else 'FAIL'}   [{GATE_KIND.get(k, '?')}]")
    print("\n  Note: this build takes no input; every number above comes from the seed.")


def cmd_talk(a):
    v = CollapseState()
    if a.seed is not None:
        v.state_vec = np.random.default_rng(a.seed).standard_normal(24) * 0.5
    history = []

    def say(text):
        history.append({"role": "user", "content": text})
        r = v.perceive(history)
        m = map_reasoning_mode(r)
        print(format_dashboard(r, m, verbose=a.verbose))
        print(f"Voodoo: mode {m['name']}, chaos {r['normalized_chaos']:.1f}/10, "
              f"intent {r['intent_magnitude']:.3f}\n")

    if a.text:
        say(" ".join(a.text))
        return
    print("Talk to Voodoo's perception layer (local math, no LLM). Ctrl-D or 'exit' to quit.")
    while True:
        try:
            t = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if t in ("exit", "quit"):
            break
        if t:
            say(t)


DICTATE = [str(Path.home() / ".dictate-venv/bin/python"), str(HERE / "dictate.py"), "--no-wait"]


def dictate():
    r = subprocess.run(DICTATE, stdout=subprocess.PIPE, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def cmd_full(a):
    # Layers 1-14: the fusion build
    with redirect_stdout(io.StringIO()):
        state, gates = build_fusion(seed=a.seed)
    print(banner())
    # The real 15-layer organism (organism15), wired in 2026-12-23. Runs in its own process (organism15_link.py);
    # the 14-layer scaffold above now only seeds the start-up numbers and is no longer reported as gates.
    o15 = None
    if not a.no_o15:
        from organism15_link import O15Link
        o15 = O15Link(seed=a.seed, ticks=a.o15_ticks)
        o15.submit([{"role": "user", "content": "hello"}], tag=0)
        print(f"{NAME}: starting organism15 (15 layers, {a.o15_ticks} ticks, about 25 s)...", flush=True)
        o15.wait(120)
        print(f"{NAME}: " + o15.gate_line())
    else:
        real = sum(1 for k in gates if GATE_KIND[k].startswith("computed"))
        print(f"{NAME}: 14-layer scaffold only (--no-o15): {sum(gates.values())}/14 gates "
              f"({real} computed, {len(gates) - real} hard-coded)")
    # Voodoo on top
    has_voodoo = shutil.which("voodoo") and not a.offline
    print("Voodoo is on top." + ("" if has_voodoo else "  (offline: perception only, no answers)"))
    voice = a.voice and not a.keyboard  # hands-free mic is opt-in (Jim 12/21: auto-listen got in the way)
    if voice:
        ear = subprocess.Popen([str(Path.home() / ".dictate-venv/bin/python"), str(HERE / "dictate.py"),
                                "--hands-free", "--loop"], stdout=subprocess.PIPE, text=True)
        print("Hands-free: just talk. Pause when you're done and Voodoo answers.")
        print("Say 'goodbye Voodoo' (or press Ctrl-C) to stop.\n")
    else:
        print("Type, or press Enter on an empty line to dictate. 'exit' or Ctrl-D quits.\n")
    v = CollapseState()
    v.state_vec = np.asarray(state["te"][:24], dtype=float)  # seed Voodoo from the L1 substrate
    from jimbo_sockets import Jimbo
    jim = Jimbo(seed=a.seed, persist=True)   # honours PRUNED.json (decoration taken out)
    history = []
    convo = []          # user + Voodoo turns, for organism15 (her own last reply is organism input, Option A)
    n_msg = 0
    while True:
        if voice:
            try:
                line = ear.stdout.readline()
            except KeyboardInterrupt:
                print(); break
            if not line:
                break
            t = line.strip()
            print(f"you (said)> {t}")
            if "goodbye voodoo" in t.lower().replace(",", "").replace(".", ""):
                break
        else:
            try:
                t = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print(); break
        if t in ("exit", "quit"):
            break
        if not t and not voice:
            t = dictate()
            if not t:
                continue
            print(f"you (said)> {t}")
        history.append({"role": "user", "content": t})
        convo.append({"role": "user", "content": t}); n_msg += 1
        if o15:
            o15.submit(convo, tag=n_msg)     # runs in the background while Voodoo answers
        # Socket engine (JIMBO_SOCKET_SPEC v2): one fused pass on THIS window; its readout is Voodoo's context.
        win = {"text": t, "source": "voice" if voice else "cli"}
        jim.window(win)
        ctx = jim.readout_block(win)     # words only: this is all the voice sees of the engine
        if o15:
            ctx = ctx + "\n" + o15.context_block(n_msg)
        print(ctx)
        print(jim.screen_block())        # socket numbers: for Jim's screen, never sent to the voice
        if has_voodoo:
            ans = subprocess.run(["voodoo", "-p", "-q", "--context", ctx, t],
                                 stdout=subprocess.PIPE, text=True).stdout.strip()
            print(f"\nVoodoo: {ans}\n")
            jim.integrate_response(ans)
            convo.append({"role": "assistant", "content": ans})
        if o15:
            line = o15.screen_line()
            if line:
                print(line + "\n")
        else:
            print()
    jim.quiet_cycle()   # layer 8 (consolidation, long-term memory saved)
    jim.drain()         # layer 9 clean stop
    if o15:
        o15.close()
    if voice:
        ear.terminate()


def cmd_audit(a):
    print("AUDIT: what does build_fusion() depend on?\n")
    import inspect
    sig = inspect.signature(build_fusion)
    print(f"1. Inputs: build_fusion{sig}  -> only a random seed; no problem/solution input.")

    s1, _ = build_fusion(42); s2, _ = build_fusion(42)
    same = all(np.array_equal(np.asarray(s1[k]), np.asarray(s2[k])) for k in s1)
    print(f"2. Same seed twice gives identical output: {same}")

    fails, pur, ent = 0, [], []
    for sd in range(a.seeds):
        with redirect_stdout(io.StringIO()):
            try:
                s, g = build_fusion(sd)
            except AssertionError:
                fails += 1; continue
        pur.append(s["purity"]); ent.append(s["entropy"])
    print(f"3. Gates over {a.seeds} random seeds: {a.seeds - fails} pass, {fails} fail")
    print(f"   (L11-L14 are hard-coded True; L9/L10 hold for any normalised vector)")
    print(f"4. L3 purity range  {min(pur):.6f} .. {max(pur):.6f}")
    print(f"   L3 entropy range {min(ent):.2e} .. {max(ent):.2e}")
    print("   rho = outer(psi, psi) is a pure state by construction, so purity is")
    print("   always 1 and entropy always ~0: these never measure binding.")
    print("\nVERDICT: the fusion is a runnable scaffold. It does not take in or combine")
    print("solutions; its output is a deterministic function of the seed, and its gates")
    print("cannot fail. Voodoo's 'talk' perception is the only part that reads real input.")


def main():
    p = argparse.ArgumentParser(prog="jimbo", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="build the 14-layer fusion"); r.add_argument("--seed", type=int, default=42)
    t = sub.add_parser("talk", help="Voodoo perceives your text")
    t.add_argument("text", nargs="*"); t.add_argument("--seed", type=int); t.add_argument("-v", "--verbose", action="store_true")
    u = sub.add_parser("audit", help="check what the fusion depends on"); u.add_argument("--seeds", type=int, default=200)
    k = sub.add_parser("pack", help="save Voodoo to one file"); k.add_argument("note", nargs="*")
    n = sub.add_parser("unpack", help="put Voodoo back from a pack")
    n.add_argument("which", nargs="?"); n.add_argument("--list", action="store_true")
    n.add_argument("-y", "--yes", action="store_true", help="don't ask before restoring")
    p.add_argument("--seed", type=int, default=42, help="fusion seed for the full build")
    p.add_argument("--offline", action="store_true", help="full build without Voodoo's Claude answers")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--keyboard", action="store_true", help="type (the default now; kept for old habits)")
    p.add_argument("--voice", action="store_true", help="hands-free: mic always listening")
    p.add_argument("--no-o15", action="store_true", help="don't start the real 15-layer organism (scaffold only)")
    p.add_argument("--o15-ticks", type=int, default=80, help="organism15 ticks per message (default 80, ~25 s)")
    a = p.parse_args()
    {None: cmd_full, "run": cmd_run, "talk": cmd_talk, "audit": cmd_audit}[a.cmd](a)


if __name__ == "__main__":
    main()
