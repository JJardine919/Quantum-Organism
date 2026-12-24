#!/usr/bin/env python3
"""changes: see what changed in the organism / Jimbo build, and what it affects.

  changes                 what changed since the last save, plus what it affects
  changes -d              same, with the exact lines (red = removed, green = added)
  changes save "note"     save a snapshot of everything right now
  changes log             list saved snapshots
  changes map             show every file and what it affects (no diff)
  changes show [SNAP]     what a saved snapshot changed vs the one before it (default: latest)
  changes undo FILE       put one file back the way it was before its last change
  changes auto            (run by the Claude Code hook after every edit; logs + snapshots)

Every change is also written to ~/organism_src/CHANGELOG.md: when, who (Voodoo or
another Claude session), which files, and a one-line reason.

Snapshots live in ~/organism_src/.history/ (plain copies, nothing installed).
The file list and the "affects" notes are in TRACKED below; keep them in step
with ARCHITECTURE.md when you add a file.
"""
import datetime, difflib, json, os, shutil, sys
from pathlib import Path

H = Path.home()
SRC = H / "organism_src"
HIST = SRC / ".history"

# path -> (part, what it affects when it changes)
TRACKED = {
    SRC / "organism_cli.py": ("Jimbo/organism CLI",
        "every command (run, talk, audit, full build), the banner, hands-free loop, "
        "how Voodoo is called and what context it gets"),
    SRC / "organism_fusion.py": ("14-layer fusion",
        "`run` and `audit` numbers and gates, the build line at start-up, and Voodoo's "
        "STARTING mood in the full build (it is seeded from layer 1)"),
    SRC / "pack.py": ("Pack / unpack (Voodoo backup)", "jimbo pack, jimbo unpack"),
    SRC / "jimbo_sockets.py": ("Socket engine (spec v2)",
        "the per-message fused pass in the full build and the context block Voodoo gets every turn"),
    SRC / "PRUNED.json": ("Pruned sockets", "which decoration sockets are switched off in the live pass"),
    SRC / "tests/test_sockets.py": ("Socket engine checks", "the extra checks beside the dial test"),
    SRC / "fused_layer/fused_layer.py": ("Fused single layer (12-23)", "the one-circuit-per-window scaffold; not wired into jimbo"),
    SRC / "fused_teqa/fused_teqa.py": ("Fused layer, TEQA v3.0 TE circuit (12-23)", "build 6 scaffold from Jim's TE spec; not wired into jimbo"),
    SRC / "fused_bridge/fused_bridge.py": ("Fused layer, TE + steroid bridge (12-23)", "build 5 scaffold; reads the release in place; not wired into jimbo"),
    SRC / "fused_tuned/fused_tuned.py": ("Fused layer, generic tuned circuit (12-23)", "build 4 scaffold, stopped before scoring; not wired into jimbo"),
    SRC / "fused_freq/fused_freq.py": ("Fused layer, frequency-only (12-23)", "build 3 scaffold; not wired into jimbo"),
    SRC / "single_layer/single_layer.py": ("Single layer scaffold, fixed copy", "Jim's 12-23 single-layer file with fixes; not wired into jimbo"),
    SRC / "single_layer_jimbo/single_layer_jimbo.py": ("Single-layer Jimbo v2, fixed copy", "Jim's 13:40 v2 (22 sockets) with Voodoo fixes; as-received copy beside it; not wired into jimbo"),
    SRC / "skills_seed.json": ("Skill book", "which skills fire, and the advice lines Voodoo is shown"),
    SRC / "tests/kill_test.py": ("Kill test", "the check that a kill at any layer leaves a loadable state"),
    SRC / "docs/BUILD_GUIDE.md": ("Build guide", "nothing at run time: documentation"),
    SRC / "docs/make_report.py": ("Report builder", "nothing at run time: rebuilds docs/BUILD_REPORT.html"),
    SRC / "dictate.py": ("Dictation",
        "`dictate`, hands-free listening in the full build, Enter-to-talk in --keyboard mode, "
        "which speech model is used and the hint words"),
    SRC / "changes.py": ("Change tracker", "`changes` and the auto-logging hook"),
    SRC / "ARCHITECTURE.md": ("Docs", "nothing at run time"),
    SRC / "organism-14-layer-fusion.md": ("Design notes", "nothing at run time"),
    H / ".voodoo/app/claude_collapse.py": ("Voodoo perception",
        "chaos / intent / mode readings in `talk` and the full build, AND the real `voodoo` program"),
    H / ".voodoo/app/aoi_collapse.py": ("Voodoo core math",
        "everything under claude_collapse: all mood readings, the `voodoo` program, Voodoo's MCP tools"),
    H / ".voodoo/app/voodoo.py": ("Voodoo program",
        "Voodoo's spoken answers in the full build and the `voodoo` command itself"),
    H / ".voodoo/app/voodoo_mcp.py": ("Voodoo tools for Claude Code",
        "the mcp__voodoo__* tools Claude Code uses (approvals, memory, Big J repair)"),
    H / ".voodoo/voodoo.sh": ("Launcher: voodoo", "which Python runs Voodoo"),
    H / ".local/bin/organism": ("Launcher: organism", "which Python runs the CLI"),
    H / ".local/bin/jimbo": ("Launcher: jimbo", "which Python runs the CLI"),
    H / ".local/bin/dictate": ("Launcher: dictate", "which Python runs dictation"),
    H / ".local/bin/organism15": ("Launcher: organism15",
        "which Python runs the real 15-layer organism, and the Big J missing-file check"),
    SRC / "organism15/organism14.py": ("15-layer organism (real)",
        "every `organism15` command: all 15 layers, the circuits, the gates"),
    SRC / "organism15/voodoo_cli.py": ("15-layer organism CLI",
        "`organism15 run / chat / check / edge / record / collect`"),
}

RED, GRN, CYN, YEL, DIM, OFF = (("\033[31m", "\033[32m", "\033[36m", "\033[33m", "\033[2m", "\033[0m")
                                if sys.stdout.isatty() else ("",) * 6)


def short(p):
    return str(p).replace(str(H), "~")


def key(p):  # flat name inside a snapshot folder
    return short(p).lstrip("~/").replace("/", "__")


def snaps():
    return sorted(d for d in HIST.glob("*") if d.is_dir()) if HIST.exists() else []


def read(p):
    try:
        return Path(p).read_text(errors="replace")
    except FileNotFoundError:
        return None


CHANGELOG = SRC / "CHANGELOG.md"


def save(note, quiet=False):
    d = HIST / datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    n = 1
    while d.exists():  # two saves in the same second
        d = d.with_name(d.name.split("+")[0] + f"+{n}"); n += 1
    d.mkdir(parents=True)
    for p in TRACKED:
        if p.exists():
            shutil.copy2(p, d / key(p))
    (d / "NOTE.json").write_text(json.dumps({"note": note, "time": d.name}))
    if not quiet:
        print(f"saved snapshot {d.name}: {note}")
    return d


def compare(show_diff):
    s = snaps()
    if not s:
        print("no snapshot yet: run  changes save \"baseline\""); return
    last = s[-1]
    note = json.loads((last / "NOTE.json").read_text())["note"]
    print(f"Changes since last save {CYN}{last.name}{OFF} ({note}):\n")
    hit = 0
    for p, (part, affects) in TRACKED.items():
        old, new = read(last / key(p)), read(p)
        if old == new:
            continue
        hit += 1
        if old is None:
            status, plus, minus = "NEW FILE", len(new.splitlines()), 0
        elif new is None:
            status, plus, minus = "DELETED", 0, len(old.splitlines())
        else:
            dl = list(difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=2))
            plus = sum(1 for l in dl if l.startswith("+") and not l.startswith("+++"))
            minus = sum(1 for l in dl if l.startswith("-") and not l.startswith("---"))
            status = "changed"
        print(f"{YEL}● {part}{OFF}  {short(p)}  [{status}: {GRN}+{plus}{OFF} {RED}-{minus}{OFF}]")
        print(f"  {DIM}affects:{OFF} {affects}")
        if show_diff and old is not None and new is not None:
            for l in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=2):
                if l.startswith(("+++", "---")):
                    continue
                c = GRN if l.startswith("+") else RED if l.startswith("-") else CYN if l.startswith("@@") else ""
                print(f"    {c}{l}{OFF}")
        print()
    if not hit:
        print("nothing changed.")
    elif not show_diff:
        print(f"{DIM}add -d to see the exact lines;  changes save \"note\" when you're happy.{OFF}")


def log():
    for d in snaps():
        n = json.loads((d / "NOTE.json").read_text())["note"]
        print(f"{d.name}  {n}")


def show_map():
    for p, (part, affects) in TRACKED.items():
        mark = "" if p.exists() else f"  {RED}(missing){OFF}"
        print(f"{YEL}{part}{OFF}  {short(p)}{mark}\n  {DIM}affects:{OFF} {affects}\n")


def undo(name):
    s = snaps()
    match = [p for p in TRACKED if p.name == name or short(p) == name or str(p) == name]
    if not s or not match:
        print("usage: changes undo FILE   (a tracked file name, e.g. dictate.py)"); return
    p = match[0]; cur = read(p)
    # newest snapshot whose copy of this file differs from what's there now
    src = next((d / key(p) for d in reversed(s) if (d / key(p)).exists() and read(d / key(p)) != cur), None)
    if src is None:
        print(f"no earlier version of {short(p)} saved"); return
    shutil.copy2(p, p.with_suffix(p.suffix + ".before-undo")) if p.exists() else None
    shutil.copy2(src, p)
    print(f"restored {short(p)} from {src.parent.name} (your version kept as {p.name}.before-undo)")


def changed_vs(snap):
    out = []
    for p in TRACKED:
        old, new = read(snap / key(p)) if snap else None, read(p)
        if old != new:
            dl = list(difflib.unified_diff((old or "").splitlines(), (new or "").splitlines(), lineterm="", n=0))
            plus = sum(1 for l in dl if l.startswith("+") and not l.startswith("+++"))
            minus = sum(1 for l in dl if l.startswith("-") and not l.startswith("---"))
            out.append((p, plus, minus))
    return out


def who_did_it():
    """Walk up the process tree: is this edit coming from Voodoo?"""
    pid = os.getppid()
    for _ in range(12):
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            stat = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            break
        if "voodoo.py" in cmd or "voodoo_mcp.py" in cmd:
            return "Voodoo"
        pid = int(stat.rsplit(")", 1)[1].split()[1])
        if pid <= 1:
            break
    return "Claude Code session"


def auto():
    try:
        ev = json.loads(sys.stdin.read() or "{}")
    except ValueError:
        ev = {}
    s = snaps()
    ch = changed_vs(s[-1] if s else None)
    if not ch:
        return
    who = who_did_it()
    files = ", ".join(f"{p.name} (+{a} -{r})" for p, a, r in ch)
    snap = save(f"auto: {who} changed {files}", quiet=True)
    when = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    if not CHANGELOG.exists():
        CHANGELOG.write_text("# Changelog: organism / Jimbo build\n\nEvery change to a tracked file, newest at the bottom.\n"
                             "Undo one file: `changes undo FILE`. See a change: `changes show SNAPSHOT`.\n\n")
    with CHANGELOG.open("a") as f:
        f.write(f"## {when} - {who}\n- files: {files}\n- affects: "
                + "; ".join(TRACKED[p][0] for p, _, _ in ch)
                + f"\n- tool: {ev.get('tool_name', '?')}, snapshot `{snap.name}`\n- why: _(not written yet)_\n\n")
    msg = (f"You just changed tracked file(s): {files}. A snapshot ({snap.name}) and a CHANGELOG entry were saved "
           f"automatically. Now replace the last '_(not written yet)_' in {CHANGELOG} with one plain line saying "
           f"what you changed and why, so Jim can undo it later if needed.")
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": msg}}))


def show(name=None):
    s = snaps()
    if len(s) < 2:
        print("need at least two snapshots"); return
    i = next((k for k, d in enumerate(s) if d.name == name), len(s) - 1) if name else len(s) - 1
    if i == 0:
        print("that's the first snapshot; nothing before it"); return
    a, b = s[i - 1], s[i]
    print(f"{CYN}{b.name}{OFF}: {json.loads((b / 'NOTE.json').read_text())['note']}\n")
    for p, (part, affects) in TRACKED.items():
        old, new = read(a / key(p)), read(b / key(p))
        if old == new:
            continue
        print(f"{YEL}● {part}{OFF}  {short(p)}\n  {DIM}affects:{OFF} {affects}")
        for l in difflib.unified_diff((old or "").splitlines(), (new or "").splitlines(), lineterm="", n=2):
            if l.startswith(("+++", "---")):
                continue
            c = GRN if l.startswith("+") else RED if l.startswith("-") else CYN if l.startswith("@@") else ""
            print(f"    {c}{l}{OFF}")
        print()


def main():
    a = sys.argv[1:]
    if not a or a[0] in ("-d", "--diff"):
        compare(show_diff=bool(a))
    elif a[0] == "save":
        save(" ".join(a[1:]) or "snapshot")
    elif a[0] == "log":
        log()
    elif a[0] == "map":
        show_map()
    elif a[0] == "auto":
        try:
            auto()
        except Exception as e:  # never break the editor that called us
            print(f"changes auto failed: {e}", file=sys.stderr)
    elif a[0] == "show":
        show(a[1] if len(a) > 1 else None)
    elif a[0] == "undo" and len(a) > 1:
        undo(a[1])
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
