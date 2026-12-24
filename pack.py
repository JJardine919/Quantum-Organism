"""jimbo pack / jimbo unpack: save Voodoo to one file, and put her back.

What goes in a pack (paths are kept relative to your home folder):
  .voodoo/            her code (app/), memory, lessons, mood, transcripts, Big J snapshots
                      (NOT hive-venv: that's 430 MB of installed Python libraries,
                       rebuilt by the stick's RESTORE.sh if it's ever lost)
  organism_src/       Jimbo, dictation, the change log and its history
  .local/bin/<name>   the launcher commands (voodoo, jimbo, organism, dictate, changes)
  .claude/settings.json   the auto-change-log hook

Packs are saved to ~/voodoo_packs/ and copied to every plugged-in drive
that can take them (folder voodoo_packs/ on the drive).
"""
import datetime as dt
import shutil
import subprocess
import tarfile
from pathlib import Path

HOME = Path.home()
LOCAL_DIR = HOME / "voodoo_packs"
MEDIA = Path("/media") / HOME.name

ITEMS = [".voodoo", "organism_src",
         ".local/bin/voodoo", ".local/bin/jimbo", ".local/bin/organism",
         ".local/bin/dictate", ".local/bin/changes",
         ".claude/settings.json"]
SKIP_DIRS = {".voodoo/hive-venv"}
SKIP_NAMES = {"__pycache__"}


def _skip(info):
    rel = info.name
    if rel in SKIP_DIRS or any(rel.startswith(d + "/") for d in SKIP_DIRS):
        return None
    if any(part in SKIP_NAMES for part in rel.split("/")):
        return None
    return info


def _drives():
    """Plugged-in drives we can write to."""
    out = []
    if MEDIA.is_dir():
        for d in sorted(MEDIA.iterdir()):
            try:
                t = d / ".jimbo_write_test"
                t.touch(); t.unlink()
                out.append(d)
            except OSError:
                pass
    return out


def _size(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def make_pack(note="", copy_to_drives=True, quiet=False):
    say = (lambda *a: None) if quiet else print
    LOCAL_DIR.mkdir(exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = LOCAL_DIR / f"voodoo_pack_{stamp}.tar.gz"

    lines = [f"Voodoo pack made {dt.datetime.now():%Y-%m-%d %H:%M:%S}",
             f"note: {note or '-'}", "contains:"]
    with tarfile.open(dest, "w:gz") as tar:
        for rel in ITEMS:
            p = HOME / rel
            if p.exists():
                tar.add(p, arcname=rel, filter=_skip)
                lines.append(f"  {rel}")
        man = "\n".join(lines).encode() + b"\n"
        import io
        ti = tarfile.TarInfo("PACK_INFO.txt"); ti.size = len(man)
        tar.addfile(ti, io.BytesIO(man))
    say(f"Packed Voodoo -> {dest}  ({_size(dest.stat().st_size)})")

    if copy_to_drives:
        for d in _drives():
            target = d / "voodoo_packs"
            try:
                if shutil.disk_usage(d).free < dest.stat().st_size * 2:
                    say(f"  skipped {d.name}: not enough room")
                    continue
                target.mkdir(exist_ok=True)
                shutil.copy2(dest, target / dest.name)
                say(f"  copied to drive {d.name}")
            except OSError as e:
                say(f"  could not copy to {d.name}: {e.strerror}")
    return dest


def all_packs():
    places = [LOCAL_DIR] + [d / "voodoo_packs" for d in _drives()]
    if MEDIA.is_dir():  # read-only drives can still hold packs
        places += [d / "voodoo_packs" for d in MEDIA.iterdir()]
    seen, out = set(), []
    for pl in places:
        if pl.is_dir():
            for f in pl.glob("voodoo_pack_*.tar.gz"):
                if f.resolve() not in seen:
                    seen.add(f.resolve()); out.append(f)
    return sorted(out, key=lambda f: f.name)


def _info(f):
    try:
        with tarfile.open(f) as tar:
            return tar.extractfile("PACK_INFO.txt").read().decode()
    except Exception:
        return "(no info)"


def cmd_pack(a):
    make_pack(" ".join(a.note))


def cmd_unpack(a):
    packs = all_packs()
    if a.list or not packs:
        if not packs:
            print("No packs found. Make one with: jimbo pack")
            return
        for i, f in enumerate(packs, 1):
            note = _info(f).splitlines()[1] if _info(f) else ""
            print(f"{i:>3}. {f}  ({_size(f.stat().st_size)})  {note}")
        print("\nRestore one with: jimbo unpack NUMBER   (newest: jimbo unpack)")
        return

    if a.which is None:
        f = packs[-1]
    elif a.which.isdigit() and 1 <= int(a.which) <= len(packs):
        f = packs[int(a.which) - 1]
    else:
        f = Path(a.which).expanduser()
        if not f.is_file():
            print(f"Can't find pack: {a.which}   (see: jimbo unpack --list)")
            return

    print(f"Restore Voodoo from:\n  {f}\n")
    print(_info(f))
    print("This puts those files back over the current ones.")
    print("Your current Voodoo is packed first, so this can be undone.")
    if not a.yes:
        try:
            ans = input("Go ahead? [y/N] ").strip().lower()
        except EOFError:
            ans = ""
        if ans not in ("y", "yes"):
            print("Cancelled, nothing changed.")
            return

    if subprocess.run(["pgrep", "-f", "voodoo.py"], capture_output=True).returncode == 0:
        print("Note: Voodoo is running. Restart her after this so she loads the restored files.")

    safety = make_pack(f"auto: before unpacking {f.name}", copy_to_drives=False, quiet=True)
    print(f"Current state saved first -> {safety}")

    with tarfile.open(f) as tar:
        members = []
        for m in tar.getmembers():
            if m.name == "PACK_INFO.txt":
                continue
            if m.name.startswith("/") or ".." in Path(m.name).parts or m.issym() or m.islnk():
                print(f"  skipped unsafe entry: {m.name}")
                continue
            members.append(m)
        tar.extractall(HOME, members=members, filter="data")
    print(f"Restored {len(members)} files.")

    # the `voodoo` command is a link to her start script; links aren't unpacked, so remake it
    link, script = HOME / ".local/bin/voodoo", HOME / ".voodoo/voodoo.sh"
    if script.exists() and not link.exists():
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(script)
        print("Remade the `voodoo` command.")

    if not (HOME / ".voodoo/hive-venv/bin/python").exists():
        print("\nVoodoo's Python libraries (hive-venv) are missing on this computer.")
        print("Run the stick's RESTORE.sh once to reinstall them, then unpack again.")
    print("Done. If you undo this: jimbo unpack --list, and pick the 'auto: before unpacking' one.")


def main(argv):
    """Runs before Jimbo loads Voodoo's code, so unpack works even if she's gone."""
    import argparse
    p = argparse.ArgumentParser(prog="jimbo")
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("pack", help="save Voodoo to one file"); k.add_argument("note", nargs="*")
    n = sub.add_parser("unpack", help="put Voodoo back from a pack")
    n.add_argument("which", nargs="?"); n.add_argument("--list", action="store_true")
    n.add_argument("-y", "--yes", action="store_true", help="don't ask before restoring")
    a = p.parse_args(argv)
    (cmd_pack if a.cmd == "pack" else cmd_unpack)(a)
