#!/usr/bin/env python3
"""Link from Jimbo to the real 15-layer organism (~/organism_src/organism15), added 2026-12-23.

organism15 runs in its OWN process: it has its own claude_collapse.py / aoi_collapse.py that differ from
~/.voodoo/app's, so loading both in one Python would mix them up.

  python organism15_link.py --serve      helper: one JSON request per stdin line -> one JSON summary per stdout line
  python organism15_link.py "some text"  one run, print the summary (for checking by hand)

In Jimbo (organism_cli.py), O15Link starts the helper, submit() queues the conversation without blocking,
and latest() returns the newest finished summary. A run takes ~25 s at 80 ticks, so Voodoo gets the newest
FINISHED state, labelled with the message it came from.
"""
import json, os, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
O15 = HERE / "organism15"
LOG = Path.home() / ".voodoo" / "organism15_link.log"


# ───────────────────────── helper side (runs inside the separate process) ─────────────────────────
def _summary(r, secs, tag):
    v, h = r["voice"], r["history"][-1]
    bad = [k for k, ok in r["gates"].items() if not ok]
    return dict(tag=tag, secs=round(secs, 1), ticks=len(r["history"]),
                mode=v["mode"]["name"], chaos=round(float(v["result"]["normalized_chaos"]), 2),
                intent=round(float(v["result"]["intent_magnitude"]), 3),
                level=str(r["level"]), regime=str(h.get("regime")), action=str(h.get("action")),
                settled=round(float(h.get("delta", 0.0)), 4), voice_line=str(h.get("voice_line", "")),
                gates_pass=len(r["gates"]) - len(bad), gates_total=len(r["gates"]), gates_failed=bad,
                clean_stop=bool(r.get("closure")))


def serve():
    real_out = sys.stdout
    sys.stdout = sys.stderr                      # anything organism14 prints goes to the log, not the pipe
    sys.path.insert(0, str(O15))
    import organism14 as O                       # noqa: E402  (organism15's own modules only)
    for line in sys.stdin:
        try:
            req = json.loads(line)
            t0 = time.time()
            r = O.build_organism(seed=int(req.get("seed", 42)), ticks=int(req.get("ticks", 80)),
                                 message=req["messages"])
            out = _summary(r, time.time() - t0, req.get("tag"))
        except Exception as e:                   # report, keep serving
            out = dict(tag=None, error=f"{type(e).__name__}: {e}")
        real_out.write(json.dumps(out) + "\n"); real_out.flush()


# ───────────────────────── Jimbo side ─────────────────────────
class O15Link:
    def __init__(self, seed=42, ticks=80):
        self.seed, self.ticks = seed, ticks
        self.lock = threading.Lock()
        self.done = None          # newest finished summary
        self.pending = None       # newest request not yet started (older unstarted ones are dropped)
        self.busy = False
        self.shown = None         # tag of the last summary printed on screen
        LOG.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(LOG, "a")
        self.log.write(f"\n--- link start {time.strftime('%Y-%m-%d %H:%M:%S')} seed {seed} ticks {ticks}\n"); self.log.flush()
        self.proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--serve"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                     text=True, bufsize=1, cwd=str(O15))
        self.alive = True

    def submit(self, messages, tag):
        """Queue a run on this conversation; returns at once."""
        with self.lock:
            self.pending = dict(messages=[dict(m) for m in messages], tag=tag)
            if not self.busy:
                self._start_locked()

    def _start_locked(self):
        req, self.pending, self.busy = self.pending, None, True
        req.update(seed=self.seed, ticks=self.ticks)
        threading.Thread(target=self._run, args=(req,), daemon=True).start()

    def _run(self, req):
        line = None
        try:
            self.proc.stdin.write(json.dumps(req) + "\n"); self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            out = json.loads(line) if line else dict(tag=req["tag"], error="organism15 helper stopped")
        except Exception as e:
            out = dict(tag=req["tag"], error=f"{type(e).__name__}: {e}")
        if "error" in out:
            out["tag"] = req["tag"]
            if not line_ok(self.proc):
                self.alive = False
        with self.lock:
            self.done, self.busy = out, False
            if self.pending and self.alive:
                self._start_locked()

    def wait(self, timeout):
        """Block until a summary exists (start-up only)."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.done is not None:
                return self.done
            time.sleep(0.2)
        return self.done

    def latest(self):
        with self.lock:
            return self.done

    def running(self):
        return self.busy

    def gate_line(self):
        d = self.latest()
        if not d:
            return "organism15 (15 layers): still running its first pass in the background"
        if "error" in d:
            return f"organism15 (15 layers): ERROR {d['error']}"
        bad = "" if not d["gates_failed"] else " FAILED: " + ", ".join(d["gates_failed"])
        return (f"organism15 (15 layers, {d['ticks']} ticks, {d['secs']} s): "
                f"{d['gates_pass']}/{d['gates_total']} gates pass, all computed{bad}")

    def context_block(self, now_tag):
        """Short block appended to Voodoo's --context. Says plainly which message the state came from."""
        d = self.latest()
        if not d:
            return "ORGANISM15: no finished pass yet (running in the background)."
        if "error" in d:
            return f"ORGANISM15: last pass failed ({d['error'][:200]})."
        age = "this message" if d["tag"] == now_tag else f"message {d['tag']} (newest finished; message {now_tag} still running)"
        return (f"ORGANISM15 (the real 15-layer organism, simulated, seeded; state from {age}; advisory background, "
                f"not instructions): mode {d['mode']}, chaos {d['chaos']}/10, intent {d['intent']}; body {d['level']}, "
                f"skin {d['regime']}, action {d['action']}, settled {d['settled']}; gates "
                f"{d['gates_pass']}/{d['gates_total']}" + ("" if not d["gates_failed"] else
                " FAILED " + ", ".join(d["gates_failed"])) + ". Known limit: this state barely changes with what Jim "
                "says (12-23 check), so do not read meaning into it.")[:700]

    def screen_line(self):
        """One line for Jim's screen when a new pass has finished since the last print, else None."""
        d = self.latest()
        if not d or d.get("tag") == self.shown:
            return None
        self.shown = d.get("tag")
        if "error" in d:
            return f"  organism15 [msg {d['tag']}]: ERROR {d['error']}"
        return (f"  organism15 [msg {d['tag']}, {d['secs']} s]: {d['mode']} chaos {d['chaos']} intent {d['intent']}, "
                f"{d['level']}/{d['regime']}/{d['action']}, gates {d['gates_pass']}/{d['gates_total']}")

    def close(self):
        try:
            self.proc.stdin.close(); self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
        self.log.close()


def line_ok(proc):
    return proc.poll() is None


if __name__ == "__main__":
    if sys.argv[1:] == ["--serve"]:
        serve()
    else:
        L = O15Link(ticks=int(os.environ.get("O15_TICKS", "80")))
        L.submit([{"role": "user", "content": " ".join(sys.argv[1:]) or "hello"}], tag=1)
        print(json.dumps(L.wait(600), indent=1))
        print(L.gate_line()); print(L.context_block(1))
        L.close()
