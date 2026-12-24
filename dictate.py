#!/usr/bin/env python3
"""dictate: push-to-talk speech-to-text, fully offline (Whisper small.en on CPU).

  dictate            press Enter to start, Enter to stop; prints the text
  dictate --copy     also copy the text to the clipboard (needs wl-clipboard)
  dictate --test     record 3 s and report the mic level

Uses the default PipeWire microphone. Status messages go to stderr, text to stdout,
so other programs can call it:  text=$(dictate)
"""
import argparse, os, shutil, subprocess, sys, tempfile, time, wave
import numpy as np

MODEL = os.environ.get("DICTATE_MODEL", "distil-large-v3")
# words Jim uses a lot; nudges Whisper toward them
HINT = "Voodoo, Big J, organism, dictating, dictation, Lattice24, CO2e, Claude, Climate TRACE."


def err(*a):
    print(*a, file=sys.stderr, flush=True)


def tty_input(prompt):
    # read Enter from the terminal even when stdout is captured by $(...)
    err(prompt)
    try:
        with open("/dev/tty") as t:
            t.readline()
    except OSError:
        try:
            input()
        except EOFError:
            pass


def record(path, seconds=None):
    cmd = ["arecord", "-q", "-D", "default", "-f", "S16_LE", "-r", "16000", "-c", "1"]
    if seconds:
        cmd += ["-d", str(seconds)]
    p = subprocess.Popen(cmd + [path], stderr=subprocess.DEVNULL)
    if seconds:
        p.wait(); return
    tty_input("🎙  recording... press Enter to stop")
    p.terminate(); p.wait()


def level(path):
    if not os.path.exists(path) or os.path.getsize(path) <= 44:
        return 0, 0.0
    with wave.open(path) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float)
    if not len(a):
        return 0, 0.0
    return int(np.abs(a).max()), len(a) / 16000


def transcribe(path):
    from faster_whisper import WhisperModel
    m = WhisperModel(MODEL, device="cpu", compute_type="int8")
    with wave.open(path) as w:  # load ourselves; skips PyAV (version clash)
        audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
    segs, _ = m.transcribe(audio, language="en", vad_filter=True, beam_size=5, initial_prompt=HINT)
    return " ".join(s.text.strip() for s in segs).strip()


def listen(max_secs=30, silence=1.2, log=err):
    """Hands-free: wait for speech, stop after `silence` seconds of quiet. Returns float32 audio or None."""
    rate, blk = 16000, 1600  # 0.1 s blocks
    p = subprocess.Popen(["arecord", "-q", "-D", "default", "-f", "S16_LE", "-r", str(rate), "-c", "1", "-t", "raw"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        def block():
            b = p.stdout.read(blk * 2)
            return np.frombuffer(b, np.int16).astype(np.float32) if b else None
        noise = [np.sqrt(np.mean(x ** 2)) for x in (block() for _ in range(5)) if x is not None and len(x)]
        if not noise or max(noise) == 0:
            return False  # no mic signal at all
        thresh = max(np.median(noise) * 3.0, 400.0)
        log("🎙  listening... (just talk)")
        pre, chunks, quiet, talking = [], [], 0, False
        while True:
            x = block()
            if x is None:
                return None
            loud = np.sqrt(np.mean(x ** 2)) > thresh
            if not talking:
                pre = (pre + [x])[-3:]
                if loud:
                    talking, chunks = True, pre[:]
                continue
            chunks.append(x)
            quiet = 0 if loud else quiet + 1
            if quiet * 0.1 >= silence or len(chunks) * 0.1 >= max_secs:
                break
        audio = np.concatenate(chunks) / 32768.0
        return audio if len(audio) > rate * 0.4 else None
    finally:
        p.terminate(); p.wait()


_MODEL = None


def transcribe_audio(audio):
    global _MODEL
    from faster_whisper import WhisperModel
    if _MODEL is None:
        _MODEL = WhisperModel(MODEL, device="cpu", compute_type="int8")
    segs, _ = _MODEL.transcribe(audio.astype(np.float32), language="en", vad_filter=True, beam_size=5, initial_prompt=HINT)
    return " ".join(s.text.strip() for s in segs).strip()


NO_MIC = ("!! no sound from the microphone. Plug in a USB/headset mic, then pick it in\n"
          "   Settings > Sound > Input (or: wpctl status / wpctl set-default <id>).")


def main():
    ap = argparse.ArgumentParser(prog="dictate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--no-wait", action="store_true", help="start recording immediately")
    ap.add_argument("--hands-free", action="store_true", help="no keys: starts when you talk, stops when you pause")
    ap.add_argument("--loop", action="store_true", help="with --hands-free: keep listening, one line per thing said")
    a = ap.parse_args()
    if a.hands_free and a.loop:
        transcribe_audio(np.zeros(1600, np.float32))  # load model once
        announce = True
        while True:
            audio = listen(log=err if announce else (lambda *a: None))
            if audio is False:  # no mic at all
                err(NO_MIC); time.sleep(2); announce = True; continue
            if audio is None:  # short noise, ignore quietly
                announce = False; continue
            text = transcribe_audio(audio)
            if text:
                print(text, flush=True)
            announce = bool(text)
    if a.hands_free:
        audio = listen()
        if audio is False or audio is None:
            err(NO_MIC if audio is False else "(heard nothing)"); sys.exit(2)
        text = transcribe_audio(audio)
        if not text:
            sys.exit(1)
        print(text); return
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "rec.wav")
        if a.test:
            err("recording 3 s, say something..."); record(f, 3)
            peak, secs = level(f)
            err(f"peak level {peak}/32767 over {secs:.1f}s")
            err(NO_MIC if peak < 50 else ("too quiet, raise input volume" if peak < 1500 else "mic OK"))
            return
        if not a.no_wait:
            tty_input("press Enter to start talking")
        record(f)
        peak, secs = level(f)
        if peak < 50:
            err(NO_MIC); sys.exit(2)
        err(f"transcribing {secs:.1f}s ...")
        t0 = time.time(); text = transcribe(f)
        err(f"(done in {time.time() - t0:.1f}s)")
    if not text:
        err("(heard nothing I could make out)"); sys.exit(1)
    print(text)
    if a.copy:
        if shutil.which("wl-copy"):
            subprocess.run(["wl-copy"], input=text.encode()); err("copied to clipboard")
        else:
            err("(clipboard needs: sudo apt install wl-clipboard)")


if __name__ == "__main__":
    main()
