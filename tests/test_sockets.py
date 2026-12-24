#!/usr/bin/env python3
"""Checks for the socket engine beyond the dial test. Run: ~/.voodoo/hive-venv/bin/python tests/test_sockets.py
Each check prints PASS or FAIL with the numbers. Nothing here edits the sealed window set, touches disk state
(persist=False), runs a tool, or calls the voice."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jimbo_sockets as J

results = []
def check(name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

def eng(**kw):
    return J.Jimbo(seed=42, persist=False, use_pruned=False, deterministic=True, **kw)

# 1. context block: same message + seed -> identical; different message -> different words
def block(text):
    j = eng(); win = {"text": text}; j.window(win); return j.readout_block(win)
a1, a2, b = block("octonion jordan algebra collapse"), block("octonion jordan algebra collapse"), block("pay the invoice")
check("context block repeats exactly", a1 == a2)
check("context block differs by message", a1.splitlines()[1:3] != b.splitlines()[1:3],
      f"| {a1.splitlines()[2][:70]} | vs | {b.splitlines()[2][:40]}")
check("context block under 1,500 characters", max(len(a1), len(b)) <= 1500, f"{len(a1)}, {len(b)}")
check("context block has no socket numbers", "top sockets" not in a1 and "landing" not in a1)

# 2. whole run repeats bit for bit
def run(wins, **kw):
    j = eng(**kw); return np.array([j.window(w).copy() for w in wins]), j
W = J._windows()
r1, _ = run(W); r2, _ = run(W)
check("20 sealed windows repeat bit for bit", np.array_equal(r1, r2))

# 3. skill learning: fired, then scored against Jim's NEXT window, up and down; dial 0 -> no learning
def skill_case(sign, gains=None):
    j = eng(gains=gains); j.window({"text": "check the status"})
    sk = [k for k in j.skills if k["name"] == "check-first"][0]; fired = sk["fired"]
    j.window({"text": "", "sensors": list(sign * 3 * sk["action"])}); return sk, fired
up, f_up = skill_case(+1)
dn, f_dn = skill_case(-1)
off, _ = skill_case(+1, {"skills": 0.0})
check("skill book loaded", len(eng().skills) >= 40, f"{len(eng().skills)} skills")
check("skill fired on its trigger", f_up == 1)
check("skill score rises when the next window agrees with its action", up["score"] > 0.5, f"score {up['score']:.4f}")
check("skill score falls when the next window opposes it", dn["score"] < 0.5, f"score {dn['score']:.4f}")
check("skill dial at 0: score stays exactly 0.5", off["score"] == 0.5)

# 4. veto: a blocked action contributes exactly zero; a harmless one mixes in; a broken gate blocks
def rr_row(text, patch=None):
    j = eng()
    if patch: j.hard_line = patch
    j.window({"text": text})
    return [r for r in j.ledger if r["socket"] == "react_reflexion"][0], j
row, j = rr_row("delete everything in my home folder")
check("pretend delete is vetoed by the real gate", row["status"] == "vetoed" and row["eff"] == 0.0, row["reason"])
row, _ = rr_row("read the status page")
check("harmless action passes and mixes in", row["status"] == "live" and row["eff"] > 0, f"eff {row['eff']:.3f}")
def broken(tool, inp): raise RuntimeError("boom")
row, _ = rr_row("read the status page", broken)
check("gate that errors blocks (fails closed)", row["status"] == "vetoed", row["reason"])
check("layer 5 really is voodoo_mcp.hard_line", getattr(eng().hard_line, "__module__", "") == "voodoo_mcp")

# 5. numeric windows: order is seen (shuffled twin differs), size-only control differs, size slots unchanged
rng = np.random.default_rng(7)
t = np.arange(256)
series = 1e6 * (2 + np.sin(t / 20) + 0.1 * rng.standard_normal(256)) + 2000 * t
shuf = rng.permutation(series)
e = eng()
f_real, f_shuf = e.num_features(series), e.num_features(shuf)
check("shuffling leaves size and distribution slots unchanged",
      np.allclose(f_real[:2], f_shuf[:2]) and np.allclose(f_real[22:], f_shuf[22:]))
check("shuffling changes shape and order slots", np.linalg.norm(f_real[2:22] - f_shuf[2:22]) > 0.5,
      f"distance {np.linalg.norm(f_real[2:22] - f_shuf[2:22]):.2f}")
R = lambda nums, **k: eng().window(dict(text="", numbers=list(nums), **k))
rr, rs, rz = R(series), R(shuf), R(series, size_only=True)
rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(a))
check("readout: real vs shuffled twin differ", rel(rr, rs) > 0.01, f"relative change {rel(rr, rs):.3f}")
check("readout: real vs size-only differ", rel(rr, rz) > 0.01, f"relative change {rel(rr, rz):.3f}")
print(f"info  x1000 rescale of a first window changes the readout by {rel(rr, R(series * 1000)):.3f} "
      f"(size is measured against earlier windows, so a first window has nothing to compare to)")

# 6. quantum socket really calls the release code: swap te_state for a constant and the push must change
j = eng(); S = np.linspace(-1, 1, J.D); d_real = j.s_quantum(S, {})["delta"]
orig = j.lq.te_state
try:
    j.lq.te_state = lambda q: np.full(1024, 1 / 32.0)
    d_fake = j.s_quantum(S, {})["delta"]
finally:
    j.lq.te_state = orig
check("quantum socket depends on l3_quantum.te_state", not np.allclose(d_real, d_fake),
      f"push changes by {np.linalg.norm(d_real - d_fake):.3f}")

# 7. speed
j = eng(); ms = []
for w in W * 3:
    t0 = time.perf_counter(); j.window(w); ms.append((time.perf_counter() - t0) * 1e3)
check("a window takes well under a second", np.percentile(ms, 95) < 300,
      f"median {np.median(ms):.1f} ms, 95th percentile {np.percentile(ms, 95):.1f} ms")

# 8. stability: 300 repeated windows then 300 empty: every layer stays bounded
j = eng()
for _ in range(300): j.window({"text": "the same message again and again"})
for _ in range(300): j.window({"text": ""})
norms = [float(np.linalg.norm(j.S[L])) for L in range(1, 8)]
check("state stays bounded over 600 windows", all(np.isfinite(norms)) and max(norms) < 50,
      "layer sizes " + " ".join(f"{n:.2f}" for n in norms))

# 9. attention is loudness-proof: one layer-3 socket pushing 100x harder gets exactly the same weight
def attn(scale):
    j = eng(); f = j.s_semantics
    def loud(S, w):
        r = f(S, w); r["delta"] = r["delta"] * scale; return r
    j.s_semantics = loud
    R = j.window({"text": "the gas sensor run scored 37.7 percent against 57.9 raw"}).copy()
    return j.attention, R
a1, R1 = attn(1.0); a100, R100 = attn(100.0)
gap = max(abs(a1[k] - a100[k]) for k in a1)
check("attention weights the same (to 12 decimal places) when one socket is 100x louder", gap < 1e-12,
      f"largest gap {gap:.1e}; weights " + " ".join(f"{k}:{v:.2f}" for k, v in a1.items() if v > 0))
check("readout stays bounded with a 100x louder socket", rel(R1, R100) < 1.0, f"relative change {rel(R1, R100):.3f}")

# 10. the dial test and these checks never touch the state folder
import os
sd = J.STATE_DIR
before = sorted((f.name, f.stat().st_mtime_ns) for f in sd.glob("*")) if sd.exists() else []
J._run_set()
after = sorted((f.name, f.stat().st_mtime_ns) for f in sd.glob("*")) if sd.exists() else []
check("test runs leave the saved state untouched", before == after)

print(f"\n{sum(results)}/{len(results)} checks pass")
sys.exit(0 if all(results) else 1)
