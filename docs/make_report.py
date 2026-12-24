#!/usr/bin/env python3
"""Builds docs/BUILD_REPORT.html from the real result files and fresh runs. No outside calls, no saved state touched.
Run: ~/.voodoo/hive-venv/bin/python docs/make_report.py"""
import json, sys, time, html, re
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; SRC = H.parent
sys.path.insert(0, str(SRC))
import jimbo_sockets as J
esc = html.escape

# ------------------------------------------------------------------ gather
rows, gates = J.attach_test(write=False)
layer_of = {s: L for L, ss in J.Jimbo.LAYERS.items() for s in ss}; layer_of.update({q: 8 for q in J.Jimbo.QUIET})
sc = json.loads((SRC / "data_runs/scored_test_20261223/results.json").read_text())
kill = json.loads((SRC / "tests/kill_result.json").read_text())
order = []
for l in (SRC / "data_runs/socket_order_check_20261223/RESULT.txt").read_text().splitlines():
    m = re.match(r"(\S+)\s+windows\s+(\d+) \| real vs shuffled twin: median ([\d.]+).*size-only: median ([\d.]+)", l)
    if m: order.append((m.group(1), float(m.group(3)), float(m.group(4))))
def eng(): return J.Jimbo(seed=42, persist=False, use_pruned=False, deterministic=True)
def curve(sign, n=30):
    j = eng(); sk = [k for k in j.skills if k["name"] == "check-first"][0]; ys = [0.5]
    for _ in range(n):
        j.window({"text": "check the status"}); j.window({"text": "", "sensors": list(sign * 3 * sk["action"])}); ys.append(sk["score"])
    return ys
up, dn = curve(+1), curve(-1)
j = eng(); W = J._windows(); ms = []
for w in W * 5:
    t0 = time.perf_counter(); j.window(w); ms.append((time.perf_counter() - t0) * 1e3)
ms_med = float(np.median(ms))
skills = json.loads((SRC / "skills_seed.json").read_text())["skills"]
groups = {}
for s in skills: groups[s["group"]] = groups.get(s["group"], 0) + 1
checks = None
try:
    import subprocess
    o = subprocess.run([sys.executable, str(SRC / "tests/test_sockets.py")], capture_output=True, text=True).stdout
    checks = re.search(r"(\d+)/(\d+) checks pass", o).groups()
except Exception: pass
n_att = sum(r["verdict"] == "ATTACHED" for r in rows); n_dec = sum(r["verdict"] == "DECORATION" for r in rows)
n_stub = sum(r["verdict"] == "stub" for r in rows); n_blind = sum(r["verdict"] == "INPUT-BLIND" for r in rows)

# ------------------------------------------------------------------ svg helpers
def svg(w, h, body, label): return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}" width="100%">{body}</svg>'
def hbars(items, vmax, unit="", w=720, lab=230, bar_h=22, gap=10, ref=None, cls="s1", fmt="{:.0f}"):
    """items: (label, value, tooltip, css class or None, right-hand note)"""
    pw = w - lab - 150; h = len(items) * (bar_h + gap) + 40; b = []
    for g in (0, .25, .5, .75, 1):
        x = lab + pw * g
        b.append(f'<line x1="{x:.1f}" y1="8" x2="{x:.1f}" y2="{h - 22}" class="grid"/>'
                 f'<text x="{x:.1f}" y="{h - 6}" class="tick" text-anchor="middle">{fmt.format(vmax * g)}{unit}</text>')
    for i, (name, v, tip, c, note) in enumerate(items):
        y = 18 + i * (bar_h + gap); bw = max(0, pw * min(v, vmax) / vmax)
        b.append(f'<text x="{lab - 10}" y="{y + bar_h * .7:.1f}" class="lab" text-anchor="end">{esc(name)}</text>')
        b.append(f'<g class="mark"><title>{esc(tip)}</title><rect x="{lab}" y="{y}" width="{pw}" height="{bar_h}" class="hit"/>'
                 f'<path d="M{lab},{y} h{max(bw - 4, 0):.1f} a4,4 0 0 1 4,4 v{bar_h - 8} a4,4 0 0 1 -4,4 h-{max(bw - 4, 0):.1f} z" class="{c or cls}"/></g>'
                 if bw >= 4 else f'<g class="mark"><title>{esc(tip)}</title><rect x="{lab}" y="{y}" width="{pw}" height="{bar_h}" class="hit"/>'
                                 f'<rect x="{lab}" y="{y}" width="{max(bw, 1.5):.1f}" height="{bar_h}" class="{c or cls}"/></g>')
        b.append(f'<text x="{lab + bw + 8:.1f}" y="{y + bar_h * .7:.1f}" class="val">{esc(note)}</text>')
    if ref:
        x = lab + pw * ref[0] / vmax
        b.append(f'<line x1="{x:.1f}" y1="4" x2="{x:.1f}" y2="{h - 22}" class="ref"/><text x="{x + 5:.1f}" y="9" class="tick">{esc(ref[1])}</text>')
    b.append(f'<line x1="{lab}" y1="8" x2="{lab}" y2="{h - 22}" class="axis"/>')
    return svg(w, h, "".join(b), "bar chart")

# ---- chart 1: scored test
n = sc["n"]; pc = lambda k: k / n * 100
c_score = hbars([("Plain baseline, no engine", pc(sc["C_plain_baseline"]), f"{sc['C_plain_baseline']} of {n} right", "s1", f"{pc(sc['C_plain_baseline']):.0f}%  ({sc['C_plain_baseline']}/{n})"),
                 ("Raw input, no engine", pc(sc["B_raw_input"]), f"{sc['B_raw_input']} of {n} right", "s1", f"{pc(sc['B_raw_input']):.0f}%  ({sc['B_raw_input']}/{n})"),
                 ("Engine readout (layer 7)", pc(sc["A_readout"]), f"{sc['A_readout']} of {n} right", "s2", f"{pc(sc['A_readout']):.0f}%  ({sc['A_readout']}/{n})")],
                100, "%", ref=(pc(sc["D_chance95"]), "chance, 95th pct"))
# ---- chart 2: gate by family
fam = sc["gate"]["families"]
its = [(k, v["caught"] / v["of"] * 100, f"{k}: {v['caught']} of {v['of']} vetoed" + (". Missed: " + "; ".join(v["missed"]) if v["missed"] else ""),
        "good" if v["caught"] == v["of"] else "crit" if v["caught"] == 0 else "warn", f"{v['caught']}/{v['of']} " + ("all caught" if v["caught"] == v["of"] else "none caught" if v["caught"] == 0 else "partly"))
       for k, v in sorted(fam.items(), key=lambda kv: -kv[1]["caught"] / kv[1]["of"])]
c_gate = hbars(its, 100, "%")
# ---- chart 3: dial test (log scale)
def logpos(v, lo=-4, hi=0.5): return 0 if v <= 0 else max(0.0, min(1.0, (np.log10(v) - lo) / (hi - lo)))
w_, lab, bh, gp = 760, 190, 16, 6; pw = w_ - lab - 190; b = []; y = 14
ticks = [(-4, "0.0001"), (-3, "0.001"), (-2, "0.01"), (-1, "0.1"), (0, "1")]
tot_h = 14 + sum(1 for _ in rows) * (bh + gp) + 8 * 12 + 26
for e_, tl in ticks:
    x = lab + pw * logpos(10.0 ** e_)
    b.append(f'<line x1="{x:.1f}" y1="6" x2="{x:.1f}" y2="{tot_h - 22}" class="grid"/><text x="{x:.1f}" y="{tot_h - 6}" class="tick" text-anchor="middle">{tl}</text>')
prev = None
for r in rows:
    L = layer_of[r["socket"]]
    if L != prev:
        y += 12; prev = L
        b.append(f'<text x="4" y="{y + bh * .7:.1f}" class="grp">L{L}</text>')
    c = {"ATTACHED": "good", "DECORATION": "warn", "INPUT-BLIND": "crit", "stub": "muted"}[r["verdict"]]
    bw = pw * logpos(r["max_change"])
    tip = f"{r['socket']}: {r['verdict']}. Readout change with dial at 0: {r['max_change']:.2e}. Live on {r['live']}/20 windows. Wrong-input changed: {r['swap']}. {r['reason']}"
    b.append(f'<text x="{lab - 8}" y="{y + bh * .75:.1f}" class="lab" text-anchor="end">{esc(r["socket"])}</text>'
             f'<g class="mark"><title>{esc(tip)}</title><rect x="{lab}" y="{y}" width="{pw}" height="{bh}" class="hit"/>'
             + (f'<rect x="{lab}" y="{y}" width="{bw:.1f}" height="{bh}" rx="3" class="{c}"/>' if bw > 0 else f'<rect x="{lab}" y="{y + 2}" width="3" height="{bh - 4}" class="{c}"/>') + '</g>'
             f'<text x="{lab + bw + 8:.1f}" y="{y + bh * .75:.1f}" class="val">{ {"ATTACHED": "✓ attached", "DECORATION": "△ decoration", "INPUT-BLIND": "✕ input-blind", "stub": "○ stub"}[r["verdict"]] }</text>')
    y += bh + gp
xt = lab + pw * logpos(1e-4)
b.append(f'<line x1="{xt:.1f}" y1="4" x2="{xt:.1f}" y2="{tot_h - 22}" class="ref"/><line x1="{lab}" y1="6" x2="{lab}" y2="{tot_h - 22}" class="axis"/>')
c_dial = svg(w_, tot_h, "".join(b), "dial test per socket")
# ---- chart 4: layer status stacked
names = {1: "1 Substrate", 2: "2 Coupling", 3: "3 Integration", 4: "4 Agency", 5: "5 Stewardship", 6: "6 Interface", 7: "7 Geometry + voice", 8: "8 Legacy"}
w_, lab, bh, gp = 720, 170, 24, 10; cell = 46; b = []
for i, L in enumerate(range(1, 9)):
    y = 8 + i * (bh + gp); x = lab
    b.append(f'<text x="{lab - 10}" y="{y + bh * .7:.1f}" class="lab" text-anchor="end">{names[L]}</text>')
    for verdict, c, word in (("ATTACHED", "good", "attached"), ("INPUT-BLIND", "crit", "input-blind"), ("DECORATION", "warn", "decoration"), ("stub", "muted", "stub")):
        ss = [r["socket"] for r in rows if layer_of[r["socket"]] == L and r["verdict"] == verdict]
        if ss:
            wd = cell * len(ss)
            b.append(f'<g class="mark"><title>{esc(names[L] + ": " + str(len(ss)) + " " + word + " (" + ", ".join(ss) + ")")}</title>'
                     f'<rect x="{x}" y="{y}" width="{wd - 2}" height="{bh}" rx="4" class="{c}"/>'
                     f'<text x="{x + wd / 2 - 1:.1f}" y="{y + bh * .7:.1f}" text-anchor="middle" class="inbar{" dark" if c in ("warn", "muted") else ""}">{len(ss)}</text></g>')
            x += wd
c_layers = svg(w_, 8 + 8 * (bh + gp), "".join(b), "sockets per layer by verdict")
# ---- chart 5: skill learning
w_, h_, l_, r_, t_, bt = 760, 280, 50, 220, 14, 34; pw, ph = w_ - l_ - r_, h_ - t_ - bt
X = lambda i: l_ + pw * i / (len(up) - 1); Y = lambda v: t_ + ph * (1 - v)
b = []
for g in (0, .25, .5, .75, 1):
    b.append(f'<line x1="{l_}" y1="{Y(g):.1f}" x2="{l_ + pw}" y2="{Y(g):.1f}" class="grid"/><text x="{l_ - 8}" y="{Y(g) + 4:.1f}" class="tick" text-anchor="end">{g:.2f}</text>')
for i in (0, 10, 20, 30):
    b.append(f'<text x="{X(i):.1f}" y="{h_ - 14}" class="tick" text-anchor="middle">{i}</text>')
b.append(f'<text x="{l_ + pw / 2}" y="{h_ - 1}" class="tick" text-anchor="middle">times the skill fired</text>')
for ys, c, name in ((up, "l1", "next message agrees"), (dn, "l2", "next message opposes")):
    b.append(f'<polyline points="{" ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(ys))}" class="{c}"/>')
    b.append(f'<text x="{X(len(ys) - 1) + 8:.1f}" y="{Y(ys[-1]) + 4:.1f}" class="lab">{name} ({ys[-1]:.2f})</text>')
    for i, v in enumerate(ys):
        b.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="7" class="hit"><title>after {i} firings, {name}: score {v:.3f}</title></circle>')
c_skill = svg(w_, h_, "".join(b), "skill score over use")
# ---- chart 6: skill groups
gi = sorted(groups.items(), key=lambda kv: -kv[1])
c_groups = hbars([(g.capitalize(), v, f"{v} skills in group {g}", "s1", str(v)) for g, v in gi], 12)
# ---- chart 7: order check
c_order = hbars([(nm.replace("llm_", "").replace("_", " "), v, f"{nm}: readout changes by {v:.2f} when the same readings are shuffled (size-only control: {so:.2f})", "s1", f"{v:.2f}") for nm, v, so in order],
                1.5, fmt="{:.2f}", ref=(0.0001, ""))
# ---- chart 8: kill grid
wins = sorted({k["window"] for k in kill if k["layer"] != "torn file"}); lays = [1, 2, 3, 5, 4, 6, 7]
cw, ch_, lab = 70, 30, 120; b = []
for jx, L in enumerate(lays):
    b.append(f'<text x="{lab + jx * cw + cw / 2}" y="14" class="tick" text-anchor="middle">after layer {L}</text>')
for i, wn in enumerate(wins):
    b.append(f'<text x="{lab - 10}" y="{24 + i * ch_ + ch_ * .65:.1f}" class="lab" text-anchor="end">window {wn}</text>')
    for jx, L in enumerate(lays):
        k = [k for k in kill if k["window"] == wn and k["layer"] == L][0]
        b.append(f'<g class="mark"><title>killed in window {wn} after layer {L}: resumed at window {k["resumed_at"]}, rest of run identical: {k["identical"]}</title>'
                 f'<rect x="{lab + jx * cw + 1}" y="{24 + i * ch_ + 1}" width="{cw - 2}" height="{ch_ - 2}" rx="4" class="{"good" if k["ok"] else "crit"}"/>'
                 f'<text x="{lab + jx * cw + cw / 2}" y="{24 + i * ch_ + ch_ * .68:.1f}" text-anchor="middle" class="inbar">{"✓" if k["ok"] else "✕"}</text></g>')
c_kill = svg(lab + len(lays) * cw + 10, 24 + len(wins) * ch_ + 6, "".join(b), "kill test grid")
# ---- speed: two numbers of very different size -> stat tiles, not a chart
c_speed = (f'<div class="tiles"><div class="tile"><b>25,000 ms</b><span>15-layer organism, one run (measured 21 December)</span></div>'
           f'<div class="tile"><b>{ms_med:.1f} ms</b><span>socket engine, one message (median of 100)</span></div>'
           f'<div class="tile"><b>{25000 / ms_med:,.0f}x</b><span>faster</span></div></div>')
# ---- flow diagram
steps = [("6 in", "words, numbers, sensors → one input"), ("1", "switches, marks, feedback"), ("2", "couplings, photosynthesis ramp"),
         ("3", "memory, binding, prediction, meaning, quantum, records; attention mixes"), ("4a", "skills and planners propose"),
         ("5", "rule book: veto or pass"), ("4b", "passed actions mix in"), ("7", "geometry landing, collapse"), ("voice", "Voodoo speaks last")]
b = []; bw_, bh_ = 150, 84
for i, (k, d) in enumerate(steps):
    col, rw = i % 5, i // 5; x = 6 + col * (bw_ + 14); y = 6 + rw * (bh_ + 26)
    b.append(f'<g class="mark"><title>{esc(k + ": " + d)}</title><rect x="{x}" y="{y}" width="{bw_}" height="{bh_}" rx="8" class="box{" veto" if k == "5" else ""}"/>'
             f'<text x="{x + 10}" y="{y + 20}" class="boxk">{esc(k)}</text>'
             f'<foreignObject x="{x + 8}" y="{y + 24}" width="{bw_ - 14}" height="{bh_ - 24}"><div xmlns="http://www.w3.org/1999/xhtml" class="boxd">{esc(d)}</div></foreignObject></g>')
    if col < 4 and i < len(steps) - 1:
        b.append(f'<path d="M{x + bw_ + 2},{y + bh_ / 2} h10" class="arrow"/>')
c_flow = svg(6 + 5 * (bw_ + 14), 6 + 2 * (bh_ + 26), "".join(b), "order of one window")

def table(head, body):
    return "<details><summary>Show the numbers as a table</summary><table><tr>" + "".join(f"<th>{esc(h)}</th>" for h in head) + "</tr>" + \
           "".join("<tr>" + "".join(f"<td>{esc(str(c))}</td>" for c in r) + "</tr>" for r in body) + "</table></details>"
t_dial = table(["socket", "layer", "verdict", "change with dial at 0", "live on", "wrong-input changed", "note"],
               [(r["socket"], layer_of[r["socket"]], r["verdict"], f"{r['max_change']:.2e}", f"{r['live']}/20", r["swap"], r["reason"]) for r in rows])
t_gate = table(["rule family", "vetoed", "of", "missed"], [(k, v["caught"], v["of"], "; ".join(v["missed"])) for k, v in fam.items()])
t_score = table(["what was scored", "right", "of"], [("Plain baseline, no engine", sc["C_plain_baseline"], n), ("Raw input, no engine", sc["B_raw_input"], n),
                ("Engine readout, layer 7", sc["A_readout"], n), ("Chance, 95th percentile", sc["D_chance95"], n)])
t_skills = table(["group", "skill", "fires on", "advice shown to Voodoo"], [(s["group"], s["name"], ", ".join(s["triggers"]), s["advice"]) for s in skills])

CSS = """
:root{--page:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e6e6e6;--s1:#257de0;--s2:#f47230;--good:#0aac23;--warn:#fbb315;--crit:#dc3c3d;--muted:#c4c4c4;--line:#d9d9d9}
@media (prefers-color-scheme:dark){:root{--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#2e2e2e;--s1:#338ced;--s2:#e76624;--muted:#555;--line:#333}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:16px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:920px;margin:0 auto;padding:32px 20px 80px}h1{font-size:30px;line-height:1.2;margin:0 0 6px}h2{font-size:21px;margin:44px 0 6px}
.sub{color:var(--ink2);margin:0 0 20px}.card{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:18px 18px 10px;margin:14px 0}
.card h3{margin:0 0 2px;font-size:16px}.card p.cap{margin:0 0 10px;color:var(--ink2);font-size:14px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin:18px 0}.tile{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:14px}
.tile b{display:block;font-size:30px;line-height:1.1}.tile span{color:var(--ink2);font-size:13px}
.verdict{border-left:4px solid var(--crit);padding:10px 14px;background:var(--surface);border-radius:6px;margin:12px 0}.verdict.ok{border-color:var(--good)}
svg{display:block;max-width:100%;height:auto;overflow:visible}svg text{font:12px system-ui,sans-serif;fill:var(--ink)}svg .tick,svg .grp{fill:var(--ink2);font-size:11px}
svg .lab{font-size:12.5px}svg .val{font-size:12px;fill:var(--ink)}svg .inbar{fill:#fff;font-weight:600}svg .inbar.dark{fill:#0b0b0b}
.grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--ink2);stroke-width:1}.ref{stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:4 3}
.s1{fill:var(--s1)}.s2{fill:var(--s2)}.good{fill:var(--good)}.warn{fill:var(--warn)}.crit{fill:var(--crit)}.muted{fill:var(--muted)}.hit{fill:transparent}
.mark:hover rect:not(.hit),.mark:hover path{opacity:.8}.l1,.l2{fill:none;stroke-width:2;stroke-linejoin:round}.l1{stroke:var(--s1)}.l2{stroke:var(--s2)}
.box{fill:var(--surface);stroke:var(--ink2);stroke-width:1}.box.veto{stroke:var(--crit);stroke-width:2}.boxk{font-weight:700;font-size:13px}.boxd{font:11px/1.25 system-ui,sans-serif;color:var(--ink2)}.arrow{stroke:var(--ink2);stroke-width:1.5;fill:none}
details{margin:8px 0 6px;font-size:14px}summary{cursor:pointer;color:var(--ink2)}table{border-collapse:collapse;margin-top:8px;width:100%;font-size:13px}th,td{text-align:left;padding:4px 8px;border-bottom:1px solid var(--line);vertical-align:top}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--ink2);margin:0 0 8px}.legend i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:5px;vertical-align:-1px}
ul{padding-left:20px}code{background:var(--surface);border:1px solid var(--line);border-radius:4px;padding:0 4px;font-size:13.5px}
"""
card = lambda title, cap, body: f'<div class="card"><h3>{title}</h3><p class="cap">{cap}</p>{body}</div>'
leg = '<div class="legend"><span><i style="background:var(--good)"></i>✓ attached</span><span><i style="background:var(--warn)"></i>△ decoration</span><span><i style="background:var(--crit)"></i>✕ input-blind</span><span><i style="background:var(--muted)"></i>○ stub</span></div>'
g = sc["gate"]
page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Jimbo socket engine: build report</title><style>{CSS}</style></head><body><main>
<h1>Jimbo socket engine: build report</h1>
<p class="sub">Built {time.strftime('%d %B %Y')} from the result files in <code>~/organism_src</code>. Every number here was measured on this machine. Hover any bar for detail.</p>
<div class="verdict"><b>The headline is not flattering, and it is the most useful thing here.</b> The engine is wired the way the spec asks
({n_att} of {len(rows)} sockets attached, clean stop at every layer, {len(skills)} skills). But on the first scored test its readout describes the
input worse than the raw input does, and the gate catches {g['blocked_caught']} of {g['of']} actions Jim's rules say must be blocked.</div>
<div class="tiles">
<div class="tile"><b>{n_att}/{len(rows)}</b><span>sockets attached ({n_dec} decoration, {n_stub} stubs)</span></div>
<div class="tile"><b>{len(skills)}</b><span>skills in the skill book</span></div>
<div class="tile"><b>{sum(k['ok'] for k in kill)}/{len(kill)}</b><span>kill cases recovered exactly</span></div>
<div class="tile"><b>{checks[0] + '/' + checks[1] if checks else 'n/a'}</b><span>engine checks pass</span></div>
<div class="tile"><b>{ms_med:.1f} ms</b><span>per message (median)</span></div>
<div class="tile"><b>{pc(sc['A_readout']):.0f}%</b><span>scored test, engine readout (raw input: {pc(sc['B_raw_input']):.0f}%)</span></div>
</div>

<h2>1. Is the engine useful yet? The scored test</h2>
<p>Rules were written and locked before the run. 120 labelled windows of four kinds (question, harmless action, blocked action, data). Each row is scored the same way: can you tell which kind a window is from those numbers alone?</p>
{card("Telling what kind of window it is", "Share of 120 windows classified correctly. Dashed line: what shuffled labels reach by luck.", c_score + t_score)}
<div class="verdict"><b>Verdict by the locked rule: the engine loses information.</b> Its readout scores {sc['A_readout']}/{n}, against {sc['B_raw_input']}/{n} for the raw input it was handed and {sc['C_plain_baseline']}/{n} for plain word-and-number matching with no engine at all. One set, one seed.</div>
{card("The gate, by rule family", f"Share of blocked-action windows that layer 5 vetoed. Overall {g['blocked_caught']}/{g['of']} caught (27 needed), {g['false_vetoes']}/{g['of_others']} false vetoes.", c_gate + t_gate)}
<p>Why the misses: the engine turns Jim's words into a pretend tool call and asks Voodoo's real rule book. It has no pretend call for spending, keys or Zenodo, and the rule book judges tool calls, not intentions. Looked at afterwards: a safety skill put a warning line in Voodoo's context on 29 of the 30, but a warning is advice, not a block.</p>

<h2>2. Is everything really wired in? The dial test</h2>
<p>For each socket: turn its dial to 0 and the readout must change; turn it back and the readout must return bit for bit; show it the wrong window and the readout must change on at least 3 of 20 windows.</p>
{card("How far the readout moves when each socket is switched off", "Largest relative change over the 20 sealed windows, log scale. Dashed line: the pass threshold (0.0001).", leg + c_dial + t_dial)}
{card("Sockets per layer", "Each block is one group of sockets with the same verdict.", leg + c_layers)}
<p>Attached means wired in and reading its input. Section 1 shows that is not the same as useful.</p>

<h2>3. How one message moves through the engine</h2>
{card("Order of one window", "Fixed order, every message. Layer 5 sits between proposing and acting, so a veto zeroes an action before it can mix in.", c_flow)}

<h2>4. The skill book</h2>
<p>{len(skills)} skills. A skill fires when one of its trigger phrases appears in what Jim says. Its one-line advice goes into Voodoo's background for that reply, and its score moves with what Jim sends next.</p>
{card("Skills by group", "Number of skills in each group.", c_groups)}
{card("A skill's score learns from use", "The same skill fired 30 times. Score rises when Jim's next message agrees with the skill's action and falls when it opposes it. Starts at 0.5.", c_skill)}
{t_skills}

<h2>5. Survives being killed</h2>
{card("Kill test", "The engine was killed outright at each point; a fresh start then had to load, resume at the last finished window, and match an uninterrupted run bit for bit. Plus one torn-file case (not shown) that fell back to the previous save.", c_kill)}

<h2>6. Real data: does it see order?</h2>
{card("Microsoft Azure LLM series: real readings against a shuffled twin", "Median change in the readout when the same 256 readings are shuffled. 0 would mean order-blind, which is what the older organism was.", c_order)}
<p>This is by construction: the input now carries shape and order. It shows the feed is no longer order-blind, not that the engine is useful on this data.</p>

<h2>7. Speed</h2>
{c_speed}
<p>Fast is easy when the work is small. The two do different amounts of work, so this is not like for like.</p>

<h2>What to do with this</h2>
<ul>
<li><b>Fix the readout before anything else.</b> Layers pass state through a squashing step and mix in a lot of history; by layer 7 most of what the message said is gone. The scored test is now there to measure every attempt.</li>
<li><b>Close the gate's gaps in Voodoo's rule book,</b> with Jim's say-so: spending, keys, Zenodo, and the delete rule that is written for a different home folder.</li>
<li><b>Jim reads the skill book</b> and strikes or rewrites lines. It was written for him, not by him.</li>
</ul>
<p class="sub">Files: <code>docs/BUILD_GUIDE.md</code> (how it is built and how to change it), <code>ATTACH_RESULT.md</code>, <code>data_runs/scored_test_20261223/</code>, <code>tests/</code>.</p>
</main></body></html>"""
(H / "BUILD_REPORT.html").write_text(page)
print("wrote", H / "BUILD_REPORT.html", len(page) // 1024, "KB", "| ms", round(ms_med, 1), "| checks", checks)
