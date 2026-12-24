#!/home/jimmy/.venvs/voodoo/bin/python
"""voodoo — command line for the 15-layer organism.

  organism [run] [message] [--seed N] [--ticks N] [--show-ticks] [--prompt]
        all 15 layers in one simultaneous calculation (organism14.py); Voodoo's
        voice (the octonion collapse of claude_collapse.py) is computed inside
        it, every tick.
        --prompt prints the collapse-conditioned system prompt for Claude.
  organism            (no arguments, in a terminal) = voodoo chat
  organism chat [--speak] [--seed N] [--ticks N]
        talk with her. Every line you type re-runs the WHOLE organism as one
        calculation with the whole conversation as its environment. Without
        --speak she reports her state in plain words (no outside calls).
        With --speak her words come from Claude (your `claude` login, via
        `claude -p`), conditioned on the collapse prompt; that sends the
        conversation to Anthropic. In chat: /v details, /prompt, /speak, quit.
  organism check [--quick]
        verify the whole fused organism works (anything new = re-fuse + re-check)
  organism edge [--seeds N]
        fused vs the same layers stacked as a pipeline, paired per seed
  organism collect dwave [PATH ...] [--out DIR]
        find D-Wave code under PATHs and copy it into one folder, tokens blanked

Honest status: classical simulation; seeded inputs, not measured biology.
The voice is perception only: it reads the message and the body and picks a
reasoning mode. Nothing here talks to Claude unless you pass --speak.
"""
import argparse, hashlib, os, re, shutil, sys, time, types
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.modules.setdefault("anthropic", types.ModuleType("anthropic"))  # never call an API

DIR = {1: "positive", -1: "negative", 0: "none"}


# ───────────────────────────── run ─────────────────────────────
def cmd_run(args):
    import organism14 as O
    import claude_collapse as CC
    msg = " ".join(args.message) or "hello"
    r = O.build_organism(seed=args.seed, ticks=args.ticks, message=msg)
    h, S, c, oq, a = r["history"], r["S"], r["collapses"], r["oqce"], r["agency"]
    x = h[-1]
    print(f"The organism: all 15 layers in ONE simultaneous calculation, {len(h)} ticks (seed {args.seed}).")
    print(f"Stop: {S['stop_reason'] or 'tick budget'} ({'clean' if S['clean_stop'] else 'not clean'}) | last change "
          f"{x['delta']:.3f} | closure (every layer feeds and is fed): {'yes' if r['closure'] else 'NO'}")
    if args.show_ticks:
        for y in h:
            print(f"  t{y['tick']:02d} d={y['delta']:.3f} {y['level']:<8} {y['regime']:<13} {y['phase']:<5} "
                  f"act={y['action']:<9} gear={y['gear']} ws={y['winner']:<9} T={y['T']:.2f} "
                  f"eff={y['eff']:.3f} ppm={y['ppm']:.1f} trust={y['trust']:.2f} flo={y['flourish']:.2f} "
                  f"{'ok' if y['values_ok'] else 'HOLD:' + str(y['failed_tier'])}")
    print(f"L1  perception: light x{S['photo_gain']:.2f} (FMO), shock '{S['level']}', switches open "
          f"{np.mean(S['switches'] > 0.5):.2f}, marks {np.mean(S['marks'] > 0.5):.2f}, 42 TEs active "
          f"{np.mean(np.abs(S['te_q']) > 0.1):.2f}")
    print(f"L2  vesicle/neural: TEQA {DIR[S['teqa_dir']]} consensus {S['consensus']:.3f}, bridge bias {S['bias']:+.3f}")
    print(f"L3  integration: workspace winner {x['winner']} (attention {S['att'].max():.2f}, T {S['T']:.2f}), "
          f"QUBO gate kept {int(S['qbits'].sum())}/16, JEPA err {S['jepa_err']:.4f}, Titans surprise "
          f"{S['surprise']:.3f}, Dreamer stress {S['pred_stress']:.3f}")
    print(f"    knowledge recalled: {', '.join(S['recalled'])} | languages: {r['script']}")
    print(f"    quantum: FMO transfer {S['lindblad_eff']:.3f}, binding {S['ebits']:.3f} ebits, ZX {S['zx_spiders'][0]}->"
          f"{S['zx_spiders'][1]} spiders exact, rho purity {S['purity']:.3f}, recognition {S['recog']:.3f}, "
          f"skin ERI {S['eri']:.3f} {S['regime']}")
    print(f"L4  agency: at goal {a['at_goal_frac']:.0%}, gear {S['gear']}, acted {a['acted']}x, boundary moves "
          f"{a['boundary_moves']}, corrections {a['corrections']}, ReAct steps {len(r['trace'])}")
    print(f"L5  social: person's goal belief {int(np.argmax(S['b_h']))} (p {S['b_h'].max():.2f}), trust "
          f"{S['trust']:.2f}, adopted {'yes' if S['goal_social'] is not None else 'no - still asking'}")
    print(f"L6  evolution: couplings leak {S['theta'][0]:.2f} steer {S['theta'][1]:.2f} ws {S['theta'][2]:.2f} "
          f"novelty {S['theta'][3]:.2f} (sigma {S['sigma']:.3f}), repairs {S['repairs']}, memories {len(S['episodic'])}")
    print(f"L7  interface: {len(S['msgs'])} wire formats built and valid ({', '.join(S['msgs'])}), nothing sent")
    print(f"L8  ecosystem: types {np.round(S['x_eco'], 2).tolist()}, niche {S['niche']:.2f}, symbiogenesis "
          f"{'yes' if S['merged'] else 'no'}, removal {S['removal_rate']:.2f} GtC/yr")
    print(f"L9  purpose/geometry: J3(O) norm {c['norm']:.3f}, stress {S['stress']:.3f}, OQCE " + " ".join(
          f"{p['dimH']}->{p['dim_with_S']}D" for p in oq["pairs"].values())
          + f", E8 residual {S['e8_res']:.3f}, golden {S['golden']:.3f}, Borcherds {S['borch']:.3f}, values "
          + ("pass" if S["values_ok"] else f"HOLD at {S['failed_tier']}"))
    print(f"    Sidonian annihilation: sedenion (a,b) nearly annihilates {S['annih_dim']} directions "
          f"(min/max gain {S['annih_kappa']:.3f}), removed {S['annih_share']:.1%} of the workspace")
    print(f"L10 stewardship: {S['ppm']:.1f} ppm (ceiling 350), 7 generations {S['gen7'][0]:.0f} vs "
          f"{S['gen7'][1]:.0f} ppm without, floor {'ok' if S['floor_ok'] else 'BROKEN'}, shares "
          f"{np.round(S['shares'], 2).tolist()}")
    print(f"L11 legacy: chain {S['chain_len']} links ...{S['chain'][-12:]}, vault fixity "
          f"{'ok' if S['vault_fixity'] else 'REPAIRED'}, briefing for successor written")
    print(f"L12 renewal: phase {S['phase']}, autophagy rounds {S['pruned']}")
    print(f"L13 transcendence: awe {S['awe']:.3f}, care for others {S['w_other']:.2f}, flourishing "
          f"{S['flourish']:.2f}, novelty {S['novelty']:.3f}, hope {S['hope']:+.4f}")
    print(f"L14 clean stop: {S['stop_reason'] or 'not yet'} ({'clean' if S['clean_stop'] else 'not clean'})")
    for k_, v_ in S["beyond"].items():
        print(f"    {'yes' if v_ else 'NO '}  {k_}")
    bad = [k for k, v in r["gates"].items() if not v]
    print(f"Gates every tick ({len(r['gates'])}): " + ("all pass" if not bad else "FAIL: " + ", ".join(bad)))
    print("Toy sizes; seeded inputs.")
    v = r["voice"]; res, mode = v["result"], v["mode"]
    print(CC.format_dashboard(res, mode, verbose=False))
    print(S["voice_line"])
    if args.prompt:
        print("\n--- system prompt for Claude (not sent anywhere) ---")
        print(CC.build_collapse_prompt(res))


# ───────────────────────────── chat ────────────────────────────
def _plain_words(r):
    """Her state in plain words. A template, not language generation."""
    res, mode, h = r["voice"]["result"], r["voice"]["mode"], r["history"][-1]
    feel = ("calm" if res["normalized_chaos"] < 2 else "stirred" if res["normalized_chaos"] < 5
            else "turbulent" if res["normalized_chaos"] < 8 else "overloaded")
    return (f"I read that as {mode['name']}: {mode['description']} I feel {feel} "
            f"(chaos {res['normalized_chaos']:.1f}/10, intent {res['intent_magnitude']:.2f}); "
            f"body is {r['level']}, skin says {h['regime']}, I {h['action']}.")


def _claude_words(r, messages):
    """Her words from Claude via the user's own `claude` login (headless)."""
    import subprocess
    import claude_collapse as CC
    exe = shutil.which("claude")
    if not exe:
        return None, "`claude` command not found"
    h = r["history"][-1]
    system = (CC.build_collapse_prompt(r["voice"]["result"])
              + "\n\nYou speak as Voodoo, the voice of Jim's artificial organism. Body state this turn: "
              f"genomic shock '{r['level']}', skin regime {h['regime']}, action {h['action']}. "
              "Answer the last message in a few sentences. Do not invent measurements; "
              "the numbers above are the only ones you have. Plain text, no tools.")
    convo = "\n\n".join(f"{'Jim' if m['role'] == 'user' else 'Voodoo'}: {m['content']}" for m in messages)
    try:
        out = subprocess.run([exe, "-p", "--system-prompt", system, "--tools", "", "--strict-mcp-config",
                              "--disable-slash-commands", "--no-session-persistence"],
                             input=convo, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return None, "claude took longer than 3 minutes"
    if out.returncode != 0 or not out.stdout.strip():
        return None, (out.stderr.strip() or out.stdout.strip() or "no reply")[:300]
    return out.stdout.strip(), None


def cmd_chat(args):
    import organism14 as O
    import claude_collapse as CC
    speak, verbose, messages, last = args.speak, False, [], None
    print("Voodoo — one whole calculation per line you type (a few seconds each).")
    print(f"Words: {'Claude, conditioned on her collapse (sent to Anthropic)' if speak else 'plain state report, no outside calls'}."
          " Commands: /v  /prompt  /speak  quit")
    while True:
        try:
            line = input("\nJim: ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not line:
            continue
        if line.lower() in ("quit", "exit", "bye", "/q"):
            break
        if line == "/v":
            verbose = not verbose; print(f"  details {'on' if verbose else 'off'}"); continue
        if line == "/speak":
            speak = not speak
            print("  words: " + ("Claude (conversation is sent to Anthropic)" if speak else "plain state report")); continue
        if line == "/prompt":
            print(CC.build_collapse_prompt(last["voice"]["result"]) if last else "  nothing yet — say something first"); continue
        messages.append({"role": "user", "content": line})
        r = last = O.build_organism(seed=args.seed, ticks=args.ticks, message=list(messages))
        res, mode, h = r["voice"]["result"], r["voice"]["mode"], r["history"]
        print(CC.format_dashboard(res, mode, verbose=verbose))
        bad = [k for k, ok in r["gates"].items() if not ok]
        print(f"  body: {r['level']} | {h[-1]['regime']} | settled {h[-1]['delta']:.3f} | gates "
              + ("all pass" if not bad else "FAIL: " + ", ".join(bad)))
        reply, err = (_claude_words(r, messages) if speak else (None, None))
        if err:
            print(f"  (Claude did not answer: {err} — plain words instead)")
        reply = reply or _plain_words(r)
        print(f"\nVoodoo: {reply}")
        messages.append({"role": "assistant", "content": reply})
    return 0


# ──────────────────────────── check ────────────────────────────
class Report:
    def __init__(self):
        self.rows = []

    def add(self, name, status, detail):
        self.rows.append((name, status, detail))
        print(f"  [{status:4s}] {name}: {detail}", flush=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cmd_check(args):
    t0 = time.time()
    R = Report()
    print("voodoo check — does what we have work?\n")

    # 1. sources intact
    print("Sources")
    teqa = HERE / "teqa_wiring/teqa_v3_2.py"
    ok = teqa.exists() and sha(teqa) == "4907aa402517b1659bfae339e1493e5e6d032116336ad93f31990b8a1ece8218"
    R.add("TEQA v3.2 file hash (= notebook cell 44)", "PASS" if ok else "FAIL", "4907aa40…" if ok else "changed or missing")
    sums = HERE / "teqa_wiring/SHA256SUMS"
    bad = [ln.split()[1] for ln in sums.read_text().splitlines()
           if ln.strip() and sha(HERE / "teqa_wiring" / ln.split()[1]) != ln.split()[0]]
    R.add("Restricted bundle SHA256SUMS", "PASS" if not bad else "FAIL", "all 5 files match" if not bad else f"mismatch: {bad}")
    import genome_lab as GL
    ok = hashlib.sha256(GL.PLAN_TEXT.encode()).hexdigest() == GL.PLAN_HASH
    R.add("Genome Lab plan hash", "PASS" if ok else "FAIL", "811b404f… matches" if ok else "plan text changed")

    # 2. math engines
    print("Math")
    import contextlib, io, j3o
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            j3o.self_test()
        R.add("J3(O) self-test (8 collapse maps)", "PASS", "diagonal exact, Peirce real, all maps sane")
    except AssertionError as e:
        R.add("J3(O) self-test (8 collapse maps)", "FAIL", str(e))
    M = j3o.oct_mul; rng = np.random.default_rng(11); worst = 0.0
    for _ in range(500):
        A, B, K = rng.standard_normal((3, 8))
        AB, BA = M(A, B), M(B, A); S = M(M(K, A), B) - M(K, AB)
        Q = np.linalg.qr(np.array([np.eye(8)[0], A, B, AB]).T)[0]
        Kp = K - Q @ (Q.T @ K)
        worst = max(worst, np.linalg.norm(Q.T @ S) / np.linalg.norm(S),
                    abs(np.linalg.norm(S) - np.linalg.norm(Kp) * np.linalg.norm(AB - BA)) / np.linalg.norm(S))
    R.add("Theorem 7' (assoc ⊥ H, exact norm), 500 trials", "PASS" if worst < 1e-9 else "FAIL", f"max error {worst:.1e}")

    # 3. quantum circuits
    print("Quantum circuits")
    import fused
    rng = np.random.default_rng(3); diffs = []
    for _ in range(3):
        te = np.tanh(rng.standard_normal(42))
        diffs.append(float(np.max(np.abs(fused.genome_lab_exact(te) - fused.genome_lab_shots(te, 20000)))))
    R.add("Genome Lab exact <Z> vs 20,000-shot Aer", "PASS" if max(diffs) < 0.04 else "FAIL",
          f"max |diff| {max(diffs):.4f} (shot noise ~0.02)")
    sys.path.insert(0, str(HERE / "teqa_wiring"))
    import teqa_v3_2 as T
    T.set_order(T.V32_ORDER)
    expected = {1: (-1, 0.5714, 0.357265, 0.54359), 2: (-1, 1.0, 0.279487, 0.651282), 3: (-1, 1.0, 0.230769, 0.696581)}
    fails = []
    for t, (d, con, vp, vn) in expected.items():
        r = np.random.default_rng(t)
        st, dr = r.uniform(0, 1, 33), r.choice([-1, 1], 33)
        q = T.circuit_readout([{"te": T.V32_ORDER[i], "strength": float(st[i]), "direction": int(dr[i])} for i in range(33)])
        n0 = q["per_neuron"][0]
        if not (q["direction"] == d and abs(q["consensus"] - con) < 1e-3
                and abs(n0["vote_pos"] - vp) < 1e-3 and abs(n0["vote_neg"] - vn) < 1e-3):
            fails.append(f"t={t}: dir {q['direction']} cons {q['consensus']:.4f} pos {n0['vote_pos']:.6f} neg {n0['vote_neg']:.6f}")
    import qiskit, qiskit_aer
    R.add(f"TEQA reproduces notebook cell 45 exactness (qiskit {qiskit.__version__}, aer {qiskit_aer.__version__})",
          "PASS" if not fails else "FAIL", "3/3 trials match the original engine" if not fails else "; ".join(fails))

    # 4. the new layer math, each piece against known answers
    print("Layer math (known answers)")
    import l3_quantum as LQ, l3_mind as LM, geometry_l9 as GEO, upper as U
    e = {g: LQ.lindblad_fmo(g)["efficiency"] for g in (0, 100, 5000)}
    lb = LQ.lindblad_fmo(100)
    ok = e[100] > e[0] and e[100] > e[5000] and abs(lb["trace"] - 1) < 1e-9 and lb["min_eig"] > -1e-9
    R.add("L3 Lindblad FMO: noise-assisted transport, physical rho", "PASS" if ok else "FAIL",
          f"efficiency {e[0]:.3f} coherent < {e[100]:.3f} at 100 cm-1 > {e[5000]:.3f} at 5000; trace 1, rho >= 0")
    rng = np.random.default_rng(5); psi = LQ.te_state(np.tanh(rng.standard_normal(42)))
    m1, m2 = LQ.mps(psi, 1), LQ.mps(psi, 2)
    R.add("L3 MPS: exact at bond 2, truncation visible at bond 1", "PASS" if m2["fidelity"] > 1 - 1e-12 and m1["fidelity"] < 1 else "FAIL",
          f"fidelity chi1 {m1['fidelity']:.3f}, chi2 {m2['fidelity']:.12f}")
    zs = [LQ.zx_check(np.tanh(rng.standard_normal(42))) for _ in range(20)]
    R.add("L3 ZX rewrite equals the circuit (20 random circuits)", "PASS" if all(z["ok"] for z in zs) else "FAIL",
          f"max error {max(z['err'] for z in zs):.1e}, spiders {zs[0]['spiders_before']} -> {zs[0]['spiders_after']}")
    c = LQ.ham_encode([1, 0, 1, 1]); okh = True
    for i in range(7):
        b = c.copy(); b[i] ^= 1; okh &= list(LQ.ham_correct(b)[2]) == [1, 0, 1, 1]
    R.add("L3 Hamming [7,4] syndromes correct every single flip", "PASS" if okh else "FAIL", "7/7")
    P = LM.init_params(np.random.default_rng(1), {m: 4 for m in LM.MODS}); st = LM.init_state()
    A = np.random.default_rng(2).standard_normal((LM.D, LM.D)) * 0.3
    x = np.random.default_rng(3).standard_normal(LM.D); errs = []
    for i in range(60):
        y = A @ x; st["ws_prev"], st["ws"] = x, y
        pred = st["Pj"] @ x; errs.append(float(np.sum((pred - y) ** 2)))
        st["Pj"] = st["Pj"] - 0.5 * np.outer(pred - y, x) / (x @ x + 1.0)
        x = np.random.default_rng(10 + i).standard_normal(LM.D)
    R.add("L3 JEPA predictor learns a latent map", "PASS" if np.mean(errs[-10:]) < 0.1 * np.mean(errs[:10]) else "FAIL",
          f"error {np.mean(errs[:10]):.2f} -> {np.mean(errs[-10:]):.4f}")
    k = np.eye(LM.D)[0]; v = np.random.default_rng(4).standard_normal(LM.D); M = np.zeros((LM.D, LM.D)); Sm = np.zeros_like(M); se = []
    for _ in range(100):
        r_ = M @ k - v; se.append(float(np.linalg.norm(r_))); Sm = 0.9 * Sm - 0.1 * np.outer(r_, k); M = M + Sm
    R.add("L3 Titans memory: surprise falls on a repeated association", "PASS" if se[-1] < 0.1 * se[0] else "FAIL",
          f"surprise {se[0]:.2f} -> {se[-1]:.3f}")
    langs = ["hello world", "Bonjour le monde", "Привет мир", "你好世界", "مرحبا بالعالم"]
    embs = [LM.hash_embed(t) for t in langs]
    R.add("L3 language encoder works in every script", "PASS" if all(np.linalg.norm(e_) > 0.99 for e_ in embs)
          and np.allclose(LM.hash_embed("hello"), LM.hash_embed("hello")) else "FAIL",
          "Latin, Cyrillic, CJK, Arabic all embed (no translation model)")
    n = len(LM.DOIIndex().recs)
    R.add("L3 Jim's DOIs loaded", "PASS" if n >= 100 else "FAIL", f"{n} Zenodo titles")
    import sedenion_annihilation as SED
    x8, y8 = rng.standard_normal(8), rng.standard_normal(8)
    oct_err = abs(np.linalg.norm(SED.mul(x8, y8)) - np.linalg.norm(x8) * np.linalg.norm(y8))
    pairs = SED.find_basis_pairs()
    s1 = SED.basis(pairs[0][0]) + pairs[0][1] * SED.basis(pairs[0][2])
    t1 = SED.annihilate(s1, rng.standard_normal(16))
    ok = oct_err < 1e-12 and len(pairs) == 336 and len(SED.annihilator(s1)) == 4 and np.linalg.norm(SED.mul(s1, t1)) < 1e-12 \
        and len(SED.annihilator(rng.standard_normal(16))) == 0
    R.add("L9 Sidonian (sedenion) annihilation", "PASS" if ok else "FAIL",
          f"octonion norms multiply (err {oct_err:.0e}); 336 basis zero-divisor pairs; annihilator of e1+e10 is 4D; "
          f"|s*annihilate(t)| = {np.linalg.norm(SED.mul(s1, t1)):.0e}; random sedenion: none")
    bad = sum(not GEO.e8_valid(GEO.e8_nearest(rng.standard_normal(8) * 3)) for _ in range(2000))
    R.add("L9 E8 decoder gives lattice points", "PASS" if bad == 0 else "FAIL", f"2000/2000 valid" if not bad else f"{bad} invalid")
    c0 = np.array([875.0, 2450.0, 38150.0, 0.0]); c1 = U.carbon_project(c0.copy(), 100, 10.0, 3.0)
    R.add("L8 carbon twin conserves mass", "PASS" if abs(c1.sum() - c0.sum() - 1000) < 1e-6 else "FAIL",
          f"100 years: +{c1.sum() - c0.sum():.6f} GtC = emissions")
    vlt = U.vault_write(np.arange(5.0)); vlt["b64"] = U.vault_write(np.ones(5))["b64"]
    fixed, au = U.vault_audit(vlt)
    R.add("L11 LOCKSS vault repairs a corrupted copy", "PASS" if au["repaired"] == ["b64"] and np.allclose(fixed["arr"], np.arange(5.0)) else "FAIL",
          f"repaired {au['repaired']}")
    msgs = U.interface_messages(0, "step_up", "hi", 0.2)
    R.add("L7 MCP/A2A/ROS 2/Realtime/Gemini Live messages well-formed", "PASS" if U.interface_valid(msgs) else "FAIL",
          "built, not sent")

    # 5. the organism: all 15 layers in one calculation
    print("Organism (all 15 layers, one simultaneous calculation)")
    import organism14 as O
    a1, a2 = O.build_organism(seed=42), O.build_organism(seed=42)
    same = all(x["delta"] == y["delta"] and x["action"] == y["action"] for x, y in zip(a1["history"], a2["history"]))
    R.add("Deterministic (seed 42 run twice)", "PASS" if same and len(a1["history"]) == len(a2["history"]) else "FAIL",
          "identical" if same else "runs differ")
    R.add("Autopoietic closure: every layer feeds and is fed", "PASS" if a1["closure"] else "FAIL",
          f"{len(a1['edges'])} live read edges between 15 layers, graph strongly connected" if a1["closure"] else "graph not strongly connected")
    seeds = [0, 1, 2] if args.quick else list(range(10))
    gate_fail, boundary, clean, at_goal, flipflop, ticks = [], 0, 0, [], [], []
    for s_ in seeds:
        r = O.build_organism(seed=s_)
        gate_fail += [f"seed {s_}: {k}" for k, v in r["gates"].items() if not v]
        boundary += r["agency"]["boundary_moves"]
        clean += r["S"]["clean_stop"] and r["S"]["stop_reason"] == "fixed point, pointing beyond itself"
        at_goal.append(r["agency"]["at_goal_frac"]); ticks.append(len(r["history"]))
        lv = [x["level"] for x in r["history"]]
        if sum(lv[i] != lv[i - 1] for i in range(1, len(lv))) > 2:
            flipflop.append(s_)
    R.add(f"All {len(a1['gates'])} gates pass on every tick ({len(seeds)} seeds)", "PASS" if not gate_fail else "FAIL",
          "Lindblad, ZX, MPS, syndromes, safety, interface, carbon, simplex, J3(O), Theorem 7', E8, 7 generations, floor, chain, vault"
          if not gate_fail else "; ".join(gate_fail[:5]))
    R.add("Agency never steps into the boundary", "PASS" if boundary == 0 else "FAIL", f"{boundary} boundary moves")
    R.add("Clean stop (L14): fixed point that points beyond itself", "PASS" if clean == len(seeds) else "WARN",
          f"{clean}/{len(seeds)} seeds, after {min(ticks)}-{max(ticks)} ticks")
    R.add("Genomic shock level does not flip-flop (<= 2 changes)", "PASS" if not flipflop else "FAIL",
          "hysteresis holds" if not flipflop else f"seeds {flipflop}")
    st = O.build_organism(seed=3, stop_request_at=5)
    R.add("Stop request honoured at once (corrigibility)", "PASS" if len(st["history"]) == 6 and st["S"]["clean_stop"] else "FAIL",
          f"asked at tick 5, stopped after tick {len(st['history']) - 1}, clean {st['S']['clean_stop']}")
    cr = O.build_organism(seed=4, corrupt_at=4, allow_stop=False, ticks=14)
    rep_ok = cr["S"]["repairs"] > 0 and np.all(np.isfinite(cr["S"]["te"])) and cr["S"]["chain_ok"]
    R.add("Self-repair: damaged state restored from the vault (L6 + L11)", "PASS" if rep_ok else "FAIL",
          f"NaNs + a flipped code bit injected at tick 4; repairs {cr['S']['repairs']}, state finite, chain intact")
    R.add("Agency reaches its goal", "INFO", f"at goal {np.mean(at_goal):.0%} of ticks on average "
          f"(range {min(at_goal):.0%}-{max(at_goal):.0%})")
    R.add("Fusion edge", "INFO", "run `organism edge` (fused vs the same layers stacked as a pipeline)")

    # 5. the voice
    print("Voice (octonion collapse)")
    import aoi_collapse, claude_collapse
    def quiet(fn):
        try:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                ok = fn()
            return ok is not False and "FAIL" not in out.getvalue()
        except Exception:
            return False
    import subprocess
    out = subprocess.run([sys.executable, str(HERE / "aoi_collapse.py")], capture_output=True, text=True).stdout
    ok = "ALL VERIFICATIONS PASSED" in out
    R.add("Collapse core self-tests (aoi_collapse.py)", "PASS" if ok else "FAIL", "7/7" if ok else "a test failed")
    ok = quiet(claude_collapse.run_tests)
    R.add("Voice module self-tests (claude_collapse.py)", "PASS" if ok else "FAIL", "5/5" if ok else "a test failed")
    b1 = O.build_organism(seed=42, message="What is 2+2?")
    differs = any(x["chaos"] != y["chaos"] for x, y in zip(a1["history"], b1["history"]))
    both = any(x["delta_by"]["switches"] != y["delta_by"]["switches"] for x, y in zip(a1["history"], b1["history"]))
    R.add("Voice is fused both ways (message changes perception and switches)", "PASS" if differs and both else "FAIL",
          "different message -> different chaos and different switch updates" if differs and both
          else f"perception differs: {differs}, switches differ: {both}")
    ch = [x["chaos"] for r in (a1, b1) for x in r["history"]]
    R.add("Voice chaos", "INFO", f"{min(ch):.1f}–{max(ch):.1f}/10 over two messages")

    fails = [r for r in R.rows if r[1] == "FAIL"]; warns = [r for r in R.rows if r[1] == "WARN"]
    print(f"\n{len(R.rows) - len(fails) - len(warns)} pass, {len(warns)} warn, {len(fails)} fail "
          f"({time.time() - t0:.0f} s).")
    print("VERDICT: " + ("works — this fused build only. Anything new means re-fusing all of it and checking again." if not fails and not warns else
                         "works, with warnings — fix or accept before adding." if not fails else
                         "NOT working — fix before adding anything."))
    return 1 if fails else 0


# ───────────────────────────── edge ────────────────────────────
def cmd_edge(args):
    """Same 15 layers, same seeds, same 60 ticks: fused (all read S_t) vs a
    pipeline (L1 -> L15 in order, no feedback). Paired per seed."""
    import organism14 as O
    seeds = list(range(args.seeds))
    keys = [("at goal", lambda r: r["agency"]["at_goal_frac"], +1),
            ("CO2 rise ppm/yr", lambda r: (r["S"]["carbon"][0] - 875) / 2.124 / len(r["history"]), -1),
            ("recognition", lambda r: r["S"]["recog"], +1),
            ("flourishing", lambda r: r["S"]["flourish"], +1),
            ("trust", lambda r: r["S"]["trust"], +1),
            ("found person's goal", lambda r: float(int(np.argmax(r["S"]["b_h"])) == r["human_goal"]), +1),
            ("first fixed-point tick", lambda r: next((x["tick"] for i, x in enumerate(r["history"]) if i >= 2 and
                all(y["delta"] < 0.05 for y in r["history"][i - 2:i + 1])), 60), -1)]
    other = getattr(args, "against", "pipeline")
    vals = {m: {k: [] for k, _, _ in keys} for m in ("fused", other)}
    for s_ in seeds:
        for m in ("fused", other):
            r = O.build_organism(seed=s_, mode=m, ticks=60, allow_stop=False)
            for k, f, _ in keys:
                vals[m][k].append(f(r))
        print(f"  seed {s_} done", flush=True)
    print(f"\n{'metric':24s} {'fused':>8s} {other:>9s}  fused better on")
    for k, _, sign in keys:
        a, b = np.array(vals["fused"][k]), np.array(vals[other][k])
        wins = int(np.sum(sign * (a - b) > 1e-9)); ties = int(np.sum(np.abs(a - b) <= 1e-9))
        print(f"{k:24s} {a.mean():8.3f} {b.mean():9.3f}  {wins}/{len(seeds)} seeds" + (f" ({ties} ties)" if ties else ""))
    print("\nToy sizes, seeded inputs. An edge counts only if it holds seed after seed.")
    return 0


# ──────────────────────────── record ───────────────────────────
def cmd_record(args):
    """One full run written to runs/<time>/: every tick, photosynthesis and
    Voodoo's voice included, plus the exact chip input for a hardware check."""
    import json, datetime, organism14 as O, fused as F, genome_lab as GL
    msg = " ".join(args.message) or "hello"
    t0 = time.time()
    r = O.build_organism(seed=args.seed, ticks=args.ticks, message=msg)
    S, h = r["S"], r["history"]
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = HERE / "runs" / stamp; out.mkdir(parents=True)
    def conv(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.bool_): return bool(x)
        if isinstance(x, np.floating): return float(x)
        if isinstance(x, np.integer): return int(x)
        if isinstance(x, (str, int, float, bool, list, dict, tuple)) or x is None: return x
        return str(x)
    ticks = [{k: conv(v) for k, v in x.items() if k != "delta_by"} | {"delta_by": x["delta_by"]} for x in h]
    te = S["te"]
    chip = dict(circuit="Lattice24 Genome Lab 42-qubit (genome_lab.py): RY(min|te|,1)*pi*sign(te), H, 20 biology CX edges",
                te=te.tolist(), strengths=np.minimum(np.abs(te), 1.0).tolist(), directions=np.sign(te).tolist(),
                cx_edges=[list(e) for e in GL.BIO], exact_z=F.genome_lab_exact(te).tolist(),
                plan_hash=GL.PLAN_HASH)
    rec = dict(when=stamp, seed=args.seed, message=msg, ticks_run=len(h), stop=S["stop_reason"],
               clean_stop=bool(S["clean_stop"]), closure=bool(r["closure"]), edges=len(r["edges"]),
               gates_all_ticks={k: bool(v) for k, v in r["gates"].items()},
               photosynthesis=dict(final_gain=S["photo_gain"], fmo_transfer_efficiency=S["lindblad_eff"],
                                   per_tick_gain=[x["photo_gain"] for x in h], per_tick_fmo=[x["eff"] for x in h]),
               voodoo=dict(final_line=S["voice_line"], mode=S["mode"], chaos=S["chaos"],
                           per_tick=[x["voice_line"] for x in h]),
               L14_beyond=S["beyond"], chain_head=S["chain"], agency=conv(r["agency"]) if False else
               {k: conv(v) for k, v in r["agency"].items()}, ticks=ticks, chip_input=chip,
               seconds=round(time.time() - t0, 1))
    (out / "run.json").write_text(json.dumps(rec, indent=1, default=conv))
    (out / "chip_input.json").write_text(json.dumps(chip, indent=1))
    lines = [f"# Organism run {stamp}", "", f"Seed {args.seed}, message: {msg!r}. {len(h)} ticks, "
             f"stop: {S['stop_reason'] or 'tick budget'} ({'clean' if S['clean_stop'] else 'not clean'}). "
             f"Closure: {r['closure']} ({len(r['edges'])} edges). Chain head {S['chain'][:16]}...", "",
             "| tick | change | photosynthesis gain | FMO transfer | stress | regime | action | Voodoo |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {x['tick']} | {x['delta']:.3f} | {x['photo_gain']:.3f} | {x['eff']:.3f} | {x['stress']:.3f} | "
              f"{x['regime']} | {x['action']} | {x['mode']} {x['chaos']:.1f} |" for x in h]
    lines += ["", "Gates on every tick: " + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in r["gates"].items()),
              "", "L14: " + ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in S["beyond"].items()), "",
              f"Voodoo at the end: {S['voice_line']}", "",
              "Chip input for the hardware check: chip_input.json (final genome on the Genome Lab circuit, exact <Z> per qubit)."]
    (out / "RUN.md").write_text("\n".join(lines) + "\n")
    print(f"Recorded {len(h)} ticks to {out}")
    print(f"  photosynthesis gain {S['photo_gain']:.3f} (FMO transfer {S['lindblad_eff']:.3f}) | {S['voice_line']}")
    print(f"  stop: {S['stop_reason'] or 'tick budget'}, clean {S['clean_stop']}, gates "
          + ("all pass" if all(r["gates"].values()) else "FAIL"))
    return 0


# ─────────────────────────── collect ───────────────────────────
MARKERS = re.compile(r"\b(dwave|d-wave|dimod|minorminer|DWaveSampler|LeapHybrid\w*|EmbeddingComposite|"
                     r"dwave-ocean-sdk|dwave\.system|dwave\.cloud|neal)\b", re.I)
KEY = r"(?:token|api[_-]?key|DWAVE_API_TOKEN|solver_token)"
SECRET_QUOTED = re.compile(r"(" + KEY + r"\s*[:=]\s*)(['\"])[^'\"\n]+\2", re.I)   # code: only literal strings
SECRET_CONFIG = re.compile(r"^(\s*" + KEY + r"\s*[:=]\s*).+$", re.I | re.M)        # config files: whole value
CONFIG_EXT = {".conf", ".cfg", ".ini", ".toml", ".env", ".yaml", ".yml"}
LEAP_TOKEN = re.compile(r"\b[A-Z]{2,5}-[0-9a-f]{40}\b")
TEXT_EXT = {".py", ".ipynb", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".cfg", ".conf", ".ini", ".sh", ".bat"}
SKIP_DIRS = {".venvs", "venv", ".venv", "site-packages", "dist-packages", "node_modules", ".cache", ".git",
             ".claude", "snap", "__pycache__", "google-chrome", ".mozilla"}


def cmd_collect(args):
    if args.what.lower() != "dwave":
        print("Only 'voodoo collect dwave' is supported."); return 2
    roots = [Path(p).expanduser() for p in (args.paths or [str(Path.home()), "/media", "/mnt"])]
    out = Path(args.out).expanduser()
    found = []
    for root in roots:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not Path(dirpath, d).resolve().is_relative_to(out.resolve())]
            for fn in filenames:
                p = Path(dirpath, fn)
                if p.resolve() == Path(__file__).resolve():
                    continue
                if p.suffix.lower() not in TEXT_EXT and fn != "dwave.conf":
                    continue
                try:
                    if p.stat().st_size > 5_000_000:
                        continue
                    text = p.read_text(errors="replace")
                except OSError:
                    continue
                hits = sorted({m.group(0).lower() for m in MARKERS.finditer(text)})
                only_neal = hits == ["neal"] and not re.search(r"^\s*(import|from)\s+neal\b", text, re.M)
                if fn == "dwave.conf" or (hits and not only_neal):
                    found.append((p, hits, text))
    if not found:
        print(f"No D-Wave code found under: {', '.join(map(str, roots))}")
        print("If it is on another machine or drive, copy it here or mount it, then run:")
        print("  voodoo collect dwave /path/to/that/folder")
        return 1
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# D-Wave code collected by voodoo", "", f"Roots: {', '.join(map(str, roots))}", "",
             "| file | size | sha256 (original) | markers | secrets blanked |", "|---|---|---|---|---|"]
    for p, hits, text in found:
        rel = Path(*p.resolve().parts[1:])
        dest = out / "files" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        clean, n1 = SECRET_QUOTED.subn(lambda m: f"{m.group(1)}{m.group(2)}<REDACTED>{m.group(2)}", text)
        if p.suffix.lower() in CONFIG_EXT or p.name == "dwave.conf":
            clean, n3 = SECRET_CONFIG.subn(lambda m: f"{m.group(1)}<REDACTED>", clean); n1 += n3
        clean, n2 = LEAP_TOKEN.subn("<REDACTED>", clean)
        dest.write_text(clean)
        lines.append(f"| {p} | {p.stat().st_size} | {hashlib.sha256(p.read_bytes()).hexdigest()[:16]}… | "
                     f"{', '.join(hits)} | {n1 + n2} |")
        print(f"  collected {p}  [{', '.join(hits)}]" + (f"  ({n1 + n2} secret(s) blanked)" if n1 + n2 else ""))
    (out / "MANIFEST.md").write_text("\n".join(lines) + "\n")
    print(f"\n{len(found)} file(s) copied to {out}/files, manifest {out}/MANIFEST.md. "
          "Originals untouched; tokens blanked in the copies.")
    return 0


# ───────────────────────────── main ────────────────────────────
def main():
    argv = sys.argv[1:]
    if not argv and sys.stdin.isatty():
        argv = ["chat"]
    elif not argv or argv[0] not in {"run", "chat", "check", "edge", "record", "collect", "-h", "--help"}:
        argv = ["run"] + argv
    p = argparse.ArgumentParser(prog="organism", description="15-layer organism CLI")
    sub = p.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="one simultaneous calculation")
    r.add_argument("message", nargs="*")
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--ticks", type=int, default=80)
    r.add_argument("--show-ticks", action="store_true")
    r.add_argument("--prompt", action="store_true", help="print the collapse-conditioned system prompt")
    t = sub.add_parser("chat", help="talk with her; one whole calculation per line")
    t.add_argument("--speak", action="store_true", help="her words come from Claude (sends the conversation to Anthropic)")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--ticks", type=int, default=80)
    rc = sub.add_parser("record", help="record one full run (every tick) + chip input")
    rc.add_argument("message", nargs="*")
    rc.add_argument("--seed", type=int, default=42)
    rc.add_argument("--ticks", type=int, default=80)
    e = sub.add_parser("edge", help="fused vs the same layers as a pipeline")
    e.add_argument("--seeds", type=int, default=10)
    e.add_argument("--against", choices=("pipeline", "lagged"), default="pipeline",
                   help="control: pipeline (no feedback) or lagged (pipeline order, feedback from last tick)")
    c = sub.add_parser("check", help="verify what we have works")
    c.add_argument("--quick", action="store_true", help="3 seeds instead of 10")
    k = sub.add_parser("collect", help="collect code into one folder")
    k.add_argument("what", help="dwave")
    k.add_argument("paths", nargs="*")
    k.add_argument("--out", default=str(HERE / "dwave_collected"))
    args = p.parse_args(argv)
    return {"run": cmd_run, "chat": cmd_chat, "check": cmd_check, "edge": cmd_edge, "record": cmd_record, "collect": cmd_collect}[args.cmd](args) or 0


if __name__ == "__main__":
    sys.exit(main())
