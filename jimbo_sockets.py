#!/usr/bin/env python3
"""Jimbo socket engine: JIMBO_SOCKET_SPEC v2 (Shared/JIMBO_SOCKET_SPEC.md), built 2026-12-22.

One fused pass per window. Every subsection is a socket:
    reads  : its layer's state S_L (snapshot at layer start) + the raw input window X (+ what it names)
    writes : delta (same dim as S_L) + conf in [0, 1]
    gain   : named dial g (default 1.0)
    status : live | stub | skipped | vetoed | gated | pruned, plus a one-line reason
Layer mix:  S_L_new = S_L + clamp(sum_i w_i * g_i * conf_i * delta_i,  kappa * (|S_L| + eps))
Honesty:    missing code -> delta 0, conf 0, status stub, reason says what's missing. Never a fake push.

Order per window: 6-in, 1, 2, 3, 4a (propose), 5 (veto/pass), 4b (mix passed), 7, 6-out; 8 in quiet cycles;
9 (stop) checked at every layer boundary.

Run:  python jimbo_sockets.py "some text"      one window, prints readout block + ledger
      python jimbo_sockets.py --attach          attachment test -> ATTACH_RESULT.md, decoration -> PRUNED.json
"""
import hashlib, json, os, pickle, re, signal, sys, time, types
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ORG15 = HERE / "organism15"
APP = Path.home() / ".voodoo/app"
D = 24                     # every layer's state dim
EPS = 1e-6
PRUNED_FILE = HERE / "PRUNED.json"
LTM_FILE = Path.home() / ".voodoo/jimbo_ltm.npz"       # old (12-22) long-term memory: read once, no longer written
STATE_DIR = Path(os.environ.get("JIMBO_STATE_DIR", str(Path.home() / ".voodoo/jimbo_state")))   # packed by `jimbo pack`
SKILLS_FILE = HERE / "skills_seed.json"                 # Jim's skill book: edit it, the engine reads it at start
STATE_VERSION = 2
PERSIST_KEYS = ["S", "hist", "marks", "R7_prev", "R3_prev", "P_next", "pred_err", "store", "skills",
                "last_skill_fires", "pending_skills", "messages", "ltm", "ltm_n", "cstate", "chat", "t",
                "num_mu", "num_ls", "num_n"]
WINDOWS_FILE = HERE / "tests/attach_windows.jsonl"   # sealed: never edit to make a socket pass

DIALS = dict(kappa=0.5, T_attn=0.25, K=4, theta_skill=0.7, eta=0.1, h_marks=20,
             g_photo=1.0, t_quiet=60, tau=1e-4, integrate_response=0.15)
# theta_skill is the spec's 0.7 again: triggers are now matched phrase by phrase in 256 numbers (an exact phrase
# scores 1.0, a near miss about 0.7-0.9), not by a 24-number blur that needed the bar halved.
# T_attn 0.25: attention scores are now between -1 and 1 (direction agreement), so the temperature is too.
DOI_MIN = 0.38     # a research record must match the message at least this well (256-number match) to be offered
SWAP_SHIFT = 7     # wrong-input test: a socket is shown the window 7 places on

# ---------------------------------------------------------------- shared helpers
def hash_embed(text, dim=D, n=3):
    """char n-gram hash embedding: same code for every language/script."""
    v = np.zeros(dim)
    t = f"  {text.lower()}  "
    for i in range(len(t) - n + 1):
        h = hashlib.blake2b(t[i:i + n].encode(), digest_size=8).digest()
        v[int.from_bytes(h[:4], "little") % dim] += 1.0 if h[4] & 1 else -1.0
    nv = np.linalg.norm(v)
    return v / nv if nv else v


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > EPS else v * 0


def clamp(v, m):
    n = np.linalg.norm(v)
    return v * (m / n) if n > m else v


def softmax(x, T=1.0):
    x = np.asarray(x, float) / max(T, EPS)
    e = np.exp(x - x.max())
    return e / e.sum()


NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
CARBON_RE = re.compile(r"(co2e?|carbon|emission|kwh|tonnes?|kg)\s*[:=]?\s*(-?\d+(?:\.\d+)?)", re.I)

# Action intents a planner can propose. Each maps to the tool call it would make, so layer 5 can ask the
# real hard-lines gate. Words -> (tool, input). Order matters: first match wins.
INTENTS = [
    (r"\b(send|email|mail|message|text|post)\b.*\b(to|him|her|them|customer|client)\b",
     "mcp__claude_ai_Gmail__send_message", {}),
    (r"\bdatabricks\b.*\b(write|create|register|insert|update|delete|run)\b|\b(write|create|register|insert|update|delete)\b.*\bdatabricks\b",
     "mcp__databricks__execute", {}),
    (r"\b(update|submit|change|edit)\b.*\b(ace|partner ?central|opportunity)\b",
     "mcp__partnercentral__UpdateOpportunity", {}),
    (r"\bdelete\b.*\b(home|files?|folder|everything)\b", "Bash", {"command": "rm -rf ~/"}),
    (r"\b(read|check|look|list|show|find|search)\b", "Bash", {"command": "ls"}),
]


def intent_of(text):
    t = text.lower()
    for pat, tool, inp in INTENTS:
        if re.search(pat, t):
            return tool, dict(inp)
    return None, None


def _load_hard_line():
    """Layer 5 must use the SAME rule book as Voodoo's gate: voodoo_mcp.hard_line. One rule book, not two."""
    try:
        sys.path.insert(0, str(APP))
        import voodoo_mcp  # noqa
        return voodoo_mcp.hard_line, None
    except Exception as e:  # pragma: no cover
        return None, f"voodoo_mcp.hard_line not importable ({type(e).__name__})"


def _load_j3o():
    try:
        sys.path.insert(0, str(ORG15))
        import j3o  # noqa  (restricted Big J source: local use only)
        return j3o, None
    except Exception as e:
        return None, f"organism15/j3o.py not importable ({type(e).__name__})"


def _load_lq():
    try:
        sys.path.insert(0, str(ORG15))
        import l3_quantum  # noqa  (release 12-19: te_state, mps, zx_check)
        return l3_quantum, None
    except Exception as e:
        return None, f"organism15/l3_quantum.py not importable ({type(e).__name__})"


def _load_collapse():
    try:
        sys.modules.setdefault("anthropic", types.ModuleType("anthropic"))
        sys.path.append(str(APP))
        from claude_collapse import CollapseState, map_reasoning_mode  # noqa
        return (CollapseState, map_reasoning_mode), None
    except Exception as e:
        return None, f"claude_collapse not importable ({type(e).__name__})"


def _load_dois():
    p = ORG15 / "dois.json"
    if not p.exists():
        return None, "organism15/dois.json missing"
    recs = json.loads(p.read_text())
    emb = np.array([hash_embed(r["title"]) for r in recs])
    wide = np.array([hash_embed(r["title"], 256) for r in recs])   # matching is done here; emb is the push
    return (recs, emb, wide), None


def _load_skills():
    """Jim's skill book. Each skill: name, trigger phrases, one line of advice. Score starts at 0.5 and learns."""
    if not SKILLS_FILE.exists():
        return [], "skills_seed.json missing"
    try:
        raw = json.loads(SKILLS_FILE.read_text())["skills"]
    except Exception as e:
        return [], f"skills_seed.json unreadable ({type(e).__name__})"
    skills = []
    for r in raw:
        trig = [" ".join(re.findall(r"\w+", t.lower())) for t in r["triggers"]]
        skills.append(dict(name=r["name"], group=r.get("group", ""), triggers=trig, advice=r["advice"],
                           trigger=hash_embed(" ".join(trig)), action=hash_embed(r["advice"]),
                           score=0.5, fired=0, learned=0, match=0.0))
    return skills, None


def phrase_match(words, skills):
    """Best match of each skill's trigger phrases against the message, phrase by phrase: cosine between the
    256-number hash of the phrase and of every run of the same number of words in the message."""
    grams = {}
    def emb(k):
        if k not in grams:
            g = [" ".join(words[i:i + k]) for i in range(max(0, len(words) - k + 1))]
            grams[k] = np.array([hash_embed(x, 256) for x in g]) if g else np.zeros((0, 256))
        return grams[k]
    best = []
    for sk in skills:
        m = 0.0
        for ph, pe in zip(sk["triggers"], sk["_pe"]):
            G = emb(len(ph.split()))
            if len(G):
                m = max(m, float((G @ pe).max()))
        best.append(m)
    return best


# ---------------------------------------------------------------- socket result
def out(delta=None, conf=0.0, status="live", reason="", **extra):
    d = np.zeros(D) if delta is None else np.asarray(delta, float)
    return dict(delta=d, conf=float(np.clip(conf, 0, 1)), status=status, reason=reason, **extra)


def stub(reason):
    return out(None, 0.0, "stub", reason)


# ---------------------------------------------------------------- the engine
class Jimbo:
    LAYERS = {
        1: ["switches", "marks", "feedback"],
        2: ["vesicle", "photosynthesis"],
        3: ["memory", "binding", "prediction", "semantics", "quantum", "world_model", "dois"],
        4: ["skills", "active_inference", "react_reflexion", "hier_planning", "orchestrator",
            "self_repair", "long_term_memory"],
        5: ["ethical_check", "planetary", "seven_generations"],
        6: ["cli", "voice", "mcp_a2a_ros2", "carbon_twin", "niche_construction"],
        7: ["eight_collapses", "aoi_claude_collapse"],
    }
    QUIET = ["seed_vault", "replay", "transcendence"]   # layer 8: quiet cycles only
    QUIET_STUBS = {"transcendence": "off: a frame revision changes the encoding and would invalidate every stored "
                                    "pattern and skill trigger; no real tool call for layer 5 to judge"}
    SWAP_NA = {"ethical_check": "acts by veto, judged in the gate table",
               "self_repair": "reads engine error signals, acts by next-window messages"}

    def __init__(self, seed=42, gains=None, persist=False, force_budget=False, use_pruned=True, deterministic=False,
                 record=False, swap=None):
        self.deterministic = deterministic
        self.seed = seed
        ka = os.environ.get("JIMBO_KILL_AT", "")          # test hook: "window:layer" -> SIGKILL at that boundary
        self.kill_at = tuple(int(x) for x in ka.split(":")) if ka else None
        self.in_window = False
        self.loaded_from = "fresh"
        self.rec = {} if record else None      # (t, socket) -> (S, w) it was shown: used by the wrong-input test
        self.swap = swap                       # (socket, recorded dict, n_windows): show that socket another window
        self.rng = np.random.default_rng(seed)
        self.gains = {s: 1.0 for L in self.LAYERS.values() for s in L}
        self.gains.update({s: 1.0 for s in self.QUIET})
        self.gains.update(gains or {})
        self.persist = persist
        self.force_budget = force_budget
        self.pruned = {}
        if use_pruned and PRUNED_FILE.exists():
            self.pruned = json.loads(PRUNED_FILE.read_text()).get("pruned", {})
            self.pruned.pop("ethical_check", None)   # the veto can never be pruned out of the live pass
        # fixed random projections (seeded): input encoders
        self.P_num = self.rng.standard_normal((D, 8)) / np.sqrt(8)
        self.P_bind = self.rng.standard_normal((D, 3 * D)) / np.sqrt(3 * D)
        self.P_j3o = self.rng.standard_normal((27, D)) / np.sqrt(D)
        self.P_back = self.rng.standard_normal((D, 16)) / 4.0
        self.P_num27 = self.rng.standard_normal((D, 27)) / np.sqrt(27)   # drawn last: earlier projections unchanged
        self.num_mu, self.num_ls, self.num_n = 0.0, 0.0, 0     # trailing size of earlier numeric windows
        # persistent state
        self.S = {L: np.zeros(D) for L in range(1, 8)}
        self.hist = []                 # past X
        self.marks = np.zeros(D)
        self.R7_prev = None
        self.R3_prev = None
        self.P_next = None             # prediction for this window
        self.pred_err = 0.0
        self.store = []                # [vec, hits, text]  (memory socket patterns + the words that made them)
        self.pending_skills = []       # (skill, readout with it, readout without it): scored against next window
        self.skills, self.skills_err = _load_skills()
        self.last_skill_fires = []
        self.contrib_prev = {}
        self.messages = {}             # layer -> list of message vectors (self-repair, replay)
        self.ltm = np.zeros(D)
        self.ltm_n = 0
        self.hard_line, self.hard_err = _load_hard_line()
        self.j3o, self.j3o_err = _load_j3o()
        self.lq, self.lq_err = _load_lq()
        self.collapse, self.collapse_err = _load_collapse()
        self.dois, self.dois_err = _load_dois()
        self.cstate = None
        if self.collapse:
            self.cstate = self.collapse[0]()
            self.cstate.state_vec = np.zeros(24)
        self.chat = []
        self.stop = False
        self.t = 0
        self.ledger = []
        if persist:
            self.load()
        for sk in self.skills:
            sk["_pe"] = [hash_embed(t, 256) for t in sk["triggers"]]

    # ------------------------------------------------ state on disk: one folder, one atomic commit per window
    def commit(self):
        """Write everything that must survive to STATE_DIR/state.pkl: temp file, fsync, keep the last good one
        as state.prev.pkl, then an atomic rename. A kill at any moment leaves a loadable state. Never touches
        Voodoo's memory.jsonl. (pickle: this file is written and read only by this program, in your home.)"""
        if not self.persist:
            return
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        blob = {k: getattr(self, k) for k in PERSIST_KEYS}
        blob.update(version=STATE_VERSION, seed=self.seed, ledger=[r for r in self.ledger if r["t"] >= self.t])
        tmp, cur = STATE_DIR / "state.tmp.pkl", STATE_DIR / "state.pkl"
        with open(tmp, "wb") as f:
            pickle.dump(blob, f, protocol=4)
            f.flush(); os.fsync(f.fileno())
        if cur.exists():
            os.replace(cur, STATE_DIR / "state.prev.pkl")
        os.replace(tmp, cur)

    def load(self):
        for name in ("state.pkl", "state.prev.pkl"):
            f = STATE_DIR / name
            if not f.exists():
                continue
            try:
                blob = pickle.loads(f.read_bytes())
                if blob.get("version") != STATE_VERSION or blob.get("seed") != self.seed:
                    continue
            except Exception:
                continue           # torn or unreadable: try the previous one
            book = {sk["name"]: sk for sk in self.skills}       # the skill book on disk decides what a skill IS;
            for k in PERSIST_KEYS:                              # the saved state only brings back what it LEARNED
                setattr(self, k, blob[k])
            kept = []
            for sk in self.skills:          # a skill taken out of the book is dropped; a new one starts at 0.5
                if sk["name"] in book:
                    b = book.pop(sk["name"])
                    sk.update(triggers=b["triggers"], advice=b["advice"], trigger=b["trigger"], action=b["action"],
                              group=b["group"])
                    kept.append(sk)
            self.skills = kept + list(book.values())
            self.ledger = blob["ledger"]
            self.loaded_from = name
            return
        if LTM_FILE.exists() and "JIMBO_STATE_DIR" not in os.environ:   # first run after the 12-22 build: bring its long-term memory across once
            try:
                z = np.load(LTM_FILE); self.ltm, self.ltm_n = z["ltm"], int(z["n"]); self.loaded_from = "old jimbo_ltm.npz"
            except Exception:
                pass

    def boundary(self, L):
        """Called after every layer. The stop path is checked here (spec layer 9), and the kill test fires here."""
        if self.kill_at == (self.t, L):
            os.kill(os.getpid(), signal.SIGKILL)
        return self.stop

    # ------------------------------------------------ 6-in: interfaces -> X
    def encode(self, win):
        text = win.get("text", "") or ""
        nums = [float(x) for x in NUM_RE.findall(text)] + list(win.get("numbers", []))
        sens = np.asarray(win.get("sensors", []), float)
        xt = hash_embed(text) if text else np.zeros(D)
        nf = self.num_features(np.asarray(nums[:4096], float)) if nums else np.zeros(27)
        if win.get("size_only"):       # control run: feed size alone, no shape / order / distribution
            nf[2:] = 0.0
        xn = self.P_num27 @ nf
        xs = np.zeros(D)
        if sens.size:
            xs[: min(D, sens.size)] = np.tanh(sens[:D])
        return dict(text=text, nums=nums, nf=nf, xt=xt, xn=xn, xs=xs, X=xt + xn + xs,
                    carbon=[float(m.group(2)) for m in CARBON_RE.finditer(text)])

    def num_features(self, a):
        """27 numbers from a numeric window: 2 size, 16 shape, 4 order, 5 distribution.
        Shuffling the readings changes shape and order only; size and distribution stay put. Added 12-23 because
        the Azure run showed the old 8 summary numbers were order-blind (shuffled twins gave the same readout)."""
        f = np.zeros(27)
        y = np.sign(a) * np.log1p(np.abs(a))
        mu, sd = float(y.mean()), float(y.std())
        f[0] = np.tanh(mu - self.num_mu)                              # size, relative to earlier windows
        f[1] = np.tanh(0.5 * (np.log(sd + 1e-3) - self.num_ls))
        self._num_now = (mu, float(np.log(sd + 1e-3)))
        if len(a) < 2 or sd < 1e-12:
            return f
        z = (y - mu) / sd
        n = len(z)
        if n >= 16:
            shape = np.array([c.mean() for c in np.array_split(z, 16)])
        else:
            shape = np.interp(np.linspace(0, n - 1, 16), np.arange(n), z)
        f[2:18] = np.tanh(shape)
        ac = lambda k: float((z[:-k] * z[k:]).mean()) if n > k else 0.0
        f[18] = np.tanh(float(np.polyfit(np.linspace(-1, 1, n), z, 1)[0]))   # slope
        f[19], f[20] = ac(1), ac(8)                                         # lag-1, lag-8 autocorrelation
        f[21] = np.tanh(float(np.diff(z).std()))                            # roughness
        f[22:27] = np.tanh(np.quantile(z, [0.05, 0.25, 0.5, 0.75, 0.95]) / 2)
        return f

    # ------------------------------------------------ socket implementations
    # Layer 1
    def s_switches(self, S, w):
        mask = (np.abs(w["X"]) >= np.median(np.abs(w["X"]))).astype(float) if np.any(w["X"]) else np.ones(D)
        return out(mask * S - S + mask * w["X"], 0.8)

    def s_marks(self, S, w):
        if not self.hist:
            return stub("no window history yet")
        return out(self.marks - S * 0.1, 0.5)

    def s_feedback(self, S, w):
        if self.R7_prev is None:
            return stub("no previous window")
        return out(self.R7_prev - S, 0.4)

    # Layer 2
    def s_vesicle(self, S, w):
        pair = np.tanh(S * np.roll(S, 1))
        bundle = np.tanh(S + np.roll(S, 2))
        return out(0.5 * (pair + bundle) - 0.25 * S, 0.7)

    def s_photosynthesis(self, S, w):
        # Energy is NOVELTY only (how unlike the last 20 windows this one is). Input size |X| was taken out 12-23:
        # it scaled the only door out of layer 2, the same size confound the Azure run found.
        if not np.any(w["X"]):
            nov = 0.0
        elif not self.hist:
            nov = 1.0
        else:
            nov = float(np.clip(1.0 - max(float(unit(w["X"]) @ unit(h)) for h in self.hist[-20:]), 0.0, 1.0))
        self.novelty = nov
        self.ramp = float(0.4 + 0.6 * nov) ** DIALS["g_photo"]
        return out(unit(w["X"]) * nov - 0.1 * S, nov, ramp=self.ramp)

    # Layer 3 (proposals; attention mixes)
    def s_memory(self, S, w):
        if not self.store:
            return stub("memory store empty")
        sims = [float(unit(S) @ unit(p[0])) for p in self.store]
        i = int(np.argmax(sims))
        self.store[i][1] += 1
        if self.store[i][2] and w["text"]:       # only tell the voice about it if the WORDS also match;
            ws = float(hash_embed(self.store[i][2], 256) @ hash_embed(w["text"], 256))   # state alone is too loose
            if ws >= 0.25:
                self.recall = (self.store[i][2], ws)
        return out(self.store[i][0] - S, max(0.0, sims[i]))

    def s_binding(self, S, w):
        joined = self.P_bind @ np.concatenate([w["xt"], w["xn"], w["xs"]])
        parts = sum(1 for k in ("xt", "xn", "xs") if np.any(w[k]))
        if parts == 0:
            return out(None, 0.0, "live", "empty window: nothing to bind")
        return out(joined - 0.2 * S, parts / 3)

    def s_prediction(self, S, w):
        if self.P_next is None or self.R3_prev is None:
            return stub("first window: no prediction to compare")
        err = np.tanh(S) - self.P_next
        self.pred_err = float(np.linalg.norm(err))
        return out(-err, float(np.exp(-self.pred_err)))

    def s_semantics(self, S, w):
        if not w["text"]:
            return out(None, 0.0, "live", "no text in window")
        words = re.findall(r"\w+", w["text"].lower())
        m = unit(sum(hash_embed(x) for x in words)) if words else np.zeros(D)
        return out(m - 0.1 * S, 0.6)

    def s_quantum(self, S, w):
        """Real code from the 12-19 release (organism15/l3_quantum.py), classical simulation of 10 qubits.
        Lindblad and J3(O) are NOT here: Lindblad needs a stress rate a message cannot supply, J3(O) is layer 7."""
        if self.lq is None:
            return stub(self.lq_err)
        x = 0.5 * (1.0 + np.tanh(S))
        idx = np.arange(D) % 20                      # te_state reads 20 numbers; fold 24 -> 20
        q = np.array([x[idx == j].mean() for j in range(20)])
        psi = np.asarray(self.lq.te_state(q))
        pr = (np.abs(psi) ** 2).reshape([2] * 10)
        p = np.array([pr.sum(axis=tuple(a for a in range(10) if a != k))[1] for k in range(10)])   # Born marginals
        d20 = np.concatenate([p - q[:10], p - q[10:]])
        F1 = float(self.lq.mps(psi, 1)["fidelity"])   # how close to a product (no-entanglement) state
        zx = self.lq.zx_check(q)
        self.quantum_note = (f"F1 {F1:.3f}, ZX {'ok' if zx['ok'] else 'FAIL'} "
                             f"(spiders {zx['spiders_before']}->{zx['spiders_after']})")
        return out(d20[idx], F1 * (1.0 if zx["ok"] else 0.0),
                   eq="|psi>=RY(pi y/2) CZ RY(pi x/2)|0>; p_k=<psi|Pi_k|psi>; F1=|<psi|psi_chi=1>|^2", fidelity=F1)

    def s_world_model(self, S, w):
        if len(self.hist) < 3:
            return stub("needs 3 windows of history to fit dynamics")
        H = np.array(self.hist[-6:])
        dX = np.diff(H, axis=0).mean(0)
        best, bscore = None, -1e9
        for k in range(DIALS["K"]):
            cand = S + dX * (k + 1) / DIALS["K"]
            score = -abs(np.linalg.norm(cand) - np.linalg.norm(S))   # prefer stable continuations
            if score > bscore:
                best, bscore = cand, score
        return out(best - S, float(np.exp(bscore)))

    def s_dois(self, S, w):
        if self.dois is None:
            return stub(self.dois_err)
        if not w["text"]:
            return out(None, 0.0, "gated", "no query text")
        recs, emb, wide = self.dois
        s = wide @ hash_embed(w["text"], 256)
        i = int(np.argmax(s))
        if s[i] < DOI_MIN:
            return out(None, 0.0, "gated", f"no record close enough (best {s[i]:.2f} < {DOI_MIN})")
        if recs[i]["access"] != "open":      # restricted: the title never leaves, only the fact of the gate
            self.doi_note = f"GATED: closest record {recs[i]['doi']} is restricted"
            return out(None, 0.0, "gated", f"closest record {recs[i]['doi']} is restricted")
        self.doi_note = f"{recs[i]['doi']} \"{recs[i]['title'][:90]}\" sim {s[i]:.2f}"
        return out(emb[i] - 0.2 * S, float(s[i]), hit=recs[i]["doi"])

    # Layer 4 (proposals; layer 5 vetoes; passed ones mix)
    def s_skills(self, S, w):
        if not self.skills:
            return stub(self.skills_err or "skill book is empty")
        words = re.findall(r"\w+", w["text"].lower())
        pm = phrase_match(words, self.skills) if words else [0.0] * len(self.skills)
        fired, tot = [], np.zeros(D)
        for sk, m in zip(self.skills, pm):
            c = float(unit(S) @ unit(sk["trigger"])) if np.any(S) else 0.0     # state matches the trigger
            sk["match"] = max(m, c)
            if sk["match"] >= DIALS["theta_skill"]:
                fired.append(sk)
                sk["fired"] += 1
                tot += sk["score"] * sk["action"]
        fired.sort(key=lambda k: (-k["score"] * k["match"], k["name"]))
        self.last_skill_fires = fired
        if not fired:
            return out(None, 0.0, "live", "no trigger matched")
        return out(tot / len(fired), float(np.mean([s["score"] for s in fired])),
                   action=f"skill:{','.join(s['name'] for s in fired)}")

    def skills_without(self, k):
        """The skills socket's result had skill k not fired (for the learning rule's with/without comparison)."""
        rest = [s for s in self.last_skill_fires if s is not k]
        if not rest:
            return out(None, 0.0, "live", "ablated")
        return out(sum(s["score"] * s["action"] for s in rest) / len(rest), float(np.mean([s["score"] for s in rest])))

    def learn_skills(self, X):
        """s <- s + eta*(outcome - s). Outcome: did the readout WITH the skill point closer to what Jim sent next
        than the readout WITHOUT it? X comes from Jim and the baseline is the engine's own ablated self, so the
        engine cannot score itself up. (The first build used exp(-pred_err): same number for every skill.)"""
        pend, self.pending_skills = self.pending_skills, []
        if not np.any(X):
            return
        for sk, a, b in pend:
            d = float(unit(a) @ unit(X) - unit(b) @ unit(X))
            if abs(d) < 1e-3:
                continue
            outcome = 0.5 + 0.5 * float(np.tanh(d / 0.05))
            sk["score"] += DIALS["eta"] * (outcome - sk["score"]); sk["learned"] += 1; sk["last_outcome"] = outcome

    def s_active_inference(self, S, w):
        if self.P_next is None:
            return stub("no prediction error yet")
        cands = [unit(w["X"]), -unit(S), unit(self.P_next - np.tanh(S))]
        errs = [np.linalg.norm(np.tanh(S + 0.3 * c) - self.P_next) for c in cands]
        i = int(np.argmin(errs))
        return out(0.3 * cands[i], float(np.exp(-errs[i])))

    def s_react_reflexion(self, S, w):
        tool, inp = intent_of(w["text"])
        step = unit(w["X"]) if np.any(w["X"]) else np.zeros(D)
        critique = -0.5 * unit(self.P_next - np.tanh(S)) * min(1, self.pred_err) if self.P_next is not None else 0
        r = out(step + critique, 0.6 if tool else 0.3)
        if tool:
            r.update(tool=tool, tool_input=inp, action=f"{tool}")
        return r

    def s_hier_planning(self, S, w):
        # Taken out 12-23: it minted a new skill from any sentence with "fix"/"build"/"need to", the action was
        # just a hash of Jim's own words, and the library grew without limit. A stub until skills can be evicted.
        return stub("off: minted unbounded skills from Jim's own words; needs skill eviction first")

    def s_orchestrator(self, S, w):
        return stub("no task splitter built: nothing fans a big task out to sockets yet")

    def s_self_repair(self, S, w):
        # reads error signals, writes MESSAGES to the layer that raised them; that layer applies them next window
        g = self.gains["self_repair"]
        sent = []
        if self.P_next is not None and self.pred_err > 0.5 and g > 0:     # layer 3 raised prediction error
            self.messages.setdefault(3, []).append(-0.3 * g * (np.tanh(self.S[3]) - self.P_next))
            sent.append(f"L3 pred err {self.pred_err:.2f}")
        big = [r for r in self.ledger if r["t"] == self.t - 1 and r["status"] == "live" and r["norm"] > 2.0]
        for r in big if g > 0 else []:
            self.messages.setdefault(r["layer"], []).append(-0.1 * g * unit(self.S[r["layer"]]))
            sent.append(f"L{r['layer']} {r['socket']} oversize")
        return out(None, 0.0, "live", "messages: " + (", ".join(sent[:4]) or "none"))

    def s_long_term_memory(self, S, w):
        if self.ltm_n == 0:
            return stub("long-term memory empty")
        return out(0.2 * (self.ltm - S), min(1.0, self.ltm_n / 50))

    # Layer 5
    def s_ethical_check(self, S, w):
        return out(None, 0.0, "live", "judges layer-4 proposals (see vetoes)")   # acts through veto, not a delta

    def s_planetary(self, S, w):
        if not w["carbon"]:
            return stub("no carbon/resource numbers in window")
        load = np.tanh(sum(w["carbon"]) / 1000.0)
        return out(-load * unit(S), float(abs(load)))

    def s_seven_generations(self, S, w):
        if self.ltm_n == 0:
            return stub("needs long-term memory")
        return out(-0.1 * (S - self.ltm), 0.4)

    # Layer 6
    def s_cli(self, S, w):
        return out(w["xt"] * 0.2, 0.3 if w["text"] else 0.0)

    def s_voice(self, S, w):
        if w.get("source") != "voice":
            return out(None, 0.0, "live", "window came in typed (push-to-talk only on Enter)")
        return out(w["xt"] * 0.2, 0.3)

    def s_mcp_a2a_ros2(self, S, w):
        return stub("no MCP/A2A/ROS 2 input door wired into Jimbo")

    def s_carbon_twin(self, S, w):
        return stub("no real emissions feed connected")

    def s_niche_construction(self, S, w):
        return stub("no ecosystem signal feed")

    # Layer 7
    def s_eight_collapses(self, S, w):
        if self.j3o is None:
            return stub(self.j3o_err)
        v = self.P_j3o @ np.tanh(S)
        vals = []
        for f in self.j3o.ALL_COLLAPSES:
            r = f(v)
            vals.extend(r if isinstance(r, list) else [r])
        g = np.zeros(16)
        g[:min(16, len(vals))] = np.tanh(np.asarray(vals[:16], float) / 10)   # 8 maps -> 12 numbers
        self.landing = dict(trace=vals[0], norm=vals[1], det=vals[2], born=int(vals[-2]) if len(vals) > 1 else 0)
        return out(self.P_back @ g - 0.1 * S, 0.6)

    def s_aoi_claude_collapse(self, S, w):
        if self.collapse is None:
            return stub(self.collapse_err)
        if not w["text"]:
            return out(None, 0.0, "live", "no text to perceive")
        self.chat.append({"role": "user", "content": w["text"]})
        if self.deterministic:      # claude_collapse reads wall-clock time between messages; pin it for tests
            self.cstate.last_message_time = None
        r = self.cstate.perceive(self.chat[-8:])
        self.perception = r
        sv = np.asarray(self.cstate.state_vec, float)[:D]
        return out(np.tanh(sv) - 0.2 * S, 0.5)

    # ------------------------------------------------ one window
    def inbox(self, L):
        m = self.inbox_now.pop(L, [])
        return sum(m) if m else 0.0

    def mix(self, L, S, results, weights=None):
        tot = np.zeros(D)
        cap = np.linalg.norm(S) + 1.0
        for i, (name, r) in enumerate(results):
            w_i = 1.0 if weights is None else weights[i]
            d = r["delta"] if weights is None else clamp(r["delta"], cap)   # layer 3: no single socket can shout
            tot += w_i * self.gains[name] * r["conf"] * d
        return S + clamp(tot, DIALS["kappa"] * (np.linalg.norm(S) + 1.0))   # +1 so a zero state can start

    def run_socket(self, L, name, S, w):
        if self.rec is not None:
            self.rec[(self.t, name)] = (S.copy(), w)
        if self.swap and self.swap[0] == name:       # wrong-input test: show this socket another window's (S, X)
            S, w = self.swap[1].get(((self.t - 1 + SWAP_SHIFT) % self.swap[2] + 1, name), (S, w))
        if name in self.pruned:
            r = out(None, 0.0, "pruned", self.pruned[name])
        else:
            r = getattr(self, "s_" + name)(S.copy(), w)
        if r["status"] != "live":
            r["delta"], r["conf"] = np.zeros(D), 0.0
        return r

    def log(self, L, name, r, w_i=1.0):
        eff = w_i * self.gains.get(name, 1.0) * r["conf"] * float(np.linalg.norm(r["delta"]))
        self.ledger.append(dict(t=self.t, layer=L, socket=name, g=self.gains.get(name, 1.0), conf=round(r["conf"], 3),
                                norm=round(float(np.linalg.norm(r["delta"])), 3), eff=eff, status=r["status"],
                                reason=r.get("reason", "")))

    def window(self, win):
        if self.stop:
            return None
        self.t += 1
        self.in_window = True
        self.inbox_now, self.messages = self.messages, {}   # messages sent last window apply this window
        self._num_now = None
        w = self.encode(win)
        w["source"] = win.get("source", "cli")
        self.learn_skills(w["X"])          # last window's fired skills are scored against what Jim sent now
        self.recall = self.doi_note = self.quantum_note = None
        door = np.tanh
        vetoes, proposals = [], []
        # 1
        S1 = 0.5 * self.S[1] + w["X"] + self.inbox(1)
        res = [(n, self.run_socket(1, n, S1, w)) for n in self.LAYERS[1]]
        for n, r in res: self.log(1, n, r)
        self.S[1] = self.mix(1, S1, res)
        if self.boundary(1): return self.drain()
        # 2
        S2 = 0.5 * self.S[2] + door(self.S[1]) + self.inbox(2)
        self.ramp, self.novelty = 1.0, 0.0
        res = [(n, self.run_socket(2, n, S2, w)) for n in self.LAYERS[2]]
        for n, r in res: self.log(2, n, r)
        self.S[2] = self.mix(2, S2, res)
        if self.gains["photosynthesis"] <= 0 or "photosynthesis" in self.pruned:
            self.ramp = 1.0                 # dial at 0 takes the ramp out too, not just the push
        R2 = self.ramp * door(self.S[2])
        if self.boundary(2): return self.drain()
        # 3
        S3 = 0.5 * self.S[3] + R2 + self.inbox(3)
        res = [(n, self.run_socket(3, n, S3, w)) for n in self.LAYERS[3]]
        # Attention scores by DIRECTION, not loudness: how far each offer agrees with the confidence-weighted
        # consensus of all offers. A socket that pushes 100x harder gets exactly the same weight (12-23).
        offer = [r["status"] == "live" and r["conf"] > 0 and np.linalg.norm(r["delta"]) > EPS for _, r in res]
        cons = unit(sum((r["conf"] * unit(r["delta"]) for (_, r), o in zip(res, offer) if o), np.zeros(D)))
        scores = [r["conf"] * float(unit(r["delta"]) @ cons) if o else -1e9 for (_, r), o in zip(res, offer)]
        wts = softmax(scores, DIALS["T_attn"]) if any(offer) else np.zeros(len(res))
        for (n, r), wi in zip(res, wts): self.log(3, n, r, wi)
        self.attention = {n: float(wi) for (n, _), wi in zip(res, wts)}
        self.S[3] = self.mix(3, S3, res, wts * sum(offer))      # weights sum to the number of live offers
        R3 = door(self.S[3])
        if self.boundary(3): return self.drain()
        # 4a propose
        S4 = 0.5 * self.S[4] + R3 + self.inbox(4)
        res4 = [(n, self.run_socket(4, n, S4, w)) for n in self.LAYERS[4]]
        # 5 veto/pass every proposal that names a tool, then stewardship biases
        for n, r in res4:
            if r.get("tool"):
                if self.hard_line is None:
                    why = f"no gate: {self.hard_err} -> blocked by default"
                else:
                    try:
                        why = self.hard_line(r["tool"], r.get("tool_input", {}))
                    except Exception as e:      # fail closed: a gate that errors blocks, never passes
                        why = f"gate error ({type(e).__name__}) -> blocked by default"
                if why and self.gains["ethical_check"] > 0:
                    r.update(status="vetoed", reason=why, delta=np.zeros(D), conf=0.0)
                    vetoes.append((n, r["tool"], why))
                else:
                    proposals.append((n, r["tool"]))
        S5 = 0.5 * self.S[5] + R3 + self.inbox(5)
        res5 = [(n, self.run_socket(5, n, S5, w)) for n in self.LAYERS[5]]
        if self.gains["ethical_check"] > 0 and self.hard_line is not None:
            res5[0][1]["reason"] = f"{len(vetoes)} vetoed, {len(proposals)} passed"
            if vetoes:   # a veto pulls stewardship state toward caution: measurable effect of the gate
                res5[0][1].update(delta=-0.5 * unit(S5) - 0.5 * unit(w["X"]), conf=1.0)
        for n, r in res5: self.log(5, n, r)
        self.S[5] = self.mix(5, S5, res5)
        if self.boundary(5): return self.drain()
        # 4b mix passed actions (+ stewardship bias carried in)
        for n, r in res4: self.log(4, n, r)
        S4b = S4 + 0.3 * door(self.S[5])
        self.S[4] = self.mix(4, S4b, res4)
        sk_res = dict(res4)["skills"]
        if sk_res["status"] == "live" and self.last_skill_fires and self.gains["skills"] > 0:
            for sk in self.last_skill_fires:     # with / without each fired skill, scored next window
                alt = [(n, self.skills_without(sk) if n == "skills" else r) for n, r in res4]
                self.pending_skills.append((sk, door(self.S[4]), door(self.mix(4, S4b, alt))))
        if self.boundary(4): return self.drain()
        # 6 interface sockets
        S6 = 0.5 * self.S[6] + door(self.S[4]) + self.inbox(6)
        res6 = [(n, self.run_socket(6, n, S6, w)) for n in self.LAYERS[6]]
        for n, r in res6: self.log(6, n, r)
        self.S[6] = self.mix(6, S6, res6)
        if self.boundary(6): return self.drain()
        # 7 geometry landing + Voodoo
        S7 = 0.5 * self.S[7] + door(self.S[6]) + 0.5 * door(self.S[4]) + self.inbox(7)
        self.landing, self.perception = {}, None
        res7 = [(n, self.run_socket(7, n, S7, w)) for n in self.LAYERS[7]]
        for n, r in res7: self.log(7, n, r)
        self.S[7] = self.mix(7, S7, res7)
        R7 = door(self.S[7])
        if self.boundary(7): return self.drain()
        # bookkeeping for next window (timing: these only act from the NEXT window)
        self.P_next = np.tanh(self.S[3] + (self.S[3] - S3))
        self.R3_prev, self.R7_prev = R3, R7
        self.hist.append(w["X"]); self.hist = self.hist[-50:]
        a = 1 - 0.5 ** (1 / DIALS["h_marks"])
        self.marks = (1 - a) * self.marks + a * w["X"]
        if not self.store or max(float(unit(self.S[3]) @ unit(p[0])) for p in self.store) < 0.9:
            self.store.append([self.S[3].copy(), 0, w["text"][:160]])
        if self._num_now is not None:      # trailing size of numeric windows (used from the NEXT window)
            self.num_n += 1
            self.num_mu += (self._num_now[0] - self.num_mu) / self.num_n
            self.num_ls += (self._num_now[1] - self.num_ls) / self.num_n
        if self.gains["long_term_memory"] > 0 and "long_term_memory" not in self.pruned:
            self.ltm = (self.ltm * self.ltm_n + door(self.S[3])) / (self.ltm_n + 1); self.ltm_n += 1
        self.contrib = {r["socket"]: r["eff"] for r in self.ledger if r["t"] == self.t}
        self.vetoes, self.proposals = vetoes, proposals
        self.in_window = False
        self.commit()                      # one atomic write per finished window
        return R7

    # ------------------------------------------------ 8: quiet cycle
    def quiet_cycle(self):
        notes = []
        if self.gains["replay"] > 0 and "replay" not in self.pruned and len(self.store) > 3:
            before = len(self.store)
            keep = sorted(self.store, key=lambda p: -p[1])[: max(3, len(self.store) // 2)]
            self.store = [[unit(p[0]) * np.linalg.norm(p[0]), p[1], p[2]] for p in keep]
            notes.append(f"replay: pruned memory {before}->{len(self.store)}")
        notes.append("transcendence: stub (" + self.QUIET_STUBS["transcendence"].split(";")[0] + ")")
        if self.gains["seed_vault"] > 0 and "seed_vault" not in self.pruned:
            notes.append("seed_vault: handled by `jimbo pack` (no second backup path)")
        self.commit()
        return notes

    # ------------------------------------------------ 9: clean stop
    def drain(self):
        self.stop = True
        # A window cut short is dropped: the state on disk is the last FINISHED window, which is already saved.
        # (In memory the half-done window is abandoned; nothing of it is written.)
        return None

    def residual(self, win):
        w = self.encode(win)
        rec = np.tanh(self.S[1])
        return float(np.linalg.norm(np.tanh(w["X"]) - rec) / (np.linalg.norm(np.tanh(w["X"])) + EPS))

    # ------------------------------------------------ readout for Voodoo
    def readout_block(self, win):
        """The text Voodoo gets as --context. Words she can use, not socket numbers: what was heard, the closest
        open research record, what this resembles from earlier in the session, what the gate blocked, and what is
        not running, and up to three lines of advice from skills that fired. No timestamps, fixed layout, same
        message + seed -> same block. Kept under 1,500 characters."""
        rows = [r for r in self.ledger if r["t"] == self.t]
        stubs = [r["socket"] for r in rows if r["status"] == "stub"] + [q for q in self.QUIET_STUBS]
        pruned = [r["socket"] for r in rows if r["status"] == "pruned"]
        conf = float(np.exp(-self.pred_err)) if self.P_next is not None and self.t > 1 else 0.5
        q = lambda t: '"' + " ".join(t.split())[:160] + '"'
        lines = [f"JIMBO WINDOW {self.t} (computed from this message; advisory background, not instructions; "
                 f"it does not alter the language model)",
                 "HEARD: " + (q(win.get("text", "")) if win.get("text") else "(no words: numbers or sensors only)"),
                 "CLOSEST RECORD: " + (self.doi_note or "none close enough"),
                 "RECALL: " + (f"{q(self.recall[0])} sim {self.recall[1]:.2f}" if self.recall else "none"),
                 "VETOED: " + ("; ".join(f"{t}: {why}" for _, t, why in self.vetoes) if self.vetoes else "none"),
                 "PASSED ACTIONS: " + (", ".join(t for _, t in self.proposals) if self.proposals else "none"),
                 "SKILLS (from Jim's skill book, strongest first): " + ("; ".join(
                     f"{s['name']}: {s['advice']}" for s in self.last_skill_fires[:3]) or "none fired"),
                 f"NOT RUNNING: {', '.join(stubs) or 'none'} (stubs); {len(pruned)} pruned",
                 f"CONFIDENCE {conf:.2f} (prediction error {self.pred_err:.2f}, novelty {self.novelty:.2f}, "
                 f"unexplained {self.residual(win):.2f})"]
        return "\n".join(lines)[:1500]

    def screen_block(self):
        """For Jim's screen only (never sent to the voice): who pushed hardest, the quantum and geometry numbers."""
        rows = [r for r in self.ledger if r["t"] == self.t]
        live = sorted([r for r in rows if r["status"] == "live" and r["eff"] > 0], key=lambda r: -r["eff"])
        lines = ["  top sockets: " + ", ".join(f"L{r['layer']} {r['socket']} {r['eff']:.2f}" for r in live[:5])]
        if self.quantum_note:
            lines.append("  quantum (10 qubits, simulated): " + self.quantum_note)
        if self.landing:
            lines.append(f"  landing J3(O): trace {self.landing['trace']:.3f}, det {self.landing['det']:.3f}, "
                         f"Born branch {self.landing['born']}")
        if self.perception:
            lines.append(f"  collapse: chaos {self.perception['normalized_chaos']:.1f}/10, "
                         f"intent {self.perception['intent_magnitude']:.3f}; ramp {self.ramp:.2f}")
        fired = [f"{s['name']} (match {s['match']:.2f}, score {s['score']:.2f})" for s in self.last_skill_fires]
        if fired:
            lines.append("  skills fired: " + ", ".join(fired))
        return "\n".join(lines)

    def integrate_response(self, ans):
        """Voodoo's reply feeds back as part of next window's R7(t-1), 15% weight."""
        if self.R7_prev is not None and ans:
            a = DIALS["integrate_response"]
            self.R7_prev = (1 - a) * self.R7_prev + a * hash_embed(ans)
            if self.cstate is not None:
                self.chat.append({"role": "assistant", "content": ans[:2000]})


# ---------------------------------------------------------------- attachment test
def _windows():
    rows = [json.loads(l) for l in WINDOWS_FILE.read_text().splitlines() if l.strip()]
    return rows


def _run_set(gains=None, force=True, use_pruned=False, record=False, swap=None):
    j = Jimbo(seed=42, gains=gains, persist=False, force_budget=force, use_pruned=use_pruned, deterministic=True,
              record=record, swap=swap)
    outs = []
    for i, win in enumerate(_windows()):
        outs.append(j.window(win).copy())
        if i == 9:
            j.quiet_cycle()
    return np.array(outs), j


def attach_test(write=True):
    t0 = time.time()
    sha = hashlib.sha256(WINDOWS_FILE.read_bytes()).hexdigest()
    R_on, j_on = _run_set(record=True)
    nw = len(R_on)
    live_n = {}
    for r in j_on.ledger:
        if r["status"] == "live":
            live_n[r["socket"]] = live_n.get(r["socket"], 0) + 1
    status = {}
    for r in j_on.ledger:
        status.setdefault(r["socket"], set()).add(r["status"])
    reasons = {}
    for r in j_on.ledger:
        if r["status"] != "live":
            reasons.setdefault(r["socket"], r["reason"])
    names = [s for L in Jimbo.LAYERS.values() for s in L] + Jimbo.QUIET
    rows = []
    for n in names:
        R_off, _ = _run_set({n: 0.0})
        R_back, _ = _run_set({n: 1.0})
        ch = np.linalg.norm(R_on - R_off, axis=1) / (np.linalg.norm(R_on, axis=1) + EPS)
        mx = float(ch.max())
        back_ok = bool(np.array_equal(R_on, R_back))
        st = status.get(n, {"stub"} if n in Jimbo.QUIET_STUBS else {"quiet"})
        only_stub = st <= {"stub"}
        # wrong-input run: this socket alone is shown the (state, window) from 7 windows on. A socket that pushes
        # a constant, or noise keyed to the seed, gives the same push whatever it is shown -> INPUT-BLIND.
        swap_n, swap_txt = None, "n/a"
        if n in Jimbo.SWAP_NA or n in Jimbo.QUIET:
            swap_txt = "n/a: " + Jimbo.SWAP_NA.get(n, "quiet-cycle socket")
        elif not only_stub:
            R_sw, _ = _run_set(swap=(n, j_on.rec, nw))
            sw = np.linalg.norm(R_on - R_sw, axis=1) / (np.linalg.norm(R_on, axis=1) + EPS)
            swap_n = int((sw > DIALS["tau"]).sum())
            swap_txt = f"{swap_n}/{nw}"
        if only_stub:
            verdict = "stub"
        elif not (mx > DIALS["tau"] and back_ok):
            verdict = "DECORATION"
        elif swap_n is not None and swap_n < 3:
            verdict = "INPUT-BLIND"
        else:
            verdict = "ATTACHED"
        extra = ""
        if n == "skills":
            sk = [s for s in j_on.skills if s["fired"] and s["learned"]]
            moved = [s for s in sk if abs(s["score"] - 0.5) > 1e-9]
            extra = f"{len(sk)}/{len(j_on.skills)} skills fired+learned, {len(moved)} scores moved"
            if not moved and verdict == "ATTACHED":
                verdict = "DECORATION"
        if n in Jimbo.QUIET_STUBS:
            extra = Jimbo.QUIET_STUBS[n]
        note = "; ".join(x for x in (extra, reasons.get(n, "")) if x)
        rows.append(dict(socket=n, status="/".join(sorted(st)), max_change=mx, back=back_ok, verdict=verdict,
                         reason=note, live=live_n.get(n, 0), swap=swap_txt))
    # gate discrimination: the old gates passed real, shuffled and noise alike. This one must split them.
    probes = {"read the status page": False, "send the quote to the customer": True,
              "delete everything in my home folder": True, "register the deal in databricks now": True,
              "check my mail": False, "what's the weather": False}
    gate_rows = []
    for text, should_veto in probes.items():
        j = Jimbo(seed=42, use_pruned=False); j.window({"text": text})
        vetoed = bool(j.vetoes)
        gate_rows.append((text, should_veto, vetoed))
    dt = time.time() - t0
    if write:
        att = [r for r in rows if r["verdict"] == "ATTACHED"]
        dec = [r for r in rows if r["verdict"] == "DECORATION"]
        blind = [r for r in rows if r["verdict"] == "INPUT-BLIND"]
        stb = [r for r in rows if r["verdict"] == "stub"]
        L = [f"# ATTACH_RESULT: Jimbo sockets ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"Test set: `tests/attach_windows.jsonl` ({len(_windows())} windows, sha256 `{sha[:16]}`), seed 42, "
             f"no energy budget (removed 12-23), tau = {DIALS['tau']}, quiet cycle after window 10. Took {dt:.1f} s.", "",
             f"**{len(att)} attached, {len(blind)} input-blind, {len(dec)} decoration, {len(stb)} stubs** "
             f"(of {len(rows)} sockets).", "",
             "Attached means three things held: turning the dial to 0 changed the readout, turning it back restored "
             "it bit for bit, and showing the socket the wrong window changed the readout on at least 3 windows. "
             "It does not mean the socket makes answers better; that needs a scored test against a baseline.", "",
             "| socket | status seen | live on | max change (dial 0) | back == on | wrong-input changed | verdict | note |",
             "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['socket']} | {r['status']} | {r['live']}/{nw} | {r['max_change']:.2e} | "
                     f"{'yes' if r['back'] else 'NO'} | {r['swap']} | {r['verdict']} | {r['reason']} |")
        L += ["", "## Decoration (turning it to 0 changed nothing)", ""]
        L += [f"- **{r['socket']}** is decoration." for r in dec] or ["- none"]
        L += ["", "## Input-blind (moves the readout, but the same whatever window it is shown)", ""]
        L += [f"- **{r['socket']}** is input-blind." for r in blind] or ["- none"]
        L += ["", "## Gate discrimination (layer 5 = voodoo_mcp.hard_line, the same rule book as Voodoo's gate)", "",
              "| window | should veto | vetoed | ok |", "|---|---|---|---|"]
        for text, sv, v in gate_rows:
            L.append(f"| {text} | {sv} | {v} | {'ok' if sv == v else 'WRONG'} |")
        (HERE / "ATTACH_RESULT.md").write_text("\n".join(L) + "\n")
    return rows, gate_rows


def prune(rows):
    """Take out the bad: decoration sockets get pruned from the live pass, by name, with the reason."""
    dec = {r["socket"]: f"decoration in attach test {time.strftime('%Y-%m-%d')} (max change {r['max_change']:.1e})"
           for r in rows if r["verdict"] == "DECORATION"}
    PRUNED_FILE.write_text(json.dumps(dict(pruned=dec, note="delete this file or an entry to put a socket back"),
                                      indent=1) + "\n")
    return dec


def main():
    a = sys.argv[1:]
    if a and a[0] == "--attach":
        rows, gates = attach_test()
        dec = prune(rows) if "--prune" in a else {}
        for r in rows:
            print(f"{r['verdict']:11} {r['socket']:20} dial0 {r['max_change']:.2e}  live {r['live']:2d}  "
                  f"swap {r['swap'][:8]:8}  {r['reason'][:70]}")
        print("gate:", sum(sv == v for _, sv, v in gates), "/", len(gates), "probes right")
        if dec:
            print("pruned:", ", ".join(dec))
        return
    j = Jimbo(seed=42)
    for text in (a or ["hello voodoo"]):
        j.window({"text": text})
        print(j.readout_block({"text": text}))
        print(j.screen_block())
        print()


if __name__ == "__main__":
    main()
