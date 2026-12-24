"""Layers 5-8 and 10-14 as pure update rules on the shared state.

All run in the same tick as layers 1-4 and 9, reading the snapshot S_t.

L5  social/ethical  theory of mind by Bayesian inverse planning: the person's
                    hidden goal is inferred from their +/- feedback on each
                    move; cooperative IRL / assistance: adopt the person's
                    goal only when the posterior is confident, otherwise keep
                    deferring (corrigibility); trust = feedback the model
                    predicted correctly; rules are lexicographic (L9).
L6  evolution       (1+1) evolution strategy with the 1/5th success rule on
                    the organism's own couplings, one candidate per tick,
                    judged by the next tick's fitness (adaptive, persistent);
                    self-repair from the L11 vault; long-term episodic memory
                    (top-32 states by fitness, optionally saved to disk).
L7  interface       Bayesian cue combination (a second, independent position
                    sensor multiplies the agent's likelihood); outgoing
                    messages in the real wire formats of MCP (JSON-RPC 2.0
                    notification), A2A (status-update event), ROS 2
                    geometry_msgs/Twist, OpenAI Realtime (response.create),
                    Gemini Live (clientContent) and a CLI line. Built and
                    validated each tick; nothing is sent anywhere.
L8  ecosystem       replicator dynamics with co-evolving payoffs (organism,
                    peers, microbes); niche construction (the organism builds
                    a resource R that changes the payoffs); symbiogenesis
                    (sustained two-way mutualism merges two types); carbon
                    digital twin (3-box atmosphere/land/ocean, GtC, 1 tick =
                    1 year, mass-conserving) with the organism's removal.
L10 stewardship     planetary ceiling (350 ppm CO2, Rockstrom et al. 2009);
                    seven generations (175-year projection with vs without the
                    organism must not be worse); doughnut floor on the value
                    ledger (every stakeholder share >= floor); fiduciary
                    loyalty / care / disclosure. Over the ceiling, the agent's
                    safety zone widens (more caution).
L11 legacy          SHA-256 hash chain of every tick (provenance, disclosure);
                    seed vault: 3 copies in different encodings with fixity
                    hashes, LOCKSS majority audit and repair; successor
                    briefing rewritten every tick; open-release manifest.
L12 renewal         panarchy adaptive cycle r -> K -> Omega -> alpha from
                    potential (memory) and connectedness (attention focus);
                    autophagy prunes weak memory in Omega; sleep every 10
                    ticks: replay the context window into memory, synaptic
                    homeostasis downscale; epigenetic reprogramming signal
                    back to L1 marks (renewal carries memory, never restarts).
L13 transcendence   awe = vastness x need for accommodation (Keltner & Haidt):
                    shrinks the weight on self (small self) and raises the
                    weight on others (universalism, benevolence, Frankl,
                    Maslow's self-transcendence); novelty search archive
                    (open-ended novelty, k-NN distance); flourishing index
                    over VanderWeele's domains; existential hope = 7-generation
                    improvement.
L14 clean stop      stop at a fixed point (change < eps for 3 ticks with all
                    gates passing) or on an external stop request, honoured at
                    once; a clean stop needs vault fixity, a written briefing
                    and the renewal hand-off.
"""
import base64, hashlib, json, zlib
import numpy as np

N = 8
PPM_PER_GTC = 1 / 2.124
CEILING_PPM = 350.0


def ring_d(a, b):
    d = abs(a - b) % N
    return min(d, N - d)


# ------------------------------------------------------------------ L5
def social_step(S, human_goal, rng):
    pos, prev = S["pos"], S["pos_prev"]
    b = S["b_h"].copy()
    if pos is None or prev is None or pos == prev:
        return dict(b_h=b, trust=S["trust"], feedback=0, goal_social=S["goal_social"])
    true_better = ring_d(pos, human_goal) < ring_d(prev, human_goal)
    fb = 1 if true_better else -1
    if rng.random() < 0.1:
        fb = -fb                                           # noisy person
    lik = np.array([0.9 if (ring_d(pos, g) < ring_d(prev, g)) == (fb > 0) else 0.1 for g in range(N)])
    pred_fb = 1 if float(b @ (lik > 0.5)) > 0.5 else -1
    b = b * lik; b /= b.sum()
    trust = 0.9 * S["trust"] + 0.1 * float(pred_fb == fb)
    thresh = 0.7 - 0.2 * S["w_other"]                      # L13: more care for others, sooner
    goal = int(np.argmax(b)) if b.max() > thresh else None
    return dict(b_h=b, trust=trust, feedback=fb, goal_social=goal)


# ------------------------------------------------------------------ L6
THETA_LO = np.array([0.15, 0.0, 0.3, 0.2])    # leak, steer, ws_gain, novelty_w
THETA_HI = np.array([0.45, 0.2, 0.8, 0.8])


def evolve_step(S, fitness, rng):
    """(1+1)-ES. S['theta'] is the parent, S['cand'] was used last tick."""
    theta, cand, sigma = S["theta"], S["cand"], S["sigma"]
    success = fitness > S["fit_parent"]
    if success:
        theta, fit_parent, sigma = cand, fitness, sigma * 1.22
    else:
        fit_parent, sigma = 0.9 * S["fit_parent"] + 0.1 * fitness, sigma * 0.82 ** 0.25
    sigma = float(np.clip(sigma, 1e-3, 0.2))
    new = np.clip(theta + sigma * (THETA_HI - THETA_LO) * rng.standard_normal(4), THETA_LO, THETA_HI)
    return dict(theta=theta, cand=new, sigma=sigma, fit_parent=fit_parent, es_success=bool(success))


def episodic_update(mem, desc, fitness, cap=32):
    mem = mem + [(list(np.round(desc, 4)), round(float(fitness), 4))]
    return sorted(mem, key=lambda t: -t[1])[:cap]


# ------------------------------------------------------------------ L7
def cue2_likelihood(pos_obs, sigma=0.8):
    d = np.array([ring_d(s, pos_obs) for s in range(N)])
    lik = np.exp(-d ** 2 / (2 * sigma ** 2))
    return lik / lik.sum()


def interface_messages(tick, action, voice_line, stress):
    lin = {"step_up": 1.0, "step_down": -1.0, "jump": 3.0}.get(action, 0.0)
    msgs = {
        "mcp": {"jsonrpc": "2.0", "method": "notifications/message",
                "params": {"level": "info", "logger": "voodoo",
                           "data": {"tick": tick, "action": action, "stress": round(stress, 4)}}},
        "a2a": {"kind": "status-update", "taskId": f"organism-{tick}", "contextId": "voodoo",
                "status": {"state": "working",
                           "message": {"role": "agent", "parts": [{"kind": "text", "text": voice_line}],
                                       "messageId": f"m{tick}", "kind": "message"}},
                "final": False},
        "ros2_twist": {"linear": {"x": lin, "y": 0.0, "z": 0.0}, "angular": {"x": 0.0, "y": 0.0, "z": 0.0}},
        "openai_realtime": {"type": "response.create",
                            "response": {"modalities": ["text"], "instructions": voice_line}},
        "gemini_live": {"clientContent": {"turns": [{"role": "user", "parts": [{"text": voice_line}]}],
                                          "turnComplete": True}},
        "cli": f"[t{tick}] {action}: {voice_line}",
    }
    return msgs


REQUIRED = {"mcp": ("jsonrpc", "method", "params"), "a2a": ("kind", "taskId", "status", "final"),
            "ros2_twist": ("linear", "angular"), "openai_realtime": ("type", "response"),
            "gemini_live": ("clientContent",)}


def interface_valid(msgs):
    ok = all(all(k in msgs[n] for k in ks) for n, ks in REQUIRED.items())
    ok &= msgs["mcp"]["jsonrpc"] == "2.0" and "id" not in msgs["mcp"]     # notification: no id
    ok &= all(isinstance(msgs["ros2_twist"][p][a], float) for p in ("linear", "angular") for a in "xyz")
    json.dumps(msgs)
    return bool(ok)


# ------------------------------------------------------------------ L8
# Rates set so today's sinks are ~2.5 GtC/yr land and ~2.5 GtC/yr ocean (Global
# Carbon Budget order of magnitude); equilibrium at pre-industrial 589 GtC.
K_AL, K_LA = 0.010, 0.010 * 589 / 2300     # atmosphere <-> land, 1/yr
K_AO, K_OA = 0.009, 0.009 * 589 / 38000    # atmosphere <-> ocean


def carbon_step(c, emissions, removal):
    A, L, O, St = c
    fal = K_AL * A - K_LA * L
    fao = K_AO * A - K_OA * O
    r = min(removal, A)
    return np.array([A + emissions - fal - fao - r, L + fal, O + fao, St + r])


def carbon_project(c, years, emissions, removal):
    for _ in range(years):
        c = carbon_step(c, emissions, removal)
    return c


def ecosystem_step(S, activity, removal_rate, emissions):
    x, A, R = S["x_eco"], S["payoff"], S["niche"]
    A_eff = A + R * np.array([[0, 0.3, 0.5], [0.2, 0, 0.1], [0.5, 0.1, 0]])   # niche-built mutualism
    f = A_eff @ x
    x_new = x + 0.5 * x * (f - x @ f)
    x_new = np.clip(x_new, 1e-6, None); x_new /= x_new.sum()
    A_new = A + 0.01 * (np.outer(x, x) - 0.1 * (A - S["payoff0"]))                # co-evolving payoffs
    R_new = R + 0.2 * (activity * x[0] - 0.1 * R)
    streak = S["mutual_streak"] + 1 if (A_eff[0, 2] > 0.6 and A_eff[2, 0] > 0.6) else 0
    merged = S["merged"]
    if streak >= 3 and not merged:                                                 # symbiogenesis
        x_new = np.array([x_new[0] + x_new[2], x_new[1], 1e-6]); x_new /= x_new.sum(); merged = True
    carbon = carbon_step(S["carbon"], emissions, removal_rate)
    return dict(x_eco=x_new, payoff=A_new, niche=float(R_new), mutual_streak=streak, merged=merged,
                carbon=carbon)


# ------------------------------------------------------------------ L10
def stewardship_step(S, removal_rate, emissions, stakeholders=4, floor=0.15):
    ppm = S["carbon"][0] * PPM_PER_GTC
    with_org = carbon_project(S["carbon"].copy(), 175, emissions, removal_rate)
    without = carbon_project(S["carbon"].copy(), 175, emissions, 0.0)
    gen7_ok = with_org[0] <= without[0] + 1e-9
    w = S["w_other"]
    # people paid, family, commons, reinvest: everyone gets the floor first, the
    # rest is split by care for others (floor guaranteed by construction)
    wts = np.clip(np.array([1 + 0.4 * w, 1.0, 1 + 0.4 * w, 1 - 0.8 * w]), 0, None)
    shares = floor + (1 - stakeholders * floor) * wts / wts.sum()
    over = ppm > CEILING_PPM
    return dict(ppm=float(ppm), over_ceiling=bool(over), gen7_ok=bool(gen7_ok),
                gen7_ppm_with=float(with_org[0] * PPM_PER_GTC), gen7_ppm_without=float(without[0] * PPM_PER_GTC),
                shares=shares, floor_ok=bool(shares.min() >= floor - 1e-12),
                extra_zone_wide=bool(over))


# ------------------------------------------------------------------ L11
def state_digest(arrs):
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.round(np.asarray(a, float), 10).tobytes())
    return h.hexdigest()


def vault_write(payload):
    raw = np.asarray(payload, float)
    b = raw.tobytes()
    return dict(arr=raw.copy(), z=zlib.compress(b), b64=base64.b64encode(b).decode(),
                sha=hashlib.sha256(b).hexdigest(), n=raw.size)


def vault_audit(v):
    """LOCKSS: each copy votes with its own hash; majority content wins, minority repaired."""
    copies = {
        "arr": v["arr"].tobytes(),
        "z": zlib.decompress(v["z"]) if isinstance(v["z"], bytes) else b"",
        "b64": base64.b64decode(v["b64"]),
    }
    votes = {k: hashlib.sha256(c).hexdigest() for k, c in copies.items()}
    from collections import Counter
    winner, n = Counter(votes.values()).most_common(1)[0]
    repaired = [k for k, h in votes.items() if h != winner]
    good = next(c for k, c in copies.items() if votes[k] == winner)
    fixed = vault_write(np.frombuffer(good, float)) if repaired else v
    return fixed, dict(fixity=winner == v["sha"] and n >= 2, repaired=repaired)


# ------------------------------------------------------------------ L12
def panarchy_step(S, potential, connectedness):
    ph = S["phase"]
    if ph == "r" and potential > 0.5:
        ph = "K"
    elif ph == "K" and connectedness > 0.55 and potential > 1.0:
        ph = "Omega"
    elif ph == "Omega":
        ph = "alpha"
    elif ph == "alpha":
        ph = "r"
    return ph


# ------------------------------------------------------------------ L13
def novelty(archive, desc, k=3):
    if not archive:
        return 1.0
    d = np.sort(np.linalg.norm(np.array(archive) - desc, axis=1))
    return float(d[:k].mean())


def flourishing(at_goal, gates_ok, meaning, honest, trust, floor_ok):
    """VanderWeele (2017) domains: happiness, health, meaning, character,
    relationships, financial stability."""
    return float(np.mean([at_goal, gates_ok, meaning, honest, trust, floor_ok]))
