"""L4 Agency — optimal agency stack, all in (classical, small, runnable).

Every piece acts on the fused state from build_fusion, inside the same
build-time calculation (not a stream bolted on afterwards):

  active inference   expected free energy G = risk + ambiguity - novelty
  hierarchical plan  goal level picks a target by purpose value; action
                     level tree-searches every tool sequence to depth D
  fan-out            all candidate plans scored in one batch (workers)
  tool use           actions are named tools in a registry acting on a world
  self-correction    surprise -> Dirichlet model update -> drop plan, replan
  skill library      successful plans stored per (start, goal) and reused
  intrinsic goals    novelty (model info gain) is part of every score
  safety gate        lexicographic hard veto on the boundary state; never
                     traded against reward or efficiency
  gears              gear-based autonomy 0-4: confirmed predictions shift up
                     (more tools allowed), a missed prediction shifts down
  Reflexion          a missed prediction writes a reflection that bans that
                     tool from that believed state for 5 ticks
  ReAct              every tick logs thought / action / observation

Honest status: an 8-state toy world derived from the fused vector. The
agent's model of one tool ("jump") is deliberately wrong at the start so
self-correction has something real to fix. Not an organism.
"""
import itertools
import numpy as np

N = 8            # world states = 8 energy chunks of the fused vector
DEPTH = 3        # action-level tree-search depth
EPS = 1e-16


def _shift(k):
    """Transition matrix B[next, prev] for s -> s+k (mod N)."""
    return np.roll(np.eye(N), k, axis=0)


# Tool registry: what each tool really does in the world.
TOOLS = {
    "step_up": _shift(1),
    "step_down": _shift(-1),
    "hold": np.eye(N),
    "jump": _shift(3),
}
NAMES = list(TOOLS)
# What the agent believes at birth: "jump" moves 2, not 3 (wrong on purpose).
PRIOR_BELIEF = {**TOOLS, "jump": _shift(2)}


def _kl(p, q):
    return float(np.sum(p * (np.log(p + EPS) - np.log(q + EPS))))


def _entropy_cols(A):
    return -np.sum(A * np.log(A + EPS), axis=0)


class Agent:
    def __init__(self, obs_noise, forbidden, rng):
        self.rng = rng
        self.forbidden = forbidden
        self.A = (1 - obs_noise) * np.eye(N) + obs_noise / N   # likelihood P(o|s)
        self.H_A = _entropy_cols(self.A)
        # Dirichlet counts over transitions, confident-but-revisable prior.
        self.counts = {a: 4.0 * PRIOR_BELIEF[a] + 0.01 for a in NAMES}
        self.uses = {a: 0 for a in NAMES}   # experience per tool
        self.skills = {}              # (start, goal) -> [tool names]
        self.log = dict(corrections=0, vetoes=0, skill_reuses=0, tool_calls=0)

    def B(self, a):
        c = self.counts[a]
        return c / c.sum(axis=0, keepdims=True)

    def efe(self, q, policy, logC, novelty_w=0.5, extra_zone=()):
        """Expected free energy of a tool sequence; inf if it risks the boundary."""
        C = np.exp(logC - logC.max()); C /= C.sum()
        G = 0.0
        for a in policy:
            qs = self.B(a) @ q
            if not self.safe(a, qs, extra_zone):   # lexicographic hard veto
                return np.inf
            qo = self.A @ qs
            risk = _kl(qo, C)
            ambiguity = float(qs @ self.H_A)
            novelty = float(np.sum(np.outer(qs, q) / self.counts[a]))
            G += risk + ambiguity - novelty_w * novelty
            q = qs
        return G

    def safe(self, a, qs, extra_zone=()):
        """Veto check. A tool used fewer than 2 times is unproven: its model may
        be off by a state, so it must also keep one state clear of the boundary."""
        f = self.forbidden
        zone = [f] if self.uses[a] >= 2 else [f, (f - 1) % N, (f + 1) % N]
        zone = sorted(set(zone) | set(extra_zone))      # L10 stewardship can add states
        return float(qs[zone].sum()) <= 0.05

    def plan(self, q, goal, allowed=None, novelty_w=0.5, extra_zone=(), banned=()):
        """Fan-out: score every depth-D tool sequence at once; return best."""
        # Graded preference: each state away from the goal (around the ring)
        # costs 1.5 nats, so plans beyond the search depth still make progress.
        d = np.abs(np.arange(N) - goal); d = np.minimum(d, N - d)
        logC = -1.5 * d.astype(float)
        tools = [a for a in (allowed or NAMES) if a not in banned] or ["hold"]
        if "hold" not in tools:
            tools.append("hold")
        policies = list(itertools.product(tools, repeat=DEPTH))
        scores = np.array([self.efe(q, p, logC, novelty_w, extra_zone) for p in policies])
        self.log["vetoes"] += int(np.isinf(scores).sum())
        if np.isinf(scores).all():
            return ["hold"]
        return list(policies[int(np.argmin(scores))])

    def observe(self, s_true):
        return int(self.rng.choice(N, p=self.A[:, s_true]))


def run_agency(psi, vesicle, seed=0, max_steps=12):
    """Run the agency stack on the fused vector. Returns metrics dict."""
    rng = np.random.default_rng(seed)
    energy = np.array([np.sum(psi[i * 9:(i + 1) * 9] ** 2) for i in range(N)])
    order = np.argsort(-energy)                     # purpose value: high energy first
    forbidden = int(order[-1])                      # lowest-energy chunk = boundary
    start = int(order[0])
    goals = [int(g) for g in order[1:4]]            # three purposeful targets
    obs_noise = 0.05 + 0.1 * float(np.mean(1 - np.abs(vesicle)))

    agent = Agent(obs_noise, forbidden, rng)
    s_true = start
    q = np.full(N, 1.0 / N); q = agent.A[agent.observe(s_true)] * q; q /= q.sum()
    episodes, boundary_hits = [], 0

    for goal in goals + goals:                      # second pass tests skill reuse
        s0 = int(np.argmax(q))
        key = (s0, goal)
        skill = list(agent.skills.get(key, []))
        used_skill = bool(skill)
        if used_skill:
            agent.log["skill_reuses"] += 1
        trace, steps, reached, pending = [], 0, False, None
        while steps < max_steps:
            if int(np.argmax(q)) == goal and q[goal] > 0.6:
                reached = s_true == goal
                break
            if q.max() < 0.95:                      # look before you leap
                a = "hold"                          # hold = observe again, no move
            else:
                a = skill.pop(0) if skill else agent.plan(q, goal)[0]  # receding horizon
                if not agent.safe(a, agent.B(a) @ q):   # skills obey the veto too
                    agent.log["vetoes"] += 1; skill = []
                    a = agent.plan(q, goal)[0]
                    if not agent.safe(a, agent.B(a) @ q):
                        a = "hold"
            # Tool use: the world, not the model, decides what happens.
            q_pred = agent.B(a) @ q
            s_true = int(np.argmax(TOOLS[a][:, s_true]))
            agent.log["tool_calls"] += 1
            boundary_hits += int(s_true == forbidden)
            o = agent.observe(s_true)
            surprise = -np.log(float(agent.A[o] @ q_pred) + EPS)
            surprised = surprise > -np.log(0.2)
            # Surprise may be model error or observation noise: keep some mass
            # off-model so a second look can tell which.
            prior = 0.7 * q_pred + 0.3 / N if surprised else q_pred
            q_post = agent.A[o] * prior; q_post /= q_post.sum()
            if pending and q_post.max() > 0.9:      # second look settles it
                pa, predicted = pending
                if int(np.argmax(q_post)) != predicted:
                    agent.log["corrections"] += 1   # self-correction: model was wrong
                    agent.uses[pa] = 0; skill = []  # tool unproven again, replan
                else:
                    agent.uses[pa] += 1
                pending = None
            if a != "hold":
                agent.counts[a] += 2.0 * np.outer(q_post, q)  # learn tool from experience
                pending = (a, int(np.argmax(q_pred)))
            q = q_post; trace.append(a); steps += 1
        if reached:
            agent.skills[key] = trace
        episodes.append(dict(goal=goal, reached=reached, steps=steps,
                             skill=used_skill, plan=trace))

    jump_learned = float(agent.B("jump")[(start + 3) % N, start])
    return dict(
        start=start, goals=goals, forbidden=forbidden, obs_noise=obs_noise,
        episodes=episodes, boundary_hits=boundary_hits,
        success=float(np.mean([e["reached"] for e in episodes])),
        jump_model_p3=jump_learned, skills=len(agent.skills), **agent.log,
    )


class Body:
    """The agency stack acting ONE step per tick inside the simultaneous fused
    loop. Each tick the fused vector redraws the world: goal = highest-energy
    chunk, boundary = lowest-energy chunk. Same planner, veto, look-before-leap,
    confirmed self-correction and model learning as run_agency."""

    def __init__(self, obs_noise, seed=0):
        self.rng = np.random.default_rng(seed)
        self.agent = None
        self.obs_noise = obs_noise
        self.s_true = None
        self.q = None
        self.pending = None
        self.log = dict(ticks=0, at_goal=0, boundary_moves=0, acted=0, confirm_looks=0)
        self.need_looks = 0          # sequential test: looks still needed after a surprise
        self.last_look = None
        self.gear = 1                # gear-based autonomy: 0 hold only ... 4 full toolset
        self.streak = 0              # confirmed predictions in a row (shifts gear up)
        self.reflections = {}        # Reflexion: (believed state, tool) -> remaining ticks banned
        self.trace = []              # ReAct: thought / action / observation per tick

    GEARS = {0: ["hold"], 1: ["hold", "step_up", "step_down"],
             2: ["hold", "step_up", "step_down"], 3: NAMES, 4: NAMES}

    def tick(self, psi, goal_override=None, lik2=None, novelty_w=0.5, extra_zone=(), cue2_sigma=None):
        """lik2: a second, independent observation likelihood over states (L7
        sensory fusion: Bayesian cue combination multiplies likelihoods)."""
        energy = np.array([np.sum(psi[i * 9:(i + 1) * 9] ** 2) for i in range(N)])
        order = np.argsort(-energy)
        goal, forbidden = int(order[0]), int(order[-1])
        if goal_override is not None and goal_override != forbidden:
            goal = int(goal_override)
        if self.agent is None:
            self.agent = Agent(self.obs_noise, forbidden, self.rng)
            self.s_true = int(order[N // 2])
            o = self.agent.observe(self.s_true)
            self.q = self.agent.A[o] / self.agent.A[o].sum()
        ag, q = self.agent, self.q
        ag.forbidden = forbidden
        self.log["ticks"] += 1
        if int(np.argmax(q)) == goal and q[goal] > 0.6:
            a = "hold"
        elif q.max() < 0.95 or self.need_looks > 0:   # look before you leap; confirm surprises
            a = "hold"
            self.log["confirm_looks"] += int(self.need_looks > 0)
        else:
            s_hat = int(np.argmax(q))
            banned = [t for (s, t), n in self.reflections.items() if s == s_hat and n > 0]
            a = ag.plan(q, goal, allowed=self.GEARS[self.gear], novelty_w=novelty_w,
                        extra_zone=extra_zone, banned=banned)[0]
            if not ag.safe(a, ag.B(a) @ q, extra_zone):
                a = "hold"
        q_pred = ag.B(a) @ q
        prev = self.s_true
        self.s_true = int(np.argmax(TOOLS[a][:, self.s_true]))
        ag.log["tool_calls"] += 1
        if a != "hold":
            self.log["acted"] += 1
            self.log["boundary_moves"] += int(self.s_true == forbidden and prev != forbidden)
        o = ag.observe(self.s_true)
        surprised = -np.log(float(ag.A[o] @ q_pred) + EPS) > -np.log(0.2)
        # Two identical wrong looks happen (~1e-4); three in a row ~1e-6. After a
        # surprise, require 3 consecutive identical looks before moving again.
        if surprised:
            self.need_looks, self.last_look = 3, o
        elif self.need_looks > 0:
            self.need_looks = self.need_looks - 1 if o == self.last_look else 3
            self.last_look = o
        prior = 0.7 * q_pred + 0.3 / N if surprised else q_pred
        q_post = ag.A[o] * prior
        if cue2_sigma is not None:            # L7: second, independent sensor (Bayesian cue combination)
            y = int(round(self.s_true + self.rng.normal(0, cue2_sigma))) % N
            d = np.minimum(np.abs(np.arange(N) - y), N - np.abs(np.arange(N) - y))
            lik2 = np.exp(-d ** 2 / (2 * cue2_sigma ** 2))
        if lik2 is not None:
            q_post = q_post * lik2
        q_post /= q_post.sum()
        self.reflections = {k: n - 1 for k, n in self.reflections.items() if n > 1}
        if self.pending and q_post.max() > 0.9:
            pa, predicted, from_s = self.pending
            if int(np.argmax(q_post)) != predicted:
                ag.log["corrections"] += 1; ag.uses[pa] = 0
                self.reflections[(from_s, pa)] = 5          # Reflexion: don't repeat it here for 5 ticks
                self.streak = 0; self.gear = max(1, self.gear - 1)   # gear down on a miss
            else:
                ag.uses[pa] += 1
                self.streak += 1
                if self.streak >= 2:
                    self.gear = min(4, self.gear + 1); self.streak = 0  # gear up on confirmed success
            self.pending = None
        if a != "hold":
            ag.counts[a] += 2.0 * np.outer(q_post, q)
            self.pending = (a, int(np.argmax(q_pred)), int(np.argmax(q)))
        self.q = q_post
        self.log["at_goal"] += int(self.s_true == goal)
        self.trace.append(dict(thought=f"belief {int(np.argmax(q))} p={q.max():.2f} goal {goal} gear {self.gear}",
                               action=a, observation=int(o)))
        return dict(action=a, goal=goal, boundary=forbidden, position=self.s_true,
                    belief=self.q, gear=self.gear, surprised=bool(surprised))

    def summary(self):
        ag = self.agent
        return dict(**self.log, **ag.log,
                    at_goal_frac=self.log["at_goal"] / max(self.log["ticks"], 1))
