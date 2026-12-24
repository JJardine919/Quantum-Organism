"""L3 integration: the math, as pure update rules on the shared state.

Every function reads the snapshot S (tick t) and returns new values for tick
t+1. Weights that learn are part of the state, like everything else.

  cross-modal binding   each modality -> 16D key by a fixed projection
  attention gating      softmax(query . key / sqrt d + salience) / T
  global workspace      modalities compete; the winner's content is broadcast
                        (ignition when one modality takes > 0.4 of attention)
  D-Wave QUBO gate      Jim's qubo_feature_gate (dwave_collapse.py, Zenodo
                        21712743) on the workspace, local simulated annealer
  prediction (V-JEPA 2) JEPA objective: predict the next latent, not the input;
                        predictor trained online (normalised LMS)
  DreamerV3             RSSM-style recurrent world model on symlog targets,
                        decoder trained online, 3-step imagination rollouts
                        (predicted stress goes to L1, imagined fitness to L6)
  Titans memory         M <- (1 - alpha) M + S,  S <- eta S - theta grad,
                        grad of ||M k - v||^2, alpha gated by surprise
  ATLAS                 Omega rule: memory fitted to a sliding window of the
                        last c key/value pairs, polynomial features [k, k*k]
  gated delta rule      S <- a S (I - b k k^T) + b v k^T
  context window        last 8 key/value pairs
  feedback calibration  attention temperature T follows prediction error vs
                        its running mean (overconfident -> softer attention)
  semantics, languages  character-trigram hashing over NFKC Unicode: works for
                        every script; script mix reported. No translation model
                        (SeamlessM4T is not here).
  DOIs                  Jim's 143 Zenodo titles embedded the same way; the
                        workspace + message query them each tick; restricted
                        records give their title only (gated).
  business context      Lattice24 mission line, embedded once.

These are the core update rules of the named methods at toy size, not the
trained models.
"""
import hashlib, json, os, unicodedata
from pathlib import Path
import numpy as np

D = 16
E = 64
HERE = Path(__file__).resolve().parent
BUSINESS = ("Lattice24: pull as much carbon out as possible, pay the people who should be "
            "paid, leave family safe, release Voodoo free once funded.")
MODS = ("genome", "light", "brain", "voice", "knowledge", "memory")


def symlog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def symexp(x):
    return np.sign(x) * np.expm1(np.abs(x))


def hash_embed(text, dim=E):
    t = unicodedata.normalize("NFKC", text).lower()
    t = f"  {t}  "
    v = np.zeros(dim)
    for i in range(len(t) - 2):
        h = hashlib.blake2b(t[i:i + 3].encode(), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        v[idx] += 1.0 if h[4] & 1 else -1.0
    n = np.linalg.norm(v)
    return v / n if n else v


def script_mix(text):
    c = {}
    for ch in text:
        if ch.isalpha():
            s = unicodedata.name(ch, "UNKNOWN").split()[0]
            c[s] = c.get(s, 0) + 1
    tot = sum(c.values()) or 1
    return {k: round(v / tot, 3) for k, v in sorted(c.items(), key=lambda kv: -kv[1])}


class DOIIndex:
    def __init__(self, path=HERE / "dois.json"):
        self.recs = json.loads(Path(path).read_text()) if Path(path).exists() else []
        self.emb = np.array([hash_embed(r["title"]) for r in self.recs]) if self.recs else np.zeros((0, E))

    def query(self, q, k=3):
        if not len(self.recs):
            return np.zeros(E), []
        s = self.emb @ q
        top = np.argsort(-s)[:k]
        hits = [dict(doi=self.recs[i]["doi"], title=self.recs[i]["title"][:80],
                     gated=self.recs[i]["access"] != "open", score=float(s[i])) for i in top]
        return self.emb[top].mean(0), hits


def softmax(x):
    e = np.exp(x - x.max()); return e / e.sum()


def init_params(rng, mod_dims):
    def mat(r, c, scale=1.0):
        return rng.standard_normal((r, c)) * scale / np.sqrt(c)
    Wh = rng.standard_normal((D, D)); Wh *= 0.9 / max(abs(np.linalg.eigvals(Wh)))
    return dict(Wm={m: mat(D, n) for m, n in mod_dims.items()}, Wk=mat(D, D), Wv=mat(D, D),
                Wq=mat(E, D), Wh=Wh, Wo=mat(D, D, 0.5), Wa=mat(D, 4, 0.5))


def init_state():
    return dict(ws=np.zeros(D), ws_prev=np.zeros(D), mods=np.zeros((len(MODS), D)),
                att=np.full(len(MODS), 1 / len(MODS)), T=1.0, err_avg=0.05, jepa_err=0.0,
                Pj=np.eye(D) * 0.5, h=np.zeros(D), h_prev=np.zeros(D), Dec=np.zeros((D, D)),
                w_stress=np.zeros(D), b_stress=0.3, pred_stress=0.3, imag_fit=0.0,
                M=np.zeros((D, D)), Smom=np.zeros((D, D)), surprise=0.0,
                M2=np.zeros((D, 2 * D)), Sgd=np.zeros((D, D)),
                ctxK=np.zeros((8, D)), ctxV=np.zeros((8, D)), qbits=np.zeros(D), qenergy=0.0)


def _unit(x):
    n = np.linalg.norm(x); return x / n if n > 1e-12 else x


def phi(k):
    return np.concatenate([k, k * k])


def memory_read(S, P):
    q = _unit(P["Wk"] @ S["ws"])
    return (S["M"] @ q + S["M2"] @ phi(q) + S["Sgd"] @ q) / 3.0


def mind_step(S, P, raw, action_idx, stress, qubo_gate, ws_gain=0.6):
    """raw: modality name -> input vector for this tick (from S). Returns new L3 state + metrics."""
    keys = np.array([np.tanh(P["Wm"][m] @ raw[m]) for m in MODS])
    sal = np.linalg.norm(keys - S["mods"], axis=1)
    score = keys @ S["ws"] / np.sqrt(D) + 2.0 * sal
    att = softmax(score / S["T"])
    ignition = bool(att.max() > 0.4)
    content = att @ keys
    lam = ws_gain if ignition else 0.5 * ws_gain
    ws_raw = (1 - lam) * S["ws"] + lam * content
    ws, qbits, qE = qubo_gate(ws_raw)

    # JEPA: predict this tick's latent from the last one (stop-grad on the target)
    pred = S["Pj"] @ S["ws_prev"]
    e = pred - S["ws"]
    err = float(e @ e / D)
    Pj = S["Pj"] - 0.5 * np.outer(e, S["ws_prev"]) / (S["ws_prev"] @ S["ws_prev"] + 1.0)
    err_avg = 0.9 * S["err_avg"] + 0.1 * err
    T = float(np.clip(S["T"] * np.exp(0.2 * (err / (S["err_avg"] + 1e-9) - 1)), 0.5, 2.0))

    # RSSM world model (symlog), decoder h_{t-1} -> o_t trained online
    a = np.zeros(4); a[action_idx] = 1
    h = np.tanh(P["Wh"] @ S["h"] + P["Wo"] @ symlog(S["ws"]) + P["Wa"] @ a)
    de = S["Dec"] @ S["h_prev"] - symlog(S["ws"])
    Dec = S["Dec"] - 0.3 * np.outer(de, S["h_prev"]) / (S["h_prev"] @ S["h_prev"] + 1.0)
    se = S["w_stress"] @ S["ws_prev"] + S["b_stress"] - stress
    w_stress = S["w_stress"] - 0.3 * se * S["ws_prev"] / (S["ws_prev"] @ S["ws_prev"] + 1.0)
    b_stress = S["b_stress"] - 0.1 * se
    hi, hold = h.copy(), np.array([0, 0, 1.0, 0])
    o_hat = np.zeros(D)
    for _ in range(3):                               # imagination (synthetic experience)
        o_hat = Dec @ hi
        hi = np.tanh(P["Wh"] @ hi + P["Wo"] @ o_hat + P["Wa"] @ hold)
    ws_imag = symexp(o_hat)
    pred_stress = float(np.clip(w_stress @ ws_imag + b_stress, 0.0, 1.5))
    imag_fit = -float(np.linalg.norm(ws_imag - S["ws"]))   # imagined drift: lower is calmer

    # Titans neural memory (transition memory: k = last latent, v = this latent)
    k = _unit(P["Wk"] @ S["ws_prev"]); v = P["Wv"] @ S["ws"]
    r = S["M"] @ k - v
    surprise = float(np.linalg.norm(r))
    Smom = 0.9 * S["Smom"] - 0.1 * np.outer(r, k)
    alpha = 0.1 / (1 + np.exp(-3 * (surprise - 1.0)))
    M = (1 - alpha) * S["M"] + Smom

    # context window + ATLAS Omega rule over it
    ctxK = np.vstack([S["ctxK"][1:], k]); ctxV = np.vstack([S["ctxV"][1:], v])
    G = np.zeros_like(S["M2"])
    for i in range(8):
        f = phi(ctxK[i]); G += 0.8 ** (7 - i) * np.outer(S["M2"] @ f - ctxV[i], f)
    M2 = S["M2"] - 0.05 * G

    # gated delta rule
    Sgd = 0.95 * S["Sgd"] @ (np.eye(D) - 0.5 * np.outer(k, k)) + 0.5 * np.outer(v, k)

    return dict(ws=ws, ws_prev=S["ws"], mods=keys, att=att, T=T, err_avg=err_avg, jepa_err=err,
                Pj=Pj, h=h, h_prev=S["h"], Dec=Dec, w_stress=w_stress, b_stress=b_stress,
                pred_stress=pred_stress, imag_fit=imag_fit, M=M, Smom=Smom, surprise=surprise,
                M2=M2, Sgd=Sgd, ctxK=ctxK, ctxV=ctxV, qbits=qbits, qenergy=qE), \
        dict(ignition=ignition, winner=MODS[int(np.argmax(att))], alpha=alpha)
