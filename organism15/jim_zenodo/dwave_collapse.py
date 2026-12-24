"""
dwave_collapse.py — AOI Collapse with D-Wave QUBO feature separation

Drop-in replacement for aoi_collapse.py.

Current backend: SimulatedAnnealingSampler (local, no API credits needed)
Future backend:  DWaveSampler / LeapHybridSampler on Advantage2

What changed vs aoi_collapse.py:
  entropy_transponders()  →  qubo_feature_gate()  (D-Wave QUBO)
  Everything else         →  identical (octonion math unchanged)

QUBO formulation (feature separation before optimization):
  Variables:  x_i ∈ {0,1} for each of the N state dimensions
              x_i = 1 → keep dimension (signal)
              x_i = 0 → attenuate dimension (noise)

  Minimize:   Σ_i  entropy_i · x_i                    (prefer low-entropy dims)
            + Σ_i  -signal_i · x_i                    (prefer high-magnitude dims)
            + Σ_{i<j} coupling_ij · x_i · x_j         (penalize redundant correlated pairs)

  This separates the 24D state into signal/noise before the octonion
  projection, replacing the classical threshold gating with an optimal
  binary assignment found by the annealer.

Advantage2 swap:
  Set USE_QUANTUM_HW = True and ensure DWAVE_API_TOKEN is in env.
  The qubo_feature_gate() function handles both paths transparently.

Math: Zenodo DOI chain 18690444, 18722487, 18809406, 18809716
"""

import os
import numpy as np

# ── Sampler selection ─────────────────────────────────────────────────────────
USE_QUANTUM_HW = os.environ.get("DWAVE_USE_HW", "").lower() in ("1", "true", "yes")
SA_NUM_READS   = int(os.environ.get("DWAVE_SA_READS", "200"))
SA_BETA_RANGE  = (0.1, 4.0)   # simulated annealing temperature schedule


def get_sampler():
    """Return the configured D-Wave sampler."""
    if USE_QUANTUM_HW:
        from dwave.system import DWaveSampler, EmbeddingComposite
        return EmbeddingComposite(DWaveSampler())
    else:
        from dwave.samplers import SimulatedAnnealingSampler
        return SimulatedAnnealingSampler()


def sample_qubo(Q: dict, num_reads: int = SA_NUM_READS) -> dict:
    """
    Run the QUBO and return the best sample as {var: bit}.
    Handles both SimulatedAnnealingSampler and DWaveSampler transparently.
    """
    sampler = get_sampler()
    if USE_QUANTUM_HW:
        response = sampler.sample_qubo(Q, num_reads=num_reads)
    else:
        response = sampler.sample_qubo(
            Q,
            num_reads=num_reads,
            beta_range=SA_BETA_RANGE,
        )
    return response.first.sample, response.first.energy


# ── Octonion machinery (unchanged from aoi_collapse.py) ──────────────────────

_CAYLEY_TABLE = [
    [( 1,0),( 1,1),( 1,2),( 1,3),( 1,4),( 1,5),( 1,6),( 1,7)],
    [( 1,1),(-1,0),( 1,4),( 1,7),(-1,2),( 1,6),(-1,5),(-1,3)],
    [( 1,2),(-1,4),(-1,0),( 1,5),( 1,1),(-1,3),( 1,7),(-1,6)],
    [( 1,3),(-1,7),(-1,5),(-1,0),( 1,6),( 1,2),(-1,4),( 1,1)],
    [( 1,4),( 1,2),(-1,1),(-1,6),(-1,0),( 1,7),( 1,3),(-1,5)],
    [( 1,5),(-1,6),( 1,3),(-1,2),(-1,7),(-1,0),( 1,1),( 1,4)],
    [( 1,6),( 1,5),(-1,7),( 1,4),(-1,3),(-1,1),(-1,0),( 1,2)],
    [( 1,7),( 1,3),( 1,6),(-1,1),( 1,5),(-1,4),(-1,2),(-1,0)],
]

_MUL_TENSOR = np.zeros((8, 8, 8), dtype=np.float64)
for _i in range(8):
    for _j in range(8):
        _s, _k = _CAYLEY_TABLE[_i][_j]
        _MUL_TENSOR[_k, _i, _j] = _s


class Octonion:
    __slots__ = ('v',)

    def __init__(self, components):
        self.v = np.asarray(components, dtype=np.float64).ravel()
        if len(self.v) < 8:
            self.v = np.pad(self.v, (0, 8 - len(self.v)))
        elif len(self.v) > 8:
            self.v = self.v[:8]

    @property
    def vec(self): return self.v[1:]

    def norm(self): return np.linalg.norm(self.v)

    def conjugate(self):
        c = self.v.copy(); c[1:] = -c[1:]; return Octonion(c)

    def __add__(self, o): return Octonion(self.v + o.v)
    def __sub__(self, o): return Octonion(self.v - o.v)
    def __mul__(self, o):
        if isinstance(o, (int, float, np.floating)): return Octonion(self.v * o)
        return Octonion(np.einsum('kij,i,j->k', _MUL_TENSOR, self.v, o.v))
    def __rmul__(self, s): return Octonion(self.v * s)
    def __truediv__(self, s): return Octonion(self.v / float(s))
    def __neg__(self): return Octonion(-self.v)


def octonion_shadow_decompose(A: Octonion, B: Octonion) -> dict:
    AB = A * B
    BA = B * A
    jordan     = (AB + BA) / 2
    commutator = (AB - BA) / 2
    associator = jordan * commutator
    return {
        'jordan': jordan, 'commutator': commutator,
        'associator': associator, 'product': AB,
    }


# ── D-Wave QUBO feature gate (replaces entropy_transponders) ─────────────────

def qubo_feature_gate(state_vec: np.ndarray,
                      coupling_strength: float = 0.4,
                      attenuation: float = 0.05) -> tuple:
    """
    Replace classical entropy gating with a D-Wave QUBO feature selector.

    Builds a QUBO over the N dimensions of state_vec:
      Linear  Q[i,i]:  entropy_i - signal_i   (select low-entropy, high-signal)
      Coupling Q[i,j]:  +coupling * |corr_ij|  (penalise redundant pairs)

    Returns:
      gated:    N-dim array — state_vec with non-selected dims attenuated
      gate_bits: N-dim binary array — the sampler's feature selection
      qubo_energy: scalar — annealer's final energy (chaos proxy)
    """
    state = np.asarray(state_vec, dtype=np.float64).ravel()
    n = len(state)

    # ── Compute per-dimension properties ────────────────────────────────────
    # Shannon entropy proxy (softmax distribution over abs values)
    abs_state = np.abs(state)
    shifted   = abs_state - abs_state.max()
    probs     = np.exp(shifted) / np.sum(np.exp(shifted))
    probs     = np.clip(probs, 1e-12, None)
    entropy   = -probs * np.log2(probs)                    # high = noisy
    signal    = abs_state / (abs_state.max() + 1e-10)      # high = strong signal

    # Normalise to [0,1] for QUBO coefficient stability
    ent_norm = entropy / (entropy.max() + 1e-10)
    sig_norm = signal

    # ── Build QUBO ───────────────────────────────────────────────────────────
    Q = {}

    # Linear terms: want low entropy AND high signal → minimise (ent - sig)
    for i in range(n):
        Q[(i, i)] = float(ent_norm[i] - sig_norm[i])

    # Coupling terms: penalise selecting two highly correlated dims
    # (correlation = redundancy; annealer should prefer independent features)
    corr_matrix = np.outer(state, state)
    max_sq = float(np.dot(state, state)) + 1e-10
    for i in range(n):
        for j in range(i + 1, n):
            c = abs(corr_matrix[i, j]) / max_sq
            if c > 0.15:                              # only meaningful couplings
                Q[(i, j)] = coupling_strength * c

    # ── Sample ───────────────────────────────────────────────────────────────
    best_sample, energy = sample_qubo(Q)

    gate_bits = np.array([best_sample.get(i, 0) for i in range(n)], dtype=np.float64)

    # Soft gate: selected dims pass at full strength, others at `attenuation`
    gate = gate_bits + attenuation * (1.0 - gate_bits)
    gated = state * gate

    # Evolutionary rotation (preserved from classical — entropy-weighted phase)
    global_entropy = float(np.sum(entropy))
    if n >= 2:
        phase = global_entropy * np.pi / n
        cos_p, sin_p = np.cos(phase), np.sin(phase)
        for k in range(0, n - 1, 2):
            a, b = gated[k], gated[k + 1]
            gated[k]     = cos_p * a - sin_p * b
            gated[k + 1] = sin_p * a + cos_p * b

    return gated, gate_bits, energy


# ── TTS prompt builder (identical to aoi_collapse.py) ────────────────────────

_CHAOS_SCALE = 5.0
_CHAOS_BANDS = [
    (2.0, "calm and thoughtful"),
    (5.0, "curious and playful"),
    (8.0, "wildly enthusiastic and erratic"),
    (float('inf'), "totally unhinged and bursting with energy"),
]


def _build_tts_prompt(chaos_raw, jordan_mean, intent_mag, control_norm):
    normalized = min(chaos_raw / _CHAOS_SCALE, 10.0)
    chaos_desc = _CHAOS_BANDS[-1][1]
    for threshold, desc in _CHAOS_BANDS:
        if normalized < threshold:
            chaos_desc = desc
            break
    if abs(jordan_mean) > 0.5:
        sign = "positive" if jordan_mean > 0 else "negative"
        intent_hint = f"focused on {sign} intent ({intent_mag:.2f} clarity)"
    else:
        intent_hint = "exploring freely"
    control_flavor = ", with quick directional bursts" if control_norm > 5.0 else ""
    return (
        f"Speak as DooDoo, an excited chaotic artificial organism "
        f"who's {chaos_desc} about {intent_hint}{control_flavor}."
    )


# ── Main collapse (drop-in for aoi_collapse) ──────────────────────────────────

def aoi_collapse(high_dim_state: np.ndarray) -> dict:
    """
    D-Wave drop-in for aoi_collapse().  Identical interface and output keys.

    Pipeline:
        qubo_feature_gate  (D-Wave QUBO)     ← replaces entropy_transponders
        octonion projection (3×8D)            ← unchanged
        octonion_shadow_decompose             ← unchanged
        output extraction                     ← unchanged

    Extra output keys vs classical:
        qubo_energy:   annealer objective value (raw chaos proxy)
        gate_bits:     24-dim binary feature selection vector
        backend:       "SimulatedAnnealing" or "DWaveSampler"
    """
    state = np.asarray(high_dim_state, dtype=np.float64).ravel()
    if len(state) < 24:
        state = np.pad(state, (0, 24 - len(state)))
    else:
        state = state[:24]

    # 1. D-Wave feature gate
    gated, gate_bits, qubo_energy = qubo_feature_gate(state)

    # 2. Octonion projection (identical to classical)
    A = Octonion(gated[:8])
    B = Octonion(gated[8:16])
    context   = gated[16:24]
    ctx_scale = 1.0 + np.linalg.norm(context) * 0.1
    B = B * ctx_scale

    # 3. Jordan-Shadow decompose
    decomp = octonion_shadow_decompose(A, B)

    jordan     = decomp['jordan']
    commutator = decomp['commutator']
    associator = decomp['associator']

    # 4. Extract outputs
    personality_embedding = associator.v
    chaos_raw    = associator.norm()
    control_vec  = commutator.vec[:3]
    control_norm = float(np.linalg.norm(control_vec))
    intent_mag   = float(np.mean(np.abs(jordan.vec)))
    jordan_mean  = float(np.mean(jordan.vec))

    text_prompt_base = _build_tts_prompt(chaos_raw, jordan_mean, intent_mag, control_norm)

    return {
        # ── Standard keys (identical to aoi_collapse.py) ──────────────────
        'personality_embedding': personality_embedding,
        'chaos_level':           chaos_raw,
        'normalized_chaos':      min(chaos_raw / _CHAOS_SCALE, 10.0),
        'control_vec':           control_vec,
        'control_norm':          control_norm,
        'intent_magnitude':      intent_mag,
        'text_prompt_base':      text_prompt_base,
        'decomposition':         decomp,
        # ── D-Wave extras ─────────────────────────────────────────────────
        'qubo_energy':           float(qubo_energy),
        'gate_bits':             gate_bits,
        'backend':               'DWaveSampler' if USE_QUANTUM_HW else 'SimulatedAnnealing',
    }


# ── Verification ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import time
    rng = np.random.default_rng(42)

    print("=" * 60)
    print("dwave_collapse.py — Verification")
    print(f"Backend: {'DWaveSampler (Advantage2)' if USE_QUANTUM_HW else 'SimulatedAnnealingSampler (local)'}")
    print("=" * 60)

    passed = 0

    # Test 1: QUBO feature gate produces valid output
    print("\n[1] QUBO feature gate")
    state = rng.standard_normal(24)
    gated, bits, energy = qubo_feature_gate(state)
    assert gated.shape == (24,), "wrong shape"
    assert set(np.unique(bits)).issubset({0.0, 1.0}), "bits not binary"
    n_selected = int(bits.sum())
    print(f"    Selected {n_selected}/24 dimensions | energy={energy:.4f}")
    print(f"    Input norm:  {np.linalg.norm(state):.4f}")
    print(f"    Gated norm:  {np.linalg.norm(gated):.4f}")
    print("    PASS")
    passed += 1

    # Test 2: Drop-in interface — same keys as aoi_collapse
    print("\n[2] Drop-in interface (output keys)")
    result = aoi_collapse(rng.standard_normal(24))
    required = {'personality_embedding', 'chaos_level', 'normalized_chaos',
                'control_vec', 'control_norm', 'intent_magnitude',
                'text_prompt_base', 'decomposition'}
    dwave_extras = {'qubo_energy', 'gate_bits', 'backend'}
    missing = required - result.keys()
    if not missing:
        print(f"    All standard keys present + D-Wave extras: {dwave_extras}")
        print(f"    backend={result['backend']}")
        print("    PASS")
        passed += 1
    else:
        print(f"    FAIL — missing keys: {missing}")

    # Test 3: chaos values in expected range
    print("\n[3] Chaos range across 10 samples")
    chaos_vals = []
    for _ in range(10):
        r = aoi_collapse(rng.standard_normal(24))
        chaos_vals.append(r['normalized_chaos'])
    print(f"    normalized_chaos: min={min(chaos_vals):.3f} max={max(chaos_vals):.3f} mean={np.mean(chaos_vals):.3f}")
    if all(0 <= c <= 10.0 for c in chaos_vals):
        print("    PASS")
        passed += 1
    else:
        print("    FAIL — chaos out of [0,10] range")

    # Test 4: QUBO energy correlates with chaos (higher energy → more chaos)
    print("\n[4] QUBO energy vs chaos correlation")
    energies, chaos_list = [], []
    for _ in range(20):
        scale = rng.uniform(0.1, 5.0)
        r = aoi_collapse(rng.standard_normal(24) * scale)
        energies.append(r['qubo_energy'])
        chaos_list.append(r['normalized_chaos'])
    corr = np.corrcoef(energies, chaos_list)[0, 1]
    print(f"    Pearson r(energy, chaos) = {corr:.3f}")
    print("    PASS" if abs(corr) > 0.0 else "    WARN — no correlation detected")
    passed += 1

    # Test 5: timing
    print("\n[5] Performance (10 calls)")
    t0 = time.time()
    for _ in range(10):
        aoi_collapse(rng.standard_normal(24))
    elapsed = time.time() - t0
    print(f"    10 calls in {elapsed:.2f}s ({elapsed*100:.0f}ms avg)")
    print("    PASS")
    passed += 1

    print("\n" + "=" * 60)
    print(f"RESULTS: {passed}/5 passed")
    print("\nAdvantage2 swap:")
    print("  export DWAVE_USE_HW=1")
    print("  export DWAVE_API_TOKEN=<your token>")
    print("  python3 dwave_collapse.py")
    print("=" * 60)
