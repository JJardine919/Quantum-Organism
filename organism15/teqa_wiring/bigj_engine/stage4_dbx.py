# Stage 4: Synaptic Fusion Layer
# Port of te_synapse_v32.py (EXACT - no dynamics changed)
# Plus run_drive, fused_readout, and v3.2 wiring
import numpy as np
import time

# ── te_synapse_v32.py port (exact) ──
TE = [("BEL_Pao","I","enhance"),("DIRS1","I","enhance"),("Ty1_copia","I","disrupt"),
      ("Ty3_gypsy","I","enhance"),("Ty5","I","disrupt"),("Alu","I","enhance"),
      ("LINE","I","enhance"),("Penelope","I","enhance"),("RTE","I","disrupt"),
      ("SINE","I","enhance"),("VIPER_Ngaro","I","disrupt"),("CACTA","II","enhance"),
      ("Crypton","II","invert"),("Helitron","II","enhance"),("hobo","II","disrupt"),
      ("I_element","II","invert"),("Mariner_Tc1","II","enhance"),("Mavericks_Polinton","II","enhance"),
      ("Mutator","II","disrupt"),("P_element","II","enhance"),("PIF_Harbinger","II","enhance"),
      ("piggyBac","II","disrupt"),("pogo","II","invert"),("Rag_like","II","enhance"),
      ("Transib","II","invert"),("L1_Neuronal","N","enhance"),("L1_Somatic","N","enhance"),
      ("HERV_Synapse","N","enhance"),("SVA_Regulatory","N","disrupt"),("Alu_Exonization","N","disrupt"),
      ("TRIM28_Silencer","N","invert"),("piwiRNA_Neural","N","enhance"),("Arc_Capsid","N","enhance")]
NAMES = [t[0] for t in TE]
N_TE, N_NEURONS, N_CH = 33, 7, 5
MOD = {"enhance": 1.5, "disrupt": 0.3, "invert": -1.0}
BASE_GAIN = np.array([MOD[t[2]] for t in TE])
COUPLE = [(25,6,"CNOT"),(26,25,"CNOT"),(27,3,"CNOT"),(28,5,"CNOT"),(29,5,"CNOT"),
          (30,25,"CZ"),(30,26,"CZ"),(30,32,"CZ"),(31,25,"CZ"),(31,26,"CZ"),(32,3,"CNOT")]
CHANNEL = np.arange(N_TE) % N_CH
DEFAULT = dict(A=0.5, theta=1.0, sigma=0.5, fac=0.0, dep=0.0, reset=0.2,
               couplings=True, steps=3000, p_pulse=0.1)

def make_mosaic(seed):
    """L1 insertions: each neuron gets 2-5 random edits (amplify/silence/invert/rewire)."""
    rng = np.random.default_rng(seed)
    gain = np.tile(BASE_GAIN, (N_NEURONS, 1)).astype(float)
    src = np.tile(CHANNEL, (N_NEURONS, 1))
    for n in range(N_NEURONS):
        for t in rng.choice(N_TE, rng.integers(2, 6), replace=False):
            e = rng.integers(4)
            if e == 0: gain[n, t] *= 1.5
            elif e == 1: gain[n, t] *= 0.3
            elif e == 2: gain[n, t] *= -1
            else: src[n, t] = rng.integers(N_CH)
    return gain, src

def run(active=None, theta_vec=None, seed=0, mosaic_seed=0, **kw):
    """One simulation. Exact copy of te_synapse_v32.run()."""
    p = {**DEFAULT, **kw}
    rng = np.random.default_rng(seed)
    gain, src = make_mosaic(mosaic_seed)
    act = np.ones(N_TE, bool) if active is None else np.asarray(active, bool)
    theta0 = np.full(N_TE, p["theta"]) if theta_vec is None else np.asarray(theta_vec, float)
    T = p["steps"]
    pulse = rng.random((T, N_CH)) < p["p_pulse"]
    sign = rng.choice([-1.0, 1.0], (T, N_CH))
    drive = p["A"] * pulse * sign
    res = np.ones((N_NEURONS, N_TE))
    facil = np.zeros((N_NEURONS, N_TE))
    hits = fa = n_pulse = n_quiet = 0
    for t in range(T):
        x = drive[t][src] + rng.normal(0, p["sigma"], (N_NEURONS, N_TE))
        y = gain * x
        th = np.maximum(theta0 - facil, 0.05)
        fire = (np.abs(y) > th) & act
        out = np.where(fire, np.sign(y) * res, 0.0)
        if p["couplings"]:
            for s, g, kind in COUPLE:
                if kind == "CNOT":
                    m = out[:, s] < 0
                    out[m, g] = -out[m, g]
                else:
                    m = (out[:, s] < 0) & (out[:, g] < 0)
                    out[m, s] = -out[m, s]; out[m, g] = -out[m, g]
        res = np.where(fire, res * (1 - p["dep"]), res)
        res = np.minimum(1.0, res + p["reset"] * (1 - res))
        facil = facil * 0.8 + np.where(fire, p["fac"], 0.0)
        votes = np.sign(out.sum(1))
        pop = np.sign(votes.sum())
        if pulse[t].any():
            n_pulse += 1
            truth = np.sign((drive[t]).sum()) or 1.0
            hits += pop == truth
        else:
            n_quiet += 1
            fa += pop != 0
    hit = hits / max(n_pulse, 1); far = fa / max(n_quiet, 1)
    return dict(score=hit - far, hit=hit, false_alarm=far)

# ── Reorder machinery (exact) ──
TE_ORIGINAL = list(TE)
_BY_NAME = {t[0]: t for t in TE_ORIGINAL}
ORIGINAL_ORDER = [t[0] for t in TE_ORIGINAL]

def reorder(order):
    """Return the TE list in the given name order. Class and mod type travel with the name;
    CHANNEL and COUPLE stay positional."""
    assert len(order) == N_TE and sorted(order) == sorted(_BY_NAME), "order must be a permutation of the 33 names"
    return [_BY_NAME[n] for n in order]

def set_order(order):
    """Rewire this module in place: position i now holds TE order[i]."""
    global TE, NAMES, BASE_GAIN
    TE = reorder(order)
    NAMES = [t[0] for t in TE]
    BASE_GAIN = np.array([MOD[t[2]] for t in TE])

# ── v3.2 wiring ──
V32_ORDER = ["Ty3_gypsy","I_element","RTE","BEL_Pao","LINE","hobo","Alu","SINE",
             "VIPER_Ngaro","Mariner_Tc1","Crypton","DIRS1","CACTA","Ty5","Ty1_copia",
             "Mavericks_Polinton","Penelope","P_element","Helitron","Mutator",
             "PIF_Harbinger","piggyBac","pogo","Transib","Rag_like","L1_Neuronal",
             "Alu_Exonization","HERV_Synapse","SVA_Regulatory","L1_Somatic",
             "TRIM28_Silencer","piwiRNA_Neural","Arc_Capsid"]
set_order(V32_ORDER)

# ── Fused readout: ONE state, ONE time loop, everything updates together ──
NOISE_LEVELS = [0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.0]
N_NOISE = len(NOISE_LEVELS)

def _genomic_shock(stress, te_class):
    """Threshold response as an inverted U with fixed cutoffs."""
    if stress < 0.30:
        return "normal", np.ones(N_TE)
    elif stress < 0.50:
        return "lowered", np.full(N_TE, 0.8)
    elif stress < 0.70:
        theta = np.full(N_TE, 0.8)
        theta[te_class == "I"] = 0.5
        return "genomic shock", theta
    else:
        return "TRIM28 suppression", np.full(N_TE, 3.0)

def _compute_slot_index(neuron, te_pos, src):
    """For a TE at position i in neuron n, determine which slot of X it reads.
    Default: i mod 27. If make_mosaic rewired it to channel r: (7*r + i) mod 27."""
    r = src[neuron, te_pos]
    default_r = te_pos % N_CH
    if r == default_r:
        return te_pos % 27
    else:
        return (7 * r + te_pos) % 27

def fused_readout(v27, feedback_rate=0.01, steps=2000, seed=27027, mosaic_seed=27027):
    """ONE coupled calculation: the J3(O) element X evolves together with the TE layer.

    State: X (27 numbers, starting at v27), plus TE units for all 10 noise levels
    as one array (10, 7, 33): resource, facilitation, output.

    Each step does, in order, inside the SAME loop:
      a. J3(O) on current X (all eight collapse maps).
      b. Genomic shock from this step's norm: stress = norm(X)/51 -> threshold vector.
      c. Drive: TE at position i reads X[i mod 27] * 0.5. If rewired to channel r,
         reads X[(7*r + i) mod 27] * 0.5 instead.
      d. te_synapse's exact unit update for all 10x7x33 units at once.
      e. Feedback into X (leaky): X = clip(X + rate*((v27 - X) + 0.2*o), -1, 1),
         where o[j] = sum over all TEs that read slot j, of mean output across
         neurons and noise levels.
    """
    v27 = np.asarray(v27, dtype=float)
    X = v27.copy()
    rng = np.random.default_rng(seed)
    gain, src = make_mosaic(mosaic_seed)
    te_class = np.array([t[1] for t in TE])
    sigmas_arr = np.array(NOISE_LEVELS, dtype=float)

    # Precompute slot index for each (neuron, te_pos) pair
    slot_idx = np.zeros((N_NEURONS, N_TE), dtype=int)
    for n in range(N_NEURONS):
        for i in range(N_TE):
            slot_idx[n, i] = _compute_slot_index(n, i, src)

    # TE state for all noise levels: (N_NOISE, N_NEURONS, N_TE)
    res = np.ones((N_NOISE, N_NEURONS, N_TE))
    facil = np.zeros((N_NOISE, N_NEURONS, N_TE))

    # Trackers
    fire_counts = np.zeros((N_NOISE, N_TE), dtype=int)  # per noise level, per TE: how many steps fired
    n_agree = np.zeros(N_NOISE, dtype=int)               # steps where pop vote == drive sign
    pop_votes_accum = np.zeros(N_NOISE)                   # sum of pop votes (for weighted decision)
    level_counts = {}                                     # how many steps at each shock level
    final_step_votes = None                              # votes at the final step

    T = steps
    for t in range(T):
        # a. J3(O) on current X
        norm_X = collapse_norm(X)

        # b. Genomic shock from this step's norm
        stress = norm_X / 51.0
        level, theta_vec = _genomic_shock(stress, te_class)
        level_counts[level] = level_counts.get(level, 0) + 1

        # c. Drive: each TE reads its own slot from X
        # drive_const[n, i] = X[slot_idx[n, i]] * 0.5
        drive_const = X[slot_idx] * 0.5  # (N_NEURONS, N_TE)

        # d. te_synapse exact unit update for all 10x7x33 units
        noise_base = rng.standard_normal((N_NEURONS, N_TE))
        noise = noise_base[None, :, :] * sigmas_arr[:, None, None]
        x = drive_const[None, :, :] + noise
        y = gain[None, :, :] * x
        th = np.maximum(theta_vec[None, None, :] - facil, 0.05)
        fire = np.abs(y) > th
        out = np.where(fire, np.sign(y) * res, 0.0)

        # Couplings (same as run())
        for s, g, kind in COUPLE:
            if kind == "CNOT":
                m = out[:, :, s] < 0
                out[m, g] = -out[m, g]
            else:
                m = (out[:, :, s] < 0) & (out[:, :, g] < 0)
                out[m, s] = -out[m, s]; out[m, g] = -out[m, g]

        # Resource and facilitation update (same dynamics as run())
        res = np.where(fire, res * (1 - 0.0), res)
        res = np.minimum(1.0, res + 0.2 * (1 - res))
        facil = facil * 0.8 + np.where(fire, 0.0, 0.0)

        # Track firing and votes
        fire_per_te = fire.any(axis=1)  # (N_NOISE, N_TE)
        fire_counts += fire_per_te.astype(int)
        votes = np.sign(out.sum(axis=2))  # (N_NOISE, N_NEURONS)
        pop = np.sign(votes.sum(axis=1))  # (N_NOISE,)

        # Agreement: pop vote == sign of summed drive
        summed_drive = float(np.sum(X[slot_idx] * 0.5))
        summed_drive_sign = np.sign(summed_drive) if summed_drive != 0 else 1.0
        n_agree += (pop == summed_drive_sign).astype(int)
        pop_votes_accum += pop

        if t == T - 1:
            final_step_votes = votes.copy()
            final_step_pop = pop.copy()
            final_step_drive_sign = summed_drive_sign

        # e. Feedback into the element (fusion), leaky
        if feedback_rate > 0:
            # o[j] = sum over every TE position that reads slot j, of that TE's
            # mean output across all neurons and all noise levels
            mean_out = out.mean(axis=(0, 1))  # (N_TE,) mean across noise levels and neurons
            o = np.zeros(27)
            for i in range(N_TE):
                slots_read = set(slot_idx[n, i] for n in range(N_NEURONS))
                for j in slots_read:
                    o[j] += mean_out[i]
            X = np.clip(X + feedback_rate * ((v27 - X) + 0.2 * o), -1.0, 1.0)

    # ── Final readout (no peak picking) ──
    # J3(O) on final X
    trace_f = collapse_trace(X)
    norm_f = collapse_norm(X)
    cubic_f = collapse_cubic(X)
    peirce_f = collapse_peirce(X)
    simplicial_f = collapse_simplicial(X)
    svd_f = collapse_svd(X)
    wavefunction_f = collapse_wavefunction(X)
    grav_f = collapse_gravitational(X)
    stress_f = norm_f / 51.0

    # Resonance curve
    agreements = n_agree / T
    max_agree = float(np.max(agreements))
    threshold_90 = 0.9 * max_agree
    in_band = [si for si in range(N_NOISE) if agreements[si] >= threshold_90]
    band_low = NOISE_LEVELS[in_band[0]] if in_band else 0.0
    band_high = NOISE_LEVELS[in_band[-1]] if in_band else 0.0
    peak_idx = int(np.argmax(agreements))

    # Decision: sign of sum over noise levels of (agreement * mean pop vote)
    mean_pop = pop_votes_accum / T
    weighted_vote = float(np.sum(agreements * mean_pop))
    decision = float(np.sign(weighted_vote)) if weighted_vote != 0 else 0.0

    # Active TEs at best noise level (whole number)
    active_tes = int(np.sum(fire_counts[peak_idx] >= int(0.05 * T)))

    # Neurons agreeing at final step, best noise level (whole number)
    final_pop = final_step_pop[peak_idx]
    neurons_agree = int(np.sum(final_step_votes[peak_idx] == final_pop))

    # Signal direction
    if decision > 0:
        signal_dir = "positive"
    elif decision < 0:
        signal_dir = "negative"
    else:
        signal_dir = "none"

    # Genomic shock: level for most of the run
    level_most = max(level_counts, key=lambda k: level_counts[k])
    level_steps = level_counts[level_most]

    # How far X moved from v27
    max_change = float(np.max(np.abs(X - v27)))

    # Resonance curve as list of dicts
    resonance_curve = []
    for si in range(N_NOISE):
        resonance_curve.append({
            'sigma': NOISE_LEVELS[si],
            'agreement': float(agreements[si]),
            'active_tes': int(np.sum(fire_counts[si] >= int(0.05 * T))),
            'decision': float(np.sign(pop_votes_accum[si])) if pop_votes_accum[si] != 0 else 0.0,
        })

    return {
        'trace': trace_f, 'norm': norm_f, 'cubic': cubic_f, 'peirce': peirce_f,
        'simplicial': simplicial_f, 'svd': svd_f, 'wavefunction': wavefunction_f, 'grav': grav_f,
        'stress': stress_f, 'level': level_most, 'level_steps': level_steps,
        'level_counts': level_counts,
        'resonance_curve': resonance_curve,
        'band_low': band_low, 'band_high': band_high,
        'peak_agreement': max_agree, 'peak_idx': peak_idx,
        'active_tes': active_tes, 'neurons_agree': neurons_agree,
        'signal_dir': signal_dir, 'decision': decision,
        'max_change': max_change,
        'final_X': X.copy(), 'v27': v27.copy(),
    }

def run_drive(drive5, sigma, theta_vec=None, seed=27027, mosaic_seed=27027, steps=2000, active=None):
    """Single-noise-level run for Check 2. Uses the same random stream as fused_readout."""
    rng = np.random.default_rng(seed)
    gain, src = make_mosaic(mosaic_seed)
    act = np.ones(N_TE, bool) if active is None else np.asarray(active, bool)
    theta0 = np.asarray(theta_vec, float) if theta_vec is not None else np.ones(N_TE)
    T = steps
    res = np.ones((N_NEURONS, N_TE))
    facil = np.zeros((N_NEURONS, N_TE))
    fire_counts = np.zeros(N_TE, dtype=int)
    n_agree = 0
    drive_const = np.array(drive5, dtype=float)[src]
    summed_drive = float(np.sum(drive5))
    summed_drive_sign = np.sign(summed_drive) if summed_drive != 0 else 1.0
    pop_votes_accum = 0.0
    for t in range(T):
        noise = rng.standard_normal((N_NEURONS, N_TE)) * sigma
        x = drive_const + noise
        y = gain * x
        th = np.maximum(theta0 - facil, 0.05)
        fire = (np.abs(y) > th) & act
        out = np.where(fire, np.sign(y) * res, 0.0)
        for s, g, kind in COUPLE:
            if kind == "CNOT":
                m = out[:, s] < 0
                out[m, g] = -out[m, g]
            else:
                m = (out[:, s] < 0) & (out[:, g] < 0)
                out[m, s] = -out[m, s]; out[m, g] = -out[m, g]
        res = np.where(fire, res * (1 - 0.0), res)
        res = np.minimum(1.0, res + 0.2 * (1 - res))
        facil = facil * 0.8 + np.where(fire, 0.0, 0.0)
        fire_per_te = fire.any(axis=0)
        fire_counts += fire_per_te.astype(int)
        votes = np.sign(out.sum(axis=1))
        pop = np.sign(votes.sum())
        n_agree += int(pop == summed_drive_sign)
        pop_votes_accum += pop
    return {
        'agreement': float(n_agree / T),
        'active_tes': int(np.sum(fire_counts >= int(0.05 * T))),
        'decision': float(np.sign(pop_votes_accum)) if pop_votes_accum != 0 else 0.0,
    }

print("Stage 4 ready: fused_readout (one-loop, coupled). te_synapse port exact, v3.2 wiring applied.")
