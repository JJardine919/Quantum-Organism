# Fused perception layer: build report (23 December 2026)

**Label: scaffold, not a verified organism.** One layer, one simulated 10-qubit circuit per window. The circuit
is simulated classically on this CPU with numpy. No quantum advantage is claimed. No LLM is involved.

## Result in four lines

1. The build does what was asked: one simultaneous calculation per window, text enters the same circuit
   parameters as the numbers, all 8 live sockets pass both the dial test and the direction test.
2. By the locked rule it **helps** on the signal-kinds job: 86/150 (57%) against 64/150 (43%) for its raw input.
3. That does **not** survive the controls run afterwards: the same circuit with entanglement removed scores the
   same, a random scramble with no circuit scores the same, and the 34 frequency numbers alone score 126/150 (84%).
4. On the Microsoft job nothing is above a coin flip: **no signal**. One socket (synaptic fusion) earned a place
   by the rule, on one job, by a margin one test set cannot separate from luck.

## Run it (tested from a clean folder holding only `fused_layer.py`, `score_fused.py`, `data/`)

```
P=~/.voodoo/hive-venv/bin/python        # system python3 on this machine has no numpy and will not run it
$P fused_layer.py --self-test           # streams, repeat check, text check, dial + direction on every socket
$P fused_layer.py --dial-test
$P fused_layer.py --csv data/llm_code_block1.csv
$P fused_layer.py --text "what pattern do you see in this signal?"
$P score_fused.py                       # the scored test, about 1 minute
$P posthoc.py                           # the controls looked at afterwards
```
Dials: `--gain name=value` (repeatable) or `FUSED_GAIN_<NAME>=value`; `--gate-fidelity`; `--coverage`; `--seed`.
The file's own header says `python3`; on this machine use the line above. (The file was locked before I found
that, so I left the header alone rather than change a hashed file.)

## Timing equations (one pass per 256-reading window)

```
t0 snapshot   P[0:27]  = tanh(f_i),  f_i = (mean(segment_i) - median(w)) / (1.4826*MAD + eps)
              P[27:61] = tanh(8*p_1..32), tanh(jump), lag1      p_k = |FFT(z)|_k / sum|FFT(z)|, z = (w-mean)/sd
              P[77:80] = gate score, r1, spectral peak
sockets       C_k, conf_k computed from (P, w, text) only; no socket reads another socket
              C_communication[61:77] = tanh(text features / 3)               (text into the same parameters)
              photosynthesis: ramp = tanh(mean|w-med| / MAD); gamma = 10 + 300*ramp;
                              C[20:27] = 0.11*tanh(7*population_i - 1), conf = sink yield     (evaluated at t0)
fuse          theta = P + sum_k gain_k * conf_k * C_k
evolve ONCE   |psi> = prod_{l=1..4} [ CZ-ring * prod_q RZ(a*theta[20l+2q+1]) RY(a*theta[20l+2q]) ] |0..0>,  a = pi/2
readout       R = [ <Z_q> 10, <Z_q Z_r> 45, <X_q> 10 ]
decision      abstain iff vote = 0 or |margin| < (1-coverage) quantile of PAST |margin|
```
Nothing passes from window to window except statistics fitted on past windows (carbon-fold mean and spread,
past vote margins).

## Parts ledger

| Part | Role | Source | Dial test | Direction (\|cos\|) | Earned a place? |
|---|---|---|---|---|---|
| 27 segment averages | input | `single_layer.py` `features` | n/a | n/a | n/a |
| 34 frequency numbers | input | new, `fused_layer.py` `freq_features` | n/a | n/a | n/a |
| 10-qubit circuit | fused core | new, `fused_layer.py` `circuit` | n/a | n/a | no better than a random scramble |
| octonion_shadow | socket | `single_layer.py` | attached, 0.129 | 0.053 | no |
| j3o_collapse | socket | `single_layer.py` | attached, 0.082 | 0.071 | no |
| te_chain | socket | `single_layer.py` | attached, 0.065 | 0.167 | no |
| genomic_mosaic | socket | `single_layer.py` | attached, 0.049 | 0.650 | no |
| carbon_fold | socket | `single_layer.py` | attached, 0.207 | 0.239 | no (0 on dev, +6 on test: not chosen) |
| synaptic_fusion | socket | `single_layer.py` | attached, 0.067 | 0.010 | **yes**, shapes: +2 dev, +5 test |
| photosynthesis | socket | `organism15/l3_quantum.py` `lindblad_fmo`, restricted, used in place, never copied | attached, 0.058 | 0.012 | no |
| communication | socket | `single_layer.py` `encode_text_features` | attached, 0.538 | 0.003 | not scored (jobs carry no text) |
| abstain decision | readout side | `single_layer.py`, fixed 12-23 | n/a | n/a | n/a |

"single_layer.py" means Jim's 12-23 scaffold with that day's fixes, copied into this file so it runs alone.
Dial numbers are the largest relative change in the readout when the socket's gain is set to 0; every one
restored bit for bit.

**Removed as sockets:** frame (it is the input now), quantum_form (it is the core now), pauli_pg52 (rescale-only),
abstain_gate and clean_stop (rescale-only as corrections; kept as the decision and the stop routine).

**Missing, contributing exactly 0:** doi_gates, voodoo_voice_restricted, restricted_bigj_teqa_code, second_bridge,
bigj_engine_dbx, switches_marks_loops_below_te, qiskit_aer_hold, dwave_hold. Photosynthesis also prints 0 and is
named missing on any machine that does not hold the restricted release (tested with `FUSED_FMO_PATH=/nonexistent`).
No restricted record was made public or copied.

## Placeholder coefficients (named, not fitted)

`PLACEHOLDER_SOCKET_COEFF` 0.11, `PLACEHOLDER_CONF_SCALE` 1.7, `PLACEHOLDER_ANGLE_SCALE` pi/2,
`PLACEHOLDER_FREQ_SCALE` 8, `PLACEHOLDER_GAMMA_MIN` 10, `PLACEHOLDER_GAMMA_SPAN` 300,
`PLACEHOLDER_TE_ACTIVATION_SCALE` 4, `PLACEHOLDER_MOSAIC_STEPS` 30, `PLACEHOLDER_MOSAIC_RATE` 0.01,
`PLACEHOLDER_CHAOS_SCALE` 5. The TE class table is a placeholder labelling.

## Streams

| Stream | Windows | Run | Skipped | Errors | ms per window (mean / max) |
|---|---|---|---|---|---|
| noise | 10 | 0 | 10 | 0 | 0.02 / 0.05 |
| shuffled | 10 | 0 | 10 | 0 | 0.01 / 0.02 |
| structured | 10 | 10 | 0 | 0 | 20 / 84 |
| slots | not run: no slots stream file was supplied or found | | | | |

Repeat run identical. The 84 ms maximum is the first photosynthesis evaluation; later ones are cached.

## Scored test (rules in `score_fused.py`, hashes in `LOCK.txt`, locked 03:04 before the first run)

| Five signal kinds, chance 20% | Dev | Test |
|---|---|---|
| Raw input, 61 numbers, no layer | 66/150 | 64/150 (43%) |
| Circuit readout, no sockets | 91/150 | 81/150 (54%) |
| Circuit + all sockets | 86/150 | 78/150 (52%) |
| Greedy: circuit + synaptic fusion | 93/150 | 86/150 (57%) |

Locked verdict: **LAYER HELPS** (+15 points over the raw input).

| Microsoft service, chance 50% | Dev | Test |
|---|---|---|
| Raw input, no layer | 15/30 | 2/30 |
| Circuit readout, no sockets | 16/30 | 5/30 |
| Greedy (no socket chosen) | 16/30 | 5/30 |

Locked verdict: **NO SIGNAL**. Nothing is above a coin flip; 30 windows.

## Looked at afterwards (`POSTHOC.txt`; not part of the locked rules)

| Five signal kinds, test set | Right of 150 |
|---|---|
| 34 frequency numbers alone, no layer | 126 |
| Random scramble of the inputs, no circuit | 87 |
| Circuit + synaptic fusion | 86 |
| Same, entangling step removed | 86 |
| Circuit, entangling step removed | 83 |
| Circuit | 81 |
| Raw 61-number input | 64 |

The layer beat a baseline that was weakened by its own design: mixing 27 segment averages into the frequency
numbers drags the plain scorer from 126 down to 64. Any nonlinear mixing recovers part of that, and the
entangling step adds nothing measurable.

## What this does not prove

Organismhood, meaning, savings, carbon credit, quantum advantage, any edge on slots, or that Voodoo's answers
improve. The communication socket is proven to enter the pass, not to carry meaning. Two jobs, one test set each.
