# Fused layer, build 6: the transposable element circuit from the TEQA v3.0 spec (23 December 2026)

**Label: scaffold, not a verified organism.** Simulated classically and exactly with numpy on this CPU. No quantum
advantage is claimed. No LLM. Local only (the bridge register reads the restricted release in place).

## Result

1. The spec's TE circuit is the first circuit in this series that **does not lose information**: it passed
   information check v2 (90.0% on practice against a bar of 89.0% and a scramble of 91.7%).
2. On five never-seen splits it **matches the bar** (125.8 of 150 against 122.2). The entangling gates add
   nothing (125.2 without them). A no-circuit scramble scores 128.4.
3. Two sockets earned a place by the locked rule: **synaptic fusion** (+6.5 points over the master circuit, up on
   all five splits) and **octonion shadow** (+3.5 points, up on all five).
4. **No "helps" verdict.** Master + synaptic fusion is the best row (135.6, +8.9 points over the bar) but beats the
   scramble by 4.8 points where the rule needs 5.
5. With no circuit at all, the frequency numbers plus the ramp and the octonion numbers score **939 of 1,000**
   on a fresh set against 873 for the bar. That lean is now confirmed by a rule set beforehand.
6. Neural mosaic, genomic shock and the steroid bridge register did nothing measurable.

## Run it (tested from a clean folder: `fused_teqa.py`, `fused_bridge.py`, `tuned.json`, `bridge_tuned.json`, `sets.py`, `score_teqa.py`, `data/`)

```
P=~/.voodoo/hive-venv/bin/python      # system python3 here has no numpy
$P fused_teqa.py --self-test
$P fused_teqa.py --dial-test
$P fused_teqa.py --csv data/llm_code_block1.csv
$P fused_teqa.py --text "what pattern do you see in this signal?"
$P score_teqa.py                       # about 2.5 minutes
```
Without `~/organism_src/organism15` the bridge register and photosynthesis print as missing (0) and the TE circuit
still runs; the self-test then says "check numbers" because the bridge dial has nothing to change. Tested.

## What came from the spec and what did not

| From the spec | Section | Here |
|---|---|---|
| 33 TE families on 33 qubits (11 Class I, 14 Class II, 8 neural) | 3.1, 4.1 | as written |
| CNOT q25-q6, q26-q25, q27-q3, q28-q5, q29-q5, q32-q3; CZ q30 with all neural; CZ q31 with q25, q26 | 4.1 | as written, 15 gates |
| 7 neurons, 2-5 L1 insertions each: enhance x1.5, disrupt x0.3, invert, rewire | 3.2, 4.2 | as written, drawn once, seed 27027 |
| Genomic shock: thresholds drop with stress; Class I all active; TRIM28 suppression | 3.3 | structure as written |
| 70% neural consensus to answer | 5.1 | as written |

Chosen here, not in the spec: the control qubit of each CNOT (the neural one); the stress measure for a plain
window (mean step size in the last quarter over the whole window, in place of ATR and volume); the stress cut-offs
1.25 / 1.75 / 2.5; threshold 0.10 and slope 8; how the 34 frequency numbers map to the 33 TEs (number i to TE i).
Exact simulation replaces the spec's shots. **Missing, contributing 0 by name:** the v2.0 CNOTs between related TEs
among the first 25 (not listed in the spec), TE domestication, cross-instrument invasion and speciation, STDP
learning, volume shock (all need trades, volume or several instruments), testosterone bridge, doi gates, restricted
Voodoo voice, restricted Big J / TEQA sources. Trading parts of the spec (MT5, lots, the MQL5 gates) were not built.

## The one pass

```
x       = [ z (34 frequency numbers, identity scaling, in [-1,1]) | text (16) ] + sum_k gain_k K_k conf_k C_k
TE i    u_i = x_i (i = 0..32); the other 17 numbers of x are uploaded a second time on q0-16
shock   f_i = sigmoid(8(|u_i| - theta_i)), theta by stress level
angle   theta_{n,i} = clip( m_{n,i} f_i (beta + alpha (pi/2) u_i), -pi, pi )     alpha 1.0, beta pi/4 (chosen on practice)
evolve  RY on 33 qubits -> the spec's CNOT/CZ map (+ the neuron's rewires) -> second RY upload on q0-16
        7 neuron registers and the 16-qubit bridge register side by side, from the same snapshot, once
readout per neuron <Z_q> 33, <X_q> 33, <ZZ> on the 15 entangled pairs = 81; x 7 = 567 (+152 bridge) against 34 inputs
decide  neuron vote = sign(mean <X_q>); answer iff 70%+ agree and the margin clears the coverage quantile of past margins
```
The neurons do not entangle with each other, so each is simulated exactly by its entangled blocks (largest 13
qubits). Correction: the file's own header says 17 pairs and 581 numbers; the code reads 15 pairs and 567. The
header is wrong; I left the hashed file alone. The scramble control has 581 outputs.

## Parts ledger

| Socket | Source | Dial change | \|cos\| | Own effect on five splits (windows) | Kept? |
|---|---|---|---|---|---|
| TE circuit (master) | TEQA v3.0 spec 4.1 | core | core | matches the bar (+2.4 points) | core |
| neural_mosaic | spec 3.2 | 0.225 | 0.094 | 0, 0, 0, 0, -1 | no |
| genomic_shock | spec 3.3, placeholder stress | 0.362 | 0.547 | +7, -1, +1, +6, -1: luck | no |
| steroid_bridge register | build 5; wiring read in place | 0.288 | 0.000 | -3, +1, 0, 0, -1: luck | no |
| octonion_shadow | Jim's 12-23 scaffold | 0.126 | 0.239 | **+11, +3, +5, +5, +2** | **yes** |
| j3o_collapse | scaffold | 0.319 | 0.086 | +5, -10, -11, -5, -6: luck | no |
| genomic_mosaic | scaffold | 0.032 | 0.030 | -2, -1, 0, 0, -7 | no |
| carbon_fold | scaffold | 0.139 | 0.048 | changes sign: luck | no |
| synaptic_fusion (ramp only) | build 4 | 0.485 | 0.341 | **+15, +13, +5, +9, +7** | **yes** |
| communication | scaffold | 0.402 | 0.000 | not scored (jobs carry no text) | n/a |

All dial tests restore bit for bit; none is rescale-only. Text changes the readout by 0.48 against no text.
Tuned on practice only (grid of 8, no optimizer): scaling, alpha, beta, socket K (octonion 0.11, J3(O) 0.3,
mosaic 0.11, carbon 0.11, synaptic 0.3), scramble scale 2.0. Everything named PLACEHOLDER is untuned.

## Scored test (rules `PREREG.md`, hashes `LOCK.txt`, locked 05:01; splits and fresh set never seen before)

| Right of 150 | seed 21 | 22 | 23 | 24 | 25 | Mean | Verdict |
|---|---|---|---|---|---|---|---|
| **Bar: 34 frequency numbers** | 113 | 124 | 128 | 122 | 124 | 122.2 | |
| Scramble, no circuit | 120 | 129 | 131 | 129 | 133 | 128.4 | matches (+4.1 points) |
| Master circuit, no entanglement | 115 | 126 | 132 | 125 | 128 | 125.2 | matches (+2.0) |
| Master circuit (spec wiring) | 118 | 125 | 131 | 126 | 129 | 125.8 | matches (+2.4) |
| Master + neural mosaic | 118 | 125 | 131 | 126 | 128 | 125.6 | matches |
| Master + genomic shock | 125 | 124 | 132 | 132 | 128 | 128.2 | matches |
| Master + steroid bridge | 115 | 126 | 131 | 126 | 128 | 125.2 | matches |
| Master + octonion shadow | 129 | 128 | 136 | 131 | 131 | 131.0 | beats the bar, not both controls (+5.9) |
| Master + J3(O) collapse | 123 | 115 | 120 | 121 | 123 | 120.4 | luck |
| Master + genomic mosaic | 116 | 124 | 131 | 126 | 122 | 123.8 | luck |
| Master + carbon fold | 117 | 124 | 132 | 125 | 130 | 125.6 | matches |
| Master + synaptic fusion | 133 | 138 | 136 | 135 | 136 | 135.6 | beats the bar, not both controls (+8.9) |
| Everything on | 132 | 129 | 129 | 123 | 129 | 128.4 | matches |

| Plain numbers, no circuit | seed 21 | 22 | 23 | 24 | 25 | Fresh 1,000 | Verdict (needs +30 and up on all five) |
|---|---|---|---|---|---|---|---|
| Bar | 113 | 124 | 128 | 122 | 124 | 873 | |
| Bar + ramp | 119 | 129 | 128 | 127 | 128 | 900 | not confirmed (+27; level on one split) |
| Bar + octonion numbers | 121 | 130 | 133 | 130 | 132 | 926 | **real** (+53) |
| Bar + ramp + octonion numbers | 128 | 134 | 136 | 133 | 133 | 939 | **real** (+66) |

Neural consensus: all 7 neurons agreed on every one of the 750 windows, so the 70% rule never abstained. As a
decision it is doing nothing yet.
Microsoft, right of 30 (chance 15): everything between 13 and 19. No signal that 30 windows can support.

## Streams

| Stream | Run | Skipped | Errors | ms per window (mean / max) |
|---|---|---|---|---|
| noise | 0 | 10 | 0 | 0.02 / 0.05 |
| shuffled | 0 | 10 | 0 | 0.01 / 0.02 |
| structured | 10 | 0 | 0 | 66 / 178 |
| slots, SIMULATED (2,560 spins, seed 4242) | 0 | 10 | 0 | 0.02 / 0.05 |

Repeat run identical.

## What this does not prove

Organismhood, meaning, savings, carbon credit, quantum advantage, any edge on slots or markets, or anything about
trading (the spec's market parts were not built or tested). The TE circuit matching the bar shows it keeps the
information, not that it adds any. The two real gains come from two sockets' numbers, and they work as well
without the circuit. The five signal kinds are synthetic. "Everything on" (128.4) is worse than the best single
socket, so the parts do not yet add up. Originals untouched.
