# Build 5 (TE + steroid bridge) scored test: rules written before any test or fresh set is scored (2026-12-23)

## Sets (five signal kinds: ramp, wave, step, spike, drifting noise; chance 20%)
- **Practice** (tuning and choosing only): seed 101 (A, 150 windows), seeds 104-105 (B, 300 windows; seed 104 is B1).
- **Five test splits**, 150 windows each: seeds 2 (the old "126" set), 3 (the old "118" set), 11, 12, 13.
  Seeds 11-13 have never been generated.
- **Fresh 1,000** for the octonion lean: seed 1000, never generated.
- **Microsoft** (Azure LLM 2024, code or conversation): block2 files, 30 windows. Secondary; "no signal" is acceptable.
- `setup_bridge.py` touches practice seeds only. No test split, fresh set or Microsoft file is ever used for tuning.

## Scorer and bar
Leave-one-out nearest-centroid (cosine), as in every earlier round. The bar is the 34 frequency numbers alone,
no layer, on each set separately. It must reproduce 126 on seed 2 and 118 on seed 3 or the run stops.

## Setup, on practice only, then frozen in `tuned.json`
- Objective everywhere: accuracy on the scored job (practice A). No reconstruction term.
- Starting design: best of a 36-point grid (scaling identity or z-score; upload scale alpha in {0.3, 0.6, 1.0};
  bridge angle a in {pi/16, pi/8, pi/4}; later-round offsets beta in {0, pi/4}; round-0 offset pi/2).
- Then a (1+1) evolution strategy, 60 steps, seed 27027, over alpha (9), beta (9), a (11), step sizes
  0.08 / 0.15 / 0.08; of the accepted steps the one with the best accuracy on practice B1 is kept.
- Socket coefficients K, one socket at a time on practice A (core + that socket): x-sockets {0.11, 0.3},
  photosynthesis {0.5, 1.0}, switches {0.1, 0.25}, loops {0.1, 0.25}, marks 1.0 (acts through the switches).
- Scramble control: scale best of {0.1, 0.25, 0.5, 1, 2} by the same objective on practice A.

## Information check v2 (replaces the reconstruction check, on Jim's order of 12-23)
The old check asked the readout to beat a scramble at linear reconstruction of its input. A scramble at small
scale is nearly a linear copy of the input (0.99 by construction), so that bar says nothing about the job.
New check, **pass rule fixed now**: on practice B (300 windows), the core (bridge + TE, no other socket) must
score **within 5 points of the bar AND within 5 points of the scramble** on the scored job (15 windows of 300).
If it fails, one further setup round is allowed (a wider grid), stated in the report; if that fails too, the
scored run goes ahead and every circuit row is headed "failed the information check".

## Candidates, each on all five splits and on Microsoft
bar; scramble (no circuit); core with every controlled gate at angle 0 (no entanglement); plain bridge (no
sockets, TE multipliers off); core = bridge + TE; core + one socket at a time (switches, switches+marks, loops,
photosynthesis, octonion shadow, J3(O) collapse, genomic mosaic, carbon fold, synaptic fusion); frequency numbers
with the octonion numbers appended, no circuit.

## Verdicts, fixed now
gain = candidate minus bar, in windows, on each split. All five splits are printed.
- **HELPS**: mean gain is +5 points or more (7.5 windows), positive on all five splits, AND the candidate's mean
  beats the scramble's mean and the no-entanglement mean by 5 points each.
- **MATCHES / LUCK**: mean within 5 points of the bar, or the gain changes sign across splits.
- **WORSE**: mean gain is -5 points or lower.
- A socket's own effect = (core + socket) minus core, per split. If it changes sign across splits it is called luck.
  A socket is KEPT only if that effect is positive on all five splits and averages 3 points or more (4.5 windows).
  Nine sockets are tried: one narrow pass is "one of nine, weak".
- **Octonion lean** (appended, no circuit): REAL only if it beats the bar by 3 points or more on the fresh 1,000
  (30 windows) AND its gain is positive on all five splits. Otherwise NOT CONFIRMED.
- Microsoft: reported with its bar. Everything within 5 points of each other or of chance = NO SIGNAL.

## Also reported
Dial and direction test on every socket; streams (noise, shuffled, structured; slots SIMULATED, 2,560 spins,
seed 4242): run/skip, ms per window, errors.

## History, stated plainly
Build 5 setup round 1 (grid and step sizes as written above) FAILED information check v2 on practice B: core 79.0%,
bar 89.0%, scramble 90.7%, no-entanglement 77.3%, plain bridge 81.0% (kept as `setup_round1_failed_check_v2.json`).
Round 2, the one further round allowed: grid alpha in {0.6, 1.0}, a in {pi/8, pi/4, pi/2}, beta in {pi/8, pi/4, pi/2},
both scalings; evolution-strategy step sizes doubled (0.15 / 0.3 / 0.15). Everything else unchanged. Practice seeds only.
Build 4 (generic circuit, folder `../fused_tuned/`) was stopped by Jim's order before any test set was scored.
Its three setup attempts on practice data: reconstruction check failed each time (0.53, 0.66, 0.989 against a
scramble at 0.93, 0.99, 0.993); on the job itself the third attempt reached 89.0% on practice B against a bar of
89.0% and a scramble of 91.0%.
