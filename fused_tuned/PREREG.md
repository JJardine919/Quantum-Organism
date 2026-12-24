# Build 4 scored test: rules written before any test or fresh set is scored (2026-12-23)

## Sets (five signal kinds: ramp, wave, step, spike, drifting noise; chance 20%)
- **Practice** (tuning and choosing only): seeds 101-103 (set A, 450 windows) and 104-105 (set B, 300 windows).
- **Five test splits**, 150 windows each: seeds 2 (the old "126" set), 3 (the old "118" set), 11, 12, 13.
  Seeds 11-13 have never been generated before.
- **Fresh 1,000** for the octonion lean: seed 1000, 200 per kind, never generated before.
- **Microsoft** (Azure LLM 2024, code or conversation): block2 files, 30 windows. Secondary; "no signal" is an acceptable answer.
- No test split, the fresh 1,000, or Microsoft block2 is touched by `setup_circuit.py`. Ever.

## Scorer
Leave-one-out nearest-centroid (cosine), the same as every earlier round.

## The bar
The 34 frequency numbers alone, no layer, scored on each set separately. It must reproduce 126 on seed 2 and
118 on seed 3 or the run stops.

## Setup, on practice only (`setup_circuit.py`), then frozen in `tuned.json`
- Scaling: one of two, chosen on practice A: identity (the frequency numbers already lie in [-1, 1]) or
  z-score with practice A mean and spread, clipped at 2.5 and divided by 2.5. Either way every number is in [-1, 1].
- Starting design: best of a 20-point grid on practice A (2 scalings x block scale alpha in {0.05, 0.1, 0.15, 0.3, 0.6}
  x ring phase in {pi/2, pi}; all angle offsets pi/4).
- Circuit coefficients alpha (4), phi (4 ring phases), beta (80 angle offsets): (1+1) evolution strategy from that
  start, 400 steps, seed 27027, step sizes 0.03 / 0.2 / 0.08, objective on practice A = accuracy + 0.5 x R2, where
  R2 is the 5-fold ridge score (readout columns standardised) for recovering the 34 inputs from the 435 readout
  numbers. Of the accepted steps, the one with the best objective on practice B is kept.
- Socket coefficient K for each socket: best of {0.11, 0.3, 1.0} on practice A, circuit + that socket.
- Scramble control gets the same care: its scale is the best of {0.05, 0.1, 0.25, 0.5, 1, 2} on practice A by the same objective.
- **Information check** on practice B: R2 of the tuned circuit must be higher than R2 of the scramble.
  If it is not, that is reported first and the circuit route is marked "failed the information check".
- History, stated plainly. All of it on practice data only, before this file was hashed, with no test split scored:
  attempt 1 (75-number readout, zero angle offsets) FAILED the check, circuit 0.53 against scramble 0.93;
  attempt 2 (readout widened to all one- and two-qubit expectations, 435 numbers) FAILED, 0.66 against 0.99.
  Both are kept as `setup_attempt*_failed_info_check.json`. Causes found on practice data: zero angle offsets
  leave the readout flat for small inputs; the recovery score depended on the readout's scale (now standardised);
  z-scoring the inputs cost the plain numbers 5 points by itself (identity scaling added as an option).
  Attempt 3 is the setup described above. **If attempt 3 also fails the check, no fourth attempt is made:**
  the scored test runs as written and every circuit row is headed "failed the information check".

## Candidates, each scored on every split
bar; scramble (no circuit); circuit with no entanglement (phi = 0, everything else the same); circuit with no
sockets; circuit + each socket, one at a time (7); frequency numbers + octonion numbers appended, no circuit.

## Verdicts, fixed now
gain = candidate minus bar, in windows, per split. All five splits are printed.
- **HELPS**: mean gain over the five splits is +5 points or more (7.5 windows), the gain is positive on all five,
  AND the candidate's mean also beats the scramble and the no-entanglement circuit by 5 points each.
- **LUCK / NO EFFECT**: the gain changes sign across the five splits, or the mean is within 5 points of the bar.
- **WORSE**: mean gain is -5 points or lower.
- Seven sockets are tried through the circuit: a single narrow HELPS is "one of seven, weak".
- **Octonion lean** (appended, no circuit): REAL only if it beats the bar by 3 points or more on the fresh 1,000
  (30 windows) AND its gain is positive on all five splits. Otherwise NOT CONFIRMED.
- Microsoft: reported with its bar. Within 5 points of chance on both = NO SIGNAL.

## Also reported
Dial and direction test on every socket; streams (noise, shuffled, structured, slots simulated with seed 4242,
2,560 spins, labelled simulated): run/skip, ms per window, errors.
