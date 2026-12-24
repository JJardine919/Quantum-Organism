# Build 6 (TEQA v3.0 TE circuit) scored test: rules written before any test or fresh set is scored (2026-12-23)

## Sets (five signal kinds; chance 20%)
- **Practice** (setup only): seed 101 (A, 150 windows), seeds 104-105 (B, 300 windows).
- **Five test splits**, 150 windows each: seeds 21, 22, 23, 24, 25. Never generated before this run.
  (Seeds 2, 3, 11, 12, 13 were scored under build 5, so they are not reused. Seed 2 is scored once for the bar
  only, as a check that it still reproduces 126.)
- **Fresh 1,000**: seed 2000, never generated. (Seed 1000 was seen under build 5.)
- **Microsoft** (Azure LLM 2024, code or conversation): block2, 30 windows. Secondary; "no signal" is acceptable.

## Scorer and bar
Leave-one-out nearest-centroid (cosine). The bar is the 34 frequency numbers alone, no layer, per set.

## Setup, practice only, frozen in `tuned.json` (objective: accuracy on the scored job, practice A)
- Grid of 8 on the master circuit: scaling identity or z-score; alpha in {0.5, 1.0}; beta in {0, pi/4}.
- Socket K for each x-socket: best of {0.11, 0.3} on practice A (master circuit + that socket).
- Scramble control (581 outputs): scale best of {0.1, 0.25, 0.5, 1, 2} on practice A.
- The bridge register is build 5's, frozen as it was. The mosaic is drawn once with seed 27027 and never redrawn.
- **Information check v2**, pass rule fixed now: on practice B the master circuit must score within 5 points of
  the bar and within 5 points of the scramble on the scored job. No extra setup rounds this time: pass or fail,
  the scored run goes ahead and circuit rows carry the result.

## Candidates, each on all five splits and on Microsoft
bar; scramble (no circuit); master circuit with no entangling gates; master circuit (spec wiring, no mosaic, no
shock, no other socket); master + one socket at a time: neural mosaic, genomic shock, steroid bridge register,
octonion shadow, J3(O) collapse, genomic mosaic, carbon fold, synaptic fusion; everything on.
Plain, no circuit: bar + ramp (1 number); bar + octonion numbers scaled 0.11 x confidence; bar + both.

## Verdicts, fixed now
gain = candidate minus bar, windows per split; all five splits printed.
- **HELPS**: mean gain +5 points or more (7.5 windows), positive on all five, AND mean beats the scramble's mean
  and the no-entanglement mean by 5 points each.
- **MATCHES / LUCK**: mean within 5 points of the bar, or gain changes sign. **WORSE**: -5 points or lower.
- A socket's own effect = (master + socket) minus master. KEPT only if positive on all five splits and +3 points
  or more on average. Changes sign = luck. Eight sockets tried: one narrow pass is "one of eight, weak".
- **Plain leans** (ramp; octonion numbers; both): each is REAL only if it beats the bar by 3 points or more on
  the fresh 1,000 (30 windows) AND its gain is positive on all five splits. Otherwise NOT CONFIRMED.
- Microsoft: reported with its bar; 30 windows cannot support a difference under 5 windows.

## Also reported
Dial and direction test on every socket; streams (noise, shuffled, structured; slots SIMULATED, 2,560 spins,
seed 4242); neural consensus (70% rule): how many windows answered and abstained on each split.
