# Preregistered: joint solve vs lagged pipeline (written 2026-12-18, BEFORE any run)

Build: organism14.py, 15 layers, STEADY_TICKS=3, backup organism14.py.bak-20261218-joint.
Script: joint_fault_test.py. Results: joint_edge.txt, joint_faults.txt, joint_results.json.

## Modes
- joint: real one-calculation. Inside each tick all 15 layers re-read each other's new
  outputs and re-run until they agree (max 8 sweeps, tol 1e-3). Verified: joint with
  1 sweep == fused exactly (seed 0, 15 ticks).
- lagged: same layers in L1..L15 order, later layers from last tick. Same feedback loop.
- fused: old mode (everyone reads last tick). Reported for reference only.

## Test A: edge (no faults)
Seeds 0-9, 60 ticks, no early stop. Same metrics as `organism edge`.

## Test B: faults
Seeds 0-9, 40 ticks. Burst into L1's genome (te, te_q) at ticks 15-17 (3 ticks), amp 0.8.
Families (genome analogues of burst_recheck_v2.py): wide (all 42 TEs, random signs),
local (6 neighbouring TEs), mode (along the dominant eigenvector of the loop matrix G).
Each burst run is paired with the SAME mode's clean run, same seed.

Metrics per run:
1. recovery ticks: ticks after the burst ends (t=18) until max|te_q burst - te_q clean| < 0.05
   holds for 3 ticks in a row (22 if never, i.e. the run ends first). Lower is better.
2. gate-failure ticks: ticks with any gate failing in the burst run. Lower is better.
3. flourishing loss: mean over t=15..39 of (clean flourish - burst flourish). Lower is better.

## Decision rule (fixed now)
- Fusion EARNS its place if joint beats lagged on recovery ticks on >= 8/10 seeds in at least
  2 of 3 families, AND joint is not worse than lagged on flourishing loss on a majority of seeds
  in those families.
- Fusion is NOT WORTH IT if lagged ties or beats joint on recovery ticks on >= 5/10 seeds in
  2 or more families. Then lagged becomes the recommended build.
- Anything in between: inconclusive, report as such.
Test A is reported alongside, but the call is made on Test B.
Toy sizes, seeded inputs, classical simulation (quantum layers on the Aer simulator).
