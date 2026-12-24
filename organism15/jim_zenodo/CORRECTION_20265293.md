# Correction block — 10.5281/zenodo.20265293

*"Moonshine Grading v2: Recalibrated Thresholds"*

Ready to paste into the Zenodo description. **Not uploaded.** Drafted
2026-07-30 from the runs in `~/zenodo_46_50/r46_moonshine/`.

---

## CORRECTION (2026-07-30): the held-out false-positive rate is 17%, not 0.05%

This record reports a **0.05% false-positive rate** for the recalibrated
Grade-3 cut. That figure was measured on the same 1,000 runs used to tune the
threshold. It is therefore in-sample, and it is not resolvable at that sample
size: 1,000 runs can distinguish "zero events observed" from nothing finer, so
0.05% is a floor artifact rather than a measurement.

The measurement has been redone out-of-sample on fresh Gaussian noise the
threshold was never tuned against, using **the grader deposited with this
record** (`moonshine.py`, md5 `a46f4da2322e9cbdf494f01acc84bb65`, dated
2026-05-17, carrying this record's own 0.90 / 0.50 / 0.28 thresholds).

### Result — 25,000 held-out negatives, 24,000 pooled positives, per input norm

| ‖v‖ | FPR @ 0.90 | TPR @ 0.90 | TPR − FPR | vs the published 0.05% |
|---|---|---|---|---|
| **8.0** — this record's own stated operating point | **17.088%** [16.63, 17.56] | 21.904% | **+4.82 pts** | **≈ 340×** |
| 1.0 | 99.776% [99.71, 99.83] | 99.633% | **−0.14 pts** | ≈ 2,000× |

**The headline figure is the ‖v‖ = 8.0 row**, because this record's own
calibration note defines its operating regime as one where "pure noise
produces unified_confidence ≤ 0.65"; at ‖v‖ = 8.0 the measured mean noise
score is 0.678, matching that regime. The ‖v‖ = 1.0 row is included because
the Grade-3 rate is strongly magnitude-dependent and a single number without
its norm is not interpretable — it shows how far the failure can go, not the
typical case.

At the record's own operating point the false-positive rate is therefore
**about 340× the published figure**, measured out-of-sample.

### What survives and what does not

**The grader does discriminate — weakly.** At ‖v‖ = 8.0 the true-positive rate
exceeds the false-positive rate by **4.82 points** (21.9% vs 17.1%). That is a
real signal and it is not being retracted. But it is a far cry from a 0.05%
false-positive rate: roughly one noise input in six is graded 3.

**At ‖v‖ = 1.0 the discrimination disappears entirely** and reverses
(−0.14 pts): the grader assigns Grade 3 to essentially every input, signal or
noise. The score is `unified_confidence × alignment × (1 + total_betti/24)`
with an **uncapped** multiplier; at that norm a typical noise sample has
total_betti ≈ 80, so the multiplier reaches ≈ 4.3 and noise scores land near
2.3 — about 2.5× above a cut of 0.90. No threshold in [0, 1] separates the
classes there.

**The 0.70 → 0.90 recalibration bought less than it appears.** At ‖v‖ = 8.0 it
cut false positives from 39.3% to 17.1%, at a cost of true positives falling
from 46.1% to 21.9% — a 22.2-point FPR gain for a 24.2-point TPR loss. The
raise traded away slightly more signal than noise; it moved the operating
point along the ROC curve rather than improving separation.

### Disposition

0.05% false-positive claim: **withdrawn** — in-sample and unresolvable at
n = 1,000. The out-of-sample figure at this record's own operating point is
**17.1%** [16.6, 17.6].
Grade-3 threshold raise 0.70 → 0.90: **stands as a description of the code**,
but is **not an improvement in separation** — it cost marginally more true
positives than false positives.
Discriminative validity: **qualified, not withdrawn** — a real but weak
+4.8-point margin at ‖v‖ = 8.0, vanishing to −0.14 points at ‖v‖ = 1.0.
Any Grade-3 figure quoted without its input norm: **not interpretable.**
The moonshine construction and J-invariant shell mapping: **not assessed
here**; this correction concerns the grading claim only.

### Provenance of every figure above

| figure | file |
|---|---|
| paired re-run at ‖v‖ = 8.0 (headline) | `r46_moonshine/regrade_original_v8.json` |
| paired re-run at ‖v‖ = 1.0 | `r46_moonshine/regrade_original_v1.json` |
| measurement harness | `r46_moonshine/regrade_original.py` |
| grader under test | `from_windows/drive_other_folders/aoi_shell/core/moonshine.py` (md5 `a46f4da2…`, 2026-05-17) |
| first-pass run (reconstruction-based, superseded) | `r46_moonshine/results_C_asdisk_v1.json`, `run_all.log` |
| grader-hunt audit trail and provenance caveats | `~/zenodo_46_50/STATUS.md` |

**Provenance caveats, stated because they bound this correction:**

1. *The grader.* No `20265293.zip` was ever downloaded to this machine and the
   live record was not fetched, so the file identified above is matched to the
   deposit by its calibration date (2026-05-17) and by carrying the exact
   0.90 / 0.50 / 0.28 thresholds this record is named for — **not** by
   comparison against the deposit's own file manifest. If the deposit shipped
   a different file, these figures move.
2. *The engine.* The false-positive rate depends on the collapse engine and the
   grader jointly. The grader above is identified; the engine used
   (`engine_v2_asdisk`, the 2026-04-21 fano-engaged build) is only the nearest
   matching artifact on disk and its correspondence to the deposit is **not**
   established. These figures rest on a located grader and an unverified
   engine.
