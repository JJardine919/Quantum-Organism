# Fused layer, build 3: frequency numbers alone, bar locked at 126 (23 December 2026)

**Label: scaffold, not a verified organism.** Circuit simulated classically with numpy; no quantum advantage claimed.

Same build as `../fused_layer/` with one change: the circuit is fed the 34 frequency numbers alone (re-uploaded
across its 80 parameters). The 27 segment averages are no longer an input; sockets may still read the window.
Self-test passes; all live sockets still pass the dial and direction tests.

Rules and the bar were hashed into `LOCK.txt` at 03:10, before any candidate was run. Run:
`~/.voodoo/hive-venv/bin/python score_freq.py`

## Result: nothing beat the bar

Five signal kinds, chance 20%, right answers out of 150. "Fresh" is a set never generated before this run.

| | Dev | Test | Fresh |
|---|---|---|---|
| **The bar: 34 frequency numbers, no layer** | 125 | **126** | 118 |
| Circuit, no sockets | 116 | 108 | 100 |
| Circuit + best socket on dev (J3(O) collapse) | 120 | 104 | 98 |
| Control: circuit without the entangling step | 112 | 105 | 97 |
| Control: random scramble, no circuit | 129 | 121 | 118 |
| Frequency numbers + octonion shadow appended (best plain route) | 128 | 131 | 124 |

- The circuit is **worse than the bar** on both sets (by 12 points), with or without any socket.
- No socket beats the bar through the circuit. Appended to the plain numbers, every socket **matches** the bar;
  the best, octonion shadow, is +5 windows on test and +6 on fresh, short of the 8 needed.
- A random scramble with no circuit keeps the bar's score; the circuit loses 18 windows on the fresh set.
  So this circuit is not just "no help": it throws information away.

Microsoft service (secondary, 30 windows, chance 50%): bar 16/30 on test, circuit 15, greedy 16. No signal.

**Counted: nothing.**

## What this does and does not show

It shows that on this job, with this circuit and these placeholder coefficients, the plain frequency description
is the best thing in the folder. It does not show that no circuit or socket could ever beat it: the circuit's
shape and every coefficient named PLACEHOLDER_ are untuned, and this is one job. The octonion shadow's +5/+6 is
the only consistent lean in the table and is worth one more test on a bigger fresh set before anyone believes it.
