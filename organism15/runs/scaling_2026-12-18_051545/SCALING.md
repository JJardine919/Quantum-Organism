# Scaling demo: where this box stops computing the genome circuit exactly (18 Dec 2026)

Script: `scaling_demo.py` (organism code). Input: the organism's final 42-TE genome
from run 2026-12-18_035213 (the one that ran on ibm_kingston). Everything exact, no
truncation. Machine: GMKtec K12, 16 threads, ~3 GB free RAM; per-run limits 240 s and 2.5 GB.

Depth 1 is the exact circuit that ran on the chip; it matches the organism's own
values to 9.4e-13. Depth L repeats the genome block L times with a CX brickwork
between neighbouring TEs after each block (the brickwork is added for this demo, to
spread entanglement across the whole genome).

## A. Width: full statevector of the chip circuit, n qubits

| qubits | time | memory |
|---|---|---|
| 16 | 0.15 s | 1 MB |
| 20 | 0.20 s | 16 MB |
| 24 | 2.84 s | 256 MB |
| 26 | 11.7 s | 1 GB |
| 28 | **out of memory** | needs 4 GB |
| 42 (whole genome) | not possible | 64 TiB (16 bytes x 2^42) |

## B. Depth: all 42 qubits, exact matrix-product-state

| depth | CX gates | time | max bond | memory |
|---|---|---|---|---|
| 1 (chip circuit) | 20 | 0.00 s | 8 | 12 KB |
| 2 | 81 | 0.05 s | 48 | 267 KB |
| 3 | 122 | 3.6 s | 304 | 5.6 MB |
| 4 | 162 | 26 s | 623 | 26 MB |
| 5 | 203 | 116 s | 843 | 37 MB |
| 6 | 243 | **over 240 s** | - | - |

Each extra layer costs this box roughly 4-8x more time.

## What this shows and what it doesn't

Shows: the circuit the chip ran is easy (instant, exact). Make it a few layers deeper
and this mini PC can't keep up: depth 6 is past its 4-minute budget, and holding the
whole 42-qubit state at once would take 64 TiB.

Doesn't show: that classical computing can't do it. A bigger machine, a GPU cluster or
smarter methods (light-cone tricks for single-qubit readouts, tensor-network
contraction) go much further. This is "where this box chokes", not quantum advantage.
