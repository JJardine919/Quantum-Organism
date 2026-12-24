# Jimbo (organism): how it's built

Run it with `jimbo` or `organism` (same program).
See what changed with `changes`; see the exact lines with `changes -d`.

---

## The big picture

```
   YOU (talking into the C920 webcam mic)
     │
     ▼
 ┌──────────────────────────┐   ~/organism_src/dictate.py
 │ 1. EARS: dictation       │   runs in ~/.dictate-venv
 │  listens, waits for a    │   model: distil-large-v3 (Whisper, offline)
 │  pause, writes it down   │
 └────────────┬─────────────┘
              │ one line of text per thing you say
              ▼
 ┌──────────────────────────┐   ~/organism_src/organism_cli.py  (the boss file)
 │ 2. JIMBO / ORGANISM     │   runs in ~/.voodoo/hive-venv
 │  shows banner, runs the  │
 │  fusion once at start,   │──────────────┐
 │  then loops on your words│              │ once, at start-up
 └──────┬────────────┬──────┘              ▼
        │            │          ┌──────────────────────────┐ ~/organism_src/organism_fusion.py
        │            │          │ 3. 14-LAYER FUSION       │ seeded random math, no input
        │            │          │  L1-L14 numbers + gates  │ its layer-1 numbers set
        │            │          └──────────────────────────┘ Voodoo's STARTING mood
        │            ▼
        │  ┌──────────────────────────┐  ~/.voodoo/app/claude_collapse.py
        │  │ 4. VOODOO'S MOOD         │    └─ uses ~/.voodoo/app/aoi_collapse.py
        │  │  chaos / intent / mode   │  local math, no internet
        │  └────────────┬─────────────┘
        │               │ mood is passed along as context
        ▼               ▼
 ┌──────────────────────────────────┐  `voodoo -p -q --context "<mood>" "<what you said>"`
 │ 5. VOODOO'S ANSWER               │  ~/.voodoo/app/voodoo.py → Claude Code → Claude
 │  the real reply ("Sumo, ...")    │  full autonomy: can act on files without asking
 └──────────────────────────────────┘
```

Each turn, Voodoo's answer is fed back into its mood for the next turn
(`integrate_response`, 15% weight).

---

## The files, and what changing each one affects

| File | Part | Change it and you affect... |
|---|---|---|
| `~/organism_src/organism_cli.py` | Jimbo/organism CLI | every command, the banner (volleyball + anchor), the hands-free loop, what gets sent to Voodoo |
| `~/organism_src/organism_fusion.py` | 14-layer fusion | `run`/`audit` numbers and gates, the start-up line, **Voodoo's starting mood** |
| `~/organism_src/pack.py` | Voodoo backup | `jimbo pack` / `jimbo unpack`: what's saved, where packs go, how restore works |
| `~/organism_src/dictate.py` | Dictation (ears) | `dictate`, hands-free listening, model and accuracy |
| `~/.voodoo/app/claude_collapse.py` | Voodoo's mood | mood in Jimbo **and** in the real `voodoo` program |
| `~/.voodoo/app/aoi_collapse.py` | Voodoo's core math | **everything** mood-related: Jimbo, `voodoo`, Voodoo's Claude Code tools |
| `~/.voodoo/app/voodoo.py` | Voodoo program | Voodoo's answers in Jimbo and the `voodoo` command |
| `~/.voodoo/app/voodoo_mcp.py` | Voodoo's Claude Code tools | approvals, memory, Big J repair tools |
| `~/.local/bin/jimbo`, `organism`, `dictate`, `~/.voodoo/voodoo.sh` | launchers | which Python environment runs each program |

**Careful zone:** `aoi_collapse.py` and `claude_collapse.py` are shared by Jimbo
*and* the main Voodoo program. A tweak there changes both.

---

## Knobs you're likely to tweak

| What | Where | Now |
|---|---|---|
| Name and banner | `organism_cli.py`: `NAME`, `_BALL`, `_ANCHOR`, `banner()` | "Jimbo", volleyball + anchor |
| Words to quit hands-free | `organism_cli.py`: `cmd_full`, "goodbye voodoo" | goodbye Voodoo |
| What Voodoo is told about the mood | `organism_cli.py`: `ctx = ...` in `cmd_full` | mode, chaos, intent |
| Speech model | `dictate.py`: `MODEL` (or env `DICTATE_MODEL`) | distil-large-v3 |
| Words it should recognise | `dictate.py`: `HINT` | Voodoo, Big J, Lattice24, CO2e... |
| Pause before it stops listening | `dictate.py`: `listen(silence=1.2)` | 1.2 seconds |
| Longest single utterance | `dictate.py`: `listen(max_secs=30)` | 30 seconds |
| How loud before it counts as talking | `dictate.py`: `thresh = max(noise*3, 400)` | 3× room noise |
| Fusion seed | `jimbo --seed N` | 42 |

---

## Commands

| Command | Does |
|---|---|
| `jimbo` / `organism` | full build, hands-free voice, Voodoo answers |
| `jimbo --keyboard` | same, typing instead |
| `jimbo --offline` | mood only, no Claude |
| `jimbo run` / `talk` / `audit` | fusion only / mood only / honesty check |
| `dictate` / `dictate --test` | write down speech / check mic |
| `changes` / `changes -d` / `changes save "note"` / `changes log` / `changes map` / `changes undo FILE` | change tracking |
| `jimbo pack "note"` | save Voodoo (code, memory, lessons, Jimbo, launchers) to one file in `~/voodoo_packs/`, copied to any plugged-in drive with room |
| `jimbo unpack` / `unpack --list` / `unpack N` | put Voodoo back from the newest pack / list packs / pick one. Packs the current state first, so it can be undone |

**Packs leave out** `~/.voodoo/hive-venv` (430 MB of installed Python libraries). On a
fresh computer: run the stick's `RESTORE.sh` once, then `jimbo unpack`. pack/unpack run
before Voodoo's code is loaded, so they work even when her files are gone.

---

## Nothing gets lost: automatic change log

A Claude Code hook (`~/.claude/settings.json`, PostToolUse) runs `changes auto`
after every edit made through Claude Code, including Voodoo's, since she works
through it. When a tracked file changed, it:

1. saves a snapshot in `~/organism_src/.history/` (the version before is always kept),
2. adds an entry to `~/organism_src/CHANGELOG.md`: time, **who** (Voodoo or a Claude
   Code session), files, lines added/removed, what it affects,
3. tells whoever made the change to write a one-line **why** in that entry.

To get something back: `changes undo FILE` (latest earlier version), or
`changes show SNAPSHOT` to see a change, then copy from `.history/SNAPSHOT/`.

Not caught: edits made by hand in a text editor. Run `changes` to see those and
`changes save "note"` to record them.

---

## The real 15-layer organism (installed 2026-12-21, wired into Jimbo 2026-12-23)

The release of 19 December 2026 lives in `~/organism_src/organism15/`:

- code: `organism14.py` (all 15 layers), `voodoo_cli.py` (its command line), and the
  layer modules beside them; unchanged from `organism_code_2026-12-19.zip`
- documents: `organism15/release/` (README, ARCHITECTURE, BUILD_SPEC, CHECK_RESULT,
  EDGE_RESULT, CHIP_RESULT, BIG_J_WITHHELD, SHA256SUMS and the zip itself)
- command: `organism15 run | chat | check | edge | record | collect`
  (launcher `~/.local/bin/organism15`, runs in `~/.voodoo/hive-venv`)
- packages added to `~/.voodoo/hive-venv`: qiskit 2.6.3, qiskit-aer 0.18.4, dwave-samplers 1.9.0

**It runs.** `organism15 check` on this machine, 2026-12-21: 34 pass, 0 warn, 0 fail (274 s).
The release leaves out Big J's `genome_lab.py`, `j3o.py` and `teqa_wiring/bigj_quantum_te.py`;
they were copied in from the Expansion drive (`home/jimmy/organism code/`, the folder the
release was built from). They are restricted Big J source: keep them out of anything shared.

It has its own copies of `aoi_collapse.py` and `claude_collapse.py`, different from the
ones in `~/.voodoo/app/`. Jimbo and `voodoo` still use the `~/.voodoo/app/` ones.
**Wired in 2026-12-23** (`organism15_link.py`): `jimbo` starts organism15 in its own process (its
`claude_collapse.py`/`aoi_collapse.py` differ from `~/.voodoo/app`'s, so never import both in one Python).
Start-up waits for one pass (~25 s at 80 ticks) and prints its 22 gates. Each message queues a pass in the
background; Voodoo's `--context` gets the socket readout plus an ORGANISM15 block from the newest FINISHED pass,
labelled with the message it came from (usually one behind). Flags: `--o15-ticks N`, `--no-o15` (old scaffold
line). Log: `~/.voodoo/organism15_link.log`. Known limit: its state barely moves with the message (12-23: three
different messages all DIRECT, chaos 1.63-1.67); the context block tells Voodoo so. Not yet scored against a scramble.

---

## Socket engine (JIMBO_SOCKET_SPEC v2, built 2026-12-22)

- `jimbo_sockets.py`: one fused pass per thing Jim says, 32 sockets over layers 1–8, layer 9 clean stop.
  Its readout block is what Voodoo gets as `--context` in the full build (replaces the start-up seed line).
- Layer 5 ethical check calls `voodoo_mcp.hard_line`, the same rule book as Voodoo's gate.
- `python jimbo_sockets.py --attach [--prune]` runs the gain-to-0 test on the sealed set
  `tests/attach_windows.jsonl` (sha256 in `tests/attach_windows.sha256`) and writes `ATTACH_RESULT.md`.
  `--prune` switches decoration sockets off via `PRUNED.json` (delete an entry to put one back).
- Long-term memory: `~/.voodoo/jimbo_ltm.npz`.

### Rework 2026-12-23 (ten review agents, three ideas added, weak parts cut)

Added:
1. **Words in Voodoo's context, not socket numbers.** `readout_block` now gives her: what was heard, the
   closest open research record (matched in 256 numbers, bar `DOI_MIN`), the earlier message this one
   resembles, what the gate vetoed, and what is not running. Socket numbers go to Jim's screen only
   (`screen_block`). Restricted record titles never go in the block.
2. **Numeric windows carry shape and order.** `num_features`: 2 size + 16 shape + 4 order + 5 distribution
   numbers. Shuffling readings now changes the readout. `size_only` on a window is the control run.
3. **Wrong-input test.** The dial test also shows each socket the window 7 places on; a socket that pushes
   the same whatever it is shown is named INPUT-BLIND.

Fixed:
- Skills now learn from a real outcome: readout with the skill vs without it, scored against what Jim
  sends next (`learn_skills`). Before, every skill got the same number.
- The quantum socket calls the release code (`organism15/l3_quantum.py`: `te_state`, `mps`, `zx_check`).
  Before, it was inline math that called none of it.
- The veto cannot be pruned out, and a gate that errors blocks.

Taken out:
- The ranked energy budget (`B`, `B_min`, "skipped"): it saved under 0.2 ms and switched sockets off for good.
- Input size from photosynthesis energy (novelty only now): size was leaking through the layer-2 door.
- Hierarchical planning and transcendence are stubs, with the reason in the ledger.
- Lindblad and J3(O) from the layer-3 quantum list (J3(O) stays in layer 7).

Second pass, same day (the four open items, then skills and documents):
- **Scored test** (`data_runs/scored_test_20261223/`, rules locked first): the layer-7 readout scores 40/120,
  the raw input 81/120, a plain baseline 112/120. Verdict by the locked rule: the engine loses information.
  The gate vetoed 12 of 30 blocked actions (0 false vetoes): fail.
- **State folder** `~/.voodoo/jimbo_state/` (`state.pkl`, `state.prev.pkl`), one atomic write per finished
  window; `tests/kill_test.py` passes 36/36. Replaces `jimbo_ltm.npz` (read once, no longer written).
  The stop path is now checked after every layer.
- **Attention** scores by direction (agreement with the consensus), so a socket 100x louder gets the same weight.
- **Skill book** `skills_seed.json`: 52 skills, phrase triggers at the spec's 0.7, advice lines shown to Voodoo.
  Written by Claude at Jim's request; not yet reviewed by Jim.
- **Documents:** `docs/BUILD_GUIDE.md` and `docs/BUILD_REPORT.html` (charts; rebuild with `docs/make_report.py`).

Checks: `tests/test_sockets.py` (24), `tests/kill_test.py` (36), the dial test, the scored test.

## Single-layer scaffolds (2026-12-23, not wired into `jimbo`)

- `single_layer/`: Jim's single perception layer file with fixes (original kept as `single_layer_original.py`).
  One-socket-at-a-time scored test: no socket earned a place; 6 of 13 sockets only rescaled the state.
- `fused_layer/`: rebuilt as one simulated 10-qubit circuit per window; text enters the same parameters;
  8 live sockets all pass dial + direction tests. Locked verdict "helps" on signal kinds (86/150 vs 64/150),
  but controls afterwards show a random scramble does as well and 34 frequency numbers alone score 126/150.
  Read `fused_layer/REPORT.md`.
- `fused_freq/`: same layer fed the 34 frequency numbers alone, with the bar locked at 126/150 (those numbers
  with no layer). Nothing beat the bar: the circuit is 12 points worse on test and fresh sets; every socket
  appended to the plain numbers only matches it. Read `fused_freq/REPORT.md`.
- `fused_tuned/`: build 4, a generic tuned circuit; stopped on Jim's order before any test set was scored.
- `fused_bridge/`: build 5, the transposable elements fused to the Stanozolol bridge (16 qubits, wiring read in
  place from `organism15/steroid_bridges.py`), with switches, marks and loops attached at the bridge. All sockets
  attached; the bridge core is 11 points under the bar on five splits. Synaptic fusion earned a place (+13 points
  over the core) but its lift is one plain number, the ramp, which helps with no circuit. Read `fused_bridge/REPORT.md`.
- `fused_teqa/`: build 6, the TE circuit from Jim's TEQA v3.0 spec (33 TE qubits, the spec's entanglement map,
  7 mosaic neurons, genomic shock, 70% consensus) with the bridge as a side register. First circuit to pass the
  information check; matches the bar on five fresh splits; entanglement, mosaic, shock and bridge add nothing.
  Synaptic fusion and octonion shadow earned a place. Plain frequency numbers + ramp + octonion numbers score
  939/1,000 against 873 with no circuit (confirmed by a rule set beforehand). Read `fused_teqa/REPORT.md`.
- `data_runs/real_test_20261223/`: the two leans on real data (Google 2019 power, which of 8 cells, locked first).
  Neither the ramp nor the octonion numbers added anything (+0.0 points). A scrambled multiplication table does as
  well as the octonion one on synthetic data too (915 vs 920 of 1,000), so the octonion algebra is not what helped.
  Read `data_runs/real_test_20261223/REPORT.txt`.
- `data_runs/combo_check_20261223/` (locked first, fresh seed 4000): TE circuit + synaptic fusion + octonion shadow
  scores 937/1,000, plain numbers 930, and a random cosine scramble of the SAME inputs 937. The circuit equals a
  random feature map; the gain is the input numbers, not the circuit. Read `RESULT.txt` there.

**Jim's real TE engine is TEQA v3.5 (frozen 2026-10-08), at `~/branch_work/teqa_v35_frozen/`.** The `fused_*` folders
above are stand-ins written on 12-23, not that engine. On 12-23 its `MANIFEST.sha256` and reference recording
(`~/branch_work/teqa_learning/raw.json`) were restored from the drive backup; smoke test on the drive copy 100/100.
Real-bar test (`data_runs/teqa35_real_20261223/`, locked first): BTC, ETH, EURUSD 5-minute, one hour ahead:
45.6% right on acted calls frozen, 46.7% learning; did not beat a coin or the plain rules.
Its down lean is traced (`LEAN.txt` there): the vote counts 1s against 0s from an all-zero start, so quiet = down, and
the elements' up/down signs barely reach the measurement. Not fixed; the engine is unchanged.

## Honest status

- The 14-layer fusion is a scaffold: it takes no input, and gates L11–L14 are
  hard-coded to pass (`jimbo audit` shows this). It now only prints the start-up line; the socket
  engine above does the per-message work. The real answers still come from Voodoo (Claude).
- Socket engine (after the 12-23 rework): 23 attached, 0 input-blind, 3 pruned as decoration (voice door
  for typed input, seed vault, replay), 6 honest stubs (hierarchical planning, orchestrator, MCP/A2A/ROS 2
  door, carbon twin, niche construction, transcendence). "Attached" means the dial moves the readout, it
  restores exactly, and the socket reads its window.
- **It is not useful yet, and that is measured:** on the scored test the readout tells less about the message
  than the raw input does (40 vs 81 of 120), and the gate catches 12 of 30 actions the rules say to block
  (none of spending, keys or Zenodo). What reaches Voodoo that does help is in words: the skill advice lines,
  vetoes, recall and the closest record.
- Known gaps in the rule book itself (`voodoo_mcp.hard_line`, not changed here): the delete rule is written
  for `/home/jim`, so `rm -rf /home/voodoo/...` with a full path is not caught (the `~` form is).
- Voodoo runs with full autonomy and has edited this code itself (the Jimbo
  rename, 2026-12-21). That's why `changes` exists: run it to see anything it touched.

- 2026-12-23 `single_layer_jimbo/score_fd/`: front door rebuilt (state starts from 27 frequency numbers, now default; `--front-door segments` = old). Locked test seed 44: freq door 75/150 vs old door 51, but plain frequency numbers alone 83 (RAW+FREQ 85). Sockets beat a random scramble (75 vs 58) but not the bar; math core off scored 81. Verdict: FRONT DOOR FIXED, SOCKETS STILL DON'T EARN.
- 2026-12-23 `single_layer_jimbo/score_5seed/`: locked 5-seed ablation (seeds 5101-5105, shapes only, mosaic steps 6). SOCKETS DO NOT EARN: no arm beat the per-seed frequency bar and junk swap by 5 on 4/5 seeds (best 1/5). Carry 0.5 loses to carry 0 on 5/5 seeds; 0 vs 0.25 no clear winner. Math core off beats all-on at carry 0 on 5/5 seeds (+1..+7); no single piece owns it; only hadamard_cross at carry 0.5 meets DRAGS; e8_f4 leans the other way. Engine file not changed.
- 2026-12-23 `single_layer_jimbo/score_stream/`: first STREAM job (steady/leak/drift, 15 streams x 10 windows, leave-one-stream-out, chance 50), locked, seeds 6211-6215, calibration seed 6200 bars only. Averaging helps (plain running average of RAW+FREQ 515-531 vs 479 no memory). Jimbo carry 0.5 beats carry 0 on 5/5 seeds (+3..+12) but only 3/5 by the locked 5, so NO CLEAR CARRY SETTING. SOCKETS DO NOT EARN (0/5 everywhere): Jimbo all-on L0.5 391 vs plain average 531; all sockets at 0 scores 408, above all-on; old segment door 448 beats freq door (log power loses the leak direction). Pieces on trial: all UNDETERMINED. Engine not changed.

- 2026-12-23 Plan B on real data (data_runs/planB_power_20261223, locked, domain splits 11-15 + time): plain freq+level+segment numbers with a causal running average, no sockets/circuit. Google power 8 cells (chance 12.5%): old freq bar 29.2%, B no memory 46.8%, B avg 0.5 56.3% (time 64.1%), B avg 0.8 63.7% (time 75.7%, reported only). B WORKS: YES (+24 to +30 every split). MEMORY HELPS: YES (+6.5 to +12). Biggest miss in every earlier build: freq numbers are scale-free and threw away the power LEVEL. Same windows as real_test, fresh splits only.
- 2026-12-23 VOID: the line above (bar 29.2, B 56.3 / 63.7, time 64.1 / 75.7) used unsorted rows, so it does not count. NEW BAR, time-sorted and locked (data_runs/planB_sorted_20261223, seeds 21-25): running avg 0.8 on freq+level+segment numbers, domain mean 92.39, time split 68.88. real_test_20261223 and trained_circuit_20261223 read the same files unsorted, so their Google-power numbers are suspect too.
- 2026-12-23 Plan B on real price bars (data_runs/planB_markets_20261223, locked, same trials as TEQA v3.5, last 30% by time per market, 629 test trials): up/down one hour ahead. B0 50.2%, avg0.5 50.6%, avg0.8 48.0% pooled; always-up 55.3%, reverse 52.5%; TEQA frozen acted 41.0% on the same test trials. All three B arms DO NOT BEAT (needed >54.0% and >=57.3%). Plan B is a coin on markets; it wins on power (a stable "which source" job), not on direction. Price LEVEL deliberately not used.
