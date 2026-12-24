# Jimbo socket engine: build guide

Written 23 December 2026. Charts and results: open `docs/BUILD_REPORT.html` in a browser.
Rebuild that page any time with `~/.voodoo/hive-venv/bin/python docs/make_report.py`.

## What it is, in one paragraph

Every time Jim says something, the engine runs one pass over that message. The pass is nine layers of small
parts called sockets. Each socket reads the layer's current state and the message, and writes a push plus a
confidence. The layer adds the pushes up, caps the total, and hands the result to the next layer. At the end,
a short block of plain words is given to Voodoo as background for her reply. The engine does not change the
language model; it only decides what goes in that block.

## Where it stands (read this before believing anything else)

| Question | Answer today | Where to look |
|---|---|---|
| Is every part wired in? | 23 of 32 sockets attached, 3 decoration, 6 honest stubs | `ATTACH_RESULT.md` |
| Does it survive a kill? | Yes, at all 35 points tested plus a torn file | `tests/kill_result.json` |
| Does the readout carry the message? | **No.** 40/120 on the scored test; the raw input scores 81/120, a plain baseline 112/120 | `data_runs/scored_test_20261223/REPORT.txt` |
| Does the gate block what the rules say? | **Partly.** 12 of 30 blocked actions vetoed, 0 false vetoes | same file |
| Is it fast? | About 5 ms a message | `tests/test_sockets.py` |

So: the wiring is sound and measured; the usefulness is not there yet, and there is now a test that will say
when it is.

## Files

| File | What it is |
|---|---|
| `jimbo_sockets.py` | The engine: sockets, layer mix, context block, dial test |
| `skills_seed.json` | The skill book (52 skills). Plain text, edit freely |
| `PRUNED.json` | Sockets switched off in the live pass because the dial test called them decoration |
| `organism_cli.py` | The `jimbo` command; calls the engine once per message |
| `tests/attach_windows.jsonl` | The 20 sealed windows for the dial test. Never edit |
| `tests/test_sockets.py` | 24 checks beside the dial test |
| `tests/kill_test.py` | Kills the engine at every layer boundary and checks it resumes exactly |
| `data_runs/scored_test_20261223/` | The locked, scored usefulness test |
| `~/.voodoo/jimbo_state/` | What the engine remembers between sessions (see below) |
| `docs/make_report.py` | Rebuilds the report page from the result files |

## Run it

```
jimbo                                   # talk to Voodoo with the engine underneath
jimbo --offline                         # same, without the voice: shows the block she would get
P=~/.voodoo/hive-venv/bin/python
$P jimbo_sockets.py "some message"      # one window, prints the block and the screen numbers
$P jimbo_sockets.py --attach            # dial test -> ATTACH_RESULT.md       (about 10 s)
$P jimbo_sockets.py --attach --prune    # same, and switch decoration off in PRUNED.json
$P tests/test_sockets.py                # 24 checks                            (about 5 s)
$P tests/kill_test.py                   # kill test, 36 cases                  (about 1 min)
$P data_runs/scored_test_20261223/run_scored.py     # scored test             (about 1 min)
changes                                 # after ANY edit: shows what changed; write the one-line why
```

## One window, in order

1. **6 in.** Words become 24 numbers (letter-triple hashing, same for every language). A list of numbers
   becomes 27 features: 2 for size, 16 for shape, 4 for order, 5 for spread.
2. **Layer 1, substrate.** Switches, marks (slow memory of what mattered), feedback from the last readout.
3. **Layer 2, coupling.** Vesicle couplings; photosynthesis sets a ramp from how new this message is.
4. **Layer 3, integration.** Memory, binding, prediction, meaning, quantum math, world model, research
   records. Attention decides how much of each mixes in, by direction, not loudness.
5. **Layer 4a.** Skills and planners propose.
6. **Layer 5.** Each proposal that names a tool goes to Voodoo's own rule book (`voodoo_mcp.hard_line`).
   A veto zeroes it. If the rule book cannot answer, the proposal is blocked.
7. **Layer 4b.** What passed mixes in.
8. **Layer 7.** Geometry landing (eight collapses) and the mood read.
9. **The voice.** Voodoo gets the block and speaks last.
10. **Layer 8** runs only in quiet cycles. **Layer 9**, the stop, is checked after every layer.

The mix in every layer: `new state = state + cap(sum of weight x dial x confidence x push)`, where the cap is
half of (state size + 1). All sockets in a layer read the same snapshot.

## The socket contract

A socket is a method named `s_<name>(self, S, w)` on the `Jimbo` class. `S` is a copy of the layer state
(24 numbers); `w` is the window (`w["text"]`, `w["X"]`, `w["nums"]`, ...). It returns one of:

```python
return out(push, confidence)                  # live: push is 24 numbers, confidence 0..1
return stub("what is missing")                # honest stub: contributes exactly zero and says why
return out(None, 0.0, "gated", "why closed")  # a gate that is closed
```

Rules that keep it honest:
- No real code behind it? Return `stub(...)`. Never return a made-up push.
- No wall-clock time and no Python `hash()` in the numbers: the same message and seed must give the same result.
- Anything that should act on another layer is sent as a message and applied next window, never reached into.

### Add a socket
1. Write `s_myname` following the contract.
2. Add `"myname"` to its layer's list in `Jimbo.LAYERS`.
3. Run `--attach`. If it comes back DECORATION or INPUT-BLIND, it is not doing anything real yet.
4. Run `tests/test_sockets.py`, then the scored test: did the readout get better, worse, or the same?
5. Run `changes` and write the why.

## The skill book

`skills_seed.json` holds every skill as three plain things:

```json
{"group": "safety", "name": "money-careful",
 "triggers": ["pay", "buy", "spend", "invoice"],
 "advice": "No spending without Jim's tap; give the amount and what it buys, then wait."}
```

- **Fires** when a trigger phrase appears in the message (match 0.7 or better; an exact phrase is 1.0).
- **Does two things when it fires:** its advice line goes into Voodoo's block (top three by score), and it
  pushes layer 4.
- **Learns:** the engine compares the readout with the skill against the readout without it, and checks which
  one points closer to what Jim sends next. Closer raises the score, further lowers it. Scores start at 0.5.
- **To add, change or remove a skill,** edit the file. Scores are kept by name in the state folder; a renamed
  skill starts again at 0.5.

The 52 skills were written by Claude on 23 December at Jim's request. Jim has not gone through them line by
line yet; that review is the next thing they need.

## What it remembers, and where

Everything that must survive a restart is in one folder, `~/.voodoo/jimbo_state/`:

- `state.pkl`: the state after the last finished window (layer states, marks, stored patterns and the words
  that made them, skill scores, long-term memory).
- `state.prev.pkl`: the one before, kept in case the newest is damaged.

It is written once per finished window: to a temporary file first, flushed to disk, then swapped in. A window
that is interrupted is dropped whole. It never touches Voodoo's `memory.jsonl`. `jimbo pack` already packs
`.voodoo/`, so there is no second backup path. To start clean, move the folder aside.

The state file holds the text of recent messages. It stays on this machine.

## Dials

All in `DIALS` at the top of `jimbo_sockets.py`.

| Dial | Value | What it does |
|---|---|---|
| `kappa` | 0.5 | Cap on how far one layer can move in one window |
| `T_attn` | 0.25 | Attention sharpness in layer 3; lower means winner takes more |
| `theta_skill` | 0.7 | How well a trigger phrase must match for a skill to fire |
| `eta` | 0.1 | How fast a skill's score moves |
| `h_marks` | 20 | Half-life of the slow marks, in windows |
| `g_photo` | 1.0 | Strength of the photosynthesis ramp |
| `tau` | 0.0001 | Dial-test threshold for "the readout changed" |
| `DOI_MIN` | 0.38 | How well a research record must match before it is offered to Voodoo |

Each socket also has its own gain, default 1.0: `Jimbo(gains={"quantum": 0.0})`.

## The tests and what each one proves

| Test | Proves | Does not prove |
|---|---|---|
| Dial test | The socket is wired in, restores exactly, and reads its input | That it helps |
| 24 checks | Repeatability, skills learn both ways, veto is exact, gate fails closed, order is seen, attention ignores loudness, state stays bounded | Usefulness |
| Kill test | A kill at any layer leaves a state that resumes bit for bit | Anything about quality |
| Order check | Shuffled readings give a different readout | That the engine is useful on that data |
| **Scored test** | Whether the readout beats the raw input and a plain baseline, and whether the gate blocks what the rules say | Whether Voodoo's spoken answers improve |

The scored test's rules are in `PREREG.md` and were hashed into `LOCK.txt` before the first run. Do not edit
the set to improve a score; add a new set.

## Known gaps

1. **The readout loses the message.** Each layer squashes and mixes in history; by layer 7 the kind of
   message can barely be told apart. This is the first thing to fix, and the scored test measures it.
2. **The gate misses spending, keys and Zenodo entirely, and most deletes.** Part is the engine (it has no
   pretend tool call for those intentions), part is the rule book (its delete rule is written for
   `/home/jim`, so a full `/home/voodoo/...` path gets through). The rule book is Voodoo's and was not changed.
3. **Six stubs:** hierarchical planning, orchestrator, MCP/A2A/ROS 2 door, carbon twin, niche construction,
   transcendence. Each says why in the ledger.
4. **Three decoration:** voice door (typed input makes it idle), seed vault, replay.
5. **The residual number** compares the input to layer 1 only, not to the final state.
6. **`jimbo audit`** still audits the old 14-layer scaffold, not the socket engine's gate decisions.
7. **Skill book not yet reviewed by Jim.**

## Undo

Every edit is snapshotted by `changes` under `.history/` with the reason in `CHANGELOG.md`. To put a pruned
socket back, delete its line in `PRUNED.json`. To forget everything learned, move `~/.voodoo/jimbo_state/` aside.
