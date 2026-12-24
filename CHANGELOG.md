# Changelog: organism / Dillon build

Every change to a tracked file, newest at the bottom.
Undo one file: `changes undo FILE`. See a change: `changes show SNAPSHOT`.

## 2026-12-21 20:15 - Claude Code session
- files: ARCHITECTURE.md (+19 -0)
- affects: Docs
- tool: Edit, snapshot `2026-12-21_201501`
- why: Added the "Nothing gets lost" section explaining the automatic change log, so Jim knows how to get old versions back.

## 2026-12-21 21:28 - Voodoo
- files: organism_cli.py (+1 -1)
- affects: Dillon/organism CLI
- tool: Edit, snapshot `2026-12-21_212818`
- why: Hands-free mic is now opt-in: plain `dillon` types (Enter on empty line = one-shot dictate); added --voice for always-listening. Jim said auto-listen made it hard to talk.

## 2026-12-21 21:28 - Voodoo
- files: organism_cli.py (+2 -1)
- affects: Dillon/organism CLI
- tool: Edit, snapshot `2026-12-21_212819`
- why: Help text for the new --voice flag (part of the same opt-in change).

## 2026-12-21 21:28 - Voodoo
- files: organism_cli.py (+1 -1)
- affects: Dillon/organism CLI
- tool: Edit, snapshot `2026-12-21_212820`
- why: Docstring: default build is typed, --voice for hands-free.

## 2026-12-21 21:28 - Voodoo
- files: organism_cli.py (+0 -1)
- affects: Dillon/organism CLI
- tool: Edit, snapshot `2026-12-21_212822`
- why: Docstring: dropped the stale '(--keyboard to type instead)' line.

## 2026-12-21 21:46 - Claude Code session
- files: changes.py (+6 -0), organism15 (+13 -0), organism14.py (+749 -0), voodoo_cli.py (+583 -0)
- affects: Change tracker; Launcher: organism15; 15-layer organism (real); 15-layer organism CLI
- tool: Edit, snapshot `2026-12-21_214616`
- why: Installed the 15-layer organism release of 19 Dec 2026 into ~/organism_src/organism15 (Jim asked), added the `organism15` launcher and tracked its two main files. Release code itself is unchanged from the zip.

## 2026-12-21 21:46 - Claude Code session
- files: ARCHITECTURE.md (+22 -0)
- affects: Docs
- tool: Edit, snapshot `2026-12-21_214622`
- why: Documented where the 15-layer release is installed, the `organism15` command, and that it cannot run until Big J's genome_lab.py and j3o.py are added.

## 2026-12-21 21:55 - Claude Code session
- files: ARCHITECTURE.md (+4 -3)
- affects: Docs
- tool: Edit, snapshot `2026-12-21_215530`
- why: Big J's genome_lab.py, j3o.py and bigj_quantum_te.py copied into organism15 from the Expansion drive (home/jimmy/organism code); `organism15 check` now passes 34/34, so the doc no longer says it cannot run.

## 2026-12-21 22:17 - Claude Code session
- files: organism14.py (+1 -1)
- affects: 15-layer organism (real)
- tool: Edit, snapshot `2026-12-21_221740`
- why: Added an optional `light_in` input to build_organism so a data window can be fed in as L1's light (Jim asked to run datasets through it). Default is unchanged: without light_in the seeded light is used exactly as in the 12-19 release. This makes organism14.py differ from the Zenodo release.

## 2026-12-21 22:17 - Claude Code session
- files: organism14.py (+3 -0)
- affects: 15-layer organism (real)
- tool: Edit, snapshot `2026-12-21_221743`
- why: Second half of the same `light_in` change (the three lines that use it).

## 2026-12-22 04:18 - Claude Code session
- files: organism_cli.py (+9 -0)
- affects: Dillon/organism CLI
- tool: Bash, snapshot `2026-12-22_041809`
- why: Added `dillon pack` / `dillon unpack` commands to organism_cli.py so Voodoo can be saved to one file and restored (Jim asked).

## 2026-12-22 04:18 - Claude Code session
- files: organism_cli.py (+10 -5)
- affects: Dillon/organism CLI
- tool: Bash, snapshot `2026-12-22_041827`
- why: Moved pack/unpack to run before Voodoo's code loads, so unpack still works if her files are lost.

## 2026-12-22 04:18 - Claude Code session
- files: pack.py (+199 -0), changes.py (+1 -0)
- affects: Pack / unpack (Voodoo backup); Change tracker
- tool: Bash, snapshot `2026-12-22_041839`
- why: New pack.py (the pack/unpack code; remakes the `voodoo` link on restore) and added it to the change tracker's list.

## 2026-12-22 04:19 - Claude Code session
- files: ARCHITECTURE.md (+7 -0)
- affects: Docs
- tool: Bash, snapshot `2026-12-22_041904`
- why: Documented `dillon pack` / `unpack` (what they save, what they leave out, fresh-computer steps) in ARCHITECTURE.md.

## 2026-12-22 19:10 - Claude Code session
- files: organism_cli.py (+30 -19), organism_fusion.py (+1 -1), pack.py (+11 -11), changes.py (+5 -5), ARCHITECTURE.md (+24 -24), jimbo (+2 -0)
- affects: Jimbo/organism CLI; 14-layer fusion; Pack / unpack (Voodoo backup); Change tracker; Docs; Launcher: jimbo
- tool: Bash, snapshot `2026-12-22_191043`
- why: Renamed Dillon the Villain to Jimbo (command is now `jimbo`, `organism` still works) and swapped the handcuffs banner for a volleyball and an anchor (Jim asked).

## 2026-12-22 19:10 - Claude Code session
- files: ARCHITECTURE.md (+1 -1)
- affects: Docs
- tool: Bash, snapshot `2026-12-22_191048`
- why: Updated the name/banner row in ARCHITECTURE.md to match the Jimbo rename.

## 2026-12-22 19:10 - Claude Code session
- files: organism_cli.py (+6 -6)
- affects: Jimbo/organism CLI
- tool: Bash, snapshot `2026-12-22_191056`
- why: Fixed doubled backslashes in the volleyball and anchor drawing.

## 2026-12-22 23:51 - Voodoo
- files: organism_cli.py (+8 -6)
- affects: Jimbo/organism CLI
- tool: Edit, snapshot `2026-12-22_235139`
- why: Jimbo's per-message loop now runs the socket engine (jimbo_sockets.py) on what Jim just said and hands its readout to Voodoo as --context, replacing the old mode/chaos/intent line from a start-up seed (JIMBO_SOCKET_SPEC v2, Jim 12/22).

## 2026-12-22 23:51 - Voodoo
- files: organism_cli.py (+2 -0)
- affects: Jimbo/organism CLI
- tool: Edit, snapshot `2026-12-22_235141`
- why: Creates the socket engine once per Jimbo session (persist=True keeps long-term memory in ~/.voodoo/jimbo_ltm.npz; honours PRUNED.json); quiet cycle + clean stop on exit.

## 2026-12-22 23:51 - Voodoo
- files: jimbo_sockets.py (+749 -0), PRUNED.json (+9 -0), changes.py (+3 -0)
- affects: Socket engine (spec v2); Pruned sockets; Change tracker
- tool: Edit, snapshot `2026-12-22_235156`
- why: Built the socket engine from JIMBO_SOCKET_SPEC v2 (jimbo_sockets.py, 32 sockets, layer 5 = the real voodoo_mcp.hard_line gate), ran the gain-to-0 attach test (ATTACH_RESULT.md: 24 attached, 4 decoration, 4 stubs; gate 6/6), pruned the 4 decoration sockets into PRUNED.json (Jim: add good, take out bad), and added both files to the change tracker.

## 2026-12-22 23:52 - Voodoo
- files: ARCHITECTURE.md (+15 -1)
- affects: Docs
- tool: Edit, snapshot `2026-12-22_235209`
- why: Documented the socket engine, attach test, PRUNED.json and its honest status (attached is not the same as beats a baseline).

## 2026-12-23 00:17 - Voodoo
- files: organism_cli.py (+255 -0), organism_fusion.py (+77 -0), pack.py (+199 -0), jimbo_sockets.py (+749 -0), PRUNED.json (+9 -0), dictate.py (+175 -0), changes.py (+271 -0), ARCHITECTURE.md (+164 -0), organism-14-layer-fusion.md (+196 -0), claude_collapse.py (+889 -0), aoi_collapse.py (+484 -0), voodoo.py (+504 -0), voodoo_mcp.py (+686 -0), voodoo.sh (+5 -0), organism (+2 -0), jimbo (+2 -0), dictate (+2 -0), organism15 (+13 -0), organism14.py (+752 -0), voodoo_cli.py (+583 -0)
- affects: Jimbo/organism CLI; 14-layer fusion; Pack / unpack (Voodoo backup); Socket engine (spec v2); Pruned sockets; Dictation; Change tracker; Docs; Design notes; Voodoo perception; Voodoo core math; Voodoo program; Voodoo tools for Claude Code; Launcher: voodoo; Launcher: organism; Launcher: jimbo; Launcher: dictate; Launcher: organism15; 15-layer organism (real); 15-layer organism CLI
- tool: Bash, snapshot `2026-12-23_001702`
- why: No code changed: false alarm from a pre-audit backup folder briefly put in .history (moved to ~/organism_src_backups/pre_audit_20261223). Snapshot only.

## 2026-12-23 00:17 - Voodoo
- files: organism_cli.py (+255 -0), organism_fusion.py (+77 -0), pack.py (+199 -0), jimbo_sockets.py (+749 -0), PRUNED.json (+9 -0), dictate.py (+175 -0), changes.py (+271 -0), ARCHITECTURE.md (+164 -0), organism-14-layer-fusion.md (+196 -0), claude_collapse.py (+889 -0), aoi_collapse.py (+484 -0), voodoo.py (+504 -0), voodoo_mcp.py (+686 -0), voodoo.sh (+5 -0), organism (+2 -0), jimbo (+2 -0), dictate (+2 -0), organism15 (+13 -0), organism14.py (+752 -0), voodoo_cli.py (+583 -0)
- affects: Jimbo/organism CLI; 14-layer fusion; Pack / unpack (Voodoo backup); Socket engine (spec v2); Pruned sockets; Dictation; Change tracker; Docs; Design notes; Voodoo perception; Voodoo core math; Voodoo program; Voodoo tools for Claude Code; Launcher: voodoo; Launcher: organism; Launcher: jimbo; Launcher: dictate; Launcher: organism15; 15-layer organism (real); 15-layer organism CLI
- tool: Bash, snapshot `2026-12-23_001704`
- why: No code changed: false alarm from a pre-audit backup folder briefly put in .history (moved to ~/organism_src_backups/pre_audit_20261223). Snapshot only.

## 2026-12-23 00:23 - Claude Code session
- files: jimbo_sockets.py (+178 -87)
- affects: Socket engine (spec v2)
- tool: Bash, snapshot `2026-12-23_002339`
- why: Rework after a ten-agent review (Jim 12-23): context block now carries words (heard, closest open record, recall, vetoes, stubs) instead of socket numbers; numeric windows carry shape and order (27 numbers) so shuffled data no longer reads the same; skills learn from a real with/without outcome against Jim's next message; quantum socket calls the release l3_quantum code; veto cannot be pruned and fails closed; ranked energy budget, size-in-energy, hierarchical planning and transcendence taken out (stubs).

## 2026-12-23 00:24 - Claude Code session
- files: organism_cli.py (+2 -1), jimbo_sockets.py (+55 -21)
- affects: Jimbo/organism CLI; Socket engine (spec v2)
- tool: Bash, snapshot `2026-12-23_002414`
- why: Added the wrong-input run to the dial test (INPUT-BLIND verdict), record matching in 256 numbers so unrelated papers are not offered to the voice, and a screen-only block so socket numbers print for Jim but are not sent to Voodoo.

## 2026-12-23 00:24 - Claude Code session
- files: jimbo_sockets.py (+1 -1)
- affects: Socket engine (spec v2)
- tool: Bash, snapshot `2026-12-23_002426`
- why: Raised the record-match bar to 0.38: unrelated messages scored up to 0.32, real matches 0.44 and up.

## 2026-12-23 00:25 - Claude Code session
- files: PRUNED.json (+3 -4)
- affects: Pruned sockets
- tool: Bash, snapshot `2026-12-23_002535`
- why: Re-ran the dial test with --prune after the rework: hierarchical planning is now an honest stub so it left the pruned list; voice (typed input), seed vault and replay remain pruned as decoration.

## 2026-12-23 00:25 - Claude Code session
- files: test_sockets.py (+110 -0), changes.py (+1 -0), ARCHITECTURE.md (+36 -3)
- affects: Socket engine checks; Change tracker; Docs
- tool: Bash, snapshot `2026-12-23_002556`
- why: Added tests/test_sockets.py (20 checks beside the dial test) to the tracker and documented the 12-23 rework, what was cut, what is still open, and the gap found in the rule book's delete rule.

## 2026-12-23 00:26 - Claude Code session
- files: jimbo_sockets.py (+4 -2)
- affects: Socket engine (spec v2)
- tool: Bash, snapshot `2026-12-23_002631`
- why: RECALL line is shown to the voice only when the words of the earlier message also match (0.25 or more): in the live try an unrelated message was reported as resembling the last one at 0.81 on state alone.

## 2026-12-23 00:37 - Claude Code session
- files: jimbo_sockets.py (+151 -30)
- affects: Socket engine (spec v2)
- tool: Bash, snapshot `2026-12-23_003733`
- why: Next-round items 2-4 in the engine: one state folder (~/.voodoo/jimbo_state, atomic write per finished window, stop checked after every layer, kill hook for the test); attention scores by direction so loudness cannot win; skills now come from skills_seed.json, fire on phrase matches at the spec's 0.7, and their advice line goes into Voodoo's block.

## 2026-12-23 00:38 - Claude Code session
- files: jimbo_sockets.py (+4 -2)
- affects: Socket engine (spec v2)
- tool: Bash, snapshot `2026-12-23_003824`
- why: Fixed the state loader so a skill removed from the book is dropped and a new one starts at 0.5 (first version kept the wrong set).

## 2026-12-23 00:39 - Claude Code session
- files: jimbo_sockets.py (+1 -1), test_sockets.py (+30 -8)
- affects: Socket engine (spec v2); Socket engine checks
- tool: Bash, snapshot `2026-12-23_003938`
- why: Old jimbo_ltm.npz is only imported on a real start, never in a test folder; updated the checks for the skill book, added the loudness check and the saved-state-untouched check.

## 2026-12-23 00:39 - Claude Code session
- files: test_sockets.py (+3 -2)
- affects: Socket engine checks
- tool: Bash, snapshot `2026-12-23_003949`
- why: Attention check compares weights to 12 decimal places: the first version demanded bit equality and failed on a 1e-16 rounding difference.

## 2026-12-23 00:45 - Claude Code session
- files: skills_seed.json (+660 -0), kill_test.py (+54 -0), BUILD_GUIDE.md (+181 -0), make_report.py (+262 -0), changes.py (+4 -0), ARCHITECTURE.md (+18 -5)
- affects: Skill book; Kill test; Build guide; Report builder; Change tracker; Docs
- tool: Bash, snapshot `2026-12-23_004532`
- why: Added the 52-skill book (written by Claude at Jim's request, not yet reviewed by Jim), the kill test, the build guide and the report builder; put them in the tracker; documented the scored-test result (engine loses information; gate 12/30) in ARCHITECTURE.md.

## 2026-12-23 00:46 - Claude Code session
- files: make_report.py (+6 -6)
- affects: Report builder
- tool: Bash, snapshot `2026-12-23_004610`
- why: Report builder: the speed panel is now three plain number tiles; the log-scale bar for two numbers was fragile and added nothing.

## 2026-12-23 03:06 - Claude Code session
- files: fused_layer.py (+776 -0), single_layer.py (+931 -0), changes.py (+2 -0), ARCHITECTURE.md (+9 -0)
- affects: Fused single layer (12-23); Single layer scaffold, fixed copy; Change tracker; Docs
- tool: Bash, snapshot `2026-12-23_030629`
- why: Added Jim's single-layer scaffold with fixes (single_layer/) and the rebuilt one-circuit-per-window layer (fused_layer/) to the tracker and the architecture notes; neither is wired into jimbo. Fixes: abstain gate could never answer, coverage dial unread, classifier matched inside words, invented first spread, verbose flag, silent short files, dial test on every socket.

## 2026-12-23 03:11 - Claude Code session
- files: fused_freq.py (+778 -0), changes.py (+1 -0), ARCHITECTURE.md (+3 -0)
- affects: Fused layer, frequency-only (12-23); Change tracker; Docs
- tool: Bash, snapshot `2026-12-23_031121`
- why: Added build 3 (fused_freq/: circuit fed the frequency numbers alone, bar locked at 126) to the tracker and the architecture notes with its result: nothing beat the bar. Not wired into jimbo.

## 2026-12-23 04:10 - Claude Code session
- files: fused_bridge.py (+856 -0), fused_tuned.py (+786 -0), changes.py (+2 -0), ARCHITECTURE.md (+5 -0)
- affects: Fused layer, TE + steroid bridge (12-23); Fused layer, generic tuned circuit (12-23); Change tracker; Docs
- tool: Bash, snapshot `2026-12-23_041042`
- why: Added build 4 (fused_tuned/, generic tuned circuit, stopped before scoring) and build 5 (fused_bridge/, transposable elements fused to the steroid bridge read in place from the release) to the tracker and architecture notes, with build 5's result: bridge core under the bar; only synaptic fusion's ramp earned a place. Neither is wired into jimbo.

## 2026-12-23 05:05 - Claude Code session
- files: fused_teqa.py (+361 -0), changes.py (+1 -0), ARCHITECTURE.md (+5 -0)
- affects: Fused layer, TEQA v3.0 TE circuit (12-23); Change tracker; Docs
- tool: Bash, snapshot `2026-12-23_050530`
- why: Added build 6 (fused_teqa/: TE circuit built from Jim's TEQA v3.0 spec, bridge as a side register) to the tracker and architecture notes with its result: circuit matches the bar, synaptic fusion and octonion shadow kept, plain ramp + octonion numbers confirmed on a fresh 1,000. Not wired into jimbo.

## 2026-12-23 06:33 - Claude Code session
- files: ARCHITECTURE.md (+4 -0)
- affects: Docs
- tool: Bash, snapshot `2026-12-23_063334`
- why: Recorded the real-data test in the architecture notes: the ramp and octonion leans added nothing on Google power data, and a scrambled table matches the octonion one on synthetic data.

## 2026-12-23 07:12 - Claude Code session
- files: ARCHITECTURE.md (+6 -0)
- affects: Docs
- tool: Bash, snapshot `2026-12-23_071257`
- why: Recorded in the architecture notes where Jim's real TEQA v3.5 engine lives, that two missing files were restored to it from the drive, and its real-price test result (did not beat a coin or plain rules).

## 2026-12-23 07:17 - Claude Code session
- files: ARCHITECTURE.md (+2 -0)
- affects: Docs
- tool: Bash, snapshot `2026-12-23_071744`
- why: Added to the architecture notes why TEQA v3.5 leans down (vote counts 1s from an all-zero start, so quiet means down). Engine not changed.

## 2026-12-23 08:29 - Voodoo
- files: ARCHITECTURE.md (+3 -0)
- affects: Docs
- tool: Edit, snapshot `2026-12-23_082917`
- why: Added the combo-check result (circuit+synaptic+shadow 937 = same-input random scramble 937, plain 930) so nobody reruns it.

## 2026-12-23 12:09 - Claude Code session
- files: organism_cli.py (+31 -4)
- affects: Jimbo/organism CLI
- tool: Bash, snapshot `2026-12-23_120932`
- why: Wired organism15 (real 15 layers) into Jimbo's full build via new organism15_link.py (own process, avoids the claude_collapse clash); start-up line now shows its 22 computed gates instead of the scaffold's 6/14; each message runs it in the background and Voodoo gets the newest finished state, labelled by message. `--no-o15` restores the old behaviour; backup organism_cli.py.bak-20261223-o15.

## 2026-12-23 12:11 - Claude Code session
- files: ARCHITECTURE.md (+8 -2)
- affects: Docs
- tool: Bash, snapshot `2026-12-23_121132`
- why: Documented the organism15 wiring (how it runs, flags, log, the barely-moves-with-message limit).


## 2026-12-23 13:52 - Voodoo
- files: single_layer_jimbo/ (new: single_layer_jimbo.py fixed, single_layer_jimbo_as_received.py untouched, score/), changes.py (+1 tracked file)
- affects: Single-layer Jimbo v2 only; not wired into jimbo
- tool: Edit/Bash; undo = copy single_layer_jimbo_as_received.py over single_layer_jimbo.py
- why: Built Jim's 13:40 single-layer v2 and fixed 4 bugs: gate scored a clean spike train below noise (added best-lag autocorr term; spike 0/10 -> 10/10, noise/shuffled still 0/10); quantum_form angles were S0/27 and CZ phase 0.05 rad so psi sat at |0> (now RY(pi/2(1-x)) fresh per window + real CZ ring); carbon_fold variance leaked the placeholder sd=1 (Welford); --seed did nothing. Locked scored test (seeds 41/42): Jimbo 28/150 test = chance, plain frequency numbers 79/150, scramble 36. Verdict: gain is the input numbers, not the sockets; math core does not earn.
## 2026-12-23 13:51 - Voodoo
- files: single_layer_jimbo.py (+941 -0), changes.py (+1 -0)
- affects: Single-layer Jimbo v2, fixed copy; Change tracker
- tool: Bash, snapshot `2026-12-23_135147`
- why: Snapshot of single-layer Jimbo v2 fixes (gate spike term, real quantum_form encoding, Welford carbon_fold, --seed wired) plus tracking the new file in changes; details in the 13:52 Voodoo entry above.

## 2026-12-23 14:57 - Voodoo
- files: single_layer_jimbo.py (+17 -2)
- affects: Single-layer Jimbo v2, fixed copy
- tool: Bash, snapshot `2026-12-23_145719`
- why: Added front_door option ("segments" default, "freq" = 27 log-power numbers as starting state) + --front-door flag, so the front-door rebuild can be scored against the old one; default unchanged.

## 2026-12-23 14:57 - Voodoo
- files: single_layer_jimbo.py (+1 -1)
- affects: Single-layer Jimbo v2, fixed copy
- tool: Bash, snapshot `2026-12-23_145725`
- why: Passed --front-door from the CLI into SingleLayerJimbo (the flag was parsed but not used).

## 2026-12-23 14:58 - Voodoo
- files: single_layer_jimbo.py (+2 -2)
- affects: Single-layer Jimbo v2, fixed copy
- tool: Bash, snapshot `2026-12-23_145800`
- why: Default front door switched to "freq": locked test seeds 43/44 scored freq door 75/150 vs old segment door 51 (score_fd/RESULT.txt). Undo: changes undo single_layer_jimbo.py or --front-door segments.

## 2026-12-23 14:58 - Voodoo
- files: ARCHITECTURE.md (+2 -0)
- affects: Docs
- tool: Bash, snapshot `2026-12-23_145806`
- why: Logged the front-door test result (score_fd) in ARCHITECTURE.md.

## 2026-12-23 15:03 - Voodoo
- files: ARCHITECTURE.md (+1 -0)
- affects: Docs
- tool: Bash, snapshot `2026-12-23_150321`
- why: Logged the 5-seed locked ablation result (single_layer_jimbo/score_5seed) in ARCHITECTURE.md. No code changed.

## 2026-12-23 15:18 - Voodoo
- files: ARCHITECTURE.md (+1 -0)
- affects: Docs
- tool: Bash, snapshot `2026-12-23_151854`
- why: Logged the first stream-job (leak/drift) locked carry test (single_layer_jimbo/score_stream) in ARCHITECTURE.md. New scorer only; engine not changed.

## 2026-12-23 16:59 - Voodoo
- files: ARCHITECTURE.md (+2 -0)
- affects: Docs
- tool: Bash, snapshot `2026-12-23_165904`
- why: Added Plan B power-data result (locked run in data_runs/planB_power_20261223): plain numbers + running average beat the old bar by 24-30 points; notes only, no code touched.

## 2026-12-23 20:53 - Claude Code session
- files: ARCHITECTURE.md (+1 -0)
- affects: Docs
- tool: Bash, snapshot `2026-12-23_205347`
- why: Added one line to ARCHITECTURE.md with the time-sorted Plan B bar (92.39 domain, 68.88 time) and marked the old unsorted 29.2/56.3/63.7 numbers void.

## 2026-12-23 23:09 - Voodoo
- files: voodoo.py (+3 -2)
- affects: Voodoo program
- tool: Edit, snapshot `2026-12-23_230920`
- why: Voodoo base prompt Gmail map fixed per Jim 12-23: hands off jasonionson80, jim@lattice24.com = jshadow96d (connector c5642269), jshadow96d = af8b4df6; dropped old jjj101147/Chrome /u/4 line. Undo: changes undo voodoo.py

## 2026-12-23 23:10 - Voodoo
- files: ARCHITECTURE.md (+1 -0)
- affects: Docs
- tool: Edit, snapshot `2026-12-23_231054`
- why: Added the Plan B market result (planB_markets_20261223): B is a coin on BTC/ETH/EURUSD, all three arms DO NOT BEAT; logged so nobody re-runs it as new.

