# Organism (Jimbo)

Jim Jardine's 15-layer "organism" and the Jimbo command-line front end that
wires it to an AI agent (Voodoo). Released free under Apache 2.0: use it, change
it, build on it.

## What's here

| Path | What it is |
|---|---|
| `organism15/` | The 15-layer organism. `organism14.build_organism(seed, ticks, message)` returns its state, 22 gates, history and closure. Includes Big J: `genome_lab.py`, `j3o.py`, and `teqa_wiring/` with the J3(O) engine in `teqa_wiring/bigj_engine/`. |
| `organism_cli.py` | Jimbo: the chat loop. Runs organism15 alongside each message and passes its state to the agent as context. |
| `organism15_link.py` | Runs organism15 in a helper process so Jimbo never waits on it. |
| `organism_fusion.py` | The older 14-layer scaffold (seeded, takes no input). |
| `jimbo_sockets.py` | Socket engine whose readout becomes agent context. |
| `fused_*/`, `single_layer*/` | Experiments and their scored results. |
| `dictate.py` | Offline voice dictation (faster-whisper). |
| `ARCHITECTURE.md`, `CHANGELOG.md`, `docs/` | How it fits together and what changed, written plainly. |

## Quick start

```bash
pip install numpy qiskit qiskit-aer
cd organism15
python -c "import organism14 as o; r=o.build_organism(7, ticks=20, message='hello'); print(r['gates'])"
```

Some extras are optional: `qiskit-ibm-runtime` (real IBM quantum hardware,
needs your own IBM account), `dwave-samplers`, `faster-whisper` (dictation).

## What is not included

- **The agent itself (Voodoo).** Jimbo calls a local `voodoo` command, which
  runs Claude Code. Without it, Jimbo starts but has no one to talk to.
- **Datasets** used in experiments (`data_runs/`). They belong to their
  publishers; the experiment reports say where each came from.

## Honest limits

The organism's state barely changes with what you say to it (checked
2026-12-23). Don't read meaning into its readout. Older notes in
`organism15/release/` describe an earlier Zenodo release where Big J was
withheld; in this repo all of it is included, and the engine files match the
SHA-256 hashes published then (`organism15/teqa_wiring/engine_hash.txt`).

## License

Apache 2.0. See `LICENSE` and `NOTICE`.
