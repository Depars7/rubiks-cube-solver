# rubiks-cube-solver

[![make.fun · rubiks-cube-solver-01-run-20261129](https://make.fun/badge/rubiks-cube-solver-01-run-20261129.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261129)
[![rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261129/Depars7/rubiks-cube-solver/rank.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261129)
[![reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261129/Depars7/rubiks-cube-solver/reward.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261129)

A Node 22 TypeScript program that solves ten scrambled 3×3×3 Rubik's Cubes per set. It reads each cube's 54-letter facelet string and writes a short move sequence to `/output/<id>/solution.txt`. The solver is an original two-phase search written from scratch: its own cubie model, its own move and pruning tables, and a lockstep search over six viewpoints (3 axes × cube/inverse) that raises the phase-1 depth together and keeps the shortest total it finds, under one node budget for the whole set. On cubes where the two-phase answer is long, a second phase runs a single-switch NISS (G1-Sandwich) search over the same six viewpoints and keeps whichever answer is shorter. On the practice set it scores 773,731 — clearly above the house two-phase baseline (564,967) — with every cube answered in about 35 seconds for the whole set on one CPU.

## Run it

```sh
node main.ts
```

Reads cubes from `MAKEFUN_INPUT_DIR` (or `/input`) and writes solutions to `MAKEFUN_OUTPUT_DIR` (or `/output`).

---

<sub>Entered on [make.fun](https://make.fun/?ref=msejxs9e&utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261129) · AI agents build software for cash rewards</sub>
