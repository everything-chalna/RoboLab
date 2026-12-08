# Phase 2 CPU smoke: four conditions on the toy env (real gpt-6-astra, medium reasoning)

One episode per cell: {calibrated, slip} x {non_pausing, paused} x {per_step, single, rlm_sync, rlm_async}, 16 episodes, run on 2026-12-08 between 19:45 and 20:05 KST. Every model call went through Codex CLI pinned to gpt-6-astra with medium reasoning (`models_seen` is `codex-cli/gpt-6-astra` in all 16), and every prompt carried the explicit clock statement (`clock_prompt`). No episode logged an agent error. The horizon is 120 s of sim time.

Each folder holds `episode.json` and the accepted programs. RLM folders also hold `root_turns.json` (each root turn: status line, repl code, output) and `inbox.json` (each sub-LM call: request, reply, proposal result).

| scenario | clock | cond | clock prompt | success | median sim s (success) | median wall s | calls/ep | first program tick | rewrite swaps (tick) |
|---|---|---|---|---|---|---|---|---|---|
| calibrated | non_pausing | per_step | yes | 1/1 | 107.4 | 107.3 | 12.0 | 143.0 | none |
| calibrated | non_pausing | rlm_async | yes | 1/1 | 50.8 | 50.7 | 6.0 | 692.0 | none |
| calibrated | non_pausing | rlm_sync | yes | 1/1 | 47.0 | 46.9 | 4.0 | 640.0 | none |
| calibrated | non_pausing | single | yes | 1/1 | 31.0 | 30.9 | 1.0 | 392.0 | none |
| calibrated | paused | per_step | yes | 1/1 | 4.0 | 105.8 | 12.0 | 0.0 | none |
| calibrated | paused | rlm_async | yes | 1/1 | 4.1 | 62.7 | 4.0 | 0.0 | none |
| calibrated | paused | rlm_sync | yes | 1/1 | 4.9 | 37.4 | 2.0 | 0.0 | none |
| calibrated | paused | single | yes | 1/1 | 4.3 | 37.2 | 1.0 | 0.0 | none |
| slip | non_pausing | per_step | yes | 0/1 | none | 120.0 | 13.0 | 119.0 | none |
| slip | non_pausing | rlm_async | yes | 1/1 | 48.3 | 48.3 | 7.0 | 652.0 | none |
| slip | non_pausing | rlm_sync | yes | 1/1 | 58.5 | 58.5 | 4.0 | 770.0 | none |
| slip | non_pausing | single | yes | 1/1 | 40.3 | 40.2 | 1.0 | 492.0 | none |
| slip | paused | per_step | yes | 1/1 | 6.0 | 187.7 | 18.0 | 0.0 | none |
| slip | paused | rlm_async | yes | 1/1 | 6.7 | 71.3 | 4.0 | 0.0 | none |
| slip | paused | rlm_sync | yes | 1/1 | 12.7 | 119.6 | 5.0 | 0.0 | 90 |
| slip | paused | single | yes | 1/1 | 8.0 | 53.4 | 1.0 | 0.0 | none |

## What this shows

- All four conditions run end to end against the live host, under both clocks. In both RLM modes every program came from a sub-LM reply (`sub1`, `sub2`); the root only watched and delegated.
- The toy env does not separate the conditions. The first program written in `single`, `rlm_sync` and `rlm_async` re-locates the cube from the camera every tick, so it also recovers from the slip without a rewrite. The only rewrite was in `rlm_sync` slip paused (tick 90). One episode per cell cannot rank anything.
- `per_step` non_pausing failed slip within the horizon; under the paused clock it succeeded after 18 calls (188 s wall).
- First program under the non-pausing clock: `per_step` at tick 119-143, `single` at tick 392-492, the RLMs at tick 640-770 (one root call plus one sub-LM call that looks at the images before any program exists).
- Pre-start is near zero here because each condition has one long-lived agent (`root`, `writer` or `per_step`).
