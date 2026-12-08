# Phase 2 GPU smoke: RoboLab on a RunPod A40 (Isaac Sim 6.0.1)

Five episodes, one per cell, run on 2026-12-08 between 21:21 and 22:39 KST on one RunPod A40 (driver 595.112.07, `isaac60` extra: Isaac Sim 6.0.1, Isaac Lab 3.0.0b2). Every program condition ran the authoring phase (240 s, 8 calls). The RLM root, `per_step` and `single` called gpt-6-astra and the RLM sub-LMs called gpt-6-luna, all with medium reasoning. Agents ran on the Mac through an SSH tunnel. The root prompt in these runs still said the sub-LM was "the same model" (fixed after the smoke in 376348c).

Each folder holds `episode.json` (host and agent halves), the accepted programs, the start and end camera frames, and for RLM cells `root_turns.json` and `inbox.json`. The camera images sent to agents and the Isaac log are left out.

| task | clock | cond | success | sim s | wall s | Hz | authoring wall s / calls | calls | program swaps (tick) | host fallbacks (tick) | rejected proposals |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BlackItemsInBinTask | virtual | per_step | no | 120 | 675 | 2.87 | none | 11 | 10, from 184 to 1703 | 1586, 1707 | 1 (episode over) |
| BlackItemsInBinTask | virtual | single | no | 120 | 785 | 2.30 | 140.7 / 1 | 1 | 0 | none | none |
| BlackItemsInBinTask | virtual | rlm_sync | no | 120 | 776 | 2.43 | 46.9 / 2 | 10 | 0, 752 | 105 (watchdog) | 1 (episode over) |
| BlackItemsInBinTask | virtual | rlm_async | no | 120 | 776 | 2.52 | 49.7 / 3 | 17 | 0, 702 | none | 2 (`import`, episode over) |
| BowlStackingLeftOnRightTask | paused | rlm_async | no | 20 | 823 | 2.39 | 38.0 / 3 | 23 | 0, 25, 60, 105, 160, 217, 232 | none | none |

All five ended `env_terminated` at the task horizon with RoboLab's success check false, and `agents_not_left` is empty in all five. The four virtual cells logged no agent error. The paused cell logged two: root calls at ticks 160 and 232 hit the 180 s Codex timeout (`TimeoutExpired`), and the root went on with its next turn.

## What this shows

- Isaac Sim 6.0.1 boots on the 595 driver, builds the task, renders the three cameras and runs the control loop at 2.3 to 2.9 Hz. The first episode on a fresh pod spent 470 s in host start-up (shader cache); later ones spent 42 to 58 s.
- The authoring phase works: in every program condition the first program was installed at tick 0. `single` spent 135 s on its one call and still started at tick 0.
- Once the robot moves, the virtual clock charges calls as designed: a 32.7 s Luna call started at tick 212 landed at 702 in `rlm_async`, and a 35.7 s call started at 217 landed at 752 in `rlm_sync`. `per_step` paid 7 to 14 s (100 to 210 ticks) per target.
- Luna reads the camera images: its first programs name the phone, mouse, keyboard area, strap and grey bin with table coordinates. The coordinates were fixed estimates, and no item reached the bin in any cell. Failure diagnosis (a stall or an empty grasp) came from the root reading `ee_pos` and the gripper, not from a sub-LM judging an image.
- Luna failure mode: it wrote `import math` although the program contract says "No imports". That happened in 1 of 16 GPU sub-LM replies and in 3 of 10 toy ones, and the host rejected those proposals.
- Wall time: about 6.5 s of wall per simulated second in the virtual cells, plus 40 to 60 s of host start-up and up to 140 s of authoring per episode. The paused cell needed 823 s of wall for 20 s of sim (698 s paused).
- One episode per cell on one task cannot rank the conditions.

## Toy check of the authoring phase

`../phase2_authoring_toy/` holds the three program conditions on the toy env's slip scenario under the virtual clock with authoring, run on the Mac before the GPU cells. All three succeeded with the first program at tick 0. `single` used 44 s of authoring and 1 call and succeeded at 6.7 s sim; `rlm_async` used 48 s and 6 calls and succeeded at 6.7 s. `rlm_sync` used 81 s and 4 calls; after the slip a Luna rewrite was swapped in at tick 650 and it succeeded at 48.5 s.

## Earlier cells not kept

Earlier GPU cells that day ran before three host fixes, so they are not committed. In 431942a a leftover sub-call reservation stopped the virtual clock. In 9fe1bf8 the tunnel port probe failed on TIME_WAIT sockets. In 1993fb5 the slow env starved the host lock, so `call_end` replies waited until the episode ended.
