# Phase 1.5 live results (FakeEnv, real gpt-6-astra, medium reasoning)

Every model call in these runs went to gpt-6-astra with medium reasoning over a ChatGPT login.

- Condition A is a per-step agent: one Codex CLI call per target, with the target held for at least 5 ticks.
- Condition B is one Prime Agent program; the host accepts only one per episode.
- Condition C is a Prime Agent parent plus three sub-agents (analyst, detector, rewriter) spawned with `rlm.spawn`.

Horizon is 120 s of sim time (1800 ticks at 15 Hz). Scenarios:

- `calibrated`: the cube stays put.
- `slip`: the cube slips out of the gripper once at 8 cm and lands 6 cm and 4 cm away.

`main/` holds 30 episodes: 3 repetitions of {calibrated, slip} x {A, B, C} non_pausing plus {A, C} paused. `trials/` holds the 3 episodes run while building the live runner, including one on the dropped `nudge` scenario. Each episode folder has `episode.json` and the source of every accepted program, named by version and author.

## Explicit clock prompt

Repetitions 1 and 2 (20 episodes, started before 18:32 KST) ran without the clock statement. Repetition 3 (10 episodes) ran with it. Each episode records this in `explicit_clock_prompt` and keeps the exact text in `clock_prompt`. The trials also ran without it. With one episode per cell, the clock statement's effect cannot be measured here.

## Table (main/)

| scenario | clock | cond | clock prompt | success | median sim s (success) | median wall s | calls/ep | first program tick | rewrite swaps (tick) |
|---|---|---|---|---|---|---|---|---|---|
| calibrated | non_pausing | A | no | 1/2 | 104.7 | 120.0 | 12.0 | 142.0 | none |
| calibrated | non_pausing | A | yes | 1/1 | 116.5 | 116.5 | 11.0 | 143.0 | none |
| calibrated | non_pausing | B | no | 2/2 | 27.7 | 27.7 | 3.0 | 347.0 | none |
| calibrated | non_pausing | B | yes | 1/1 | 23.1 | 23.1 | 3.0 | 277.0 | none |
| calibrated | non_pausing | C | no | 2/2 | 24.0 | 23.9 | 15.5 | 295.0 | none |
| calibrated | non_pausing | C | yes | 1/1 | 22.3 | 22.2 | 15.0 | 268.0 | none |
| calibrated | paused | A | no | 2/2 | 4.0 | 114.5 | 12.0 | 0.0 | none |
| calibrated | paused | A | yes | 1/1 | 4.0 | 129.3 | 12.0 | 0.0 | none |
| calibrated | paused | C | no | 2/2 | 4.9 | 32.6 | 16.0 | 0.0 | none |
| calibrated | paused | C | yes | 1/1 | 4.3 | 26.1 | 16.0 | 0.0 | none |
| slip | non_pausing | A | no | 0/2 | none | 120.0 | 12.5 | 176.0 | none |
| slip | non_pausing | A | yes | 0/1 | none | 120.0 | 12.0 | 140.0 | none |
| slip | non_pausing | B | no | 2/2 | 34.5 | 34.5 | 3.0 | 423.0 | none |
| slip | non_pausing | B | yes | 1/1 | 29.1 | 29.0 | 3.0 | 344.0 | none |
| slip | non_pausing | C | no | 2/2 | 109.9 | 109.8 | 16.5 | 328.0 | 1530, 1592 |
| slip | non_pausing | C | yes | 1/1 | 104.2 | 104.1 | 15.0 | 316.0 | 1511 |
| slip | paused | A | no | 2/2 | 6.0 | 171.0 | 18.0 | 0.0 | none |
| slip | paused | A | yes | 1/1 | 6.0 | 177.8 | 18.0 | 0.0 | none |
| slip | paused | C | no | 2/2 | 66.2 | 112.7 | 15.0 | 0.0 | 913, 932 |
| slip | paused | C | yes | 1/1 | 67.9 | 123.6 | 22.0 | 0.0 | 963 |

"First program tick" is the tick at which the first program started driving the robot; in non_pausing mode every tick before it is a holding tick. "Rewrite swaps" lists the ticks at which a sub-agent's program replaced the running one.

## Model calls

| Set | Episodes | Calls | Tokens |
|---|---|---|---|
| main, A | 12 | 162 | 3,052,321 |
| main, B | 6 | 18 | 216,550 |
| main, C | 12 | 194 | 2,560,986 |
| trials | 3 | 42 | 600,966 |
| connectivity probe | 0 | 1 | 9,893 |
| total | 33 | 417 | 6,440,716 |

Prime Agent's API-equivalent price for the B and C calls is 13.60 USD (main 11.89, trials 1.72). Codex does not report a price, so the A calls are not priced. All calls went through the ChatGPT login, not a paid API key.

## What the runs show

- In every C slip episode (3 non_pausing, 3 paused) the robot kept running the parent's program while the rewriter's program was written. The rewriter's program was swapped in at a tick boundary (ticks 1511 to 1592 non_pausing, 913 to 963 paused), and the episode then succeeded. The loop never stopped.
- No C episode exercised the detector-to-rewriter message path. In each one the rewriter's own first turn saw the empty gripper (reading 1.0) and proposed a fix.
- About 60 s passed between a sub-agent's session start and its first host call. That gap, not the rewrite itself (about 17 s), set C's reaction time. Its cause was not determined.
- B's single program re-grasped after the slip by itself and finished faster than C (29 to 35 s against 104 to 110 s). On this task a robust first program made the rewrite unnecessary. C's parent wrote a v1 without a re-grasp branch. That it left recovery to its sub-agents is an inference, not verified.
- A non_pausing reached the 120 s horizon in 4 of 6 episodes. Each call took about 9 s, and the robot held its last target during each call. A paused succeeded in 6 of 6 using 4 to 6 s of sim time, at 107 to 178 s of wall time.
- Paused mode only pauses for registered agents. While C's sub-agents were starting up and not yet registered, the sim kept advancing; this is why C slip paused used about 61 s of sim time before the rewrite.
- No episode had a rejected target, a fault or a watchdog trip.

The numbers come from one toy task with three episodes per cell. They show that the plumbing works with real agents; they do not rank the methods.

## Model audit

`model_audit.json` lists, for every B and C episode, the provider and model of each assistant reply in the parent's and sub-agents' Prime Agent session files, and the thinking level each session recorded. All 243 replies came from openai-codex/gpt-6-astra, and every recorded thinking level is medium. No episode called the machine's default Prime Agent model (z-ai/glm-5.3). A episodes pin the model and effort on the Codex command line (`-m gpt-6-astra`, `model_reasoning_effort="medium"`). From this commit on, run_live records `models_seen` per episode and marks an episode INVALID in `agent_errors` if any other model appears.
