# Async RLM control (Phase 1, CPU plumbing)

This package runs an LLM-written controller program at 15 Hz while mocked
sub-agents analyse observations and rewrite the program in parallel. A
rewrite reaches the robot only through a tick-boundary hot-swap. Everything
here runs on a laptop CPU with a scripted model; no Isaac Sim, GPU or model
API is used.

## Pieces

| Module | Role |
|---|---|
| `contract.py` | `Observation` (three RGB views, `ee_pos`, `ee_quat`, `gripper_pos`) and `SafeTarget` |
| `safety.py` | `SafetyChecker`: workspace box, offset and step limits, rotation, gripper range, NaN and shape checks |
| `registry.py` | `ProgramRegistry`: compile, smoke test on recorded observations, swap at a tick boundary, rollback, swap log |
| `watchdog.py` | Trips after N consecutive rejected or faulted ticks; the host then installs its hold program |
| `loop.py` | `HostLoop`: observe, deliver agent results, commit swap, run program, check, apply |
| `observations.py` | Ring buffer and the frozen `AgentView` read as REPL-style variables |
| `agents.py` | Parent, progress analyst, failure detector, program rewriter; `spawn` and `send` follow Prime Agent's `rlm.spawn` and `agent_message.send` |
| `mock.py` | `ScriptedModel` with per-scenario cube estimates and configurable latency |
| `env.py` | `FakeEnv` (kinematic EEF, toy grasp) and a `RoboLabAdapter` stub |
| `experiment.py` | Conditions A, B, C, episode metrics and the latency sweep |

## Clock modes

- `paused`: the simulation waits for every agent call in flight, as
  RoboLab's agentic policies do today. Latency adds wall time, not sim time.
- `non_pausing`: agent latency is charged in ticks. The robot holds its last
  safe target until a program is ready.

## Run

```bash
python -m pytest policies/async_rlm
python -m policies.async_rlm.experiment --out policies/async_rlm/results
```

`results/sweep.json` holds one metrics record per episode and
`results/sweep.md` the success-versus-latency tables. The scripted model is
given its cube estimates, so these numbers measure the plumbing, not agent
intelligence.

## Limits

- Programs run in-process with a reduced builtins table. That blocks
  imports but is not a sandbox, and the time budget is measured after the
  call returns, so a program that never returns hangs the loop.
- Agent calls are scheduled on the simulated clock in one thread. A real
  Prime Agent session needs a threaded or async runtime behind the same
  `Model` and `HostPort` interfaces.
