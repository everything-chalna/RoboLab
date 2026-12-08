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
| `env.py` | `Env` protocol and `FakeEnv` (kinematic EEF, toy grasp) |
| `robolab_env.py` | `RoboLabEnv`: one DROID RobolabEnv behind the `Env` protocol, EEF targets turned into joint steps by RoboLab's `DroidJointTargetAdapter` |
| `experiment.py` | Conditions A, B, C, episode metrics and the latency sweep |

## Clock modes

- `paused`: the simulation waits for every agent call in flight, as
  RoboLab's agentic policies do today. Latency adds wall time, not sim time.
- `non_pausing`: agent latency is charged in ticks. The robot holds its last
  safe target until a program is ready. The live host's wall-clock version of
  this mode is kept but no longer used for runs; `virtual` replaces it.
- `virtual` (live host): sim time is the reference at 15 Hz however fast the
  sim renders. A model call of L s wall time lets `round(L * 15 * latency_scale)`
  ticks of the installed program run before its result lands
  (`--latency-scale`, default 1). Each call is logged in `episode.json` under
  `calls` with its agent, model, start tick, latency and landing tick.

In the live host, `single`, `rlm_sync` and `rlm_async` first get an authoring
phase: the robot stays frozen at tick 0 until the first program is accepted,
240 s of wall time pass, or the agents have made 8 model calls
(`run_live.AUTHORING_*`). Calls in that phase cost no sim time, and a call
still running when the robot starts is charged only from that moment.
`episode.json` records the phase under `authoring` and flags its calls.
`per_step` writes no program and starts under the clock at once, so its
first target costs sim time and the programs' first versions do not.

## Run

```bash
python -m pytest policies/async_rlm
python -m policies.async_rlm.experiment --out policies/async_rlm/results
```

`results/sweep.json` holds one metrics record per episode and
`results/sweep.md` the success-versus-latency tables. The scripted model is
given its cube estimates, so these numbers measure the plumbing, not agent
intelligence.

## Live runs

`live.py` runs the same loop on the wall clock and serves a localhost RPC (`live_client.py`) that live agents use to read the view, propose programs and wait for ticks. `run_live.py` runs one episode per condition. Every prompt states the clock mode. The RLM root, `per_step` and `single` call gpt-6-astra and the RLM sub-LMs call gpt-6-luna, all with medium reasoning; `models_seen` and each call record name the model.

| Condition | Agent |
|---|---|
| `per_step` | One Codex CLI call per held target, like RoboLab's `agent_eef` |
| `single` | One program written from the first view; the host accepts no second one |
| `rlm_sync` | `rlm.py`: the root of a Recursive Language Model (Zhang, Kraska, Khattab) writes REPL code; `llm_query` calls a depth-one sub-LM and blocks, as in the paper |
| `rlm_async` | The same root and REPL, but `llm_query` returns at once and sub-LMs run while the root and the robot keep going |
| `prime_agent` | Prime Agent parent with three `rlm.spawn` sub-agents, kept as a reference agent setup |

In both RLM modes the root cannot propose a program itself: only a sub-LM reply requested with `propose=True` reaches the robot, and it is proposed the moment it lands. Phase 1.5 results (conditions A, B, C = `per_step`, Prime Agent single program, `prime_agent`) are in `results/live/README.md`.

```bash
python -m policies.async_rlm.run_live --condition rlm_async --scenario slip --clock virtual --episodes 1 --out OUT
python -m policies.async_rlm.run_live --summarize --out OUT
```

These commands make real model calls and need a ChatGPT login in Codex CLI (Prime Agent too for `prime_agent`).

## RoboLab on a GPU pod (Phase 2)

`robolab_host.py` runs one live episode on a RoboLab task with Isaac Sim and serves the same RPC on a fixed port. `run_pod.py` runs on the machine with the model logins: it starts the host over SSH, forwards the port with `ssh -L`, runs the agents through the tunnel and writes one `episode.json` per episode with both halves. `pod/runpod.py` creates, inspects and terminates the pod (reads `RUNPOD_API_KEY`), and `pod/setup_pod.sh` installs RoboLab on it with `uv sync --extra <isaac50|isaac51|isaac60>`. On RunPod's 595-branch drivers only `isaac60` (Isaac Sim 6.0.1, Isaac Lab 3.0.0b2) starts; Isaac Sim 5.0 and 5.1 crash in RTX start-up. `robolab_env.py` hands RoboLab's Lab-2 DROID adapter torch tensors and WXYZ quaternions on either Lab version.

The episode clock starts only after every agent the condition expects has registered (`root` for the RLM conditions), so session start-up costs no episode time; `prestart_wall_s` and `agent_checkin_s` record it. An agent that spawns or wakes another calls `host.reserve(name)` first, so the paused clock also waits while that agent starts up.

```bash
python -m policies.async_rlm.run_pod --ssh root@IP --ssh-port PORT --key KEY \
    --task BlackItemsInBinTask --condition rlm_async --clock virtual --episodes 1 --out OUT
```

## Limits

- Programs run in-process with a reduced builtins table. That blocks
  imports but is not a sandbox, and the time budget is measured after the
  call returns, so a program that never returns hangs the loop.
- Agent calls are scheduled on the simulated clock in one thread. A real
  Prime Agent session needs a threaded or async runtime behind the same
  `Model` and `HostPort` interfaces.
