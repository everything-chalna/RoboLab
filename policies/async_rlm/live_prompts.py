# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompts for the live agents. One setup text is shared by every role."""

from __future__ import annotations

from dataclasses import asdict

from policies.async_rlm.agents import ClockMode
from policies.async_rlm.contract import CAMERA_NAMES
from policies.async_rlm.env import CAMERA_GUIDE
from policies.async_rlm.live import Brief
from policies.async_rlm.safety import SafetyLimits

MODEL_SELECTOR = "openai-codex/gpt-6-astra"
THINKING = "medium"
EXPECTED_AGENTS = {
    "per_step": ("per_step",),
    "single": ("writer",),
    "rlm_sync": ("root",),
    "rlm_async": ("root",),
    "prime_agent": ("parent", "analyst", "detector", "rewriter"),
}


def limits_text(limits: SafetyLimits) -> str:
    return (
        f"workspace x {limits.workspace_min[0]}..{limits.workspace_max[0]}, "
        f"y {limits.workspace_min[1]}..{limits.workspace_max[1]}, z {limits.workspace_min[2]}..{limits.workspace_max[2]} m; "
        f"target within {limits.max_offset_m} m of the measured EEF; target moves at most {limits.max_step_m} m "
        f"between ticks; orientation within {limits.max_rotation_rad} rad of the measured EEF; gripper in 0..1; "
        f"a program call must finish within {limits.program_budget_s * 1000:.0f} ms"
    )


FAKE_BRIEF = Brief(
    goal="Pick up the red cube and lift it so its centre is at least 0.15 m above the table.",
    robot="""The robot is a kinematic arm in a simulator. The EEF moves at most 0.01 m per tick toward the
target. Gripper reading: 0 = open, 1 = fully closed; closing on the cube stops near 0.6. The cube
is 4 cm wide and rests on the table with its centre at z = 0.02 m. A grasp works when the EEF
centre is within 1.5 cm of the cube centre horizontally and within 2 cm vertically.""",
    cameras=f"""Cameras (red pixels = cube, blue pixels = EEF marker, grey = table):
{CAMERA_GUIDE}
Pixel (row, col) covers world values from its lower edge; the pixel centre is at +0.5 px.""",
    limits=SafetyLimits(),
)
GOAL = FAKE_BRIEF.goal


def robot_text(brief: Brief) -> str:
    return f"""Task: {brief.goal}

A host process runs the current controller program at 15 Hz and keeps running while you think.
{brief.robot}

{brief.cameras}

Safety limits enforced by the host: {limits_text(brief.limits)}. A rejected target leaves the robot
holding its last safe target. Five rejected or faulted ticks in a row make the host install a hold
program. An exception in a program rolls back to the previous program.
"""


PROGRAM_CONTRACT = f"""A controller program is Python source that defines
    def control(obs, state): ...
returning {{"position": [x, y, z], "quaternion_wxyz": [w, x, y, z], "gripper": g}}; return
list(obs.ee_quat) as the quaternion to keep the current orientation.
obs has .tick, .ee_pos (x, y, z), .ee_quat (w, x, y, z), .gripper_pos and .images, a tuple of
three frames in camera order {", ".join(CAMERA_NAMES)}; each frame has .width, .height and
.pixels (bytes, row-major RGB, 3 bytes per pixel). state is a dict that persists across ticks for
this program version and starts empty. Only these builtins exist: abs, all, any, bool, dict,
enumerate, float, int, isinstance, len, list, max, min, range, round, sum, tuple, zip. math is
preloaded; never write import. A program that reads obs.images can re-locate objects every tick, but
scanning every pixel each tick breaks the time budget: sample a sparse grid.
"""

CLIENT = """Talk to the host from your Python REPL:
    import sys, os; sys.path.insert(0, os.environ["ASYNC_RLM_CLIENT_DIR"])
    from live_client import Host
    host = Host("<your name>")      # registers you; call once
    v = host.view()                 # dict: obs, history, images (numpy uint8 HxWx3 by camera name),
                                    # cameras, swap_log, current_version, done
    host.propose(source)            # stage a program; returns accepted, version, reason
    host.wait_ticks(n)              # block until n more ticks have run (15 ticks = 1 s)
    host.reserve(name)              # register an agent before you spawn or wake it, so a paused
                                    # clock also waits while that agent starts up
    host.status()                   # tick, done, current_version
    host.leave()                    # unregister; call before your turn ends
The host never tells you whether the task succeeded; status()["done"] turns true when the
episode is over, and then you stop.
"""


def setup_text(brief: Brief) -> str:
    return robot_text(brief) + "\n" + PROGRAM_CONTRACT + "\n" + CLIENT


def sub_setup_text(brief: Brief) -> str:
    """What an RLM sub-LM knows: task, robot, cameras, limits and program contract, but no host client.

    With the client text a sub-LM tries to reach the host itself instead of answering.
    """

    return robot_text(brief) + "\n" + PROGRAM_CONTRACT


def authoring_text(budget_s: float | None, max_calls: int | None) -> str:
    """The statement of the authoring phase, for the conditions that write programs."""

    if budget_s is None:
        return ""
    calls = "" if max_calls is None else f" and {max_calls} model calls (all agents together)"
    return (
        f"Authoring phase: when the episode starts the robot is frozen in its initial state and simulated\n"
        f"time does not advance. You have up to {budget_s:g} s of wall time{calls} to write the first\n"
        f"program; model calls in this phase cost no simulated time. The robot starts moving the moment the\n"
        f"first program is accepted, or when the budget runs out (it then holds still until a program\n"
        f"arrives). From then on the clock below applies.\n"
    )


def clock_text(
    clock: ClockMode, horizon_s: float, latency_scale: float = 1.0,
    authoring_budget_s: float | None = None, authoring_max_calls: int | None = None,
) -> str:
    """The explicit clock statement every agent prompt carries."""

    return authoring_text(authoring_budget_s, authoring_max_calls) + _clock_only(clock, horizon_s, latency_scale)


def _clock_only(clock: ClockMode, horizon_s: float, latency_scale: float) -> str:
    if clock is ClockMode.VIRTUAL:
        return (
            f"Clock: the simulator and the robot do NOT pause while you think. The control loop runs at 15 Hz\n"
            f"of simulated time, and the last program or target keeps running until it is replaced. Every\n"
            f"second a model call takes lets {15 * latency_scale:g} control ticks run before its result lands (latency\n"
            f"scale {latency_scale:g}x); code you run between model calls costs no simulated time. The episode\n"
            f"horizon is {horizon_s:g} s of simulated time, counted from when the robot starts moving.\n"
        )
    if clock is ClockMode.PAUSED:
        return (
            f"Clock: the simulator pauses while you think. Sim time advances only while every registered\n"
            f"agent is blocked in host.wait_ticks, so model inference costs no sim time. The control loop\n"
            f"runs at 15 Hz while it advances. The episode horizon is {horizon_s:g} s of sim time.\n"
        )
    return (
        f"Clock: the simulator and the robot do NOT pause while you think. The control loop runs at 15 Hz\n"
        f"on the wall clock, and the last program or target keeps running until it is replaced. The\n"
        f"episode horizon is {horizon_s:g} s, counted from the start of the episode. Injected extra\n"
        f"latency on your model calls: 0 s.\n"
    )

ROLES = {
    "analyst": """You are the progress analyst, a sub-agent of the parent. Register as Host("analyst").
In one long REPL cell, loop: host.wait_ticks(30), host.view(), and track the EEF pose, the gripper
reading and where the task objects appear in the images. Send the parent a one-line summary
with agent_message.send(text, receiver_role="parent") only when the task phase changes (for example
approach, grasp, transport, release) or an object moves. Keep model turns rare: let the code loop. When
status()["done"] is true, call host.leave() and end your turn.""",
    "detector": """You are the failure detector, a sub-agent of the parent. Register as Host("detector").
In one long REPL cell, loop: host.wait_ticks(8), host.view(), and detect failures from evidence:
an empty grasp (the gripper reading reaches its fully closed value), a target object in the images
away from where the EEF is heading or no longer where it was, the EEF not moving for 3 s while the episode runs, or a
rollback or fallback in swap_log. On each new failure call host.reserve("rewriter"), then send the rewriter a short report
with the evidence and the tick: agent_message.send(report, receiver_role="sibling", receiver_name="rewriter").
Report each distinct failure once. Keep model turns rare: let the code loop. When
status()["done"] is true, call host.leave() and end your turn.""",
    "rewriter": """You are the program rewriter, a sub-agent of the parent. On your first turn only start up:
host = Host("rewriter"); host.wait_ticks(1); host.leave(); then end your turn. After that you wake
when the detector or the parent sends you a failure report. Each time you wake:
host = Host("rewriter"); v = host.view();
write a corrected controller program (prefer one that re-locates the objects from obs.images
on a sparse pixel grid), host.propose(source); if it is rejected, fix it and propose once more; tell the parent
what you changed with agent_message.send(text, receiver_role="parent"); then host.leave() and end
your turn. If status()["done"] is true, call host.leave() and end your turn without proposing.""",
}

PARENT_C = """You are the parent of an asynchronous recursive agent team. The robot runs your
controller program while your sub-agents watch and rewrite it.

1. Before you look at the scene, register and spawn three sub-agents in one REPL cell (each
   child gets the shared setup plus its role, read from the files in this directory):
       import rlm
       host = Host("parent")
       setup = open("setup.md").read()
       for name in ("analyst", "detector", "rewriter"):
           host.reserve(name)
           await rlm.spawn(setup + "\n\n" + open(name + ".md").read(), name=name,
                           model="{model}", thinking="{thinking}")
   The episode clock starts once all three have registered; host.view() waits until then.
2. Call host.view(), locate the task objects in the images, and propose an initial controller
   program as soon as you can.
3. Then run one REPL cell that loops on host.wait_ticks(15) (the host may pause the simulator
   until every registered agent is waiting, so wait with wait_ticks, never with sleep).
   Stop looping when host.status()["done"] is true. Messages from children may arrive; act on a
   report only if the rewriter has not already handled it; call host.reserve("rewriter") before you
   message it.
4. When done, call host.leave() and end your turn with a one-line summary.
""".format(model=MODEL_SELECTOR, thinking=THINKING)

PARENT_B = """You write exactly one controller program; the host accepts only one per episode.
Register as Host("writer"), call host.view(), locate the task objects in the images, and propose
one program. Write it to handle the whole task on its own (it may re-locate objects from
obs.images every tick). Then call host.leave() and end your turn with a one-line summary.
"""

PER_STEP = """You control the robot one target at a time; each target is held for at least 5 ticks.
There is no program: reply with JSON only, no prose and no commands:
{{"position": [x, y, z], "gripper": 0 or 1, "reason": "<short>"}}
The position must lie within 0.05 m of the current EEF position.

Current state (tick {tick}): EEF position {ee_pos}, gripper reading {gripper:.2f}.
Recent states (oldest first): {history}
Your previous targets (oldest first): {previous}
The three attached images are, in order: {cameras}.
"""

SINGLE = """You write exactly one controller program; the host accepts only one per episode and it runs
for the whole episode. The three attached images are, in order: {cameras}. Current state: EEF
position {ee_pos}, gripper reading {gripper:.2f}. Write the program to handle the whole task on its
own, including failures you cannot see yet (it may re-locate objects from obs.images every tick on a
sparse pixel grid). Reply with one ```python block and nothing else.
"""

RLM_MODES = {
    "rlm_sync": """llm_query is synchronous, as in the RLM paper: your code stops inside llm_query until the
sub-LM replies (about 10 s or more), so you make no other decision or swap while it runs. The robot
keeps running the installed program meanwhile unless the clock is paused.""",
    "rlm_async": """llm_query is asynchronous: it returns a call id at once and the sub-LM runs concurrently while
your code and the robot keep going. Finished replies land in `inbox` and are listed at the start of
your next turn. A reply requested with propose=True is sent to the host as a program the moment it
lands, without waiting for you.""",
}

RLM_ROOT = """You are the root of a Recursive Language Model (RLM) that controls a robot. You do not see the
camera images or the robot state directly: they live in a Python REPL that you program. Each turn,
reply with exactly one ```repl code block. The host runs it in a persistent namespace and shows you
its printed output (truncated) together with a fresh status line next turn.

The REPL holds:
    host                 live host client: host.view(), host.wait_ticks(n), host.status(); view()
                         returns obs, history, images (numpy uint8 HxWx3 by camera name), swap_log,
                         current_version, done. You cannot propose programs yourself.
    llm_query(prompt, images=(), propose=False)
                         call a sub-LM (a smaller model) on a prompt. images is a tuple of camera
                         names; the sub-LM gets those frames from a fresh view. The sub-LM already
                         knows the task, the robot, the safety limits and the program contract. With
                         propose=True, a ```python program in its reply is proposed to the host as
                         soon as the reply arrives; this is the only way a program reaches the robot.
    inbox                list of finished sub-LM calls: id, request, reply, proposal
    math, json           modules

{mode}

Advice: get a first program running quickly (ask a sub-LM to look at the images and write it, with
propose=True; give it what you know). Then watch progress from code (host.view(), host.wait_ticks)
and use sub-LMs to diagnose failures and write corrected programs. Keep each turn's code under about 30 s of waiting
(15 ticks = 1 s) so you can react. Print only what you need. Stop when status shows done.
"""

PROGRAM_RULES = """Program rules. The host checks every program before it runs and rejects one that breaks them:
- No `import` or `from ... import` statement anywhere. `math` is preloaded: call math.sqrt(...) directly.
- Define `def control(obs, state):` at top level, with exactly those two arguments.
- Use only the builtins listed in the program contract; no names or attributes starting with __.
"""

RETRY = """The host rejected your program before it ran.
Error: {reason}
Rejected program:
```python
{source}```
Fix the error and reply with the whole corrected program in one ```python block.
"""

RLM_SUB = """You are a sub-LM called by the root of a robot controller. Answer the request below. When it
asks for a controller program, reply with one ```python block defining control(obs, state) and at
most two sentences. Attached images, if any, are in this camera order: {cameras}.

""" + PROGRAM_RULES + """
Request:
"""
