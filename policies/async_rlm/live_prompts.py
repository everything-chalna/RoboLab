# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompts for the live agents. One setup text is shared by every role."""

from __future__ import annotations

from dataclasses import asdict

from policies.async_rlm.contract import CAMERA_NAMES
from policies.async_rlm.env import CAMERA_GUIDE
from policies.async_rlm.live import Brief
from policies.async_rlm.safety import SafetyLimits

MODEL_SELECTOR = "openai-codex/gpt-6-astra"
THINKING = "medium"
EXPECTED_AGENTS = {"A": ("per_step",), "B": ("writer",), "C": ("parent", "analyst", "detector", "rewriter")}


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
enumerate, float, int, isinstance, len, list, max, min, range, round, sum, tuple, zip, plus the
module math. No imports. A program that reads obs.images can re-locate objects every tick, but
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


def clock_text(paused: bool, horizon_s: float, injected_latency_s: float = 0.0) -> str:
    """The explicit clock statement every agent prompt carries."""

    if paused:
        return (
            f"Clock: the simulator pauses while you think. Sim time advances only while every registered\n"
            f"agent is blocked in host.wait_ticks, so model inference costs no sim time. The control loop\n"
            f"runs at 15 Hz while it advances. The episode horizon is {horizon_s:g} s of sim time.\n"
        )
    return (
        f"Clock: the simulator and the robot do NOT pause while you think. The control loop runs at 15 Hz\n"
        f"on the wall clock, and the last program or target keeps running until it is replaced. The\n"
        f"episode horizon is {horizon_s:g} s, counted from the start of the episode. Injected extra\n"
        f"latency on your model calls: {injected_latency_s:g} s.\n"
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
