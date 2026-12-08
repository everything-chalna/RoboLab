# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve one live episode on a RoboLab task: Isaac Sim, the env, the safety host and the RPC.

Runs on the GPU machine. The agents run elsewhere and reach the RPC on
127.0.0.1:--port through an SSH tunnel (``run_pod.py``). Writes host.json,
the accepted programs and first/last camera frames under --out.

    python -m policies.async_rlm.robolab_host --task BowlStackingLeftOnRightTask \\
        --condition rlm_async --clock virtual --port 8765 --out /workspace/out/ep0 --headless
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2  # noqa: E402,F401 -- must import before isaaclab, as in RoboLab's own runners
from isaaclab.app import AppLauncher  # noqa: E402

from policies.async_rlm.live_prompts import EXPECTED_AGENTS  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", required=True)
parser.add_argument("--condition", choices=tuple(EXPECTED_AGENTS), required=True)
parser.add_argument("--clock", choices=("paused", "non_pausing", "virtual"), required=True)
parser.add_argument("--latency-scale", type=float, default=1.0)
parser.add_argument("--port", type=int, default=8765)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--image-width", type=int, default=224)
parser.add_argument("--horizon-s", type=float, default=None, help="cap below the task's own episode length")
parser.add_argument("--prestart-timeout-s", type=float, default=300.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
simulation_app = AppLauncher(args).app

from policies.ai_native.agentic.run_config import resolve_droid_camera_preset  # noqa: E402
from policies.async_rlm.agents import ClockMode  # noqa: E402
from policies.async_rlm.contract import CAMERA_NAMES, CONTROL_HZ  # noqa: E402
from policies.async_rlm.live import LiveHost  # noqa: E402
from policies.async_rlm.png import encode_png  # noqa: E402
from policies.async_rlm.robolab_env import RoboLabEnv, robolab_brief  # noqa: E402
from policies.async_rlm.run_live import host_record, live_config  # noqa: E402
from robolab.core.environments.runtime import create_env  # noqa: E402
from robolab.core.task.instruction import primary_instruction  # noqa: E402
from robolab.registrations.droid import camera_presets  # noqa: E402
from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs  # noqa: E402


def save_frames(env: RoboLabEnv, folder: Path, label: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, image in zip(CAMERA_NAMES, env.observe().images):
        (folder / f"{label}_{name}.png").write_bytes(encode_png(image))


def main() -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    cameras = getattr(camera_presets, resolve_droid_camera_preset(CAMERA_NAMES))
    auto_register_droid_envs(task=[args.task], cameras=cameras)
    env, env_cfg = create_env(args.task, device=args.device, seed=args.seed, num_envs=1, policy="async_rlm")
    try:
        live_env = RoboLabEnv(env, args.image_width)
        _, goal = primary_instruction(env_cfg.instruction)
        first = live_env.observe().images[0]
        brief = robolab_brief(goal, (first.width, first.height))
        task_ticks = int(env.max_episode_length)
        max_ticks = task_ticks if args.horizon_s is None else min(task_ticks, round(args.horizon_s * CONTROL_HZ))
        config = dataclasses.replace(
            live_config(args.condition, ClockMode(args.clock), max_ticks, args.latency_scale),
            prestart_timeout_s=args.prestart_timeout_s, wall_timeout_s=7200.0, paused_stall_s=900.0,
        )
        host = LiveHost(live_env, brief, config)
        save_frames(live_env, args.out / "frames", "start")
        url = host.serve(args.port)
        print(json.dumps({"ready": url, "goal": goal, "max_ticks": max_ticks, "task_ticks": task_ticks}), flush=True)
        stats = host.run()
        lingering = host.drain()
        host.close()
        save_frames(live_env, args.out / "frames", "end")
        record = host_record(host, args.condition, args.task, args.out)
        running_s = stats.wall_s - stats.paused_wall_s
        record.update(
            task=args.task,
            task_horizon_s=task_ticks / CONTROL_HZ,
            seed=args.seed,
            achieved_hz=round(host.tick / running_s, 2) if running_s > 0 else None,
            env_results=env.get_env_results(),
            agents_not_left=lingering,
        )
        (args.out / "host.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
        print(json.dumps({k: record[k] for k in ("success", "end_reason", "sim_time_s", "wall_time_s",
                                                  "achieved_hz")}), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[async_rlm] host failed: {exc}", flush=True)
        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
    simulation_app.close()
