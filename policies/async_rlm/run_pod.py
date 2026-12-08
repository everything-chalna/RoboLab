# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run live RoboLab episodes with the host on a GPU pod and the agents on this machine.

The model logins never leave this machine: the pod runs only Isaac Sim and
``robolab_host.py``, and the agents reach its RPC through ``ssh -L``.
For each episode this script starts the host over SSH, waits until it
serves, runs the condition's agents through the tunnel, copies the host's
files back and writes one episode.json that joins both halves.

    python -m policies.async_rlm.run_pod --ssh root@1.2.3.4 --ssh-port 22022 --key ~/.ssh/pod \\
        --task BowlStackingLeftOnRightTask --condition rlm_async --clock virtual --episodes 1 --out <dir>
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import statistics
import subprocess
import time
from pathlib import Path

from policies.async_rlm import live_client
from policies.async_rlm.run_live import CONDITIONS, run_remote_agents

REMOTE_REPO = "/workspace/robolab"
REMOTE_PYTHON = "OMNI_KIT_ACCEPT_EULA=YES /workspace/robolab/.venv/bin/python"
REMOTE_OUT = "/workspace/out"


class Pod:
    def __init__(self, target: str, port: int, key: Path) -> None:
        self.base = ["-i", str(key), "-o", "StrictHostKeyChecking=accept-new", "-o", "ServerAliveInterval=15"]
        self.target = target
        self.port = port

    def ssh(self, *options: str) -> list[str]:
        """The ssh command line up to the target; append a remote command to run one."""

        return ["ssh", *self.base, "-p", str(self.port), *options, self.target]

    def copy_back(self, remote: str, local: Path) -> None:
        subprocess.run(["scp", *self.base, "-P", str(self.port), "-rq", f"{self.target}:{remote}", str(local)], check=True)


def assert_port_free(port: int) -> None:
    """Fail before launching when another local process already listens on the tunnel port.

    Otherwise ssh -L binds only the free address family and the agents talk to that other process.
    """

    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as exc:
            raise RuntimeError(f"local port {port} is taken; pass a free --port") from exc


def wait_ready(url: str, process: subprocess.Popen, timeout_s: float) -> float:
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        if process.poll() is not None:
            raise RuntimeError(f"host exited with code {process.returncode} before serving")
        try:
            live_client.request(url, "status", "driver")
            return time.monotonic() - start
        except OSError:
            time.sleep(2.0)
    raise TimeoutError("host did not serve in time")


def tunnel_rtt_ms(url: str, samples: int = 5) -> float:
    times = []
    for _ in range(samples):
        start = time.monotonic()
        live_client.request(url, "status", "driver")
        times.append((time.monotonic() - start) * 1000)
    return round(statistics.median(times), 1)


def run_one(pod: Pod, args: argparse.Namespace, folder: Path, url: str) -> dict:
    remote = f"{REMOTE_OUT}/{folder.name}"
    command = (
        f"cd {REMOTE_REPO} && {REMOTE_PYTHON} -m policies.async_rlm.robolab_host --headless "
        f"--task {args.task} --condition {args.condition} --clock {args.clock} --port {args.port} "
        f"--out {remote} --seed {args.seed} --latency-scale {args.latency_scale:g}"
        + (f" --horizon-s {args.horizon_s:g}" if args.horizon_s else "")
    )
    launched = time.monotonic()
    with open(folder / "host.log", "w") as log:
        process = subprocess.Popen([*pod.ssh(), command], stdout=log, stderr=subprocess.STDOUT)
        try:
            startup_s = wait_ready(url, process, args.host_start_timeout_s)
            rtt = tunnel_rtt_ms(url)
            agents = run_remote_agents(args.condition, url, folder)
            process.wait(timeout=600)
        finally:
            if process.poll() is None:
                process.terminate()
    pod.copy_back(remote, folder / "host")
    host = json.loads((folder / "host" / "host.json").read_text())
    record = {
        **host,
        **agents,
        "host_startup_s": round(startup_s, 1),
        "tunnel_rtt_ms": rtt,
        "episode_total_wall_s": round(time.monotonic() - launched, 1),
    }
    (folder / "episode.json").write_text(json.dumps(record, indent=1) + "\n")
    for name in ("programs", "frames"):
        if (folder / "host" / name).exists():
            shutil.copytree(folder / "host" / name, folder / name, dirs_exist_ok=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ssh", required=True, help="user@host of the pod")
    parser.add_argument("--ssh-port", type=int, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--clock", choices=("paused", "non_pausing", "virtual"), required=True)
    parser.add_argument("--latency-scale", type=float, default=1.0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--horizon-s", type=float, default=None)
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--host-start-timeout-s", type=float, default=1200.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pod = Pod(args.ssh, args.ssh_port, args.key)
    url = f"http://127.0.0.1:{args.port}"
    assert_port_free(args.port)
    tunnel = subprocess.Popen(pod.ssh("-N", "-o", "ExitOnForwardFailure=yes", "-L", f"{args.port}:127.0.0.1:{args.port}"))
    try:
        for index in range(args.episodes):
            stamp = time.strftime("%Y%m%dT%H%M%S")
            folder = args.out / f"{args.condition}_{args.task}_{args.clock}_{stamp}_{index}"
            folder.mkdir(parents=True)
            record = run_one(pod, args, folder, url)
            keys = ("condition", "task", "clock_mode", "success", "end_reason", "sim_time_s", "wall_time_s",
                    "achieved_hz", "prestart_wall_s", "model_calls", "models_seen", "agent_errors")
            print(json.dumps({**{k: record.get(k) for k in keys}, "folder": str(folder)}), flush=True)
    finally:
        tunnel.terminate()


if __name__ == "__main__":
    main()
