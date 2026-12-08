# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a list of RoboLab cells over several prepared pods at once, within a RunPod spend cap.

Each pod gets one worker thread that takes the next cell from a shared queue and runs it with
run_pod on its own local tunnel port. A cell already holding an episode.json under --out is skipped,
so a stopped batch resumes where it left off. A cell whose run leaves no episode.json is queued once
more. Before every cell the worker reads the account balance; once the spend since the batch started
plus one more cell per worker would pass --cap-usd, no new cell starts. A worker terminates its pod
when it stops, unless --keep-pods. Reads RUNPOD_API_KEY and never passes it to run_pod.

    python -m policies.async_rlm.run_batch --pods pods.json --cells cells.txt --out OUT --cap-usd 40
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from policies.async_rlm.pod import runpod


@dataclass(frozen=True)
class Pod:
    id: str
    ip: str
    ssh_port: int
    local_port: int
    cost_per_hr: float


@dataclass(frozen=True)
class Cell:
    task: str
    condition: str

    @property
    def prefix(self) -> str:
        return f"{self.condition}_{self.task}_virtual_"


def done_cells(out: Path) -> set[str]:
    return {p.parent.name.rsplit("_virtual_", 1)[0] for p in out.glob("*/episode.json")}


def balance() -> float:
    return float(runpod.graphql("{ myself { clientBalance } }")["myself"]["clientBalance"])


class Batch:
    def __init__(self, args: argparse.Namespace, pods: list[Pod], cells: list[Cell]) -> None:
        self.args = args
        self.pods = pods
        self.cells: queue.Queue[tuple[Cell, int]] = queue.Queue()
        finished = done_cells(args.out)
        for cell in cells:
            if f"{cell.condition}_{cell.task}" not in finished:
                self.cells.put((cell, 0))
        self.start_balance = balance()
        self.lock = threading.Lock()
        self.log = args.out / "batch_log.jsonl"
        self.stopped = threading.Event()

    def record(self, **fields) -> None:
        line = json.dumps({"time": time.strftime("%H:%M:%S"), **fields})
        with self.lock:
            with self.log.open("a") as handle:
                handle.write(line + "\n")
        print(line, flush=True)

    def over_cap(self) -> bool:
        spent = self.start_balance - balance()
        reserve = sum(p.cost_per_hr for p in self.pods) * self.args.cell_hours
        if spent + reserve > self.args.cap_usd - self.args.spent_before_usd:
            self.record(event="cap", spent_usd=round(spent, 3), reserve_usd=round(reserve, 3))
            return True
        return False

    def run_cell(self, pod: Pod, cell: Cell) -> bool:
        before = set(self.args.out.glob(cell.prefix + "*/episode.json"))
        env = {k: v for k, v in os.environ.items() if k != "RUNPOD_API_KEY"}
        command = [
            sys.executable, "-m", "policies.async_rlm.run_pod", "--ssh", f"root@{pod.ip}",
            "--ssh-port", str(pod.ssh_port), "--key", str(self.args.key), "--task", cell.task,
            "--condition", cell.condition, "--clock", "virtual", "--episodes", "1", "--port", str(pod.local_port),
            "--out", str(self.args.out),
        ]
        log = self.args.out / "logs" / f"{cell.condition}_{cell.task}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as handle:
            try:
                subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT,
                               timeout=self.args.cell_timeout_s, check=False)
            except subprocess.TimeoutExpired:
                handle.write("batch: cell timed out\n")
        return bool(set(self.args.out.glob(cell.prefix + "*/episode.json")) - before)

    def work(self, pod: Pod) -> None:
        try:
            while not self.stopped.is_set():
                try:
                    cell, tries = self.cells.get_nowait()
                except queue.Empty:
                    break
                if self.over_cap():
                    self.stopped.set()
                    self.cells.put((cell, tries))
                    break
                self.record(event="start", pod=pod.id, task=cell.task, condition=cell.condition, attempt=tries + 1)
                ok = self.run_cell(pod, cell)
                self.record(event="end", pod=pod.id, task=cell.task, condition=cell.condition, ok=ok)
                if not ok and tries == 0:
                    self.cells.put((cell, 1))
        finally:
            if not self.args.keep_pods:
                runpod.terminate(pod.id)
                self.record(event="terminated", pod=pod.id)

    def run(self) -> None:
        threads = [threading.Thread(target=self.work, args=(pod,)) for pod in self.pods]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        left = []
        while not self.cells.empty():
            left.append(self.cells.get_nowait()[0])
        self.record(event="done", spent_usd=round(self.start_balance - balance(), 3),
                    cells_left=[f"{c.task}:{c.condition}" for c in left], pods_left=[p["id"] for p in runpod.pods()])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pods", type=Path, required=True, help="JSON list of {id, ip, ssh_port, local_port, cost_per_hr}")
    parser.add_argument("--cells", type=Path, required=True, help="one task:condition per line")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--cap-usd", type=float, required=True)
    parser.add_argument("--spent-before-usd", type=float, default=0.0, help="spend already counted against the cap")
    parser.add_argument("--cell-hours", type=float, default=1.0, help="hours one cell may still cost per pod")
    parser.add_argument("--cell-timeout-s", type=float, default=3.5 * 3600)
    parser.add_argument("--keep-pods", action="store_true", help="leave the pods running when the batch ends")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pods = [Pod(**p) for p in json.loads(args.pods.read_text())]
    cells = [Cell(*line.strip().split(":")) for line in args.cells.read_text().splitlines() if line.strip()]
    Batch(args, pods, cells).run()


if __name__ == "__main__":
    main()
