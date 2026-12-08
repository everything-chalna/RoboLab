# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live agent drivers: Prime Agent sessions for conditions B and C, Codex per-step agent for A."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from policies.async_rlm import live_client
from policies.async_rlm.contract import CAMERA_NAMES, Image
from policies.async_rlm.live_prompts import (
    MODEL_SELECTOR,
    PARENT_B,
    PARENT_C,
    PER_STEP,
    ROLES,
    THINKING,
)
from policies.async_rlm.png import encode_png

PRIME_AGENT = Path(os.environ.get("PRIME_AGENT_BIN", Path.home() / ".capy/work/asyncrlm/pa-prefix/bin/prime-agent"))
CODEX = os.environ.get("CODEX_BIN", "codex")
ASTRA = "gpt-6-astra"
LUNA = "gpt-6-luna"
TARGET_HOLD_TICKS = 5
_RUN_LOCK = threading.Lock()


@dataclass
class AgentRun:
    model_calls: int = 0
    tokens: int = 0
    api_equivalent_usd: float = 0.0
    errors: list[str] = field(default_factory=list)
    models: set[str] = field(default_factory=set)
    log_dir: str = ""
    program_attempts: list[dict] = field(default_factory=list)


def _env(url: str, workdir: Path) -> dict:
    env = dict(os.environ)
    env.update(
        ASYNC_RLM_URL=url,
        ASYNC_RLM_CLIENT_DIR=str(workdir),
        PRIME_AGENT_TELEMETRY="0",
    )
    return env


def _count_prime_calls(roots: list[Path], run: AgentRun) -> None:
    """Count assistant replies (one per model call) in every session file under the roots."""

    seen: set[str] = set()
    for root in roots:
        for path in root.rglob("*.jsonl"):
            for line in path.read_text(errors="ignore").splitlines():
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                message = entry.get("message") if isinstance(entry.get("message"), dict) else entry
                if message.get("role") != "assistant" or "usage" not in message:
                    continue
                key = message.get("responseId") or f"{path}:{message.get('timestamp')}"
                if key in seen:
                    continue
                seen.add(key)
                usage = message["usage"]
                run.models.add(f"{message.get('provider')}/{message.get('model')}")
                run.model_calls += 1
                run.tokens += int(usage.get("totalTokens", 0))
                run.api_equivalent_usd += float(usage.get("cost", {}).get("total", 0.0))


def run_prime_agent(
    condition: str, url: str, workdir: Path, done: threading.Event, clock: str, setup: str, grace_s: float = 90.0
) -> AgentRun:
    """Run one Prime Agent parent (B: single writer, C: parent plus three sub-agents) until the episode ends."""

    workdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(live_client.__file__, workdir / "live_client.py")
    (workdir / "setup.md").write_text(clock + "\n" + setup)
    for name, text in ROLES.items():
        (workdir / f"{name}.md").write_text(text)
    prompt = clock + "\n" + setup + "\n\n" + (PARENT_C if condition == "C" else PARENT_B)
    sessions = workdir / "sessions"
    command = [
        str(PRIME_AGENT), "-p", "--mode", "json", "--provider", "openai-codex", "--model", ASTRA,
        "--thinking", THINKING, "--session-dir", str(sessions), "-nc", "-ns", "-np", prompt,
    ]
    run = AgentRun(log_dir=str(workdir))
    with open(workdir / "parent.jsonl", "w") as out, open(workdir / "parent.err", "w") as err:
        process = subprocess.Popen(command, cwd=workdir, env=_env(url, workdir), stdout=out, stderr=err)
        done.wait()
        try:
            process.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            run.errors.append("parent did not exit after the episode ended; terminated")
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
    artifacts = Path.home() / ".prime/agent/session-artifacts"
    roots = [sessions] + [artifacts / path.stem for path in sessions.glob("*.jsonl")]
    _count_prime_calls([root for root in roots if root.exists()], run)
    if run.models != {MODEL_SELECTOR}:
        run.errors.append(f"INVALID: calls to models other than {MODEL_SELECTOR}: {sorted(run.models)}")
    if process.returncode not in (0, None):
        run.errors.append(f"parent exit code {process.returncode}")
    return run


def _write_images(images: dict, folder: Path, label: str) -> list[Path]:
    """Write the given frames as PNGs in camera order; ``images`` may hold any subset of the cameras."""

    paths = []
    for name in (name for name in CAMERA_NAMES if name in images):
        image = images[name]
        raw = image.tobytes() if hasattr(image, "tobytes") else image["rgb"]
        height, width = (image.shape[0], image.shape[1]) if hasattr(image, "shape") else (image["height"], image["width"])
        path = folder / f"{label}_{name}.png"
        path.write_bytes(encode_png(Image(width, height, raw)))
        paths.append(path)
    return paths


def codex_call(
    prompt: str, images: list[Path], workdir: Path, label: str, run: AgentRun, clock: tuple[str, str],
    timeout_s: float = 180.0, model: str = ASTRA,
) -> str:
    """One stateless gpt-6-astra (medium) call through Codex CLI; returns the final message, logs events.

    ``clock`` is (host url, agent name): the call is reported to the host, which records its latency and,
    under the virtual clock, lets the result land only after the matching number of ticks. ``model`` is
    gpt-6-astra unless the caller is an RLM sub-LM. Adds the call, its model and its tokens to ``run``.
    Raises on a timeout or a missing answer.
    """

    answer = workdir / f"{label}_answer.txt"
    (workdir / f"{label}_prompt.txt").write_text(prompt)
    command = [
        CODEX, "exec", "-m", model, "-c", f'model_reasoning_effort="{THINKING}"', "--skip-git-repo-check",
        "--ephemeral", "-s", "read-only", "--json", "-o", str(answer),
    ]
    for path in images:
        command += ["-i", str(path)]
    command += ["--", prompt]
    with live_client.model_call(*clock, f"codex-cli/{model}"):
        result = subprocess.run(command, cwd=workdir, capture_output=True, text=True, timeout=timeout_s)
    (workdir / f"{label}_events.jsonl").write_text(result.stdout)
    turns = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    completed = [t for t in turns if t.get("type") == "turn.completed"]
    with _RUN_LOCK:
        run.models.add(f"codex-cli/{model}")
        run.model_calls += max(1, len(completed))
        for t in completed:
            usage = t.get("usage", {})
            run.tokens += int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0))
    return answer.read_text()


def _constant_program(target: dict) -> str:
    return f"def control(obs, state):\n    return {target!r}\n"


def run_codex_per_step(
    url: str, workdir: Path, done: threading.Event, clock: str, robot: str, call_timeout_s: float = 180.0
) -> AgentRun:
    """Condition A: one Codex call per held target, like RoboLab's agent_eef policy."""

    workdir.mkdir(parents=True, exist_ok=True)
    host = live_client.Host("per_step", url)
    run = AgentRun(log_dir=str(workdir))
    previous: list[str] = []
    step = 0
    while not done.is_set():
        view = host.view(history=5)
        if view["done"]:
            break
        obs = view["obs"]
        prompt = clock + "\n" + robot + "\n" + PER_STEP.format(
            tick=obs["tick"],
            ee_pos=[round(v, 4) for v in obs["ee_pos"]],
            gripper=obs["gripper_pos"],
            history=[(h["tick"], [round(v, 4) for v in h["ee_pos"]], round(h["gripper_pos"], 2)) for h in view["history"]],
            previous=previous[-5:] or "none",
            cameras=", ".join(CAMERA_NAMES),
        )
        images = _write_images(view["images"], workdir, f"step{step:03d}")
        try:
            text = codex_call(prompt, images, workdir, f"step{step:03d}", run, (url, "per_step"), call_timeout_s)
            reply = json.loads(text.strip().strip("`").removeprefix("json").strip())
            target = {
                "position": [float(v) for v in reply["position"]],
                "quaternion_wxyz": [float(v) for v in obs["ee_quat"]],
                "gripper": float(reply["gripper"]),
            }
            outcome = host.propose(_constant_program(target))
            previous.append(f"{target['position']} g={target['gripper']} ({'ok' if outcome['accepted'] else outcome['reason']})")
        except Exception as exc:
            run.errors.append(f"step {step}: {type(exc).__name__}: {exc}"[:300])
        step += 1
        host.wait_ticks(TARGET_HOLD_TICKS)
    host.leave()
    return run
