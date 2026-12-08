# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recursive Language Model controllers after Zhang, Kraska and Khattab (RLM), plus the single-program writer.

The root LM never sees images or state in its prompt. It writes ```repl code
that runs in a persistent Python namespace holding the live host client and
``llm_query``, which calls a sub-LM (depth one, as in the paper) on a prompt and chosen camera frames. As in the paper's big-root /
small-sub split, the root is gpt-6-astra and sub-LMs are gpt-6-luna, both
with medium reasoning. Programs reach the robot only
from sub-LM replies asked for with ``propose=True``; the root watches,
decides and delegates. The two modes differ only in
whether the root waits for its sub-calls:

  rlm_sync   ``llm_query`` blocks until the sub-LM replies (the paper's RLM).
  rlm_async  ``llm_query`` returns a call id at once; replies land in
             ``inbox``.

In both modes a reply asked for with ``propose=True`` is sent to the host
the moment it lands (hot-swap at the next tick boundary); in sync mode that
moment is also when the root resumes.

Either way the robot keeps running the installed program under the
non-pausing clock. Every sub-call registers with the host while it runs, so
the paused clock also stops for it.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import math
import re
import threading
import traceback
from pathlib import Path
from typing import Callable

from policies.async_rlm import live_client
from policies.async_rlm.contract import CAMERA_NAMES
from policies.async_rlm.live_agents import LUNA, AgentRun, _write_images, codex_call
from policies.async_rlm.live_prompts import PROGRAM_RULES, RETRY, RLM_MODES, RLM_ROOT, RLM_SUB, SINGLE

OUTPUT_LIMIT = 2000
SUB_MODEL = LUNA
RETRYABLE = ("lint:", "compile failed:")
CODE_BLOCK = re.compile(r"```(?:repl|python|py)?[ \t]*\n(.*?)```", re.DOTALL)


def code_block(text: str) -> str | None:
    """The first fenced code block in a model reply, or None."""

    match = CODE_BLOCK.search(text)
    return match.group(1) if match else None


def propose_with_retry(
    label: str, prompt: str, reply: str, ask: Callable[[str, str], str], propose: Callable[[str], dict], run: AgentRun
) -> list[dict]:
    """Propose the program in ``reply``; after a lint or compile rejection, ask the same model once more.

    ``ask(prompt, label)`` makes one model call. The retry prompt is the original prompt plus the
    rejected source and the host's error. Every attempt is recorded in ``run.program_attempts`` and returned.
    """

    attempts: list[dict] = []
    for retry in (False, True):
        source = code_block(reply)
        outcome = (
            propose(source) if source is not None
            else {"accepted": False, "version": None, "reason": "reply held no python block"}
        )
        attempts.append({"label": label + ("_retry" if retry else ""), "retry": retry, **outcome})
        if retry or outcome["accepted"] or source is None or not outcome["reason"].startswith(RETRYABLE):
            break
        reply = ask(prompt + "\n\n" + RETRY.format(source=source, reason=outcome["reason"]), label + "_retry")
    run.program_attempts.extend(attempts)
    return attempts


def run_single(url: str, workdir: Path, done: threading.Event, clock: str, setup: str) -> AgentRun:
    """One program written from the first view; the host accepts no second one."""

    workdir.mkdir(parents=True, exist_ok=True)
    run = AgentRun(log_dir=str(workdir))
    host = live_client.Host("writer", url)
    view = host.view()
    obs = view["obs"]
    prompt = clock + "\n" + setup + "\n\n" + PROGRAM_RULES + "\n" + SINGLE.format(
        cameras=", ".join(CAMERA_NAMES), ee_pos=[round(v, 4) for v in obs["ee_pos"]], gripper=obs["gripper_pos"]
    )
    try:
        images = _write_images(view["images"], workdir, "single")

        def ask(text: str, label: str) -> str:
            return codex_call(text, images, workdir, label, run, (url, "writer"))

        attempts = propose_with_retry("single", prompt, ask(prompt, "single"), ask, host.propose, run)
        if not attempts[-1]["accepted"]:
            run.errors.append(f"program rejected: {attempts[-1]['reason']}"[:300])
    except Exception as exc:
        run.errors.append(f"{type(exc).__name__}: {exc}"[:300])
    host.leave()
    return run


class RootHost:
    """What the root's REPL sees of the host: it can watch and wait, but only sub-LMs propose programs."""

    def __init__(self, host: live_client.Host) -> None:
        self.view = host.view
        self.wait_ticks = host.wait_ticks
        self.status = host.status


class Repl:
    """The root's persistent namespace and its sub-LM calls."""

    def __init__(self, mode: str, url: str, workdir: Path, clock: str, sub_setup: str, run: AgentRun) -> None:
        self.mode = mode
        self.url = url
        self.workdir = workdir
        self.sub_preamble = clock + "\n" + sub_setup + "\n\n"
        self.run = run
        self.host = live_client.Host("root", url)
        self.inbox: list[dict] = []
        self.delivered = 0
        self.threads: list[threading.Thread] = []
        self._ids = itertools.count(1)
        self.namespace = {
            "host": RootHost(self.host), "llm_query": self.llm_query, "inbox": self.inbox, "math": math, "json": json,
        }

    def llm_query(self, prompt: str, images: tuple[str, ...] = (), propose: bool = False):
        call_id = f"sub{next(self._ids)}"
        names = tuple(name for name in CAMERA_NAMES if name in tuple(images))
        view = self.host.view()
        paths = _write_images({n: view["images"][n] for n in names}, self.workdir, call_id)
        text = self.sub_preamble + RLM_SUB.format(cameras=", ".join(names) or "none") + prompt
        live_client.request(self.url, "reserve", "root", name=call_id)

        def work() -> dict:
            result = {"id": call_id, "request": prompt[:300], "reply": "", "proposal": None, "attempts": []}

            def ask(query: str, label: str) -> str:
                return codex_call(query, paths, self.workdir, label, self.run, (self.url, call_id), model=SUB_MODEL)

            def submit(source: str) -> dict:
                return live_client.request(
                    self.url, "propose", call_id, source=source, based_on_tick=view["obs"]["tick"]
                )

            try:
                result["reply"] = ask(text, call_id)
                if propose and code_block(result["reply"]) is not None:
                    result["attempts"] = propose_with_retry(call_id, text, result["reply"], ask, submit, self.run)
                    result["proposal"] = result["attempts"][-1]
            except Exception as exc:
                result["reply"] = f"ERROR {type(exc).__name__}: {exc}"[:500]
                self.run.errors.append(f"{call_id}: {result['reply']}")
            finally:
                live_client.request(self.url, "leave", call_id)
            self.inbox.append(result)
            return result

        if self.mode == "rlm_sync":
            live_client.request(self.url, "delegate", "root", on=True)
            try:
                return work()
            finally:
                live_client.request(self.url, "delegate", "root", on=False)
        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        self.threads.append(thread)
        return call_id

    def execute(self, code: str) -> str:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            try:
                exec(compile(code, "<repl>", "exec"), self.namespace)
            except Exception:
                print(traceback.format_exc(limit=3))
        output = buffer.getvalue()
        if len(output) > OUTPUT_LIMIT:
            output = output[:OUTPUT_LIMIT] + f"\n... ({len(output) - OUTPUT_LIMIT} more characters)"
        return output

    def status(self) -> tuple[bool, str]:
        view = self.host.view(history=1)
        obs = view["obs"]
        swaps = [(s["tick"], s["to_version"], s["reason"]) for s in view["swap_log"][-4:]]
        fresh = self.inbox[self.delivered:]
        self.delivered = len(self.inbox)
        landed = "".join(f"\n  {r['id']}: proposal={r['proposal']} reply={r['reply'][:400]!r}" for r in fresh)
        running = sum(thread.is_alive() for thread in self.threads)
        line = (
            f"tick {obs['tick']} {'robot moving' if view['moving'] else 'authoring, robot frozen'} "
            f"done {view['done']} ee_pos {[round(v, 3) for v in obs['ee_pos']]} "
            f"gripper {obs['gripper_pos']:.2f} program v{view['current_version']} recent swaps {swaps} "
            f"sub-calls running {running}; newly finished:{landed or ' none'}"
        )
        return view["done"], line


def run_rlm(
    mode: str, url: str, workdir: Path, done: threading.Event, clock: str, setup: str, sub_setup: str,
    max_turns: int = 200,
) -> AgentRun:
    """Root turn loop: prompt with the transcript, run the reply's repl block, repeat until the episode ends."""

    workdir.mkdir(parents=True, exist_ok=True)
    run = AgentRun(log_dir=str(workdir))
    repl = Repl(mode, url, workdir, clock, sub_setup, run)
    system = clock + "\n" + setup + "\n\n" + RLM_ROOT.format(mode=RLM_MODES[mode])
    transcript: list[str] = []
    turns: list[dict] = []
    for turn in range(max_turns):
        finished, status = repl.status()
        if finished or done.is_set():
            break
        transcript.append(f"[turn {turn}] status: {status}")
        prompt = system + "\n\n" + "\n\n".join(transcript) + "\n\nYour ```repl block for this turn:"
        try:
            reply = codex_call(prompt, [], workdir, f"root{turn:03d}", run, (url, "root"))
        except Exception as exc:
            run.errors.append(f"root turn {turn}: {type(exc).__name__}: {exc}"[:300])
            continue
        code = code_block(reply)
        output = repl.execute(code) if code is not None else "(no repl block found in your reply)"
        transcript.append(f"[turn {turn}] you ran:\n{code or reply[:500]}\noutput:\n{output}")
        turns.append({"turn": turn, "status": status, "code": code, "output": output})
    repl.host.leave()
    for thread in repl.threads:
        thread.join(timeout=200)
    (workdir / "root_turns.json").write_text(json.dumps(turns, indent=1) + "\n")
    (workdir / "inbox.json").write_text(json.dumps(repl.inbox, indent=1, default=str) + "\n")
    return run
