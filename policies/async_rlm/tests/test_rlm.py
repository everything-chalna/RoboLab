# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import threading
import time

from policies.async_rlm import rlm
from policies.async_rlm.env import FakeEnv, FakeEnvConfig
from policies.async_rlm.live import LiveConfig, LiveHost
from policies.async_rlm.live_agents import AgentRun
from policies.async_rlm.live_prompts import FAKE_BRIEF
from policies.async_rlm.mock import grasp_program


def test_code_block_takes_the_first_fenced_block():
    assert rlm.code_block("x\n```repl\nprint(1)\n```\n```python\nno\n```") == "print(1)\n"
    assert rlm.code_block("no code") is None


def _repl(mode, monkeypatch, tmp_path, delay_s):
    program = grasp_program(FakeEnvConfig().object_xy)

    def fake_call(prompt, images, workdir, label, run, clock, timeout_s=180.0, model="gpt-6-astra"):
        assert model == "gpt-6-luna"
        time.sleep(delay_s)
        return "```python\n" + program + "```"

    monkeypatch.setattr(rlm, "codex_call", fake_call)
    host = LiveHost(FakeEnv(), FAKE_BRIEF, LiveConfig(hz=300.0, max_ticks=3000))
    url = host.serve()
    threading.Thread(target=host.run, daemon=True).start()
    return host, rlm.Repl(mode, url, tmp_path, "", "", AgentRun())


def test_sync_query_blocks_until_the_sub_lm_program_is_proposed(monkeypatch, tmp_path):
    host, repl = _repl("rlm_sync", monkeypatch, tmp_path, 0.2)
    start = time.monotonic()
    result = repl.namespace["llm_query"]("write it", propose=True)
    assert time.monotonic() - start >= 0.2
    assert result["proposal"]["accepted"] and repl.inbox == [result]
    host.close()


def test_async_query_returns_at_once_and_its_program_lands_later(monkeypatch, tmp_path):
    host, repl = _repl("rlm_async", monkeypatch, tmp_path, 0.3)
    call_id = repl.namespace["llm_query"]("write it", propose=True)
    assert call_id == "sub1" and repl.inbox == []
    repl.threads[0].join(timeout=5)
    assert repl.inbox[0]["proposal"]["accepted"]
    assert [p.author for p in host.stats.proposals] == ["sub1"]
    host.close()


def test_root_namespace_cannot_propose(monkeypatch, tmp_path):
    host, repl = _repl("rlm_sync", monkeypatch, tmp_path, 0.0)
    assert not hasattr(repl.namespace["host"], "propose")
    host.close()


def test_a_query_with_some_cameras_attaches_only_those(monkeypatch, tmp_path):
    host, repl = _repl("rlm_sync", monkeypatch, tmp_path, 0.0)
    repl.namespace["llm_query"]("look", images=("wrist_cam",), propose=True)
    assert sorted(p.name for p in tmp_path.glob("sub1_*.png")) == ["sub1_wrist_cam.png"]
    host.close()


def test_a_lint_rejection_is_retried_once_with_the_error_and_the_source(monkeypatch, tmp_path):
    good = grasp_program(FakeEnvConfig().object_xy)
    prompts = []

    def fake_call(prompt, images, workdir, label, run, clock, timeout_s=180.0, model="gpt-6-astra"):
        prompts.append((label, prompt))
        source = good if label.endswith("_retry") else "import math\n" + good
        return "```python\n" + source + "```"

    monkeypatch.setattr(rlm, "codex_call", fake_call)
    host = LiveHost(FakeEnv(), FAKE_BRIEF, LiveConfig(hz=300.0, max_ticks=3000))
    url = host.serve()
    threading.Thread(target=host.run, daemon=True).start()
    run = AgentRun()
    repl = rlm.Repl("rlm_sync", url, tmp_path, "", "", run)
    result = repl.namespace["llm_query"]("write it", propose=True)
    host.close()
    assert [label for label, _ in prompts] == ["sub1", "sub1_retry"]
    assert prompts[0][1].index("Program rules") < prompts[0][1].index("Request:\nwrite it")
    assert "line 1: import statements are not allowed" in prompts[1][1] and "import math\n" in prompts[1][1]
    assert [(a["label"], a["retry"], a["accepted"]) for a in result["attempts"]] == [
        ("sub1", False, False), ("sub1_retry", True, True),
    ]
    assert result["proposal"]["accepted"] and run.program_attempts == result["attempts"]
    assert [p.reason.startswith("lint:") for p in host.stats.proposals] == [True, False]


def test_a_rejection_that_is_not_lint_or_compile_is_not_retried():
    calls = []
    attempts = rlm.propose_with_retry(
        "sub1", "p", "```python\nx\n```", lambda text, label: calls.append(label) or "",
        lambda source: {"accepted": False, "version": None, "reason": "episode is over"}, AgentRun(),
    )
    assert calls == [] and [a["retry"] for a in attempts] == [False]
