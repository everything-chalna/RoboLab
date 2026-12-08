# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent-side client for the live host. Standard library only, so a kernel can import it by path.

    import sys, os; sys.path.insert(0, os.environ["ASYNC_RLM_CLIENT_DIR"])
    from live_client import Host
    host = Host("detector")            # registers this agent
    v = host.view()                    # REPL variables: obs, history, images, cameras, swap_log, ...
    host.propose(source)               # stage a controller program; returns accepted/version/reason
    host.wait_ticks(15)                # let 15 control ticks (1 s) pass
    host.reserve("rewriter")           # register an agent you are about to spawn or wake
    host.leave()                       # always call before the agent stops
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import time
import urllib.request


def request(url: str, method: str, agent: str, **args):
    """One RPC call to the host; raises RuntimeError with the host's message on failure."""

    body = json.dumps({"method": method, "agent": agent, "args": args}).encode()
    http_request = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(http_request, timeout=700) as response:
        payload = json.loads(response.read())
    if not payload["ok"]:
        raise RuntimeError(payload["error"])
    return payload["result"]


@contextlib.contextmanager
def model_call(url: str, agent: str, model: str):
    """Report one model call to the host: its start tick and measured latency.

    Under the virtual clock the exit blocks until the tick the result lands.
    """

    request(url, "call_start", agent, model=model)
    start = time.monotonic()
    try:
        yield
    finally:
        request(url, "call_end", agent, latency_s=time.monotonic() - start)


class Host:
    def __init__(self, agent: str, url: str | None = None) -> None:
        self.agent = agent
        self.url = url or os.environ["ASYNC_RLM_URL"]
        self.last_tick = 0
        self.call("register")

    def call(self, method: str, **args):
        return request(self.url, method, self.agent, **args)

    def view(self, history: int | None = None) -> dict:
        result = self.call("view", history=history)
        self.last_tick = result["tick"]
        for name, image in result["images"].items():
            raw = base64.b64decode(image["pixels"])
            try:
                import numpy as np

                result["images"][name] = np.frombuffer(raw, dtype=np.uint8).reshape(image["height"], image["width"], 3)
            except ImportError:
                result["images"][name] = {"width": image["width"], "height": image["height"], "rgb": raw}
        return result

    def propose(self, source: str) -> dict:
        return self.call("propose", source=source, based_on_tick=self.last_tick)

    def wait_ticks(self, count: int) -> dict:
        return self.call("wait_ticks", count=count)

    def info(self) -> dict:
        return self.call("info")

    def status(self) -> dict:
        return self.call("status")

    def reserve(self, name: str) -> dict:
        return self.call("reserve", name=name)

    def leave(self) -> dict:
        return self.call("leave")
