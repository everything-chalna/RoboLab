# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned controller programs with smoke test, tick-boundary swap and rollback.

A program is Python source defining ``control(obs, state)``: it reads one
``Observation`` and a per-version scratch dict and returns a raw target
mapping for the safety checker. The registry owns the active program and its
state, so the host loop has one call, ``run``, and one place where a swap,
rollback or fallback changes what runs.
"""

from __future__ import annotations

import ast
import builtins
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Literal, Sequence

from policies.async_rlm.contract import GRIPPER_CLOSED_THRESHOLD, Observation
from policies.async_rlm.safety import Rejected, SafetyChecker

Controller = Callable[[Observation, dict], object]
SwapKind = Literal["swap", "rollback", "fallback"]

_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        "abs", "all", "any", "bool", "dict", "enumerate", "Exception", "float", "int", "isinstance",
        "len", "list", "max", "min", "range", "round", "sum", "tuple", "ValueError", "zip",
    )
}

ENTRY = "control"
ENTRY_ARGS = ("obs", "state")
_UNAVAILABLE = frozenset(dir(builtins)) - set(_BUILTINS)


def lint_controller(source: str) -> str | None:
    """Every way ``source`` breaks the program contract, one message per line found, or None.

    A static check before anything runs: no import statements, no dunder names or attributes,
    no builtin outside ``_BUILTINS`` and a top-level ``control(obs, state)``.
    """

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return f"line {exc.lineno}: syntax error: {exc.msg}"
    nodes = list(ast.walk(tree))
    bound = {n.id for n in nodes if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)}
    bound |= {n.arg for n in nodes if isinstance(n, ast.arg)}
    bound |= {n.name for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    problems: list[tuple[int, str]] = []
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            problems.append((node.lineno, "import statements are not allowed; math is preloaded, so delete the "
                             "import and call math.sqrt(...) directly"))
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            problems.append((node.lineno, f"attribute {node.attr} is not allowed"))
        elif isinstance(node, ast.Name) and node.id.startswith("__"):
            problems.append((node.lineno, f"name {node.id} is not allowed"))
        elif isinstance(node, ast.Name) and node.id in _UNAVAILABLE and node.id not in bound:
            problems.append((node.lineno, f"{node.id} does not exist here; the only builtins are "
                             f"{', '.join(sorted(_BUILTINS))} and the module math"))
    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == ENTRY]
    if not entries:
        problems.append((0, "the program must define control(obs, state) at top level"))
    else:
        args = entries[-1].args
        positional = [a.arg for a in args.posonlyargs + args.args]
        if len(positional) != len(ENTRY_ARGS) or args.vararg or args.kwonlyargs or args.kwarg:
            problems.append((entries[-1].lineno, f"control must take exactly two arguments (obs, state), "
                             f"not ({', '.join(positional)})"))
    if not problems:
        return None
    return "; ".join(f"line {line}: {text}" if line else text for line, text in sorted(problems))


HOLD_SOURCE = f'''
def control(obs, state):
    return {{
        "position": list(obs.ee_pos),
        "quaternion_wxyz": list(obs.ee_quat),
        "gripper": 1.0 if obs.gripper_pos >= {GRIPPER_CLOSED_THRESHOLD!r} else 0.0,
    }}
'''

FALLBACK_VERSION = 0


@dataclass(frozen=True)
class Program:
    version: int
    author: str
    source: str
    control: Controller
    based_on_tick: int


@dataclass(frozen=True)
class Fault:
    reason: str


@dataclass(frozen=True)
class SwapRecord:
    tick: int
    kind: SwapKind
    from_version: int | None
    to_version: int
    plan_age_ticks: int | None = None
    reason: str = ""


def compile_controller(source: str) -> Controller | Rejected:
    problem = lint_controller(source)
    if problem is not None:
        return Rejected(f"lint: {problem}")
    namespace: dict = {"__builtins__": _BUILTINS, "math": math}
    try:
        exec(compile(source, "<controller>", "exec"), namespace)
    except Exception as exc:
        return Rejected(f"compile failed: {type(exc).__name__}: {exc}")
    control = namespace.get("control")
    return control if callable(control) else Rejected("source must define control(obs, state)")


@dataclass
class _Active:
    program: Program
    state: dict = field(default_factory=dict)


class ProgramRegistry:
    """Invariants: ``log`` is append-only in tick order; ``_stack`` holds the
    swapped-in programs below the active one, newest last, so a rollback
    returns to the program that ran before the faulty one."""

    def __init__(
        self,
        checker: SafetyChecker,
        *,
        timer: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._checker = checker
        self._timer = timer
        fallback = compile_controller(HOLD_SOURCE)
        assert not isinstance(fallback, Rejected)
        self._fallback = Program(FALLBACK_VERSION, "host", HOLD_SOURCE, fallback, based_on_tick=0)
        self._next_version = FALLBACK_VERSION + 1
        self._active: _Active | None = None
        self._stack: list[Program] = []
        self._pending: Program | None = None
        self.log: list[SwapRecord] = []

    @property
    def current(self) -> Program | None:
        return self._active.program if self._active else None

    def propose(
        self, source: str, author: str, window: Sequence[Observation], based_on_tick: int
    ) -> Program | Rejected:
        """Compile and smoke-test a candidate off the control path; stage it if it passes.

        ``based_on_tick`` is the newest observation the author saw; plan age at
        swap is measured from it.
        """

        if not window:
            return Rejected("smoke test needs at least one recorded observation")
        control = compile_controller(source)
        if isinstance(control, Rejected):
            return control
        state: dict = {}
        for observation in window:
            raw = self._execute(control, state, observation)
            if isinstance(raw, Fault):
                return Rejected(f"smoke test fault at tick {observation.tick}: {raw.reason}")
            verdict = self._checker.validate(raw)
            if isinstance(verdict, Rejected):
                return Rejected(f"smoke test rejected target at tick {observation.tick}: {verdict.reason}")
        program = Program(self._next_version, author, source, control, based_on_tick)
        self._next_version += 1
        self._pending = program
        return program

    def commit_pending(self, tick: int) -> SwapRecord | None:
        """Install the staged candidate; called only at a tick boundary."""

        if self._pending is None:
            return None
        program, self._pending = self._pending, None
        if self._active is not None and self._active.program.version != FALLBACK_VERSION:
            self._stack.append(self._active.program)
        return self._install(tick, "swap", program, plan_age_ticks=tick - program.based_on_tick)

    def rollback(self, tick: int, reason: str) -> SwapRecord:
        previous = self._stack.pop() if self._stack else self._fallback
        kind: SwapKind = "rollback" if previous is not self._fallback else "fallback"
        return self._install(tick, kind, previous, reason=reason)

    def install_fallback(self, tick: int, reason: str) -> SwapRecord:
        if self._active is not None and self._active.program.version != FALLBACK_VERSION:
            self._stack.append(self._active.program)
        return self._install(tick, "fallback", self._fallback, reason=reason)

    def run(self, observation: Observation) -> object | Fault | None:
        """Run the active program once; ``None`` means no program is installed yet."""

        if self._active is None:
            return None
        return self._execute(self._active.program.control, self._active.state, observation)

    def _execute(self, control: Controller, state: dict, observation: Observation) -> object | Fault:
        start = self._timer()
        try:
            raw = control(observation, state)
        except Exception as exc:
            return Fault(f"{type(exc).__name__}: {exc}")
        elapsed = self._timer() - start
        budget = self._checker.limits.program_budget_s
        if elapsed > budget:
            return Fault(f"overran time budget: {elapsed:.4f} s > {budget} s")
        return raw

    def _install(
        self, tick: int, kind: SwapKind, program: Program, *, plan_age_ticks: int | None = None, reason: str = ""
    ) -> SwapRecord:
        record = SwapRecord(
            tick=tick,
            kind=kind,
            from_version=self.current.version if self.current else None,
            to_version=program.version,
            plan_age_ticks=plan_age_ticks,
            reason=reason,
        )
        self._active = _Active(program)
        self.log.append(record)
        return record
