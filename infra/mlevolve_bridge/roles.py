"""Explicit LLM role tracking for the MLEvolve bridge (no stack-frame inference).

Upstream `generate()` carries no role or model hint, so we wrap the upstream agent entry points
(draft/improve/debug/... agents, planner, coders) with a wrapper that pushes a role on a
contextvar before calling into `llm`. The backend reads the contextvar (innermost role routes,
the outermost agent role selects the mock script). Roles are an explicit allow-list: an unknown
or missing role raises UnknownRole in strict mode (tests) and degrades to a default route with a
logged warning otherwise.
"""
from __future__ import annotations

import contextvars
import functools
import importlib
import logging
import sys
from typing import Callable, Iterable

logger = logging.getLogger("ntl.mlevolve.roles")

KNOWN_ROLES = frozenset({
    "task_clean", "metric_direction", "draft", "improve", "debug", "evolution", "fusion",
    "aggregation", "code_review", "result_parse", "data_leakage", "planner", "coder",
})

# (module, function, role) upstream entry points wrapped at runner start (pinned upstream commit).
UPSTREAM_ROLE_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("agents.draft_agent", "run", "draft"),
    ("agents.improve_agent", "run", "improve"),
    ("agents.debug_agent", "run", "debug"),
    ("agents.evolution_agent", "run", "evolution"),
    ("agents.fusion_agent", "run", "fusion"),
    ("agents.aggregation_agent", "run", "aggregation"),
    ("agents.code_review_agent", "run", "code_review"),
    ("agents.result_parse_agent", "run", "result_parse"),
    ("agents.result_parse_agent", "determine_metric_direction", "metric_direction"),
    ("agents.data_leakage_agent", "run", "data_leakage"),
    ("utils.data_preview", "clean_task_desc", "task_clean"),
    ("agents.planner", "run_planner", "planner"),
    ("agents.planner", "generate_initial_plan", "planner"),
    ("agents.planner", "refine_plan_to_json", "planner"),
    ("agents.coder", "plan_and_code_query", "coder"),
    ("agents.coder", "stepwise_plan_and_code_query", "coder"),
    ("agents.coder", "diff_generate_and_apply", "coder"),
)

_stack: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar("ntl_role_stack", default=())


class UnknownRole(RuntimeError):
    pass


def current_stack() -> tuple[str, ...]:
    return _stack.get()


def current_role() -> str | None:
    s = _stack.get()
    return s[-1] if s else None


# generic helper roles inherit the route of the agent that called them (debug coder -> debug route)
INHERIT_ROUTE_ROLES = frozenset({"coder", "planner"})


def routing_role() -> str | None:
    s = _stack.get()
    if not s:
        return None
    if s[-1] in INHERIT_ROUTE_ROLES and len(s) > 1:
        return s[0]
    return s[-1]


def outer_role() -> str | None:
    s = _stack.get()
    return s[0] if s else None


class role_scope:
    """Context manager pushing a role (used by wrappers and by tests)."""

    def __init__(self, role: str):
        if role not in KNOWN_ROLES:
            raise UnknownRole(f"unknown role {role!r}")
        self.role = role
        self._tok = None

    def __enter__(self):
        self._tok = _stack.set(_stack.get() + (self.role,))
        return self

    def __exit__(self, *exc):
        _stack.reset(self._tok)
        return False


def wrap_role(fn: Callable, role: str) -> Callable:
    if role not in KNOWN_ROLES:
        raise UnknownRole(f"unknown role {role!r}")

    @functools.wraps(fn)
    def wrapper(*a, **kw):
        with role_scope(role):
            return fn(*a, **kw)

    wrapper.__ntl_role__ = role  # type: ignore[attr-defined]
    wrapper.__ntl_wrapped__ = fn  # type: ignore[attr-defined]
    return wrapper


def replace_everywhere(orig: Callable, new: Callable, prefixes: Iterable[str]) -> int:
    """Replace every module-global reference to `orig` (from-imports included) in modules whose
    name starts with one of `prefixes`. Returns the number of replaced bindings."""
    n = 0
    pre = tuple(prefixes)
    for name, mod in list(sys.modules.items()):
        if mod is None or not name.startswith(pre):
            continue
        d = getattr(mod, "__dict__", {})
        for attr, val in list(d.items()):
            if val is orig:
                setattr(mod, attr, new)
                n += 1
    return n


def install_role_wrappers(prefixes: Iterable[str] = ("agents", "engine", "utils", "llm"),
                          targets=UPSTREAM_ROLE_TARGETS) -> dict[str, int]:
    """Wrap all upstream entry points. Fails loudly if a pinned target disappeared."""
    report: dict[str, int] = {}
    for mod_name, fn_name, role in targets:
        mod = importlib.import_module(mod_name)
        orig = getattr(mod, fn_name, None)
        if orig is None:
            raise UnknownRole(f"upstream target missing: {mod_name}.{fn_name}")
        if getattr(orig, "__ntl_role__", None) == role:
            continue  # already wrapped (idempotent)
        w = wrap_role(orig, role)
        count = replace_everywhere(orig, w, prefixes)
        if count == 0:
            setattr(mod, fn_name, w)
            count = 1
        report[f"{mod_name}.{fn_name}"] = count
    return report
