"""LLM adapter for the MLEvolve bridge: backends, role routing, budget, call log.

Upstream calls `llm.openai.query/generate`; the runner replaces those two attributes with the
wrappers of `LLMBridge`. Routing is by role (see roles.py), never by model string or stack frames.
Role -> route comes from infra/mlevolve.yaml, route -> agent/alias from infra/routing.yaml and
infra/workers.yaml through infra/worker_api.py (read only). Model ids are never hardcoded.

Backends (same interface `complete(req) -> BackendResult`):
  MockBackend       deterministic, no LLM, honours func_spec / json_schema shapes (tests)
  ClaudeCliBackend  Claude CLI in print mode, no tools; DISABLED unless backends.claude_cli.enabled
  CodexBackend      refuses (Codex routes are disabled)
"""
from __future__ import annotations

import hashlib
import dataclasses
import importlib.util
import itertools
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import jsonschema

from . import roles as roles_mod
from .evaluator_hook import summarize_code

logger = logging.getLogger("ntl.mlevolve.llm")

INFRA = Path(__file__).resolve().parents[1]
MODEL_PREFIX = "ntlworker:"
FORBIDDEN_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK",
                 "CLAUDE_CODE_USE_VERTEX")
BUDGET_FLAG = "--max-budget-usd"
FORBIDDEN_FLAGS = ("--bare", "--resume", "--continue", "-c", "-r", "--fallback-model")
REQUIRED_FLAGS = ("--print", "--restricted", "--tools", "--strict-mcp-config", "--disable-slash-commands",
                  "--no-session-persistence", "--session-id", "--max-turns", BUDGET_FLAG)
_VALUE_FLAGS = ("--output-format", "--model", "--tools", "--session-id", "--max-turns", BUDGET_FLAG,
                "--system-prompt", "--json-schema")
OK_TERMINAL_REASONS = ("completed",)
DEFAULT_ALLOWED_ALIASES = ("haiku", "sonnet")
DEFAULT_MAX_COST_USD_PER_RUN = 1.0
DEFAULT_MAX_BUDGET_USD_PER_CALL = 0.05
DEFAULT_MAX_TURNS = 1


class RouteDisabled(RuntimeError):
    pass


class BackendDisabled(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


class LimitRefused(BudgetExceeded):
    """A configured limit refused the call (never retried; the runner stops cleanly)."""


class AliasNotAllowed(LimitRefused):
    pass


class CostLimitReached(LimitRefused):
    pass


class UnknownRoute(KeyError):
    pass


class BackendError(RuntimeError):
    pass


class NonRetryableBackendError(BackendError):
    """Deterministic failure (bad input/arguments, no JSON envelope, non-transient envelope error):
    retrying would only burn spawns and call budget."""


class ModelNotAllowed(RuntimeError):
    pass


def is_provider_unavailable(error):
    message = str(error).lower()
    return any(signal in message for signal in (
        "usage limit", "rate limit", "quota", "429", "is busy", "out of extra usage",
    ))


@dataclass
class LLMRequest:
    kind: str                       # "query" | "generate"
    role: str                       # innermost role (what is being asked)
    role_stack: tuple
    route: str
    alias: str | None
    route_role: str | None = None   # role whose route was used (agent role for coder/planner helpers)
    system: str | None = None
    user: str | None = None
    prompt: Any = None              # generate(): str or {system,user,assistant}
    func_name: str | None = None
    schema: dict | None = None      # func_spec.json_schema or generate(json_schema=...)
    temperature: float | None = None
    max_tokens: int | None = None

    def flat_prompt(self) -> tuple[str | None, str]:
        """(system, user) text. A chat-dict assistant prefill is appended to the user text."""
        if self.kind == "query":
            return self.system, self.user or ""
        p = self.prompt
        if isinstance(p, str):
            return None, p
        if isinstance(p, dict):
            user = p.get("user", "") or ""
            if p.get("assistant"):
                user += "\n\nBegin your answer exactly with the following text:\n" + p["assistant"]
            return p.get("system"), user
        return None, str(p)


@dataclass
class BackendResult:
    output: Any                     # dict (function call), str (text)
    model: str | None = None
    usage: dict | None = None
    duration_s: float = 0.0
    cost_usd: float | None = None
    extra: dict = field(default_factory=dict)   # backend specific per-call fields, merged into calls.jsonl


class Backend:
    name = "base"

    def complete(self, req: LLMRequest) -> BackendResult:  # pragma: no cover - interface
        raise NotImplementedError


# ---------------------------------------------------------------- schema helpers
def fill_schema(schema: dict) -> Any:
    """Smallest value satisfying a JSON schema (used by the mock for unknown function specs)."""
    t = schema.get("type")
    if "enum" in schema:
        return schema["enum"][0]
    if t == "object":
        props = schema.get("properties", {})
        return {k: fill_schema(props[k]) for k in schema.get("required", list(props)) if k in props}
    if t == "array":
        n = max(1, int(schema.get("minItems", 1)))
        return [fill_schema(schema.get("items", {"type": "string"})) for _ in range(n)]
    if t == "boolean":
        return False
    if t in ("number", "integer"):
        return 0
    if isinstance(t, list):
        return None
    return "x"


def validate_schema(obj: Any, schema: dict) -> None:
    jsonschema.Draft7Validator(schema).validate(obj)


# ---------------------------------------------------------------- mock backend
class MockBackend(Backend):
    """Deterministic backend keyed by (outer role, call index per outer role).

    `scripts(scenario, stage, n)` returns (plan_text, code) for a code-producing role. Function
    calls are answered from their spec name; unknown specs are filled from their schema.
    `fabricate_metric` makes submit_review report a bogus metric to prove the evaluator override.
    """
    name = "mock"

    def __init__(self, scenario: str = "default", scripts: Callable | None = None,
                 fabricate_metric: float | None = 0.999):
        self.scenario = scenario
        self.scripts = scripts
        self.fabricate_metric = fabricate_metric
        self._counts: dict[str, int] = {}
        self._lock = threading.Lock()
        self.log: list[tuple[str, str, int]] = []

    def _next(self, stage: str) -> int:
        with self._lock:
            n = self._counts.get(stage, 0) + 1
            self._counts[stage] = n
            return n

    def complete(self, req: LLMRequest) -> BackendResult:
        t0 = time.time()
        stage = req.role_stack[0] if req.role_stack else req.role
        if req.func_name == "submit_code_review":
            out: Any = {"needs_revision": False, "reasoning": "mock: code accepted"}
        elif req.func_name == "submit_review":
            props = (req.schema or {}).get("properties", {})
            out = {"is_bug": False, "summary": "mock review of the execution log",
                   "metric": self.fabricate_metric, "lower_is_better": False}
            if "code_summary" in props:
                out["code_summary"] = summarize_code(req.system or "")
        elif req.func_name == "check_data_leakage":
            out = {"has_leakage": False, "leakage_reason": "mock", "confidence": "low"}
        elif req.func_name == "determine_metric_direction":
            out = {"lower_is_better": False, "reasoning": "mock: higher is better"}
        elif req.func_name is not None or (req.kind == "generate" and req.schema is not None):
            out = fill_schema(req.schema or {})
            if req.kind == "generate":
                out = json.dumps(out)
        elif req.kind == "generate":
            if self.scripts is None:
                raise BackendError("MockBackend has no scripts for code generation")
            n = self._next(stage)
            plan, code = self.scripts(self.scenario, stage, n)
            out = f"{plan}\n\n```python\n{code}\n```"
        else:
            out = "mock text"
        self.log.append((stage, req.role, len(self.log) + 1))
        return BackendResult(output=out, model="mock", usage=None, duration_s=time.time() - t0)


# ---------------------------------------------------------------- claude cli backend
class ClaudeCliBackend(Backend):
    """Claude CLI in print mode, no tools, JSON envelope. Disabled by default (see mlevolve.yaml).

    Subscription login only: refuses to run when an API key / bedrock / vertex switch is present and
    strips those variables from the child env. Hard limits (all from backends.claude_cli): max_calls,
    max_cost_usd_per_run (cumulative api-equivalent cost), max_budget_usd_per_call, max_turns, timeout_s,
    allowed_aliases, alias_override. Refusals raise LimitRefused (a BudgetExceeded: never retried, the
    runner stops cleanly). Envelope fields verified against Claude Code 2.1.322
    (tests/infra/fixtures/claude_cli_envelope_2.1.322.json).
    """
    name = "claude-cli"

    def __init__(self, cfg: dict, budget: "Budget", env: dict | None = None):
        self.cfg = cfg
        self.budget = budget
        self.env = dict(os.environ if env is None else env)
        self.cost_total = 0.0
        self._cost_lock = threading.Lock()

    def binary(self) -> str:
        return self.env.get("MLEVOLVE_CLAUDE_BIN") or self.cfg.get("binary", "claude")

    def check_enabled(self) -> None:
        if not self.cfg.get("enabled", False):
            raise BackendDisabled("backends.claude_cli.enabled is false (enable this backend in the profile)")
        bad = [k for k in FORBIDDEN_ENV if self.env.get(k)]
        if bad:
            raise BackendDisabled(f"refusing to run with paid-API/cloud switches set: {', '.join(bad)}")

    def child_env(self) -> dict:
        return {k: v for k, v in self.env.items() if k not in FORBIDDEN_ENV}

    def effective_alias(self, req: LLMRequest) -> str:
        alias = self.cfg.get("alias_override") or req.alias
        if not alias:
            raise BackendError("no model alias resolved for the route")
        allowed = self.cfg.get("allowed_aliases", DEFAULT_ALLOWED_ALIASES)
        if alias not in allowed:
            raise AliasNotAllowed(f"alias {alias!r} (route {req.route}) is not in allowed_aliases {list(allowed)}")
        return alias

    def check_cost_limit(self) -> None:
        cap = float(self.cfg.get("max_cost_usd_per_run", DEFAULT_MAX_COST_USD_PER_RUN))
        with self._cost_lock:
            if self.cost_total >= cap:
                raise CostLimitReached(f"api-equivalent cost cap reached ({self.cost_total:.6f}/{cap} USD)")

    @staticmethod
    def cli_messages(req: LLMRequest) -> tuple[str | None, str]:
        """(system, stdin user text), never an empty stdin: the real CLI exits 1 on empty input. Upstream
        code_review sends a system message only; then the system content becomes the user message and
        --system-prompt is omitted."""
        system, user = req.flat_prompt()
        if not (user or "").strip():
            if not (system or "").strip():
                raise NonRetryableBackendError("empty request: no system and no user content")
            return None, system
        return system, user

    @staticmethod
    def transient_envelope(env: dict) -> bool:
        """Only API-level transient errors are worth a retry."""
        return env.get("api_error_status") is not None or "overloaded" in str(env.get("result", "")).lower()

    def build_argv(self, req: LLMRequest, session_id: str | None = None) -> list[str]:
        system, _ = self.cli_messages(req)
        argv = [self.binary(), "--print", "--output-format", "json", "--model", req.alias or "",
                "--restricted", "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
                "--no-session-persistence", "--session-id", session_id or str(uuid.uuid4()),
                "--max-turns", str(int(self.cfg.get("max_turns", DEFAULT_MAX_TURNS))),
                BUDGET_FLAG, str(self.cfg.get("max_budget_usd_per_call", DEFAULT_MAX_BUDGET_USD_PER_CALL))]
        if system:
            argv += ["--system-prompt", system]
        if req.schema is not None:
            argv += ["--json-schema", json.dumps(req.schema)]
        self.check_argv(argv)
        return argv

    @staticmethod
    def check_argv(argv: list[str]) -> None:
        """Raise if a forbidden flag is present or a required one is missing (flag tokens only)."""
        flags, skip = [], False
        for tok in argv[1:]:
            if skip:
                skip = False
                continue
            flags.append(tok)
            skip = tok in _VALUE_FLAGS
        for tok in flags:
            if tok.split("=", 1)[0] in FORBIDDEN_FLAGS:
                raise BackendError(f"forbidden claude cli flag {tok!r}")
        missing = [f for f in REQUIRED_FLAGS if f not in flags]
        if missing:
            raise BackendError(f"required claude cli flags missing: {missing}")

    @staticmethod
    def aggregate_usage(env: dict) -> tuple[dict, dict | None, list, dict]:
        """(aggregate usage, last-iteration usage, model keys, per-model info) from the envelope."""
        agg = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
               "cache_creation_input_tokens": 0, "thinking_tokens": 0}
        keys = {"input_tokens": "inputTokens", "output_tokens": "outputTokens",
                "cache_read_input_tokens": "cacheReadInputTokens",
                "cache_creation_input_tokens": "cacheCreationInputTokens", "thinking_tokens": "thinkingTokens"}
        mu = env.get("modelUsage")
        models = {k: v for k, v in mu.items() if isinstance(v, dict)} if isinstance(mu, dict) else {}
        for v in models.values():
            for k, src in keys.items():
                agg[k] += int(v.get(src) or 0)
        raw = env.get("usage") if isinstance(env.get("usage"), dict) else None
        if not models and raw:
            for k in agg:
                agg[k] = int(raw.get(k) or 0)
        last = None
        if raw:
            its = raw.get("iterations")
            last = dict(its[-1]) if isinstance(its, list) and its and isinstance(its[-1], dict) else \
                {k: v for k, v in raw.items() if not isinstance(v, (dict, list))}
        return agg, last, list(models), models

    def complete(self, req: LLMRequest) -> BackendResult:
        self.check_enabled()
        alias = self.effective_alias(req)
        self.check_cost_limit()
        self.cli_messages(req)                       # empty request: fail before charging or spawning
        self.budget.charge()  # hard budget, raised before any process starts
        session_id = str(uuid.uuid4())
        argv = self.build_argv(dataclasses.replace(req, alias=alias), session_id)
        _, user = self.cli_messages(req)
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="ntl-cli-") as scratch:  # empty cwd: no project files
            proc = subprocess.run(argv, input=user, capture_output=True, text=True, cwd=scratch,
                                  timeout=self.cfg.get("timeout_s", 600), env=self.child_env())
        dur = time.time() - t0
        try:
            env = json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            env = None
            if proc.returncode == 0:
                raise NonRetryableBackendError(f"claude cli stdout is not JSON: {e}")
        if not isinstance(env, dict):
            if proc.returncode != 0:                 # no envelope: argument/input error before any API call
                raise NonRetryableBackendError(f"claude cli exit {proc.returncode} without envelope: "
                                               f"{proc.stderr[-500:]}")
            raise NonRetryableBackendError("claude cli stdout is not a JSON object")
        cost = env.get("total_cost_usd")
        if isinstance(cost, (int, float)):              # count the cost even when the call is then rejected
            with self._cost_lock:
                self.cost_total += float(cost)
        problems = []
        if proc.returncode != 0:
            problems.append(f"exit={proc.returncode}")
        if env.get("is_error"):
            problems.append("is_error=true")
        if env.get("subtype") != "success":
            problems.append(f"subtype={env.get('subtype')!r}")
        if env.get("api_error_status") is not None:
            problems.append(f"api_error_status={env.get('api_error_status')!r}")
        if env.get("terminal_reason") not in OK_TERMINAL_REASONS:
            problems.append(f"terminal_reason={env.get('terminal_reason')!r}")
        if env.get("session_id") != session_id:
            problems.append(f"session_id mismatch (asked {session_id}, got {env.get('session_id')!r})")
        if problems:
            exc = BackendError if self.transient_envelope(env) else NonRetryableBackendError
            raise exc("claude cli envelope rejected: " + ", ".join(problems)
                      + f"; result={str(env.get('result'))[:200]}")
        agg, last, model_keys, models = self.aggregate_usage(env)
        model = None
        if models:
            model = max(models, key=lambda k: int(models[k].get("outputTokens") or 0))
        model = model or env.get("model") or alias
        info = models.get(model, {}) if models else {}
        if req.schema is not None:
            obj = env.get("structured_output")
            if obj is None:
                res = env.get("result")
                obj = json.loads(res) if isinstance(res, str) else res
            out: Any = obj if req.func_name else json.dumps(obj)
        else:
            out = env.get("result", "")
        extra = {"alias_used": alias, "api_equivalent_cost_usd": cost, "model_all": model_keys,
                 "canonical_model": info.get("canonicalModel"), "provider": info.get("provider"),
                 "num_turns": env.get("num_turns"), "session_id": env.get("session_id"),
                 "stop_reason": env.get("stop_reason"), "terminal_reason": env.get("terminal_reason"),
                 "subtype": env.get("subtype"), "usage_aggregate": agg, "usage_last_iteration": last,
                 "usage_raw": env.get("usage")}
        return BackendResult(output=out, model=model, usage=agg,
                             duration_s=(env.get("duration_ms") or dur * 1000) / 1000.0,
                             cost_usd=cost, extra=extra)


class CodexBackend(Backend):
    """MLEvolve LLM calls answered by `codex exec` (ChatGPT subscription), only inside the read-isolated bwrap box
    (infra/codex_bwrap.py). Model and effort come from the routing tiers (codex.model_by_difficulty, keyed by the
    route's `difficulty`), never from the interactive ~/.codex default. Each call: empty scratch workspace, read-only
    Codex sandbox, no network for commands, staged home with only the Codex login (scrubbed after the call).
    Refuses unless routing codex.enabled and codex.bwrap.enabled are true. Charges the shared hard call budget."""
    name = "codex"

    def __init__(self, routing: dict | None = None, budget: "Budget | None" = None, timeout_s: float = 900):
        self.routing = routing or {}
        self.budget = budget
        self.timeout_s = timeout_s

    def _cfg(self) -> dict:
        from .. import codex_runtime as cw
        cfg = cw.cfg_from_routing(self.routing) if self.routing else cw.load_cfg()  # the routing this bridge was given
        return cw, cfg

    def complete(self, req: LLMRequest) -> BackendResult:
        cw, cfg = self._cfg()
        if not cfg["enabled"] or (cfg.get("bwrap") or {}).get("enabled") is not True:
            raise RouteDisabled(f"route {req.route}: codex backend needs routing codex.enabled and codex.bwrap.enabled")
        from .. import codex_bwrap
        entry = (self.routing.get("routes") or {}).get(req.route) or {}
        model, effort = cw.resolve_model({"difficulty": entry.get("difficulty", "intermediate"),
                                          "model": entry.get("model")}, cfg)
        system, user = req.flat_prompt()
        if not ((system or "") + (user or "")).strip():
            raise NonRetryableBackendError("empty request: no system and no user content")
        if self.budget is not None:
            self.budget.charge()
        prompt = ("You are answering a single LLM request for an automated ML search engine. Do NOT run any commands "
                  "or read files: answer directly from the text below.\n\n")
        if system:
            prompt += f"## System instructions\n{system}\n\n"
        prompt += f"## Request\n{user}\n"
        if req.schema is None and ("```python" in prompt or "SEARCH" in prompt or "code" in (req.role or "")):
            prompt += ("\n## Output format\nFollow the output format the request asks for exactly. When it asks for code (not diff "
                       "blocks), give a short plan and then the COMPLETE program in one fenced ```python block.\n")
        if req.schema is not None:
            prompt += ("\n## Output format\nReturn ONLY one JSON object (no prose, no code fences) that validates "
                       f"against this JSON schema:\n{json.dumps(req.schema)}\n")
        run_root = Path(cfg["run_root"]) / "mlevolve"
        run_root.mkdir(parents=True, exist_ok=True)
        run_dir = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%dT%H%M%S-"), dir=run_root))
        ws, io_dir = run_dir / "ws", run_dir / "io"
        ws.mkdir(); io_dir.mkdir()
        last = io_dir / "last_message.txt"
        argv = [cw.codex_bin(cfg), "exec", "--json", "--ephemeral", "--skip-git-repo-check", "-C", str(ws),
                "-s", "read-only", "-o", str(last), "-m", model]
        if effort:
            argv += ["-c", f'model_reasoning_effort="{effort}"']
        for extra in cfg.get("extra_config") or []:
            argv += ["-c", str(extra)]
        argv.append("-")
        cw.check_argv(argv)
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="codex-home-", dir=run_dir) as home:
            codex_bwrap.stage_home(home, model, effort)
            boxed = codex_bwrap.wrap(argv, str(ws), home, str(io_dir))
            r = cw.run_codex(boxed, prompt, cw.child_env(), self.timeout_s)
        dur = time.time() - t0
        ev = cw.parse_events(r["stdout"])
        (run_dir / "events.jsonl").write_text(cw.redact(r["stdout"]))
        if r["timed_out"]:
            raise BackendError(f"codex timed out after {self.timeout_s}s")
        text = last.read_text() if last.exists() else ""
        if r["rc"] != 0 or not text.strip():
            msg = "; ".join(ev["errors"][-2:]) or r["stderr"][-300:]
            raise BackendError(f"codex exec rc={r['rc']} empty={not text.strip()}: {msg}")
        if req.schema is not None:
            t = text.strip()
            if t.startswith("```"):
                t = t.strip("`").split("\n", 1)[-1]
            i, j = t.find("{"), t.rfind("}")
            try:
                obj = json.loads(t[i:j + 1])
                validate_schema(obj, req.schema)
            except Exception as e:  # malformed JSON: retryable
                raise BackendError(f"codex answer is not a valid JSON object for the schema: {e}") from None
            out: Any = obj if req.func_name else json.dumps(obj)
        else:
            out = text
        return BackendResult(output=out, model=ev.get("model") or model, usage=ev.get("usage"), duration_s=dur,
                             cost_usd=None, extra={"codex_model": model, "codex_effort": effort, "codex_run_dir": str(run_dir)})


# ---------------------------------------------------------------- budget and log
class Budget:
    """Hard per-run call budget (and optional wall clock), shared by all backends."""

    def __init__(self, max_calls: int, max_wall_s: float | None = None, used: int = 0):
        self.max_calls, self.max_wall_s, self.used = int(max_calls), max_wall_s, int(used)
        self._t0 = time.time()
        self._lock = threading.Lock()

    def charge(self, n: int = 1) -> None:
        with self._lock:
            if self.used + n > self.max_calls:
                raise BudgetExceeded(f"call budget exhausted ({self.used}/{self.max_calls})")
            if self.max_wall_s is not None and time.time() - self._t0 > self.max_wall_s:
                raise BudgetExceeded("LLM wall budget exhausted")
            self.used += n


class CallLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._ids = itertools.count(1)

    def next_id(self) -> int:
        return next(self._ids)

    def write(self, rec: dict) -> None:
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")


def summarize_calls(path: str | Path) -> dict:
    """Run summary from calls.jsonl: calls, refused, tokens, api-equivalent cost (survives resume)."""
    s = {"calls_total": 0, "calls_ok": 0, "calls_error": 0, "calls_refused": 0, "calls_claude_cli": 0,
         "input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
         "cache_creation_input_tokens": 0, "thinking_tokens": 0, "api_equivalent_cost_usd": 0.0,
         "by_model": {}}
    p = Path(path)
    if not p.exists():
        return s
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        s["calls_total"] += 1
        st = r.get("status")
        s[{"ok": "calls_ok", "refused": "calls_refused"}.get(st, "calls_error")] += 1
        if r.get("backend") in ("claude-cli", "claude") and st == "ok":
            s["calls_claude_cli"] += 1
        if r.get("backend") == "deterministic":
            continue
        u = r.get("usage_aggregate") or r.get("usage") or {}
        if not isinstance(u, dict):
            u = {}
        model = r.get("model") or r.get("alias") or r.get("route")
        bucket = s["by_model"].setdefault(model or "unknown", {
            "calls": 0, "usage_reported": 0, "input_tokens": 0, "output_tokens": 0,
        })
        bucket["calls"] += 1
        bucket["usage_reported"] += int(any(u.get(k) is not None for k in ("input_tokens", "output_tokens")))
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens",
                  "thinking_tokens"):
            n = int(u.get(k) or 0)
            s[k] += n
            if k in bucket:
                bucket[k] += n
        s["api_equivalent_cost_usd"] += float(r.get("api_equivalent_cost_usd") or 0.0)
    s["api_equivalent_cost_usd"] = round(s["api_equivalent_cost_usd"], 8)
    return s


def _load_worker_api():
    spec = importlib.util.spec_from_file_location("ntl_worker_api", INFRA / "worker_api.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ntl_worker_api"] = mod      # dataclasses needs the module registered
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- bridge
class LLMBridge:
    """Implements the two upstream entry points on top of a Backend, with role routing."""

    def __init__(self, cfg: dict, run_dir: str | Path, backend: Backend, *, strict_roles: bool = False,
                 review_override: Callable[[dict, str | None], dict] | None = None,
                 text_answers: dict[str, Callable[[LLMRequest], Any]] | None = None,
                 budget: Budget | None = None, routing: dict | None = None,
                 workers_path: str | None = None, review_mode: str = "llm",
                 deterministic_review: Callable[[str, bool], dict] | None = None):
        self.cfg = cfg
        self.backend = backend
        self.strict_roles = strict_roles
        self.review_override = review_override
        self.review_mode = review_mode
        self.deterministic_review = deterministic_review
        self.budget = budget
        self.wapi = _load_worker_api()
        self.routing = routing or self.wapi.load_routing()
        self.workers_path = workers_path or self.wapi.WORKERS_PATH
        self.role_routes: dict[str, str] = dict(cfg["roles"]["routes"])
        self.default_route: str = cfg["roles"]["default_route"]
        self.no_llm_roles = set(cfg["roles"].get("answer_without_llm", []))
        self.retries = int(cfg["limits"]["max_retries"])
        self.log = CallLog(Path(run_dir) / "calls.jsonl")
        self.codex = CodexBackend(self.routing, budget)
        self.unknown_role_calls = 0
        self.delegation = cfg.get("delegation")
        if self.delegation:
            from ..executor_catalog import ExecutorCatalog
            self.catalog = ExecutorCatalog(self.delegation["models"], budget,
                                           self.delegation.get("slot_root"), cfg["backends"]["claude_cli"])

    def catalog_call(self, model, role, prompt, schema, temperature=None, max_tokens=None):
        t0 = time.time()
        req = LLMRequest(kind="generate", role=role, role_stack=roles_mod.current_stack(),
                         route=model, alias=self.delegation["models"][model]["model"], route_role=role,
                         prompt=prompt, schema=schema, temperature=temperature, max_tokens=max_tokens)
        backend = self.delegation["models"][model]["backend"]
        sha = hashlib.sha256(json.dumps(prompt, sort_keys=True).encode()).hexdigest()
        try:
            result = self.catalog.complete(model, req)
            if schema is not None:
                validate_schema(result.output if isinstance(result.output, dict)
                                else json.loads(result.output), schema)
        except Exception as exc:
            self._record(req, backend, None, "error", 1, t0, sha, str(exc))
            raise
        self._record(req, backend, result, "ok", 1, t0, sha)
        return result.output

    # -- routing
    def resolve(self, role: str | None) -> tuple[str, str, dict]:
        if role is None or role not in roles_mod.KNOWN_ROLES or role not in self.role_routes:
            if self.strict_roles:
                raise roles_mod.UnknownRole(f"LLM call without a known role (got {role!r})")
            self.unknown_role_calls += 1
            logger.warning("LLM call with unknown role %r, using default route %s", role, self.default_route)
            role = role if role in roles_mod.KNOWN_ROLES else "coder"
            route_name = self.default_route
        else:
            route_name = self.role_routes[role]
        try:
            r = self.wapi.resolve_route(route_name, self.routing)
        except KeyError as e:
            raise UnknownRoute(route_name) from e
        except ValueError as e:
            # worker_api refuses codex routes while codex.enabled is not true: fail closed, keep the
            # route so the call is logged with backend "codex" and CodexBackend raises RouteDisabled.
            entry = self.routing.get("routes", {}).get(route_name)
            if not (isinstance(entry, dict) and entry.get("backend") == "codex" and "codex backend disabled" in str(e)):
                raise
            r = {"route": route_name, **entry}
        alias = None
        if r["backend"] == "claude-subagent":
            alias = self.wapi._worker_model_alias(r["agent"], self.workers_path)
        return role, alias, r

    def _request(self, **kw) -> LLMRequest:
        role, alias, r = self.resolve(roles_mod.routing_role())
        return LLMRequest(role=roles_mod.current_role() or role, role_stack=roles_mod.current_stack(),
                          route=r["route"], alias=alias, route_role=role, **kw), r

    def _complete(self, req: LLMRequest, route: dict) -> tuple[BackendResult, int]:
        if self.delegation and self.cfg["backend"] != "mock":
            name = self.delegation.get("reviewer", self.delegation["planner"])
            result = self.catalog.complete(name, req)
            req.route = name
            req.alias = self.delegation["models"][name]["model"]
            if req.schema is not None:
                result.output = result.output if isinstance(result.output, dict) else json.loads(result.output)
                validate_schema(result.output, req.schema)
            return result, 1
        backend = self.codex if route["backend"] == "codex" else self.backend
        last: Exception | None = None
        for attempt in range(1, self.retries + 2):
            try:
                res = backend.complete(req)
                if req.schema is not None:
                    obj = res.output if isinstance(res.output, (dict, list)) else json.loads(res.output)
                    validate_schema(obj, req.schema)
                return res, attempt
            except (RouteDisabled, BackendDisabled, BudgetExceeded, NonRetryableBackendError):
                raise
            except (jsonschema.ValidationError, json.JSONDecodeError, BackendError) as e:
                last = e
                logger.warning("backend attempt %d failed: %s", attempt, e)
        raise BackendError(f"backend failed after {self.retries + 1} attempts: {last}")

    def _record(self, req: LLMRequest, backend_name: str, res: BackendResult | None, status: str,
                attempts: int, t0: float, sha: str, error: str | None = None) -> None:
        self.log.write({
            "call_id": self.log.next_id(), "ts": time.time(), "kind": req.kind, "role": req.role,
            "role_stack": list(req.role_stack), "route_role": req.route_role, "route": req.route, "alias": req.alias,
            "backend": backend_name, "model": res.model if res else None,
            "duration_s": res.duration_s if res else time.time() - t0,
            "usage": res.usage if res else None, "cost_usd": res.cost_usd if res else None,
            "status": status, "attempts": attempts, "func": req.func_name, "prompt_sha256": sha,
            "error": error, **(res.extra if res else {})})

    # -- deterministic (no LLM) answers
    def _answer_without_llm(self, req: LLMRequest, sha: str, t0: float):
        if req.role == "metric_direction":
            out = {"lower_is_better": not self.cfg["task"]["maximize"],
                   "reasoning": "balanced accuracy is declared by the task; maximize"}
        elif req.role == "task_clean":
            marker = "Task Description to Clean"
            text = req.system or ""
            out = text.split(marker, 1)[1].lstrip("#\n ").strip() if marker in text else text
        else:
            return None
        self._record(req, "deterministic", None, "ok", 0, t0, sha)
        return out

    # -- upstream entry points
    def query(self, system_message, user_message, func_spec=None, cfg=None, **kw):
        model = kw.get("model", "")
        self._check_model(model)
        t0 = time.time()
        req, route = self._request(kind="query", system=system_message, user=user_message,
                                   func_name=func_spec.name if func_spec else None,
                                   schema=func_spec.json_schema if func_spec else None,
                                   temperature=kw.get("temperature"), max_tokens=kw.get("max_tokens"))
        sha = hashlib.sha256(((system_message or "") + "\x00" + (user_message or "")).encode()).hexdigest()
        if req.role in self.no_llm_roles:
            out = self._answer_without_llm(req, sha, t0)
            if out is not None:
                return out, time.time() - t0, 0, 0, {"model": "deterministic"}
        if (func_spec is not None and func_spec.name == "submit_review" and self.review_mode == "deterministic"
                and self.deterministic_review is not None):
            wanted = "code_summary" in func_spec.json_schema.get("properties", {})
            out = self.deterministic_review(system_message or "", wanted)
            if self.review_override:
                out = self.review_override(dict(out), system_message)
            self._record(req, "deterministic", None, "ok", 0, t0, sha)
            return out, time.time() - t0, 0, 0, {"model": "deterministic"}
        try:
            res, attempts = self._complete(req, route)
        except Exception as e:
            self._record(req, self._backend_name(route), None, "refused" if isinstance(e, BudgetExceeded) else "error",
                         0, t0, sha, repr(e))
            raise
        out = res.output
        if func_spec is not None and func_spec.name == "submit_review" and self.review_override:
            out = self.review_override(dict(out), system_message)
        self._record(req, self._backend_name(route), res, "ok", attempts, t0, sha)
        u = res.usage or {}
        return out, res.duration_s, int(u.get("input_tokens", 0) or 0), int(u.get("output_tokens", 0) or 0), \
            {"model": res.model}

    def generate(self, prompt, cfg=None, temperature=None, max_tokens=None, stop_tokens=None,
                 json_schema=None, **kw):
        self._check_model(getattr(getattr(cfg, "agent", None), "code", None) and cfg.agent.code.model or "")
        t0 = time.time()
        req, route = self._request(kind="generate", prompt=prompt, schema=json_schema,
                                   temperature=temperature, max_tokens=max_tokens)
        sha = hashlib.sha256(json.dumps(prompt, sort_keys=True, default=str).encode()).hexdigest()
        try:
            res, attempts = self._complete(req, route)
        except Exception as e:
            self._record(req, self._backend_name(route), None, "refused" if isinstance(e, BudgetExceeded) else "error",
                         0, t0, sha, repr(e))
            raise
        self._record(req, self._backend_name(route), res, "ok", attempts, t0, sha)
        return res.output if isinstance(res.output, str) else json.dumps(res.output)

    def _backend_name(self, route: dict) -> str:
        if self.delegation and self.cfg["backend"] != "mock":
            name = self.delegation.get("reviewer", self.delegation["planner"])
            return self.delegation["models"][name]["backend"]
        return "codex" if route["backend"] == "codex" else self.backend.name

    @staticmethod
    def _check_model(model: str) -> None:
        if not str(model).startswith(MODEL_PREFIX):
            raise ModelNotAllowed(f"model {model!r} is not an {MODEL_PREFIX}* route (fail closed)")


def install_llm_hooks(bridge: LLMBridge) -> None:
    """Replace the attributes llm/__init__.py resolves at call time (llm.openai.query/generate)."""
    import llm.gemini as upstream_gemini
    import llm.openai as upstream_openai
    upstream_openai.query = bridge.query
    upstream_openai.generate = bridge.generate

    def _closed(*a, **kw):          # a gemini-prefixed model string must never reach a real API
        raise ModelNotAllowed("the gemini backend is disabled in the bridge (fail closed)")
    upstream_gemini.query = _closed
    upstream_gemini.generate = _closed
