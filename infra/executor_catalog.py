"""Configured text executors shared by the campaign planner and MLEvolve."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit
from urllib.request import Request, ProxyHandler, build_opener

from .mlevolve_bridge import llm_backend as lb


DIFFICULTIES = ("simple", "intermediate", "complex")


def validate_catalog(models):
    for name, model in models.items():
        if not name or not isinstance(model.get("model"), str) or not model["model"]:
            raise ValueError("each executor needs an explicit model")
        if model.get("backend") not in {"claude", "codex", "openai-local"}:
            raise ValueError(f"{name}: unsupported executor backend")
        if type(model.get("concurrency", 1)) is not int or model.get("concurrency", 1) < 1:
            raise ValueError(f"{name}: concurrency must be a positive integer")
        if model["backend"] == "openai-local":
            url = urlsplit(model["endpoint"])
            if (url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"}
                    or url.username or url.password or url.query or url.fragment):
                raise ValueError(f"{name}: local backend needs a loopback HTTP endpoint")


@contextmanager
def executor_slot(root, executor, model, timeout):
    if root is None:
        yield
        return
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    group = model.get("pool", executor)
    key = hashlib.sha256(group.encode()).hexdigest()
    deadline = time.monotonic() + timeout
    while True:
        for index in range(model.get("concurrency", 1)):
            with (root / f"{key}-{index}.lock").open("a") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield
                return
        if time.monotonic() >= deadline:
            raise lb.NonRetryableBackendError(f"executor pool {group} is busy")
        time.sleep(.25)


def local_completion(req, model, timeout):
    system, user = req.flat_prompt()
    messages = [{"role": "system", "content": system}] if system else []
    if req.schema is not None:
        user += "\nReturn one JSON object matching this schema:\n" + json.dumps(req.schema)
    messages.append({"role": "user", "content": user})
    body = {"model": model["model"], "messages": messages,
            "max_tokens": req.max_tokens or model.get("max_tokens", 4096)}
    if req.temperature is not None:
        body["temperature"] = req.temperature
    request = Request(model["endpoint"].rstrip("/") + "/chat/completions",
                      data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    # Disable proxy use and redirects so the configured local endpoint stays local.
    from urllib.request import HTTPRedirectHandler

    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    t0 = time.monotonic()
    try:
        with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=timeout) as response:
            payload = json.load(response)
        output = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, ValueError, OSError) as exc:
        raise lb.BackendError(f"local executor failed: {exc}") from exc
    usage = payload.get("usage") or {}
    return lb.BackendResult(output, payload.get("model", model["model"]),
                            {"input_tokens": usage.get("prompt_tokens"),
                             "output_tokens": usage.get("completion_tokens")}, time.monotonic() - t0)


class ExecutorCatalog:
    def __init__(self, models, budget, slot_root=None, claude_config=None):
        validate_catalog(models)
        self.models = models
        self.budget = budget
        self.slot_root = slot_root
        self.claude_config = claude_config or {}
        self.claude = {}

    def complete(self, name, req):
        from dataclasses import replace

        model = self.models[name]
        timeout = model.get("timeout_s", 300)
        req = replace(req, route=name, alias=model["model"])
        with executor_slot(self.slot_root, name, model, timeout):
            if model["backend"] == "claude":
                if name not in self.claude:
                    config = {**self.claude_config, "enabled": True, "timeout_s": timeout,
                              "allowed_aliases": [model["model"]], "alias_override": None}
                    self.claude.setdefault(name, lb.ClaudeCliBackend(config, self.budget))
                return self.claude[name].complete(req)
            if model["backend"] == "codex":
                routing = lb._load_worker_api().load_routing()
                routing["codex"]["allowed_models"] = [model["model"]]
                routing["codex"]["ro_paths"] = []
                routing["codex"]["effort_by_difficulty"]["intermediate"] = model.get("effort", "medium")
                routing["routes"][name] = {"model": model["model"], "difficulty": "intermediate"}
                return lb.CodexBackend(routing, self.budget, timeout).complete(req)
            self.budget.charge()
            return local_completion(req, model, timeout)
