"""The Codex CLI subprocess and JSON event adapter used by the campaign backend."""
import os
from pathlib import Path
import re
import signal
import subprocess

from . import worker_api

REPO = str(Path(__file__).resolve().parents[1])
KILL_GRACE_S = 5
FORBIDDEN_TOKENS = ("danger-full-access", "--dangerously-bypass-approvals-and-sandbox", "--yolo",
                    "--dangerously-bypass-hook-trust")
TOKEN_RE = re.compile(r"sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|KGAT_[A-Za-z0-9_]*|xox[bp]-[A-Za-z0-9-]*")
ENV_DROP_RE = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|^KAGGLE|^AWS_|^ANTHROPIC|^OPENAI_API|^GEMINI|^CLAUDE_CODE_")

def redact(text: str) -> str:
    return TOKEN_RE.sub("[REDACTED]", text)



def cfg_from_routing(r: dict) -> dict:
    cfg = dict(r.get("codex") or {})
    cfg["enabled"] = cfg.get("enabled") is True  # fail closed: only an explicit true enables the backend
    cfg.setdefault("binary", "codex")
    cfg.setdefault("model", None)
    cfg.setdefault("effort_by_difficulty", {})
    cfg.setdefault("extra_config", [])
    run_root = cfg.get("run_root") or "outputs/codex_runs"
    cfg["run_root"] = run_root if os.path.isabs(run_root) else os.path.join(REPO, run_root)
    return cfg


def load_cfg() -> dict:
    return cfg_from_routing(worker_api.load_routing())


def codex_bin(cfg: dict) -> str:
    return os.environ.get("MLEVOLVE_CODEX_BINARY") or cfg["binary"]


def child_env(environ=None) -> dict:
    environ = os.environ if environ is None else environ
    return {k: v for k, v in environ.items() if not ENV_DROP_RE.search(k)}


def check_argv(argv: list[str]) -> None:
    for a in argv:
        for tok in FORBIDDEN_TOKENS:
            if tok in a:
                raise ValueError(f"forbidden codex flag/value: {tok}")


def resolve_model(spec: dict, cfg: dict) -> tuple[str, str]:
    """(model, effort) for a task, like the Claude worker tiers: model_by_difficulty / effort_by_difficulty from routing.
    A per-task `model` override must be in routing allowed_models. Never falls back to the user's ~/.codex default
    (that is the interactive model, too expensive for workers)."""
    diff = spec.get("difficulty", "intermediate")
    tiers = cfg.get("model_by_difficulty") or {}
    allowed = [str(m) for m in cfg.get("allowed_models") or []]
    model = spec.get("model") or tiers.get(diff) or cfg.get("model")
    if not model:
        raise ValueError(f"no codex model for difficulty {diff!r}: set routing codex.model_by_difficulty")
    if allowed and str(model) not in allowed:
        raise ValueError(f"codex model {model!r} not in routing allowed_models {allowed}")
    effort = spec.get("effort") or (cfg.get("effort_by_difficulty") or {}).get(diff)
    return str(model), (str(effort) if effort else None)


def _kill_group(proc: subprocess.Popen) -> None:
    pgid = proc.pid  # start_new_session=True makes the child its own group leader
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=KILL_GRACE_S)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_codex(argv: list[str], prompt: str, env: dict, timeout_s: float) -> dict:
    """One codex invocation. Returns {rc, timed_out, stdout, stderr}."""
    proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env=env, text=True, start_new_session=True)
    timed_out = False
    try:
        out, err = proc.communicate(input=prompt, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_group(proc)
        try:
            out, err = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            out, err = "", "output lost after kill"
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # stragglers in the group
        except (ProcessLookupError, PermissionError):
            pass
    return {"rc": proc.returncode, "timed_out": timed_out, "stdout": out or "", "stderr": err or ""}


def _find_model(obj) -> str | None:
    if isinstance(obj, dict):
        v = obj.get("model")
        if isinstance(v, str) and v:
            return v
        for x in obj.values():
            r = _find_model(x)
            if r:
                return r
    elif isinstance(obj, list):
        for x in obj:
            r = _find_model(x)
            if r:
                return r
    return None


def new_events() -> dict:
    return {"usage": None, "commands": [], "file_changes": [], "errors": [], "texts": [], "cmd_texts": [],
            "web_search": False, "model": None}


def parse_events(stdout: str) -> dict:
    """Defensive JSONL parser: unknown event types and malformed lines are ignored."""
    ev = new_events()
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if not isinstance(e, dict):
            continue
        ev["model"] = ev["model"] or _find_model(e)
        t = e.get("type")
        if t == "turn.completed" and isinstance(e.get("usage"), dict):
            u = ev["usage"] or {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
            for k in u:
                v = e["usage"].get(k)
                u[k] += v if isinstance(v, int) else 0
            ev["usage"] = u
        elif t == "turn.failed":
            err = e.get("error")
            ev["errors"].append(str((err.get("message") if isinstance(err, dict) else None) or "turn failed"))
        elif t == "error":
            ev["errors"].append(str(e.get("message", "error")))
        elif isinstance(t, str) and t.startswith("item.") and isinstance(e.get("item"), dict):
            it = e["item"]
            it_type = it.get("type")
            if it_type == "agent_message":
                ev["texts"].append(str(it.get("text", "")))
            elif it_type == "command_execution":
                cmd = str(it.get("command", ""))
                ev["cmd_texts"].append(cmd)
                ev["texts"].append(str(it.get("aggregated_output") or ""))
                if t == "item.completed":
                    ev["commands"].append({"command": redact(cmd)[:300], "exit_code": it.get("exit_code")})
            elif it_type == "file_change" and t == "item.completed":
                for ch in it.get("changes") or []:
                    if isinstance(ch, dict) and ch.get("path"):
                        ev["file_changes"].append(str(ch["path"]))
            elif it_type == "web_search":
                ev["web_search"] = True
    return ev
