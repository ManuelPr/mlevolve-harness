"""Frozen-evaluator hook: our independent metric replaces whatever the candidate or the LLM says.

Flow (all in the worker thread that later calls result_parse_agent.run):
  BridgeInterpreter.run -> super().run (sandboxed) -> FrozenEvaluator.evaluate(node_id) in a SEPARATE
  process outside the sandbox -> result stored thread-local, trusted [FROZEN-EVAL] line appended to
  term_out. The submit_review answer is then overridden by `make_review_override` (metric, is_bug,
  maximize come from the evaluator; the LLM only contributes prose). Candidate stdout is never parsed.
"""
from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

logger = logging.getLogger("ntl.mlevolve.eval")
_tls = threading.local()


def set_current(node_id: str, code: str, result: dict) -> None:
    _tls.cur = {"node_id": node_id, "code_sha": hashlib.sha256(code.strip().encode()).hexdigest(),
                "code": code.strip(), "result": result}


def get_current() -> dict | None:
    return getattr(_tls, "cur", None)


def clear_current() -> None:
    _tls.cur = None


class FrozenEvaluator:
    """`cmd_builder(submission_path, out_path) -> argv` runs the evaluator as its own process."""

    def __init__(self, cmd_builder: Callable[[Path, Path], list[str]], workspace: Path, evals_dir: Path,
                 timeout_s: int = 60):
        self.cmd_builder = cmd_builder
        self.workspace = Path(workspace)
        self.evals_dir = Path(evals_dir)
        self.timeout_s = timeout_s
        self.evals_dir.mkdir(parents=True, exist_ok=True)

    def evaluate(self, node_id: str) -> dict:
        sub = self.workspace / "submission" / f"submission_{node_id}.csv"
        out = self.evals_dir / f"{node_id}.json"
        out.unlink(missing_ok=True)
        t0 = time.time()
        try:
            p = subprocess.run(self.cmd_builder(sub, out), capture_output=True, text=True,
                               timeout=self.timeout_s, env={"PATH": "/usr/bin:/bin"})
            if p.returncode != 0 or not out.exists():
                res = {"ok": False, "metric": None, "maximize": True, "errors":
                       [f"evaluator process failed rc={p.returncode}: {p.stderr[-300:]}"]}
            else:
                res = json.loads(out.read_text())
        except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError) as e:
            res = {"ok": False, "metric": None, "maximize": True, "errors": [f"evaluator error: {e!r}"]}
        res["eval_seconds"] = round(time.time() - t0, 3)
        out.write_text(json.dumps(res))
        return res


def eval_line(res: dict) -> str:
    if res.get("ok"):
        note = f" {res['note']}" if res.get("note") else ""      # optional evaluator note (e.g. gain vs reference per budget)
        return f"[FROZEN-EVAL] balanced_accuracy={res['metric']:.6f} ok=True{note}\n"
    return f"[FROZEN-EVAL] ok=False errors={'; '.join(res.get('errors', []))}\n"


def make_review_override() -> Callable[[dict, str | None], dict]:
    """Returns f(llm_response, review_prompt_text) -> response overwritten from the evaluator."""

    def override(resp: dict, prompt_text: str | None) -> dict:
        cur = get_current()
        resp = dict(resp)
        if cur is None:
            resp.update(is_bug=True, metric=None, lower_is_better=False,
                        summary="no frozen-evaluator result for this review (fail closed). " + str(resp.get("summary", "")))
            return resp
        # sanity: the reviewed code must be the code that was evaluated (no thread mix-ups)
        if prompt_text is not None and cur["code"] not in prompt_text:
            resp.update(is_bug=True, metric=None, lower_is_better=False,
                        summary="frozen-evaluator result does not belong to the reviewed code (fail closed).")
            return resp
        r = cur["result"]
        llm_bug = bool(resp.get("is_bug", False))
        resp["lower_is_better"] = not r.get("maximize", True)
        if r.get("ok"):
            resp["metric"] = float(r["metric"])
            resp["is_bug"] = llm_bug
            verdict = f"frozen evaluator: balanced_accuracy={r['metric']:.4f}." + (f" {r['note']}." if r.get("note") else "")
        else:
            resp["metric"] = None
            resp["is_bug"] = True
            verdict = "frozen evaluator rejected the submission: " + "; ".join(r.get("errors", []))
        resp["summary"] = f"{verdict} {resp.get('summary', '')}".strip()
        return resp

    return override


def deterministic_review(prompt_text: str, code_summary_wanted: bool) -> dict:
    """Review without an LLM (review_mode: deterministic). The evaluator override fills the rest."""
    resp = {"is_bug": False, "summary": "deterministic review (no LLM).", "metric": None,
            "lower_is_better": False}
    if code_summary_wanted:
        resp["code_summary"] = summarize_code(prompt_text)
    return resp


def summarize_code(text: str, max_lines: int = 3) -> str:
    """Leading comment lines of the first fenced python block in `text` (memory text)."""
    block = text.split("```python", 1)[1].split("```", 1)[0] if "```python" in text else text
    cm = [ln.lstrip("# ").strip() for ln in block.splitlines() if ln.strip().startswith("#")]
    return " ".join(cm[:max_lines]) or "candidate script"
