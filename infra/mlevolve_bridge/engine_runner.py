"""Entry point of the MLEvolve bridge: runs the ORIGINAL upstream search code under our control.

Only the MLEvolve venv python can import upstream (`.../ntl-mlevolve/.venv/bin/python`).
What is upstream (unmodified, pinned f4a37b9): AgentSearch.step, node_selection (MCGS/UCT, soft switch),
evaluation (check_improvement, backpropagate), draft/improve/debug/code_review/result_parse agents,
coders, global memory (FAISS + BM25), solution_manager, Interpreter (slots, path rewrites, timeouts).
What the bridge adds by monkeypatching module attributes (never editing files):
  llm.openai.query/generate  -> LLMBridge (role routing, mock / claude-cli backend, budget, call log)
  engine.executor.subprocess -> bwrap shim (sandbox.py), Interpreter subclass adds the frozen evaluator
  agents.memory.global_memory.EmbeddingModel -> hashing (tests) or bge-subprocess embedder
  role wrappers around agent entry points, prompt constraint texts (no network/CPU only)
The loop in `StepLoop` is a thin copy of upstream run.py phases 1/2 (needed for checkpoint, resume,
wall-clock stop and call budget; run.py has none of them). Selection/agents/eval are upstream calls.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime
import hashlib
import json
import logging
import os
import random
import sys
import threading
import stat
import time
import types
from pathlib import Path

import yaml

from . import checkpoint as ckpt
from . import evaluator_hook as eh
from . import llm_backend as lb
from . import memory_adapter
from . import roles as roles_mod
from . import sandbox as sb

logger = logging.getLogger("ntl.mlevolve")
REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO / "infra" / "mlevolve.yaml"


# ------------------------------------------------------------------ config
def load_config(path: str | os.PathLike | None = None, overrides: dict | None = None) -> dict:
    """Load a YAML config. `extends: <file>` (relative to the file) loads that base first and deep-merges
    this file on top (used by infra/mlevolve_smoke.yaml)."""
    path = Path(path or DEFAULT_CONFIG)
    cfg = yaml.safe_load(path.read_text())

    def merge(a, b):
        for k, v in b.items():
            if isinstance(v, dict) and isinstance(a.get(k), dict):
                merge(a[k], v)
            else:
                a[k] = v
        return a

    base = cfg.pop("extends", None)
    if base:
        cfg = merge(load_config(path.parent / base), cfg)
    if overrides:
        merge(cfg, overrides)
    if cfg["paths"]["upstream"] == "auto":
        cfg["paths"]["upstream"] = str(Path(os.environ.get("MLEVOLVE_UPSTREAM", REPO / ".deps/MLEvolve")).resolve())
    if cfg["paths"]["engine_python"] == "auto":
        cfg["paths"]["engine_python"] = sys.executable
    if cfg["memory"]["project_python"] == "auto":
        cfg["memory"]["project_python"] = sys.executable
    if cfg["sandbox"]["python"] == "auto":
        cfg["sandbox"]["python"] = sys.executable
    if cfg["sandbox"]["ro_prefixes"] == "auto":
        cfg["sandbox"]["ro_prefixes"] = [sys.prefix] if sys.prefix != sys.base_prefix else []
    return cfg


def strategy_model(cfg: dict) -> str | None:
    """Model of the future headless strategic orchestrator: env first, then config, never hardcoded."""
    return os.environ.get("MLEVOLVE_STRATEGY_MODEL") or cfg.get("strategy", {}).get("model")


# ------------------------------------------------------------------ upstream import
def stub_torch() -> types.ModuleType:
    """Minimal torch for upstream run.py's `import torch` (only torch.hub.set_dir, unused here)."""
    if "torch" in sys.modules and not getattr(sys.modules["torch"], "__ntl_stub__", False):
        raise RuntimeError("real torch already imported; refusing to stub it")
    m = types.ModuleType("torch")
    m.__ntl_stub__ = True  # type: ignore[attr-defined]
    m.hub = types.SimpleNamespace(set_dir=lambda *_a, **_k: None)  # type: ignore[attr-defined]
    sys.modules["torch"] = m
    return m


def add_upstream_to_path(cfg: dict) -> str:
    up = cfg["paths"]["upstream"]
    if not os.path.isdir(up):
        raise FileNotFoundError(f"upstream not found: {up}")
    if up not in sys.path:
        sys.path.insert(0, up)
    return up


def import_upstream_run(cfg: dict):
    """Import upstream run.py under the torch stub (documentation/test of decision D1)."""
    add_upstream_to_path(cfg)
    stub_torch()
    import run as upstream_run  # noqa: WPS433
    return upstream_run


def import_upstream(cfg: dict) -> None:
    add_upstream_to_path(cfg)
    import engine.agent_search  # noqa: F401  (imports every agent module)
    import engine.executor  # noqa: F401
    import engine.node_selection  # noqa: F401
    import agents.memory.global_memory  # noqa: F401
    import llm.openai  # noqa: F401


# ------------------------------------------------------------------ prompt patches
def install_prompt_patches(constraints: list[str]) -> None:
    """Replace Kaggle/GPU/internet prompt texts that contradict our sandbox (attribute swap)."""
    import agents.prompts as ap
    from agents.prompts import environment, impl_guideline, shared

    text = " ".join(constraints)
    if not getattr(shared.get_internet_clarification, "__ntl_patched__", False):
        def internet(pretrain_model_dir: str = ""):
            return ["**Execution environment**: " + text]
        internet.__ntl_patched__ = True
        roles_mod.replace_everywhere(shared.get_internet_clarification, internet, ("agents", "engine", "utils"))
    if not getattr(environment.get_prompt_environment, "__ntl_patched__", False):
        def env_fn():
            return {"Installed Packages": "Only numpy, pandas, scikit-learn and scipy. " + text}
        env_fn.__ntl_patched__ = True
        roles_mod.replace_everywhere(environment.get_prompt_environment, env_fn, ("agents", "engine", "utils"))
    orig = impl_guideline.get_impl_guideline_from_agent
    if not getattr(orig, "__ntl_patched__", False):
        def guideline(agent):
            d = orig(agent)
            for k, v in d.items():
                if isinstance(v, list):
                    d[k] = [("**Note:** " + text) if ln.startswith("**Note:** Code execution MUST complete within 9 hours")
                            else ("📦 **Packages**: " + text) if ln.startswith("📦 **Packages & Internet**")
                            else ln for ln in v]
            return d
        guideline.__ntl_patched__ = True
        roles_mod.replace_everywhere(orig, guideline, ("agents", "engine", "utils"))


# ------------------------------------------------------------------ call counters (path coverage)
_COUNTERS: list["CallCounter"] = []


class CallCounter:
    """Counts calls of upstream functions (from-import aware wrapping, wrappers installed once)."""

    def __init__(self):
        self.counts: dict[str, int] = {}
        self._lock = threading.Lock()

    def _inc(self, key: str) -> None:
        with self._lock:
            self.counts[key] = self.counts.get(key, 0) + 1

    def install(self, targets: list[tuple[str, str]]) -> None:
        import functools
        import importlib
        if self not in _COUNTERS:
            _COUNTERS.append(self)
        for mod_name, fn_name in targets:
            mod = importlib.import_module(mod_name)
            orig = getattr(mod, fn_name)
            if getattr(orig, "__ntl_counted__", False):
                continue
            key = f"{mod_name}.{fn_name}"

            def make(orig=orig, key=key):
                @functools.wraps(orig)
                def w(*a, **kw):
                    for c in list(_COUNTERS):
                        c._inc(key)
                    return orig(*a, **kw)
                w.__ntl_counted__ = True
                return w

            if roles_mod.replace_everywhere(orig, make(), ("agents", "engine", "utils")) == 0:
                setattr(mod, fn_name, make())


# ------------------------------------------------------------------ interpreter
FULL_CODE_REMINDER = ("IMPORTANT OUTPUT FORMAT: answer with a short plan, then the COMPLETE updated Python program in ONE fenced "
                      "```python block. Do NOT use SEARCH/REPLACE diff blocks and do not output partial code.")


def code_is_runnable(code) -> bool:
    """True when `code` is a parseable Python program (not a raw SEARCH/REPLACE diff or an unextracted completion)."""
    import ast
    if not isinstance(code, str) or not code.strip() or "<<<<<<<" in code or ">>>>>>> REPLACE" in code:
        return False
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


def _with_reminder(prompt):
    if isinstance(prompt, dict):
        p = dict(prompt)
        p["Output format reminder"] = FULL_CODE_REMINDER
        return p
    return f"{prompt}\n\n{FULL_CODE_REMINDER}"


def install_code_guard() -> int:
    """Upstream plan_and_code_query returns ("", raw completion) when no fenced code can be extracted, and callers then run the raw
    text (often a SEARCH/REPLACE diff after a failed diff application) as the program: ~25% of Claude and ~80% of Codex nodes died
    of SyntaxError that way (2026-11-13 portfolio searches). Wrapper: if the extracted code is not runnable Python, re-ask up to 2
    times with an explicit full-program instruction; otherwise keep upstream behaviour unchanged."""
    import functools
    from agents.coder import base_coder
    orig = base_coder.plan_and_code_query
    if getattr(orig, "__ntl_code_guard__", False):
        return 0

    @functools.wraps(orig)
    def guarded(agent_instance, prompt, retries: int = 3):
        nl, code = orig(agent_instance, prompt, retries)
        tries = 0
        while not code_is_runnable(code) and tries < 2:
            tries += 1
            logger.warning("code guard: extracted code is not runnable Python, re-asking for a full program (%d/2)", tries)
            nl, code = orig(agent_instance, _with_reminder(prompt), 1)
        return nl, code

    guarded.__ntl_code_guard__ = True
    n = roles_mod.replace_everywhere(orig, guarded, ("agents", "engine", "utils"))
    base_coder.plan_and_code_query = guarded
    return n


def install_review_guard() -> bool:
    """Upstream code_review asks the reviewer for SEARCH/REPLACE blocks, but with use_diff_mode False (our profiles: full-rewrite
    coder) it returns the reviewer's `revised_code` verbatim, so a diff became the program (root cause of ~80% dead Codex nodes and
    ~25% of Claude nodes, 2026-11-13). Guard on code_review_agent.run: if the returned code contains diff markers, apply them as a
    patch to the node's code (upstream patcher); keep the patched code only if it is runnable Python, else keep the node's code."""
    import functools
    from agents import code_review_agent as cra
    from agents.coder.diff_coder.patcher import SearchReplacePatcher
    orig = cra.run
    if getattr(orig, "__ntl_review_guard__", False):
        return False

    @functools.wraps(orig)
    def guarded(agent, node):
        out = orig(agent, node)
        if isinstance(out, str) and ("<<<<<<<" in out or ">>>>>>> REPLACE" in out):
            try:
                patched, count = SearchReplacePatcher().apply_patch(out, node.code, strict=False)
            except Exception:
                patched, count = None, 0
            if count > 0 and code_is_runnable(patched):
                logger.warning("review guard: applied %d reviewer diff block(s) to the node code", count)
                return patched.strip()
            logger.warning("review guard: reviewer returned an unappliable diff, keeping the node code")
            return node.code
        return out

    guarded.__ntl_review_guard__ = True
    cra.run = guarded
    return True


def make_bridge_interpreter_class(base, separate_workspaces=False):
    class BridgeInterpreter(base):
        """Upstream Interpreter (slots, rewrites, timeouts) + frozen evaluator after each run."""

        def __init__(self, *a, evaluator: eh.FrozenEvaluator, nodes_log: Path, **kw):
            super().__init__(*a, **kw)
            self._evaluator = evaluator
            self._nodes_log = Path(nodes_log)
            self._log_lock = threading.Lock()

        def run(self, code, id, reset_session=True, working_dir=None):
            eh.clear_current()
            if separate_workspaces:
                from uuid import UUID
                root = Path(self.working_dir)
                working_dir = root / "candidate-workspaces" / UUID(str(id)).hex
                for subdirectory in ("working", "submission"):
                    (working_dir / subdirectory).mkdir(parents=True, exist_ok=True)
            res = super().run(code, id, reset_session, working_dir)
            if separate_workspaces:
                filename = f"submission_{id}.csv"
                output = working_dir / "submission" / filename
                if output.exists() and stat.S_ISREG(output.lstat().st_mode):
                    output.replace(root / "submission" / filename)
            ev = self._evaluator.evaluate(id)
            eh.set_current(id, code, ev)
            res.term_out.append(eh.eval_line(ev))
            rec = {"node_id": id, "ts": time.time(), "sandbox": "bwrap", "exec_time": res.exec_time,
                   "exc_type": res.exc_type, "eval": ev, "code_sha256": hashlib.sha256(code.encode()).hexdigest()}
            with self._log_lock, open(self._nodes_log, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            return res

    return BridgeInterpreter


# ------------------------------------------------------------------ loop
class StepLoop:
    """Thin copy of upstream run.py phases 1 and 2, plus wall clock, call budget, checkpoint, resume."""

    def __init__(self, *, agent, journal, interpreter, total_steps: int, initial_drafts: int,
                 max_workers: int, wall_clock_s: float, elapsed_offset: float = 0.0,
                 on_step=None, stagger_s: float = 0.0, max_consecutive_failures: int = 3,
                 clock=time.time):
        self.agent, self.journal, self.interp = agent, journal, interpreter
        self.total, self.initial_drafts, self.max_workers = total_steps, initial_drafts, max_workers
        self.wall, self.offset, self.on_step = wall_clock_s, elapsed_offset, on_step
        self.stagger_s, self.max_fail, self.clock = stagger_s, max_consecutive_failures, clock
        self.t0 = clock()
        self.stop_reason: str | None = None
        self.failures = 0

    def elapsed(self) -> float:
        return self.offset + (self.clock() - self.t0)

    def should_stop(self) -> bool:
        if self.stop_reason:
            return True
        if self.elapsed() >= self.wall:
            self.stop_reason = "wall_clock"
        return self.stop_reason is not None

    def _exec(self, *a, **kw):
        return self.interp.run(*a, **kw)

    def _step_task(self, node=None):
        return self.agent.step(exec_callback=self._exec, node=node)

    def run(self) -> str:
        agent, journal = self.agent, self.journal
        completed = len(journal) - 1
        pending = []
        if len(journal) == 1 and self.initial_drafts > 0 and self.total > 0:      # phase 1
            for _ in range(min(self.initial_drafts, self.total)):
                if self.should_stop():
                    break
                try:
                    pending.append(agent.step(exec_callback=self._exec, node=None, execute_immediately=False))
                except lb.BudgetExceeded as e:
                    self.stop_reason = f"budget: {e}"
                except Exception:
                    logger.exception("draft generation failed")
        ex = cf.ThreadPoolExecutor(max_workers=self.max_workers)
        futures: set = set()
        try:
            for i, node in enumerate(pending):                                  # phase 2
                futures.add(ex.submit(self._deferred, node))
                if i < len(pending) - 1 and self.stagger_s:
                    time.sleep(self.stagger_s)
            for _ in range(max(0, min(self.max_workers, self.total - completed) - len(pending))):
                if not self.should_stop():
                    futures.add(ex.submit(self._step_task))
            while completed < self.total and futures:
                done, _ = cf.wait(futures, return_when=cf.FIRST_COMPLETED, timeout=1.0)
                if not done:
                    self.should_stop()
                    continue
                for fut in done:
                    futures.remove(fut)
                    cur = None
                    try:
                        cur = fut.result()
                        self.failures = 0 if cur else self.failures + 1
                    except lb.BudgetExceeded as e:
                        self.stop_reason = f"budget: {e}"
                    except Exception:
                        logger.exception("step failed")
                        self.failures += 1
                    completed = len(journal) - 1
                    if self.on_step:
                        self.on_step(self)
                    if self.failures >= self.max_fail:
                        self.stop_reason = self.stop_reason or "consecutive_failures"
                    if completed + len(futures) < self.total and not self.should_stop():
                        futures.add(ex.submit(self._step_task, cur))
        finally:
            ex.shutdown(wait=True)
        completed = len(journal) - 1
        return self.stop_reason or ("steps_done" if completed >= self.total else "no_progress")

    def _deferred(self, node):
        try:
            return self.agent.execute_deferred_node(node, self._exec)
        except lb.BudgetExceeded:
            raise
        except Exception:
            logger.exception("deferred execution failed")
            return None


# ------------------------------------------------------------------ run orchestration
class BridgeRun:
    def __init__(self, cfg: dict, *, task_dir: str, evaluator_dir: str, run_id: str,
                 runs_root: str | None = None, backend: lb.Backend | None = None,
                 strict_roles: bool = False, resume: bool = False,
                 eval_cmd_builder=None, counter: CallCounter | None = None):
        self.cfg, self.run_id, self.resume = cfg, run_id, resume
        self.task_dir, self.evaluator_dir = Path(task_dir).resolve(), Path(evaluator_dir).resolve()
        root = Path(runs_root) if runs_root else REPO / cfg["paths"]["runs_root"]
        self.run_dir = (root / run_id).resolve()
        self.backend, self.strict_roles, self.counter = backend, strict_roles, counter
        self.eval_cmd_builder = eval_cmd_builder
        self.agent = self.journal = self.interp = self.bridge = self.engine_cfg = None
        self.llm_budget: lb.Budget | None = None
        self.state0: dict | None = None

    # -- build
    def _engine_cfg(self, meta: dict | None):
        from omegaconf import OmegaConf
        from config import prep_cfg
        c, up = self.cfg, self.cfg["paths"]["upstream"]
        lim, en, ft = c["limits"], c["engine"], c["features"]
        ov = {
            "data_dir": str(self.task_dir), "desc_file": str(self.task_dir / "description.md"),
            "log_dir": str(self.run_dir), "workspace_dir": str(self.run_dir), "exp_name": "ntlbridge",
            "preprocess_data": False, "copy_data": True, "use_grading_server": False,
            "start_cpu_id": 0, "cpu_number": max(1, lim["parallel_workers"]),
            "exec": {"timeout": lim["exec_timeout_s"]},
            "coldstart": {"use_coldstart": ft["cold_start"]},
            "agent": {
                "steps": lim["steps"], "time_limit": en["time_limit_s"], "initial_drafts": lim["initial_drafts"],
                "seed": en["seed"], "check_data_leakage": ft["data_leakage_llm"],
                "use_diff_mode": ft["diff_mode"], "use_stepwise_generation": ft["stepwise"],
                "use_evolution": ft["evolution"], "use_fusion": ft["fusion"], "use_aggregation": ft["aggregation"],
                "use_global_memory": ft["global_memory"], "memory_embedding_device": "cpu",
                "memory_embedding_model_path": c["memory"]["embedding"],
                "code": {"model": lb.MODEL_PREFIX + "role-routed", "base_url": "", "api_key": ""},
                "feedback": {"model": lb.MODEL_PREFIX + "role-routed", "base_url": "", "api_key": ""},
                "search": {"parallel_search_num": lim["parallel_workers"], "num_drafts": en["num_drafts"],
                           "num_improves": en["num_improves"], "num_bugs": en["num_bugs"],
                           "max_debug_depth": lim["max_debug_depth"], "back_debug_depth": en["back_debug_depth"],
                           "max_improve_failure": en["max_improve_failure"],
                           "top_candidates_size": en["top_candidates_size"], "num_gpus": 0},
            },
        }
        base = OmegaConf.load(Path(up) / "config" / "config.yaml")
        cfg = prep_cfg(OmegaConf.merge(base, ov))
        if meta:                                   # resume: same exp dir
            cfg.exp_name = meta["exp_name"]
            cfg.log_dir = Path(meta["log_dir"])
            cfg.workspace_dir = Path(meta["workspace_dir"])
        return cfg

    def prepare(self) -> None:
        import_upstream(self.cfg)
        if self.cfg.get("delegation") and any(self.cfg["features"][key] for key in ("stepwise", "diff_mode")):
            raise ValueError("delegation requires the full-program candidate route")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        meta_p = self.run_dir / "run_meta.json"
        meta = json.loads(meta_p.read_text()) if self.resume and meta_p.exists() else None
        if self.resume and meta is None:
            raise FileNotFoundError(f"nothing to resume in {self.run_dir}")
        self.state0 = ckpt.load_state(self.run_dir) if self.resume else None
        self.engine_cfg = ecfg = self._engine_cfg(meta)
        if meta is None:
            meta_p.write_text(json.dumps({"run_id": self.run_id, "exp_name": ecfg.exp_name,
                                          "log_dir": str(ecfg.log_dir), "workspace_dir": str(ecfg.workspace_dir),
                                          "created": datetime.datetime.now().isoformat(),
                                          "strategy_model": strategy_model(self.cfg)}, indent=1))
        from config import load_task_desc, prep_agent_workspace
        from utils.seed import set_global_seed
        from engine.search_node import Journal
        from engine.agent_search import AgentSearch
        from engine.executor import Interpreter

        inp = ecfg.workspace_dir / "input"
        if not (inp.is_dir() and any(inp.iterdir())):               # fresh run: copy the declared inputs
            prep_agent_workspace(ecfg)
        sbcfg = self._sandbox_cfg(ecfg)
        sb.install_sandbox(sbcfg)
        roles_mod.install_role_wrappers()
        install_prompt_patches(self.cfg["sandbox"]["task_constraints"])
        install_code_guard()
        install_review_guard()
        memory_adapter.install_embedding(self.cfg["memory"]["embedding"], self.cfg["memory"]["project_python"])
        if self.counter:
            self.counter.install(COUNTED_TARGETS)

        self.llm_budget = lb.Budget(self.cfg["backends"]["claude_cli"]["max_calls"],
                                    used=(self.state0 or {}).get("llm_calls_used", 0))
        backend = self.backend or self._default_backend()
        if isinstance(backend, lb.ClaudeCliBackend):
            backend.budget = self.llm_budget
            backend.cost_total = lb.summarize_calls(self.run_dir / "calls.jsonl")["api_equivalent_cost_usd"]  # resume
        self.bridge = lb.LLMBridge(self.cfg, self.run_dir, backend, strict_roles=self.strict_roles,
                                   review_override=eh.make_review_override(), budget=self.llm_budget,
                                   review_mode=self.cfg["evaluation"]["review_mode"],
                                   deterministic_review=eh.deterministic_review)
        lb.install_llm_hooks(self.bridge)
        if self.cfg.get("delegation"):
            from . import delegated
            delegated.install(self.bridge, code_is_runnable)

        set_global_seed(ecfg.agent.seed + (self.state0["steps_done"] if self.state0 else 0))
        task_desc = load_task_desc(ecfg)
        self.journal = Journal()
        self.agent = AgentSearch(task_desc=task_desc, cfg=ecfg, journal=self.journal)
        elapsed = 0.0
        if self.state0:
            ckpt.restore_agent(self.agent, self.journal, self.state0)
            elapsed = self.state0["elapsed_s"]
            self.agent.update_data_preview()
            self.agent.search_start_time = time.time() - elapsed
        builder = self.eval_cmd_builder or self._default_eval_cmd
        evaluator = eh.FrozenEvaluator(builder, ecfg.workspace_dir, self.run_dir / "evals",
                                       self.cfg["evaluation"]["eval_timeout_s"])
        BI = make_bridge_interpreter_class(Interpreter, self.cfg["limits"]["parallel_workers"] > 1)
        self.interp = BI(ecfg.workspace_dir, evaluator=evaluator, nodes_log=self.run_dir / "nodes.jsonl",
                         **{"timeout": ecfg.exec.timeout, "agent_file_name": ecfg.exec.agent_file_name}, cfg=ecfg)
        self.elapsed0 = elapsed

    def _sandbox_cfg(self, ecfg) -> sb.SandboxConfig:
        s, ws = self.cfg["sandbox"], Path(ecfg.workspace_dir)
        for d in ("input", "working", "submission"):
            (ws / d).mkdir(parents=True, exist_ok=True)
        return sb.SandboxConfig(python=s["python"], ro_prefixes=[Path(p) for p in s["ro_prefixes"]],
                                workspace=ws, ro_dirs=[ws / "input"], rw_dirs=[ws / "working", ws / "submission"],
                                cpus=s["cpus"], max_output_chars=s["max_output_chars"], cpu_seconds=s.get("cpu_seconds"))

    def _default_backend(self) -> lb.Backend:
        name = self.cfg["backend"]
        if name == "claude-cli":
            return lb.ClaudeCliBackend(self.cfg["backends"]["claude_cli"], self.llm_budget)
        raise ValueError("no default backend for %r: pass a backend explicitly" % name)

    def _default_eval_cmd(self, sub: Path, out: Path) -> list[str]:
        script = Path(__file__).parent / "synthetic_task" / "frozen_eval.py"
        return [sys.executable, "-I", str(script), "--eval-dir", str(self.evaluator_dir),
                "--submission", str(sub), "--out", str(out)]

    # -- run
    def _on_step(self, loop: StepLoop) -> None:
        from config import save_run
        save_run(self.engine_cfg, self.journal)
        ckpt.save_checkpoint(self.run_dir, self.agent, self.journal, loop.elapsed(), self.llm_budget.used)

    def run(self, steps: int | None = None) -> dict:
        if self.agent is None:
            self.prepare()
        lim = self.cfg["limits"]
        total = steps if steps is not None else lim["steps"]
        loop = StepLoop(agent=self.agent, journal=self.journal, interpreter=self.interp, total_steps=total,
                        initial_drafts=lim["initial_drafts"], max_workers=lim["parallel_workers"],
                        wall_clock_s=lim["wall_clock_s"], elapsed_offset=self.elapsed0, on_step=self._on_step,
                        stagger_s=lim["stagger_s"], max_consecutive_failures=lim["max_consecutive_failures"])
        reason = loop.run()
        if len(self.journal) > 1:
            self._on_step(loop)
        best = self.agent.best_node
        llm = lb.summarize_calls(self.run_dir / "calls.jsonl")
        summary = {"stop_reason": reason, "steps_done": len(self.journal) - 1, "run_dir": str(self.run_dir),
                "best_node": best.id if best else None,
                "best_metric": best.metric.value if best else None,
                "llm_calls_used": self.llm_budget.used, "elapsed_s": loop.elapsed(), "llm": llm}
        (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
        return summary


COUNTED_TARGETS = [
    ("engine.node_selection", "select_with_soft_switch"), ("engine.node_selection", "select"),
    ("engine.evaluation", "check_improvement"), ("engine.evaluation", "backpropagate"),
    ("engine.execution", "validate_executed_node"), ("engine.solution_manager", "update_best_solution"),
    ("agents.triggers", "register_node"),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MLEvolve bridge runner (mock backend unless claude-cli is enabled)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--evaluator-dir", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--runs-root", help="default: paths.runs_root from the config")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--steps", type=int)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if not Path(cfg["paths"]["engine_python"]).exists():
        print("engine python missing", file=sys.stderr)
        return 2
    backend = None
    if cfg["backend"] == "mock":
        from .synthetic_task.candidates import scripts
        backend = lb.MockBackend("default", scripts)
    run = BridgeRun(cfg, task_dir=a.task_dir, evaluator_dir=a.evaluator_dir, run_id=a.run_id,
                    runs_root=a.runs_root, backend=backend, resume=a.resume)
    print(json.dumps(run.run(a.steps), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
