"""Bridge-side checkpoint and resume (upstream has no resume path).

After every completed step we write `<run_dir>/checkpoint/state.json` (atomic) with the full journal
(every SearchNode field, parent and local_best links by id) plus the AgentSearch state that lives
outside the journal (branch dicts, top candidates, best node, counters, elapsed time) and
`graph.json` (nodes, edges, metrics). The global-memory store already persists itself under
`workspace/global_memory/records.json`; its record count is stored and checked on restore.
`restore_agent` rebuilds a freshly constructed AgentSearch from the state, so that upstream
`select_with_soft_switch` continues on the restored tree.
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
from pathlib import Path

VERSION = 1
_SKIP = {"parent", "children", "local_best_node", "child_count_lock"}


def _jsonable(v):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, set):
        return sorted(_jsonable(x) for x in v)
    return str(v)


def node_to_dict(n) -> dict:
    from engine.search_node import SearchNode
    from utils.metric import WorstMetricValue
    d: dict = {}
    names = set()
    for f in dataclasses.fields(SearchNode):
        names.add(f.name)
        if f.name in _SKIP:
            continue
        v = getattr(n, f.name)
        if f.name == "metric":
            v = None if v is None else {"value": v.value, "maximize": v.maximize,
                                         "worst": isinstance(v, WorstMetricValue)}
        d[f.name] = _jsonable(v)
    d["_parent_id"] = n.parent.id if n.parent is not None else None
    d["_local_best_id"] = n.local_best_node.id if n.local_best_node is not None else None
    d["_extra"] = {k: _jsonable(v) for k, v in vars(n).items()
                   if k not in names and isinstance(v, (bool, int, float, str, type(None)))}
    return d


def agent_state(agent, journal, elapsed_s: float, llm_calls_used: int) -> dict:
    ids = lambda ns: [x.id for x in ns]  # noqa: E731
    mem = getattr(agent, "global_memory", None)
    return {
        "version": VERSION, "saved_at": time.time(), "steps_done": len(journal) - 1,
        "nodes": [node_to_dict(n) for n in journal.nodes],
        "agent": {
            "next_branch_id": agent.next_branch_id,
            "branch_all_nodes": {str(b): ids(v) for b, v in agent.branch_all_nodes.items()},
            "branch_successful_nodes": {str(b): ids(v) for b, v in agent.branch_successful_nodes.items()},
            "branch_node_count": {str(b): c for b, c in agent.branch_node_count.items()},
            "top_candidates": ids(agent.top_candidates),
            "best_node": agent.best_node.id if agent.best_node is not None else None,
            "best_metric": agent.best_metric, "best_metric_history": list(agent.best_metric_history),
            "post_process_triggered": agent.post_process_triggered,
            "post_process_attempts": agent.post_process_attempts,
            "improve_attempts_count": agent.improve_attempts_count,
            "last_successful_improve_step": agent.last_successful_improve_step,
            "fusion_draft_count": agent.fusion_draft_count,
            "metric_maximize": agent.metric_maximize,
            "metric_maximize_reasoning": agent.metric_maximize_reasoning,
            "current_step": agent.current_step, "all_root": agent.all_root,
            "current_node_list": ids(agent.current_node_list),
        },
        "elapsed_s": elapsed_s, "llm_calls_used": llm_calls_used,
        "memory_records": len(mem.records) if mem is not None else None,
    }


def graph_view(state: dict) -> dict:
    nodes = [{"id": n["id"], "step": n["step"], "stage": n["stage"], "parent": n["_parent_id"],
              "metric": None if n["metric"] is None else n["metric"]["value"],
              "is_buggy": n["is_buggy"], "visits": n["visits"], "total_reward": n["total_reward"],
              "is_terminal": n["is_terminal"], "branch_id": n["branch_id"]} for n in state["nodes"]]
    return {"nodes": nodes, "edges": [[n["parent"], n["id"]] for n in nodes if n["parent"]]}


def _atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def save_checkpoint(run_dir: str | Path, agent, journal, elapsed_s: float, llm_calls_used: int) -> Path:
    d = Path(run_dir) / "checkpoint"
    d.mkdir(parents=True, exist_ok=True)
    st = agent_state(agent, journal, elapsed_s, llm_calls_used)
    _atomic(d / "state.json", json.dumps(st))
    _atomic(d / "graph.json", json.dumps(graph_view(st), indent=1))
    return d / "state.json"


def load_state(run_dir: str | Path) -> dict | None:
    p = Path(run_dir) / "checkpoint" / "state.json"
    if not p.exists():
        return None
    st = json.loads(p.read_text())
    if st.get("version") != VERSION:
        raise ValueError(f"unsupported checkpoint version {st.get('version')}")
    return st


def restore_agent(agent, journal, state: dict) -> None:
    """Rebuild journal and AgentSearch state from `state` into a freshly constructed agent."""
    from engine.search_node import SearchNode
    from utils.metric import MetricValue, WorstMetricValue

    nodes: dict[str, SearchNode] = {}
    order: list[SearchNode] = []
    for d in state["nodes"]:
        kw = {k: v for k, v in d.items() if not k.startswith("_") or k in ("_term_out", "_uct")}
        kw.pop("code")
        m = kw.pop("metric")
        if m is not None:
            kw["metric"] = WorstMetricValue() if m["worst"] else MetricValue(m["value"], maximize=m["maximize"])
        if kw.get("exc_stack"):
            kw["exc_stack"] = [tuple(x) for x in kw["exc_stack"]]
        node = SearchNode(code=d["code"], **kw)
        for k, v in d["_extra"].items():
            setattr(node, k, v)
        nodes[node.id] = node
        order.append(node)
    for d in state["nodes"]:
        n = nodes[d["id"]]
        if d["_parent_id"]:
            n.parent = nodes[d["_parent_id"]]
            n.parent.children.add(n)
        if d["_local_best_id"]:
            n.local_best_node = nodes[d["_local_best_id"]]
    for n in order:  # no in-flight children at a step boundary
        n.expected_child_count = len(n.children)
    journal.nodes = order
    agent.virtual_root = order[0]
    a = state["agent"]
    keep = set(nodes)
    flt = lambda ids: [nodes[i] for i in ids if i in keep]  # noqa: E731
    agent.branch_all_nodes = {int(b): flt(v) for b, v in a["branch_all_nodes"].items()}
    agent.branch_successful_nodes = {int(b): flt(v) for b, v in a["branch_successful_nodes"].items()}
    agent.branch_node_count = {int(b): c for b, c in a["branch_node_count"].items()}
    agent.next_branch_id = a["next_branch_id"]
    agent.top_candidates = flt(a["top_candidates"])
    agent.best_node = nodes.get(a["best_node"]) if a["best_node"] else None
    for k in ("best_metric", "best_metric_history", "post_process_triggered", "post_process_attempts",
              "improve_attempts_count", "last_successful_improve_step", "fusion_draft_count",
              "metric_maximize", "metric_maximize_reasoning", "current_step", "all_root"):
        setattr(agent, k, a[k])
    agent.current_node_list = flt(a["current_node_list"])
