"""Resolve provider routes for the search bridge."""
import os
import yaml

INFRA = os.path.dirname(os.path.abspath(__file__))
ROUTING_PATH = os.path.join(INFRA, "routing.yaml")
WORKERS_PATH = os.path.join(INFRA, "workers.yaml")


def load_routing(path: str = ROUTING_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        r = yaml.safe_load(fh)
    if not isinstance(r, dict) or r.get("version") != 1 or not r.get("routes"):
        raise ValueError("routing.yaml: bad format")
    for name, route in r["routes"].items():
        be = route.get("backend")
        if be == "claude-subagent" and not route.get("agent"):
            raise ValueError(f"route {name}: missing agent")
        if be == "codex" and route.get("mode") not in ("read-only", "workspace-write"):
            raise ValueError(f"route {name}: bad codex mode")
        if be not in ("claude-subagent", "codex"):
            raise ValueError(f"route {name}: unknown backend")
    for kind, name in (r.get("defaults") or {}).items():
        if name not in r["routes"]:
            raise ValueError(f"default {kind} -> unknown route {name}")
    return r


def resolve_route(name_or_kind: str, routing: dict | None = None) -> dict:
    r = routing or load_routing()
    name = name_or_kind if name_or_kind in r["routes"] else (r.get("defaults") or {}).get(name_or_kind)
    if name is None:
        raise KeyError(f"unknown route or task kind: {name_or_kind}")
    route = r["routes"][name]
    if route.get("backend") == "codex" and (r.get("codex") or {}).get("enabled") is not True:
        raise ValueError(f"route {name}: codex backend disabled by routing.yaml")
    return {"route": name, **route}


def _worker_model_alias(agent: str, workers_path: str = WORKERS_PATH) -> str:
    with open(workers_path, encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)
    return spec["workers"][agent]["model"]
