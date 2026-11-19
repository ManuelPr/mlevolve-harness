"""Load the operator's project registry. Planning results cannot add commands or models."""
import hashlib
import json
from pathlib import Path
import re

from ..executor_catalog import DIFFICULTIES, validate_catalog

REPO = Path(__file__).resolve().parents[2]
NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}\Z")


def name(value):
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise ValueError("expected an identifier of at most 64 letters, digits, underscores or dashes")
    return value


def positive(key, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{key} must be a positive integer")
    return value


def load(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    if config.get("version") != 1:
        raise ValueError("unsupported campaign registry version")
    validate_catalog(config.get("models", {}))
    pools = {}
    for model_id, model in config.get("models", {}).items():
        name(model_id)
        pool = model.get("pool", model_id)
        capacity = model.get("concurrency", 1)
        if pools.setdefault(pool, capacity) != capacity:
            raise ValueError(f"inconsistent concurrency for executor pool {pool}")
    for project_id, project in config["projects"].items():
        name(project_id)
        if project.get("direction") not in ("maximize", "minimize"):
            raise ValueError(f"{project_id}: declare metric direction")
        if not project["experiments"]:
            raise ValueError(f"{project_id}: register at least one experiment")
        for key in ("parallel", "max_experiments", "strategy_timeout_s"):
            positive(key, project[key])
        for experiment_id, spec in project["experiments"].items():
            name(experiment_id)
            positive("timeout_s", spec["timeout_s"])
            requires = spec.get("requires", [])
            if not isinstance(requires, list) or any(key not in project["experiments"] for key in requires):
                raise ValueError(f"{experiment_id}: unknown required experiment")
            kind = spec["kind"]
            if kind == "mlevolve":
                for key in ("profile", "bundle"):
                    spec[key] = str((path.parent / spec[key]).resolve())
                positive("steps", spec["steps"])
                if "parallel_nodes" in spec:
                    positive("parallel_nodes", spec["parallel_nodes"])
            elif kind in ("command", "slurm"):
                spec["cwd"] = str((path.parent / spec.get("cwd", ".")).resolve())
                if not spec["argv"] or any(not isinstance(v, str) for v in spec["argv"]):
                    raise ValueError("command needs a nonempty argv array")
                if kind == "slurm":
                    allowed = {"partition", "account", "qos", "cpus-per-task", "mem", "gres", "gpus", "time", "constraint"}
                    if set(spec["resources"]) - allowed:
                        raise ValueError("unsupported Slurm resource option")
            else:
                raise ValueError(f"unsupported experiment type {kind}")
        pending = dict(project["experiments"])
        while pending:
            ready = [key for key, spec in pending.items() if not set(spec.get("requires", [])) & pending.keys()]
            if not ready:
                raise ValueError(f"{project_id}: experiment dependencies contain a cycle")
            for key in ready:
                del pending[key]
        if project.get("strategy") != "demo":
            validate_routes(project["routes"], config["models"])
    return config


def validate_routes(routes, models):
    selected = [routes["strategy"], routes["planner"], routes["reviewer"]]
    if set(routes["implementation"]) != set(DIFFICULTIES):
        raise ValueError("configure all three implementation tiers")
    for candidates in routes["implementation"].values():
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("each tier needs an ordered list of allowed executors")
        selected.extend(candidates)
    if any(model not in models for model in selected):
        raise ValueError("routing references an unregistered executor")


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
