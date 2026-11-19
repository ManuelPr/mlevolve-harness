"""Durable campaign state shared by CLI, MCP clients and the scheduler."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import stat
import tempfile
import time
import uuid

from . import config


SCHEMA = """
create table if not exists campaigns (
    id text primary key, project text not null, goal text not null, spec text not null,
    status text not null, created real not null, revision integer not null default 0,
    planned_revision integer not null default -1
);
create table if not exists jobs (
    id text primary key, campaign text not null references campaigns(id), role text not null,
    state text not null, payload text not null, result text, external_id text,
    created real not null, dispatch_time real
);
create index if not exists jobs_campaign on jobs(campaign, state);
create table if not exists events (
    seq integer primary key, campaign text not null references campaigns(id),
    ts real not null, kind text not null, data text not null
);
"""


def dump(data):
    return json.dumps(data, allow_nan=False, ensure_ascii=False)


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as out:
        temporary = out.name
        try:
            out.write(dump(data))
            out.flush()
            os.fsync(out.fileno())
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)


def event(db, campaign, kind, data):
    db.execute("insert into events(campaign,ts,kind,data) values (?,?,?,?)",
               (campaign, time.time(), kind, dump(data)))


def new_job(db, campaign, role, payload):
    job = uuid.uuid4().hex
    db.execute("insert into jobs values (?,?,?,?,?,null,null,?,null)",
               (job, campaign, role, "queued", dump(payload), time.time()))
    return job


def decoded(row):
    data = dict(row)
    for key in ("spec", "payload", "result", "data"):
        if key in data and data[key] is not None:
            data[key] = json.loads(data[key])
    return data


class Store:
    def __init__(self, root, artifacts=None):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.root.stat()
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o022:
            raise ValueError("campaign state directory must be owned by the operator and not writable by others")
        self.artifacts = Path(artifacts).expanduser().resolve() if artifacts else self.root / "jobs"

    @contextmanager
    def connect(self, *, write=False):
        db = sqlite3.connect(self.root / "campaigns.sqlite3", timeout=15)
        db.row_factory = sqlite3.Row
        try:
            db.execute("pragma foreign_keys=on")
            db.executescript(SCHEMA)
            if write:
                db.execute("begin immediate")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def start(self, registry, project, goal, request_id, routes=None):
        config.name(request_id)
        if not isinstance(goal, str) or not goal.strip() or len(goal) > 12000:
            raise ValueError("goal must contain between 1 and 12000 characters")
        spec = dict(registry["projects"][project])
        spec["models"] = registry.get("models", {})
        if routes is not None:
            config.validate_routes(routes, spec["models"])
            spec["routes"] = routes
        with self.connect(write=True) as db:
            previous = db.execute("select * from campaigns where id=?", (request_id,)).fetchone()
            if previous is not None:
                started = db.execute("select data from events where campaign=? and kind='started'",
                                     (request_id,)).fetchone()
                original = decoded(started)["data"]["config_sha256"]
                if original != config.fingerprint(spec) or previous["goal"] != goal or previous["project"] != project:
                    raise ValueError("request_id already belongs to a different campaign request")
                return {"campaign": request_id, "status": previous["status"], "existing": True}
            db.execute("insert into campaigns(id,project,goal,spec,status,created) values (?,?,?,?,?,?)",
                       (request_id, project, goal, dump(spec), "running", time.time()))
            event(db, request_id, "started", {"project": project, "config_sha256": config.fingerprint(spec)})
        return {"campaign": request_id, "status": "running", "existing": False}

    def list(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute(
                "select id,project,goal,status,created from campaigns order by created desc")]

    def status(self, campaign):
        with self.connect() as db:
            row = db.execute("select * from campaigns where id=?", (campaign,)).fetchone()
            if row is None:
                raise ValueError(f"unknown campaign {campaign}")
            result = decoded(row)
            spec = result.pop("spec")
            result.update(baseline=spec["baseline"], metric=spec["metric"], direction=spec["direction"],
                          max_experiments=spec["max_experiments"], routes=spec.get("routes"))
            result["jobs"] = [decoded(row) for row in db.execute(
                "select id,role,state,payload,result,external_id,created,dispatch_time "
                "from jobs where campaign=? order by created", (campaign,))]
            for job in result["jobs"]:
                job["payload"].pop("context", None)
                job["artifacts"] = str(self.artifacts / job["id"])
            result["events"] = [decoded(row) for row in reversed(db.execute(
                "select seq,ts,kind,data from events where campaign=? order by seq desc limit 80",
                (campaign,)).fetchall())]
            scored = [job for job in result["jobs"] if job["role"] == "experiment"
                      and job["state"] == "done" and job["result"].get("metric") is not None]
            choose = max if spec["direction"] == "maximize" else min
            result["best"] = choose(scored, key=lambda job: job["result"]["metric"], default=None)
            if result["best"] is not None and isinstance(spec["baseline"].get("metric"), (int, float)):
                result["delta_from_baseline"] = result["best"]["result"]["metric"] - spec["baseline"]["metric"]
            return result

    def control(self, campaign, action, message=None, routes=None):
        with self.connect(write=True) as db:
            row = db.execute("select * from campaigns where id=?", (campaign,)).fetchone()
            if row is None:
                raise ValueError(f"unknown campaign {campaign}")
            state = row["status"]
            if action == "pause" and state == "running":
                state = "paused"
            elif action == "resume" and state in ("running", "paused", "blocked"):
                if state != "running":
                    state = "running"
                    db.execute("update campaigns set revision=revision+1 where id=?", (campaign,))
            elif action == "steer" and state in ("running", "paused", "blocked"):
                if not message or len(message) > 12000:
                    raise ValueError("provide a steering message of at most 12000 characters")
                spec = decoded(row)["spec"]
                if routes is not None:
                    config.validate_routes(routes, spec["models"])
                    spec["routes"] = routes
                db.execute("update campaigns set spec=?,revision=revision+1 where id=?",
                           (dump(spec), campaign))
            else:
                raise ValueError(f"cannot {action} a campaign in state {state}")
            db.execute("update campaigns set status=? where id=?", (state, campaign))
            event(db, campaign, action, {"message": message, "routes": routes})
        return {"campaign": campaign, "status": state}
