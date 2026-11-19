"""Command line for managing shared research campaigns."""
import argparse
import json
import os
from pathlib import Path
import sys

from .config import REPO
from .interface import CampaignAPI
from .scheduler import Scheduler
from .store import Store


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ntlcampaign")
    default_state = f"/var/tmp/mlevolve-campaign-{os.getuid()}"
    parser.add_argument("--state", default=os.environ.get("MLEVOLVE_CAMPAIGN_STATE", default_state))
    parser.add_argument("--artifacts", default=os.environ.get("MLEVOLVE_CAMPAIGN_ARTIFACTS"))
    parser.add_argument("--registry", default=os.environ.get("MLEVOLVE_CAMPAIGN_REGISTRY",
                        str(REPO / "infra/campaign_projects.json")))
    sub = parser.add_subparsers(dest="method", required=True)
    for method in ("projects", "list", "mcp", "tick"):
        sub.add_parser(method)
    daemon = sub.add_parser("serve")
    daemon.add_argument("--interval", type=float, default=1)
    start = sub.add_parser("start")
    start.add_argument("project")
    start.add_argument("request_id")
    start.add_argument("goal")
    start.add_argument("--routes", type=Path)
    start.add_argument("--no-autostart", action="store_true")
    for method in ("status", "pause", "resume", "steer"):
        command = sub.add_parser(method)
        command.add_argument("campaign")
        if method == "steer":
            command.add_argument("message")
            command.add_argument("--routes", type=Path)
    args = vars(parser.parse_args(argv))
    try:
        method = args.pop("method")
        state, artifacts = args.pop("state"), args.pop("artifacts")
        if artifacts is None and state == default_state:
            artifacts = REPO / "outputs/campaign-jobs"
        store = Store(state, artifacts)
        api = CampaignAPI(store, args.pop("registry"), not args.pop("no_autostart", False))
        if method == "mcp":
            from .mcp import serve
            serve(api)
        elif method in ("serve", "tick"):
            interval = args.get("interval", 1)
            if interval <= 0:
                parser.error("--interval must be positive")
            Scheduler(store).serve(interval, once=method == "tick")
        else:
            if args.get("routes") is not None:
                args["routes"] = json.loads(args["routes"].read_text())
            print(json.dumps(getattr(api, method)(**args), indent=2, ensure_ascii=False))
    except (ValueError, KeyError, OSError) as exc:
        print(f"ntlcampaign: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
