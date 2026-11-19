"""The same campaign operations power both client integrations and the CLI."""
from . import config
from .scheduler import ensure_service


class CampaignAPI:
    def __init__(self, store, registry_path, autostart=True):
        self.store = store
        self.registry_path = registry_path
        self.autostart = autostart

    def registry(self):
        return config.load(self.registry_path)

    def projects(self):
        registry = self.registry()
        return {"projects": {key: {field: project[field] for field in ("baseline", "metric", "direction",
                "parallel", "max_experiments")} for key, project in registry["projects"].items()},
                "executors": {key: {field: model[field] for field in ("model", "backend")}
                              for key, model in registry.get("models", {}).items()}}

    def start(self, project, goal, request_id, routes=None):
        result = self.store.start(self.registry(), project, goal, request_id, routes)
        if self.autostart and result["status"] == "running":
            ensure_service(self.store)
        return result

    def list(self):
        return {"campaigns": self.store.list()}

    def status(self, campaign):
        return self.store.status(campaign)

    def pause(self, campaign):
        return self.store.control(campaign, "pause")

    def resume(self, campaign):
        result = self.store.control(campaign, "resume")
        if self.autostart:
            ensure_service(self.store)
        return result

    def steer(self, campaign, message, routes=None):
        result = self.store.control(campaign, "steer", message, routes)
        if self.autostart and result["status"] == "running":
            ensure_service(self.store)
        return result
