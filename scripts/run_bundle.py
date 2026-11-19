"""Run a campaign search bundle with a trusted evaluator."""
import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def eval_cmd_builder(cfg: dict, bundle: Path):
    ev, sbx = cfg["evaluation"], cfg["sandbox"]
    script = Path(ev["eval_script"])
    script = script if script.is_absolute() else REPO / script
    py = ev.get("eval_python") or sys.executable
    extra = [str(x) for x in ev.get("eval_args", [])]
    if ev.get("pass_sandbox_options"):
        extra += ["--sandbox-python", sbx["python"]]
        for p in sbx["ro_prefixes"]:
            extra += ["--sandbox-ro-prefix", str(p)]

    def build(sub: Path, out: Path) -> list:
        return [py, "-I", str(script), "--eval-dir", str(bundle), "--submission", str(sub), "--out", str(out), *extra]
    return build


def main(argv=None) -> int:
    from infra.mlevolve_bridge import engine_runner as er
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--runs-root")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--focus-file", type=Path, help="append a campaign hypothesis to the search description")
    a = ap.parse_args(argv)
    cfg = er.load_config(a.config)
    bundle = Path(a.bundle).resolve()
    if not (bundle / "manifest.json").is_file() or not (bundle / "search" / "description.md").is_file():
        print("expected a bundle with manifest.json and search/description.md", file=sys.stderr)
        return 2
    backend = None
    if cfg["backend"] == "mock":
        from infra.mlevolve_bridge.synthetic_task.candidates import scripts
        backend = er.lb.MockBackend("default", scripts)
    task_dir = bundle / "search"
    if a.focus_file is not None:
        if not a.runs_root:
            ap.error("--focus-file requires --runs-root")
        run_dir = Path(a.runs_root).resolve() / a.run_id
        focused = run_dir / "focused-task"
        if not a.resume:
            shutil.copytree(task_dir, focused)
            with (focused / "description.md").open("a", encoding="utf-8") as out:
                out.write("\n\n## Experiment hypothesis and focus\n")
                out.write(a.focus_file.read_text(encoding="utf-8"))
        task_dir = focused
    run = er.BridgeRun(cfg, task_dir=str(task_dir), evaluator_dir=str(bundle), run_id=a.run_id, runs_root=a.runs_root,
                       backend=backend, resume=a.resume, eval_cmd_builder=eval_cmd_builder(cfg, bundle))
    print(json.dumps(run.run(a.steps), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
