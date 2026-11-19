"""Build a synthetic search bundle with evaluator labels in a separate directory."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infra.mlevolve_bridge.synthetic_task.candidates import script
from infra.mlevolve_bridge.synthetic_task.make_task import build_task

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    args.bundle.mkdir(parents=True)
    build_task(args.bundle)
    (args.bundle / "task").rename(args.bundle / "search")
    (args.bundle / "search/reference_policy.py").write_text(script("uniform")[1])
    (args.bundle / "manifest.json").write_text((args.bundle / "evaluator/meta.json").read_text())
