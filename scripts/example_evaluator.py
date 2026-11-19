"""Score the synthetic example with labels unavailable to candidate processes."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infra.mlevolve_bridge.synthetic_task.frozen_eval import evaluate

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(str(args.eval_dir / "evaluator"), args.submission)
    args.out.write_text(json.dumps(result))
