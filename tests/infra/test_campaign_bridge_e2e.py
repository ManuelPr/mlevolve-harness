"""Exercise split planning, coder escalation and isolated parallel MLEvolve candidates."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

from infra.campaign.config import REPO
from infra.mlevolve_bridge import llm_backend as lb
from infra.mlevolve_bridge.synthetic_task import candidates, make_task


@unittest.skipUnless(importlib.util.find_spec("omegaconf") and shutil.which("bwrap"),
                     "requires MLEvolve environment and bwrap")
class DelegatedBridgeTest(unittest.TestCase):
    def test_parallel_candidates_score_after_coder_escalation(self):
        class Provider(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                model = request["model"]
                if model == "planner":
                    content = json.dumps({"plan": "Average output probabilities.", "difficulty": "simple"})
                elif model == "cheap":
                    content = "No valid code in this response."
                elif model == "fallback":
                    content = "Plan\n```python\n" + candidates.script("uniform")[1] + "\n```"
                else:
                    user = request["messages"][-1]["content"]
                    schema = json.loads(user.rsplit("Return one JSON object matching this schema:\n", 1)[1])
                    content = json.dumps(lb.fill_schema(schema))
                body = json.dumps({"model": model, "choices": [{"message": {"content": content}}],
                                   "usage": {"prompt_tokens": 17, "completion_tokens": 5}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        with tempfile.TemporaryDirectory(prefix="mlevolve-campaign-bridge-") as directory:
            root = Path(directory)
            task = make_task.build_task(root / "fixture")
            with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                endpoint = f"http://127.0.0.1:{server.server_port}/v1"
                models = {key: {"backend": "openai-local", "model": key, "endpoint": endpoint}
                          for key in ("planner", "cheap", "fallback", "reviewer")}
                profile = root / "profile.json"
                profile.write_text(json.dumps({
                    "extends": str(REPO / "infra/mlevolve.yaml"), "backend": "claude-cli",
                    "limits": {"steps": 2, "initial_drafts": 2, "parallel_workers": 2},
                    "delegation": {"models": models, "planner": "planner", "reviewer": "reviewer",
                                   "implementation": {"simple": ["cheap", "fallback"]}},
                }))
                try:
                    result = subprocess.run([sys.executable, "-m", "infra.mlevolve_bridge.engine_runner",
                        "--config", str(profile), "--run-id", "search", "--runs-root", str(root),
                        "--task-dir", task["task_dir"], "--evaluator-dir", task["evaluator_dir"]],
                        cwd=REPO, capture_output=True, text=True, timeout=90)
                finally:
                    server.shutdown()
                    thread.join()
            self.assertEqual(result.returncode, 0, result.stderr[-5000:])
            run = root / "search"
            nodes = [json.loads(line) for line in (run / "nodes.jsonl").read_text().splitlines()]
            self.assertEqual(len(nodes), 2)
            self.assertTrue(all(node["eval"]["ok"] for node in nodes), nodes)
            calls = [json.loads(line) for line in (run / "calls.jsonl").read_text().splitlines()]
            self.assertEqual([call["model"] for call in calls if call["role"] in ("coder", "planner")],
                             ["planner", "cheap", "fallback"] * 2)
            self.assertEqual(len(list(run.glob("*/workspace/candidate-workspaces/*"))), 2)
