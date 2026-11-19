"""Local MCP stdio transport. The detached coordinator owns all long-running work."""
import json
import sys

import jsonschema

STRING = {"type": "string", "minLength": 1}
ROUTES = {
    "type": "object", "additionalProperties": False,
    "required": ["strategy", "planner", "reviewer", "implementation"],
    "properties": {
        "strategy": STRING, "planner": STRING, "reviewer": STRING,
        "implementation": {"type": "object", "additionalProperties": False,
                           "required": ["simple", "intermediate", "complex"],
                           "properties": {tier: {"type": "array", "items": STRING, "minItems": 1}
                                          for tier in ("simple", "intermediate", "complex")}},
    },
}


def tool(name, description, required=(), **properties):
    return {"name": name, "description": description,
            "inputSchema": {"type": "object", "properties": properties, "required": list(required),
                            "additionalProperties": False}}


TOOLS = {entry["name"]: entry for entry in [
    tool("projects", "List registered ML projects, experiment limits and available model executors."),
    tool("list", "Find campaign IDs across sessions and clients."),
    tool("start", "Start a registered ML campaign asynchronously. Reuse the request ID when retrying.",
         ("project", "goal", "request_id"), project=STRING, goal=STRING, request_id=STRING, routes=ROUTES),
    tool("status", "Read experiments, reasoning, metrics and live jobs for a campaign.",
         ("campaign",), campaign=STRING),
    tool("pause", "Pause new work. Running jobs finish and their results are recorded.",
         ("campaign",), campaign=STRING),
    tool("resume", "Resume a paused campaign, restart its coordinator or retry after resolving a blocker.",
         ("campaign",), campaign=STRING),
    tool("steer", "Record a new direction and optionally replace model routing for future work.",
         ("campaign", "message"), campaign=STRING, message=STRING, routes=ROUTES),
]}


class ProtocolError(Exception):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def handle(api, method, params):
    if method == "initialize":
        supported = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25", "2026-07-28")
        version = params.get("protocolVersion")
        return {"protocolVersion": version if version in supported else "2025-11-25",
                "capabilities": {"tools": {}}, "serverInfo": {"name": "mlevolve-campaign", "version": "1.0.0"}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": list(TOOLS.values())}
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments", {})
        if not isinstance(name, str) or name not in TOOLS:
            raise ProtocolError(-32602, "unknown campaign tool")
        try:
            jsonschema.validate(arguments, TOOLS[name]["inputSchema"])
        except jsonschema.ValidationError as exc:
            raise ProtocolError(-32602, exc.message) from exc
        try:
            result = getattr(api, name)(**arguments)
            return {"structuredContent": result,
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]}
        except (ValueError, KeyError, OSError) as exc:
            return {"isError": True, "content": [{"type": "text", "text": str(exc)}]}
    raise ProtocolError(-32601, "method not found")


def serve(api, stdin=None, stdout=None):
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    for line in stdin:
        request_id = None
        try:
            message = json.loads(line)
            if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
                raise ProtocolError(-32600, "invalid JSON-RPC request")
            if "id" not in message:
                continue
            request_id = message["id"]
            params = message.get("params", {})
            if not isinstance(params, dict):
                raise ProtocolError(-32602, "params must be an object")
            reply = {"result": handle(api, message["method"], params)}
        except json.JSONDecodeError:
            reply = {"error": {"code": -32700, "message": "invalid JSON"}}
        except ProtocolError as exc:
            reply = {"error": {"code": exc.code, "message": str(exc)}}
        except Exception as exc:
            print(f"campaign MCP: {exc}", file=sys.stderr)
            reply = {"error": {"code": -32603, "message": "internal campaign error"}}
        print(json.dumps({"jsonrpc": "2.0", "id": request_id, **reply}, ensure_ascii=False), file=stdout, flush=True)
