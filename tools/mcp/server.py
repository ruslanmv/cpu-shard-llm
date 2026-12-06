#!/usr/bin/env python3
"""cpu-shard-llm MCP server: research results and Spaces operations as tools for Claude.

Standard library only. Two transports:

    python3 tools/mcp/server.py                     # stdio, for Claude Code (.mcp.json)
    MCP_TOKEN=... python3 tools/mcp/server.py --http 8765   # Streamable HTTP (JSON responses) at /mcp

Read-only tools answer from the repository's results/ and the public Hugging Face
Spaces API. Tools that change Spaces (configure, pause, matrix) print a plan and
change nothing unless called with apply=true, and in HTTP mode they are refused
unless MCP_ALLOW_APPLY=1. Secrets come only from the server's environment:
CPU_MESH_API_KEY (coordinator API), STAGE_KEY (deploy), HF_TOKEN (Hub API).
"""

import argparse
import hmac
import http.server
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import contextlib
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "pipeline"
LOGS = Path(os.environ.get("CPU_SHARD_LOG_DIR", "/tmp/cpu-shard-mcp"))
PROTOCOL = "2025-06-18"
OWNER = os.environ.get("CPU_SHARD_OWNER", "")
sys.path.insert(0, str(ROOT))

# Quality floor used by the research (docs/pipeline.md): against the fp32 pipeline on wikitext-2.
FLOOR = {"top1_agreement": 0.98, "mean_kl": 0.005}


def run(command, timeout=600):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    return (result.stdout + result.stderr).strip()


def owner_of(args):
    owner = args.get("owner") or OWNER
    if not owner:
        raise ValueError("pass owner or set CPU_SHARD_OWNER")
    return owner


def list_results(args):
    rows = []
    for path in sorted(RESULTS.glob("*.json")):
        d = json.loads(path.read_text())
        short = d.get("short") or {}
        rows.append({"file": path.name, "label": d.get("label") or d.get("tool") or "",
                     "decode_tok_s": short.get("decode_tok_s_median"),
                     "qa": f"{d['qa']['correct']}/{d['qa']['items']}" if isinstance(d.get("qa"), dict) else None})
    return json.dumps(rows, indent=1)


def read_result(args):
    path = (RESULTS / Path(args["file"]).name)
    if not path.exists():
        raise ValueError(f"no result {path.name}")
    text = path.read_text()
    return text if len(text) < 60000 else text[:60000] + "\n... (truncated)"


def report(args):
    return run([sys.executable, "-m", "pipeline.report", "--model", args.get("model", "qwen3-4b")])


def quality_check(args):
    lines = []
    for path in sorted(RESULTS.glob("quality-*.json")):
        d = json.loads(path.read_text())
        for r in d["rows"]:
            ok = r["top1_agreement"] >= FLOOR["top1_agreement"] and r["mean_kl"] <= FLOOR["mean_kl"]
            lines.append(f"{path.stem} {r['setting']}: ppl {r['perplexity']:.3f} top1 {r['top1_agreement']:.3f} "
                         f"KL {r['mean_kl']:.4f} -> {'meets' if ok else 'fails'} floor")
    return f"floor: top-1 >= {FLOOR['top1_agreement']}, KL <= {FLOOR['mean_kl']}\n" + "\n".join(lines)


def space_states(args):
    owner = owner_of(args)
    names = [f"cpu-shard-pipe-{i}" for i in range(4)] + ["cpu-shard-gpu-ref", "cpu-shard-stage-a", "cpu-shard-stage-b"]
    out = {}
    for name in names:
        try:
            with urllib.request.urlopen(f"https://huggingface.co/api/spaces/{owner}/{name}/runtime", timeout=30) as r:
                d = json.load(r)
            out[name] = {"stage": d.get("stage"), "hardware": (d.get("hardware") or {}).get("current")}
        except OSError as error:
            out[name] = {"error": str(error)[:120]}
    return json.dumps(out, indent=1)


def pipeline_status(args):
    return run([sys.executable, "tools/research/pipe.py", "status", "--owner", owner_of(args)], timeout=90)


def configure(args, http_mode):
    command = [sys.executable, "spaces/pipeline/deploy.py", "configure", "--owner", owner_of(args),
               "--model", args["model"], "--revision", args["revision"], "--ranges", args["ranges"],
               "--dtype", args.get("dtype", "f32"), "--wire", args.get("wire", "f32")]
    if args.get("quant"):
        command += ["--quant", args["quant"]]
    return run(command + apply_flag(args, http_mode))


def pause(args, http_mode):
    return run([sys.executable, "spaces/pipeline/deploy.py", "pause", "--owner", owner_of(args)]
               + apply_flag(args, http_mode))


def apply_flag(args, http_mode):
    if not args.get("apply"):
        return []
    if http_mode and os.environ.get("MCP_ALLOW_APPLY") != "1":
        raise PermissionError("changes are disabled over HTTP; set MCP_ALLOW_APPLY=1 on the server")
    return ["--apply"]


def start_matrix(args, http_mode):
    command = [sys.executable, "tools/research/pipe.py", "matrix", "--owner", owner_of(args),
               args.get("file", "tools/research/matrix/qwen3-4b.txt")]
    if not args.get("apply"):
        return run(command)
    apply_flag(args, http_mode)
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"matrix-{time.strftime('%Y%m%dT%H%M%S')}.log"
    subprocess.Popen(command + ["--apply"], cwd=ROOT, stdout=log.open("w"), stderr=subprocess.STDOUT,
                     start_new_session=True)
    return f"started; follow with tail_log path={log}. Pause the Spaces when it ends."


def tail_log(args):
    path = Path(args["path"]).resolve()
    if LOGS.resolve() not in path.parents:
        raise ValueError(f"logs live under {LOGS}")
    lines = path.read_text().splitlines()
    return "\n".join(lines[-int(args.get("lines", 40)):])


def unit_tests(args):
    return run([sys.executable, "-m", "unittest", "pipeline.test_pipeline", "transport.test_transport"], timeout=900)[-3000:]


def obj(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required)}


S = {"type": "string"}
B = {"type": "boolean", "description": "make the change; without it the tool prints the plan only"}
OWNER_P = {"owner": {"type": "string", "description": "Hugging Face account that owns the Spaces"}}
TOOLS = {
    "list_results": ("List benchmark and quality result files with decode rate and QA score.", obj({}), list_results, False),
    "read_result": ("Return one result JSON from results/pipeline.", obj({"file": S}, ["file"]), read_result, False),
    "report": ("Markdown tables: speed, memory, QA, greedy agreement with the GPU reference, per-stage time, quality.",
               obj({"model": {"type": "string", "description": "result tag, e.g. qwen3-4b or qwen3-0.6b"}}), report, False),
    "quality_check": ("Check every quantization setting against the quality floor.", obj({}), quality_check, False),
    "space_states": ("Runtime state of the pipeline, GPU reference, and transport Spaces.", obj(OWNER_P), space_states, False),
    "pipeline_status": ("Live /v1/pipeline of the Spaces chain: layers, settings, memory per stage (needs CPU_MESH_API_KEY).",
                        obj(OWNER_P), pipeline_status, False),
    "configure": ("Set the model, layer layout, dtype, and quantization on the pipeline Spaces (restarts them).",
                  obj({**OWNER_P, "model": S, "revision": S, "ranges": {"type": "string", "description": "e.g. 0-11,11-22,22-33,33-36"},
                       "dtype": S, "quant": S, "wire": S, "apply": B}, ["model", "revision", "ranges"]), configure, True),
    "pause": ("Pause the four pipeline Spaces.", obj({**OWNER_P, "apply": B}), pause, True),
    "start_matrix": ("Run a benchmark matrix file in the background (configure, verify settings, benchmark each line).",
                     obj({**OWNER_P, "file": S, "apply": B}), start_matrix, True),
    "tail_log": ("Last lines of a background matrix log.", obj({"path": S, "lines": {"type": "integer"}}, ["path"]), tail_log, False),
    "unit_tests": ("Run the pipeline and transport unit tests.", obj({}), unit_tests, False),
}


def handle(message, http_mode=False):
    method, ident = message.get("method"), message.get("id")
    if ident is None:
        return None  # notification
    try:
        if method == "initialize":
            version = (message.get("params") or {}).get("protocolVersion") or PROTOCOL
            result = {"protocolVersion": version, "capabilities": {"tools": {"listChanged": False}},
                      "serverInfo": {"name": "cpu-shard-llm", "version": "0.1.0"},
                      "instructions": "Research tools for one model split across CPU Spaces. Read docs/pipeline.md "
                                      "for the method. Pause Spaces after live runs."}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": [{"name": n, "description": d, "inputSchema": s,
                                 "annotations": {"readOnlyHint": not changes, "destructiveHint": False}}
                                for n, (d, s, _, changes) in TOOLS.items()]}
        elif method == "tools/call":
            params = message.get("params") or {}
            name, args = params.get("name"), params.get("arguments") or {}
            if name not in TOOLS:
                raise KeyError(f"unknown tool {name}")
            _, _, fn, changes = TOOLS[name]
            try:
                text = fn(args, http_mode) if changes else fn(args)
                result = {"content": [{"type": "text", "text": text}], "isError": False}
            except Exception as error:  # noqa: BLE001 - reported to the model as a tool error
                result = {"content": [{"type": "text", "text": f"{type(error).__name__}: {error}"}], "isError": True}
        else:
            return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": f"method not found: {method}"}}
        return {"jsonrpc": "2.0", "id": ident, "result": result}
    except Exception as error:  # noqa: BLE001
        return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32603, "message": str(error)}}


def serve_stdio():
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except ValueError:
            print(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}), flush=True)
            continue
        with contextlib.redirect_stdout(io.StringIO()):  # keep stdout for protocol messages only
            reply = handle(message)
        if reply is not None:
            print(json.dumps(reply), flush=True)


class HttpHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        token = os.environ.get("MCP_TOKEN", "")
        given = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        if self.path.rstrip("/") != "/mcp":
            return self._send(404, {"error": "not found"})
        if not token or not hmac.compare_digest(given, token):
            return self._send(401, {"error": "unauthorized"})
        try:
            message = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except ValueError:
            return self._send(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
        reply = handle(message, http_mode=True)
        if reply is None:
            self.send_response(202)
            self.end_headers()
            return None
        return self._send(200, reply)

    def do_GET(self):
        self.send_response(405)
        self.send_header("Allow", "POST")
        self.end_headers()

    def _send(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--http", type=int, help="serve Streamable HTTP on this port instead of stdio")
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args(argv)
    if args.http is None:
        serve_stdio()
        return 0
    if len(os.environ.get("MCP_TOKEN", "")) < 24:
        parser.error("set MCP_TOKEN (24+ characters) for HTTP mode")
    http.server.ThreadingHTTPServer((args.host, args.http), HttpHandler).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
