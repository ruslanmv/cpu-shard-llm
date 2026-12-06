#!/usr/bin/env python3
"""Run one pipeline stage, or stage 0 with the OpenAI-compatible API.

    python3 -m pipeline.serve stage        # stages 1..N-1: signed /v1/forward
    python3 -m pipeline.serve coordinator  # stage 0: /v1/models, /v1/chat/completions

Stage weights come from STAGE_DIR, or from STAGE_REPO (a Hub repository made
by pipeline.split, downloaded at start) with STAGE_INDEX and STAGE_REPO_REVISION.
"""

import argparse
import hmac
import http.server
import itertools
import json
import logging
import os
from pathlib import Path
import socket
import threading
import time
import uuid

import torch

from pipeline.runtime import Coordinator, ReplayMismatch, SessionLost, StageRuntime, StageUnavailable
from pipeline.runtime_stage import load_from_hub, load_stage
from transport.server import Config, RouteError, serve as serve_transport

LOG = logging.getLogger("pipeline")


def stage_dir(env):
    if env.get("STAGE_DIR"):
        return Path(env["STAGE_DIR"])
    from huggingface_hub import snapshot_download
    index = env["STAGE_INDEX"]
    root = snapshot_download(env["STAGE_REPO"], revision=env.get("STAGE_REPO_REVISION"),
                             allow_patterns=[f"stage-{index}/*", "tokenizer/*"])
    return Path(root) / f"stage-{index}"


def build_runtime(env):
    threads = int(env.get("STAGE_THREADS") or env.get("CPU_CORES") or os.cpu_count())
    torch.set_num_threads(threads)
    started = time.perf_counter()
    dtype, quant = env.get("STAGE_DTYPE", "f32"), env.get("STAGE_QUANT") or None
    if env.get("STAGE_SOURCE_REPO"):
        from huggingface_hub import snapshot_download
        repo, revision = env["STAGE_SOURCE_REPO"], env["STAGE_SOURCE_REVISION"]
        stage, manifest = load_from_hub(repo, revision, env["STAGE_RANGES"], int(env["STAGE_INDEX"]), dtype, quant)
        directory = Path(snapshot_download(repo, revision=revision, allow_patterns=[
            "tokenizer*", "vocab.json", "merges.txt", "special_tokens_map.json", "config.json",
            "generation_config.json", "chat_template.jinja"])) if int(env["STAGE_INDEX"]) == 0 else None
    else:
        directory = stage_dir(env)
        stage, manifest = load_stage(directory, dtype, quant)
    LOG.info("stage %s/%s layers %s-%s loaded in %.1fs, threads=%d dtype=%s quant=%s",
             manifest["stage"], manifest["stages"], manifest["start"], manifest["end"],
             time.perf_counter() - started, threads, dtype, quant)
    runtime = StageRuntime(
        stage, manifest, next_url=env.get("STAGE_NEXT_URL"),
        next_key=(env.get("STAGE_NEXT_KEY") or env.get("STAGE_KEY", "")).encode(),
        next_cafile=env.get("STAGE_NEXT_CAFILE"), next_timeout=float(env.get("STAGE_NEXT_TIMEOUT", 120)),
        next_hf_token=env.get("STAGE_NEXT_HF_TOKEN"), max_sessions=int(env.get("STAGE_MAX_SESSIONS", 16)),
        wire_dtype=env.get("STAGE_WIRE_DTYPE", "f32"))
    runtime.settings = {"dtype": dtype, "quant": quant, "threads": threads,
                        "wire": env.get("STAGE_WIRE_DTYPE", "f32"), "load_s": round(time.perf_counter() - started, 1)}
    return runtime, directory


class Text:
    """Incremental detokenizer that holds back incomplete UTF-8 sequences."""

    def __init__(self, tokenizer):
        self.tokenizer, self.tokens, self.sent = tokenizer, [], 0

    def push(self, token):
        self.tokens.append(token)
        text = self.tokenizer.decode(self.tokens, skip_special_tokens=True)
        if text.endswith("�"):
            return ""
        new, self.sent = text[self.sent:], len(text)
        return new


def error_body(error):
    """HTTP status and OpenAI-style error object for a failed generation."""
    message = str(error)[:300]
    if isinstance(error, (StageUnavailable, SessionLost)):
        if not message.startswith("pipeline unavailable"):
            message = f"pipeline unavailable: {message}"
        return 503, {"message": message, "type": "pipeline_unavailable"}
    if isinstance(error, ReplayMismatch):
        return 502, {"message": f"pipeline state could not be restored exactly: {message}",
                     "type": "pipeline_inconsistent"}
    if isinstance(error, RouteError) and 400 <= error.status < 600:
        return error.status, {"message": message, "type": "pipeline_error"}
    return 502, {"message": message, "type": "pipeline_error"}


class Api:
    def __init__(self, coordinator, tokenizer, alias, api_key, expected_stages, max_tokens=1024):
        self.coordinator, self.tokenizer, self.alias = coordinator, tokenizer, alias
        self.api_key = api_key
        self.expected_stages = expected_stages
        self.max_tokens = max_tokens
        self.draft, self.spec_k, self.spec_default = None, 4, False
        self.ready_cache = (0.0, False, None)
        self.stop_ids = {t for t in (tokenizer.eos_token_id, tokenizer.pad_token_id) if t is not None}
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end != tokenizer.unk_token_id:
            self.stop_ids.add(im_end)

    def readiness(self):
        checked, ready, detail = self.ready_cache
        if time.monotonic() - checked < 5:
            return ready, detail
        try:
            chain = self.coordinator.runtime.chain()
            revisions = {entry["revision"] for entry in chain}
            ready = len(chain) == self.expected_stages and len(revisions) == 1
            detail = {"stages": chain}
        except (RouteError, OSError, Exception) as error:  # noqa: BLE001
            ready, detail = False, {"error": str(error)[:300]}
        self.ready_cache = (time.monotonic(), ready, detail)
        return ready, detail


class ApiHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "cpu-shard-pipeline/1"
    sys_version = ""

    def log_message(self, fmt, *args):
        LOG.info("%s %s", self.address_string(), fmt % args)

    def _json(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, error):
        status, body = error_body(error)
        data = json.dumps({"error": body}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if status == 503:
            self.send_header("Retry-After", "30")
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self):
        api = self.server.api
        supplied = self.headers.get("Authorization", "")
        if hmac.compare_digest(supplied.encode(), f"Bearer {api.api_key}".encode()):
            return True
        self._json(401, {"error": {"message": "invalid API key", "type": "authentication_error"}})
        return False

    def do_GET(self):
        api = self.server.api
        if self.path in ("/health", "/healthz"):
            ready, detail = api.readiness()
            return self._json(200 if ready else 503, {"status": "ok" if ready else "unavailable"})
        if self.path == "/v1/models":
            if not self._authorized():
                return
            return self._json(200, {"object": "list", "data": [
                {"id": api.alias, "object": "model", "created": 0, "owned_by": "cpu-shard-llm"}]})
        if self.path == "/v1/pipeline":
            if not self._authorized():
                return
            ready, detail = api.readiness()
            return self._json(200, {"ready": ready, **(detail or {}), "replays": api.coordinator.replays})
        self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        api = self.server.api
        if self.path != "/v1/chat/completions":
            return self._json(404, {"error": {"message": "not found"}})
        if not self._authorized():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(length))
            messages = request["messages"]
        except (ValueError, KeyError, TypeError):
            return self._json(400, {"error": {"message": "invalid request body", "type": "invalid_request_error"}})
        if request.get("model") not in (None, api.alias):
            return self._json(404, {"error": {"message": f"unknown model {request.get('model')!r}"}})
        max_tokens = min(int(request.get("max_tokens") or request.get("max_completion_tokens") or 256),
                         api.max_tokens)
        options = {"temperature": float(request.get("temperature") or 0), "top_p": float(request.get("top_p") or 1),
                   "seed": int(request.get("seed") or 0)}
        template_kwargs = request.get("chat_template_kwargs") or {}
        prompt = api.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                   return_dict=True, **template_kwargs)["input_ids"]
        if prompt and isinstance(prompt[0], list):
            prompt = prompt[0]
        prompt = [int(t) for t in prompt]
        stops = request.get("stop") or []
        stops = [stops] if isinstance(stops, str) else list(stops)
        stream = bool(request.get("stream"))
        include_usage = bool((request.get("stream_options") or {}).get("include_usage"))
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        text, pieces, finish = Text(api.tokenizer), [], "length"
        token_ids = []
        steps = []
        started = time.perf_counter()
        first_token_at = None

        def chunk(delta, finish_reason=None, usage=None, stats=None):
            body = {"id": completion_id, "object": "chat.completion.chunk", "created": created,
                    "model": api.alias, "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}
            if usage is not None:
                body["choices"], body["usage"] = [], usage
            if stats is not None:
                body["cpu_shard"] = stats
            self.wfile.write(f"data: {json.dumps(body)}\n\n".encode())
            self.wfile.flush()

        generated = 0
        extra = request.get("cpu_shard") or {}
        spec_stats = {}
        # Speculative decoding is opt-in (STAGE_SPEC_DEFAULT=on or cpu_shard.speculative=true)
        # until the dropped connections seen in live speculative runs are explained.
        use_draft = (api.draft is not None and options["temperature"] == 0
                     and bool(extra.get("speculative", api.spec_default)))
        if use_draft:
            tokens_iter = api.coordinator.speculate(prompt, max_tokens, api.draft, k=int(extra.get("k", api.spec_k)),
                                                    stop=api.stop_ids, on_step=steps.append, stats=spec_stats)
        else:
            tokens_iter = api.coordinator.generate(prompt, max_tokens, options, stop=api.stop_ids,
                                                   on_step=steps.append)
        # Produce the first token before answering: a failure up to here is a plain HTTP
        # error, so a client never sees a 200 stream that carries no output.
        try:
            first = next(tokens_iter, None)
        except Exception as error:  # noqa: BLE001
            LOG.warning("generation failed before the first token: %s", error)
            return self._error(error)
        first_token_at = time.perf_counter()
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            chunk({"role": "assistant", "content": ""})
        try:
            for token in itertools.chain([] if first is None else [first], tokens_iter):
                if token in api.stop_ids:
                    finish = "stop"
                    break
                generated += 1
                token_ids.append(token)
                piece = text.push(token)
                joined = "".join(pieces) + piece
                hit = next((s for s in stops if s in joined), None)
                if hit:
                    piece = joined[:joined.index(hit)][len("".join(pieces)):]
                    finish = "stop"
                if piece:
                    pieces.append(piece)
                    if stream:
                        chunk({"content": piece})
                if hit:
                    break
        except Exception as error:  # noqa: BLE001
            LOG.warning("generation failed: %s", error)
            if stream:
                # An interrupted stream must read as a failed request: no [DONE].
                self.wfile.write(f"data: {json.dumps({'error': error_body(error)[1]})}\n\n".encode())
                return
            return self._error(error)
        done = time.perf_counter()
        usage = {"prompt_tokens": len(prompt), "completion_tokens": generated,
                 "total_tokens": len(prompt) + generated}
        stats = summarize(steps, started, first_token_at, done, len(prompt))
        stats["completion_token_ids"] = token_ids
        if use_draft:
            stats["speculative"] = {**spec_stats, "k": int(extra.get("k", api.spec_k)),
                                    "decode_tok_s": round(max(generated - 1, 0) / max(done - (first_token_at or done), 1e-9), 3)}
        if stream:
            chunk({}, finish)
            if include_usage:
                chunk(None, usage=usage, stats=stats)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            LOG.info("stats %s", json.dumps(stats))
            return
        self._json(200, {"id": completion_id, "object": "chat.completion", "created": created, "model": api.alias,
                         "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(pieces)},
                                      "finish_reason": finish}],
                         "usage": usage, "cpu_shard": stats})


def summarize(steps, started, first_token_at, done, prompt_tokens):
    """Timing summary: TTFT, decode rate, and mean per-stage times for decode steps."""
    stats = {"ttft_ms": round(((first_token_at or done) - started) * 1000, 2), "steps": len(steps)}
    decode = steps[1:]
    if decode and first_token_at:
        stats["decode_tok_s"] = round(len(decode) / max(done - first_token_at, 1e-9), 3)
        per_stage = {}
        for step in decode:
            for timing in step["timings"]:
                entry = per_stage.setdefault(timing["stage"], {"compute_ms": 0.0, "next_ms": 0.0})
                entry["compute_ms"] += timing["compute_ms"]
                entry["next_ms"] += timing.get("next_ms", 0.0)
        stats["decode_per_stage_ms"] = {
            stage: {k: round(v / len(decode), 3) for k, v in entry.items()} for stage, entry in per_stage.items()}
        stats["kv_bytes"] = {t["stage"]: t["kv_bytes"] for t in decode[-1]["timings"]}
    if steps:
        # Sum every prefill chunk, not only the last one.
        prefill = {}
        for timings in steps[0].get("prefill_chunks") or [steps[0]["timings"]]:
            for t in timings:
                prefill[t["stage"]] = round(prefill.get(t["stage"], 0.0) + t["compute_ms"], 3)
        stats["prefill_per_stage_ms"] = prefill
        stats["prefill_chunks"] = len(steps[0].get("prefill_chunks") or [1])
        stats["prompt_tokens"] = prompt_tokens
    return stats


class ApiServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, api):
        self.api = api
        super().__init__(address, ApiHandler)

    def get_request(self):
        sock, address = super().get_request()
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return sock, address


def tokenizer_dir(directory, env):
    for candidate in (env.get("STAGE_TOKENIZER"), directory / "tokenizer", directory.parent / "tokenizer", directory):
        if candidate and (Path(candidate) / "tokenizer_config.json").exists():
            return Path(candidate)
    raise FileNotFoundError("tokenizer files not found; set STAGE_TOKENIZER")


def run_llamacpp(env, host, port):
    """Single-node llama.cpp reference: one GGUF file from a pinned Hub revision."""
    from huggingface_hub import hf_hub_download
    model = hf_hub_download(env["LLAMACPP_REPO"], env["LLAMACPP_FILE"], revision=env["LLAMACPP_REVISION"])
    threads = env.get("STAGE_THREADS") or env.get("CPU_CORES") or "2"
    command = [os.path.join(env.get("LLAMACPP_BIN", "/opt/llama"), "llama-server"), "-m", model,
               "--host", host, "--port", str(port), "-t", threads, "-tb", threads,
               "-c", env.get("LLAMACPP_CONTEXT", "4096"), "--alias", env.get("CPU_MESH_MODEL_ALIAS", "cpu-mesh"),
               "--api-key", env["CPU_MESH_API_KEY"], "--no-webui", "-np", env.get("LLAMACPP_PARALLEL", "4")]
    LOG.info("llama.cpp reference: %s", " ".join(c if c != env["CPU_MESH_API_KEY"] else "***" for c in command))
    os.execv(command[0], command)


def main(argv=None, env=os.environ):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("role", choices=("stage", "coordinator", "llamacpp"))
    parser.add_argument("--host", default=env.get("STAGE_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(env.get("PORT", 7860)))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.role == "llamacpp":
        return run_llamacpp(env, args.host, args.port)
    runtime, directory = build_runtime(env)
    if args.role == "stage":
        if runtime.first:
            parser.error("stage 0 runs as the coordinator")
        server = serve_transport(Config.from_env(env), args.host, args.port,
                                 env.get("STAGE_TLS_CERT"), env.get("STAGE_TLS_KEY"), routes=runtime.routes())
        LOG.info("stage %d serving /v1/forward on %d", runtime.index, args.port)
    else:
        if not runtime.first:
            parser.error("the coordinator must load stage 0")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir(directory, env))
        api_key = env.get("CPU_MESH_API_KEY", "")
        if len(api_key) < 16:
            parser.error("CPU_MESH_API_KEY must be at least 16 characters")
        api = Api(Coordinator(runtime, prefill_chunk=int(env.get("STAGE_PREFILL_CHUNK", 512))), tokenizer,
                  env.get("CPU_MESH_MODEL_ALIAS", "cpu-mesh"), api_key, runtime.count,
                  max_tokens=int(env.get("CPU_MESH_MAX_TOKENS", 1024)))
        if env.get("STAGE_DRAFT_REPO"):
            from pipeline.model import ModelConfig
            from huggingface_hub import hf_hub_download
            config = ModelConfig(json.loads(Path(hf_hub_download(env["STAGE_DRAFT_REPO"], "config.json",
                                                                 revision=env["STAGE_DRAFT_REVISION"])).read_text()))
            api.draft, _ = load_from_hub(env["STAGE_DRAFT_REPO"], env["STAGE_DRAFT_REVISION"], f"0-{config.layers}", 0,
                                         env.get("STAGE_DRAFT_DTYPE", "bf16"), env.get("STAGE_DRAFT_QUANT") or None)
            api.spec_k = int(env.get("STAGE_SPEC_K", 4))
            api.spec_default = env.get("STAGE_SPEC_DEFAULT", "off").lower() in ("1", "on", "true")
            LOG.info("speculative draft %s loaded, k=%d, on by default: %s", env["STAGE_DRAFT_REPO"], api.spec_k,
                     api.spec_default)
        server = ApiServer((args.host, args.port), api)
        LOG.info("coordinator serving the OpenAI API on %d", args.port)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
