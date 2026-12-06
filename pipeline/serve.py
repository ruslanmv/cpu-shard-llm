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
import math
import os
from pathlib import Path
import socket
import threading
import time
import uuid

import torch

from pipeline.runtime import (Coordinator, RateLimited, ReplayMismatch, SessionLost, StageRuntime, StageUnavailable,
                              verify_chain)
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


def retry_seconds(error, default=30):
    """Whole seconds for a Retry-After header: the error's own cooldown if it has one."""
    retry = getattr(error, "retry_after", None)
    return max(1, math.ceil(retry)) if retry else default


def error_body(error):
    """HTTP status and OpenAI-style error object for a failed generation."""
    message = str(error)[:300]
    if isinstance(error, (StageUnavailable, SessionLost)):
        if not message.startswith("pipeline unavailable"):
            message = f"pipeline unavailable: {message}"
        body = {"message": message, "type": "pipeline_unavailable"}
        if isinstance(error, RateLimited):
            body["code"], body["retry_after"] = "upstream_rate_limited", retry_seconds(error)
        return 503, body
    if isinstance(error, ReplayMismatch):
        return 502, {"message": f"pipeline state could not be restored exactly: {message}",
                     "type": "pipeline_inconsistent"}
    if isinstance(error, RouteError) and 400 <= error.status < 600:
        return error.status, {"message": message, "type": "pipeline_error"}
    return 502, {"message": message, "type": "pipeline_error"}


class RequestError(Exception):
    """A chat request that is answered with an HTTP error before generation starts."""

    def __init__(self, status, message, kind="invalid_request_error", param=None, retry_after=None):
        super().__init__(message)
        self.status, self.kind, self.param, self.retry_after = status, kind, param, retry_after

    def body(self):
        return {"error": {"message": str(self), "type": self.kind, "param": self.param}}


ROLES = {"system", "developer", "user", "assistant", "tool"}
TEMPLATE_KEYS = {"enable_thinking"}  # chat template arguments a client may set


def message_text(content, index):
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # OpenAI content parts: only text is supported
        texts = []
        for part in content:
            if not (isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)):
                raise RequestError(400, "only text content parts are supported", param=f"messages[{index}].content")
            texts.append(part["text"])
        return "".join(texts)
    raise RequestError(400, "message content must be a string or text parts", param=f"messages[{index}].content")


def number(request, name, default, low, high, kind=float):
    value = request.get(name)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (kind is int and value != int(value)):
        raise RequestError(400, f"{name} must be a number", param=name)
    if not low <= value <= high:
        raise RequestError(400, f"{name} must be between {low} and {high}", param=name)
    return kind(value)


def parse_chat(request, api):
    """Validate an OpenAI chat request and return its normalized parameters. Raises RequestError."""
    if not isinstance(request, dict):
        raise RequestError(400, "the request body must be a JSON object")
    if request.get("model") not in (None, api.alias):
        raise RequestError(404, f"model {request.get('model')!r} does not exist", "model_not_found", "model")
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError(400, "messages must be a non-empty list", param="messages")
    if len(messages) > api.max_messages:
        raise RequestError(400, f"at most {api.max_messages} messages are accepted", param="messages")
    clean = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") not in ROLES:
            raise RequestError(400, f"each message needs a role in {sorted(ROLES)}", param=f"messages[{index}].role")
        clean.append({"role": message["role"], "content": message_text(message.get("content", ""), index)})
    if request.get("n") not in (None, 1):
        raise RequestError(400, "only n=1 is supported", param="n")
    limit = request.get("max_completion_tokens", request.get("max_tokens"))
    max_tokens = None if limit is None else number({"max_tokens": limit}, "max_tokens", None, 1, api.max_tokens, int)
    options = {"temperature": number(request, "temperature", 0.0, 0.0, 2.0),
               "top_p": number(request, "top_p", 1.0, 0.0, 1.0),
               "seed": number(request, "seed", 0, -2**63, 2**63 - 1, int)}
    if options["top_p"] <= 0:
        raise RequestError(400, "top_p must be greater than 0", param="top_p")
    stops = request.get("stop") or []
    stops = [stops] if isinstance(stops, str) else stops
    if not (isinstance(stops, list) and len(stops) <= 4
            and all(isinstance(x, str) and 0 < len(x) <= 64 for x in stops)):
        raise RequestError(400, "stop must be a string or up to 4 strings of 1 to 64 characters", param="stop")
    stream = request.get("stream", False)
    stream_options = request.get("stream_options") or {}
    if not isinstance(stream, bool) or not isinstance(stream_options, dict):
        raise RequestError(400, "stream must be a boolean and stream_options an object", param="stream")
    template = request.get("chat_template_kwargs") or {}
    if not isinstance(template, dict) or set(template) - TEMPLATE_KEYS:
        raise RequestError(400, f"chat_template_kwargs accepts only {sorted(TEMPLATE_KEYS)}",
                           param="chat_template_kwargs")
    extra = request.get("cpu_shard") or {}
    if not isinstance(extra, dict):
        raise RequestError(400, "cpu_shard must be an object", param="cpu_shard")
    if "k" in extra:
        number(extra, "k", 4, 1, 8, int)
    return {"messages": clean, "max_tokens": max_tokens, "options": options, "stops": stops, "stream": stream,
            "include_usage": bool(stream_options.get("include_usage")), "template_kwargs": template, "extra": extra}


class StopText:
    """Streams text while honouring stop strings that can span several streamed pieces.

    Text that could be the beginning of a stop string is held back until the next
    piece shows whether the stop string completes, so a client never receives
    part of a stop string.
    """

    def __init__(self, stops):
        self.stops = [x for x in stops if x]
        self.text, self.sent, self.hit = "", 0, False

    def push(self, piece):
        self.text += piece
        found = [i for i in (self.text.find(x, max(self.sent - len(x), 0)) for x in self.stops) if i >= 0]
        if found:
            self.hit = True
            self.text = self.text[:min(found)]
            out, self.sent = self.text[self.sent:], len(self.text)
            return out
        hold = max((k for x in self.stops for k in range(1, len(x)) if self.text.endswith(x[:k])), default=0)
        safe = len(self.text) - hold
        if safe <= self.sent:
            return ""
        out, self.sent = self.text[self.sent:safe], safe
        return out

    def flush(self):
        out, self.sent = self.text[self.sent:], len(self.text)
        return out


class Api:
    def __init__(self, coordinator, tokenizer, alias, api_key, expected_stages, max_tokens=1024, *,
                 max_context=4096, max_body=262144, max_concurrent=4, max_messages=256, ready_timeout=10.0,
                 expected_ranges=None):
        self.coordinator, self.tokenizer, self.alias = coordinator, tokenizer, alias
        self.api_key = api_key
        self.expected_stages = expected_stages
        self.max_tokens, self.max_context = max_tokens, max_context
        self.max_body, self.max_messages = max_body, max_messages
        self.ready_timeout, self.expected_ranges = ready_timeout, expected_ranges
        self.slots = threading.BoundedSemaphore(max_concurrent)
        self.max_concurrent = max_concurrent
        self.draft, self.spec_k, self.spec_default = None, 4, False
        self.ready_cache = (float("-inf"), False, None)
        self.ready_lock = threading.Lock()
        self.stop_ids = {t for t in (tokenizer.eos_token_id, tokenizer.pad_token_id) if t is not None}
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end != tokenizer.unk_token_id:
            self.stop_ids.add(im_end)

    def readiness(self):
        """(ready, detail). One bounded chain probe at a time; ready results are cached for 5 s, others for 2 s."""
        with self.ready_lock:
            checked, ready, detail = self.ready_cache
            if time.monotonic() - checked < (5.0 if ready else 2.0):
                return ready, detail
            chain = []
            try:
                chain = self.coordinator.runtime.chain(budget_s=self.ready_timeout)
                problems = verify_chain(chain, self.expected_ranges)
                if len(chain) != self.expected_stages and not problems:
                    problems = [f"{len(chain)} of {self.expected_stages} stages answered"]
            except Exception as error:  # noqa: BLE001 - any failure means not ready
                problems = [f"stage chain unreachable: {str(error)[:200]}"]
            ready = not problems
            detail = {"stages": chain, "problems": problems}
            self.ready_cache = (time.monotonic(), ready, detail)
            return ready, detail

    def mark_unavailable(self):
        with self.ready_lock:
            self.ready_cache = (float("-inf"), False, None)

    def retry_after(self):
        """Seconds a client should wait while unavailable: a hop's remaining cooldown, else 30."""
        remaining = getattr(self.coordinator.runtime, "cooldown_remaining", lambda: 0.0)()
        return max(1, math.ceil(remaining)) if remaining > 0 else 30

    def unavailable_error(self, detail):
        problems = (detail or {}).get("problems") or ["pipeline not ready"]
        return RequestError(503, "pipeline unavailable: " + "; ".join(problems)[:300], "pipeline_unavailable",
                            retry_after=self.retry_after())


class ApiHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "cpu-shard-pipeline/1"
    sys_version = ""

    def log_message(self, fmt, *args):
        LOG.info("%s %s", self.address_string(), fmt % args)

    def _json(self, status, body, retry_after=None):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if retry_after:
            self.send_header("Retry-After", str(retry_after))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, error):
        if isinstance(error, RequestError):
            return self._json(error.status, error.body(), error.retry_after)
        status, body = error_body(error)
        if status == 503:
            self.server.api.mark_unavailable()
        return self._json(status, {"error": body}, retry_seconds(error) if status == 503 else None)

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
            return self._json(200 if ready else 503, {"status": "ok" if ready else "unavailable"},
                              None if ready else api.retry_after())
        if self.path == "/v1/models":
            if not self._authorized():
                return
            ready, detail = api.readiness()
            if not ready:
                return self._error(api.unavailable_error(detail))
            return self._json(200, {"object": "list", "data": [
                {"id": api.alias, "object": "model", "created": 0, "owned_by": "cpu-shard-llm"}]})
        if self.path == "/v1/pipeline":
            if not self._authorized():
                return
            ready, detail = api.readiness()
            runtime = api.coordinator.runtime
            cooldown = {"remaining_s": round(runtime.cooldown_remaining(), 1), "reason": runtime.cooldown_reason,
                        "limited": runtime.limited, "suppressed": runtime.suppressed} \
                if hasattr(runtime, "cooldown_remaining") else None
            return self._json(200, {"ready": ready, **(detail or {}), "replays": api.coordinator.replays,
                                    "next_hop_cooldown": cooldown,
                                    "limits": {"max_context": api.max_context, "max_tokens": api.max_tokens,
                                               "max_concurrent": api.max_concurrent, "max_body": api.max_body}})
        self._json(404, {"error": {"message": "not found"}})

    def _read_request(self, api):
        length = self.headers.get("Content-Length")
        if length is None or not length.isdigit():
            raise RequestError(411, "a Content-Length header is required")
        if int(length) > api.max_body:
            self.close_connection = True  # the body is not read
            raise RequestError(413, f"request body exceeds {api.max_body} bytes")
        try:
            return json.loads(self.rfile.read(int(length)))
        except ValueError as error:
            raise RequestError(400, "request body is not valid JSON") from error

    def do_POST(self):
        api = self.server.api
        if self.path != "/v1/chat/completions":
            return self._json(404, {"error": {"message": "not found"}})
        if not self._authorized():
            return
        try:
            chat = parse_chat(self._read_request(api), api)
            ready, detail = api.readiness()
            if not ready:
                raise api.unavailable_error(detail)
            try:
                prompt = api.tokenizer.apply_chat_template(chat["messages"], add_generation_prompt=True, tokenize=True,
                                                           return_dict=True, **chat["template_kwargs"])["input_ids"]
            except Exception as error:  # noqa: BLE001 - template errors are request errors
                raise RequestError(400, f"messages could not be formatted: {str(error)[:200]}",
                                   param="messages") from error
            if prompt and isinstance(prompt[0], list):
                prompt = prompt[0]
            prompt = [int(t) for t in prompt]
            room = api.max_context - len(prompt)
            max_tokens = chat["max_tokens"] or min(256, api.max_tokens, room)
            if room < 1 or len(prompt) + max_tokens > api.max_context:
                raise RequestError(400, f"prompt ({len(prompt)} tokens) plus max_tokens ({max_tokens}) exceeds the "
                                        f"{api.max_context}-token context", "invalid_request_error",
                                   "max_tokens" if room >= 1 else "messages")
            if not api.slots.acquire(blocking=False):
                raise RequestError(429, f"all {api.max_concurrent} generation slots are busy",
                                   "rate_limit_exceeded", retry_after=5)
        except RequestError as error:
            return self._error(error)
        try:
            self._generate(api, chat, prompt, max_tokens)
        finally:
            api.slots.release()

    def _generate(self, api, chat, prompt, max_tokens):
        options, stream, extra = chat["options"], chat["stream"], chat["extra"]
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        text, filtered, finish = Text(api.tokenizer), StopText(chat["stops"]), "length"
        token_ids, steps, pieces = [], [], []
        started = time.perf_counter()

        def chunk(delta, finish_reason=None, usage=None, stats=None):
            body = {"id": completion_id, "object": "chat.completion.chunk", "created": created,
                    "model": api.alias, "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}
            if usage is not None:
                body["choices"], body["usage"] = [], usage
            if stats is not None:
                body["cpu_shard"] = stats
            self.wfile.write(f"data: {json.dumps(body)}\n\n".encode())
            self.wfile.flush()

        def emit(piece):
            if piece:
                pieces.append(piece)
                if stream:
                    chunk({"content": piece})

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
        # Prefill and produce the first token before answering: a failure up to here is a
        # plain HTTP error, so a client never sees a 200 stream that carries no output.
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
                token_ids.append(token)
                emit(filtered.push(text.push(token)))
                if filtered.hit:
                    finish = "stop"
                    break
            if not filtered.hit:
                emit(filtered.flush())
        except Exception as error:  # noqa: BLE001
            LOG.warning("generation failed after the first token: %s", error)
            if stream:
                # An interrupted stream must read as a failed request: an error event and no [DONE].
                status, body = error_body(error)
                if status == 503:
                    api.mark_unavailable()
                self.wfile.write(f"data: {json.dumps({'error': body})}\n\n".encode())
                self.wfile.flush()
                return
            return self._error(error)
        done = time.perf_counter()
        generated = len(token_ids)
        usage = {"prompt_tokens": len(prompt), "completion_tokens": generated,
                 "total_tokens": len(prompt) + generated}
        stats = summarize(steps, started, first_token_at, done, len(prompt))
        stats["completion_token_ids"] = token_ids
        if use_draft:
            stats["speculative"] = {**spec_stats, "k": int(extra.get("k", api.spec_k)),
                                    "decode_tok_s": round(max(generated - 1, 0) / max(done - first_token_at, 1e-9), 3)}
        if stream:
            chunk({}, finish)
            if chat["include_usage"]:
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
    # Calls from one stage to the next: one per stage boundary for every prefill chunk and decode step.
    stats["inter_stage_calls"] = sum(max(len(t) - 1, 0) for t in (steps[0].get("prefill_chunks") or [steps[0]["timings"]])) \
        + sum(max(len(step["timings"]) - 1, 0) for step in steps[1:]) if steps else 0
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
        max_concurrent = int(env.get("CPU_MESH_MAX_CONCURRENT", 4))
        max_sessions = int(env.get("STAGE_MAX_SESSIONS", 16))
        if max_concurrent > max_sessions:
            parser.error("CPU_MESH_MAX_CONCURRENT must not exceed STAGE_MAX_SESSIONS, or stages evict live sessions")
        api = Api(Coordinator(runtime, prefill_chunk=int(env.get("STAGE_PREFILL_CHUNK", 512))), tokenizer,
                  env.get("CPU_MESH_MODEL_ALIAS", "cpu-mesh"), api_key, runtime.count,
                  max_tokens=int(env.get("CPU_MESH_MAX_TOKENS", 1024)),
                  max_context=int(env.get("CPU_MESH_MAX_CONTEXT", 4096)),
                  max_body=int(env.get("CPU_MESH_MAX_BODY", 262144)), max_concurrent=max_concurrent,
                  ready_timeout=float(env.get("CPU_MESH_READY_TIMEOUT", 10)),
                  expected_ranges=env.get("STAGE_RANGES") or None)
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
