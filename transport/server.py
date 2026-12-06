#!/usr/bin/env python3
"""Authenticated stage endpoint for binary tensors over HTTP(S).

On Hugging Face Spaces the platform terminates TLS and forwards plain HTTP to
the app port, so the server listens without TLS there. Locally, pass a
certificate and key to serve HTTPS directly.

Endpoints:
    GET  /healthz    unauthenticated liveness, no details
    GET  /v1/info    signed; CPU, memory, platform, and limits of this stage
    POST /v1/echo    signed; validates a tensor frame and returns it unchanged
    POST /v1/relay   signed; forwards the frame to STAGE_NEXT_URL /v1/echo,
                     validates the answer, and reports the upstream time
"""

import argparse
import http.server
import json
import logging
import math
import os
import platform
import socket
import ssl
import threading
import time
import urllib.parse
import uuid

from transport import wire
from transport.client import FRAME_TYPE, StageClient

LOG = logging.getLogger("stage")
MIB = 1024 * 1024
LINGER_SECONDS = 2.0


class Config:
    def __init__(self, key, name="stage", max_body=64 * MIB, read_timeout=30.0,
                 next_url=None, next_key=None, next_timeout=30.0, next_hf_token=None,
                 next_cafile=None, clock_skew=wire.DEFAULT_CLOCK_SKEW, test_hooks=False):
        key = key.encode() if isinstance(key, str) else key
        if len(key) < 32:
            raise ValueError("stage key must be at least 32 bytes")
        self.key = key
        self.name = name
        self.max_body = max_body
        self.read_timeout = read_timeout
        self.next_url = next_url
        self.next_key = (next_key.encode() if isinstance(next_key, str) else next_key) or key
        self.next_timeout = next_timeout
        self.next_hf_token = next_hf_token
        self.next_cafile = next_cafile
        self.clock_skew = clock_skew
        self.test_hooks = test_hooks

    @classmethod
    def from_env(cls, env=os.environ):
        key = env.get("STAGE_KEY", "")
        if not key:
            raise ValueError("STAGE_KEY is required; set it as a Space secret")
        return cls(
            key=key,
            name=env.get("STAGE_NAME", env.get("SPACE_ID", "stage")),
            max_body=int(env.get("STAGE_MAX_BODY", 64 * MIB)),
            read_timeout=float(env.get("STAGE_READ_TIMEOUT", 30)),
            next_url=env.get("STAGE_NEXT_URL") or None,
            next_key=env.get("STAGE_NEXT_KEY") or None,
            next_timeout=float(env.get("STAGE_NEXT_TIMEOUT", 30)),
            next_hf_token=env.get("STAGE_NEXT_HF_TOKEN") or None,
            next_cafile=env.get("STAGE_NEXT_CAFILE") or None,
            test_hooks=env.get("STAGE_TEST_HOOKS") == "1",
        )


def _meminfo():
    values = {}
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                name, value = line.split(":", 1)
                if name in ("MemTotal", "MemAvailable"):
                    values[name] = int(value.split()[0]) * 1024
    except OSError:
        pass
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path) as handle:
                raw = handle.read().strip()
            values["cgroup_limit"] = None if raw == "max" else int(raw)
            break
        except (OSError, ValueError):
            continue
    return values


def _cpu():
    info = {"logical": os.cpu_count()}
    if hasattr(os, "sched_getaffinity"):
        info["usable"] = len(os.sched_getaffinity(0))
    try:
        with open("/sys/fs/cgroup/cpu.max") as handle:
            quota, period = handle.read().split()
        info["cgroup_quota"] = None if quota == "max" else int(quota) / int(period)
    except (OSError, ValueError):
        pass
    try:
        with open("/proc/cpuinfo") as handle:
            text = handle.read()
        for line in text.splitlines():
            if line.startswith("model name") and "model" not in info:
                info["model"] = line.split(":", 1)[1].strip()
            if line.startswith("flags") and "isa" not in info:
                flags = set(line.split(":", 1)[1].split())
                info["isa"] = sorted(flags & {"avx", "avx2", "fma", "f16c", "avx512f", "avx512_bf16",
                                              "avx512_vnni", "avx_vnni", "amx_bf16", "amx_int8"})
    except OSError:
        pass
    return info


class RouteError(Exception):
    """An HTTP error answer from a route. retry_after (seconds) is sent as Retry-After."""

    def __init__(self, status, message, retry_after=None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class StageServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, config, tls_context=None, routes=None):
        self.config = config
        # Extra signed POST routes: path -> callable(header, payload) returning
        # (frame bytes, extra headers). Raise RouteError for an HTTP error.
        self.routes = dict(routes or {})
        self.tls_context = tls_context
        self.local = threading.local()
        # Changes on every process start. A restarted stage has lost its state
        # (KV cache, sessions) even if no request failed, so callers compare it.
        self.instance = uuid.uuid4().hex[:16]
        super().__init__(address, StageHandler)

    def get_request(self):
        sock, address = super().get_request()
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if self.tls_context is not None:
            # Handshake in the handler thread so a stalled client cannot block accept().
            sock = self.tls_context.wrap_socket(sock, server_side=True, do_handshake_on_connect=False)
        return sock, address

    def next_client(self):
        client = getattr(self.local, "client", None)
        if client is None:
            config = self.config
            client = StageClient(config.next_url, config.next_key, timeout=config.next_timeout,
                                 cafile=config.next_cafile, hf_token=config.next_hf_token)
            self.local.client = client
        return client


class StageHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "cpu-shard-stage/1"
    sys_version = ""

    def setup(self):
        self.timeout = self.server.config.read_timeout
        super().setup()

    def handle(self):
        try:
            if isinstance(self.connection, ssl.SSLSocket):
                self.connection.do_handshake()
            super().handle()
        except (OSError, ssl.SSLError):
            pass  # Client went away, stalled, or failed TLS; nothing to answer.

    def log_message(self, fmt, *args):
        LOG.info("%s %s", self.address_string(), fmt % args)

    def _send(self, status, body, content_type="application/json", extra=None, close=False):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Stage-Instance", self.server.instance)
        for name, value in (extra or {}).items():
            self.send_header(name, value)
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _error(self, status, message, close=False):
        self._send(status, {"error": message}, close=close)

    def _reject(self, status, message):
        """Answer, then discard unread input briefly so the client sees the answer.

        Closing a socket with unread input sends a TCP reset, which can make
        the client lose the response while it is still uploading. The drain
        is bounded by LINGER_SECONDS and nothing it reads is kept.
        """
        self._error(status, message, close=True)
        try:
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_WR)
            deadline = time.monotonic() + LINGER_SECONDS
            while (remaining := deadline - time.monotonic()) > 0:
                self.connection.settimeout(remaining)
                if not self.connection.recv(MIB):
                    break
        except (OSError, ValueError):
            pass

    def _path(self):
        return urllib.parse.urlsplit(self.path).path

    def _authenticate(self, length):
        # The signature covers the path and query string as sent.
        digest = wire.verify_headers(self.server.config.key, self.command, self.path,
                                     self.headers, length, skew=self.server.config.clock_skew)
        if digest is None:
            # Never buffer or parse an unauthenticated body.
            self._reject(401, "invalid or missing stage signature")
        return digest

    def _read_body(self, length):
        deadline = time.monotonic() + self.server.config.read_timeout
        chunks, received = [], 0
        while received < length:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            self.connection.settimeout(remaining)
            chunk = self.rfile.read1(min(length - received, MIB))
            if not chunk:
                raise ConnectionError("client closed during body")
            chunks.append(chunk)
            received += len(chunk)
        self.connection.settimeout(self.server.config.read_timeout)
        return b"".join(chunks)

    def _content_length(self):
        if self.headers.get("Transfer-Encoding"):
            self._reject(411, "send Content-Length, not Transfer-Encoding")
            return None
        raw = self.headers.get("Content-Length", "")
        if not (raw.isascii() and raw.isdecimal()):
            self._reject(411, "Content-Length is required")
            return None
        return int(raw)

    def _delay_ms(self):
        """Signed ?delay_ms= for timeout tests, only with STAGE_TEST_HOOKS=1."""
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        if "delay_ms" not in query:
            return 0
        raw = query["delay_ms"][0]
        if not self.server.config.test_hooks:
            self._error(403, "test hooks are disabled on this stage")
            return None
        if not (raw.isascii() and raw.isdecimal()) or int(raw) > 120_000:
            self._error(400, "delay_ms must be an integer up to 120000")
            return None
        return int(raw)

    def do_GET(self):
        path = self._path()
        if path == "/healthz":
            return self._send(200, {"status": "ok"})
        if path != "/v1/info":
            return self._error(404, "not found")
        if self._authenticate(0) is None:
            return
        config = self.server.config
        next_host = urllib.parse.urlsplit(config.next_url).netloc if config.next_url else None
        self._send(200, {
            "name": config.name,
            "instance": self.server.instance,
            "cpu": _cpu(),
            "memory": _meminfo(),
            "platform": {"machine": platform.machine(), "python": platform.python_version(),
                         "kernel": platform.release()},
            "space": {name: os.environ[name] for name in
                      ("SPACE_ID", "SPACE_HOST", "SPACE_HARDWARE", "CPU_CORES", "MEMORY",
                       "HF_SPACE_GPU_COUNT", "SYSTEM") if name in os.environ},
            "gpu_visible": os.path.exists("/dev/nvidia0"),
            "limits": {"max_body": config.max_body, "read_timeout": config.read_timeout,
                       "next_timeout": config.next_timeout},
            "test_hooks": config.test_hooks,
            "next": next_host,
        })

    def do_POST(self):
        path = self._path()
        if path not in ("/v1/echo", "/v1/relay") and path not in self.server.routes:
            return self._reject(404, "not found")
        length = self._content_length()
        if length is None:
            return
        config = self.server.config
        digest = self._authenticate(length)
        if digest is None:
            return
        if length > config.max_body:
            return self._reject(413, f"body exceeds {config.max_body} bytes")
        read_started = time.perf_counter()
        try:
            body = self._read_body(length)
        except (TimeoutError, socket.timeout):
            return self._error(408, "request body not received in time", close=True)
        except ConnectionError:
            self.close_connection = True
            return
        started = time.perf_counter()
        if wire.body_digest(body) != digest:
            return self._error(400, "body does not match signed digest")
        try:
            header, payload = wire.decode(body)
        except wire.FrameError as error:
            return self._error(400, f"bad tensor frame: {error}")
        extra = {"X-Stage-Read-Ms": f"{(started - read_started) * 1000:.3f}"}
        if path in self.server.routes:
            try:
                data, route_headers = self.server.routes[path](header, payload)
            except RouteError as error:
                extra = {"Retry-After": str(max(1, math.ceil(error.retry_after)))} if error.retry_after else None
                return self._send(error.status, {"error": str(error)}, extra=extra)
            except wire.FrameError as error:
                return self._error(400, f"bad tensor frame: {error}")
            except Exception as error:  # noqa: BLE001 - answer instead of dropping the connection
                LOG.exception("route %s failed", path)
                return self._error(500, f"stage error: {type(error).__name__}")
            extra.update(route_headers)
            extra["X-Stage-Server-Ms"] = f"{(time.perf_counter() - started) * 1000:.3f}"
            return self._send(200, data, FRAME_TYPE, extra)
        delay_ms = self._delay_ms()
        if delay_ms is None:
            return
        if path == "/v1/echo":
            if delay_ms:
                time.sleep(delay_ms / 1000)
            extra["X-Stage-Server-Ms"] = f"{(time.perf_counter() - started) * 1000:.3f}"
            return self._send(200, body, FRAME_TYPE, extra)
        if not config.next_url:
            return self._error(409, "this stage has no STAGE_NEXT_URL")
        client = self.server.next_client()
        upstream_started = time.perf_counter()
        try:
            returned, _, upstream = client.echo(body, delay_ms=delay_ms)
        except (TimeoutError, socket.timeout):
            client.close()
            return self._error(504, "next stage timed out")
        except wire.FrameError as error:
            return self._error(502, f"next stage returned a bad frame: {error}")
        except OSError as error:
            client.close()
            return self._error(502, f"next stage unreachable: {type(error).__name__}")
        except Exception as error:  # StageError and protocol errors
            client.close()
            return self._error(502, f"next stage failed: {error}"[:300])
        upstream_ms = (time.perf_counter() - upstream_started) * 1000
        if returned.get("sha256") != header["sha256"]:
            return self._error(502, "next stage changed the tensor")
        extra["X-Stage-Upstream-Ms"] = f"{upstream_ms:.3f}"
        if upstream.get("instance"):
            extra["X-Stage-Next-Instance"] = upstream["instance"]
        extra["X-Stage-Server-Ms"] = f"{(time.perf_counter() - started) * 1000:.3f}"
        self._send(200, body, FRAME_TYPE, extra)


def tls_context(certfile, keyfile):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(certfile, keyfile)
    return context


def serve(config, host="0.0.0.0", port=7860, certfile=None, keyfile=None, routes=None):
    context = tls_context(certfile, keyfile) if certfile else None
    return StageServer((host, port), config, context, routes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default=os.environ.get("STAGE_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    parser.add_argument("--tls-cert", default=os.environ.get("STAGE_TLS_CERT"))
    parser.add_argument("--tls-key", default=os.environ.get("STAGE_TLS_KEY"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = Config.from_env()
    server = serve(config, args.host, args.port, args.tls_cert, args.tls_key)
    scheme = "https" if args.tls_cert else "http"
    LOG.info("stage %s listening on %s://%s:%d next=%s", config.name, scheme, args.host, args.port,
             urllib.parse.urlsplit(config.next_url).netloc if config.next_url else None)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
