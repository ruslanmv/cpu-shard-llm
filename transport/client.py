"""Persistent HTTPS client for stage endpoints. Standard library only."""

import email.utils
import http.client
import json
import re
import ssl
import time
import urllib.parse
import urllib.request

from transport import wire

FRAME_TYPE = "application/x-cpu-shard-tensor"


def _delay(delay_ms):
    return f"?delay_ms={int(delay_ms)}" if delay_ms else ""


def error_detail(data, headers=None):
    """Short text for an error body. HTML pages from the Hugging Face ingress are reduced to their title."""
    text = data[:4096].decode(errors="replace")
    if text.lstrip()[:15].lower().startswith(("<!doctype", "<html")):
        match = re.search(r"<title>(.*?)</title>", text, re.S | re.I)
        title = " ".join(match.group(1).split()) if match else "HTML error page"
        retry = headers.get("Retry-After") if headers is not None else None
        return f"ingress page: {title}" + (f"; Retry-After {retry}" if retry else "")
    if text.startswith('{"error":'):  # a stage's own JSON error: keep only the message
        try:
            message = json.loads(text)["error"]
        except ValueError:
            message = None
        if isinstance(message, str):
            return message[:500]
    return text[:500]


def parse_retry_after(value, now=None):
    """Seconds to wait from a Retry-After header (delta-seconds or HTTP-date); None if absent or invalid."""
    if value is None:
        return None
    value = str(value).strip()
    if value.isdigit():
        return float(value)
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if when is None:
        return None
    return max(when.timestamp() - (time.time() if now is None else now), 0.0)


class StageError(RuntimeError):
    """A non-200 answer from a stage. retry_after is the parsed Retry-After header in seconds, if any."""

    def __init__(self, status, detail, retry_after=None):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail
        self.retry_after = retry_after

    @classmethod
    def from_response(cls, status, headers, data):
        retry = parse_retry_after(headers.get("Retry-After")) if headers is not None else None
        return cls(status, error_detail(data, headers), retry)


class StageClient:
    """One keep-alive connection to one stage. Not thread-safe; use one per thread.

    ``hf_token`` is sent as ``Authorization: Bearer`` for private Spaces, whose
    ingress requires a Hugging Face token. Stage authentication is separate and
    uses an HMAC signature with ``key`` on every request.
    """

    def __init__(self, url, key, timeout=30.0, cafile=None, hf_token=None, use_env_proxy=True):
        parsed = urllib.parse.urlsplit(url.rstrip("/"))
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"bad stage URL {url!r}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.base_path = parsed.path
        self.key = key.encode() if isinstance(key, str) else key
        self.timeout = timeout
        self.hf_token = hf_token
        self.context = ssl.create_default_context(cafile=cafile) if self.scheme == "https" else None
        self.proxy = None
        if use_env_proxy:
            proxy = urllib.request.getproxies().get(self.scheme)
            if proxy and not urllib.request.proxy_bypass(self.host):
                self.proxy = urllib.parse.urlsplit(proxy)
        self.connection = None
        self.reconnects = 0

    def _connect(self):
        if self.proxy is not None:
            target = (self.proxy.hostname, self.proxy.port or 80)
        else:
            target = (self.host, self.port)
        if self.scheme == "https":
            connection = http.client.HTTPSConnection(*target, timeout=self.timeout, context=self.context)
        else:
            connection = http.client.HTTPConnection(*target, timeout=self.timeout)
        if self.proxy is not None:
            connection.set_tunnel(self.host, self.port)
        connection.connect()
        connection.sock.setsockopt(6, 1, 1)  # TCP_NODELAY
        return connection

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def request(self, method, path, body=b"", content_type=FRAME_TYPE, signed=True, key=None):
        """Send one request. Return (status, headers, body, elapsed_ms)."""
        full_path = self.base_path + path
        headers = {"Content-Length": str(len(body))}
        if body:
            headers["Content-Type"] = content_type
        if signed:
            headers.update(wire.sign(self.key if key is None else key, method, full_path, body))
        if self.hf_token:
            headers["Authorization"] = f"Bearer {self.hf_token}"
        for attempt in (0, 1):
            fresh = self.connection is None
            if fresh:
                self.connection = self._connect()
            started = time.perf_counter()
            try:
                self.connection.request(method, full_path, body=body, headers=headers)
                response = self.connection.getresponse()
                data = response.read()
            except (ConnectionError, http.client.RemoteDisconnected, http.client.BadStatusLine):
                # A keep-alive connection closed by the peer between requests.
                # Every stage endpoint is idempotent, so retry once on a new one.
                self.close()
                if fresh or attempt:
                    raise
                self.reconnects += 1
                continue
            except BaseException:
                self.close()
                raise
            elapsed = (time.perf_counter() - started) * 1000
            if response.will_close:
                self.close()
            return response.status, response.headers, data, elapsed
        raise AssertionError("unreachable")

    def _expect_frame(self, path, frame):
        status, headers, data, elapsed = self.request("POST", path, frame)
        if status != 200:
            raise StageError.from_response(status, headers, data)
        header, payload = wire.decode(data)
        timing = {"client_ms": elapsed}
        for name, field in (("X-Stage-Instance", "instance"), ("X-Stage-Next-Instance", "next_instance")):
            if headers.get(name):
                timing[field] = headers[name]
        for name, field in (("X-Stage-Server-Ms", "server_ms"), ("X-Stage-Upstream-Ms", "upstream_ms")):
            if headers.get(name) is not None:
                timing[field] = float(headers[name])
        return header, payload, timing

    def echo(self, frame, delay_ms=0):
        return self._expect_frame("/v1/echo" + _delay(delay_ms), frame)

    def relay(self, frame, delay_ms=0):
        return self._expect_frame("/v1/relay" + _delay(delay_ms), frame)

    def forward(self, frame):
        return self._expect_frame("/v1/forward", frame)

    def chain(self, frame):
        return self._expect_frame("/v1/chain", frame)

    def info(self):
        status, headers, data, _ = self.request("GET", "/v1/info")
        if status != 200:
            raise StageError.from_response(status, headers, data)
        return json.loads(data)

    def health(self):
        status, _, data, elapsed = self.request("GET", "/healthz", signed=False)
        return status, json.loads(data or b"{}"), elapsed
