"""Persistent binary WebSocket link between stages. Standard library only.

A model-free alternative to one HTTPS request per hop: one long-lived connection carries every
tensor frame, so the Space ingress sees one upgrade request instead of one request per token.

Authentication matches the HTTPS transport and adds per-message integrity:
  - the upgrade request (GET /v1/ws/echo or /v1/ws/relay) is signed with wire.sign over an empty
    body, and private Spaces also get Authorization: Bearer <HF token>;
  - every binary message is an envelope: 8-byte sequence number, 32-byte HMAC-SHA256, payload. The
    MAC covers the connection nonce, the direction, the sequence and the payload, so a message cannot
    be replayed, reordered, or reflected back to its sender. A bad envelope closes the connection
    with code 1008.
The payload of each message is a wire frame (transport.wire.encode).
"""

import base64
import hashlib
import hmac
import http.client
import os
import socket
import ssl
import struct
import time
import urllib.parse
import urllib.request

from transport import wire
from transport.client import StageError

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
OP_CONT, OP_TEXT, OP_BINARY, OP_CLOSE, OP_PING, OP_PONG = 0x0, 0x1, 0x2, 0x8, 0x9, 0xA
MAX_MESSAGE = 64 * 1024 * 1024
ENVELOPE = 8 + 32


class WsClosed(ConnectionError):
    def __init__(self, code=None, reason=""):
        super().__init__(f"websocket closed: {code} {reason}".strip())
        self.code, self.reason = code, reason


class WsProtocolError(ConnectionError):
    pass


def accept_key(key):
    return base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()


class Envelope:
    """Seals and opens messages for one direction of one connection."""

    def __init__(self, key, nonce, direction):
        self.key, self.prefix = key, nonce.encode() + b"|" + direction
        self.seq = 0

    def _mac(self, seq, payload):
        return hmac.new(self.key, self.prefix + struct.pack(">Q", seq) + payload, hashlib.sha256).digest()

    def seal(self, payload):
        self.seq += 1
        return struct.pack(">Q", self.seq) + self._mac(self.seq, payload) + payload

    def open(self, message):
        if len(message) < ENVELOPE:
            raise WsProtocolError("message shorter than its envelope")
        seq = struct.unpack(">Q", message[:8])[0]
        payload = message[ENVELOPE:]
        if seq != self.seq + 1 or not hmac.compare_digest(message[8:ENVELOPE], self._mac(seq, payload)):
            raise WsProtocolError("message failed authentication or arrived out of order")
        self.seq = seq
        return payload


class Connection:
    """Frames over a byte stream. read_exact(n) -> bytes; write(bytes). Clients mask, servers do not."""

    def __init__(self, read_exact, write, mask, max_message=MAX_MESSAGE):
        self.read_exact, self.write, self.mask = read_exact, write, mask
        self.max_message = max_message
        self.closed = False
        self.pongs = 0

    def send(self, opcode, payload=b""):
        header = bytearray([0x80 | opcode])
        length = len(payload)
        bit = 0x80 if self.mask else 0
        if length < 126:
            header.append(bit | length)
        elif length < 1 << 16:
            header.append(bit | 126)
            header += struct.pack(">H", length)
        else:
            header.append(bit | 127)
            header += struct.pack(">Q", length)
        if self.mask:
            key = os.urandom(4)
            header += key
            payload = _xor(payload, key)
        self.write(bytes(header) + payload)

    def _frame(self):
        b0, b1 = self.read_exact(2)
        fin, opcode, masked, length = b0 & 0x80, b0 & 0x0F, b1 & 0x80, b1 & 0x7F
        if b0 & 0x70:
            raise WsProtocolError("reserved bits set")
        if length == 126:
            length = struct.unpack(">H", self.read_exact(2))[0]
        elif length == 127:
            length = struct.unpack(">Q", self.read_exact(8))[0]
        if length > self.max_message:
            raise WsProtocolError(f"frame of {length} bytes exceeds {self.max_message}")
        if bool(masked) == self.mask:  # servers require masked frames, clients unmasked ones
            raise WsProtocolError("wrong masking")
        key = self.read_exact(4) if masked else None
        data = self.read_exact(length) if length else b""
        return bool(fin), opcode, _xor(data, key) if key else data

    def recv(self):
        """Next data message as (opcode, bytes); answers pings, raises WsClosed on close."""
        parts, kind = [], None
        while True:
            fin, opcode, data = self._frame()
            if opcode == OP_PING:
                self.send(OP_PONG, data)
                continue
            if opcode == OP_PONG:
                self.pongs += 1
                continue
            if opcode == OP_CLOSE:
                code = struct.unpack(">H", data[:2])[0] if len(data) >= 2 else None
                if not self.closed:
                    self.closed = True
                    try:
                        self.send(OP_CLOSE, data[:2])
                    except OSError:
                        pass
                raise WsClosed(code, data[2:].decode(errors="replace"))
            if opcode in (OP_TEXT, OP_BINARY):
                if kind is not None:
                    raise WsProtocolError("new message inside a fragmented one")
                kind = opcode
            elif opcode != OP_CONT or kind is None:
                raise WsProtocolError(f"unexpected opcode {opcode}")
            parts.append(data)
            if sum(map(len, parts)) > self.max_message:
                raise WsProtocolError("message too large")
            if fin:
                return kind, b"".join(parts)

    def wait_pong(self):
        while True:
            _, opcode, data = self._frame()
            if opcode == OP_PONG:
                self.pongs += 1
                return data
            if opcode == OP_PING:
                self.send(OP_PONG, data)
            elif opcode == OP_CLOSE:
                code = struct.unpack(">H", data[:2])[0] if len(data) >= 2 else None
                self.closed = True
                raise WsClosed(code, data[2:].decode(errors="replace"))
            else:
                raise WsProtocolError("data message while waiting for a pong")

    def close(self, code=1000, reason=""):
        if not self.closed:
            self.closed = True
            try:
                self.send(OP_CLOSE, struct.pack(">H", code) + reason.encode()[:120])
            except OSError:
                pass


def _xor(data, key):
    if not data:
        return data
    repeated = (key * (len(data) // 4 + 1))[:len(data)]
    return (int.from_bytes(data, "big") ^ int.from_bytes(repeated, "big")).to_bytes(len(data), "big")


class WsClient:
    """One persistent, authenticated WebSocket to a stage. Not thread-safe.

    exchange(frame) sends one wire frame and returns (header, payload, timing) for the reply, like
    StageClient. A rejected upgrade raises StageError with the HTTP status and parsed Retry-After.
    """

    def __init__(self, url, key, path="/v1/ws/echo", timeout=30.0, cafile=None, hf_token=None, use_env_proxy=True):
        parsed = urllib.parse.urlsplit(url.rstrip("/"))
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"bad stage URL {url!r}")
        self.scheme, self.host = parsed.scheme, parsed.hostname
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.path = parsed.path + path
        self.key = key.encode() if isinstance(key, str) else key
        self.timeout, self.hf_token = timeout, hf_token
        self.context = ssl.create_default_context(cafile=cafile) if self.scheme == "https" else None
        self.proxy = None
        if use_env_proxy:
            proxy = urllib.request.getproxies().get(self.scheme)
            if proxy and not urllib.request.proxy_bypass(self.host):
                self.proxy = urllib.parse.urlsplit(proxy)
        self.sock = self.conn = None
        self.connected_at = None
        self.connects = 0
        self.instance = None

    def connect(self):
        self.close()
        if self.proxy is not None:
            raw = http.client.HTTPConnection(self.proxy.hostname, self.proxy.port or 80, timeout=self.timeout)
            raw.set_tunnel(self.host, self.port)
            raw.connect()
            sock = raw.sock
        else:
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if self.context is not None:
            sock = self.context.wrap_socket(sock, server_hostname=self.host)
        nonce = base64.b64encode(os.urandom(16)).decode()
        headers = {"Host": self.host if self.port in (80, 443) else f"{self.host}:{self.port}",
                   "Upgrade": "websocket", "Connection": "Upgrade", "Sec-WebSocket-Key": nonce,
                   "Sec-WebSocket-Version": "13", **wire.sign(self.key, "GET", self.path, b"")}
        if self.hf_token:
            headers["Authorization"] = f"Bearer {self.hf_token}"
        request = f"GET {self.path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in headers.items()) + "\r\n"
        sock.sendall(request.encode())
        reader = sock.makefile("rb")
        status_line = reader.readline(65537).decode("latin-1")
        parts = status_line.split(" ", 2)
        if len(parts) < 2 or not parts[1].isdigit():
            sock.close()
            raise WsProtocolError(f"bad upgrade answer {status_line!r}")
        status = int(parts[1])
        response_headers = http.client.parse_headers(reader)
        if status != 101:
            length = int(response_headers.get("Content-Length") or 0)
            body = reader.read(min(length, 65536)) if length else b""
            sock.close()
            raise StageError.from_response(status, response_headers, body)
        if response_headers.get("Sec-WebSocket-Accept") != accept_key(nonce):
            sock.close()
            raise WsProtocolError("upgrade answer has the wrong Sec-WebSocket-Accept")

        def read_exact(n):
            data = reader.read(n)
            if len(data) != n:
                raise WsClosed(1006, "connection lost")
            return data

        self.sock = sock
        self.conn = Connection(read_exact, sock.sendall, mask=True)
        self.out, self.inp = Envelope(self.key, nonce, b"c"), Envelope(self.key, nonce, b"s")
        self.instance = response_headers.get("X-Stage-Instance")
        self.connected_at = time.monotonic()
        self.connects += 1

    def exchange(self, frame):
        if self.conn is None:
            self.connect()
        started = time.perf_counter()
        self.conn.send(OP_BINARY, self.out.seal(frame))
        kind, message = self.conn.recv()
        elapsed = (time.perf_counter() - started) * 1000
        if kind != OP_BINARY:
            raise WsProtocolError("expected a binary message")
        header, payload = wire.decode(self.inp.open(message))
        options = header.get("options") or {}
        if "ws_error" in options:
            raise StageError(options.get("ws_status", 502), options["ws_error"], options.get("ws_retry_after"))
        timing = {"client_ms": elapsed, "instance": self.instance}
        for field in ("server_ms", "upstream_ms", "next_instance"):
            if field in options:
                timing[field] = options[field]
        return header, payload, timing

    def ping(self, data=b"p"):
        """Round trip of a control frame, in ms; keeps an idle connection alive."""
        if self.conn is None:
            self.connect()
        started = time.perf_counter()
        self.conn.send(OP_PING, data)
        self.conn.wait_pong()
        return (time.perf_counter() - started) * 1000

    def lifetime_s(self):
        return None if self.connected_at is None else time.monotonic() - self.connected_at

    def close(self, code=1000):
        if self.conn is not None:
            self.conn.close(code)
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = self.conn = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
