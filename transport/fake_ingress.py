#!/usr/bin/env python3
"""A local stand-in for the Hugging Face Space ingress that rate-limits like the live one.

It forwards each request to one stage and, once its request budget is spent, answers
HTTP 429 with an HTML page and a Retry-After header for `cooldown` seconds, without
reaching the stage, as the live ingress did between Spaces on December 6. Use it to
reproduce the downstream 429 without waking a Space:

    python3 -m transport.fake_ingress --target http://127.0.0.1:7872 --port 7882 --allow 20 --cooldown 60

then point the previous stage's STAGE_NEXT_URL at port 7882. Standard library only.
"""

import argparse
import http.client
import http.server
import select
import socket
import threading
import time
import urllib.parse

PAGE = (b"<!DOCTYPE html><html><head><title>429 - Too Many Requests</title></head>"
        b"<body><h1>429</h1><p>We had to rate limit you.</p></body></html>")
HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-authorization",
       "proxy-authenticate", "host", "content-length"}


class Ingress(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, target, allow=None, cooldown=60, retry_after=True):
        super().__init__(address, Handler)
        parsed = urllib.parse.urlsplit(target)
        self.target = (parsed.hostname, parsed.port or 80)
        self.allow, self.cooldown, self.send_retry_after = allow, cooldown, retry_after
        self.lock = threading.Lock()
        self.forwarded = self.rejected = 0
        self.limited_until = 0.0
        self.tunnels = set()  # open WebSocket connections: (client socket, upstream socket)

    def drop_connections(self):
        """Close every open WebSocket tunnel, as an ingress restart or idle limit would."""
        with self.lock:
            tunnels, self.tunnels = list(self.tunnels), set()
        for pair in tunnels:
            for sock in pair:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        return len(tunnels)

    def limit_now(self, seconds=None):
        """Start a rate-limit window now, as if the budget were spent."""
        with self.lock:
            self.limited_until = time.monotonic() + (self.cooldown if seconds is None else seconds)

    def admit(self):
        with self.lock:
            now = time.monotonic()
            if now < self.limited_until:
                self.rejected += 1
                return False, self.limited_until - now
            if self.allow is not None and self.forwarded >= self.allow:
                self.allow = None  # the next window starts with no budget limit unless limit_now is called
                self.limited_until = now + self.cooldown
                self.rejected += 1
                return False, self.cooldown
            self.forwarded += 1
            return True, 0.0


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _relay(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        admitted, wait = self.server.admit()
        if not admitted:
            self.send_response(429)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(PAGE)))
            if self.server.send_retry_after:
                self.send_header("Retry-After", str(max(1, round(wait))))
            self.end_headers()
            self.wfile.write(PAGE)
            return
        if self.headers.get("Upgrade", "").lower() == "websocket":
            return self._tunnel()
        upstream = http.client.HTTPConnection(*self.server.target, timeout=120)
        try:
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            upstream.request(self.command, self.path, body=body, headers=headers)
            response = upstream.getresponse()
            data = response.read()
        except OSError:
            self.send_error(502)
            return
        finally:
            upstream.close()
        self.send_response(response.status)
        for name, value in response.getheaders():
            if name.lower() not in HOP:
                self.send_header(name, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _tunnel(self):
        """Pass a WebSocket upgrade through and splice both directions until either side closes."""
        upstream = socket.create_connection(self.server.target, timeout=120)
        head = f"{self.command} {self.path} HTTP/1.1\r\n" + "".join(
            f"{k}: {v}\r\n" for k, v in self.headers.items()) + "\r\n"
        upstream.sendall(head.encode("latin-1"))
        client = self.connection
        pair = (client, upstream)
        with self.server.lock:
            self.server.tunnels.add(pair)
        self.close_connection = True
        # A client sends nothing after the upgrade request until it reads the 101, so no bytes are buffered.
        try:
            while True:
                ready, _, _ = select.select([client, upstream], [], [], 300)
                if not ready:
                    break
                for sock in ready:
                    data = sock.recv(65536)
                    if not data:
                        return
                    (upstream if sock is client else client).sendall(data)
        except OSError:
            pass
        finally:
            with self.server.lock:
                self.server.tunnels.discard(pair)
            for sock in pair:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            upstream.close()

    do_GET = do_POST = _relay


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", required=True, help="stage URL, http://host:port")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--allow", type=int, help="requests forwarded before the first 429 window")
    parser.add_argument("--cooldown", type=float, default=60.0, help="seconds each 429 window lasts")
    parser.add_argument("--no-retry-after", action="store_true", help="answer 429 without a Retry-After header")
    args = parser.parse_args(argv)
    server = Ingress((args.host, args.port), args.target, args.allow, args.cooldown, not args.no_retry_after)
    print(f"ingress on {args.host}:{args.port} -> {args.target}", flush=True)
    try:
        server.serve_forever()
    finally:
        print(f"forwarded {server.forwarded}, rejected {server.rejected}", flush=True)


if __name__ == "__main__":
    main()
