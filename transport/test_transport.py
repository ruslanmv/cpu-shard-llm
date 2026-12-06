import contextlib
import http.client
import io
import os
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import time
import unittest

from transport import probe, wire
from transport.client import StageClient, StageError
from transport.server import Config, serve

KEY = b"k" * 32
MIB = 1024 * 1024


def frame(nbytes=8192, **context):
    return wire.encode(os.urandom(nbytes), "bf16", [nbytes // 2], **context)


class TestWire(unittest.TestCase):
    def test_round_trip_keeps_payload_and_context(self):
        payload = os.urandom(4096 * 2 * 3)
        data = wire.encode(payload, "bf16", [3, 4096], revision="abc", session="s1", position=7, stage=2)
        header, decoded = wire.decode(data)
        self.assertEqual(bytes(decoded), payload)
        self.assertEqual(header["shape"], [3, 4096])
        wire.check_context(header, revision="abc", session="s1", position=7)
        with self.assertRaisesRegex(wire.FrameError, "position mismatch"):
            wire.check_context(header, position=8)

    def test_rejects_corruption_and_inconsistent_shapes(self):
        data = bytearray(frame())
        data[-1] ^= 0xFF
        with self.assertRaisesRegex(wire.FrameError, "digest"):
            wire.decode(bytes(data))
        with self.assertRaisesRegex(wire.FrameError, "shape needs"):
            wire.encode(b"\0" * 6, "f32", [2])
        with self.assertRaisesRegex(wire.FrameError, "declares"):
            wire.decode(frame()[:-2])
        with self.assertRaisesRegex(wire.FrameError, "magic"):
            wire.decode(b"XXXX" + frame()[4:])
        with self.assertRaisesRegex(wire.FrameError, "dtype"):
            wire.encode(b"", "f8", [0])

    def test_signature_binds_key_path_body_and_time(self):
        body = frame()
        headers = wire.sign(KEY, "POST", "/v1/echo", body, timestamp=1000)
        verify = wire.verify_headers
        self.assertEqual(verify(KEY, "POST", "/v1/echo", headers, len(body), now=1000), wire.body_digest(body))
        self.assertIsNone(verify(b"x" * 32, "POST", "/v1/echo", headers, len(body), now=1000))
        self.assertIsNone(verify(KEY, "POST", "/v1/relay", headers, len(body), now=1000))
        self.assertIsNone(verify(KEY, "POST", "/v1/echo", headers, len(body) + 1, now=1000))
        self.assertIsNone(verify(KEY, "POST", "/v1/echo", headers, len(body), now=1061))
        self.assertIsNone(verify(KEY, "POST", "/v1/echo", {}, len(body), now=1000))

    def test_short_keys_are_refused(self):
        with self.assertRaises(ValueError):
            Config(b"short")


@unittest.skipUnless(shutil.which("openssl"), "openssl is needed for a local certificate")
class TestStagesOverHttps(unittest.TestCase):
    """Two stages on loopback with TLS: A relays to B."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cert = os.path.join(cls.tmp.name, "cert.pem")
        key = os.path.join(cls.tmp.name, "key.pem")
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                        "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1",
                        "-keyout", key, "-out", cls.cert], check=True, capture_output=True)
        cls.servers = []
        cls.b = cls.start(Config(KEY, name="b", max_body=MIB, read_timeout=1.0, test_hooks=True), key)
        cls.b_url = f"https://127.0.0.1:{cls.b.server_address[1]}"
        cls.a = cls.start(Config(KEY, name="a", max_body=MIB, read_timeout=1.0, next_url=cls.b_url,
                                 next_timeout=1.0, next_cafile=cls.cert, test_hooks=True), key)
        cls.a_url = f"https://127.0.0.1:{cls.a.server_address[1]}"
        # A stage whose next stage accepts TCP but never answers.
        cls.blackhole = socket.socket()
        cls.blackhole.bind(("127.0.0.1", 0))
        cls.blackhole.listen(16)
        hole_url = f"http://127.0.0.1:{cls.blackhole.getsockname()[1]}"
        cls.stuck = cls.start(Config(KEY, name="stuck", next_url=hole_url, next_timeout=1.0), key)
        cls.no_hooks = cls.start(Config(KEY, name="plain"), key)

    @classmethod
    def start(cls, config, key):
        server = serve(config, "127.0.0.1", 0, cls.cert, key)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cls.servers.append(server)
        return server

    @classmethod
    def tearDownClass(cls):
        for server in cls.servers:
            server.shutdown()
            server.server_close()
        cls.blackhole.close()
        cls.tmp.cleanup()

    def client(self, url=None, key=KEY, timeout=5.0):
        return StageClient(url or self.a_url, key, timeout=timeout, cafile=self.cert, use_env_proxy=False)

    def url(self, server):
        return f"https://127.0.0.1:{server.server_address[1]}"

    def test_echo_and_relay_return_identical_tensors_over_one_connection(self):
        client = self.client()
        for size in (2, 8192, 512 * 1024):
            data = frame(size, revision="r1", session="s", position=size)
            for send in (client.echo, client.relay):
                header, payload, timing = send(data)
                self.assertEqual(bytes(payload), data[-size:])
                self.assertEqual(header["position"], size)
                self.assertIn("server_ms", timing)
            self.assertIn("upstream_ms", timing)
        self.assertEqual(client.reconnects, 0)
        self.assertEqual(timing["instance"], self.a.instance)
        self.assertEqual(timing["next_instance"], self.b.instance)
        self.assertNotEqual(self.a.instance, self.b.instance)

    def test_websocket_relay_over_tls(self):
        from transport.ws import WsClient
        with WsClient(self.a_url, KEY, "/v1/ws/relay", timeout=5.0, cafile=self.cert, use_env_proxy=False) as client:
            for _ in range(3):
                sent = frame(10240)
                _, payload, timing = client.exchange(sent)
                self.assertEqual(bytes(payload), bytes(wire.decode(sent)[1]))
            self.assertEqual(client.connects, 1)
            self.assertGreater(timing["upstream_ms"], 0)

    def test_health_is_public_and_info_is_signed(self):
        status, body, _ = self.client().health()
        self.assertEqual((status, body), (200, {"status": "ok"}))
        info = self.client().info()
        self.assertEqual(info["name"], "a")
        self.assertEqual(info["limits"]["max_body"], MIB)
        with self.assertRaises(StageError) as raised:
            self.client(key=b"w" * 32).info()
        self.assertEqual(raised.exception.status, 401)

    def test_rejects_bad_credentials(self):
        data = frame()
        for client, signed in ((self.client(), False), (self.client(key=b"w" * 32), True)):
            status, _, body, _ = client.request("POST", "/v1/echo", data, signed=signed)
            self.assertEqual(status, 401, body)
        stale = wire.sign(KEY, "POST", "/v1/echo", data, timestamp=time.time() - 600)
        self.assertEqual(self.raw("/v1/echo", data, stale)[0], 401)
        # A signature for echo cannot be replayed against relay.
        echo_headers = wire.sign(KEY, "POST", "/v1/echo", data)
        self.assertEqual(self.raw("/v1/relay", data, echo_headers)[0], 401)
        # An oversize body with a bad signature is refused before the size check.
        big = frame(2 * MIB)
        self.assertEqual(self.client(key=b"w" * 32).request("POST", "/v1/echo", big)[0], 401)

    def test_rejects_tampered_body_and_bad_frames(self):
        data = frame()
        headers = wire.sign(KEY, "POST", "/v1/echo", data)
        tampered = data[:-1] + bytes([data[-1] ^ 1])
        self.assertEqual(self.raw("/v1/echo", tampered, headers)[0], 400)
        status, _, body, _ = self.client().request("POST", "/v1/echo", b"not a frame")
        self.assertEqual(status, 400)
        self.assertIn(b"bad tensor frame", body)

    def test_rejects_oversize_body_with_413(self):
        data = frame(MIB)  # payload alone equals the limit; the header pushes it over
        status, _, body, _ = self.client().request("POST", "/v1/echo", data)
        self.assertEqual(status, 413, body)

    def test_partial_body_times_out_with_408(self):
        data = frame(64 * 1024)
        connection = http.client.HTTPSConnection("127.0.0.1", self.a.server_address[1], timeout=10,
                                                 context=ssl.create_default_context(cafile=self.cert))
        started = time.monotonic()
        connection.putrequest("POST", "/v1/echo")
        for name, value in {"Content-Length": str(len(data)), **wire.sign(KEY, "POST", "/v1/echo", data)}.items():
            connection.putheader(name, value)
        connection.endheaders(data[:1000])
        response = connection.getresponse()
        self.assertEqual(response.status, 408)
        self.assertLess(time.monotonic() - started, 3)
        connection.close()

    def test_trickled_body_hits_the_total_deadline(self):
        data = frame(64 * 1024)
        connection = http.client.HTTPSConnection("127.0.0.1", self.a.server_address[1], timeout=10,
                                                 context=ssl.create_default_context(cafile=self.cert))
        connection.putrequest("POST", "/v1/echo")
        for name, value in {"Content-Length": str(len(data)), **wire.sign(KEY, "POST", "/v1/echo", data)}.items():
            connection.putheader(name, value)
        connection.endheaders()
        started = time.monotonic()
        status = None
        for offset in range(0, len(data), 64):
            try:
                connection.send(data[offset:offset + 64])  # 64 bytes every 0.2 s never idles 1 s
            except OSError:
                break
            time.sleep(0.2)
            if time.monotonic() - started > 4:
                break
        try:
            status = connection.getresponse().status
        except (OSError, http.client.HTTPException):
            pass
        self.assertEqual(status, 408)
        self.assertLess(time.monotonic() - started, 3)
        connection.close()

    def test_client_timeout_and_relay_upstream_timeout(self):
        client = self.client(timeout=0.5)
        started = time.monotonic()
        with self.assertRaises((TimeoutError, socket.timeout)):
            client.echo(frame(), delay_ms=2000)
        self.assertLess(time.monotonic() - started, 1.5)
        # A's next stage (B) is slower than A's 1 s next_timeout.
        started = time.monotonic()
        with self.assertRaises(StageError) as raised:
            self.client().relay(frame(), delay_ms=3000)
        self.assertEqual(raised.exception.status, 504)
        self.assertLess(time.monotonic() - started, 2.5)
        # A relay still works afterwards on a fresh upstream connection.
        self.client().relay(frame())

    def test_relay_to_silent_or_missing_stage_fails_fast(self):
        started = time.monotonic()
        with self.assertRaises(StageError) as raised:
            self.client(self.url(self.stuck)).relay(frame())
        self.assertEqual(raised.exception.status, 504)
        self.assertLess(time.monotonic() - started, 2.5)
        with self.assertRaises(StageError) as raised:
            self.client(self.url(self.no_hooks)).relay(frame())
        self.assertEqual(raised.exception.status, 409)

    def test_delay_hook_is_off_unless_enabled(self):
        with self.assertRaises(StageError) as raised:
            self.client(self.url(self.no_hooks)).echo(frame(), delay_ms=10)
        self.assertEqual(raised.exception.status, 403)

    def test_tls_is_required_and_verified(self):
        port = self.a.server_address[1]
        insecure = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        with self.assertRaises((http.client.HTTPException, OSError)):
            insecure.request("GET", "/healthz")
            insecure.getresponse()
        untrusted = StageClient(self.a_url, KEY, timeout=3, use_env_proxy=False)
        with self.assertRaises(ssl.SSLCertVerificationError):
            untrusted.health()

    def test_probe_cli_passes_against_local_relay(self):
        os.environ["PROBE_TEST_KEY"] = KEY.decode()
        output = os.path.join(self.tmp.name, "report.json")
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = probe.main(["--url", self.a_url, "--mode", "relay", "--key-env", "PROBE_TEST_KEY",
                               "--cafile", self.cert, "--iterations", "3", "--warmup", "1",
                               "--sizes", "8192,65536", "--sweep", "262144",
                               "--client-timeout-check", "0.5"])
        self.assertEqual(code, 0, stdout.getvalue())

    def raw(self, path, body, headers):
        connection = http.client.HTTPSConnection("127.0.0.1", self.a.server_address[1], timeout=5,
                                                 context=ssl.create_default_context(cafile=self.cert))
        try:
            connection.request("POST", path, body=body, headers=headers)
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()


class TestWebSocket(unittest.TestCase):
    """Persistent binary WebSocket between two stages: A relays to B through a fake ingress."""

    @classmethod
    def setUpClass(cls):
        from transport.fake_ingress import Ingress
        cls.servers = []
        cls.b = cls.start(Config(KEY, name="b", max_body=MIB, ws_idle_timeout=5.0))
        cls.ingress = Ingress(("127.0.0.1", 0), f"http://127.0.0.1:{cls.b.server_address[1]}", cooldown=2)
        threading.Thread(target=cls.ingress.serve_forever, daemon=True).start()
        cls.servers.append(cls.ingress)
        cls.b_url = f"http://127.0.0.1:{cls.ingress.server_address[1]}"
        cls.a = cls.start(Config(KEY, name="a", max_body=MIB, next_url=cls.b_url, next_timeout=2.0,
                                 ws_idle_timeout=5.0))
        cls.a_url = f"http://127.0.0.1:{cls.a.server_address[1]}"

    @classmethod
    def start(cls, config):
        server = serve(config, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cls.servers.append(server)
        return server

    @classmethod
    def tearDownClass(cls):
        for server in cls.servers:
            server.shutdown()
            server.server_close()

    def setUp(self):
        with self.ingress.lock:
            self.ingress.limited_until, self.ingress.allow = 0.0, None

    def client(self, path="/v1/ws/relay", url=None, key=KEY):
        from transport.ws import WsClient
        client = WsClient(url or self.a_url, key, path, timeout=5.0, use_env_proxy=False)
        self.addCleanup(client.close)
        return client

    def test_echo_and_relay_keep_one_connection_and_identical_tensors(self):
        for path in ("/v1/ws/echo", "/v1/ws/relay"):
            client = self.client(path)
            for size in (8, 10240, 512 * 1024):
                sent = frame(size, session="s", position=3)
                header, payload, timing = client.exchange(sent)
                self.assertEqual(bytes(payload), bytes(wire.decode(sent)[1]))
                if path.endswith("relay"):
                    self.assertGreater(timing["upstream_ms"], 0)
                    self.assertEqual(header["options"]["upstream_connects"], 1)
            self.assertEqual(client.connects, 1)
            self.assertGreater(client.ping(), 0)

    def test_relay_reaches_b_with_one_ingress_request(self):
        forwarded = self.ingress.forwarded
        client = self.client()
        for _ in range(20):
            client.exchange(frame(10240))
        self.assertEqual(self.ingress.forwarded - forwarded, 1)  # one upgrade, then the open connection

    def test_bad_signature_is_refused_before_upgrade(self):
        with self.assertRaises(StageError) as caught:
            self.client(key=b"x" * 32).exchange(frame())
        self.assertEqual(caught.exception.status, 401)

    def test_tampered_or_replayed_message_closes_the_connection(self):
        from transport import ws
        client = self.client("/v1/ws/echo")
        client.connect()
        sealed = client.out.seal(frame())
        client.conn.send(ws.OP_BINARY, sealed[:-1] + bytes([sealed[-1] ^ 1]))
        with self.assertRaises(ws.WsClosed) as caught:
            client.conn.recv()
        self.assertEqual(caught.exception.code, 1008)
        client = self.client("/v1/ws/echo")
        client.exchange(frame())
        client.conn.send(ws.OP_BINARY, sealed)  # sequence 1 again
        with self.assertRaises(ws.WsClosed):
            client.conn.recv()

    def test_429_on_upgrade_reaches_the_client_with_retry_after(self):
        self.ingress.limit_now(2)
        with self.assertRaises(StageError) as caught:
            self.client("/v1/ws/echo", url=self.b_url).exchange(frame())
        self.assertEqual((caught.exception.status, caught.exception.retry_after), (429, 2.0))
        # Through A: the relay reports the 429 and Retry-After inside the reply, without closing.
        client = self.client()
        with self.assertRaises(StageError) as caught:
            client.exchange(frame())
        self.assertEqual(caught.exception.status, 429)
        self.assertIsNotNone(caught.exception.retry_after)

    def test_dropped_connection_is_reconnected_by_the_relay(self):
        client = self.client()
        client.exchange(frame())
        self.assertGreaterEqual(self.ingress.drop_connections(), 1)
        header, _, _ = client.exchange(frame())
        self.assertEqual(header["options"]["upstream_connects"], 2)

    def test_probe_compares_https_and_websocket_and_stops_on_429(self):
        from transport import ws_probe
        report = ws_probe.run(self.a_url, KEY, modes=("https", "ws"), messages=10, rate=0, nbytes=10240,
                              use_env_proxy=False)
        for mode in ("https", "ws"):
            self.assertEqual(report["modes"][mode]["completed"], 10, report)
            self.assertIsNone(report["modes"][mode]["stopped"])
        self.assertEqual(report["modes"]["ws"]["upgrades"], 1)
        with self.ingress.lock:
            self.ingress.allow = self.ingress.forwarded + 3
        report = ws_probe.run(self.a_url, KEY, modes=("https",), messages=10, rate=0, nbytes=10240,
                              use_env_proxy=False)
        stopped = report["modes"]["https"]["stopped"]
        self.assertEqual(stopped["status"], 429)
        self.assertEqual(report["modes"]["https"]["completed"], 3)
        self.assertIsNotNone(stopped["retry_after"])
