#!/usr/bin/env python3
"""Check and benchmark a stage endpoint: round trips, auth, timeouts, size limits.

Direct mode sends frames to one stage's /v1/echo. Relay mode sends them to the
first stage's /v1/relay, which forwards each frame to the next stage and reports
the stage-to-stage time separately from the client's time.

Writes a JSON report. Exits 1 if any check fails.
"""

import argparse
import datetime
import json
import os
import platform
import socket
import statistics
import sys
import time

from transport import wire
from transport.client import FRAME_TYPE, StageClient, StageError

KIB, MIB = 1024, 1024 * 1024
HIDDEN = 4096  # Example hidden width; one bf16 decode token is 8 KiB per boundary.
DEFAULT_SIZES = [8 * KIB, 64 * KIB, 512 * KIB, 4 * MIB, 16 * MIB]


def make_frame(nbytes, position=0):
    if nbytes % (2 * HIDDEN) == 0:
        shape = [nbytes // (2 * HIDDEN), HIDDEN]
    else:
        shape = [nbytes // 2]
        nbytes = shape[0] * 2
    return wire.encode(os.urandom(nbytes), "bf16", shape, revision="probe", session="probe",
                       position=position, stage=0)


def percentile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def summarize(values):
    if not values:
        return None
    return {"n": len(values), "min": round(min(values), 3), "p50": round(statistics.median(values), 3),
            "p95": round(percentile(values, 0.95), 3), "max": round(max(values), 3)}


class Probe:
    def __init__(self, args):
        self.args = args
        self.key = os.environ[args.key_env].encode()
        self.mode = args.mode
        self.checks = []
        self.client = self.new_client()

    def new_client(self, key=None, timeout=None):
        return StageClient(self.args.url, key or self.key, timeout=timeout or self.args.timeout,
                           cafile=self.args.cafile, hf_token=os.environ.get(self.args.hf_token_env or "", None))

    def check(self, check_name, passed, **detail):
        self.checks.append({"name": check_name, "passed": bool(passed), **detail})
        mark = "PASS" if passed else "FAIL"
        print(f"{mark} {check_name} {json.dumps(detail, default=str)[:300]}", flush=True)
        return passed

    def send(self, frame, client=None, delay_ms=0):
        client = client or self.client
        return (client.relay if self.mode == "relay" else client.echo)(frame, delay_ms=delay_ms)

    @property
    def path(self):
        return "/v1/relay" if self.mode == "relay" else "/v1/echo"

    # Checks ---------------------------------------------------------------

    def health_and_info(self):
        status, body, elapsed = self.client.health()
        self.check("health", status == 200 and body.get("status") == "ok", ms=round(elapsed, 3))
        try:
            info = self.client.info()
        except StageError as error:
            self.check("info", False, error=str(error))
            return {}
        self.check("info", True, name=info.get("name"), cpu=info.get("cpu"), gpu_visible=info.get("gpu_visible"))
        return info

    def round_trips(self, sizes, iterations, warmup):
        results = []
        for size in sizes:
            count = iterations if size < 4 * MIB else max(3, iterations // 3)
            client_ms, upstream_ms, server_ms, errors = [], [], [], []
            correct = 0
            for index in range(warmup + count):
                frame = make_frame(size, position=index)
                sent, _ = wire.decode(frame)
                try:
                    header, payload, timing = self.send(frame)
                except (StageError, wire.FrameError, OSError) as error:
                    errors.append(f"{type(error).__name__}: {error}"[:200])
                    self.client.close()
                    continue
                ok = header == sent and payload == frame[-len(payload):] if payload else header == sent
                if index < warmup:
                    continue
                correct += ok
                client_ms.append(timing["client_ms"])
                if "upstream_ms" in timing:
                    upstream_ms.append(timing["upstream_ms"])
                if "server_ms" in timing:
                    server_ms.append(timing["server_ms"])
            frame_bytes = len(make_frame(size))
            row = {"payload_bytes": size, "frame_bytes": frame_bytes, "requests": count,
                   "correct": correct, "errors": errors[:3], "client_ms": summarize(client_ms),
                   "stage_to_stage_ms": summarize(upstream_ms), "server_ms": summarize(server_ms)}
            if client_ms:
                # Echo moves the frame both ways.
                row["client_MBps"] = round(2 * frame_bytes / MIB / (statistics.median(client_ms) / 1000), 2)
            if upstream_ms:
                row["stage_to_stage_MBps"] = round(2 * frame_bytes / MIB / (statistics.median(upstream_ms) / 1000), 2)
            results.append(row)
            self.check(f"round_trip_{size}B", correct == count and not errors,
                       correct=correct, requests=count, p50_ms=row["client_ms"] and row["client_ms"]["p50"],
                       stage_to_stage_p50_ms=row["stage_to_stage_ms"] and row["stage_to_stage_ms"]["p50"])
        return results

    def auth(self):
        frame = make_frame(8 * KIB)
        cases = {}
        status, _, _, _ = self.new_client().request("POST", self.path, frame, signed=False)
        cases["unsigned"] = status
        status, _, _, _ = self.new_client(key=os.urandom(32)).request("POST", self.path, frame)
        cases["wrong_key"] = status
        stale = self.new_client()
        headers = wire.sign(self.key, "POST", self.path, frame, timestamp=time.time() - 3600)
        cases["stale_timestamp"] = self._raw(stale, "POST", self.path, frame, headers)[0]
        other = wire.sign(self.key, "POST", "/v1/other", frame)
        cases["signature_for_other_path"] = self._raw(self.new_client(), "POST", self.path, frame, other)[0]
        status, _, _, _ = self.new_client().request("GET", "/v1/info", signed=False)
        cases["info_unsigned"] = status
        self.check("rejects_bad_credentials", all(code == 401 for code in cases.values()), statuses=cases)
        tampered = bytearray(frame)
        tampered[-1] ^= 1
        headers = wire.sign(self.key, "POST", self.path, frame)  # signed for the original body
        status = self._raw(self.new_client(), "POST", self.path, bytes(tampered), headers)[0]
        self.check("rejects_tampered_body", status == 400, status=status)
        return {**cases, "tampered_body": status}

    @staticmethod
    def _raw(client, method, path, body, headers):
        connection = client._connect()
        try:
            all_headers = {"Content-Type": FRAME_TYPE, "Content-Length": str(len(body)), **headers}
            if client.hf_token:
                all_headers["Authorization"] = f"Bearer {client.hf_token}"
            connection.request(method, client.base_path + path, body=body, headers=all_headers)
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def timeouts(self, info):
        results = {}
        limits = info.get("limits", {})
        # 1. The stage stops waiting for a body that never finishes.
        read_timeout = limits.get("read_timeout", 30)
        frame = make_frame(64 * KIB)
        client = self.new_client(timeout=read_timeout + 30)
        connection = client._connect()
        headers = {"Content-Type": FRAME_TYPE, "Content-Length": str(len(frame)),
                   **wire.sign(self.key, "POST", self.path, frame)}
        if client.hf_token:
            headers["Authorization"] = f"Bearer {client.hf_token}"
        started = time.perf_counter()
        try:
            connection.putrequest("POST", client.base_path + self.path, skip_accept_encoding=True)
            for name, value in headers.items():
                connection.putheader(name, value)
            connection.endheaders(frame[: len(frame) // 2])
            response = connection.getresponse()
            status = response.status
            response.read()
        except (OSError, Exception) as error:  # noqa: BLE001 - recorded, not raised
            status = f"{type(error).__name__}"
        finally:
            connection.close()
        elapsed = time.perf_counter() - started
        results["partial_body"] = {"status": status, "seconds": round(elapsed, 2), "read_timeout": read_timeout}
        self.check("stage_times_out_partial_body",
                   status in (408, 400, 499, 502, 504) or status == "RemoteDisconnected",
                   **results["partial_body"])
        if not info.get("test_hooks"):
            self.check("timeout_hooks", False, error="stage runs without STAGE_TEST_HOOKS=1")
            return results
        # 2. The client gives up on a stage that does not answer in time.
        quick = self.new_client(timeout=self.args.client_timeout_check)
        started = time.perf_counter()
        try:
            self.send(make_frame(8 * KIB), client=quick, delay_ms=int(self.args.client_timeout_check * 3000))
            outcome = "answered"
        except (TimeoutError, socket.timeout):
            outcome = "timeout"
        except (StageError, OSError) as error:
            outcome = f"{type(error).__name__}: {error}"[:200]
        elapsed = time.perf_counter() - started
        results["client_timeout"] = {"outcome": outcome, "seconds": round(elapsed, 2),
                                     "timeout": self.args.client_timeout_check}
        self.check("client_times_out_slow_stage", outcome == "timeout"
                   and elapsed < self.args.client_timeout_check + 5, **results["client_timeout"])
        # 3. In relay mode the first stage bounds its wait on the next stage.
        if self.mode == "relay":
            next_timeout = limits.get("next_timeout", 30)
            slow = self.new_client(timeout=next_timeout + 60)
            started = time.perf_counter()
            try:
                self.send(make_frame(8 * KIB), client=slow, delay_ms=int((next_timeout + 5) * 1000))
                outcome = 200
            except StageError as error:
                outcome = error.status
            except (OSError, TimeoutError) as error:
                outcome = type(error).__name__
            elapsed = time.perf_counter() - started
            results["relay_upstream_timeout"] = {"status": outcome, "seconds": round(elapsed, 2),
                                                 "next_timeout": next_timeout}
            self.check("relay_bounds_next_stage_wait", outcome == 504 and elapsed < next_timeout + 10,
                       **results["relay_upstream_timeout"])
        return results

    def size_limits(self, info, sweep):
        results = {"accepted": [], "rejected": []}
        max_body = info.get("limits", {}).get("max_body")
        for size in sweep:
            frame = make_frame(size)
            if max_body and len(frame) > max_body:
                continue
            try:
                self.send(frame, client=self.new_client(timeout=max(self.args.timeout, 120)))
                results["accepted"].append(len(frame))
            except (StageError, OSError, wire.FrameError) as error:
                results["rejected"].append({"frame_bytes": len(frame), "error": str(error)[:200]})
        if max_body:
            over = make_frame(max_body - 4 * KIB)  # header pushes it just past the limit
            while len(over) <= max_body:
                over = make_frame(len(over) + 2 * KIB)
            client = self.new_client(timeout=120)
            try:
                status = client.request("POST", self.path, over)[0]
            except OSError as error:
                # The stage answers 413 and closes before the body is sent;
                # some clients see the close while still writing.
                status = f"closed: {type(error).__name__}"
            results["over_limit"] = {"frame_bytes": len(over), "max_body": max_body, "status": status,
                                     "response_delivered": status == 413}
            self.check("rejects_oversize_body", status == 413 or str(status).startswith("closed"), **results["over_limit"])
        self.check("accepts_payload_sweep", not results["rejected"],
                   largest=max(results["accepted"], default=0), rejected=results["rejected"][:2])
        return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True, help="first stage base URL")
    parser.add_argument("--mode", choices=("direct", "relay"), default="direct")
    parser.add_argument("--key-env", default="STAGE_KEY")
    parser.add_argument("--hf-token-env", help="env var with a HF token for private Spaces")
    parser.add_argument("--cafile", help="CA bundle for a self-signed local certificate")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--client-timeout-check", type=float, default=2.0)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--sizes", default=",".join(map(str, DEFAULT_SIZES)))
    parser.add_argument("--sweep", default=",".join(map(str, [1 * MIB, 8 * MIB, 32 * MIB, 60 * MIB])))
    parser.add_argument("--skip", default="", help="comma list of: timeouts,limits")
    parser.add_argument("--label", default="")
    parser.add_argument("--output", help="write the JSON report here")
    args = parser.parse_args(argv)
    skip = set(filter(None, args.skip.split(",")))

    probe = Probe(args)
    started = datetime.datetime.now(datetime.timezone.utc)
    report = {"label": args.label, "url": args.url, "mode": args.mode,
              "started": started.isoformat(timespec="seconds"),
              "client": {"host": platform.node(), "python": platform.python_version(),
                         "proxy": probe.client.proxy is not None}}
    info = probe.health_and_info()
    report["stage_info"] = info
    report["round_trips"] = probe.round_trips([int(s) for s in args.sizes.split(",")], args.iterations, args.warmup)
    report["auth"] = probe.auth()
    if "timeouts" not in skip:
        report["timeouts"] = probe.timeouts(info)
    if "limits" not in skip:
        report["size_limits"] = probe.size_limits(info, [int(s) for s in args.sweep.split(",")])
    report["reconnects"] = probe.client.reconnects
    report["checks"] = probe.checks
    report["passed"] = all(check["passed"] for check in probe.checks)
    if args.output:
        with open(args.output, "w") as handle:
            json.dump(report, handle, indent=2)
    print(f"{'PASSED' if report['passed'] else 'FAILED'}: "
          f"{sum(c['passed'] for c in probe.checks)}/{len(probe.checks)} checks")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
