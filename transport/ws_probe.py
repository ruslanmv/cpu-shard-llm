#!/usr/bin/env python3
"""Compare HTTPS and a persistent WebSocket for Space-to-Space hops, model-free, and stop on the first 429.

Sends small tensor frames (10 KiB, one bf16 decode token of a 5120-wide model) to stage A, which relays
each one to stage B: over HTTPS, one POST /v1/relay per message (A makes one POST per message to B);
over WebSocket, one connection to A's /v1/ws/relay (A keeps one connection to B's /v1/ws/echo).
Records client and A-to-B latency, upgrades, disconnects with connection lifetime and close code,
and the first 429 with its Retry-After, at which point that mode stops.

Local run (two stage processes and the fake ingress, nothing leaves the machine):

    python3 -m transport.ws_probe --url http://127.0.0.1:7860 --messages 60 --rate 2

A live run needs --live and approval for the stated budget: stage A and B are Spaces with STAGE_NEXT_URL
on A pointing at B (spaces/stage-transport/deploy.py), and the budget is --messages per mode.
"""

import argparse
import datetime
import json
import os
import statistics
import time
import urllib.parse

from transport import wire
from transport.client import StageClient, StageError
from transport.ws import WsClient, WsClosed, WsProtocolError

HIDDEN = 5120


def make_frame(nbytes, position):
    count = max(nbytes // 2, 1)
    shape = [count // HIDDEN, HIDDEN] if count % HIDDEN == 0 else [count]
    return wire.encode(os.urandom(2 * count), "bf16", shape, session="ws-probe", position=position, stage=0)


def summary(values):
    if not values:
        return None
    ordered = sorted(values)
    pick = lambda q: round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 3)  # noqa: E731
    return {"n": len(values), "p50": pick(0.5), "p90": pick(0.9), "p99": pick(0.99), "max": round(ordered[-1], 3),
            "mean": round(statistics.fmean(values), 3)}


def run_mode(mode, url, key, messages, rate, nbytes, hf_token=None, cafile=None, use_env_proxy=True,
             timeout=30.0, max_reconnects=3, max_errors=3, log=lambda *_: None):
    client_ms, upstream_ms, errors, disconnects = [], [], [], []
    stopped, completed, streak = None, 0, 0
    if mode == "https":
        client = StageClient(url, key, timeout=timeout, cafile=cafile, hf_token=hf_token, use_env_proxy=use_env_proxy)
    else:
        client = WsClient(url, key, "/v1/ws/relay", timeout=timeout, cafile=cafile, hf_token=hf_token,
                          use_env_proxy=use_env_proxy)
    started = time.monotonic()
    try:
        for index in range(messages):
            if rate > 0:
                delay = started + index / rate - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            sent = make_frame(nbytes, index)
            try:
                header, payload, timing = client.relay(sent) if mode == "https" else client.exchange(sent)
            except StageError as error:
                if error.status == 429:
                    stopped = {"at_message": index, "status": 429, "retry_after": error.retry_after,
                               "detail": error.detail[:200], "elapsed_s": round(time.monotonic() - started, 2)}
                    log(f"{mode}: 429 at message {index}, Retry-After {error.retry_after}; stopping")
                    break
                errors.append({"at_message": index, "status": error.status, "detail": error.detail[:200]})
                streak += 1
            except (WsClosed, WsProtocolError, OSError) as error:
                if mode == "ws":
                    disconnects.append({"at_message": index, "lifetime_s": round(client.lifetime_s() or 0, 2),
                                        "code": getattr(error, "code", None), "error": str(error)[:120]})
                    client.close()
                    if len(disconnects) > max_reconnects:
                        stopped = {"at_message": index, "reason": "too many disconnects"}
                        break
                errors.append({"at_message": index, "error": f"{type(error).__name__}: {error}"[:200]})
                streak += 1
            else:
                if bytes(payload) != bytes(wire.decode(sent)[1]):
                    errors.append({"at_message": index, "error": "payload changed"})
                    streak += 1
                else:
                    completed, streak = completed + 1, 0
                    client_ms.append(timing["client_ms"])
                    if timing.get("upstream_ms") is not None:
                        upstream_ms.append(float(timing["upstream_ms"]))
            if streak >= max_errors:
                stopped = {"at_message": index, "reason": f"{max_errors} errors in a row"}
                break
    finally:
        lifetime = client.lifetime_s() if mode == "ws" else None
        client.close()
    return {"mode": mode, "messages": messages, "completed": completed, "stopped": stopped,
            "duration_s": round(time.monotonic() - started, 2), "client_ms": summary(client_ms),
            "a_to_b_ms": summary(upstream_ms), "errors": errors[:20], "error_count": len(errors),
            "disconnects": disconnects, "upgrades": client.connects if mode == "ws" else None,
            "final_connection_lifetime_s": round(lifetime, 2) if lifetime is not None else None,
            "requests_to_a": completed + len(errors) + (1 if stopped and "status" in stopped else 0)
            if mode == "https" else (client.connects if mode == "ws" else None)}


def run(url, key, modes=("https", "ws"), messages=60, rate=2.0, nbytes=10240, **kwargs):
    report = {"url_host": urllib.parse.urlsplit(url).hostname, "messages_per_mode": messages, "rate_per_s": rate,
              "bytes": nbytes, "started": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
              "modes": {}}
    for mode in modes:
        result = run_mode(mode, url, key, messages, rate, nbytes, **kwargs)
        report["modes"][mode] = result
        if result["stopped"] and result["stopped"].get("status") == 429:
            report["stopped_on_429"] = mode
            break  # the ingress said stop: do not start the next mode
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True, help="stage A base URL")
    parser.add_argument("--modes", default="https,ws")
    parser.add_argument("--messages", type=int, default=60, help="budget per mode")
    parser.add_argument("--rate", type=float, default=2.0, help="messages per second, 0 for back to back")
    parser.add_argument("--bytes", type=int, default=10240)
    parser.add_argument("--key-env", default="STAGE_KEY")
    parser.add_argument("--hf-token-env", help="env var with a Hugging Face token for private Spaces")
    parser.add_argument("--cafile")
    parser.add_argument("--live", action="store_true", help="required for any host other than loopback")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    host = urllib.parse.urlsplit(args.url).hostname
    if host not in ("127.0.0.1", "localhost", "::1") and not args.live:
        parser.error("this would call a remote stage; pass --live once the run is approved")
    key = os.environ.get(args.key_env, "")
    if len(key) < 32:
        parser.error(f"{args.key_env} must hold the stage key")
    hf_token = os.environ.get(args.hf_token_env) if args.hf_token_env else None
    report = run(args.url, key, tuple(m for m in args.modes.split(",") if m), args.messages, args.rate, args.bytes,
                 hf_token=hf_token, cafile=args.cafile, log=lambda m: print(m, flush=True))
    text = json.dumps(report, indent=1)
    if args.output:
        with open(args.output, "w") as handle:
            handle.write(text)
    print(text)
    return 1 if report.get("stopped_on_429") else 0


if __name__ == "__main__":
    raise SystemExit(main())
