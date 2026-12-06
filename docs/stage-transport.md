# Stage transport: authenticated binary tensors between Spaces

First milestone of the [CPU Spaces research plan](cpu-spaces-algorithm-research.md#1-verify-space-to-space-execution). Hugging Face Spaces expose one HTTPS app port and no private TCP between Spaces, so the llama.cpp RPC worker cannot run across them. This fixture checks that an application-level HTTPS hop between two CPU Basic Spaces can carry pipeline activations correctly, securely, and fast enough. It runs no model.

```text
probe ── HTTPS ── stage A  /v1/relay ── HTTPS ── stage B  /v1/echo
         (client time)        └──── stage-to-stage time ────┘
```

## Design

| Part | File | Behavior |
|---|---|---|
| Frame | [`transport/wire.py`](../transport/wire.py) | `CST1`, a JSON header with dtype, shape, byte count, and SHA-256, then the raw payload. The header can also carry `revision`, `session`, `position`, and `stage`, which later stages validate with `check_context`. Supported dtypes: `f32`, `f16`, `bf16`, `i64`, `i32`, `u8`. |
| Authentication | `wire.sign` / `wire.verify_headers` | HMAC-SHA256 with a shared `STAGE_KEY` of at least 32 bytes. The signature covers the timestamp, method, path with query, body length, and body SHA-256. The server checks it **before** reading the body, then checks the body against the signed digest. It allows 60 s of clock skew. The key never goes over the wire. |
| Server | [`transport/server.py`](../transport/server.py) | Standard library, threaded, HTTP/1.1 keep-alive. It listens on plain HTTP on Spaces, where the platform terminates TLS, and serves HTTPS itself when given a certificate. `/healthz` is public and carries no details. `/v1/info`, `/v1/echo`, and `/v1/relay` require a signature. |
| Restart detection | `X-Stage-Instance` | Every response carries a random ID generated at process start. Relay responses also carry `X-Stage-Next-Instance`. |
| Client | [`transport/client.py`](../transport/client.py) | One persistent connection per stage. It retries once only when an idle keep-alive connection was closed by the peer, which is safe because every endpoint is idempotent. It honors `HTTPS_PROXY`. It sends `Authorization: Bearer` only when an HF token is set for a private Space. |
| Probe | [`transport/probe.py`](../transport/probe.py) | Round trips, credential rejection, timeouts, and payload limits. Writes a JSON report and exits 1 on any failed check. |
| Space | [`spaces/stage-transport/`](../spaces/stage-transport) | Docker Space image (Python 3.12 slim, UID 1000, port 7860) and a deploy script that is a dry run unless given `--apply`. |

Errors are explicit:

| Status | Meaning |
|---|---|
| 401 | Missing, wrong, stale, or wrong-path signature. |
| 400 | The body differs from the signed digest, or the tensor frame is malformed. |
| 408 | The body did not arrive within `STAGE_READ_TIMEOUT`. This is a total deadline, so a trickled upload cannot hold the connection open. |
| 411, 413 | Missing `Content-Length`, or a body larger than `STAGE_MAX_BODY`. |
| 502, 504 | The next stage failed, or did not answer within `STAGE_NEXT_TIMEOUT`. |

For 401, 411, and 413 the server answers, shuts down its write side, and discards input for at most 2 s so the client can read the answer. It never buffers or parses the rejected body.

### Settings

| Variable | Default | Notes |
|---|---|---|
| `STAGE_KEY` | required | Space **secret**. Generate it with `openssl rand -hex 32`. |
| `STAGE_NEXT_URL` | unset | Set on stage A only, for example `https://OWNER-cpu-shard-stage-b.hf.space`. |
| `STAGE_NEXT_KEY` | `STAGE_KEY` | Use a separate key per boundary if needed. |
| `STAGE_NEXT_HF_TOKEN` | unset | Secret for calling a **private** next Space through HF ingress. |
| `STAGE_MAX_BODY` | 67108864 | Bytes. |
| `STAGE_READ_TIMEOUT` / `STAGE_NEXT_TIMEOUT` | 30 / 30 | Seconds. The test Spaces use 10. |
| `STAGE_TEST_HOOKS` | off | `1` allows a signed `?delay_ms=` on echo and relay so the probe can test timeouts. Leave it off outside tests. |
| `STAGE_TLS_CERT` / `STAGE_TLS_KEY` | unset | Local HTTPS. Not used on Spaces. |

## Run locally

Unit and integration tests start two HTTPS stages on loopback with a throwaway self-signed certificate. A relays to B. A third stage relays to a socket that never answers, to test upstream timeouts.

```bash
python3 -m unittest -v transport.test_transport
```

To run the Space image with two containers, TLS between them, and the 2-CPU, 16 GB limits of CPU Basic:

```bash
docker build -f spaces/stage-transport/Dockerfile -t cpu-shard-stage .
mkdir -p tls && openssl req -x509 -newkey rsa:2048 -nodes -days 2 -subj /CN=stage-b \
  -addext "subjectAltName=DNS:stage-a,DNS:stage-b,DNS:localhost" -keyout tls/key.pem -out tls/cert.pem
chmod 644 tls/key.pem   # readable by the container's UID 1000; throwaway test key only
export STAGE_KEY="$(openssl rand -hex 32)"
docker network create stagenet
common="--network stagenet --cpus 2 --memory 16g -v $PWD/tls:/tls:ro -e STAGE_KEY \
  -e STAGE_TLS_CERT=/tls/cert.pem -e STAGE_TLS_KEY=/tls/key.pem -e STAGE_TEST_HOOKS=1 \
  -e STAGE_READ_TIMEOUT=10 -e STAGE_NEXT_TIMEOUT=10"
docker run -d --name stage-b $common cpu-shard-stage
docker run -d --name stage-a $common -p 127.0.0.1:7861:7860 \
  -e STAGE_NEXT_URL=https://stage-b:7860 -e STAGE_NEXT_CAFILE=/tls/cert.pem cpu-shard-stage
python3 -m transport.probe --url https://localhost:7861 --mode relay \
  --cafile tls/cert.pem --output results/local-docker-relay.json
```

## Run on two CPU Basic Spaces

Docker Spaces need a paid Hugging Face plan. The script creates two **public** Spaces on `cpu-basic` hardware, stores `STAGE_KEY` as a secret, and sets the test variables. Public Spaces let stage A call stage B without an HF token. Every endpoint other than `/healthz` still requires the HMAC key. For private Spaces, pass `--private` and add a read token as the `STAGE_NEXT_HF_TOKEN` secret on stage A. The probe then needs `--hf-token-env`.

```bash
python3 -m pip install -r deploy/requirements.txt
hf auth login
export STAGE_KEY="$(openssl rand -hex 32)"
python3 spaces/stage-transport/deploy.py up --owner OWNER            # plan only
python3 spaces/stage-transport/deploy.py up --owner OWNER --apply
# wait for both Spaces to report RUNNING, then:
python3 -m transport.probe --url https://OWNER-cpu-shard-stage-a.hf.space --mode relay \
  --output results/spaces-relay.json
python3 -m transport.probe --url https://OWNER-cpu-shard-stage-b.hf.space --mode direct \
  --skip limits --output results/spaces-direct-b.json
python3 spaces/stage-transport/deploy.py pause --owner OWNER --apply
```

`round_trip_*` runs 30 requests per size, or 10 for 4 MiB and larger, after 3 warm-up requests. Each request carries fresh random bf16 data shaped `[tokens, 4096]`. A request passes only if the returned header and every payload byte match. `stage_to_stage_ms` is A's measured time for its HTTPS call to B, so it excludes the client's own path. It is a **round trip**: B returns the full frame, so the bytes cross the boundary twice.

## Persistent WebSocket between Spaces (model-free fixture)

The HTTPS transport makes one ingress request per hop per token, and the Hugging Face ingress answered Space-to-Space requests with 429 ([capacity attempts](pipeline.md#capacity-qwen3-14b-bf16-on-four-spaces)). The same stage server therefore also speaks a persistent binary WebSocket (`transport/ws.py`, standard library only):
- **Endpoints.** `GET /v1/ws/echo` returns every message. `GET /v1/ws/relay` forwards every message to the next stage's `/v1/ws/echo` over one long-lived connection that it opens itself.
  - The relay reconnects once if that connection drops.
  - It reports a 429 and its `Retry-After` from the next stage inside the reply, without closing the client's connection.
- **Authentication.** The upgrade request is signed with the stage key, like any HTTPS request; private Spaces also get `Authorization: Bearer`.
  - Every message is an envelope: an 8-byte sequence number, an HMAC-SHA256 over the connection nonce, the direction, the sequence and the payload, then a wire frame.
  - A tampered, replayed, reordered or reflected message closes the connection with code 1008.
- **Limits.** Messages up to `STAGE_MAX_BODY`. An idle connection closes after `STAGE_WS_IDLE_TIMEOUT` (300 s); clients keep it alive with pings.
- **Local tests** (`TestWebSocket`, and `test_websocket_relay_over_tls`):
  - echo and relay with identical tensors on one connection;
  - one ingress request for 20 relayed messages;
  - a refused bad signature;
  - tampering and replay;
  - a 429 with `Retry-After` on the upgrade, directly and through the relay;
  - an ingress dropping the connection, reconnected by the relay;
  - the probe comparing both transports and stopping on the 429.

  `transport/fake_ingress.py` passes WebSocket upgrades through and can drop open connections.

**Probe.** `python3 -m transport.ws_probe` sends 10 KiB frames (one bf16 decode token of a 5120-wide model) to stage A at a fixed rate. Over HTTPS it makes one POST per message; over WebSocket it uses one connection. For each transport it records:
- client and A-to-B latency (p50, p90, p99, max);
- upgrades;
- disconnects, with connection lifetime and close code;
- the first 429 with its `Retry-After`, at which point it stops and does not start the next transport.

It refuses non-loopback URLs without `--live`.

**Live comparison: needs approval and an answer from Hugging Face first.** See the [support question](hf-support-space-to-space-429.md). Proposed budget: two paused CPU Basic Spaces (this fixture, no model), 60 messages per transport at 2 per second, stop on the first 429, then pause both:

```bash
python3 spaces/stage-transport/deploy.py up --owner OWNER --private --apply   # then set STAGE_NEXT_HF_TOKEN on stage A
python3 -m transport.ws_probe --url https://OWNER-cpu-shard-stage-a.hf.space --hf-token-env HF_TOKEN \
  --messages 60 --rate 2 --live --output results/transport/ws-vs-https-spaces.json
python3 spaces/stage-transport/deploy.py pause --owner OWNER --apply
```

## Results

### What ran where

| Check | Local loopback (unit tests) | Local Docker, two containers, TLS | Two live CPU Basic Spaces |
|---|---|---|---|
| Byte-exact round trip, direct and relay | pass | pass, 8 KiB–16 MiB | pass, 8 KiB–16 MiB, A→B over public HTTPS |
| Rejects unsigned, wrong-key, stale, and wrong-path signatures (401) | pass | pass | pass |
| Rejects a body that differs from its signature (400) | pass | pass | pass |
| Partial body times out (408) | pass, 1 s | pass, 10.01 s | pass, 10.07 s through HF ingress |
| Trickled body hits the total deadline (408) | pass | not run | not run |
| Client timeout against a slow stage | pass | pass, 2.01 s | pass, 2.14 s |
| Relay bounds its wait on the next stage (504) | pass | pass, 10.02 s | pass, 10.46 s |
| Relay to a silent socket (504) or with no next stage (409) | pass | not run | not run |
| Oversize body rejected | pass, 413 delivered | pass, 413 delivered | rejected, but **HF ingress reset the connection**, so the client never saw the 413 |
| Accepts frames up to 60 MiB | — | pass | pass, 62,914,758-byte frame |
| TLS required and certificate verified | pass | — | HF terminates TLS |
| Instance ID reported, so a restarted next stage is visible | pass | — | pass, see restart below |

All runs took place on December 5, 2026, with the probe defaults. The final runs used the committed code, the same image built from `spaces/stage-transport/Dockerfile`, and `STAGE_READ_TIMEOUT=10`, `STAGE_NEXT_TIMEOUT=10`, and `STAGE_TEST_HOOKS=1`. Raw reports are in [`results/`](../results). An earlier live run before the instance-ID change passed the same 14 checks with an 8 KiB A↔B p50 of 8.1 ms.

### Stage restart on Spaces

Polling A's relay once per second while restarting stage B through the Hub API ([`results/spaces-restart-b.json`](../results/spaces-restart-b.json)):

- B's instance ID changed **6.2 s** after the restart call.
- **16 of 16 relays succeeded. None failed.** The platform kept the old container serving until the new one answered. An earlier 2 s poll over 10 minutes showed the same: 287 of 287 succeeded, and B's log showed a fresh start.

A stage can therefore lose its in-memory state (weights reload, KV cache, sessions) **without any transport error**. The pipeline coordinator must compare `X-Stage-Instance` / `X-Stage-Next-Instance` on every step and restart or replay the session when one changes. Connection errors alone will not reveal a restart.

### Stage platform observed through `/v1/info`

| | Local Docker | Live Space (A and B identical) |
|---|---|---|
| CPU | Xeon @ 2.30 GHz, 4 visible, `--cpus 2` | Xeon Platinum 8375C @ 2.90 GHz. **16 logical CPUs visible, cgroup quota 2.0** |
| ISA | AVX2, AVX-512 (BF16, VNNI), AMX | AVX2, AVX-512F, AVX-512 VNNI. **No AVX-512 BF16, no AMX** |
| Memory | cgroup 16 GiB | **cgroup limit 16.0 GB**. Host `MemAvailable` ranged from 4.0 to 13.5 GB across reads, of 133 GB total |
| Env | — | `CPU_CORES=2`, `MEMORY=16.0G`, `HF_SPACE_GPU_COUNT=0`, no `/dev/nvidia0` |

Implications for the four-stage work:

- **Threads.** `os.cpu_count()` and similar defaults see 16 CPUs on a 2-CPU quota. Set compute threads to 2 explicitly, or read `CPU_CORES`.
- **Memory.** `/proc/meminfo` describes the shared host and fluctuates. Budget each stage from the 16 GB cgroup limit, minus measured overhead.
- **Kernels.** The ISA has VNNI int8 but no native BF16, so bf16 matmuls emulate or convert. Benchmark int8 and fp32 kernel paths before choosing a default.

### Latency (ms) and throughput

On the live side, stage A relays to stage B on Hugging Face CPU Basic. The client runs in a cloud container behind an HTTPS proxy, so the **client** columns include that path. The **A↔B** columns are the stage-to-stage numbers that matter for a pipeline.

| Payload | Live A↔B min / p50 / p95 | Live A↔B MB/s* | Live client→B direct p50 | Live client→A→B p50 | Local Docker A↔B p50 |
|---|---|---|---|---|---|
| 8 KiB (one bf16 token, width 4096) | 4.7 / 6.7 / 64.6 | 2.4 | 42.8 | 50.0 | 0.63 |
| 64 KiB | 5.0 / 7.1 / 8.8 | 17.6 | 50.0 | 56.0 | 0.92 |
| 512 KiB | 10.2 / 14.2 / 19.6 | 70.6 | 55.2 | 67.8 | 2.76 |
| 4 MiB (512-token bf16 prefill) | 46.9 / 67.6 / 87.9 | 118.3 | 134.0 | 208.0 | 24.7 |
| 16 MiB | 195.9 / 256.9 / 304.1 | 124.6 | 417.6 | 759.8 | 99.0 |

\* Bytes in both directions divided by the p50 round-trip time. 30 samples per size up to 512 KiB, 10 above that. The 8 KiB p95 comes from two or three slow requests, so measure the tail again with more samples under pipeline load.

Reading these for the pipeline design:

- A small frame costs about **7 ms p50 per round trip** between Spaces, flat up to 64 KiB. That is per-request overhead through the HF ingress, not bandwidth. A one-way hop takes the same ingress path.
- A sequential four-stage decode makes three forward hops plus the token return. At about 4–7 ms per hop, transport adds roughly **16–28 ms per token**, a ceiling near 35–60 tokens/s before compute. With 2 vCPUs of compute per stage this is unlikely to bound a 4B model, but the p95 tail can.
- Large frames move at about 120 MB/s round trip, roughly 60 MB/s each way. A 4 MiB prefill chunk costs about 35 ms per one-way boundary, so chunked prefill can overlap transfer with compute.
- The ingress accepted 60 MiB frames and did not pass the stage's 413 back to the client. Keep frames below the stage limit and treat a reset on a large upload as a rejection.

## Next

1. Split a small checkpoint into four contiguous layer stages that use this frame and validate `revision`, `session`, and `position` at each stage. Compare greedy tokens and logits with the same model unsharded.
2. Run the same probe from inside the four-stage group under load, then benchmark placement, quantization, batching, and speculative decoding against a matched GPU reference, as listed in the [research plan](cpu-spaces-algorithm-research.md#2-search-and-test-candidate-algorithms).
