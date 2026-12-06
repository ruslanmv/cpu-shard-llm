# Development handoff

## Current state

The [four-node rollout plan](four-node-rollout.md) and the [local and cloud runbooks](../README.md) are in `main`. The starting runtime pins llama.cpp `b12977`, launches a CPU RPC worker on the coordinator, and connects to the configured peers over private TCP. Run instructions and API names are in the README.

The existing smoke test served SmolLM2 with model weights and KV cache on four CPU worker processes on one machine. Authentication, model discovery, JSON chat, and SSE chat passed locally through OllaBridge Cloud. A four-physical-PC benchmark and live Hugging Face Jobs pilot are still pending. Hugging Face submission, partial rollback, and cancellation have mocked coverage in CI.

| File | Role |
|---|---|
| [`runtime/launch.py`](../runtime/launch.py) | Builds the ordered RPC list, launches the worker and inference server, and supervises child processes. |
| [`runtime/Dockerfile`](../runtime/Dockerfile) and [`compose.yaml`](../compose.yaml) | Pin the CPU binaries and provide the four-worker local fixture. Compose publishes the HTTP API on host loopback. |
| [`integrations/ollabridge/verify.py`](../integrations/ollabridge/verify.py) | Checks direct API auth, model discovery, JSON chat, and SSE. Accepts an OllaBridge gateway URL to check routed traffic. |
| [`deploy/hf_jobs.py`](../deploy/hf_jobs.py) and [`deploy/test_hf_jobs.py`](../deploy/test_hf_jobs.py) | Plan, start, inspect, and stop a private group of CPU Jobs, with mocked lifecycle tests. |
| [`.github/workflows/checks.yml`](../.github/workflows/checks.yml) | Runs launcher tests, syntax checks, and Compose configuration validation. |

## Spaces transport: done

The [stage transport](stage-transport.md) carries signed binary tensor frames between Spaces over HTTPS. It passed byte-exact round trips, credential rejection, timeouts, and payload limits in local tests, in two Docker containers, and on two live CPU Basic Spaces. Between Spaces it measured 6.7 ms p50 for an 8 KiB round trip and 67.6 ms for 4 MiB. Restarting a Space caused no failed requests, so stages must detect state loss through the `X-Stage-Instance` header. The Spaces see 16 CPUs on a 2-CPU quota, and their `/proc/meminfo` describes the host, so stages must set their thread count and memory budget explicitly. The next Spaces milestone is the four-stage layer split with output equality against the unsharded model.

## Spaces layer pipeline: done

The [layer pipeline](pipeline.md) splits one checkpoint into contiguous layer stages on separate CPU Basic Spaces, with stage 0 serving the OpenAI chat API.
- **Correctness:** greedy output was token-identical to unsharded transformers in 8 of 8 prompts, locally and on four live Spaces (Qwen3-0.6B). A stage restart mid-generation recovers by replaying the session.
- **Qwen3-4B results:**
  - The best four-Space setting decodes at 2.2–2.5 tok/s (int8w, bf16 activations between stages).
  - llama.cpp Q8_0 on one Space reaches 4.0 tok/s at the same quality floor.
  - The ZeroGPU bf16 reference reaches 39.7 tok/s.
- **Why:** splitting a dense model buys memory, not speed, because stages run one after another.

The next candidate is a mixture-of-experts model whose int8 weights need several Spaces but whose active parameters are small, Qwen3-30B-A3B-Instruct-2507. It needs mixture-of-experts layers in `pipeline/model.py`, or llama.cpp RPC carried over the stage transport. Open issue: two live speculative-decoding runs dropped a connection at stage 0. Speculative decoding is now off by default; capture the Space logs on the next run that enables it.

Research tooling for later sessions is in `tools/research/`, `tools/mcp/server.py` (registered in `.mcp.json`), `spaces/zerogpu-reference/`, and the `cpu-shard-research` skill. Pause every Space after a live run.

## Streaming and recovery: done (local fixtures)

This work used only local processes; no hosted Space was woken or changed. See [Recovery and streaming](pipeline.md#recovery-and-streaming).
- **Readiness.** `/health`, `/v1/models`, and new chats require a verified chain: one immutable 40-hex revision, every stage in order, and layer ranges that cover the model exactly once, matching `STAGE_RANGES` if it is set. The probe is bounded by `CPU_MESH_READY_TIMEOUT`. Otherwise those endpoints return 503 `pipeline_unavailable` with `Retry-After` and the reason. New requests with a stage down fail in milliseconds instead of after 60 s.
- **Request limits.** Validation, body size (413), prompt plus output against the context (400), and concurrent generations (429, at most `STAGE_MAX_SESSIONS`) are all checked before any stage is called. Prefill and the first token still come before SSE headers. A failure mid-stream sends an error event and no `[DONE]`. Stop strings that span streamed chunks are never partly sent.
- **Exact replay.** Replay keeps the original prefill and decode boundaries and checks every replayed result. `TestInt8ReplayTokens` runs real int8w weights in CI. It compares resumed tokens with an uninterrupted run, and it fails on the earlier one-batch replay. `TestInt8ReplayOnQwen3` still needs `CPU_SHARD_QWEN3_06B_STAGES`; it passed 8 of 8.
- **Speculative decoding stays opt-in** until the live stage-0 disconnects are explained; capture the Space logs on the next run that enables it.
- **Evidence.** The four-stage SmolLM2 smoke test passed the OllaBridge verifier, directly and through the OllaBridge Cloud adapter. The local failure runs are listed in the [correctness table](pipeline.md#correctness).

## Qwen3-14B bf16 capacity test: capacity shown, benchmark blocked by ingress 429

On December 6, four live CPU Basic Spaces loaded Qwen3-14B bf16 (about 29.5 GB, layout 0-11,11-22,22-32,32-40). Each stage held 6.6–7.7 GB resident, with a peak of 9.4–10.7 GB. The verified chain served a request: 30.9 s TTFT for 14 prompt tokens and 0.40 tok/s decode. The GPU reference reaches 23.9 tok/s and 24/24 QA.

After that first request, the Hugging Face ingress answered Space-to-Space calls with HTTP 429 for at least 7 minutes, and readiness returned 503. Records: [`capacity-qwen3-14b-attempt2.json`](../results/pipeline/capacity-qwen3-14b-attempt2.json), and attempt 1 in [`capacity-qwen3-14b-attempt1.json`](../results/pipeline/capacity-qwen3-14b-attempt1.json). The Spaces are paused.

**Attempt 3, with a read token:** the operator set `STAGE_NEXT_HF_TOKEN` on all four Spaces. Readiness passed, but the first `/v1/forward` from stage 0 to stage 1 got 429 at the ingress, even though it was authenticated, and every call between Spaces failed for at least 9 minutes after ([`capacity-qwen3-14b-attempt3.json`](../results/pipeline/capacity-qwen3-14b-attempt3.json)). The Spaces are paused.

**Options, each needing the operator's approval before waking the Spaces:**
1. Retry once after a day, in case the limit is a daily volume.
2. Ask Hugging Face whether Space-to-Space traffic has a documented limit.
3. Use fewer hops per token: Qwen3-14B int8w (about 15 GB) on two Spaces makes one Space-to-Space call per token instead of three.
4. Use a transport that does not pass through the Space ingress for every token.

## Local research, December 6: Qwen3-30B-A3B and Qwen3-14B int8w

All measured locally; no Space was used. Details: [pipeline.md](pipeline.md#qwen3-30b-a3b-and-qwen3-14b-int8w-local-measurements-december-6).
- **Qwen3-30B-A3B quality** (streamed through `pipeline.quality --repo`): int8w with bf16 between stages reaches top-1 97.26% and KL 0.0031 against fp32. bf16 itself reaches 97.33%, so int8w equals bf16; neither meets the fp32 top-1 floor. int4 fails (89.3%).
- **Qwen3-30B-A3B speed:** 6.4 ms per int8w layer on real weights, Space-equivalent. That projects about 2.4 tok/s on four Spaces and 2.6 on three. llama.cpp kernels would be about 1.3 times faster per layer at Q8_0, if carried over the stage transport.
- **Qwen3-14B int8w** passes the floor (98.17%, 0.0016). On two Spaces it is projected at about 1.1 tok/s, with one Space-to-Space call per token.

## Downstream 429, decode-path quality, Qwen3-14B stages (December 6, local)

All work was local. The Spaces stayed paused. Details: [pipeline.md](pipeline.md#decode-path-quality-qwen3-14b-stages-and-the-moe-profile-december-6-local) and [Recovery and streaming](pipeline.md#recovery-and-streaming).

**Downstream 429 handling: done (local fixtures).**
- A 429 from the next stage starts a cooldown for that hop: `Retry-After`, or 30 s if the header is missing, capped at one hour. Calls during the cooldown fail at once without a request and go back upstream as 429.
- The API answers 503 `pipeline_unavailable` with the remaining `Retry-After` before streaming. After streaming starts, it sends an error event (`code: upstream_rate_limited`) and no `[DONE]`. It does not replay or wait.
- Reproduced with `transport/fake_ingress.py` between stages 1 and 2 of a real four-stage chain, in `TestDownstreamRateLimit`.
- Support question draft: [hf-support-space-to-space-429.md](hf-support-space-to-space-429.md), not sent yet.

**Quality gate on the production decode path** (`pipeline.quality --path decode`: one token at a time through the KV cache, with wire casts only at stage boundaries):

| Model | bf16 | int8w (bf16 between stages) | Q8_0 numerics |
|---|---|---|---|
| Qwen3-14B | 98.96%, KL 0.0005: passes | **98.01%, KL 0.0020: passes** | — |
| Qwen3-30B-A3B | 97.85%, KL 0.0017 | 96.80%, KL 0.0038 | 97.07%, KL 0.0028 |

int8w is slightly worse on the decode path than the old batch gate showed: the packed kernel takes bf16 activations, and its fp32 and fp16 inputs are 5–10 times slower. Dynamic int8 (fbgemm) is twice as fast for experts but fails (85% on Qwen3-0.6B).

**Qwen3-14B, same checkpoint, matched to the GPU reference** (23- and 590-token prompts, 32 tokens, thinking off). Each stage was measured on real weights; Space numbers are calibrated projections:

| Setting | TTFT, 23 tokens | Decode | Peak RSS per stage | Calls per request |
|---|---|---|---|---|
| bf16, 4 stages | 30.7 s | 0.42 tok/s (0.40 live) | 7.4–9.6 GB | 96 |
| **int8w, 4 stages** | **7.7 s** | **0.92–0.96 tok/s** | 5.1–8.5 GB | 96 |
| int8w, 2 stages | 7.6 s | 0.90–1.00 tok/s | 9.8–11.4 GB | 32 |

One hop per token instead of three changes decode speed by only 1–2%. Two stages matter only for the ingress budget: a third of the calls.

**Fastest quality-passing four-stage configuration:** Qwen3-14B int8w, bf16 between stages, layout 0-11,11-22,22-32,32-40. Projected at about 0.95 tok/s decode and 7.7 s TTFT for a short prompt, 25 times slower than the GPU reference. Prompts of about 600 tokens take about 2 minutes on every CPU setting.

**Qwen3-30B-A3B MoE profile:** int8w decode is 7.8 ms per layer at a 512-token context. Experts take 65% of that, attention 30%, and the router 1%. The packed int8 kernel is compute-bound. llama.cpp Q8_0 is both more accurate and about 1.3 times faster, but no setting passes the fp32 top-1 floor, bf16 included.

## Milestone: one model on four CPU Basic Spaces behind one OllaBridge streaming API (December 6, local)

The milestone is one complete Hugging Face model across four CPU Basic Spaces, served through one OpenAI-compatible streaming API for OllaBridge Cloud. All work below was local; the Spaces stayed paused. Details: [pipeline.md](pipeline.md#decode-path-gate-v2-deployment-cuts-only-both-wire-formats-task-qa-december-6-local).

**1. Decode-path quality gate v2: done for Qwen3-14B, Qwen3-30B-A3B running.**
- Identical tokens go to fp32, bf16 and int8 one token at a time through the production KV-cache path, with the fp32 reference on the same path and the memory-bounded loader.
- Activations are cast only at the three deployment cuts. The old gate rounded at every 2-layer slice: 23 boundaries for Qwen3-30B-A3B, whose prefill-path int8w result was 97.26% against the 98% floor.
- fp32 and bf16 wires are compared; logit metrics and teacher-forced task QA are reported against the same-model GPU reference. The floor is unchanged: top-1 ≥ 98%, KL ≤ 0.005.

| Qwen3-14B, three cuts | Top-1 | KL | QA (24) | QA identical to GPU text |
|---|---|---|---|---|
| bf16 | 98.96% | 0.0005 | 24 | 24 |
| int8w, fp32 wire | 97.98% | 0.0021 | 24 | 24 |
| **int8w, bf16 wire** | **98.01%** | **0.0020** | **24** | **24** |

Qwen3-30B-A3B gate v2 (layout 0-12,12-24,24-36,36-48; bf16, int8w and Q8_0 numerics, each with fp32 and bf16 wires) is running; no same-model GPU reference exists for it, so its QA is scored against the canonical answers.

**2. First four-Space OllaBridge milestone: Qwen3-14B int8w, bf16 between stages, layout 0-11,11-22,22-32,32-40.**
- It passes the gate on the production decode path, by one scored position (about 0.25 points standard error). It is at the floor, not comfortably above it.
- **Compute speed and ingress reliability are separate experiments.** The completed bf16 live run spent 2.35 s per token in CPU compute and delivered 0.40 tok/s. Removing every other cost would only raise it to about 0.43 tok/s. So the ingress was not what made bf16 slow, and int8w (projected 0.92–0.96 tok/s from measured stage compute) is the compute experiment. The ingress experiment is whether a short streamed request completes without a 429.

**3. Model-free two-Space WebSocket fixture: done locally; live probe needs approval.** See [stage-transport.md](stage-transport.md#persistent-websocket-between-spaces-model-free-fixture).
- `transport/ws.py` keeps one authenticated binary WebSocket per hop: the upgrade is signed like an HTTPS call, and every message carries a sequence number and HMAC, so replays and tampering close the connection (1008). Stages serve `/v1/ws/echo` and `/v1/ws/relay`; the relay keeps one connection to the next stage and reconnects once.
- Through `transport/fake_ingress.py`, 20 messages cost one ingress request instead of 20. A 429 on the upgrade comes back with its Retry-After, directly and through the relay; a dropped connection is reconnected.
- `transport/ws_probe.py` compares HTTPS and WebSocket with the same messages and records client and A-to-B latency, disconnects with connection lifetime and close code, and Retry-After. It stops on the first 429 and does not start the next mode. It refuses non-loopback hosts without `--live`.
- The question for Hugging Face is question 5 in [hf-support-space-to-space-429.md](hf-support-space-to-space-429.md): whether authenticated persistent connections between private CPU Basic Spaces are supported, and what message rates, sizes, connection lifetimes and idle timeouts apply. Not sent yet.

**4. Qwen3-30B-A3B at two threads: current int8w against the published llama.cpp Q8_0 GGUF.** Measured on the same 2 CPUs in the same session; see [pipeline.md](pipeline.md#qwen3-30b-a3b-current-int8w-against-the-published-llamacpp-q8_0-two-threads).
- llama.cpp Q8_0: 4.80 ms per block at a short context, 5.09 ms at 512 tokens. Pipeline int8w: 6.59 and 6.44 ms per layer. llama.cpp is 1.27–1.37 times faster.
- **Projections, not measured on Spaces:** 2.3–2.6 tok/s on four Spaces for current int8w, 3.7–4.5 tok/s with llama.cpp Q8_0 kernels in the pipeline (not built).
- The reported 15.14 tok/s for four Raspberry Pi 5 boards with tuned Distributed Llama is not verified here and not comparable: it splits every layer across the boards (tensor parallel), runs over a LAN, and uses 4-bit weights, which failed this gate.
- `tools/research/gguf_truncate.py` cuts a published GGUF to its first N blocks with HTTP range requests, so per-block cost can be timed without the full 32.5 GB file.

## Next milestone

1. **With approval, the first live four-Space OllaBridge test** of Qwen3-14B int8w:
   - Deploy the current code: `python3 spaces/pipeline/deploy.py up --apply` (the Spaces still run the code from before the 429 cooldown).
   - Configure: `python3 spaces/pipeline/deploy.py configure --owner ruslanmv --prefix cpu-shard-pipe --model Qwen/Qwen3-14B --revision 40c069824f4251a91eefaf281ebe4c544efd3e18 --ranges 0-11,11-22,22-32,32-40 --dtype f32 --quant int8w --wire bf16 --threads 2`.
   - Protocol: one readiness check, then one short streamed request through the OllaBridge verifier; stop on the first 429, then pause every Space. Record TTFT, decode rate and per-stage memory as the compute result, and any 429 with Retry-After as the ingress result.
2. **Send the support question** (questions 1–6). If Hugging Face confirms persistent connections, run the WebSocket probe with approval on two model-free Spaces: 60 messages per mode at 2 per second, HTTPS then WebSocket, stop on a 429, then pause.
3. **Advance the fastest configuration that passes the gate.** Today that is Qwen3-14B int8w. Qwen3-30B-A3B replaces it only if a quantized setting passes gate v2 (or the operator adopts a bf16-relative target); then llama.cpp Q8_0 kernels in the pipeline are the faster path.
4. **Small memory saving:** keep the embedding in bf16 on int8w first stages, saving 1.5 GB on Qwen3-14B stage 0.

## First change for the Spaces target (original plan)

Build the smallest feasibility fixture in the [CPU Spaces research plan](cpu-spaces-algorithm-research.md). Start with an authenticated binary tensor request between two eligible CPU Basic Spaces. Measure latency and payload limits, then exercise a small checkpoint across four stages. Keep the model revision and inputs fixed so output equality and timing can be compared with the single-instance reference. If platform access blocks the live probe, validate the fixture locally and record the pending Spaces check.

## First change for the RPC reference backend

**Require every configured CPU worker at startup.** In `run_coordinator()` in `runtime/launch.py`, `rpc_nodes()` yields the loopback worker followed by the remote peers. `wait_for_nodes()` verifies that each port accepts a TCP connection before launching `llama-server`. A remote worker can disappear in the interval before native device discovery. The pinned binary can skip an unreachable RPC endpoint, so a successful `--list-devices` exit status alone is insufficient.

1. Reproduce the missing-peer case with the pinned CPU binary and a small GGUF. Confirm how the binary maps RPC endpoints to device names. In an earlier test, an explicit `--device RPC0,RPC1` after `--rpc` worked for two healthy workers and caused startup to fail when the second worker was absent. Use the same approach if it covers the tested four-worker topology, and preserve the configured peer order and split ratios.
2. Add focused regression coverage for command construction and a worker missing at native startup. The failure must prevent a ready inference endpoint and identify the missing worker in the logs. Account for the local worker when deriving the expected device count.
3. Run the existing four-worker Compose fixture with SmolLM2. Set `LLAMA_ARG_LOG_VERBOSITY=4` on the coordinator to verify model and KV-cache buffers for all four addresses, then run the inference verifier. Repeat with a worker unavailable and record the failure. Keep the worker RPC port private during both runs. [Pinned RPC documentation](https://github.com/ggml-org/llama.cpp/blob/b12977/tools/rpc/README.md), [Compose smoke test](../README.md#try-four-processes-locally)

## Follow-up milestones

1. **Worker health after startup.** `monitor()` currently watches local child processes. In a smoke test, stopping a remote worker left `/health` responding with 200 until the next chat disconnected and the coordinator exited. Add a bounded failure signal and test recovery with a restored worker. A TCP probe detects an unreachable listener. Testing a stalled RPC protocol requires a stronger signal. Treat an interrupted stream as a failed request and verify readiness returns only with the full cluster.
2. **Benchmark and memory budget.** Add a repeatable HTTP benchmark and publish one four-physical-PC result with model revision, image digest, network measurements, per-node memory, model and KV placement, time to first token, and decode rate. Record throughput for both a sharded model and independent replicas where the checkpoint fits. Use actual available RAM and any container limit in placement decisions. The pinned CPU backend can report total physical RAM as free. [Benchmark matrix and release checks](four-node-rollout.md), [Pinned CPU memory reporting](https://github.com/ggml-org/llama.cpp/blob/b12977/ggml/src/ggml-cpu/ggml-cpu.cpp#L365-L388)
3. **Hugging Face Jobs lifecycle.** Treat the dry-run as the default. Add bounded readiness and cleanup for the whole private job group. Run a live pilot after the operator authorizes a compute budget. Verify the replacement endpoint before changing the upstream URL for the stable OllaBridge model alias. [Jobs pilot acceptance](four-node-rollout.md#4-run-a-bounded-hugging-face-jobs-pilot)

## Local checks

Run the existing checks from the repository root before opening a PR. For runtime changes, also run the small-model Compose verifier and the relevant worker-failure test.

```bash
python3 -m unittest -v deploy.test_hf_jobs transport.test_transport pipeline.test_pipeline tools.mcp.test_server
# optional, about 100 s: the int8w replay check on real Qwen3-0.6B stages
CPU_SHARD_QWEN3_06B_STAGES=/models/stages/qwen3-0.6b-4 python3 -m unittest pipeline.test_pipeline.TestInt8ReplayOnQwen3
python3 -m py_compile runtime/launch.py integrations/ollabridge/verify.py
CPU_MESH_API_KEY=config-validation-only docker compose config --quiet
```

Record which tests used local processes or containers and which ran on physical hosts or live cloud Jobs. When the first change lands, update this handoff with its test evidence and the next open milestone.
