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

## Next milestone: Qwen3-14B bf16 across four CPU Spaces

The goal is to show that four CPU Basic Spaces can serve a checkpoint whose weights (about 29.5 GB in bf16, 40 layers, revision `40c069824f4251a91eefaf281ebe4c544efd3e18`) exceed one Space's memory budget. Use short prompts and a short context (`CPU_MESH_MAX_CONTEXT` of 1024 or less), the layout `STAGE_RANGES=0-11,11-22,22-32,32-40`, and thinking off.
- **GPU reference.** ZeroGPU bf16 with thinking off reached 23.9 tok/s, 46 ms TTFT, and 24/24 QA ([`reference-zerogpu-qwen3-14b-bf16.json`](../results/pipeline/reference-zerogpu-qwen3-14b-bf16.json)).
- **First attempt.** All four stages loaded; stage 3 measured 7.28 GB RSS with a 10.11 GB peak. Calls between Spaces then failed with HTTP 429 from the Hugging Face ingress. The next run needs a read-only token in each stage's `STAGE_NEXT_HF_TOKEN` secret (`StageClient` sends it as a Bearer token; `deploy.py up` stores it when the variable is set). Record: [`capacity-qwen3-14b-attempt1.json`](../results/pipeline/capacity-qwen3-14b-attempt1.json). Rerun [`tools/research/matrix/qwen3-14b.txt`](../tools/research/matrix/qwen3-14b.txt).
- **Approval.** Get the operator's approval before waking or changing any hosted Space. Pause every Space after the run.
- **Acceptance.** `/v1/pipeline` reports ready with the expected layout. The OllaBridge verifier passes. Greedy output matches the GPU reference on the fixed prompts within the agreed quality target. Record per-stage peak memory, TTFT, and decode rate.

After that, evaluate Qwen3-30B-A3B-Instruct-2507, once mixture-of-experts execution in `pipeline/model.py` and memory-bounded weight loading exist. The projected 2–3 tok/s is a hypothesis to test, not a result.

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
