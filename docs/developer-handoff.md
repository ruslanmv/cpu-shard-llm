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

## Streaming and recovery: in progress

- **Exact replay.** After a stage loses state, the coordinator replays the calls it recorded, with their original prefill and decode boundaries, and checks that each returns the same tokens. The earlier replay resent generated tokens as one prefill batch. With int8w that changed greedy output for 2 of 8 Qwen3-0.6B prompts; exact replay makes all 8 match.
- **HTTP errors before the first token.** A failure before the first token returns a JSON error: 503 with `Retry-After`, or 502. A failure mid-stream ends the stream without `[DONE]`.
- **Speculative decoding is opt-in.**
- **Model-dependent test.** `TestInt8ReplayOnQwen3` runs only when `CPU_SHARD_QWEN3_06B_STAGES` points to split Qwen3-0.6B stages.

**Next milestones:**
1. A capacity test with Qwen3-14B in bf16 and a short context. Its weights exceed one Space's 16 GB limit, so four Spaces must hold it.
   - **Attempt 1 (December 6):** the stages loaded; stage 3 holds layers 32–40 plus the head at 7.3 GB, with a 10.1 GB peak. But every Space-to-Space request was answered with HTTP 429 by the Hugging Face ingress ([`capacity-qwen3-14b-attempt1.json`](../results/pipeline/capacity-qwen3-14b-attempt1.json)).
   - **Next:** store a read token as the `STAGE_NEXT_HF_TOKEN` secret on the Spaces (`deploy.py up` does this when the variable is set), then rerun [`tools/research/matrix/qwen3-14b.txt`](../tools/research/matrix/qwen3-14b.txt).
   - **GPU reference** (ZeroGPU, bf16, thinking off): 23.9 tok/s, 46 ms TTFT, QA 24/24 ([`reference-zerogpu-qwen3-14b-bf16.json`](../results/pipeline/reference-zerogpu-qwen3-14b-bf16.json)).
2. Qwen3-30B-A3B, once mixture-of-experts execution and memory-bounded weight loading exist. Its projected 2–3 tok/s is a hypothesis for that benchmark.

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
python3 -m py_compile runtime/launch.py integrations/ollabridge/verify.py
CPU_MESH_API_KEY=config-validation-only docker compose config --quiet
```

Record which tests used local processes or containers and which ran on physical hosts or live cloud Jobs. When the first change lands, update this handoff with its test evidence and the next open milestone.
