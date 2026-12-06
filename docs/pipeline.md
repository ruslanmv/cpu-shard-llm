# Layer pipeline across CPU Spaces

Second milestone of the [CPU Spaces research plan](cpu-spaces-algorithm-research.md). One Hugging Face checkpoint is split into contiguous layer stages. Each stage runs on its own CPU Basic Space and holds only its own weights and KV cache. Activations travel between stages over the authenticated [stage transport](stage-transport.md). Stage 0 also serves the OpenAI-compatible chat API that OllaBridge Cloud calls. The llama.cpp RPC backend in `runtime/` is unchanged and stays the local reference for GGUF models.

```text
OllaBridge ── HTTPS /v1 ──► stage 0 (embed, layers 0–a, API, coordinator)
                              │ signed HTTPS, hidden states
                              ▼
                           stage 1 (layers a–b) ──► stage 2 (layers b–c) ──► stage 3 (layers c–N, norm, head, sampling)
                              ◄────────────── token IDs return along the chain ──────────────
```

## Components

| File | Role |
|---|---|
| [`pipeline/model.py`](../pipeline/model.py) | Llama, Qwen2, Qwen3, Qwen3-MoE, and Mistral decoder stages in PyTorch, written to match the Hugging Face reference math, including top-k expert routing. Per-session KV cache. |
| [`pipeline/split.py`](../pipeline/split.py) | Splits a safetensors checkpoint into stage directories, each with only its tensors and a manifest with revision, layer range, and SHA-256. Balances by layer count, memory, or decode compute (layers plus output head). |
| [`pipeline/runtime_stage.py`](../pipeline/runtime_stage.py) | Loads a stage from a split directory, or directly from a pinned Hub revision by downloading only the shard files it needs. Builds the stage one module at a time: each decoder layer is read, quantized (int8w, int4), and released before the next, so peak memory stays near the final stage size. |
| [`pipeline/quant.py`](../pipeline/quant.py) | Weight-only int8 and int4 linear layers, and bf16-stored layers that run large matmuls in fp32 on CPUs without native bf16. |
| [`pipeline/runtime.py`](../pipeline/runtime.py) | Stage runtime (`/v1/forward`, `/v1/chain`) and the coordinator: chunked prefill, decode, replay after state loss, and greedy speculative decoding. |
| [`pipeline/serve.py`](../pipeline/serve.py) | Process entry point. `stage` serves a middle or last stage. `coordinator` serves stage 0 plus `/v1/models`, `/v1/chat/completions` (JSON and SSE), `/v1/pipeline`, and `/health`. |
| [`pipeline/compare.py`](../pipeline/compare.py) | Greedy token equality against unsharded `transformers`. |
| [`pipeline/quality.py`](../pipeline/quality.py) | Teacher-forced perplexity, top-1 agreement, and KL against the fp32 pipeline, one stage at a time. |
| [`pipeline/bench.py`](../pipeline/bench.py), [`pipeline/report.py`](../pipeline/report.py) | Live benchmark over the API, and the Markdown tables below. |
| [`spaces/pipeline/`](../spaces/pipeline) | Docker Space image and a deploy script that is a dry run unless given `--apply`. |

### Safety checks between stages

Every `/v1/forward` frame is HMAC-signed and carries the checkpoint revision **with the layer layout**, the target stage index, the session ID, and the token position. A stage answers 409 if any of these differ from its own state, so it never computes on a missing or stale cache. `/health` returns 200 only when every stage answers with the same revision and layout.

### Recovery and streaming

- **Readiness.** `/health`, `/v1/models`, and new chat requests require a verified chain. Stage 0 asks the chain to describe itself within `CPU_MESH_READY_TIMEOUT` (10 s), and each hop gets the remaining budget. The chain is ready only when:
  - every stage 0..N-1 answers once, in order;
  - all stages report the same model and an immutable 40-character commit revision;
  - layer ranges start at 0, meet end to end with no gap or overlap, and end at the last layer;
  - the layout matches `STAGE_RANGES` (for example `0-11,11-22,22-32,32-40`), if that is set.

  Otherwise those endpoints return 503 `pipeline_unavailable` with `Retry-After: 30` (or the remaining cooldown after a downstream 429) and the reasons, such as `3 of 4 stages answered`, `stages answered in order [0, 2, 1, 3]`, or `layers 1-4 overlap the previous stage`. A ready result is cached for 5 s, a failed one for 2 s. A request that finds a stage unavailable clears the cache. `/v1/pipeline` shows the chain, the problems, and the limits.
- **Request limits.** Requests are validated before generation:
  - messages need a known role and string or text-part content;
  - `max_tokens` is an integer from 1 to `CPU_MESH_MAX_TOKENS`;
  - `temperature` is between 0 and 2, and `top_p` is in (0, 1];
  - at most 4 stop strings;
  - `n` is 1;
  - `chat_template_kwargs` accepts only `enable_thinking`.

  The body is limited to `CPU_MESH_MAX_BODY` (256 KiB; 413 above it). Prompt plus `max_tokens` must fit `CPU_MESH_MAX_CONTEXT` (4096; 400 otherwise). At most `CPU_MESH_MAX_CONCURRENT` (4) requests generate at once; others get 429 with `Retry-After: 5`. The limit must not exceed `STAGE_MAX_SESSIONS`, so admitted sessions are never evicted from stage caches. A new request with a stage unreachable fails at once with 503. Only a request that is already streaming waits up to 60 s for the stage to return.
- **Stop strings across chunks.** Text that could start a stop string is held back until the next token decides it, so no part of a stop string is ever streamed.
- **Exact replay.** The coordinator records every call a request makes to the chain: position, tokens, options, and the tokens returned. If a stage restarts or evicts the session, the coordinator sees `session-lost`. It waits up to 60 s for the chain to answer again. It then replays the recorded calls with the original boundaries: the same prefill chunks, one-token decode steps, and speculative verify batches. Each replayed call must return the same tokens as before, or the request fails with `pipeline_inconsistent` rather than silently diverging.
- **Why replay keeps the original boundaries.** Replaying generated tokens as one prefill batch changes the batch shape. With int8w weights that selects a different kernel (packed int8 at 256 rows or fewer, dequantize plus fp32 GEMM above). In a local test it changed greedy output in 2 of 8 Qwen3-0.6B prompts after stage 2 lost its state at token 40. With exact replay, all 8 match the uninterrupted run.
- **Errors before the first token.** The API produces the first token before it sends any response. A failure up to that point returns an ordinary HTTP error with a JSON body:
  - 503 `pipeline_unavailable` with `Retry-After: 30` when a stage stays unreachable or replays run out;
  - 502 `pipeline_inconsistent` or `pipeline_error` otherwise.
- **Errors mid-stream.** A failure after the first token ends the SSE stream with an error event and no `[DONE]`.
- **Downstream 429.** The Hugging Face ingress answered Space-to-Space calls with HTML 429 pages (see [Capacity](#capacity-qwen3-14b-bf16-on-four-spaces)). A stage now treats a 429 from the next stage as a cooldown for that hop, not as an outage:
  - The cooldown lasts `Retry-After` (seconds or an HTTP date), or 30 s if the header is missing, capped at one hour.
  - Until it ends, forward and chain calls to that hop fail at once without sending a request. The error goes back upstream as 429 with the remaining `Retry-After`, so every earlier stage stops calling too.
  - The coordinator neither replays nor waits for the chain. Before the first token, the API answers 503 `pipeline_unavailable` with `Retry-After` set to the remaining cooldown. After it, the stream ends with an error event (`code: upstream_rate_limited`, `retry_after`) and no `[DONE]`.
  - `/health`, `/v1/models` and readiness report the cooldown without probing the next stage. `/v1/pipeline` shows `next_hop_cooldown` with the remaining seconds, the reason, and counts of 429s received and calls held back.
  - `transport/fake_ingress.py` reproduces this locally: a reverse proxy that answers HTML 429 once its budget is spent. `TestDownstreamRateLimit` puts it between stages 1 and 2 of a real four-stage chain. It checks the 503 before streaming, the error event after streaming starts, that no call reaches the ingress during the cooldown, the default without `Retry-After`, and recovery afterwards.
  - Chat stats report `inter_stage_calls` per request.
  - A draft question to Hugging Face about the Space-to-Space budget is in [hf-support-space-to-space-429.md](hf-support-space-to-space-429.md).
- **Speculative decoding is off by default.** Enable it per request with `"cpu_shard": {"speculative": true}`, or on stage 0 with `STAGE_SPEC_DEFAULT=on` (`deploy.py configure --spec-default on`). It stays off until the dropped connections in live speculative runs are explained.

## Correctness

| Check | Where | Result |
|---|---|---|
| Four stages in one process vs unsharded `transformers`, fp32 | local | Max logit difference **0.0**, identical 32-token greedy output (SmolLM2-135M-Instruct, Qwen3-0.6B) |
| Four HTTPS processes vs unsharded `transformers`, 8 fixed prompts × 64 tokens | local | **8/8** identical (SmolLM2-135M-Instruct `12fd25f`), **8/8** identical (Qwen3-0.6B `c1899de`) |
| Four live CPU Basic Spaces vs unsharded `transformers`, same 8 prompts | Spaces | **8/8** identical (Qwen3-0.6B fp32) |
| OllaBridge verifier: auth, model discovery, JSON chat, SSE with usage | local and Spaces | pass |
| Kill stage 2 mid-generation, restart it after 3 s | local | Recovered with one replay. 200 tokens identical to an uninterrupted run, 7.5 s slower |
| Stage 2 loses state after 40 tokens, int8w Qwen3-0.6B, 8 prompts × 64 tokens (`TestInt8ReplayOnQwen3`) | local | **8/8** identical after exact replay (2/8 differed when generated tokens were replayed as one prefill batch) |
| Streamed request and `/v1/models` with stage 2 stopped, SmolLM2 four processes | local | HTTP 503 `pipeline_unavailable` with `Retry-After: 30` in under 10 ms (previously after a 60 s wait); ready again 3 s after restart |
| Stage 3 killed mid-stream, restarted after 3 s (300 tokens) | local | One replay; streamed text identical to the uninterrupted run, ending in `[DONE]` |
| Stage 3 killed mid-stream and left down | local | Stream ended after 59 s with an SSE error event and no `[DONE]` |
| Wrong `STAGE_RANGES`, 3 concurrent requests with a limit of 2, 300 KB body, `max_tokens` 5000 | local | 503 naming the layout difference; 429 with `Retry-After: 5`; 413; 400 |
| Resumed tokens vs an uninterrupted run, real int8w weights on a tiny Qwen3 (`TestInt8ReplayTokens`) | CI | 6 prompts × 2 failure points identical; fails on the earlier one-batch replay |
| Tiny random Llama and Qwen3 checkpoints, unit tests in CI | CI | logits within 1e-5 of `transformers`, chunked prefill, HTTP chain, exact replay (call boundaries, KV equality with a shape-dependent stage, speculative verify batches), speculative = greedy, HTTP errors before the first token, readiness (missing, overlapping, out-of-order stages, mutable revision), request validation and limits, stop strings across chunks, 409/401 rejections |

Reports: [`results/pipeline/`](../results/pipeline).

## Running it

```bash
python3 -m pip install -r pipeline/requirements.txt
# Local: split, then start stages 3..1 and the coordinator (see the test fixture for a minimal setup)
python3 -m pipeline.split /models/Qwen3-0.6B /models/stages/qwen3-0.6b-4 --stages 4 --balance compute \
  --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca
STAGE_DIR=/models/stages/qwen3-0.6b-4/stage-3 STAGE_KEY=... python3 -m pipeline.serve stage --port 7873
STAGE_DIR=.../stage-2 STAGE_NEXT_URL=http://127.0.0.1:7873 STAGE_KEY=... python3 -m pipeline.serve stage --port 7872
STAGE_DIR=.../stage-1 STAGE_NEXT_URL=http://127.0.0.1:7872 STAGE_KEY=... python3 -m pipeline.serve stage --port 7871
STAGE_DIR=.../stage-0 STAGE_NEXT_URL=http://127.0.0.1:7871 STAGE_KEY=... CPU_MESH_API_KEY=... \
  python3 -m pipeline.serve coordinator --port 8090
python3 integrations/ollabridge/verify.py --endpoint http://127.0.0.1:8090
python3 -m pipeline.compare --source /models/Qwen3-0.6B --endpoint http://127.0.0.1:8090
```

On Spaces, each stage downloads only its shard files from the pinned Hub revision:

```bash
export STAGE_KEY="$(openssl rand -hex 32)" CPU_MESH_API_KEY="$(openssl rand -hex 24)"
python3 spaces/pipeline/deploy.py up --owner OWNER --apply
python3 spaces/pipeline/deploy.py configure --owner OWNER --model Qwen/Qwen3-4B-Instruct-2507 \
  --revision cdbee75f17c01a7cc42f958dc650907174af0554 --ranges 0-11,11-23,23-34,34-36 --dtype bf16 --apply
python3 -m pipeline.bench --endpoint https://OWNER-cpu-shard-pipe-0.hf.space --output results/pipeline/bench.json
python3 spaces/pipeline/deploy.py pause --owner OWNER --apply
```

`configure` sets Space variables and restarts the Spaces. Spaces beyond the layout's stage count are paused. Useful variables: `STAGE_DTYPE` (`f32`, `bf16`), `STAGE_QUANT` (`int8w`, `int4-g32-head8`, ...), `STAGE_WIRE_DTYPE` (`f32`, `bf16`), `STAGE_THREADS` (set to 2 on CPU Basic; the Space shows 16 CPUs), `STAGE_PREFILL` (`auto`, `f32`, `bf16`), and on stage 0 `STAGE_DRAFT_REPO`, `STAGE_DRAFT_REVISION`, `STAGE_SPEC_K`, and `STAGE_SPEC_DEFAULT` (`off` unless set to `on`).

## Results: Qwen3-4B-Instruct-2507 on CPU Basic Spaces

Model `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`, 36 layers. Live runs on December 5–6, 2026. Each Space is a CPU Basic Space with 2 vCPUs of a Xeon Platinum 8375C (AVX-512 and VNNI; no AVX512-BF16 or AMX) and a 16 GB memory limit. Every stage ran with `STAGE_THREADS=2`. Every row was checked with `pipeline.bench --expect`, so all stages had loaded the listed settings.

Workloads, all greedy and 32 output tokens:
- **Short:** one 19-token chat prompt, median of 3 runs.
- **Long:** a 586-token prompt.
- **Concurrent:** 1, 2, or 4 requests at once.
- **QA:** 24 fixed arithmetic questions.
- **Greedy:** 8 fixed prompts, token IDs compared with the GPU reference.

TTFT is measured on the server. All JSON reports are in [`results/pipeline/`](../results/pipeline). Regenerate the tables with `python3 -m pipeline.report --model qwen3-4b`.

### Speed, memory, and agreement

| Config | Where | Weights | Decode tok/s | TTFT short / long (s) | Aggregate tok/s at 1 / 2 / 4 | QA | Greedy agreement with GPU |
|---|---|---|---|---|---|---|---|
| **GPU reference** | ZeroGPU, RTX PRO 6000 Blackwell MIG 2g.48gb, transformers | bf16 | **39.7** | 0.03 / 0.05 | – | 22/24 | 1.0 |
| llama.cpp b12977 | 1 Space | GGUF Q8_0 | **4.00** | 1.7 / 43.9 | 3.00 / 4.60 / 6.32 | 22/24 | 0.92 |
| torch pipeline, 1 stage (0–36) | 1 Space | int8w | 3.34 | 1.4 / 31.2 | 2.88 / 3.07 / 3.17 | – | 0.92 |
| torch pipeline, 2 stages (0–22 · 22–36) | 2 Spaces | int8w | 2.64 | 1.9 / 35.2 | 2.46 / 3.97 / 4.51 | – | 0.92 |
| torch pipeline, 4 stages, measured layout (0–11 · 11–22 · 22–33 · 33–36) | 4 Spaces | int8w | 2.42 (repeats 1.88, 2.17) | 2.0 / 34.7 | 2.14 / 4.05 / 6.68 | 22/24 | 0.92 |
| same, bf16 activations between stages | 4 Spaces | int8w, wire bf16 | 2.50 | 2.0 / – | 2.15 / 4.15 / 6.69 | – | 0.92 |
| same, Qwen3-0.6B int8w draft, k = 4 | 4 Spaces | int8w + speculative | 2.26 (acceptance 40%) | 2.0 / 35.4 | – | – | – |
| torch pipeline, 4 stages, compute layout (0–10 · 10–20 · 20–30 · 30–36) | 4 Spaces | int8w | 1.94 | 2.4 / 42.1 | 1.65 / 3.10 / 4.33 | 22/24 | 0.92 |
| same layout | 4 Spaces | int4-g32-head8 | 2.12 | 1.8 / – | – | 22/24 | **0.46** |
| same layout | 4 Spaces | bf16 | 1.26 | 3.8 / 76.0 | 1.22 / 2.46 / 4.29 | 22/24 | 1.0 |
| same layout, fp32 prefill | 4 Spaces | bf16 | 1.15 | 8.1 / 37.9 | 0.89 / 1.61 / 2.29 | 22/24 | 0.92 |
| same layout | 4 Spaces | f32 | 1.05 | 2.6 / – | – | 22/24 | 1.0 |

How the columns are measured:
- **Greedy agreement:** the mean share of the 32 greedy tokens that match the GPU bf16 reference before the first divergence, over the 8 prompts.
- **llama.cpp agreement:** computed from the server's text, re-tokenized with the checkpoint's tokenizer.
- **ZeroGPU end to end:** five `chat` requests, each in its own GPU allocation, took 0.4 s median and 2.2 s for the first (`reference-zerogpu-qwen3-4b-bf16-e2e.json`).
- **Peak memory:** the torch int8w stage holding all 36 layers peaked at 15.1 GB RSS, close to the 16 GB limit. The four-stage int8w stages peaked at 5–9 GB. Per-stage figures are in the JSON files.

### Where a token's time goes (four stages, int8w, measured layout)

| Stage | 0 (embed, 0–11) | 1 (11–22) | 2 (22–33) | 3 (33–36, norm, head) | Sum of compute | Wall per token | Transport and overhead |
|---|---|---|---|---|---|---|---|
| Decode ms | 93 | 101 | 96 | 52 | 343 | 414 | 71 |

Stages compute one after another for a single request, so splitting a dense model does not shorten a token's compute. It adds about 20 ms of transport per hop:
- the one-stage run spends 298 ms per token;
- the two-stage run spends 360 ms of compute plus 19 ms of transport;
- the four-stage run spends about 340–430 ms of compute plus 60–100 ms of transport.

More stages do raise throughput under concurrent requests, because different requests occupy different stages at once. At 4 concurrent requests the aggregate rises from 3.2 to 4.5 to 6.7 tok/s for 1, 2, and 4 Spaces.

### Findings

- **Kernels matter more than placement.** The same int8 weights decode at 1.9–2.4 tok/s across four Spaces and at 4.0 tok/s through llama.cpp on one Space. Weight-only int8 for small batches doubled the rate of bf16 (1.26 to 2.42 tok/s). These Spaces' CPUs have no native bf16, so bf16 weights run at fp32 speed.
- **Placement is within host noise.**
  - The measured layout (2.42, 1.88 and 2.17 tok/s in three runs) and the compute layout (1.94) overlap.
  - Per-stage times for the same stage varied by up to 2× between runs; for example, stage 2 took 96 ms in one run and 173 ms in another.
  - These Spaces are shared hosts. Three repeats are the minimum for any placement claim.
- **Quantization at the quality floor.** int8w meets the floor: top-1 98.3% and KL 0.0016 against fp32, and QA unchanged. int4-g32 is 9% faster than int8w on the same layout but fails the floor: top-1 91.2%, KL 0.081, and greedy agreement with the GPU 0.46. llama.cpp Q8_0 is at about the same quality as int8w (top-1 98.8%, KL 0.0013 against F16), and Q4_K_M fails (92.2%, 0.030).
- **Activations between stages.** Sending bf16 instead of f32 halves the payload. It cut the transport share from 71 to 61 ms per token and did not change quality (top-1 99.95% against an all-f32 run).
- **Batching.** The pipeline overlaps concurrent requests across stages but does not batch them inside a stage. llama.cpp batches up to 4 slots per Space.
- **Speculative decoding** did not pay off here.
  - A Qwen3-0.6B draft was accepted 40% of the time on the short prompt and 58% on the long prompt.
  - Drafting cost about 200 ms per round on stage 0. Each verification pass through all four stages cost about 830 ms.
  - The decode rate fell to 2.26 tok/s against 2.42 tok/s without speculation.
  - Its output is identical to plain greedy decoding in unit tests and local runs.
  - Two live speculative runs ended with dropped connections at stage 0. The same requests pass locally, with or without streaming and with early stop tokens. The cause is still open; the next live run should capture the Space logs.
- **Prefill is compute-bound.**
  - A 586-token prompt needs about 4 TFLOP. At roughly 100 GFLOP/s per 2-vCPU Space, that takes 31–44 s on any CPU layout.
  - For prompts of this length, torch with fp32 GEMM for large batches prefills faster than llama.cpp on these CPUs (31 s against 44 s).
  - The GPU takes 50 ms.
  - Measure llama.cpp with `cache_prompt: false`. Otherwise it reuses the previous request's prefix and reports 0.3 s.

### Decision

- **Quality floor:** top-1 agreement of at least 98% and mean KL of at most 0.005 against full precision on wikitext-2, with QA within one item of the reference. This floor was set during the research, after the first quantization results. Settings that meet it: bf16 for the 4B model only (the 0.6B bf16 run reaches 97.7%), int8w, bf16 activations between stages, and llama.cpp Q8_0. int4 and Q4_K_M fail.
- **Fastest configuration that meets the floor for Qwen3-4B:** llama.cpp Q8_0 on one CPU Basic Space, at 4.0 tok/s decode and 1.7 s TTFT for a short prompt. Use the other Spaces as independent replicas for throughput rather than as pipeline stages.
- **Best four-Space pipeline:** int8w on the measured layout with bf16 activations, at 2.2–2.5 tok/s and 6.7 tok/s aggregate at 4 concurrent requests.
- **Against the GPU:** single-GPU bf16 decodes 10× faster than the best CPU setting and answers a short prompt in 30 ms instead of 1.4–2 s.

### Capacity: Qwen3-14B bf16 on four Spaces

Qwen3-14B (`40c0698`) in bf16 is about 29.5 GB of weights, almost twice one Space's 16 GB limit. On December 6, four CPU Basic Spaces loaded it with the layout 0-11, 11-22, 22-32, 32-40. Readiness verified one revision and the full layout, and the chain served a chat request through the OpenAI API ([`capacity-qwen3-14b-attempt2.json`](../results/pipeline/capacity-qwen3-14b-attempt2.json)).

| Stage | Layers | Resident | Peak RSS | Load |
|---|---|---|---|---|
| 0 (embedding, API) | 0–11 | 7.72 GB | 10.70 GB | 53 s |
| 1 | 11–22 | 7.16 GB | 10.69 GB | 30 s |
| 2 | 22–32 | 6.64 GB | 9.43 GB | 28 s |
| 3 (head) | 32–40 | 6.80 GB | 9.68 GB | 32 s |

- **One measured request** (14 prompt tokens, thinking off): 30.9 s to the first token and 0.40 tok/s decode. Decode compute is 0.49–0.71 s per stage, consistent with reading all 29.5 GB of bf16 weights once per token on 2-vCPU hosts. The ZeroGPU reference reaches 23.9 tok/s.
- **Benchmark blocked.** The benchmark could not run: after the first request, Space-to-Space calls got HTTP 429 from the Hugging Face ingress for at least 7 minutes. Readiness turned that into 503 `pipeline_unavailable` for clients, as designed.
- **A token did not help.** Attempt 3 authenticated every Space-to-Space call with a read token (`STAGE_NEXT_HF_TOKEN`). The chain probe passed, but the first `/v1/forward` was answered 429 by the ingress and never reached stage 1. All calls between Spaces then failed for at least 9 minutes ([`capacity-qwen3-14b-attempt3.json`](../results/pipeline/capacity-qwen3-14b-attempt3.json)). On December 5 the 4B runs sustained about 7 Space-to-Space requests per second without a 429, so the limit seems to depend on accumulated traffic or on the Space, not only on request rate.
- **Verdict.** Capacity is shown: four Spaces serve a model that no single Space can hold. A dense 14B in bf16 is far from interactive, as the model table predicted.

### Which models are worth splitting across Spaces

The measurements give the rule:
- **Speed is set by the active parameters per token.** Each Space decodes at about 60–75 ms per billion active int8 parameters, plus about 20 ms per hop.
- **Sharding only buys memory.** It is worth it when the weights at the quality floor (int8 or Q8_0) do not fit one Space with its KV cache. That means roughly 10–12 GB of weights, about 10B parameters.

The table below is an estimate from those per-Space rates, not a measurement.

| Model class | Example | Int8 weights | Spaces | Expected decode | Verdict |
|---|---|---|---|---|---|
| Dense, up to about 8B | Qwen3-4B, Llama-3.1-8B | 4–9 GB | 1 | 2–4 tok/s | Do not shard. Run one replica per Space. |
| Dense, 14B | Qwen3-14B | about 15 GB | 2 | about 1.1 tok/s projected (int8w, passes the floor) | Fits only when split, but too slow to be interactive. bf16 on four Spaces measured 0.40 tok/s (see above) |
| Dense, 32B | Qwen3-32B | about 34 GB | 3–4 | about 0.4 tok/s | Not worth it |
| **Mixture of experts, about 3B active** | **Qwen3-30B-A3B-Instruct-2507** (30.5B total, 3.3B active) | about 32 GB (Q8_0) | **3–4** | **about 2.4–2.6 tok/s projected** from measured per-layer costs | **Best candidate**; execution implemented, int8w quality equals bf16 |
| Mixture of experts, about 3.6B active | gpt-oss-20b (21B total) | about 13 GB (MXFP4) | 1–2 | about 3 tok/s | Borderline: may fit one Space with a short context |

Splitting fits Qwen3-30B-A3B best:
- At Q8_0 its 32 GB of weights need three or four Spaces.
- Each token touches about 3.3B parameters, the same as the 4B model measured here. That puts its quality in a larger class at about the 4B model's speed.
- Two paths to implement it:
  - Mixture-of-experts layers (router plus top-8 of 128 experts) in `pipeline/model.py`, with int8w experts.
  - Running llama.cpp's own RPC backend between Spaces through the HTTPS transport. This reuses the GGUF kernels, which were 1.6× faster here.
- Both must first pass the quality floor locally with `pipeline.quality`.

**Mixture-of-experts execution (implemented, local only).** `pipeline/model.py` runs Qwen3-MoE layers: an fp router with softmax and top-k routing, renormalized weights, dense layers listed in `mlp_only_layers`, and per-expert MLPs. Only the experts a batch selects are computed. Four stages of a tiny Qwen3-MoE checkpoint match unsharded `transformers` exactly (maximum logit difference 0.0, identical greedy tokens); this runs in CI. With int8w the router stays in the stage dtype, so quantization cannot change which experts are chosen.

**Memory-bounded loading.** Stages are assembled one decoder layer at a time, and each layer's shard files are closed before the next is read. Measured peak RSS for one Qwen3-4B stage, loaded from the full checkpoint (local):

| Stage, setting | Before | After | Final stage tensors |
|---|---|---|---|
| stage 1 of 4, int8w | 3.72 GB | 1.65 GB | 0.85 GB |
| stage 3 of 4 (with head), int8w | 6.97 GB | 2.63 GB | 1.12 GB |
| stage 3 of 4 (with head), bf16 | 3.76 GB | 3.25 GB | 2.23 GB |

Int8 quantization now works in blocks of 8,192 rows, so the 151,936-row output head no longer needs several full fp32 copies. For Qwen3-30B-A3B int8w, a quarter of the weights is about 7.6 GB, and loading adds about one bf16 layer (about 1.2 GB), within a Space's 16 GB.

### Qwen3-30B-A3B and Qwen3-14B int8w: local measurements (December 6)

These were measured locally, without Spaces. Records: [`quality-qwen3-30b-a3b.json`](../results/pipeline/quality-qwen3-30b-a3b.json), [`quality-qwen3-14b.json`](../results/pipeline/quality-qwen3-14b.json), [`projection-qwen3-30b-a3b-and-14b.json`](../results/pipeline/projection-qwen3-30b-a3b-and-14b.json).

**Quality on the real checkpoints.** `pipeline.quality --repo` streams a checkpoint from the Hub two layers at a time and deletes shards once no later slice needs them, so the 61 GB Qwen3-30B-A3B ran on a machine with 15 GB of RAM and 30 GB of free disk. Corpus: 6 × 512 tokens of WikiText-2, against the fp32 pipeline.

| Model | Setting | Perplexity | Top-1 vs fp32 | Mean KL | Floor (98%, 0.005) |
|---|---|---|---|---|---|
| Qwen3-30B-A3B-Instruct-2507 `0d7cf23` | fp32 | 8.0705 | 100% | 0 | reference |
| | bf16 | 8.0901 | 97.33% | 0.0020 | top-1 misses |
| | **int8w, bf16 between stages** | 8.1152 | **97.26%** | **0.0031** | top-1 misses, by as much as bf16 |
| | int4 g64, int8 head | 8.6490 | 89.33% | 0.0584 | fails |
| Qwen3-14B `40c0698` | fp32 | 11.0896 | 100% | 0 | reference |
| | bf16 | 11.1120 | 98.79% | 0.00048 | passes |
| | **int8w, bf16 between stages** | 11.1118 | **98.17%** | **0.0016** | **passes** |

- **Qwen3-30B-A3B.** The MoE model is more sensitive to precision than the dense models: bf16 itself reaches only 97.3% top-1 against fp32, probably because small differences change which experts the router picks.
  - int8w is within 0.07 points of bf16, the precision of the GPU reference, and its KL is within the floor.
  - The fp32 floor does not fit this model. Judge it against bf16, or with the QA set against the GPU reference, before a live run.
  - Naive int4 fails. llama.cpp Q4_K_M also failed on the 4B model (92.2%), so a 4-bit two-Space deployment is unlikely to pass.
- **Qwen3-14B.** int8w passes the floor, so the two-Space option is valid on quality.

**Speed.** All local measurements emulated a Space (oneDNN capped at Ice Lake instructions, 2 threads on 2 CPUs). Each code path was calibrated against a live measurement:

| Code path | Local | Space | Space / local |
|---|---|---|---|
| pipeline int8w | 4B stage 1: 92 ms | 101 ms | about 1.0 |
| pipeline bf16 | 14B, 10 layers: 328 ms | 489 ms | 1.5 |
| llama.cpp Q8_0 | 4B: 2.96 tok/s | 4.0 tok/s | 0.74 (faster on a Space) |

The earlier projection of 1.2–1.4 tok/s used the bf16 factor and an AMX-accelerated machine, so it was too pessimistic for int8w.

Per-layer costs come from truncated real checkpoints: layers 0–6 and 0–3 with the embedding and head (`tools/research/truncate_checkpoint.py`).

| Qwen3-30B-A3B | Per layer | Fixed (head) | Space projection |
|---|---|---|---|
| pipeline int8w, 4 Spaces | 6.4 ms | 28 ms | 336 ms compute + 71 ms transport → **about 2.4 tok/s** |
| pipeline int8w, 3 Spaces (10.5 GB each) | 6.4 ms | 28 ms | **about 2.6 tok/s** |
| llama.cpp Q8_0 over 4 Spaces (not implemented) | 5.0 ms local, 3.7 ms Space | 25 ms | about 3.7 tok/s |
| llama.cpp Q4_K_M over 2 Spaces (not implemented; quality likely fails) | 3.2 ms local | 20 ms | about 6.5 tok/s |

| Qwen3-14B | Projection |
|---|---|
| bf16, 4 Spaces (measured live) | 0.40 tok/s |
| **int8w, 2 Spaces** (20 ms per layer, one hop per token) | **about 1.1 tok/s** |

- **Expert path.** Alternatives for the experts were all within 4–5 ms per MoE layer: bf16, packed int8, fp32 at about 22 GB/s (this machine's bandwidth limit on 2 threads). Gathering the experts into one batched matmul was 5 times slower. That microbenchmark reused the same 8 experts, which stayed in cache. With realistic expert access, packed int8 turned out to be compute-bound; see the [MoE profile](#decode-path-quality-qwen3-14b-stages-and-the-moe-profile-december-6-local). llama.cpp's kernels are about 1.3 times faster per layer at Q8_0 on a Space.
- **Memory.** A quarter of Qwen3-30B-A3B in int8w is about 7.9 GB per Space. Loading it streamed and bounded stayed at 6 GB peak RSS for two fp32 layers.
- **Allocator.** Loading many slices in one process needs glibc's mmap threshold fixed at 1 MiB. Otherwise freed expert buffers stay in the heap, and the quality run grew past 14 GB. `pipeline.quality` now sets it itself. One load per Space process is not affected (at most 0.14 GB difference).

**What this changes:**
- Qwen3-30B-A3B int8w on three or four Spaces is projected at 2.4–2.6 tok/s. That is the original 2–3 tok/s hypothesis, now with measured per-layer costs; it is still a projection until a live run.
- Its quality equals bf16 but misses the fp32 top-1 floor, as bf16 does.
- Qwen3-14B int8w on two Spaces passes the floor and would make one Space-to-Space call per token. That is the cheapest next live test of the ingress limit.

### Decode-path quality, Qwen3-14B stages, and the MoE profile (December 6, local)

Measured locally with the Space limits emulated (oneDNN capped at Ice Lake, 2 threads on 2 CPUs); no Space was woken. Records: [`quality-qwen3-14b-decode.json`](../results/pipeline/quality-qwen3-14b-decode.json), [`quality-qwen3-30b-a3b-decode.json`](../results/pipeline/quality-qwen3-30b-a3b-decode.json), [`quality-qwen3-0.6b-decode.json`](../results/pipeline/quality-qwen3-0.6b-decode.json), [`profile-qwen3-14b-stages.json`](../results/pipeline/profile-qwen3-14b-stages.json), [`projection-qwen3-14b-stages.json`](../results/pipeline/projection-qwen3-14b-stages.json), [`profile-qwen3-30b-a3b-moe-layers0-4.json`](../results/pipeline/profile-qwen3-30b-a3b-moe-layers0-4.json).

**The quality gate now runs on the production decode path.** The earlier gate sent each 512-token window as one batch. With int8w, that took the dequantize plus fp32 GEMM branch, which generation uses only for prompts over 256 tokens. `pipeline.quality --path decode` instead feeds every token through the KV cache one at a time, as generation does. int8w then uses the packed kernel, which rounds activations to bf16, and bf16 uses GEMV. `--stage-ranges` applies the bf16 wire cast only at real stage boundaries. The fp32 reference still runs as one batch. Same corpus and floor: 6 × 512 tokens of WikiText-2, top-1 ≥ 98% and mean KL ≤ 0.005 against fp32.

| Model, layout | Setting | Batch path (old gate) | **Decode path** | Floor |
|---|---|---|---|---|
| Qwen3-14B, 0-11,11-22,22-32,32-40 | bf16 | 98.79%, KL 0.00048 | **98.96%, KL 0.00050** | passes |
| | int8w, bf16 between stages | 98.17%, KL 0.0016 | **98.01%, KL 0.0020** | passes, by 0.01 points |
| Qwen3-0.6B, 4 stages | int8w, bf16 between stages | 96.41%, KL 0.0046 | 95.83%, KL 0.0054 | fails |
| | Q8_0 numerics (`q8_0-sim`) | — | 96.61%, KL 0.0031 | fails, closer |
| | dynamic int8 (fbgemm) | 49.6% | 85.19%, KL 0.067 | fails |

- **int8w loses a little on the decode path,** because the packed kernel takes bf16 activations. It accepts fp32 or fp16 inputs too, but those run 5–10 times slower on these CPUs, so the fast int8w path cannot be made more accurate in PyTorch.
- **`q8_0-sim` emulates llama.cpp Q8_0 numerics** so they can go through the same gate. It rounds weights and activations in blocks of 32 with fp16 scales, keeps the router in fp32, and stores the embedding as Q8_0. Block-wise activation scales keep it more accurate than int8w.

**Qwen3-14B: four-stage bf16 against four-stage and two-stage int8w.** Each stage was loaded from the Hub on its own (`tools/research/bench/stage_profile.py`) and given the GPU reference's two prompt lengths: 23 tokens and 590 tokens, thinking off, greedy, 32 output tokens. Space time is local time multiplied by a calibration factor (Space / local), plus one Space-to-Space hop per boundary for each prefill chunk and decode step (6.7 ms for 8 KiB, 67.6 ms for 4 MiB).
- bf16 decode uses 1.74, from the live run's per-stage compute, and bf16 prefill uses 1.20.
- int8w uses 1.10, from the 4B stage measured live.

| Qwen3-14B | Peak RSS per stage (GB) | TTFT, 23 / 590 tokens | Decode | Calls per request | Hop share of decode |
|---|---|---|---|---|---|
| bf16, 4 stages | 9.6, 8.1, 7.4, 8.5 | 30.7 s / 135 s | 0.42 tok/s (0.40 measured live) | 96 / 99 | 0.9% |
| **int8w, 4 stages** | 8.5, 5.5, 5.1, 5.8 | **7.7 s** / 132 s | **0.92–0.96 tok/s** | 96 / 99 | 1.9% |
| int8w, 2 stages | 11.4, 9.8 | 7.6 s / 125 s | 0.90–1.00 tok/s | 32 / 33 | 0.7% |
| GPU reference (ZeroGPU, bf16) | 29.9 GB GPU | 46 ms / 145 ms | 23.9 tok/s | — | — |

- **One hop per token against three:** the extra two hops cost about 1–2% of a decode step. Compute dominates. The only real difference is the request count at the ingress: 32 calls against 96 for a 32-token answer. Two-stage int8w is therefore a test of the ingress budget, not a speed option.
- **int8w is 2.3 times faster than bf16 at decode and 4 times faster at short-prompt TTFT.** It still passes the decode-path floor, so it is the fastest quality-passing four-stage configuration for Qwen3-14B. It is projected at about 0.95 tok/s, 25 times slower than the GPU.
- **Long prompts are slow on every setting:** about 2 minutes for 590 tokens. Prefill runs as fp32 GEMM on 2 CPUs per stage, and the four stages run one after another.
- **Memory:** int8w stage 0 keeps the embedding in fp32 (3.1 GB). Storing it in bf16 would save 1.5 GB per first stage.

**Qwen3-30B-A3B MoE profile** (layers 0–3 of the real checkpoint with the embedding, 512-token context, decode, per 4 layers):

| Setting | Decode per layer | Experts | Attention | Norms | Router |
|---|---|---|---|---|---|
| int8w | 7.8 ms | 20.3 ms (65%) | 9.2 ms (30%) | 0.8 ms | 0.3 ms |
| bf16 | 8.1 ms | 22.0 ms | 9.8 ms | 0.9 ms | 0.3 ms |
| bf16 stage with int8w weights | 7.65 ms | 20.2 ms | 9.0 ms | 1.0 ms | 0.5 ms |

- `aten::_weight_int8pack_mm` takes 82% of an int8w step, in 112 calls: 3 per expert × 8 experts × 4 layers, plus 4 attention projections per layer.
- With realistic access (a fresh top-8 out of 128 experts each step, so weights come from memory, not cache), one MoE layer's experts took:

  | Kernel | Time per MoE layer |
  |---|---|
  | dynamic int8 (fbgemm, int8 × int8 with VNNI) | 1.90 ms |
  | packed int8w | 3.73 ms |
  | bf16 | 4.92 ms |
  | fp32 | 6.07 ms |

  The packed int8 kernel is compute-bound (about 10 GB/s of weights), not bandwidth-bound. This corrects the earlier note that the expert loop was near the hardware limit.
- Dynamic int8 would halve expert time, but it fails the gate (85% top-1 on the decode path) because of per-row activation scales.

**Qwen3-30B-A3B on the decode path** (layout 0-12,12-24,24-36,36-48, bf16 between stages for the quantized settings):

| Setting | Perplexity | Top-1 vs fp32 | Mean KL | Decode per layer (Space-equivalent) | Gate |
|---|---|---|---|---|---|
| fp32 | 8.0705 | 100% | 0 | 6.1 ms (experts only, microbenchmark) | reference |
| bf16 | 8.0839 | 97.85% | 0.0017 | 8.1 ms | top-1 misses |
| Q8_0 numerics (llama.cpp Q8_0) | 8.1106 | 97.07% | 0.0028 | 5.0 ms local, about 3.7 ms on a Space | top-1 misses |
| int8w | 8.1017 | 96.80% | 0.0038 | 7.8 ms | top-1 misses |

- **No setting passes the fp32 floor, bf16 included.** The router turns small numeric differences into different expert choices.
  - On the decode path, int8w falls 1.05 points below bf16 (on the batch path it was 0.07 below). Q8_0 falls 0.78 below and is the closest quantized setting.
  - Every KL is within the floor.
- **Q8_0 is the better choice on both counts:** more accurate than int8w and about 1.3 times faster per layer.
- **Qwen3-30B-A3B therefore needs a decision on its quality target before any live run.** One option is to accept bf16-level agreement as the floor. Another is to judge it by the GPU reference's QA set. If the floor stays fp32 top-1 ≥ 98%, no CPU setting of this model qualifies.
- The int8w projection of about 2.4 tok/s on four Spaces used 6.4 ms per layer at a short context. At a 512-token context the profile measured 7.8 ms, so expect 2.0–2.4 tok/s.

**Fastest quality-passing four-stage configuration:** Qwen3-14B int8w with bf16 between stages, layout 0-11,11-22,22-32,32-40.
- Quality on the decode path: 98.01% top-1, KL 0.0020.
- Projected: about 0.95 tok/s decode and 7.7 s TTFT for a 23-token prompt.
- Peak memory per stage: 5.1–8.5 GB.
- This is 2.3 times the measured bf16 decode speed. Qwen3-30B-A3B would be faster (2.0–2.4 tok/s with int8w, more with Q8_0), but no setting of it passes the floor as defined.

### Qwen3-30B-A3B: current int8w against the published llama.cpp Q8_0 (two threads)

Record: [`kernel-qwen3-30b-a3b-int8w-vs-llamacpp-q8_0.json`](../results/pipeline/kernel-qwen3-30b-a3b-int8w-vs-llamacpp-q8_0.json).
- **The GGUF:** `ggml-org/Qwen3-30B-A3B-Instruct-2507-Q8_0-GGUF` at `c44c6e7`, the Q8_0 file the llama.cpp project publishes for this model.
  - The 32.5 GB file did not fit this machine, so `tools/research/gguf_truncate.py` read its header with HTTP range requests. It wrote the first 3 and first 6 of 48 blocks, with the embedding, final norm and head, into valid GGUFs with the tensor bytes unchanged.
  - `llama-bench -t 2` timed both depths, and the difference gives the cost of one block.
- **Our int8w:** layers 0–3 of the same checkpoint revision, as a pipeline stage (`moe_profile.py`).
- **Conditions:** both on the same 2 CPUs, in the same session, with the quality run paused.

| 2 threads, Space-equivalent CPU | Short context | 512-token context | Fixed (embedding, head) |
|---|---|---|---|
| llama.cpp Q8_0 (published GGUF) | 4.80 ms per block | 5.09 ms per block | 27–29 ms |
| pipeline int8w (current kernel) | 6.59 ms per layer | 6.44 ms per layer (7.79 ms in an earlier run) | about 28 ms |
| llama.cpp advantage | 1.37× | 1.27× | — |

**Four-Space projections, not measured on Spaces.** Space/local calibration: int8w 1.10 (a Qwen3-4B stage measured live), llama.cpp Q8_0 0.74 (Qwen3-4B Q8_0 measured on one Space). Three hops per token: either 20 ms (Space-to-Space round trip for 8 KiB) or 71 ms (derived from the live Qwen3-14B bf16 run).

| Qwen3-30B-A3B on four Spaces | Projected decode |
|---|---|
| pipeline int8w | 2.3–2.6 tok/s |
| llama.cpp Q8_0 kernels in the pipeline (not built) | 3.7–4.5 tok/s |

**Outside reference, not verified here:** four Raspberry Pi 5 boards on a LAN with tuned Distributed Llama were reported at 15.14 decode tok/s on this model. That is not comparable with the Spaces pipeline, for three reasons:
- **Parallelism:** Distributed Llama splits every layer across the four boards, so all of them compute each token at the same time. The Spaces pipeline runs its stages one after another.
- **Network:** it talks over a LAN, not the Hugging Face ingress.
- **Precision:** it uses 4-bit weights with 8-bit activations. 4-bit settings failed this project's gate: int4 g64 reached 89.3% on this model, and Q4_K_M 92.2% on Qwen3-4B.

### Decode-path gate v2: deployment cuts only, both wire formats, task QA (December 6, local)

**What changed from v1.** The v1 decode gate, and the older Qwen3-30B-A3B result (97.26% top-1 on the prefill path), rounded activations to bf16 at every 2-layer slice boundary: 23 boundaries for Qwen3-30B-A3B and 19 for Qwen3-14B. A four-stage deployment has three. Gate v2:
- feeds identical tokens to every setting one token at a time through the production KV-cache path (`--path decode`), with the fp32 reference on the same path (`--reference-path decode`);
- keeps the memory-bounded loader (2-layer slices, each freed before the next);
- casts activations only at the deployment cuts (`--stage-ranges`), and compares an fp32 wire with a bf16 wire;
- scores task QA teacher-forced against the same-model GPU reference (`--tasks --task-reference`). Greedy decoding reproduces a continuation exactly when every argmax matches it, stop token included. QA uses the 24 questions of the GPU reference run, scored against the canonical answer and against the GPU's own answer text; the eight greedy prompts report the identical prefix and token agreement with the GPU output;
- keeps the floor: top-1 ≥ 98% and mean KL ≤ 0.005 against fp32, on 6 WikiText-2 windows of 512 tokens (3,066 scored positions; one position is 0.033 points).

bf16 runs one sequence per call, as production decodes; batched bf16 rows leave the one-row GEMV kernel. int8w and fp32 run the windows as one batch, which gave identical metrics to one row at a time on Qwen3-0.6B.

**Qwen3-14B**, layout 0-11,11-22,22-32,32-40, three cuts. Record: [`quality-qwen3-14b-decode-v2.json`](../results/pipeline/quality-qwen3-14b-decode-v2.json).

| Setting | Wire | Top-1 vs fp32 | Mean KL | Perplexity | QA vs answer | QA reproduces GPU text | Greedy prompts identical to the GPU | Gate |
|---|---|---|---|---|---|---|---|---|
| fp32 | fp32 | 100% | 0 | 11.090 | 24/24 | 24/24 | 6 of 8 (physics diverges at token 5) | reference |
| bf16 | — | 98.96% | 0.0005 | 11.104 | 24/24 | 24/24 | 6 of 8 (same as fp32) | passes |
| int8w | fp32 | 97.98% | 0.0021 | 11.099 | 24/24 | 24/24 | 6 of 8 (physics at token 30, reasoning at token 0) | misses top-1 by one position |
| **int8w** | **bf16** | **98.01%** | **0.0020** | 11.117 | **24/24** | **24/24** | 6 of 8 (same as fp32 wire) | **passes** |

- **The first-milestone setting passes on the production decode path:** int8w with bf16 between stages, 98.01% and KL 0.0020, every QA answer identical to the GPU reference's. The v1 gate gave the same top-1 (98.01%) with 19 cuts, so the bf16 wire costs nothing measurable at three cuts.
- **The margin is one position.** The fp32 wire scores 97.98%, one position fewer, and the standard error at 3,066 positions is about 0.25 points. Wire format is not the deciding factor; the int8 weights are. Treat int8w as at the floor, not comfortably above it.
- **Greedy divergence is near-ties, not damage.** The fp32 CPU reference itself leaves the GPU text at token 5 of the physics prompt; int8w follows the GPU text to token 30. On the reasoning prompt int8w picks a different first token with 31 of 32 tokens still agreeing.
- Run time on 4 local threads: fp32 30 min, bf16 89 min, int8w 20 min per setting.

**Qwen3-30B-A3B**, layout 0-12,12-24,24-36,36-48, three cuts: running (settings bf16, int8w and Q8_0 numerics, each with fp32 and bf16 wires; QA against the canonical answers, since no same-model GPU reference exists for this checkpoint). Results are added here when the run finishes.

## Research tooling

| Path | Use |
|---|---|
| [`tools/research/pipe.py`](../tools/research/pipe.py) | Live Space operations: `status`, `wait`, `settle`, and `matrix`. `settle` restarts any Space still on old settings. `matrix` resumes a matrix file such as [`tools/research/matrix/qwen3-4b.txt`](../tools/research/matrix/qwen3-4b.txt). |
| [`tools/research/local4.sh`](../tools/research/local4.sh) | Starts a four-process local pipeline from split stage directories. |
| [`spaces/zerogpu-reference/`](../spaces/zerogpu-reference) | Gradio ZeroGPU Space that runs `pipeline.reference.measure`. `deploy.py up`, `measure`, `chat`, and `pause`. |
| [`tools/mcp/server.py`](../tools/mcp/server.py) | MCP server for Claude, registered in [`.mcp.json`](../.mcp.json). Tools: results, report, quality check, Space and pipeline status, and dry-run-by-default configure, pause, and matrix. `--http PORT` with `MCP_TOKEN` serves Streamable HTTP for hosting as a remote connector. Changes over HTTP stay disabled unless `MCP_ALLOW_APPLY=1`. |
| [`.claude/skills/cpu-shard-research/`](../.claude/skills/cpu-shard-research/SKILL.md) | The research workflow and its rules, for Claude Code sessions in this repository. |
