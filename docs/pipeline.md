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
| [`pipeline/model.py`](../pipeline/model.py) | Llama, Qwen2, Qwen3, and Mistral decoder stages in PyTorch, written to match the Hugging Face reference math. Per-session KV cache. |
| [`pipeline/split.py`](../pipeline/split.py) | Splits a safetensors checkpoint into stage directories, each with only its tensors and a manifest with revision, layer range, and SHA-256. Balances by layer count, memory, or decode compute (layers plus output head). |
| [`pipeline/runtime_stage.py`](../pipeline/runtime_stage.py) | Loads a stage from a split directory, or directly from a pinned Hub revision by downloading only the shard files it needs. Copies weights into process memory. |
| [`pipeline/quant.py`](../pipeline/quant.py) | Weight-only int8 and int4 linear layers, and bf16-stored layers that run large matmuls in fp32 on CPUs without native bf16. |
| [`pipeline/runtime.py`](../pipeline/runtime.py) | Stage runtime (`/v1/forward`, `/v1/chain`) and the coordinator: chunked prefill, decode, replay after state loss, and greedy speculative decoding. |
| [`pipeline/serve.py`](../pipeline/serve.py) | Process entry point. `stage` serves a middle or last stage. `coordinator` serves stage 0 plus `/v1/models`, `/v1/chat/completions` (JSON and SSE), `/v1/pipeline`, and `/health`. |
| [`pipeline/compare.py`](../pipeline/compare.py) | Greedy token equality against unsharded `transformers`. |
| [`pipeline/quality.py`](../pipeline/quality.py) | Teacher-forced perplexity, top-1 agreement, and KL against the fp32 pipeline, one stage at a time. |
| [`pipeline/bench.py`](../pipeline/bench.py), [`pipeline/report.py`](../pipeline/report.py) | Live benchmark over the API, and the Markdown tables below. |
| [`spaces/pipeline/`](../spaces/pipeline) | Docker Space image and a deploy script that is a dry run unless given `--apply`. |

### Safety checks between stages

Every `/v1/forward` frame is HMAC-signed and carries the checkpoint revision **with the layer layout**, the target stage index, the session ID, and the token position. A stage answers 409 if any of these differ from its own state, so it never computes on a missing or stale cache. If a stage restarts or evicts a session, the coordinator sees `session-lost`. It waits up to 60 s for the chain to answer again, then rebuilds every stage's cache by replaying the prompt and the tokens generated so far. Greedy output is unchanged by a replay. `/health` returns 200 only when every stage answers with the same revision and layout. A stream interrupted by a failure ends with an error event and no `[DONE]`.

## Correctness

| Check | Where | Result |
|---|---|---|
| Four stages in one process vs unsharded `transformers`, fp32 | local | Max logit difference **0.0**, identical 32-token greedy output (SmolLM2-135M-Instruct, Qwen3-0.6B) |
| Four HTTPS processes vs unsharded `transformers`, 8 fixed prompts × 64 tokens | local | **8/8** identical (SmolLM2-135M-Instruct `12fd25f`), **8/8** identical (Qwen3-0.6B `c1899de`) |
| Four live CPU Basic Spaces vs unsharded `transformers`, same 8 prompts | Spaces | **8/8** identical (Qwen3-0.6B fp32) |
| OllaBridge verifier: auth, model discovery, JSON chat, SSE with usage | local and Spaces | pass |
| Kill stage 2 mid-generation, restart it after 3 s | local | Recovered with one replay. 200 tokens identical to an uninterrupted run, 7.5 s slower |
| Tiny random Llama and Qwen3 checkpoints, unit tests in CI | CI | logits within 1e-5 of `transformers`, chunked prefill, HTTP chain, replay, speculative = greedy, 409/401 rejections |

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

`configure` sets Space variables and restarts the Spaces. Spaces beyond the layout's stage count are paused. Useful variables: `STAGE_DTYPE` (`f32`, `bf16`), `STAGE_QUANT` (`int8w`, `int4-g32-head8`, ...), `STAGE_WIRE_DTYPE` (`f32`, `bf16`), `STAGE_THREADS` (set to 2 on CPU Basic; the Space shows 16 CPUs), `STAGE_PREFILL` (`auto`, `f32`, `bf16`), and on stage 0 `STAGE_DRAFT_REPO`, `STAGE_DRAFT_REVISION`, and `STAGE_SPEC_K`.
