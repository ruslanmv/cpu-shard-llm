---
name: cpu-shard-research
description: Run, extend, or report the cpu-shard-llm research on serving one model across CPU Basic Spaces - layer pipeline benchmarks, quantization quality, the ZeroGPU and llama.cpp references, and pausing Spaces afterwards. Use when asked to benchmark a new model or setting, re-run the Spaces matrix, compare against the GPU reference, or update docs/pipeline.md.
---

# cpu-shard-llm research workflow

Read `docs/pipeline.md` first: it holds the method, the quality floor, the current results, and the decision.
The `cpu-shard` MCP server in `.mcp.json` exposes the same operations as tools (`report`, `quality_check`,
`space_states`, `pipeline_status`, `configure`, `pause`, `start_matrix`); changes are dry runs unless `apply=true`.

## Rules

- Live Spaces cost the user's quota: ask before creating or starting Spaces, and **pause them when a run ends**
  (`python3 spaces/pipeline/deploy.py pause --owner OWNER --apply`, and `spaces/zerogpu-reference/deploy.py pause`).
- Secrets come from the environment only: `STAGE_KEY`, `CPU_MESH_API_KEY`, `HF_TOKEN`. Never commit them.
  Behind a credential-injecting proxy, `HF_TOKEN=hf_proxy_injected` works as a placeholder.
- Pin every model by revision. Never report a benchmark whose stages did not all load the expected settings:
  `pipeline.bench --expect dtype=...,quant=...,wire=...` enforces this (a lost Space restart once left one stage on bf16).
- llama-server reuses cached prompt prefixes; `pipeline.bench` sends `cache_prompt: false` so TTFT is real.
- Speculative decoding is off by default; benchmark it with `pipeline.bench --speculative`.
- After changing replay or streaming, also run `CPU_SHARD_QWEN3_06B_STAGES=/models/stages/qwen3-0.6b-4 python3 -m unittest pipeline.test_pipeline` (int8w replay on a real model).
- Record where each result ran (local processes, containers, live Spaces, ZeroGPU) and the exact settings.

## Steps

1. Quality first, locally, one stage at a time (no Spaces needed):
   `python3 -m pipeline.quality --source /models/MODEL --model REPO --revision SHA --settings bf16,int8w --output results/pipeline/quality-TAG.json`
   A setting must meet the floor (top-1 >= 98 % and mean KL <= 0.005 against fp32) before it is benchmarked for speed.
   Gate on the production decode path for large models streamed from the Hub:
   `python3 -m pipeline.quality --repo REPO --revision SHA --slice-layers 2 --stage-ranges RANGES --path decode --settings bf16,int8w+wire-bf16 --output ...`
   (`q8_0-sim` emulates llama.cpp Q8_0). Stage speed and memory: `tools/research/bench/stage_profile.py` then `project_stages.py`.
2. Correctness: `python3 -m pipeline.compare` against unsharded transformers (8 fixed prompts, greedy).
3. Local pipeline: `tools/research/local4.sh STAGES_DIR` then `integrations/ollabridge/verify.py`.
4. Live matrix: deploy the image with `spaces/pipeline/deploy.py up --apply`, write a matrix file like
   `tools/research/matrix/qwen3-4b.txt`, run `python3 tools/research/pipe.py matrix --owner OWNER FILE --tag TAG --apply`.
   It resumes by skipping existing result files.
5. References: `spaces/zerogpu-reference/deploy.py up|measure|chat` (GPU, needs a PRO account and a token in the request),
   and `spaces/pipeline/deploy.py llamacpp --gguf-repo ... --gguf-file ... --apply` for one-Space llama.cpp.
6. Tables: `python3 -m pipeline.report --model TAG` (greedy agreement is measured against the GPU reference file).
7. Update `docs/pipeline.md` and `docs/developer-handoff.md`, pause every Space, commit with the results JSON.
