# CPU Shard LLM

CPU Shard LLM serves one GGUF language model across multiple CPU hosts through an OpenAI-compatible API. A coordinator loads the model and assigns layer ranges to CPU workers, including a worker on the coordinator itself. The workers hold their assigned model tensors and KV cache in RAM. The coordinator handles tokenization, generation and streaming. It uses llama.cpp RPC for model execution and works with the existing OpenAI-compatible provider in OllaBridge Cloud. [llama.cpp RPC](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/rpc/README.md), [OllaBridge Cloud](https://github.com/ruslanmv/ollabridge-cloud)

```text
OllaBridge Cloud ── HTTPS /v1 ── coordinator ── private RPC ── worker 1
                                  │            ├───────────── worker 2
                                  │            └───────────── worker 3
                                  └─ loopback CPU worker
```

The software is Apache-2.0. llama.cpp and the model weights retain their own licenses. The container uses the upstream CPU-only llama.cpp binary. GPU hardware and drivers are unnecessary.

The [four-node rollout plan](docs/four-node-rollout.md) targets distributed inference on Hugging Face CPU Spaces. Its [algorithm research plan](docs/cpu-spaces-algorithm-research.md) defines the Spaces feasibility test and the performance and quality comparison against GPU inference.

The first Spaces milestone, an [authenticated binary tensor transport between two CPU Basic Spaces](docs/stage-transport.md), passed locally and on two live Spaces. That page has the runbook and measured stage-to-stage latency.

The second milestone, a [layer pipeline across four CPU Basic Spaces](docs/pipeline.md), serves one checkpoint split into layer stages through the same OpenAI-compatible API. Its output is token-identical to the unsharded model. The page reports speed, memory, and quality for Qwen3-4B against a ZeroGPU single-GPU reference and llama.cpp on one Space, and says which models are worth splitting.

To continue development with Claude Code, see the [project instructions](CLAUDE.md) and [implementation handoff](docs/developer-handoff.md). The repository registers a `cpu-shard` MCP server in `.mcp.json` and a `cpu-shard-research` skill for these sessions.

## Try four processes locally

Docker Compose starts a coordinator and three remote worker containers. The default 135M model is a quick check that the data path works. Set `CPU_MESH_MODEL` to try another supported GGUF. Only the API is mapped to a host port, on loopback.

```bash
export CPU_MESH_API_KEY="$(openssl rand -hex 32)"
docker compose build coordinator
docker compose up -d --no-build
docker compose logs -f coordinator
```

When the server is ready, run the verifier from another shell with the same `CPU_MESH_API_KEY`.

```bash
python3 integrations/ollabridge/verify.py --endpoint http://127.0.0.1:8090
```

The verifier checks authorization, model discovery, a JSON completion, and an SSE completion with usage. To also exercise OllaBridge Cloud's shipped adapter against this live endpoint, use a checkout or installed copy of OllaBridge Cloud with its Python dependencies and add `--bridge-code /path/to/ollabridge-cloud`. Stop the local cluster with `docker compose down`.

## Run on four physical PCs

On Linux, build or pull the same image on each PC. Run this on each worker with its own private LAN address. Allow worker RPC connections only from the coordinator. Keep port 50052 on the private network.

```bash
docker run --rm --init --network host \
  -e CPU_MESH_RPC_HOST=192.168.1.12 \
  -e CPU_MESH_THREADS=4 \
  cpu-mesh:local python3 /app/runtime/launch.py worker
```

On the coordinator, choose a model, replace the three peer addresses, and supply the API key from your environment. The API listens on loopback by default. For an OllaBridge instance on another machine, put a TLS reverse proxy in front of the API, or reach it over a private network with the API key.

```bash
docker run --rm --init --network host \
  -e CPU_MESH_API_KEY \
  -e CPU_MESH_MODEL=ggml-org/gpt-oss-20b-GGUF \
  -e CPU_MESH_MODEL_FILE=gpt-oss-20b-MXFP4.gguf \
  -e CPU_MESH_MODEL_ALIAS=cpu-mesh \
  -e CPU_MESH_RPC_PEERS=192.168.1.12:50052,192.168.1.13:50052,192.168.1.14:50052 \
  -e CPU_MESH_TENSOR_SPLIT=1,1,1,1 \
  cpu-mesh:local python3 /app/runtime/launch.py coordinator
```

Split ratios are in coordinator-first, then peer-list order. They control **layer placement**, so actual RAM use varies with layer sizes, local tensors, context, and model architecture. Start with a 4K context and one active request. Check the coordinator log for per-worker model and KV buffers, and measure RAM, time to first token, and decode speed on your hardware. If any worker drops out, restart the full model session after restoring that worker. [RPC documentation](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/rpc/README.md), [gpt-oss-20b GGUF files](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/tree/main)

For detailed placement logs, set `LLAMA_ARG_LOG_VERBOSITY=4` on the coordinator. The upstream `offloaded ... layers to GPU` counter includes RPC CPU devices. Each worker's startup banner identifies the device it actually exposes.

## Deploy on Hugging Face PRO

Use **Hugging Face Jobs** with a positive compute balance. The launcher creates a private network group with three worker aliases and exposes only the coordinator's HTTP port through Hugging Face's authenticated ingress. Job URLs expire with their jobs. A fresh start supplies a fresh provider URL. [Network groups](https://huggingface.co/docs/hub/jobs-configuration#network-groups), [Serving models on Jobs](https://huggingface.co/docs/hub/jobs-serving)

Build an image readable by Jobs. Hugging Face Container Repos can host it under the same account. Enable Container Repos in your Hub settings, create a public image repo in the Hub UI, and replace `ACCOUNT` below. Use an x86-64 image for the standard CPU Jobs flavors. Install the Jobs client in a Python environment and authenticate with a token authorized to push the image and manage Jobs. [Hugging Face Container Repos](https://huggingface.co/docs/hub/containers)

```bash
python3 -m pip install -r deploy/requirements.txt
hf auth login
export CPU_MESH_IMAGE=cr.hf.co/ACCOUNT/cpu-shard-llm:v0.1.0
hf auth token | docker login cr.hf.co -u ACCOUNT --password-stdin
docker build --platform linux/amd64 -f runtime/Dockerfile -t "$CPU_MESH_IMAGE" .
docker push "$CPU_MESH_IMAGE"
```

`start` prints the plan by default. Append `--apply` to submit the jobs after checking the compute estimate and time limit.

```bash
python3 deploy/hf_jobs.py start \
  --image "$CPU_MESH_IMAGE" \
  --model ggml-org/gpt-oss-20b-GGUF \
  --model-file gpt-oss-20b-MXFP4.gguf \
  --workers 3 --timeout 1800

python3 deploy/hf_jobs.py status CLUSTER
python3 deploy/hf_jobs.py stop CLUSTER
```

Four CPU Basic jobs and one authenticated HTTP port cost **$0.05 per allocated hour** at the published rates. A 32 GB CPU Upgrade coordinator with three Basic workers costs **$0.07 per hour** including the port. The $2 monthly PRO compute allowance therefore covers about 40 hours at the first rate, assuming no other usage and all four jobs plus the port run for the same duration. Batch work can stop the group between runs. [Jobs pricing](https://huggingface.co/docs/hub/jobs-pricing), [PRO compute credits](https://huggingface.co/docs/inference-providers/pricing#included-monthly-credits)

## Register the provider in OllaBridge Cloud

Open **Admin → Providers → Add Provider**. Set the following values and save. For a Jobs deployment, use the `api_base` in the launcher output. For a local deployment, use the coordinator URL reachable by the OllaBridge Cloud server.

| Field | Value |
|---|---|
| Provider ID | `cpu-mesh` |
| Provider name | CPU Mesh |
| Kind | `openai_compatible` |
| Base URL | For Jobs, `https://JOB_ID--8080.hf.jobs/v1` |
| Category | `local` for this operator-managed provider |
| Credential | A Hugging Face read token with access to the Jobs namespace, or your local `CPU_MESH_API_KEY` |

Use the provider's **Edit** page or configure its credential environment variable on the OllaBridge Cloud server. Use a separate read token for inference on Jobs and keep the Jobs management token on the deployment machine. In **Model Aliases**, add `cpu-mesh` with provider `cpu-mesh` and model `cpu-mesh`, or use the exact model ID shown by `/v1/models` if you set a different alias. Keep this alias dedicated to your CPU provider. After restarting a Jobs cluster, update the provider's base URL. Clients can keep using the same OllaBridge URL and model alias. [OllaBridge Cloud provider setup](https://github.com/ruslanmv/ollabridge-cloud/blob/2d97c8bef3e3c77e55d7e11196c2d288f4cc3bb5/docs/PROVIDERS.md)

For streamed responses **through OllaBridge Cloud**, configure `ROUTING_DEFAULT_POLICY=hf_first` on a gateway you administer, or use the gateway's supported routing-policy request header. The dedicated alias chooses your CPU provider. The `local` category identifies operator-managed inference in OllaBridge's routing policy. Hugging Face still bills Jobs by execution time. [OllaBridge routing policy](https://github.com/ruslanmv/ollabridge-cloud/blob/2d97c8bef3e3c77e55d7e11196c2d288f4cc3bb5/docs/HOMEPILOT_ONE_INTEGRATION.md)

If the active provider profile uses **Stop** fallback, include `cpu-mesh` in its provider chain so the gateway's model catalog can advertise the alias. Check `/v1/models` with an OllaBridge API key before configuring clients. [OllaBridge provider profiles](https://github.com/ruslanmv/ollabridge-cloud/blob/2d97c8bef3e3c77e55d7e11196c2d288f4cc3bb5/docs/PROVIDERS.md)

To check the complete route, set `OLLABRIDGE_API_KEY` and the provider credential in `CPU_MESH_API_KEY`, then run the verifier with both endpoints.

```bash
python3 integrations/ollabridge/verify.py \
  --endpoint "$CPU_MESH_BASE_URL" --gateway "$OLLABRIDGE_URL"
```

## Operating limits

The provider uses layer parallelism to expand the amount of RAM available to one model. Single-request speed depends on each CPU's memory bandwidth, interconnect latency, and where the layers land. Keep worker RPC on a trusted network because the upstream RPC server does not provide production-grade authentication. Use OllaBridge Cloud for its client-facing authentication and routing. A continuously available service needs a persistent cluster or an operator process to start clusters and update the gateway's upstream URL. [llama.cpp RPC](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/rpc/README.md), [Hugging Face Jobs serving lifetime](https://huggingface.co/docs/hub/jobs-serving)

Local verification covered model and KV placement on four CPU workers on one machine using SmolLM2-135M, plus authentication, discovery, JSON and streaming through the provider and OllaBridge Cloud. Hugging Face deployment was exercised as a dry run. The four-PC example and larger models still need hardware-specific throughput measurements.
