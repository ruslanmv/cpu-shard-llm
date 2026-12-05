# Four-node CPU inference rollout

Research snapshot from December 5, 2026.

## Goal and starting point

Serve one complete Hugging Face model on four Hugging Face CPU Basic Spaces through the existing OpenAI-compatible API. Compare the candidate inference algorithms against standard single-GPU inference for the same model, using both output quality and measured speed. All inference for the Spaces deployment runs on CPUs. Start with the [CPU Spaces feasibility and algorithm research plan](cpu-spaces-algorithm-research.md).

CPU Shard LLM has loaded SmolLM2 on four CPU worker processes on one machine and passed local OllaBridge Cloud discovery, chat, and streaming checks. Hugging Face Jobs has been exercised in dry-run mode. Space-to-Space model staging and GPU-reference comparisons remain open. The RPC, physical-PC, and Jobs experiments below provide CPU controls for the Spaces target. [Current verification](../README.md#operating-limits), [OllaBridge verifier](../integrations/ollabridge/verify.py)

Distributed Llama provides a physical reference point. Its maintainer measured **13.04 generated tokens/s** for Qwen3-30B-A3B Q40 on four 8 GB Raspberry Pi 5s over Gigabit Ethernet, using a short input and a 4,096-token context cap. The model contains 30.5B parameters, with 3.3B active per token. The quantized artifact represents the full model. The reported rate belongs to that checkpoint, backend, and hardware. [Four-node test](https://github.com/b4rtaz/distributed-llama/discussions/255), [Original model card](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507), [Q40 conversion](https://huggingface.co/b4rtaz/Qwen3-30B-A3B-Q40-Distributed-Llama)

## 1. Make startup and worker loss observable

1. Require all configured RPC devices when starting the coordinator. The pinned runtime can discover fewer devices than requested if a worker disappears after the initial TCP check. Explicitly select the expected devices, require positive model and KV-cache placement for each endpoint in the smoke fixture, and advertise readiness after the model loads. Test both a healthy four-worker cluster and an unreachable worker. [Runtime launcher](../runtime/launch.py), [Pinned RPC documentation](https://github.com/ggml-org/llama.cpp/blob/b12977/tools/rpc/README.md)
2. Detect worker loss while the API is serving. In the follow-up smoke test, `/health` continued returning 200 after one worker stopped, and the next inference request disconnected as the coordinator exited. Test that readiness is withdrawn within a bounded interval, the failed endpoint is logged, and any interrupted stream signals failure. Restore the full cluster before resuming inference. [Runtime launcher](../runtime/launch.py)
3. Keep the four-process Compose smoke test for CI. Verify model discovery, rejected authentication, a standard completion, and a streamed completion with usage and a terminal `[DONE]`. Exercise the same endpoints through the dedicated `cpu-mesh` alias in OllaBridge Cloud during the physical run. [Compose topology](../compose.yaml), [OllaBridge verifier](../integrations/ollabridge/verify.py)

## 2. Establish the four-PC baseline

Start on a private wired Gigabit Ethernet network with SSD storage, a 4,096-token context cap, and one active request. Give the coordinator more RAM where hardware differs. Record CPU models, thread counts, available RAM, container memory limits, link speed and latency, the runtime image digest, and the exact model revision or file hashes. Keep worker RPC ports private and expose the authenticated inference API through OllaBridge Cloud. [Physical setup](../README.md#run-on-four-physical-pcs), [llama.cpp RPC guide](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/rpc/README.md)

Set layer split ratios from measured budgets. The pinned Linux CPU backend reports total RAM as free, including in containers. Use per-device model, context, and compute estimates as a starting point. Check them against available RAM and the container limit, with headroom for the coordinator and OS. Record actual allocations and peak memory during loading and inference. Add an intentionally undersized-worker test for the memory check. [CPU backend memory reporting](https://github.com/ggml-org/llama.cpp/blob/b12977/ggml/src/ggml-cpu/ggml-cpu.cpp#L365-L388)

| Stage | Model | Acceptance |
|---|---|---|
| Wiring | SmolLM2-135M Q4_K_M | Confirm weights and KV cache on all four CPU hosts. Complete authenticated JSON and streamed inference. [Model](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) |
| Scaling baseline | gpt-oss-20b MXFP4, 12.1 GB | Compare the same artifact on the best single PC where it fits, then on two and four PCs. [Model files](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/tree/main) |
| Physical reference | Qwen3-30B-A3B-Instruct-2507 Q40, about 17 GB | Reproduce the Distributed Llama setup on the same PCs. Record its result separately from the llama.cpp scaling baseline. [Benchmark and command](https://github.com/b4rtaz/distributed-llama/discussions/255) |
| Larger-model trial | Qwen4-35B-A3B Q4_K_M, about 32.9 GB for three text files | Run text-only with speculative decoding disabled for the first trial. Measure coordinator SSD activity and per-node memory. The large embedding table supports on-demand disk reads. [Pinned model files](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e), [Model notes](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) |

Use Ternary Bonsai 2.5 27B Q2_0 as a lower-memory comparison if useful for the workload. It was released on November 24, 2026 and the Q2_0 download is 7.67 GB. Score its more aggressive quantization on the same task set. [Release announcement](https://prismml.com/news/prismml-launches-ternary-bonsai-2-5-27b), [GGUF files](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/tree/main)

## 3. Publish a repeatable benchmark

- **Single model.** Pin the tokenizer, chat template, context, generation limit, runtime build, and quantization. Compare the same model on one, two, and four PCs where it fits. Run five repetitions per topology with short and long inputs and separate cold loads from warm requests. Report prompt processing rate, median and p95 time to first generated token, decode tokens/s, completed requests, errors, and peak memory per node. Include a capacity test with a model that exceeds the usable memory of each PC. [llama-bench](https://github.com/ggml-org/llama.cpp/tree/b13006/tools/llama-bench)
- **Independent requests.** Run one, two, and four concurrent clients against the sharded model. If the checkpoint fits on each PC, repeat the workload with one replica per PC and a shared queue. Compare aggregate output tokens/s and completed requests per hour. Count generated tokens from API usage records. [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/server/README.md)
- **Quality and routing.** Use representative prompts with a fixed scoring rubric. Check the same prompt set through the coordinator and the OllaBridge alias, including stream completion and provider provenance. Publish the exact commands and machine-readable measurements with the hardware and model details. [OllaBridge verifier](../integrations/ollabridge/verify.py)

## 4. Run a bounded Hugging Face Jobs pilot

Public model downloads and inference on your own PCs incur no Hugging Face compute charge. CPU Basic Spaces advertise 2 vCPU and 16 GB at zero hourly hardware cost, while creating new Gradio or Docker compute Spaces requires a paid plan. Spaces replicas distribute requests across app instances. Hugging Face Jobs supports the private networking needed by this four-node topology. [Spaces overview](https://huggingface.co/docs/hub/spaces-overview), [Spaces replicas](https://huggingface.co/docs/hub/spaces-gpus#replicas), [Jobs network groups](https://huggingface.co/docs/hub/jobs-configuration#network-groups)

1. Use the launcher dry-run to check the four-job topology and budget. A Basic coordinator, three Basic workers, and one authenticated HTTP ingress cost **$0.05/hour** or about **$0.025 for 30 minutes** at the published rates. A 32 GB coordinator with three Basic workers and ingress is **$0.07/hour**. The first rate uses about 40 hours of PRO's $2 monthly compute balance if no credits are spent elsewhere. [Dry-run and deployment steps](../README.md#deploy-on-hugging-face-pro), [Jobs pricing](https://huggingface.co/docs/hub/jobs-pricing), [PRO pricing](https://huggingface.co/pricing)
2. With an approved compute budget, start the four jobs and expose only the coordinator. Add a bounded wait that checks job stages and confirms authenticated model discovery after loading. Exercise wrong and valid credentials, streamed inference, and OllaBridge routing. Record submit-to-ready time, throughput, memory, and actual billed time. [Jobs launcher](../deploy/hf_jobs.py), [Serving on Jobs](https://huggingface.co/docs/hub/jobs-serving)
3. Test one worker failure and normal expiry. Verify a replacement endpoint before updating OllaBridge's upstream URL. Keep the client-facing `cpu-mesh` alias stable. Cancel surviving jobs when the pilot ends or startup fails, and verify that each job reaches a terminal state. [Jobs configuration](https://huggingface.co/docs/hub/jobs-configuration), [OllaBridge registration](../README.md#register-the-provider-in-ollabridge-cloud)

## Release criteria

- [ ] Four CPU Basic Spaces serve one pinned checkpoint through documented, authenticated HTTPS stage APIs. The end-to-end report verifies CPU execution and per-stage ownership of weights and KV cache. [Spaces feasibility](cpu-spaces-algorithm-research.md#1-verify-space-to-space-execution)
- [ ] A reproducible benchmark identifies the fastest Spaces configuration that meets the agreed quality floor and reports the gap against the GPU reference. [Algorithm selection criteria](cpu-spaces-algorithm-research.md#3-measure-quality-and-speed-against-a-gpu-reference)
- [ ] The provider withdraws readiness after a Space stage is lost and restores service through the same OllaBridge alias once the full pipeline is ready.

### CPU reference experiments

- [ ] Four physical CPU hosts serve one pinned checkpoint. The report shows model and KV-cache placement per host and gives a same-model comparison where memory allows it.
- [ ] The provider rejects a missing worker during startup and withdraws readiness after a worker is lost. A restarted complete cluster serves the same OllaBridge alias.
- [ ] The benchmark reports single-request latency, batch throughput, memory peaks, and quality scores for the candidates tested.
- [ ] The optional Jobs pilot verifies authenticated discovery and streaming, reports actual cost, and confirms cleanup of all four jobs.

Use llama.cpp layer splitting over TCP for the private-LAN and Jobs controls. The December 4 release added Qwen4 support and the December 5 upstream change added native InfiniBand and iWARP setup for compatible hardware. When the four-PC baseline is reproducible, it can serve as the comparison for RDMA, LocalAI model-split orchestration, Mesh LLM layer packages, Prima.cpp, and CPU batch throughput on server-class hardware. [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1), [RDMA change](https://github.com/ggml-org/llama.cpp/pull/28494), [LocalAI](https://localai.io/docs/administration/p2p-model-split/), [Mesh LLM](https://meshllm.cloud/docs/running-models/running-large-models/), [Prima.cpp](https://arxiv.org/abs/2504.08791), [AMD CPU batch benchmarks](https://www.amd.com/en/developer/resources/technical-articles/2026/performance-qualified-fp16-inference-and-expanded-quantization-o.html)
