# CPU Shard LLM project instructions

CPU Shard LLM runs one complete GGUF model across four CPU hosts using llama.cpp RPC. It serves inference through one OpenAI-compatible endpoint for OllaBridge Cloud clients. The coordinator is also a CPU worker.

@docs/developer-handoff.md

Use the [rollout plan](docs/four-node-rollout.md) for milestones and the [README](README.md) for operator commands. Start with the required-worker startup fix in the handoff unless the operator asks for a different milestone. Keep the existing CPU-only runtime, OpenAI chat and streaming contract, and Hugging Face Jobs dry-run workflow usable as you make changes.
