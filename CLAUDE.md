# CPU Shard LLM project instructions

CPU Shard LLM runs one complete GGUF model across CPU hosts using llama.cpp RPC today. The project targets one complete model across four Hugging Face CPU Spaces, with an OpenAI-compatible endpoint for OllaBridge Cloud and measured performance and quality against a GPU reference.

@docs/developer-handoff.md

Use the [rollout plan](docs/four-node-rollout.md) for milestones and the [README](README.md) for operator commands. Start with the [CPU Spaces feasibility test](docs/cpu-spaces-algorithm-research.md#1-verify-space-to-space-execution) and the reproducible comparison harness. Use the existing CPU-only RPC runtime as the local reference and preserve the OpenAI chat and streaming contract.
