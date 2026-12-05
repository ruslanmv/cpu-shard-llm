---
title: CPU Shard pipeline stage
emoji: 🧩
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: One layer stage of an LLM split across CPU Spaces
---

# CPU Shard pipeline stage

One stage of [cpu-shard-llm](https://github.com/ruslanmv/cpu-shard-llm): a contiguous range of decoder layers from a pinned checkpoint, served over signed HTTPS. Stage 0 also serves the OpenAI-compatible API. See [`docs/pipeline.md`](https://github.com/ruslanmv/cpu-shard-llm/blob/main/docs/pipeline.md).
