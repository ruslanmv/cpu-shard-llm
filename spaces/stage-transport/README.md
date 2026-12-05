---
title: CPU Shard stage transport
emoji: 🔗
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: Authenticated binary tensor transport between CPU stages
---

# CPU Shard stage transport

Feasibility fixture for [cpu-shard-llm](https://github.com/ruslanmv/cpu-shard-llm). It accepts signed binary tensor frames over HTTPS, returns them unchanged, and can relay them to a next stage. It runs no model.

Every endpoint except `/healthz` requires an HMAC signature made with the `STAGE_KEY` Space secret. See [`docs/stage-transport.md`](https://github.com/ruslanmv/cpu-shard-llm/blob/main/docs/stage-transport.md) for setup and the probe.
