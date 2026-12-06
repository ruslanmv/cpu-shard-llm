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

The same Space also serves a persistent binary WebSocket. `/v1/ws/echo` returns each message, and `/v1/ws/relay` forwards each message to the next stage over one long-lived connection. The upgrade request is signed like an HTTPS request, and every message carries a sequence number and an HMAC. Compare the two transports with `python3 -m transport.ws_probe`; it stops at the first 429.
