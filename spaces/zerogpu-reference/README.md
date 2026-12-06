---
title: cpu-shard GPU reference
emoji: 📏
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
python_version: "3.12"
pinned: false
license: apache-2.0
short_description: Single-GPU reference for the cpu-shard-llm benchmarks
---

Runs the unsharded checkpoint on one ZeroGPU allocation with the same fixed
workloads as `pipeline.bench` in [cpu-shard-llm](https://github.com/ruslanmv/cpu-shard-llm).
Set `REF_MODEL`, `REF_REVISION`, and `REF_DTYPE` as Space variables to change the model.
