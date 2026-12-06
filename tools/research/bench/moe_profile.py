#!/usr/bin/env python3
"""Where a decode step of a real Qwen3-MoE stage spends its time, per weight setting.

Loads one stage of a pinned Hub checkpoint (only its shards are downloaded), prefills a context,
then times decode steps. Module hooks split each step into embedding, attention, router, experts,
norms and head; torch.profiler lists the top operators. Run it with the Space CPU limits:

    ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI taskset -c 0,1 python3 tools/research/bench/moe_profile.py \\
        Qwen/Qwen3-30B-A3B-Instruct-2507 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe \\
        --ranges 0-4,4-48 --index 0 --settings int8w,bf16,bf16/int8w,f32 --output moe-profile.json

Settings use pipeline.quality names: f32, bf16, int8w (fp32 stage with int8 weights) or DTYPE/QUANT.
"""
import argparse
import collections
import gc
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.model import Attention, RMSNorm, SparseMoE  # noqa: E402
from pipeline.quality import parse_setting, return_freed_memory  # noqa: E402
from pipeline.runtime_stage import load_from_hub  # noqa: E402


class Timer:
    """Wall time per module category, from forward pre/post hooks (CPU ops are synchronous)."""

    def __init__(self, stage):
        self.totals, self.stack, self.on = collections.Counter(), {}, False
        for name, module in stage.named_modules():
            if isinstance(module, Attention):
                self.watch(module, "attention")
            elif isinstance(module, SparseMoE):
                self.watch(module, "moe")
                self.watch(module.gate, "router")
            elif isinstance(module, RMSNorm):
                self.watch(module, "norm")
            elif name == "embed_tokens":
                self.watch(module, "embedding")
            elif name == "lm_head":
                self.watch(module, "head")
            elif name.endswith(".mlp") and not isinstance(module, SparseMoE):
                self.watch(module, "dense_mlp")

    def watch(self, module, label):
        def pre(*_):
            if self.on:
                self.stack[id(module)] = time.perf_counter()

        def post(*_):
            if self.on and id(module) in self.stack:
                self.totals[label] += time.perf_counter() - self.stack.pop(id(module))
        module.register_forward_pre_hook(pre)
        module.register_forward_hook(post)


def profile(args, setting):
    s = parse_setting(setting)
    started = time.perf_counter()
    stage, _ = load_from_hub(args.repo, args.revision, args.ranges, args.index, s["dtype"], s["quant"],
                             cache_dir=args.cache_dir)
    load_s = time.perf_counter() - started
    dtype = getattr(stage, "compute_dtype", torch.float32)
    generator = torch.Generator().manual_seed(0)

    def step_input(count, offset):
        if stage.first:
            return torch.randint(1000, 100000, (1, count), generator=generator)
        return torch.randn(1, count, stage.c.hidden, generator=generator).to(dtype)

    timer = Timer(stage)
    with torch.inference_mode():
        cache = stage.new_cache()
        for start in range(0, args.context, 512):
            stage(step_input(min(512, args.context - start), start), cache)
        for step in range(4):  # warm-up
            stage(step_input(1, step), cache)
        times = []
        timer.on = True
        for step in range(args.steps):
            t = time.perf_counter()
            stage(step_input(1, step), cache)
            times.append(time.perf_counter() - t)
        timer.on = False
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            for step in range(8):
                stage(step_input(1, step), cache)
    times.sort()
    step_ms = times[len(times) // 2] * 1000
    parts = {k: v * 1000 / args.steps for k, v in timer.totals.items()}
    if "moe" in parts:
        parts["experts"] = parts.pop("moe") - parts.get("router", 0.0)
    parts["other"] = sum(times) * 1000 / args.steps - sum(parts.values())
    ops = sorted(prof.key_averages(), key=lambda e: e.self_cpu_time_total, reverse=True)[:args.top]
    row = {"setting": setting, "layers": [stage.start, stage.end], "moe_layers": sum(isinstance(m, SparseMoE) for m in stage.modules()),
           "load_s": round(load_s, 1), "decode_ms_median": round(step_ms, 2),
           "decode_ms_per_layer": round(step_ms / (stage.end - stage.start), 2),
           "parts_ms": {k: round(v, 2) for k, v in sorted(parts.items(), key=lambda kv: -kv[1])},
           "top_ops": [{"op": e.key, "calls_per_step": e.count // 8, "self_ms_per_step": round(e.self_cpu_time_total / 8000, 3)}
                       for e in ops]}
    del stage, cache
    gc.collect()
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("repo")
    parser.add_argument("revision")
    parser.add_argument("--ranges", required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--settings", default="int8w,bf16")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument("--cache-dir")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    return_freed_memory()
    rows = []
    for setting in args.settings.split(","):
        rows.append(profile(args, setting))
        print(json.dumps(rows[-1]), flush=True)
    report = {"repo": args.repo, "revision": args.revision, "ranges": args.ranges, "index": args.index,
              "threads": args.threads, "context": args.context, "steps": args.steps, "torch": torch.__version__,
              "rows": rows}
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
