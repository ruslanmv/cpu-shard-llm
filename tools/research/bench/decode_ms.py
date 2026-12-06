#!/usr/bin/env python3
"""Median single-token decode time of one pipeline stage, as a CPU Basic Space would run it.

    ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI taskset -c 0,1 python3 tools/research/bench/decode_ms.py \
        /models/Qwen3-4B-Instruct-2507 0-11,11-22,22-33,33-36 1 --quant int8w

Spaces run on Xeon 8375C (Ice Lake: AVX-512 and VNNI, no AVX-512 BF16, no AMX) with a 2-CPU quota.
ONEDNN_MAX_CPU_ISA keeps oneDNN off AMX and AVX-512 BF16 on newer hosts; taskset and --threads 2
match the quota. Calibrate against a stage measured live before projecting Space speed: the 4B int8w
stage 1 above took 92 ms here and 101 ms on a Space.
"""
import argparse
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.runtime_stage import load_from_dir  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("source")
parser.add_argument("ranges")
parser.add_argument("index", type=int)
parser.add_argument("--dtype", default="bf16")
parser.add_argument("--quant")
parser.add_argument("--threads", type=int, default=2)
parser.add_argument("--steps", type=int, default=24)
args = parser.parse_args()
torch.set_num_threads(args.threads)
stage, _ = load_from_dir(args.source, args.ranges, args.index, dtype=args.dtype, quant=args.quant)
cache, hidden, dtype = stage.new_cache(), stage.c.hidden, stage.compute_dtype
with torch.inference_mode():
    stage(torch.randint(10, 1000, (1, 16)) if stage.first else torch.randn(1, 16, hidden, dtype=dtype), cache)
    times = []
    for step in range(args.steps):
        x = torch.tensor([[100 + step]]) if stage.first else torch.randn(1, 1, hidden, dtype=dtype)
        started = time.perf_counter()
        stage(x, cache)
        times.append(time.perf_counter() - started)
times.sort()
print(f"stage {args.index} ({args.ranges}) {args.quant or args.dtype}: {times[len(times) // 2] * 1e3:.1f} ms/token")
