#!/usr/bin/env python3
"""Profile pipeline stages of a pinned Hub checkpoint one at a time, as CPU Basic Spaces would run them.

Each stage loads in its own child process, so the peak resident memory is that stage's alone, and
the shards that no later stage needs are deleted afterwards, so a checkpoint larger than this
machine's disk or memory can be profiled. For each stage it records load time, resident and peak
memory, prefill time for each prompt length (in 512-token chunks, as the coordinator sends them),
median decode time per token after each prompt, KV-cache bytes, and the bytes one decode step sends
to the next stage. Run it with the Space CPU limits:

    ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI STAGE_PREFILL=f32 taskset -c 0,1 \\
        python3 tools/research/bench/stage_profile.py Qwen/Qwen3-14B 40c06982... \\
        --layout bf16:0-11,11-22,22-32,32-40 --layout int8w:0-11,11-22,22-32,32-40 \\
        --layout int8w:0-20,20-40 --prompt-tokens 23,590 --steps 32 --output profile.json

STAGE_PREFILL=f32 runs bf16 prefill in fp32, as on CPUs without native bf16 (the Spaces).
A layout is SETTING:RANGES, where SETTING is f32, bf16, or a quantization such as int8w
(fp32 stage with int8 weights); the wire dtype between stages is --wire.
"""
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import resource
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def rss_gb():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1e6
    return 0.0


def profile_stage(repo, revision, setting, ranges, index, prompts, steps, threads, wire, cache_dir, queue):
    import torch
    from pipeline.quality import parse_setting, return_freed_memory
    from pipeline.runtime import WIRE_DTYPES
    from pipeline.runtime_stage import load_from_hub
    return_freed_memory()
    torch.set_num_threads(threads)
    s = parse_setting(setting)
    started = time.perf_counter()
    stage, _ = load_from_hub(repo, revision, ranges, index, s["dtype"], s["quant"], cache_dir=cache_dir)
    load_s = time.perf_counter() - started
    hidden, dtype = stage.c.hidden, getattr(stage, "compute_dtype", torch.float32)
    row = {"setting": setting, "ranges": ranges, "stage": index, "layers": [stage.start, stage.end],
           "load_s": round(load_s, 1), "rss_after_load_gb": round(rss_gb(), 2), "prompts": {}}
    generator = torch.Generator().manual_seed(index)

    def inputs(count, offset=0):
        if stage.first:
            return torch.arange(1000 + offset, 1000 + offset + count).unsqueeze(0)
        return torch.randn(1, count, hidden, generator=generator).to(WIRE_DTYPES[wire]).to(dtype)

    with torch.inference_mode():
        stage(inputs(4), stage.new_cache())  # warm-up
        for count in prompts:
            cache = stage.new_cache()
            started, chunks = time.perf_counter(), []
            for start in range(0, count, 512):
                n = min(512, count - start)
                t = time.perf_counter()
                out = stage(inputs(n, start), cache)
                chunks.append(round((time.perf_counter() - t) * 1000, 1))
            prefill_ms = (time.perf_counter() - started) * 1000
            times = []
            for step in range(steps):
                x = inputs(1, count + step)
                t = time.perf_counter()
                out = stage(x, cache)
                times.append((time.perf_counter() - t) * 1000)
            times.sort()
            row["prompts"][str(count)] = {
                "prefill_ms": round(prefill_ms, 1), "prefill_chunks_ms": chunks,
                "decode_ms_median": round(times[len(times) // 2], 2), "decode_ms_p90": round(times[int(len(times) * 0.9)], 2),
                "kv_bytes": cache.nbytes(),
                "decode_bytes_out": 0 if stage.last else hidden * WIRE_DTYPES[wire].itemsize,
                "prefill_bytes_out": 0 if stage.last else count * hidden * WIRE_DTYPES[wire].itemsize}
    row["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
    queue.put(row)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("repo")
    parser.add_argument("revision")
    parser.add_argument("--layout", action="append", required=True, help="SETTING:RANGES; repeat")
    parser.add_argument("--prompt-tokens", default="23,590")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--wire", default="bf16")
    parser.add_argument("--cache-dir")
    parser.add_argument("--keep-shards", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    from huggingface_hub import hf_hub_download
    from pipeline.model import ModelConfig, tensor_names

    prompts = [int(n) for n in args.prompt_tokens.split(",")]
    config = ModelConfig(json.loads(Path(hf_hub_download(args.repo, "config.json", revision=args.revision,
                                                         cache_dir=args.cache_dir)).read_text()))
    try:
        weight_map = json.loads(Path(hf_hub_download(args.repo, "model.safetensors.index.json",
                                                     revision=args.revision, cache_dir=args.cache_dir)).read_text())
        weight_map = weight_map["weight_map"]
    except Exception:  # noqa: BLE001 - single-file checkpoints have no index
        weight_map = {n: "model.safetensors" for n in tensor_names(config, 0, config.layers).values()}
    jobs = []
    for layout in args.layout:
        setting, ranges = layout.split(":")
        for index, part in enumerate(ranges.split(",")):
            start, end = map(int, part.split("-"))
            jobs.append((setting, ranges, index, start, end))
    jobs.sort(key=lambda job: (job[3], job[4]))  # walk the model front to back, so shards can be dropped

    def files(start, end):
        return {weight_map[n] for n in tensor_names(config, start, end).values()}

    rows = []
    context = multiprocessing.get_context("spawn")
    for number, (setting, ranges, index, start, end) in enumerate(jobs):
        queue = context.Queue()
        child = context.Process(target=profile_stage, args=(args.repo, args.revision, setting, ranges, index, prompts,
                                                            args.steps, args.threads, args.wire, args.cache_dir, queue))
        child.start()
        row = queue.get()
        child.join()
        rows.append(row)
        print(json.dumps(row), flush=True)
        if not args.keep_shards:
            later = set().union(*(files(j[3], j[4]) for j in jobs[number + 1:]))
            for file in files(start, end) - later:
                path = Path(hf_hub_download(args.repo, file, revision=args.revision, cache_dir=args.cache_dir))
                os.remove(path.resolve())
                path.unlink(missing_ok=True)
    report = {"repo": args.repo, "revision": args.revision, "prompt_tokens": prompts, "steps": args.steps,
              "threads": args.threads, "wire": args.wire, "cpu_affinity": sorted(os.sched_getaffinity(0)),
              "onednn_max_cpu_isa": os.environ.get("ONEDNN_MAX_CPU_ISA"),
              "stage_prefill": os.environ.get("STAGE_PREFILL"), "rows": rows}
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
