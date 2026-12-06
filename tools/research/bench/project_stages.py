#!/usr/bin/env python3
"""Project Space time to first token, decode speed and inter-stage calls from a stage_profile.py report.

Space time = local stage time x a calibration factor per setting (live / local for the same stage),
plus one Space-to-Space hop per stage boundary for every prefill chunk and decode step. Hop time is
interpolated from the measured Space-to-Space round trips in docs/stage-transport.md (6.7 ms p50 for
8 KiB, 67.6 ms for 4 MiB).

    python3 tools/research/bench/project_stages.py results/pipeline/profile-qwen3-14b-stages.json \\
        --calibration bf16=1.74:1.20 --calibration int8w=1.10 --max-tokens 32 --output projection.json
"""
import argparse
import collections
import json
from pathlib import Path

HOP_SMALL = (8 * 1024, 6.7)          # bytes, ms p50 between two CPU Basic Spaces
HOP_LARGE = (4 * 1024 * 1024, 67.6)


def hop_ms(payload):
    (b0, t0), (b1, t1) = HOP_SMALL, HOP_LARGE
    if payload <= b0:
        return t0
    return t0 + (t1 - t0) * (payload - b0) / (b1 - b0)


def project(rows, calibration, max_tokens):
    layouts = collections.defaultdict(list)
    for row in rows:
        layouts[(row["setting"], row["ranges"])].append(row)
    out = []
    for (setting, ranges), stages in layouts.items():
        stages.sort(key=lambda r: r["stage"])
        factor, prefill_factor = calibration.get(setting, (1.0, 1.0))
        boundaries = len(stages) - 1
        entry = {"setting": setting, "ranges": ranges, "stages": len(stages), "calibration": {"decode": factor, "prefill": prefill_factor},
                 "peak_rss_gb": [r["peak_rss_gb"] for r in stages],
                 "rss_after_load_gb": [r["rss_after_load_gb"] for r in stages], "prompts": {}}
        for prompt in stages[0]["prompts"]:
            p = [r["prompts"][prompt] for r in stages]
            chunks = len(p[0]["prefill_chunks_ms"])
            prefill_hops = sum(hop_ms(x["prefill_bytes_out"] / chunks) * chunks for x in p[:-1])
            decode_hops = sum(hop_ms(x["decode_bytes_out"]) for x in p[:-1])
            compute_prefill = sum(x["prefill_ms"] for x in p) * prefill_factor
            compute_decode = sum(x["decode_ms_median"] for x in p) * factor
            step = compute_decode + decode_hops
            entry["prompts"][prompt] = {
                "local_prefill_ms": round(sum(x["prefill_ms"] for x in p), 1),
                "local_decode_ms": round(sum(x["decode_ms_median"] for x in p), 1),
                "space_ttft_ms": round(compute_prefill + prefill_hops),
                "space_decode_ms_per_token": round(step, 1),
                "space_decode_tok_s": round(1000 / step, 3),
                "hop_share_of_decode": round(decode_hops / step, 3),
                "inter_stage_calls": boundaries * (chunks + max_tokens - 1),
            }
        out.append(entry)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("profile")
    parser.add_argument("--calibration", action="append", default=[],
                        help="SETTING=DECODE[:PREFILL], Space time / local time; PREFILL defaults to DECODE")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    calibration = {}
    for item in args.calibration:
        name, _, factors = item.partition("=")
        decode, _, prefill = factors.partition(":")
        calibration[name] = (float(decode), float(prefill or decode))
    report = json.loads(Path(args.profile).read_text())
    result = {"profile": args.profile, "repo": report["repo"], "revision": report["revision"],
              "max_tokens": args.max_tokens, "hop_model_ms": {"8KiB": HOP_SMALL[1], "4MiB": HOP_LARGE[1]},
              "layouts": project(report["rows"], calibration, args.max_tokens)}
    text = json.dumps(result, indent=1)
    if args.output:
        Path(args.output).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
