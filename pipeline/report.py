#!/usr/bin/env python3
"""Summarize results/pipeline/*.json as Markdown tables."""

import argparse
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


def name(path):
    return Path(path).stem.replace("bench-spaces-", "").replace("reference-", "")


def agreement(a, b):
    """Mean fraction of greedy tokens equal before the first divergence, over shared prompts."""
    shares = []
    for key in set(a) & set(b):
        x, y = a[key], b[key]
        n = max(len(x), len(y), 1)
        same = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
        shares.append(same / n)
    return round(sum(shares) / len(shares), 3) if shares else None


def bench_table(files, reference):
    ref = load(reference)["greedy"] if reference and Path(reference).exists() else None
    lines = ["| Config | Stages: layers | Weights | Decode tok/s (short) | TTFT short / long (s) | Aggregate tok/s at 1 / 2 / 4 | Peak RSS per stage (GB) | QA | Greedy agreement* |",
             "|---|---|---|---|---|---|---|---|---|"]
    for path in files:
        d = load(path)
        pipeline = d.get("pipeline") or {}
        stages = pipeline.get("stages") or []
        if stages:
            settings = stages[0]["settings"]
            weights = settings["dtype"] + (f" + {settings['quant']}" if settings.get("quant") else "") + \
                (f", wire {settings['wire']}" if settings.get("wire") != "f32" else "")
            layout = " · ".join(f"{s['layers'][0]}–{s['layers'][1]}" for s in stages)
            after = {s["stage"]: s for s in d.get("pipeline_after", pipeline)["stages"]}
            rss = " / ".join(f"{after[s['stage']]['memory'].get('peak_rss', 0) / 1e9:.1f}" for s in stages)
        elif pipeline.get("server") == "llama.cpp":
            weights = "GGUF " + Path(pipeline.get("model_path") or "?").stem.rsplit("-", 1)[-1]
            layout, rss = "one Space, llama.cpp", "–"
        else:  # pipeline.reference report: one device, unsharded
            weights = d.get("label", "").rsplit(" ", 1)[-1]
            layout = d.get("device", "one device")
            rss = f"GPU {d['peak_gpu_memory_gb']}" if d.get("peak_gpu_memory_gb") else "–"
        short, long = d.get("short") or {}, d.get("long") or {}
        seconds = lambda ms: f"{ms / 1000:.1f}" if ms >= 1000 else f"{ms / 1000:.2f}"  # noqa: E731
        ttft = seconds(short.get("server_ttft_ms_median") or 0) + " / " + \
            (seconds(long["server_ttft_ms_median"]) if long else "–")
        conc = " / ".join(f"{c['aggregate_tok_s']:.2f}" for c in d.get("concurrent", [])) or "–"
        qa = f"{d['qa']['correct']}/{d['qa']['items']}" if d.get("qa") else "–"
        agree = agreement(d["greedy"], ref) if ref and d.get("greedy") else None
        agree = "–" if agree is None else agree
        spec = ""
        if short.get("speculative"):
            s = short["speculative"]
            acc = sum(x["accepted"] for x in s) / max(sum(x["proposed"] for x in s), 1)
            spec = f" (draft acceptance {acc:.0%})"
        lines.append(f"| {name(path)} | {layout} | {weights} | "
                     f"{short.get('decode_tok_s_median')}{spec} | {ttft} | {conc} | {rss} | {qa} | {agree} |")
    return "\n".join(lines)


def per_stage_table(files):
    lines = ["| Config | Decode compute ms per stage | Sum of compute | Wall per token | Transport and overhead |",
             "|---|---|---|---|---|"]
    for path in files:
        d = load(path)
        short = d.get("short") or {}
        per = short.get("decode_per_stage_ms_median") or {}
        rate = short.get("decode_tok_s_median")
        if not per or not rate or short.get("speculative"):
            continue
        compute = [per[k]["compute_ms"] for k in sorted(per, key=int)]
        wall = 1000 / rate
        lines.append(f"| {name(path)} | {' / '.join(f'{c:.0f}' for c in compute)} | "
                     f"{sum(compute):.0f} | {wall:.0f} | {wall - sum(compute):.0f} |")
    return "\n".join(lines)


def quality_table(path):
    d = load(path)
    lines = [f"Model {d['model']} at `{d['revision'][:12]}`, layout {d['ranges']}, {d['corpus']['windows']} × "
             f"{d['corpus']['window_tokens']} tokens of wikitext-2 test.", "",
             "| Setting | Perplexity | Δ vs fp32 | Top-1 agreement | Mean KL |", "|---|---|---|---|---|"]
    base = d["rows"][0]["perplexity"]
    for r in d["rows"]:
        lines.append(f"| {r['setting']} | {r['perplexity']:.3f} | {100 * (r['perplexity'] / base - 1):+.2f}% | "
                     f"{100 * r['top1_agreement']:.1f}% | {r['mean_kl']:.4f} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/pipeline")
    parser.add_argument("--model", default="qwen3-4b")
    parser.add_argument("--reference", help="bench JSON whose greedy tokens are the reference")
    args = parser.parse_args(argv)
    root = Path(args.results)
    files = sorted(root.glob(f"bench-spaces-{args.model}-*.json"))
    references = sorted(p for p in root.glob(f"reference-*{args.model}*.json") if "e2e" not in p.stem)
    reference = args.reference or (str(references[0]) if references else None)
    if reference:
        print(f"*Greedy agreement: mean share of 32 greedy tokens equal to `{name(reference)}` before the first "
              "divergence, over the 8 fixed prompts.\n")
    print(bench_table(references + files, reference), "\n")
    print(per_stage_table(files), "\n")
    for quality in sorted(root.glob(f"quality-{args.model}*.json")):
        print(quality_table(quality), "\n")


if __name__ == "__main__":
    main()
