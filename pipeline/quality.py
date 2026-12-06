#!/usr/bin/env python3
"""Teacher-forced quality of pipeline settings against the fp32 pipeline.

Runs fixed windows of a pinned text corpus through the stages one stage at a
time, so only one stage is in memory and a 4B fp32 reference fits on a small
machine. For every setting it reports perplexity, top-1 agreement with the
fp32 reference, and mean KL(reference || setting) over next-token
distributions. Settings: stage dtype (f32, bf16), int8 dynamic quantization,
and the activation dtype on the wire between stages (f32, bf16).

The fp32 four-stage pipeline itself matches unsharded transformers exactly
(see pipeline.compare), so it is the reference here.
"""

import argparse
import gc
import json
from pathlib import Path
import time

import torch

from pipeline.runtime_stage import load_from_dir
from pipeline.split import layer_costs, partition, source_index
from pipeline.model import ModelConfig

CORPUS = ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3",
          "wikitext-2-raw-v1/test-00000-of-00001.parquet")
WIRE = {"f32": torch.float32, "bf16": torch.bfloat16}


def parse_setting(text):
    """'f32', 'bf16', or an int8 mode from runtime_stage.QUANTS, with optional '+wire-bf16'."""
    base, _, wire = text.partition("+wire-")
    dtype, quant = ("f32", base) if base.startswith("int") else (base, None)
    return {"name": text, "dtype": dtype, "quant": quant, "wire": wire or "f32"}


def corpus_windows(tokenizer, windows, length):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    path = hf_hub_download(CORPUS[0], CORPUS[2], revision=CORPUS[1], repo_type="dataset")
    text = "".join(pq.read_table(path).column("text").to_pylist())
    ids = tokenizer(text[: windows * length * 8])["input_ids"]
    if len(ids) < windows * length:
        raise ValueError("corpus too short")
    return torch.tensor(ids[: windows * length]).view(windows, length)


@torch.inference_mode()
def run(source, ranges, setting, tokens, threads):
    """Return log-probabilities [W, L, V] (float32) and per-stage seconds."""
    torch.set_num_threads(threads)
    x, seconds, peak = tokens, [], 0
    count = len(ranges.split(","))
    for index in range(count):
        stage, _ = load_from_dir(source, ranges, index, setting["dtype"], setting["quant"])
        started = time.perf_counter()
        outputs = []
        for window in x:
            out = stage(window.unsqueeze(0), stage.new_cache(), logits_for="all")
            outputs.append(out[0] if index == count - 1 else out[0].to(WIRE[setting["wire"]]).to(out.dtype))
        seconds.append(round(time.perf_counter() - started, 2))
        x = torch.stack(outputs)
        del stage
        gc.collect()
    return torch.log_softmax(x.float(), dim=-1), seconds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True)
    parser.add_argument("--model", default="")
    parser.add_argument("--revision", default="")
    parser.add_argument("--stages", type=int, default=4)
    parser.add_argument("--balance", default="compute")
    parser.add_argument("--settings", default="bf16,f32+wire-bf16,int8-tensor,int8-channel,int8-channel-head16,int8-channel-head16+wire-bf16")
    parser.add_argument("--windows", type=int, default=6)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    from transformers import AutoTokenizer

    config = ModelConfig.load(Path(args.source) / "config.json")
    costs, first, last = layer_costs(config, source_index(args.source), args.balance)
    ranges = ",".join(f"{a}-{b}" for a, b in partition(costs, args.stages, first, last))
    tokens = corpus_windows(AutoTokenizer.from_pretrained(args.source), args.windows, args.window)
    targets = tokens[:, 1:]
    reference, ref_seconds = run(args.source, ranges, parse_setting("f32"), tokens, args.threads)
    ref = reference[:, :-1]
    ref_top = ref.argmax(-1)
    ref_nll = -ref.gather(-1, targets.unsqueeze(-1)).mean().item()
    rows = [{"setting": "f32", "dtype": "f32", "quant": None, "wire": "f32", "perplexity": round(float(torch.exp(torch.tensor(ref_nll))), 4),
             "top1_agreement": 1.0, "mean_kl": 0.0, "stage_seconds": ref_seconds}]
    print(json.dumps(rows[-1]), flush=True)
    for text in filter(None, args.settings.split(",")):
        setting = parse_setting(text)
        got, seconds = run(args.source, ranges, setting, tokens, args.threads)
        got = got[:, :-1]
        nll = -got.gather(-1, targets.unsqueeze(-1)).mean().item()
        kl = (ref.exp() * (ref - got)).sum(-1).mean().item()
        rows.append({"setting": text, "dtype": setting["dtype"], "quant": setting["quant"], "wire": setting["wire"],
                     "perplexity": round(float(torch.exp(torch.tensor(nll))), 4),
                     "top1_agreement": round((got.argmax(-1) == ref_top).float().mean().item(), 5),
                     "mean_kl": round(kl, 6), "stage_seconds": seconds})
        print(json.dumps(rows[-1]), flush=True)
        del got
        gc.collect()
    report = {"model": args.model, "revision": args.revision, "ranges": ranges, "balance": args.balance,
              "corpus": {"repo": CORPUS[0], "revision": CORPUS[1], "file": CORPUS[2],
                         "windows": args.windows, "window_tokens": args.window},
              "torch": torch.__version__, "threads": args.threads, "rows": rows}
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
