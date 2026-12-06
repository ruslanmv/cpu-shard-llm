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

With --repo, the checkpoint streams from the Hub instead of a local directory:
the model is cut into slices of --slice-layers layers, each slice's shard files
are downloaded, the reference and every setting run through that slice, and
shards that no later slice needs are deleted. Disk and memory then hold about
one slice, so a 61 GB checkpoint can be checked on a small machine.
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
    """'f32', 'bf16', a quantization ('int8w', 'q8_0-sim', a runtime_stage.QUANTS mode) on an fp32 stage,
    or 'DTYPE/QUANT' (such as 'bf16/int8w'), with an optional '+wire-bf16'."""
    base, _, wire = text.partition("+wire-")
    if "/" in base:
        dtype, quant = base.split("/", 1)
    else:
        dtype, quant = ("f32", base) if base.startswith(("int", "q8_0")) else (base, None)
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


def forward_window(stage, window, path="prefill", prefill_tokens=0):
    """One window through one stage, as [L, H] hidden states or [L, V] logits for every position.

    path="prefill": the whole window as one batch, as the gate always did. With int8w this takes the
    dequantize + fp32 GEMM branch, which production uses only for long prompts.
    path="decode": the first prefill_tokens as one batch, then one token per call through the KV cache,
    as generation runs: int8w uses the packed kernel with bf16 inputs and bf16 uses GEMV. Every later
    position is scored from its own decode step.
    """
    cache = stage.new_cache()
    if path == "prefill":
        return stage(window.unsqueeze(0), cache, logits_for="all")[0]
    outputs = []
    if prefill_tokens:
        outputs.append(stage(window[:prefill_tokens].unsqueeze(0), cache, logits_for="all")[0])
    for t in range(prefill_tokens, window.shape[0]):
        outputs.append(stage(window[t:t + 1].unsqueeze(0), cache, logits_for="all")[0])
    return torch.cat(outputs)


def return_freed_memory(threshold=1 << 20):
    """Allocate buffers above 1 MiB with mmap so freed weights go back to the OS (glibc only).

    Loading one slice after another reuses many expert-sized buffers (a few MB each). With glibc's
    adaptive threshold they stay in the heap, and a 30B run grew past 14 GB; with a fixed threshold
    it stayed near 6 GB. Same as MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_TRIM_THRESHOLD_=1048576.
    """
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt(-3, threshold)  # M_MMAP_THRESHOLD
        libc.mallopt(-1, threshold)  # M_TRIM_THRESHOLD
    except (OSError, AttributeError):
        pass


@torch.inference_mode()
def run_streamed(repo, revision, settings, tokens, threads, slice_layers, cache_dir, log=print, resume_dir=None,
                 path="prefill", prefill_tokens=0, stage_ranges=None):
    """Reference (fp32) and settings side by side, one slice of layers at a time. Returns report rows.

    The fp32 reference always runs as one batch per window; settings run on `path` (see forward_window).
    With stage_ranges ("0-11,11-22,..."), slices also break at every stage boundary and the wire dtype
    cast is applied only there, as between real stages; otherwise it is applied after every slice.

    Activations after each slice are saved to resume_dir (if given), so an interrupted run resumes at the
    next slice. Final logits are scored one window at a time, so only the reference log-probabilities
    ([windows, length, vocab] float32) are held in full.
    """
    import os
    from huggingface_hub import hf_hub_download
    from pipeline.model import tensor_names
    from pipeline.runtime_stage import load_from_hub
    torch.set_num_threads(threads)
    return_freed_memory()
    config = ModelConfig(json.loads(Path(hf_hub_download(repo, "config.json", revision=revision,
                                                         cache_dir=cache_dir)).read_text()))
    try:
        weight_map = json.loads(Path(hf_hub_download(repo, "model.safetensors.index.json", revision=revision,
                                                     cache_dir=cache_dir)).read_text())["weight_map"]
    except Exception:  # noqa: BLE001 - single-file checkpoints have no index
        weight_map = {n: "model.safetensors" for n in tensor_names(config, 0, config.layers).values()}
    cuts = None
    if stage_ranges:
        cuts = {int(part.split("-")[1]) for part in stage_ranges.split(",")}
        if max(cuts) != config.layers:
            raise ValueError(f"stage ranges {stage_ranges} do not end at layer {config.layers}")
    bounds = sorted(set(range(0, config.layers, slice_layers)) | (cuts or set()) | {config.layers})
    ranges = ",".join(f"{a}-{b}" for a, b in zip(bounds, bounds[1:]))
    files = [sorted({weight_map[n] for n in tensor_names(config, a, b).values()}) for a, b in zip(bounds, bounds[1:])]
    all_settings = [parse_setting("f32")] + settings
    names = [s["name"] for s in all_settings]
    x = {name: tokens for name in names}
    seconds = {name: 0.0 for name in names}
    first = 0
    resume = Path(resume_dir) if resume_dir else None
    if resume:
        resume.mkdir(parents=True, exist_ok=True)
        done = sorted(int(p.stem.split("-")[1]) for p in resume.glob("slice-*.pt"))
        if done:
            state = torch.load(resume / f"slice-{done[-1]}.pt")
            if state["ranges"] == ranges and state["settings"] == names and state.get("path") == path:
                x, seconds, first = state["x"], state["seconds"], done[-1] + 1
                log(f"resuming after slice {first}/{len(files)}")
    last = len(files) - 1
    targets = tokens[:, 1:]
    totals = {}
    for index in range(first, len(files)):
        ref_logprobs = None
        for setting in all_settings:
            name = setting["name"]
            stage, _ = load_from_hub(repo, revision, ranges, index, setting["dtype"], setting["quant"], cache_dir=cache_dir)
            started = time.perf_counter()
            mode = "prefill" if name == "f32" else path
            if index < last:
                outputs = [forward_window(stage, w, mode, prefill_tokens) for w in x[name]]
                at_boundary = cuts is None or bounds[index + 1] in cuts
                x[name] = torch.stack([o.to(WIRE[setting["wire"]]).to(o.dtype) if at_boundary else o
                                       for o in outputs])
                del outputs
            else:  # score each window as it is produced
                if ref_logprobs is None:
                    ref_logprobs = []
                total = {"nll": 0.0, "top1": 0, "kl": 0.0, "count": 0}
                for w_index, window in enumerate(x[name]):
                    got = torch.log_softmax(forward_window(stage, window, mode, prefill_tokens).float(),
                                            dim=-1)[:-1]
                    if name == "f32":
                        ref_logprobs.append(got)
                    ref = ref_logprobs[w_index]
                    target = targets[w_index]
                    total["nll"] += -got.gather(-1, target.unsqueeze(-1)).sum().item()
                    total["top1"] += (got.argmax(-1) == ref.argmax(-1)).sum().item()
                    total["kl"] += (ref.exp() * (ref - got)).sum().item()
                    total["count"] += target.numel()
                    del got
                totals[name] = total
            seconds[name] += time.perf_counter() - started
            del stage
            gc.collect()
        later = {f for names_ in files[index + 1:] for f in names_}
        for file in set(files[index]) - later:  # free disk: this shard is not needed again
            path = Path(hf_hub_download(repo, file, revision=revision, cache_dir=cache_dir))
            os.remove(path.resolve())
            path.unlink(missing_ok=True)
        if resume and index < last:
            torch.save({"ranges": ranges, "settings": names, "x": x, "seconds": seconds, "path": path}, resume / f"slice-{index}.pt")
            for old in resume.glob("slice-*.pt"):
                if old.name != f"slice-{index}.pt":
                    old.unlink()
        log(f"slice {index + 1}/{len(files)} layers {bounds[index]}-{bounds[index + 1]} done")
    rows = []
    for setting in all_settings:
        t = totals[setting["name"]]
        rows.append({"setting": setting["name"], "dtype": setting["dtype"], "quant": setting["quant"],
                     "wire": setting["wire"],
                     "perplexity": round(float(torch.exp(torch.tensor(t["nll"] / t["count"]))), 4),
                     "top1_agreement": round(t["top1"] / t["count"], 5), "mean_kl": round(t["kl"] / t["count"], 6),
                     "seconds": round(seconds[setting["name"]], 1)})
    return rows, ranges


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", help="local checkpoint directory")
    parser.add_argument("--repo", help="stream this Hub repository instead of --source (needs --revision)")
    parser.add_argument("--slice-layers", type=int, default=3, help="with --repo: layers per streamed slice")
    parser.add_argument("--cache-dir", help="with --repo: Hugging Face cache directory for the streamed shards")
    parser.add_argument("--resume-dir", help="with --repo: save activations after each slice here and resume from them")
    parser.add_argument("--path", choices=("prefill", "decode"), default="prefill",
                        help="with --repo: run settings as one batch per window, or token by token through the "
                             "KV cache as decode does (the fp32 reference always runs as one batch)")
    parser.add_argument("--prefill-tokens", type=int, default=0,
                        help="with --path decode: tokens per window sent as one prefill batch first")
    parser.add_argument("--stage-ranges", help="with --repo: production stage layout; wire casts only at its boundaries")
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

    if args.repo:
        if not args.revision:
            parser.error("--repo needs --revision (a commit hash)")
        tokenizer = AutoTokenizer.from_pretrained(args.repo, revision=args.revision, cache_dir=args.cache_dir)
        tokens = corpus_windows(tokenizer, args.windows, args.window)
        settings = [parse_setting(t) for t in filter(None, args.settings.split(","))]
        rows, ranges = run_streamed(args.repo, args.revision, settings, tokens, args.threads, args.slice_layers,
                                    args.cache_dir, log=lambda m: print(m, flush=True), resume_dir=args.resume_dir,
                                    path=args.path, prefill_tokens=args.prefill_tokens, stage_ranges=args.stage_ranges)
        for row in rows:
            print(json.dumps(row), flush=True)
        report = {"model": args.model or args.repo, "revision": args.revision, "ranges": ranges, "streamed": True,
                  "path": args.path, "prefill_tokens": args.prefill_tokens, "stage_ranges": args.stage_ranges,
                  "corpus": {"repo": CORPUS[0], "revision": CORPUS[1], "file": CORPUS[2],
                             "windows": args.windows, "window_tokens": args.window},
                  "torch": torch.__version__, "threads": args.threads, "rows": rows}
        if args.output:
            Path(args.output).write_text(json.dumps(report, indent=1))
        return
    if not args.source:
        parser.error("give --source or --repo")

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
