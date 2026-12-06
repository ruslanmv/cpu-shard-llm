#!/usr/bin/env python3
"""Matched single-device reference: standard transformers inference, same workloads as bench.py.

Runs the unsharded checkpoint on one device (CUDA if available, else CPU)
with the same chat prompts, QA set, token limits, and greedy decoding as
pipeline.bench, and writes the same report fields. Intended for the GPU
reference run, e.g. as a Hugging Face Job:

    hf jobs run --flavor t4-small --timeout 30m pytorch/pytorch:latest \\
        bash -c "pip install transformers==5.26.0 accelerate && git clone ... && \\
                 python3 -m pipeline.reference --model Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f... \\
                 --dtype bfloat16 --output /tmp/ref.json"

Speed: TTFT is the prefill time of the prompt; decode tok/s excludes the first token.
"""

import argparse
import json
from pathlib import Path
import platform
import time

import torch

from pipeline.bench import LONG, PROMPTS, SHORT, qa_items, score


def measure(model, tokenizer, device, *, max_tokens=32, reps=3, qa_count=24, greedy_tokens=32, label="",
            template_kwargs=None):
    """Run the bench.py workloads on an already loaded model and return the report dict.

    template_kwargs go to the chat template, e.g. {"enable_thinking": False} to match
    pipeline.bench --no-thinking.
    """
    template_kwargs = dict(template_kwargs or {})
    stop = [t for t in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")) if isinstance(t, int)]

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    @torch.inference_mode()
    def run(messages, limit):
        ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                            return_dict=True, **template_kwargs)["input_ids"].to(device)
        sync()
        t0 = time.perf_counter()
        out = model(ids, use_cache=True)
        past, token = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
        sync()
        ttft = time.perf_counter() - t0
        generated = [int(token)]
        t1 = time.perf_counter()
        while len(generated) < limit and generated[-1] not in stop:
            out = model(token, past_key_values=past, use_cache=True)
            past, token = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
            generated.append(int(token))
        sync()
        decode_s = time.perf_counter() - t1
        while generated and generated[-1] in stop:
            generated.pop()
        return {"prompt_tokens": ids.shape[1], "tokens": generated, "ttft_ms": ttft * 1000,
                "decode_tok_s": (len(generated) - 1) / decode_s if decode_s > 0 and len(generated) > 1 else None}

    def speed(messages):
        run(messages, 4)  # warm-up
        rows = [run(messages, max_tokens) for _ in range(reps)]
        med = lambda xs: round(sorted(xs)[len(xs) // 2], 3)  # noqa: E731
        return {"reps": reps, "prompt_tokens": rows[0]["prompt_tokens"],
                "completion_tokens": [len(r["tokens"]) for r in rows],
                "server_ttft_ms_median": med([r["ttft_ms"] for r in rows]),
                "decode_tok_s_median": med([r["decode_tok_s"] for r in rows if r["decode_tok_s"]])}

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    report = {"label": label, "device": torch.cuda.get_device_name() if device == "cuda" else platform.processor() or "cpu",
              "torch": torch.__version__, "threads": torch.get_num_threads(), "max_tokens": max_tokens,
              "chat_template_kwargs": template_kwargs,
              "short": speed(SHORT), "long": speed(LONG)}
    qa = []
    for question, answer in qa_items(qa_count):
        text = tokenizer.decode(run([{"role": "user", "content": question}], 12)["tokens"], skip_special_tokens=True)
        qa.append({"q": question, "answer": answer, "text": text, "correct": score(text, answer)})
    report["qa"] = {"items": len(qa), "correct": sum(r["correct"] for r in qa), "rows": qa}
    report["greedy"] = {p["id"]: run(p["messages"], greedy_tokens)["tokens"] for p in PROMPTS}
    if device == "cuda":
        report["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="Hub repo or local directory")
    parser.add_argument("--revision")
    parser.add_argument("--dtype", default="bfloat16", choices=("float32", "bfloat16", "float16"))
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--qa", type=int, default=24)
    parser.add_argument("--greedy-tokens", type=int, default=32)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--no-thinking", action="store_true", help="chat template enable_thinking=False")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.threads:
        torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                                                 dtype=getattr(torch, args.dtype)).to(device).eval()
    load_s = time.perf_counter() - started
    report = measure(model, tokenizer, device, max_tokens=args.max_tokens, reps=args.reps, qa_count=args.qa,
                     greedy_tokens=args.greedy_tokens, label=f"transformers {device} {args.dtype}",
                     template_kwargs={"enable_thinking": False} if args.no_thinking else None)
    report.update(model=args.model, revision=args.revision, load_s=round(load_s, 1))
    Path(args.output).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("label", "device", "short", "long")}), "qa", report["qa"]["correct"])


if __name__ == "__main__":
    main()
