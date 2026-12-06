#!/usr/bin/env python3
"""Compare greedy output of a pipeline endpoint with the unsharded model.

The reference is Hugging Face transformers on CPU, loading the same source
checkpoint in the same dtype. Both sides use the same chat template and the
same token budget. Token IDs are compared exactly; the report also records
the first divergent position and timings for both sides.

    python3 -m pipeline.compare --source /models/Qwen3-0.6B --endpoint http://127.0.0.1:8090 \
        --max-tokens 64 --output results/pipeline-equality-qwen3-0.6b.json
"""

import argparse
import json
import os
from pathlib import Path
import time
import urllib.request

import torch

PROMPTS = Path(__file__).with_name("prompts.json")


def call(endpoint, key, messages, max_tokens, model, template_kwargs):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}
    if template_kwargs:
        body["chat_template_kwargs"] = template_kwargs
    request = urllib.request.Request(f"{endpoint}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        result = json.load(response)
    return result, (time.perf_counter() - started) * 1000


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True, help="unsharded checkpoint directory")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", default="cpu-mesh")
    parser.add_argument("--key-env", default="CPU_MESH_API_KEY")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"))
    parser.add_argument("--threads", type=int, default=0, help="reference torch threads (0 = default)")
    parser.add_argument("--no-thinking", action="store_true", help="chat_template_kwargs enable_thinking=false")
    parser.add_argument("--label", default="")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.threads:
        torch.set_num_threads(args.threads)
    template_kwargs = {"enable_thinking": False} if args.no_thinking else {}
    tokenizer = AutoTokenizer.from_pretrained(args.source)
    model = AutoModelForCausalLM.from_pretrained(args.source, dtype=getattr(torch, args.dtype)).eval()
    stop = {t for t in (tokenizer.eos_token_id, tokenizer.pad_token_id) if t is not None}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end != tokenizer.unk_token_id:
        stop.add(im_end)
    rows = []
    for prompt in json.loads(PROMPTS.read_text()):
        ids = tokenizer.apply_chat_template(prompt["messages"], add_generation_prompt=True, return_tensors="pt",
                                            return_dict=True, **template_kwargs)["input_ids"]
        started = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(ids, max_new_tokens=args.max_tokens, do_sample=False, eos_token_id=list(stop),
                                 pad_token_id=next(iter(stop)))
        ref_ms = (time.perf_counter() - started) * 1000
        reference = [t for t in out[0, ids.shape[1]:].tolist()]
        while reference and reference[-1] in stop:
            reference.pop()
        result, pipe_ms = call(args.endpoint, os.environ[args.key_env], prompt["messages"], args.max_tokens,
                               args.model, template_kwargs)
        stats = result["cpu_shard"]
        got = stats["completion_token_ids"]
        first_diff = next((i for i, (a, b) in enumerate(zip(reference, got)) if a != b),
                          None if len(reference) == len(got) else min(len(reference), len(got)))
        rows.append({"id": prompt["id"], "prompt_tokens": int(ids.shape[1]), "reference_tokens": len(reference),
                     "pipeline_tokens": len(got), "equal": reference == got, "first_divergence": first_diff,
                     "reference_ms": round(ref_ms, 1), "pipeline_ms": round(pipe_ms, 1),
                     "pipeline_ttft_ms": stats.get("ttft_ms"), "pipeline_decode_tok_s": stats.get("decode_tok_s"),
                     "pipeline_text": result["choices"][0]["message"]["content"][:200]})
        print(json.dumps({k: rows[-1][k] for k in ("id", "equal", "first_divergence", "reference_ms", "pipeline_ms")}),
              flush=True)
    report = {"label": args.label, "source": args.source, "endpoint": args.endpoint, "max_tokens": args.max_tokens,
              "reference": {"runtime": "transformers", "dtype": args.dtype, "threads": torch.get_num_threads(),
                            "torch": torch.__version__},
              "template_kwargs": template_kwargs, "rows": rows,
              "equal": sum(r["equal"] for r in rows), "prompts": len(rows)}
    print(f"{report['equal']}/{report['prompts']} prompts produced identical greedy tokens")
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=1))
    return 0 if report["equal"] == report["prompts"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
