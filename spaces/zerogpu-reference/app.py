"""ZeroGPU reference: the unsharded checkpoint on one GPU with the pipeline benchmark's workloads.

`measure` runs pipeline.reference.measure inside one GPU allocation and returns
the report as JSON: in-allocation TTFT, decode rate, QA, and greedy token IDs
for the same prompts as pipeline.bench. `chat` answers one prompt in its own
allocation, so a client can time a request end to end, including ZeroGPU's
queue and allocation.
"""

import json
import os
import time

import gradio as gr
import spaces
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pipeline.reference import measure as run_measure

MODEL = os.environ.get("REF_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
REVISION = os.environ.get("REF_REVISION", "cdbee75f17c01a7cc42f958dc650907174af0554")
DTYPE = os.environ.get("REF_DTYPE", "bfloat16")
# JSON for the chat template, e.g. {"enable_thinking": false} to match pipeline.bench --no-thinking.
TEMPLATE_KWARGS = json.loads(os.environ.get("REF_CHAT_TEMPLATE_KWARGS") or "{}")

started = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=getattr(torch, DTYPE)).to("cuda").eval()
LOAD_S = round(time.perf_counter() - started, 1)


@spaces.GPU(duration=240)
def measure(max_tokens=32, reps=3, qa=24, greedy_tokens=32):
    t0 = time.perf_counter()
    report = run_measure(model, tokenizer, "cuda", max_tokens=int(max_tokens), reps=int(reps), qa_count=int(qa),
                         greedy_tokens=int(greedy_tokens), label=f"transformers ZeroGPU {DTYPE}",
                         template_kwargs=TEMPLATE_KWARGS)
    report.update(model=MODEL, revision=REVISION, load_s=LOAD_S, allocation_s=round(time.perf_counter() - t0, 2),
                  torch_cuda=torch.version.cuda)
    return json.dumps(report)


@spaces.GPU(duration=30)
@torch.inference_mode()
def chat(prompt, max_tokens=32):
    ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                        return_tensors="pt", return_dict=True, **TEMPLATE_KWARGS)["input_ids"].to("cuda")
    out = model.generate(ids, max_new_tokens=int(max_tokens), do_sample=False)
    return tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


with gr.Blocks(title="cpu-shard GPU reference") as demo:
    gr.Markdown(f"GPU reference for cpu-shard-llm: `{MODEL}` at `{REVISION[:12]}`, {DTYPE}.")
    with gr.Row():
        prompt = gr.Textbox(label="Prompt", value="What planet do humans live on?")
        answer = gr.Textbox(label="Answer")
    gr.Button("Chat").click(chat, [prompt], answer, api_name="chat")
    report = gr.Code(label="Benchmark report", language="json")
    gr.Button("Run benchmark").click(measure, [], report, api_name="measure")

demo.queue(max_size=8).launch()
