#!/usr/bin/env python3
"""Benchmark an OpenAI-compatible pipeline endpoint: speed, concurrency, task score.

Workloads, all greedy and with fixed inputs:
  short     one short chat prompt, streamed: TTFT and decode rate
  long      a ~600-token prompt, streamed: TTFT (prefill) and decode rate
  concurrent N requests at once for N in --concurrency: aggregate output tok/s
  qa        fixed arithmetic questions, exact-match accuracy
  greedy    the compare prompt set; token IDs are stored so settings can be
            compared offline for greedy agreement

The report includes the pipeline's own description from /v1/pipeline
(layers, dtype, quantization, threads, memory per stage).
"""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request

PROMPTS = json.loads(Path(__file__).with_name("prompts.json").read_text())
SHORT = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]
PASSAGE = (
    "The city library was founded in 1887 by a group of merchants who wanted a public reading room near the "
    "harbor. Its first collection held about four hundred books, most of them donated, and it opened only on "
    "Saturday afternoons. In 1912 the library moved into a stone building on Market Street, paid for by a "
    "public subscription that raised eleven thousand dollars in three months. The new building had a reading "
    "hall, a children's room, and a basement archive for shipping records. During the 1930s the library ran "
    "evening classes in bookkeeping, navigation, and English for new arrivals, and attendance often exceeded "
    "the number of chairs. A fire in 1951 destroyed the east wing and roughly a third of the archive, including "
    "most of the harbor ledgers from before 1900. Volunteers copied surviving records by hand over the next "
    "four years. The library added a music collection in 1964 and its first computers in 1983, which were used "
    "mainly for the catalog. In 1999 a new glass wing replaced the rebuilt east wing and doubled the floor "
    "space. Today the library lends about three hundred thousand items a year, runs a maker space with two 3D "
    "printers, and keeps the shipping archive open to researchers two days a week by appointment. ")
LONG = [{"role": "user", "content": "Read the text and answer: in which year did the fire happen, and what was "
         "lost? Then summarize the library's history in three sentences.\n\n" + PASSAGE * 2}]


def qa_items(count, seed=1234):
    rng = random.Random(seed)
    items = []
    for i in range(count):
        a, b = rng.randint(12, 99), rng.randint(12, 99)
        op = ["+", "-", "*"][i % 3]
        answer = a + b if op == "+" else a - b if op == "-" else a * b
        items.append((f"What is {a} {op} {b}? Reply with only the number.", answer))
    return items


def score(text, answer):
    """Correct if the last integer in the reply is the answer ("68 + 26 = 94." counts)."""
    numbers = re.findall(r"-?\d+", text.replace(",", "").replace("\u2212", "-"))
    return bool(numbers) and int(numbers[-1]) == answer


class Client:
    def __init__(self, endpoint, key, timeout, template_kwargs):
        self.endpoint, self.key, self.timeout = endpoint.rstrip("/"), key, timeout
        self.template_kwargs = template_kwargs
        self.speculative = False

    def _request(self, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        return urllib.request.Request(f"{self.endpoint}{path}", data=data, headers={
            "Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})

    def get(self, path):
        with urllib.request.urlopen(self._request(path), timeout=self.timeout) as response:
            return json.load(response)

    def chat(self, messages, max_tokens, stream=False):
        # cache_prompt=false stops llama-server from reusing a previous request's prefix,
        # which would hide prefill time; the pipeline has no prompt cache and ignores it.
        body = {"model": "cpu-mesh", "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                "cache_prompt": False}
        if self.template_kwargs:
            body["chat_template_kwargs"] = self.template_kwargs
        if self.speculative:
            body["cpu_shard"] = {"speculative": True}
        if not stream:
            started = time.perf_counter()
            with urllib.request.urlopen(self._request("/v1/chat/completions", body), timeout=self.timeout) as r:
                result = json.load(r)
            result["client_s"] = time.perf_counter() - started
            result.setdefault("cpu_shard", from_timings(result))
            return result
        body.update(stream=True, stream_options={"include_usage": True})
        started, first, text, final, done = time.perf_counter(), None, "", {}, False
        with urllib.request.urlopen(self._request("/v1/chat/completions", body), timeout=self.timeout) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    done = True
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    raise RuntimeError(chunk["error"])
                for choice in chunk.get("choices", []):
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        first = first or time.perf_counter()
                        text += piece
                if chunk.get("usage"):
                    final = {"usage": chunk["usage"], "cpu_shard": chunk.get("cpu_shard") or from_timings(chunk)}
        if not done or not final:
            raise RuntimeError("stream ended without usage and [DONE]")
        ended = time.perf_counter()
        return {"text": text, "client_ttft_ms": ((first or ended) - started) * 1000, "client_s": ended - started,
                **final}


def median(values):
    return round(statistics.median(values), 3) if values else None


def from_timings(body):
    """Map llama-server's `timings` to the fields this benchmark reads."""
    t = body.get("timings") or {}
    if not t:
        return {}
    return {"ttft_ms": t.get("prompt_ms"), "decode_tok_s": t.get("predicted_per_second"),
            "prefill_tok_s": t.get("prompt_per_second"), "source": "llama-server timings"}


def decode_rate(stats):
    """Tokens/s after the first token. Speculative rounds emit several tokens per step."""
    return (stats.get("speculative") or {}).get("decode_tok_s") or stats.get("decode_tok_s")


def speed(client, messages, max_tokens, reps):
    rows = [client.chat(messages, max_tokens, stream=True) for _ in range(reps)]
    stats = [r["cpu_shard"] for r in rows]
    per_stage = {}
    for s in stats:
        for stage, entry in (s.get("decode_per_stage_ms") or {}).items():
            for key, value in entry.items():
                per_stage.setdefault(stage, {}).setdefault(key, []).append(value)
    return {"reps": reps, "prompt_tokens": rows[0]["usage"]["prompt_tokens"],
            "completion_tokens": [r["usage"]["completion_tokens"] for r in rows],
            "client_ttft_ms_median": median([r["client_ttft_ms"] for r in rows]),
            "server_ttft_ms_median": median([s["ttft_ms"] for s in stats]),
            "decode_tok_s_median": median([decode_rate(s) for s in stats if decode_rate(s)]),
            "speculative": [s["speculative"] for s in stats if s.get("speculative")] or None,
            "prefill_per_stage_ms": stats[0].get("prefill_per_stage_ms"),
            "decode_per_stage_ms_median": {st: {k: median(v) for k, v in e.items()} for st, e in per_stage.items()}}


def concurrency(client, level, max_tokens):
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(level) as pool:
        results = list(pool.map(lambda _: client.chat(SHORT, max_tokens), range(level)))
    wall = time.perf_counter() - started
    tokens = sum(r["usage"]["completion_tokens"] for r in results)
    return {"concurrency": level, "requests": level, "completion_tokens": tokens, "wall_s": round(wall, 2),
            "aggregate_tok_s": round(tokens / wall, 3),
            "per_request_tok_s_median": median([decode_rate(r["cpu_shard"]) or 0 for r in results])}


def describe(client):
    """The pipeline's /v1/pipeline, or llama-server's /props for the single-node reference."""
    try:
        return client.get("/v1/pipeline")
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
    props = client.get("/props")
    return {"server": "llama.cpp", "ready": True, "model_path": props.get("model_path"),
            "build_info": props.get("build_info"), "n_ctx": (props.get("default_generation_settings") or {}).get("n_ctx"),
            "total_slots": props.get("total_slots"), "stages": []}


def check_settings(pipeline, expect):
    """Return {stage: {key: actual}} for stages whose settings differ from 'k=v,...'.

    A Space can keep serving its previous configuration if a restart is lost, so a
    benchmark must confirm what every stage actually loaded.
    """
    wanted = dict(item.split("=", 1) for item in filter(None, expect.split(",")))
    wanted = {k: (None if v in ("", "none") else v) for k, v in wanted.items()}
    bad = {}
    for stage in pipeline.get("stages", []):
        actual = stage.get("settings") or {}
        diff = {k: actual.get(k) for k, v in wanted.items() if str(actual.get(k)) != str(v)}
        if diff:
            bad[stage.get("stage")] = diff
    return bad


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--key-env", default="CPU_MESH_API_KEY")
    parser.add_argument("--label", default="")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--concurrency", default="1,2,4")
    parser.add_argument("--qa", type=int, default=24)
    parser.add_argument("--greedy-tokens", type=int, default=32)
    parser.add_argument("--skip", default="", help="comma list of short,long,concurrent,qa,greedy")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--speculative", action="store_true",
                        help="ask for speculative decoding (cpu_shard.speculative=true); it is off by default")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--expect", default="",
                        help="stage settings every stage must report, e.g. dtype=f32,quant=int8w,wire=f32")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    skip = set(filter(None, args.skip.split(",")))
    client = Client(args.endpoint, os.environ[args.key_env], args.timeout,
                    {"enable_thinking": False} if args.no_thinking else {})
    client.speculative = args.speculative
    report = {"label": args.label, "endpoint": args.endpoint, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "max_tokens": args.max_tokens, "pipeline": describe(client)}
    mismatched = check_settings(report["pipeline"], args.expect)
    if mismatched:
        print("stage settings differ from --expect:", mismatched, file=sys.stderr)
        return 3
    path = Path(args.output)

    def save():
        path.write_text(json.dumps(report, indent=1))

    client.chat(SHORT, 4)  # warm-up
    if "short" not in skip:
        report["short"] = speed(client, SHORT, args.max_tokens, args.reps)
        print("short", json.dumps(report["short"])[:300], flush=True)
        save()
    if "long" not in skip:
        report["long"] = speed(client, LONG, args.max_tokens, args.reps)
        print("long", json.dumps(report["long"])[:300], flush=True)
        save()
    if "concurrent" not in skip:
        report["concurrent"] = [concurrency(client, int(n), args.max_tokens) for n in args.concurrency.split(",")]
        print("concurrent", json.dumps(report["concurrent"]), flush=True)
        save()
    if "qa" not in skip:
        rows = []
        for question, answer in qa_items(args.qa):
            text = client.chat([{"role": "user", "content": question}], 12)["choices"][0]["message"]["content"]
            rows.append({"q": question, "answer": answer, "text": text, "correct": score(text, answer)})
        report["qa"] = {"items": len(rows), "correct": sum(r["correct"] for r in rows), "rows": rows}
        print("qa", report["qa"]["correct"], "/", len(rows), flush=True)
        save()
    if "greedy" not in skip:
        report["greedy"] = {}
        for prompt in PROMPTS:
            result = client.chat(prompt["messages"], args.greedy_tokens)
            ids = result["cpu_shard"].get("completion_token_ids")
            if ids is None:  # llama-server: keep text; token IDs are not returned
                report["greedy"][prompt["id"] + ":text"] = result["choices"][0]["message"]["content"]
            else:
                report["greedy"][prompt["id"]] = ids
        save()
    report["pipeline_after"] = describe(client)
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    print("saved", path)


if __name__ == "__main__":
    sys.exit(main())
