#!/usr/bin/env python3
"""Create the ZeroGPU reference Space, run its benchmark, and save the report.

    python3 spaces/zerogpu-reference/deploy.py up --owner ACCOUNT --apply
    python3 spaces/zerogpu-reference/deploy.py model --owner ACCOUNT --model Qwen/Qwen3-14B --revision SHA --no-thinking --apply
    python3 spaces/zerogpu-reference/deploy.py measure --owner ACCOUNT --output results/pipeline/reference-zerogpu.json
    python3 spaces/zerogpu-reference/deploy.py pause --owner ACCOUNT --apply

ZeroGPU needs a PRO or organization account; GPU time comes from the caller's
daily ZeroGPU quota. `up` and `pause` are dry runs without --apply.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
FILES = {"README.md": "spaces/zerogpu-reference/README.md", "app.py": "spaces/zerogpu-reference/app.py",
         "requirements.txt": "spaces/zerogpu-reference/requirements.txt",
         **{f"pipeline/{n}": f"pipeline/{n}" for n in ("__init__.py", "bench.py", "reference.py", "prompts.json")}}


def call(host, api, data, token, timeout=900):
    """Call a Gradio endpoint over its HTTP API. The bearer token selects the caller's ZeroGPU quota."""
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})}
    base = f"https://{host}/gradio_api/call/{api}"
    request = urllib.request.Request(base, json.dumps({"data": data}).encode(), headers)
    event_id = json.load(urllib.request.urlopen(request, timeout=60))["event_id"]
    event = None
    with urllib.request.urlopen(urllib.request.Request(f"{base}/{event_id}", headers=headers), timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:") and event in ("complete", "error"):
                payload = json.loads(line[5:].strip() or "null")
                if event == "error":
                    raise RuntimeError(f"{api} failed: {payload}")
                return payload
    raise RuntimeError(f"{api} returned no result")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("up", "model", "measure", "chat", "pause"))
    parser.add_argument("--owner", required=True)
    parser.add_argument("--name", default="cpu-shard-gpu-ref")
    parser.add_argument("--hardware", default="zero-a10g")
    parser.add_argument("--chats", type=int, default=5, help="end-to-end requests for `chat`")
    parser.add_argument("--model", help="for `model`: Hub repo to load, e.g. Qwen/Qwen3-14B")
    parser.add_argument("--revision", help="for `model`: pinned revision")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--no-thinking", action="store_true", help="for `model`: chat template enable_thinking=False")
    parser.add_argument("--output")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    repo = f"{args.owner}/{args.name}"
    if args.action in ("measure", "chat"):
        host = repo.replace("/", "-").replace(".", "-").lower() + ".hf.space"
        token = os.environ.get("HF_TOKEN", "")
        if args.action == "measure":
            t0 = time.perf_counter()
            report = json.loads(call(host, "measure", [], token)[0])
            report["client_s"] = round(time.perf_counter() - t0, 2)
        else:
            rows = []
            for _ in range(args.chats):
                t0 = time.perf_counter()
                text = call(host, "chat", ["What planet do humans live on? Answer in one sentence."], token)[0]
                rows.append({"wall_s": round(time.perf_counter() - t0, 2), "text": text})
            report = {"space": repo, "note": "end to end: queue, ZeroGPU allocation, and 32-token generation",
                      "requests": rows, "median_wall_s": sorted(r["wall_s"] for r in rows)[len(rows) // 2]}
        text = json.dumps(report, indent=1)
        if args.output:
            Path(args.output).write_text(text)
        print(text[:1500])
        return 0
    print(args.action, repo, args.hardware if args.action == "up" else (args.model or ""), args.revision or "")
    if not args.apply:
        print("dry run; add --apply")
        return 0
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi()
    if args.action == "up":
        if not api.repo_exists(repo, repo_type="space"):
            # ZeroGPU allows a limited number of Spaces per account; creation fails beyond it.
            api.create_repo(repo, repo_type="space", space_sdk="gradio", space_hardware=args.hardware)
        api.create_commit(repo, [CommitOperationAdd(t, str(ROOT / s)) for t, s in FILES.items()],
                          repo_type="space", commit_message="Deploy cpu-shard-llm GPU reference")
    elif args.action == "model":
        if not (args.model and args.revision):
            parser.error("model needs --model and --revision")
        variables = {"REF_MODEL": args.model, "REF_REVISION": args.revision, "REF_DTYPE": args.dtype,
                     "REF_CHAT_TEMPLATE_KWARGS": json.dumps({"enable_thinking": False}) if args.no_thinking else "{}"}
        for name, value in variables.items():
            api.add_space_variable(repo, name, value)
        api.restart_space(repo)
    else:
        api.pause_space(repo)
    print("done:", args.action, repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
