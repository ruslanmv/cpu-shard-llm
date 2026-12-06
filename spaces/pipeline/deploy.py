#!/usr/bin/env python3
"""Create, configure, and pause the CPU Basic Spaces of one pipeline.

    STAGE_KEY=... CPU_MESH_API_KEY=... STAGE_NEXT_HF_TOKEN=hf_... python3 spaces/pipeline/deploy.py up --owner ACCOUNT
    python3 spaces/pipeline/deploy.py configure --owner ACCOUNT --model Qwen/Qwen3-4B-Instruct-2507 \
        --revision SHA --ranges 0-10,10-19,19-28,28-36 --dtype bf16
    python3 spaces/pipeline/deploy.py pause --owner ACCOUNT

Every action prints its plan; add --apply to change anything. `up` uploads the
image files and secrets. `configure` sets the model, layer layout, and CPU
settings; Spaces restart when their variables change. Spaces beyond the
layout's stage count are paused.
"""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
FILES = {"README.md": "spaces/pipeline/README.md", "Dockerfile": "spaces/pipeline/Dockerfile",
         "pipeline/requirements.txt": "pipeline/requirements.txt",
         **{f"transport/{n}": f"transport/{n}" for n in ("__init__.py", "wire.py", "client.py", "server.py", "probe.py")},
         **{f"pipeline/{n}": f"pipeline/{n}" for n in ("__init__.py", "model.py", "quant.py", "runtime.py",
                                                       "runtime_stage.py", "serve.py", "split.py")}}


def host(repo_id):
    return repo_id.replace("/", "-").replace("_", "-").replace(".", "-").lower() + ".hf.space"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("up", "configure", "llamacpp", "pause", "restart"))
    parser.add_argument("--owner", required=True)
    parser.add_argument("--prefix", default="cpu-shard-pipe")
    parser.add_argument("--spaces", type=int, default=4)
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--ranges", help="layer layout, e.g. 0-10,10-19,19-28,28-36")
    parser.add_argument("--dtype", default="f32")
    parser.add_argument("--quant", default="")
    parser.add_argument("--wire", default="f32")
    parser.add_argument("--threads", default="2")
    parser.add_argument("--draft-model", default="", help="speculative draft on stage 0, e.g. Qwen/Qwen3-0.6B")
    parser.add_argument("--draft-revision", default="")
    parser.add_argument("--draft-dtype", default="bf16")
    parser.add_argument("--draft-quant", default="")
    parser.add_argument("--spec-k", default="4")
    parser.add_argument("--spec-default", default="off", choices=("off", "on"),
                        help="use the draft unless a request opts out; off: only for cpu_shard.speculative=true")
    parser.add_argument("--gguf-repo", default="")
    parser.add_argument("--gguf-file", default="")
    parser.add_argument("--gguf-revision", default="")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    repos = [f"{args.owner}/{args.prefix}-{i}" for i in range(args.spaces)]
    plan = []
    if args.action == "configure":
        if not (args.model and args.revision and args.ranges):
            parser.error("configure needs --model, --revision, and --ranges")
        count = len(args.ranges.split(","))
        for index, repo in enumerate(repos[:count]):
            variables = {"STAGE_ROLE": "coordinator" if index == 0 else "stage", "STAGE_INDEX": str(index),
                         "STAGE_SOURCE_REPO": args.model, "STAGE_SOURCE_REVISION": args.revision,
                         "STAGE_RANGES": args.ranges, "STAGE_DTYPE": args.dtype, "STAGE_QUANT": args.quant,
                         "STAGE_WIRE_DTYPE": args.wire, "STAGE_THREADS": args.threads,
                         "STAGE_NEXT_URL": f"https://{host(repos[index + 1])}" if index + 1 < count else "",
                         "STAGE_NEXT_TIMEOUT": "300", "CPU_MESH_MODEL_ALIAS": "cpu-mesh"}
            if index == 0:
                variables.update({"STAGE_DRAFT_REPO": args.draft_model, "STAGE_DRAFT_REVISION": args.draft_revision,
                                  "STAGE_DRAFT_DTYPE": args.draft_dtype, "STAGE_DRAFT_QUANT": args.draft_quant,
                                  "STAGE_SPEC_K": args.spec_k, "STAGE_SPEC_DEFAULT": args.spec_default})
            plan.append(("variables", repo, variables))
        plan += [("pause", repo, None) for repo in repos[count:]]
    elif args.action == "llamacpp":
        # Single-node GGUF reference on the first Space; the others are paused.
        plan = [("variables", repos[0], {"STAGE_ROLE": "llamacpp", "LLAMACPP_REPO": args.gguf_repo,
                                         "LLAMACPP_FILE": args.gguf_file, "LLAMACPP_REVISION": args.gguf_revision,
                                         "STAGE_THREADS": args.threads, "CPU_MESH_MODEL_ALIAS": "cpu-mesh"})]
        plan += [("pause", repo, None) for repo in repos[1:]]
    else:
        plan = [(args.action, repo, None) for repo in repos]
    for action, repo, detail in plan:
        print(action, repo, f"https://{host(repo)}", detail or "")
    if not args.apply:
        print("dry run; add --apply")
        return 0
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi()
    for action, repo, detail in plan:
        if action == "up":
            key, api_key = os.environ.get("STAGE_KEY", ""), os.environ.get("CPU_MESH_API_KEY", "")
            if len(key) < 32 or len(api_key) < 16:
                parser.error("set STAGE_KEY (32+ chars) and CPU_MESH_API_KEY (16+ chars)")
            api.create_repo(repo, repo_type="space", space_sdk="docker", space_hardware="cpu-basic", exist_ok=True)
            api.add_space_secret(repo, "STAGE_KEY", key)
            if os.environ.get("STAGE_NEXT_HF_TOKEN"):
                # Space-to-Space calls go through the Hugging Face ingress, which rate-limits
                # anonymous requests from Space egress (HTTP 429). A read token avoids that.
                api.add_space_secret(repo, "STAGE_NEXT_HF_TOKEN", os.environ["STAGE_NEXT_HF_TOKEN"])
            if repo == repos[0]:
                api.add_space_secret(repo, "CPU_MESH_API_KEY", api_key)
            api.create_commit(repo, [CommitOperationAdd(t, str(ROOT / s)) for t, s in FILES.items()],
                              repo_type="space", commit_message="Deploy cpu-shard-llm pipeline stage")
        elif action == "variables":
            current = {v.key if hasattr(v, "key") else k: v for k, v in api.get_space_variables(repo).items()}
            for name, value in detail.items():
                if value == "":
                    if name in current:
                        api.delete_space_variable(repo, name)
                elif getattr(current.get(name), "value", None) != value:
                    api.add_space_variable(repo, name, value)
            api.restart_space(repo)
        elif action == "pause":
            api.pause_space(repo)
        elif action == "restart":
            api.restart_space(repo)
        print(f"done: {action} {repo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
