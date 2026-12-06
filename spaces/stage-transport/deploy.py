#!/usr/bin/env python3
"""Create or update the two stage-transport Spaces, or pause them.

    STAGE_KEY=... python3 spaces/stage-transport/deploy.py up --owner ACCOUNT
    python3 spaces/stage-transport/deploy.py pause --owner ACCOUNT

`up` prints the plan unless --apply is given. Requires huggingface_hub and a
token that can write Spaces (hf auth login, or HF_TOKEN).
"""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
FILES = {
    "README.md": "spaces/stage-transport/README.md",
    "Dockerfile": "spaces/stage-transport/Dockerfile",
    **{f"transport/{name}": f"transport/{name}"
       for name in ("__init__.py", "wire.py", "client.py", "server.py", "probe.py", "ws.py", "ws_probe.py")},
}
TEST_SETTINGS = {"STAGE_TEST_HOOKS": "1", "STAGE_READ_TIMEOUT": "10", "STAGE_NEXT_TIMEOUT": "10"}


def space_host(repo_id):
    return repo_id.replace("/", "-").replace("_", "-").replace(".", "-").lower() + ".hf.space"


def plan(owner, prefix):
    first, second = f"{owner}/{prefix}-a", f"{owner}/{prefix}-b"
    return [
        {"repo_id": second, "variables": {"STAGE_NAME": second, **TEST_SETTINGS}},
        {"repo_id": first, "variables": {"STAGE_NAME": first, **TEST_SETTINGS,
                                         "STAGE_NEXT_URL": f"https://{space_host(second)}"}},
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("up", "pause", "restart"))
    parser.add_argument("--owner", required=True)
    parser.add_argument("--prefix", default="cpu-shard-stage")
    parser.add_argument("--private", action="store_true",
                        help="private Spaces; then also set STAGE_NEXT_HF_TOKEN as a secret on stage A")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    stages = plan(args.owner, args.prefix)
    if not args.apply:
        for stage in stages:
            print(stage["repo_id"], f"https://{space_host(stage['repo_id'])}", stage["variables"])
        print("dry run; add --apply")
        return 0
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi()
    for stage in stages:
        repo_id = stage["repo_id"]
        if args.action == "pause":
            api.pause_space(repo_id)
        elif args.action == "restart":
            api.restart_space(repo_id)
        else:
            key = os.environ.get("STAGE_KEY", "")
            if len(key) < 32:
                parser.error("set STAGE_KEY to at least 32 characters")
            api.create_repo(repo_id, repo_type="space", space_sdk="docker", private=args.private,
                            space_hardware="cpu-basic", exist_ok=True)
            api.add_space_secret(repo_id, "STAGE_KEY", key)
            for name, value in stage["variables"].items():
                api.add_space_variable(repo_id, name, value)
            operations = [CommitOperationAdd(path_in_repo=target, path_or_fileobj=str(ROOT / source))
                          for target, source in FILES.items()]
            api.create_commit(repo_id, operations, repo_type="space",
                              commit_message="Deploy cpu-shard-llm stage transport")
        print(f"{args.action}: {repo_id} https://{space_host(repo_id)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
