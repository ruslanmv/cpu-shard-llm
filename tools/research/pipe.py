#!/usr/bin/env python3
"""Operate the live Spaces pipeline for research runs: status, wait, settle, and a benchmark matrix.

Secrets come from the environment only: CPU_MESH_API_KEY (the coordinator's API key)
and HF_TOKEN (Hub API; a placeholder works behind a credential-injecting proxy).

    python3 tools/research/pipe.py status --owner ACCOUNT
    python3 tools/research/pipe.py wait --owner ACCOUNT --stages 4
    python3 tools/research/pipe.py settle --owner ACCOUNT --expect dtype=f32,quant=int8w,wire=f32
    python3 tools/research/pipe.py matrix --owner ACCOUNT tools/research/matrix/qwen3-4b.txt --apply

A matrix file has one configuration per line: `name|deploy.py configure args|bench.py args`.
`matrix` skips names whose result file exists, so an interrupted run resumes where it stopped.
For each line it configures the Spaces, waits for /health, restarts any Space that still
reports other settings (a lost restart leaves a Space on its previous configuration), then
runs pipeline.bench with --expect so a mixed cluster is never measured. Without --apply it
prints the plan. Pause the Spaces afterwards: spaces/pipeline/deploy.py pause --owner ACCOUNT --apply
"""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline.bench import check_settings  # noqa: E402


def space_host(owner, prefix, index):
    return f"{owner}-{prefix}-{index}".lower().replace("_", "-").replace(".", "-") + ".hf.space"


def pipeline(owner, prefix, timeout=60):
    key = os.environ.get("CPU_MESH_API_KEY", "")
    request = urllib.request.Request(f"https://{space_host(owner, prefix, 0)}/v1/pipeline",
                                     headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except (OSError, ValueError) as error:
        return {"ready": False, "error": str(error)[:200], "stages": []}


def runtime_stage(owner, prefix, index):
    try:
        with urllib.request.urlopen(f"https://huggingface.co/api/spaces/{owner}/{prefix}-{index}/runtime",
                                    timeout=30) as response:
            return json.load(response).get("stage")
    except (OSError, ValueError):
        return "UNKNOWN"


def status(owner, prefix):
    state = pipeline(owner, prefix)
    lines = [f"ready {state.get('ready')} {state.get('error', '')}".rstrip()]
    for s in state.get("stages", []):
        memory = {k: round(v / 2**30, 2) if v else v for k, v in (s.get("memory") or {}).items()}
        lines.append(f"{s['stage']} {s['revision'][:12]} {s['revision'][41:]} {s['layers']} {s['settings']} {memory}")
    return state, "\n".join(lines)


def wait(owner, prefix, stages, seconds):
    deadline = time.time() + seconds
    while time.time() < deadline:
        phases = [runtime_stage(owner, prefix, i) for i in range(stages)]
        if pipeline(owner, prefix, timeout=20).get("ready"):
            return True
        if any("ERROR" in (p or "") for p in phases):
            print("Space error:", phases, file=sys.stderr)
            return False
        print(f"waiting: {phases}", flush=True)
        time.sleep(15)
    return False


def settle(owner, prefix, expect, attempts=4):
    from huggingface_hub import HfApi
    for attempt in range(attempts):
        if not wait(owner, prefix, 4, 1500):
            return False
        bad = check_settings(pipeline(owner, prefix), expect)
        print(f"settle attempt {attempt}: mismatched {bad or 'none'}", flush=True)
        if not bad:
            return True
        for stage in bad:
            HfApi().restart_space(f"{owner}/{prefix}-{stage}")
        time.sleep(90)
    return False


def expectation(deploy_args):
    def arg(name, default):
        match = re.search(rf"--{name} (\S+)", deploy_args)
        return match.group(1) if match else default
    return f"dtype={arg('dtype', 'f32')},quant={arg('quant', 'none')},wire={arg('wire', 'f32')}"


def matrix(args):
    model, revision = args.model, args.revision
    for raw in Path(args.file).read_text().splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        name, deploy_args, bench_args = (raw.split("|") + ["", ""])[:3]
        output = ROOT / args.results / f"bench-spaces-{args.tag}-{name}.json"
        if output.exists():
            print("skip", name)
            continue
        expect = expectation(deploy_args)
        configure = [sys.executable, str(ROOT / "spaces/pipeline/deploy.py"), "configure", "--owner", args.owner,
                     "--prefix", args.prefix, "--model", model, "--revision", revision, *shlex.split(deploy_args)]
        bench = [sys.executable, "-m", "pipeline.bench", "--endpoint", f"https://{space_host(args.owner, args.prefix, 0)}",
                 "--label", f"{name}: {deploy_args}", *shlex.split(bench_args), "--expect", expect,
                 "--output", str(output)]
        print(f"=== {name} {time.strftime('%H:%M', time.gmtime())}", flush=True)
        if not args.apply:
            print("  ", shlex.join(configure), "--apply\n  ", shlex.join(bench))
            continue
        subprocess.run([*configure, "--apply"], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        time.sleep(45)
        if not settle(args.owner, args.prefix, expect):
            print("settle failed", name, flush=True)
            continue
        print(status(args.owner, args.prefix)[1], flush=True)
        subprocess.run(bench, cwd=ROOT, timeout=args.bench_timeout)
    print("=== matrix done", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("status", "wait", "settle", "matrix"):
        p = sub.add_parser(name)
        p.add_argument("--owner", required=True)
        p.add_argument("--prefix", default="cpu-shard-pipe")
        if name == "wait":
            p.add_argument("--stages", type=int, default=4)
            p.add_argument("--seconds", type=int, default=1500)
        if name == "settle":
            p.add_argument("--expect", required=True)
        if name == "matrix":
            p.add_argument("file")
            p.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
            p.add_argument("--revision", default="cdbee75f17c01a7cc42f958dc650907174af0554")
            p.add_argument("--tag", default="qwen3-4b", help="result file name: bench-spaces-TAG-NAME.json")
            p.add_argument("--results", default="results/pipeline")
            p.add_argument("--bench-timeout", type=int, default=7200)
            p.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    if args.action == "status":
        state, text = status(args.owner, args.prefix)
        print(text)
        return 0 if state.get("ready") else 1
    if args.action == "wait":
        return 0 if wait(args.owner, args.prefix, args.stages, args.seconds) else 1
    if args.action == "settle":
        return 0 if settle(args.owner, args.prefix, args.expect) else 1
    matrix(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
