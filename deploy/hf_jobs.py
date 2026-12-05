#!/usr/bin/env python3
"""Launch and manage a CPU Mesh cluster on Hugging Face Jobs."""

import argparse
import json
import math
import os
import re
import sys
import uuid


CPU_HOURLY_USD = {
    "cpu-basic": 0.01,
    "cpu-upgrade": 0.03,
    "cpu-xl": 1.00,
    "cpu-performance": 1.90,
}
CPU_MODEL_BUDGET_GB = {
    "cpu-basic": 12,
    "cpu-upgrade": 26,
    "cpu-xl": 108,
    "cpu-performance": 230,
}
EXPOSE_HOURLY_USD = 0.01
CLUSTER_LABEL = "cpu-mesh-cluster"
ROLE_LABEL = "cpu-mesh-role"
TERMINAL_STAGES = {"COMPLETED", "CANCELED", "ERROR", "DELETED"}


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def cluster_name(value):
    if not re.fullmatch(r"cpu-mesh-[a-f0-9]{16}", value):
        raise argparse.ArgumentTypeError("use the cluster ID printed by start")
    return value


def job_specs(args, group):
    workers = [f"worker-{index}" for index in range(1, args.workers + 1)]
    common = {
        "image": args.image,
        "timeout": args.timeout,
        "scheduling_timeout": args.scheduling_timeout,
        "network_group": group,
        "resource_group_id": args.resource_group_id,
        "namespace": args.namespace,
    }

    def job(alias, flavor, env, expose=None):
        role = "coordinator" if alias == "coordinator" else "worker"
        return {
            **common,
            "name": f"{group}-{alias}",
            "flavor": flavor,
            "command": ["python3", "/app/runtime/launch.py", role],
            "env": env,
            "expose": expose,
            "network_aliases": [alias],
            "labels": {CLUSTER_LABEL: group, ROLE_LABEL: alias},
        }

    worker_env = {"CPU_MESH_RPC_HOST": "0.0.0.0"}
    budgets = [CPU_MODEL_BUDGET_GB[args.coordinator_flavor]]
    budgets.extend([CPU_MODEL_BUDGET_GB[args.worker_flavor]] * args.workers)
    if len(set(budgets)) == 1:
        budgets = [1] * len(budgets)
    coordinator_env = {
        "CPU_MESH_MODEL": args.model,
        "CPU_MESH_MODEL_ALIAS": args.model_alias,
        "CPU_MESH_CONTEXT": str(args.context),
        "CPU_MESH_HOST": "0.0.0.0",
        "CPU_MESH_PORT": str(args.port),
        "CPU_MESH_TRUST_HF_INGRESS": "1",
        "CPU_MESH_RPC_ALIASES": ",".join(workers),
        "CPU_MESH_WORKER_TIMEOUT": str(args.scheduling_timeout),
        "CPU_MESH_TENSOR_SPLIT": args.tensor_split or ",".join(map(str, budgets)),
    }
    if args.model_file:
        coordinator_env["CPU_MESH_MODEL_FILE"] = args.model_file
    return [
        *(job(alias, args.worker_flavor, worker_env.copy()) for alias in workers),
        job("coordinator", args.coordinator_flavor, coordinator_env, [args.port]),
    ]


def job_stage(job):
    stage = job.status.stage
    return getattr(stage, "value", stage)


def list_cluster(api, namespace, group):
    return list(api.list_jobs(labels={CLUSTER_LABEL: group}, namespace=namespace))


def cancel_jobs(api, namespace, jobs):
    requested = []
    failures = []
    ordered = sorted(jobs, key=lambda job: (job.labels or {}).get(ROLE_LABEL) != "coordinator")
    for job in ordered:
        if job_stage(job) in TERMINAL_STAGES:
            continue
        try:
            api.cancel_job(job_id=job.id, namespace=namespace)
        except Exception as error:
            failures.append(f"{job.id}: {error}")
        else:
            requested.append(job.id)
            print(f"Cancel requested for {job.id}", file=sys.stderr)
    return requested, failures


def launch_cluster(api, args, group, specs):
    namespace = args.namespace or api.whoami()["name"]
    model_token = os.environ.get("CPU_MESH_HF_MODEL_TOKEN")
    if args.forward_model_token and not model_token:
        raise ValueError("--forward-model-token requires CPU_MESH_HF_MODEL_TOKEN")

    submitted = {}
    print(f"Starting cluster {group} in {namespace}", file=sys.stderr)
    try:
        for spec in specs:
            options = {**spec, "namespace": namespace}
            if spec["name"].endswith("-coordinator") and args.forward_model_token:
                options["secrets"] = {"HF_TOKEN": model_token}
            job = api.run_job(**options)
            submitted[job.id] = job
            print(f"{spec['name']}: {job.id}", file=sys.stderr)
    except (Exception, KeyboardInterrupt):
        # A network error can occur after the Hub has accepted the submission.
        try:
            submitted.update({job.id: job for job in list_cluster(api, namespace, group)})
        except Exception as error:
            print(f"Could not list Jobs for rollback: {error}", file=sys.stderr)
        _, failures = cancel_jobs(api, namespace, submitted.values())
        for failure in failures:
            print(failure, file=sys.stderr)
        print(
            f"Recover remaining Jobs with python deploy/hf_jobs.py stop {group} --namespace {namespace}",
            file=sys.stderr,
        )
        raise

    coordinator = next(reversed(submitted.values()))
    return {
        "cluster": group,
        "namespace": namespace,
        "api_base": f"https://{coordinator.id}--{args.port}.hf.jobs/v1",
        "model": args.model_alias,
        "jobs": list(submitted),
    }


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    start = commands.add_parser("start", help="print a launch plan or submit paid Jobs with --apply")
    start.add_argument("--image", required=True, help="published CPU Mesh OCI image")
    start.add_argument("--model", required=True, help="Hugging Face GGUF repo[:quant] or a path inside the image")
    start.add_argument("--model-file", help="optional exact Hub GGUF filename")
    start.add_argument("--model-alias", default="cpu-mesh", help="model ID advertised by the API")
    start.add_argument(
        "--workers",
        type=positive_int,
        default=3,
        help="remote workers, in addition to the coordinator",
    )
    start.add_argument("--coordinator-flavor", choices=CPU_HOURLY_USD, default="cpu-basic")
    start.add_argument("--worker-flavor", choices=CPU_HOURLY_USD, default="cpu-basic")
    start.add_argument("--timeout", type=positive_int, default=1800, help="maximum runtime per Job, in seconds")
    start.add_argument(
        "--scheduling-timeout",
        type=positive_int,
        default=600,
        help="maximum time Jobs wait for hardware, in seconds",
    )
    start.add_argument("--port", type=positive_int, default=8080, help="coordinator HTTP port in the container")
    start.add_argument("--context", type=positive_int, default=4096, help="context size in tokens")
    start.add_argument("--tensor-split", help="comma-separated ratios, coordinator first and then worker order")
    start.add_argument("--resource-group-id", help="optional Hugging Face organization resource group")
    start.add_argument("--namespace", help="use a specific Hugging Face account or organization")
    start.add_argument(
        "--forward-model-token",
        action="store_true",
        help="send CPU_MESH_HF_MODEL_TOKEN as the coordinator's HF_TOKEN secret",
    )
    start.add_argument("--apply", action="store_true", help="submit the paid Jobs instead of printing the plan")
    for action, description in [("status", "list cluster Jobs"), ("stop", "cancel active cluster Jobs")]:
        command = commands.add_parser(action, help=description)
        command.add_argument("cluster", type=cluster_name)
        command.add_argument("--namespace", help="the namespace returned by start")
    return parser


def check_start_args(parser, args):
    if not 5 <= args.scheduling_timeout <= 86400:
        parser.error("--scheduling-timeout must be between 5 and 86400 seconds")
    if args.port > 65535 or args.port == 50052:
        parser.error("--port must be a valid TCP port other than the private RPC port 50052")
    if args.resource_group_id and not args.namespace:
        parser.error("--resource-group-id requires an organization --namespace")
    if args.tensor_split:
        try:
            ratios = [float(value) for value in args.tensor_split.split(",")]
        except ValueError:
            parser.error("--tensor-split must contain numeric ratios")
        if len(ratios) != args.workers + 1 or any(not math.isfinite(ratio) or ratio <= 0 for ratio in ratios):
            parser.error("--tensor-split must contain one positive, finite ratio per node")


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.action == "start":
        check_start_args(parser, args)
        group = f"cpu-mesh-{uuid.uuid4().hex[:16]}"
        specs = job_specs(args, group)
        if not args.apply:
            rate = (
                CPU_HOURLY_USD[args.coordinator_flavor]
                + args.workers * CPU_HOURLY_USD[args.worker_flavor]
                + EXPOSE_HOURLY_USD
            )
            print(json.dumps({
                "dry_run": True,
                "cluster": group,
                "estimated_usd_per_hour": round(rate, 4),
                "estimated_usd_for_requested_runtime": round(rate * args.timeout / 3600, 4),
                "coordinator_model_token_secret": args.forward_model_token,
                "jobs": specs,
            }, indent=2))
            return 0

    try:
        from huggingface_hub import HfApi
    except ImportError:
        parser.exit(1, "Install the deployment dependency with python -m pip install -r deploy/requirements.txt\n")

    try:
        api = HfApi()
        if args.action == "start":
            result = launch_cluster(api, args, group, specs)
        else:
            jobs = list_cluster(api, args.namespace, args.cluster)
            if not jobs:
                raise ValueError(f"No Jobs found for {args.cluster}. Verify the cluster ID and namespace.")
            result = {
                "cluster": args.cluster,
                "jobs": [
                    {
                        "id": job.id,
                        "role": (job.labels or {}).get(ROLE_LABEL),
                        "stage": job_stage(job),
                        "message": job.status.message,
                        "expose_urls": job.status.expose_urls,
                    }
                    for job in jobs
                ],
            }
            if args.action == "stop":
                requested, failures = cancel_jobs(api, args.namespace, jobs)
                if failures:
                    raise ValueError("\n".join(failures))
                result["cancel_requested"] = requested
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        message = str(error)
        model_token = os.environ.get("CPU_MESH_HF_MODEL_TOKEN")
        if model_token:
            message = message.replace(model_token, "[redacted]")
        parser.exit(1, f"{message}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
