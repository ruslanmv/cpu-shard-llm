#!/usr/bin/env python3
"""Launch one CPU RPC node or coordinate one sharded GGUF model."""

import argparse
import ipaddress
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time


HOSTNAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?")
HF_REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?::[A-Za-z0-9_.-]+)?")


def integer(name, default, maximum=None):
    value = os.environ.get(name, str(default))
    if not value.isascii() or not value.isdecimal():
        raise ValueError(f"{name} must be a positive integer")
    number = int(value)
    if number < 1 or (maximum is not None and number > maximum):
        upper = f" and at most {maximum}" if maximum is not None else ""
        raise ValueError(f"{name} must be at least 1{upper}")
    return number


def enabled(name):
    value = os.environ.get(name, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


def csv(name):
    value = os.environ.get(name, "")
    parts = [part.strip() for part in value.split(",")] if value else []
    if "" in parts:
        raise ValueError(f"{name} contains an empty entry")
    return parts


def rpc_nodes(port):
    local = ("127.0.0.1", port)
    peers = csv("CPU_MESH_RPC_PEERS")
    aliases = csv("CPU_MESH_RPC_ALIASES")
    if peers and aliases:
        raise ValueError("Set only one of CPU_MESH_RPC_PEERS or CPU_MESH_RPC_ALIASES")
    if aliases:
        prefix = os.environ.get("HF_NETWORK_GROUP_PREFIX")
        if not prefix or not os.environ.get("HF_JOB_ID"):
            raise ValueError("CPU_MESH_RPC_ALIASES requires a Hugging Face Job network group")
        peers = [f"{prefix}{alias}:{port}" for alias in aliases]

    nodes = [local]
    for peer in peers:
        host, sep, raw_port = peer.partition(":")
        if not HOSTNAME.fullmatch(host) or not sep or not raw_port.isascii() or not raw_port.isdecimal():
            raise ValueError("RPC peers must use an IPv4 address or hostname followed by :port")
        peer_port = int(raw_port)
        if not 1 <= peer_port <= 65535:
            raise ValueError("RPC peer ports must be between 1 and 65535")
        host = "127.0.0.1" if host.lower() == "localhost" else host.lower()
        endpoint = (host, peer_port)
        if endpoint in nodes or host == "0.0.0.0":
            raise ValueError("RPC peer addresses must be distinct and connectable")
        nodes.append(endpoint)
    return nodes


def tensor_split(num_nodes):
    values = csv("CPU_MESH_TENSOR_SPLIT")
    if not values:
        return []
    try:
        weights = [float(value) for value in values]
    except ValueError as exc:
        raise ValueError("CPU_MESH_TENSOR_SPLIT must contain positive numerical weights") from exc
    if len(weights) != num_nodes or any(not math.isfinite(value) or value <= 0 for value in weights):
        raise ValueError("CPU_MESH_TENSOR_SPLIT needs one positive finite weight per node, coordinator first")
    return ["--tensor-split", ",".join(values)]


def model_args():
    model = os.environ.get("CPU_MESH_MODEL", "")
    filename = os.environ.get("CPU_MESH_MODEL_FILE", "")
    if not model:
        raise ValueError("CPU_MESH_MODEL must name a local GGUF or a Hugging Face repo[:quant]")
    local = Path(model).expanduser()
    if local.is_file():
        if local.suffix.lower() != ".gguf" or filename:
            raise ValueError("A local model must be a GGUF and cannot use CPU_MESH_MODEL_FILE")
        return ["--model", str(local)]
    if not HF_REPO.fullmatch(model):
        raise ValueError("CPU_MESH_MODEL must name an existing GGUF or a Hugging Face repo[:quant]")
    args = ["--hf-repo", model]
    if filename:
        args += ["--hf-file", filename]
    return args


def loopback(host):
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def api_key_for(host):
    key = os.environ.get("CPU_MESH_API_KEY", "")
    if key and (key.startswith("#") or any(char.isspace() for char in key)):
        raise ValueError("CPU_MESH_API_KEY cannot start with # or contain whitespace")
    trust_hf_ingress = enabled("CPU_MESH_TRUST_HF_INGRESS")
    if trust_hf_ingress and not (os.environ.get("HF_JOB_ID") and os.environ.get("HF_NETWORK_GROUP_PREFIX")):
        raise ValueError("CPU_MESH_TRUST_HF_INGRESS requires a Hugging Face Job network group")
    if not loopback(host) and not key and not trust_hf_ingress:
        raise ValueError("A non-loopback HTTP listener requires CPU_MESH_API_KEY or trusted HF ingress")
    return key


def start_worker(host, port, threads, cache):
    command = [
        "ggml-rpc-server", "--device", "CPU", "--host", host, "--port", str(port),
        "--threads", str(threads),
    ]
    if cache:
        command.append("--cache")
    env = os.environ.copy()
    env.pop("CPU_MESH_API_KEY", None)
    env.pop("HF_TOKEN", None)
    return subprocess.Popen(command, env=env)


def wait_for_nodes(nodes, timeout, local_worker, stop):
    deadline = time.monotonic() + timeout
    pending = list(nodes)
    while pending and not stop.is_set():
        if local_worker.poll() is not None:
            raise RuntimeError(f"Local RPC worker exited before startup (status {local_worker.returncode})")
        if time.monotonic() >= deadline:
            hosts = ", ".join(f"{host}:{port}" for host, port in pending)
            raise RuntimeError(f"RPC workers did not become reachable within {timeout}s: {hosts}")
        still_pending = []
        for endpoint in pending:
            try:
                with socket.create_connection(endpoint, timeout=0.5):
                    pass
            except OSError:
                still_pending.append(endpoint)
        pending = still_pending
        if pending:
            stop.wait(0.5)


def monitor(children, stop):
    while not stop.is_set():
        for name, child in children:
            status = child.poll()
            if status is not None:
                print(f"{name} exited with status {status}", file=sys.stderr)
                return 128 - status if status < 0 else status or 1
        stop.wait(0.25)
    return 0


def terminate(children):
    deadline = time.monotonic() + 8
    for _, child in reversed(children):
        if child.poll() is None:
            child.terminate()
        try:
            child.wait(timeout=max(deadline - time.monotonic(), 0))
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def run_coordinator(port, threads, cache, children, stop):
    nodes = rpc_nodes(port)
    timeout = integer("CPU_MESH_WORKER_TIMEOUT", 120)
    context = integer("CPU_MESH_CONTEXT", 4096)
    parallel = integer("CPU_MESH_PARALLEL", 1)
    api_host = os.environ.get("CPU_MESH_HOST", "127.0.0.1")
    api_port = integer("CPU_MESH_PORT", 8080, maximum=65535)
    if api_port == port:
        raise ValueError("CPU_MESH_PORT and CPU_MESH_RPC_PORT must be different")
    key = api_key_for(api_host)
    alias = os.environ.get("CPU_MESH_MODEL_ALIAS", "")
    if alias and ("," in alias or not alias.strip() or alias != alias.strip()):
        raise ValueError("CPU_MESH_MODEL_ALIAS must be a single model name")

    peer_list = ",".join(f"{host}:{peer_port}" for host, peer_port in nodes)
    command = [
        "llama-server", *model_args(), "--rpc", peer_list, "--n-gpu-layers", "all",
        "--split-mode", "layer", *tensor_split(len(nodes)), "--ctx-size", str(context),
        "--parallel", str(parallel), "--threads", str(threads), "--host", api_host,
        "--port", str(api_port), "--no-ui", "--no-mmproj",
    ]
    if alias:
        command += ["--alias", alias]

    local_worker = start_worker("127.0.0.1", port, threads, cache)
    children.append(("Local RPC worker", local_worker))
    print(f"Waiting for {len(nodes)} CPU RPC nodes: {peer_list}", flush=True)
    wait_for_nodes(nodes, timeout, local_worker, stop)
    if stop.is_set():
        return 0

    # Keep the key out of command-line arguments and give the file process-local permissions.
    with tempfile.TemporaryDirectory(prefix="cpu-mesh-") as directory:
        if key:
            key_file = Path(directory) / "api-key"
            with open(key_file, "w", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
                stream.write(f"{key}\n")
            command += ["--api-key-file", str(key_file)]
        env = os.environ.copy()
        env.pop("CPU_MESH_API_KEY", None)
        server = subprocess.Popen(command, env=env)
        children.append(("Inference server", server))
        return monitor(children, stop)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("coordinator", "worker"))
    args = parser.parse_args()
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda _signal, _frame: stop.set())
    children = []
    try:
        port = integer("CPU_MESH_RPC_PORT", 50052, maximum=65535)
        affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        threads = integer("CPU_MESH_THREADS", os.environ.get("CPU_CORES", affinity or 1))
        cache = enabled("CPU_MESH_RPC_CACHE")
        if args.role == "coordinator":
            return run_coordinator(port, threads, cache, children, stop)
        host = os.environ.get("CPU_MESH_RPC_HOST", "127.0.0.1")
        children.append(("RPC worker", start_worker(host, port, threads, cache)))
        return monitor(children, stop)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"cpu-mesh: {exc}", file=sys.stderr)
        return 1
    finally:
        terminate(children)


if __name__ == "__main__":
    sys.exit(main())
