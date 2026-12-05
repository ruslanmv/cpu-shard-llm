#!/usr/bin/env python3
"""Split one safetensors checkpoint into contiguous layer stages.

Each stage directory holds only the tensors that stage uses, in the source
dtype, and a stage.json manifest with the source revision, layer range, and
file digest. Stages refuse to load a manifest that does not match.

    python3 -m pipeline.split SOURCE_DIR OUT_DIR --stages 4 --balance compute \
        --model Qwen/Qwen3-0.6B --revision c1899de2...
"""

import argparse
import hashlib
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from pipeline.model import ModelConfig, tensor_names


def source_index(source):
    source = Path(source)
    index = source / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        return {name: source / file for name, file in weight_map.items()}
    files = sorted(source.glob("*.safetensors"))
    mapping = {}
    for file in files:
        with safe_open(file, "pt") as handle:
            for name in handle.keys():
                mapping[name] = file
    return mapping


def tensor_bytes(source_map, name):
    with safe_open(source_map[name], "pt") as handle:
        sl = handle.get_slice(name)
        shape, dtype = sl.get_shape(), sl.get_dtype()
    size = {"BF16": 2, "F16": 2, "F32": 4}[dtype]
    count = 1
    for dim in shape:
        count *= dim
    return count * size


def layer_costs(config, source_map, balance):
    """Return (per-layer cost list, first-stage extra, last-stage extra)."""
    per_layer = []
    for layer in range(config.layers):
        names = tensor_names(config, layer, layer + 1) if 0 < layer < config.layers - 1 else None
        if names is None:  # strip the embedding/head from the end layers
            names = {k: v for k, v in tensor_names(config, layer, layer + 1).items() if k.startswith("layers.")}
        per_layer.append(sum(tensor_bytes(source_map, v) for v in names.values()))
    head_name = "model.embed_tokens.weight" if config.tied else "lm_head.weight"
    embed = tensor_bytes(source_map, "model.embed_tokens.weight")
    head = tensor_bytes(source_map, head_name)
    if balance == "layers":
        return [1] * config.layers, 0, 0
    if balance == "memory":
        return per_layer, embed, head
    if balance == "compute":
        # Decode reads every layer weight and the full head once per token;
        # the embedding is a single-row lookup.
        return per_layer, 0, head
    raise ValueError(balance)


def partition(costs, stages, first_extra=0, last_extra=0):
    """Contiguous ranges minimizing the largest stage cost (exhaustive DP)."""
    n = len(costs)
    prefix = [0]
    for cost in costs:
        prefix.append(prefix[-1] + cost)

    def cost(i, j):
        return prefix[j] - prefix[i] + (first_extra if i == 0 else 0) + (last_extra if j == n else 0)

    best = {(0, 0): (0, [])}
    for k in range(1, stages + 1):
        for j in range(k, n - (stages - k) + 1):
            options = []
            for i in range(k - 1, j):
                if (k - 1, i) in best:
                    worst, ranges = best[(k - 1, i)]
                    options.append((max(worst, cost(i, j)), ranges + [(i, j)]))
            best[(k, j)] = min(options)
    return best[(stages, n)][1]


def parse_ranges(text, layers):
    ranges = []
    for part in text.split(","):
        start, end = (int(x) for x in part.split("-"))
        ranges.append((start, end))
    if ranges[0][0] != 0 or ranges[-1][1] != layers or any(a[1] != b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError(f"ranges must cover 0-{layers} contiguously")
    return ranges


def split(source, out, stages, balance="compute", ranges=None, model="", revision=""):
    source, out = Path(source), Path(out)
    config = ModelConfig.load(source / "config.json")
    source_map = source_index(source)
    if ranges is None:
        costs, first, last = layer_costs(config, source_map, balance)
        ranges = partition(costs, stages, first, last)
    manifests = []
    for index, (start, end) in enumerate(ranges):
        names = tensor_names(config, start, end)
        tensors = {}
        by_file = {}
        for local, name in names.items():
            by_file.setdefault(source_map[name], []).append((local, name))
        for file, items in by_file.items():
            with safe_open(file, "pt") as handle:
                for local, name in items:
                    tensors[local] = handle.get_tensor(name).contiguous()
        directory = out / f"stage-{index}"
        directory.mkdir(parents=True, exist_ok=True)
        weights = directory / "model.safetensors"
        save_file(tensors, weights, metadata={"revision": revision, "range": f"{start}-{end}"})
        digest = hashlib.sha256(weights.read_bytes()).hexdigest()
        manifest = {
            "format": 1, "model": model, "revision": revision, "stage": index, "stages": len(ranges),
            "start": start, "end": end, "layers": config.layers, "balance": balance,
            "weights": weights.name, "sha256": digest, "bytes": weights.stat().st_size,
            "config": config.raw,
        }
        (directory / "stage.json").write_text(json.dumps(manifest, indent=1))
        manifests.append(manifest)
    tokenizer = out / "tokenizer"
    tokenizer.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
                 "merges.txt", "generation_config.json", "chat_template.jinja", "config.json"):
        if (source / name).exists():
            (tokenizer / name).write_bytes((source / name).read_bytes())
    return manifests


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source")
    parser.add_argument("out")
    parser.add_argument("--stages", type=int, default=4)
    parser.add_argument("--balance", choices=("layers", "memory", "compute"), default="compute")
    parser.add_argument("--ranges", help="explicit layer ranges, e.g. 0-7,7-14,14-21,21-28")
    parser.add_argument("--model", default="")
    parser.add_argument("--revision", default="")
    args = parser.parse_args(argv)
    config = ModelConfig.load(Path(args.source) / "config.json")
    ranges = parse_ranges(args.ranges, config.layers) if args.ranges else None
    for m in split(args.source, args.out, args.stages, args.balance, ranges, args.model, args.revision):
        print(f"stage {m['stage']}: layers {m['start']}-{m['end']}  {m['bytes'] / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
