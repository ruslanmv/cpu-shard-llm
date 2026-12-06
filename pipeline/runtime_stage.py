"""Load one stage directory produced by pipeline.split."""

import hashlib
import json
import os
from pathlib import Path

import torch

from pipeline.model import ModelConfig, Rotary, Stage

DTYPES = {"f32": torch.float32, "bf16": torch.bfloat16, "f16": torch.float16}


QUANTS = ("int8-tensor", "int8-channel", "int8-channel-head16")


def prefill_mode(stage, dtype, mode="auto"):
    """For bf16 stages, run multi-row matmuls in fp32 unless the CPU has native bf16.

    mode: "auto" (default), "f32" (always upcast), or "bf16" (never).
    """
    from pipeline import quant as weight_only
    if dtype != "bf16" or mode == "bf16" or (mode == "auto" and weight_only.native_bf16()):
        return stage
    return weight_only.upcast_prefill(stage)


def quantize(stage, quant):
    """Weight-only modes (int8w, int4-gN, see pipeline.quant), or dynamic int8,
    which quantizes activations on every call:

    int8-tensor: one scale per weight matrix (PyTorch's default).
    int8-channel: one scale per output row.
    int8-channel-head16: per row, but the output head stays in its load dtype.
    """
    if not quant:
        return stage
    from pipeline import quant as weight_only
    if weight_only.describe(quant):
        return weight_only.apply(stage, quant)
    if quant == "int8-dynamic":
        quant = "int8-channel"
    if quant not in QUANTS:
        raise ValueError(f"unknown quantization {quant!r}")
    from torch.ao.quantization import default_dynamic_qconfig, per_channel_dynamic_qconfig
    qconfig = default_dynamic_qconfig if quant == "int8-tensor" else per_channel_dynamic_qconfig
    if quant == "int8-channel-head16":
        spec = {name: qconfig for name, module in stage.named_modules()
                if isinstance(module, torch.nn.Linear) and name != "lm_head"}
    else:
        spec = {torch.nn.Linear: qconfig}
    return torch.ao.quantization.quantize_dynamic(stage, spec, dtype=torch.qint8)


def file_sha256(path, block=1 << 24):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def load_stage(directory, dtype="f32", quant=None, verify=True):
    """Return (stage module, manifest) for a directory written by pipeline.split."""
    from safetensors import safe_open
    directory = Path(directory)
    manifest = json.loads((directory / "stage.json").read_text())
    weights = directory / manifest["weights"]
    if verify and file_sha256(weights) != manifest["sha256"]:
        raise ValueError(f"{weights} does not match its manifest digest")
    config = ModelConfig(manifest["config"])
    with safe_open(weights, "pt") as handle:
        stored = set(handle.keys())

    def read(stored_names):
        with safe_open(weights, "pt") as handle:
            return {name: handle.get_tensor(name) for name in stored_names}
    return assemble(config, manifest["start"], manifest["end"], {n: n for n in stored}, read, dtype, quant), manifest


def groups(names):
    """Stage parameters grouped by top-level module (embed_tokens, layers.N, norm, lm_head), in order."""
    out = {}
    for local in names:
        parts = local.split(".")
        out.setdefault(".".join(parts[:2]) if parts[0] == "layers" else parts[0], []).append(local)
    return out


def assemble(config, start, end, names, read, dtype="f32", quant=None):
    """Build a stage one module at a time so peak memory stays near the final stage size.

    names maps each stage parameter to its stored tensor name; read(stored names) returns
    {stored name: tensor} and should release its files afterwards, so memory-mapped pages of
    tensors already used do not stay resident.
    With a weight-only quantization (int8w, int4-gN), each decoder layer is quantized as soon
    as it is read, so at most one layer is held in its source dtype. Other modes quantize the
    whole stage after loading, as before.
    """
    from pipeline import quant as weight_only
    from pipeline.model import tensor_names
    target = DTYPES[dtype]
    expected = tensor_names(config, start, end)
    missing = set(expected) - set(names)
    if missing:
        raise ValueError(f"stage weights are missing {sorted(missing)[:5]}")
    bounded = bool(quant) and weight_only.describe(quant) is not None
    with torch.device("meta"):
        stage = Stage(config, start, end)
    for group, members in groups(expected).items():
        module = stage.get_submodule(group)
        state, tensors = {}, read([names[local] for local in members])
        for local in members:
            # Copy into process memory: a memory-mapped weight can be evicted and re-read.
            # With weight-only quantization, keep the source dtype until each matrix is quantized.
            tensor = tensors[names[local]]
            want = tensor.dtype if bounded else target
            state[local[len(group) + 1:]] = tensor.clone() if tensor.dtype == want else tensor.to(want)
        module.load_state_dict(state, assign=True, strict=True)
        del state, tensors, tensor
        if bounded:
            body, head = weight_only.describe(quant)
            if group == "lm_head":
                stage.lm_head = head(stage.lm_head) if head else stage.lm_head.to(target)
            else:
                weight_only.apply(module, quant)
                module.to(target)  # norms, embeddings and the MoE router; packed integers are untouched
    stage.rotary = Rotary(config.head_dim, config.rope_theta)  # built on meta above
    stage.eval()
    stage.compute_dtype = target
    if bounded:
        return stage
    if quant:
        return quantize(stage, quant).to(target)
    return prefill_mode(stage, dtype, os.environ.get("STAGE_PREFILL", "auto"))


def load_from_dir(source, ranges, index, dtype="f32", quant=None):
    """Like load_from_hub, from an unsharded checkpoint directory on disk."""
    source = Path(source)
    return _load_slice(lambda name: source / name, str(source), "local", ranges, index, dtype, quant)


def load_from_hub(repo, revision, ranges, index, dtype="f32", quant=None, cache_dir=None):
    """Build one stage straight from a pinned Hub checkpoint.

    Downloads config.json, the shard index, and only the shard files that hold
    this stage's tensors (the Hub client verifies their SHA-256), then keeps
    just those tensors in memory. ``ranges`` is the full layout, e.g.
    "0-9,9-18,18-27,27-36"; it becomes part of the revision every stage checks,
    so stages built for different layouts refuse each other.
    """
    from huggingface_hub import hf_hub_download

    def fetch(name):
        return Path(hf_hub_download(repo, name, revision=revision, cache_dir=cache_dir))

    return _load_slice(fetch, repo, revision, ranges, index, dtype, quant)


def _load_slice(fetch, repo, revision, ranges, index, dtype, quant):
    from safetensors import safe_open
    from pipeline.model import tensor_names

    raw = json.loads(Path(fetch("config.json")).read_text())
    config = ModelConfig(raw)
    layout = [tuple(int(v) for v in part.split("-")) for part in ranges.split(",")]
    if layout[0][0] != 0 or layout[-1][1] != config.layers or any(a[1] != b[0] for a, b in zip(layout, layout[1:])):
        raise ValueError(f"ranges {ranges} do not cover 0-{config.layers}")
    start, end = layout[index]
    names = tensor_names(config, start, end)
    try:
        weight_map = json.loads(Path(fetch("model.safetensors.index.json")).read_text())["weight_map"]
    except Exception:  # noqa: BLE001 - single-file checkpoints have no index
        weight_map = {name: "model.safetensors" for name in names.values()}
    by_file = {}
    for local, name in names.items():
        by_file.setdefault(weight_map[name], []).append((local, name))
    def read(stored_names):
        out = {}
        for file in sorted({weight_map[name] for name in stored_names}):
            with safe_open(fetch(file), "pt") as handle:
                out.update((name, handle.get_tensor(name)) for name in stored_names if weight_map[name] == file)
        return out
    stage = assemble(config, start, end, names, read, dtype, quant)
    manifest = {"format": 1, "model": repo, "revision": f"{revision}:{ranges}", "stage": index,
                "stages": len(layout), "start": start, "end": end, "layers": config.layers,
                "files": sorted(by_file), "config": raw}
    return stage, manifest
