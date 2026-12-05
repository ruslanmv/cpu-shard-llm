"""Load one stage directory produced by pipeline.split."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from pipeline.model import ModelConfig, Rotary, Stage

DTYPES = {"f32": torch.float32, "bf16": torch.bfloat16, "f16": torch.float16}


def load_stage(directory, dtype="f32", quant=None, verify=True):
    """Return (stage module, manifest). quant: None or "int8-dynamic"."""
    directory = Path(directory)
    manifest = json.loads((directory / "stage.json").read_text())
    weights = directory / manifest["weights"]
    if verify:
        digest = hashlib.sha256(weights.read_bytes()).hexdigest()
        if digest != manifest["sha256"]:
            raise ValueError(f"{weights} does not match its manifest digest")
    config = ModelConfig(manifest["config"])
    with torch.device("meta"):
        stage = Stage(config, manifest["start"], manifest["end"])
    state = {name: tensor.to(DTYPES[dtype]) for name, tensor in load_file(weights).items()}
    missing = set(stage.state_dict()) - set(state)
    if missing:
        raise ValueError(f"stage weights are missing {sorted(missing)[:5]}")
    stage.load_state_dict(state, assign=True, strict=True)
    stage.rotary = Rotary(config.head_dim, config.rope_theta)  # built on meta above
    stage.eval()
    if quant == "int8-dynamic":
        stage = torch.ao.quantization.quantize_dynamic(stage, {torch.nn.Linear}, dtype=torch.qint8)
    elif quant:
        raise ValueError(f"unknown quantization {quant!r}")
    return stage, manifest
