"""Weight-only int8 and int4 linear layers for CPU stages.

Weights are stored in low precision and expanded inside PyTorch's CPU kernels,
which take bf16 activations; outputs return to the stage dtype (_weight_int8pack_mm and
_weight_int4pack_mm_for_cpu). This is the same idea as llama.cpp's Q8_0 and
Q4 formats. Dynamic int8 (which also quantizes activations) is kept only as a
measured negative result; it loses too much quality on Qwen3 (see results).
"""

import re
from pathlib import Path

import torch

SMALL_BATCH = 8  # bf16-stored layers: rows at or below this use the bf16 kernel
QUANT_BLOCK_ROWS = 8192  # rows quantized at a time
INT8_KERNEL_ROWS = 256  # int8 layers: the packed kernel beats dequantize + fp32 GEMM up to here
from torch import nn


class Int8WeightLinear(nn.Module):
    """Symmetric int8 weights, one scale per output row."""

    def __init__(self, linear):
        super().__init__()
        weight = linear.weight.detach()
        qweight = torch.empty(weight.shape, dtype=torch.int8)
        scale = torch.empty(weight.shape[0], dtype=torch.float32)
        for row in range(0, weight.shape[0], QUANT_BLOCK_ROWS):  # bounded fp32 temporaries for large heads
            block = weight[row:row + QUANT_BLOCK_ROWS].float()
            scale[row:row + len(block)] = (block.abs().amax(1) / 127).clamp(min=1e-10)
            qweight[row:row + len(block)] = torch.round(block / scale[row:row + len(block), None]).clamp(-127, 127)
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale)
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
        self.out_features = weight.shape[0]

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        if flat.shape[0] <= INT8_KERNEL_ROWS:
            # Decode and short prefill: the packed kernel is fast with bf16 inputs on AVX2/AVX-512 CPUs.
            y = torch._weight_int8pack_mm(flat.to(torch.bfloat16), self.qweight, self.scale.to(torch.bfloat16))
            y = y.to(x.dtype)
        else:
            # Long prefill: the packed kernel scales linearly with rows; expand once and use GEMM.
            y = torch.nn.functional.linear(flat, self.qweight.to(x.dtype) * self.scale.to(x.dtype)[:, None])
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y.reshape(*shape[:-1], self.out_features)


class Int4WeightLinear(nn.Module):
    """Asymmetric 4-bit weights with a scale and zero point per group of input columns."""

    def __init__(self, linear, group):
        super().__init__()
        weight = linear.weight.detach().float()
        rows, cols = weight.shape
        if cols % group:
            raise ValueError(f"input width {cols} is not a multiple of group {group}")
        grouped = weight.view(rows, cols // group, group)
        low, high = grouped.amin(-1), grouped.amax(-1)
        scale = ((high - low) / 15).clamp(min=1e-10)
        zero = low + scale * 8
        q = torch.round((grouped - low[..., None]) / scale[..., None]).clamp(0, 15).to(torch.int32).view(rows, cols)
        self.register_buffer("packed", torch._convert_weight_to_int4pack_for_cpu(q, 1))
        self.register_buffer("scale_zero", torch.stack([scale, zero], -1).transpose(0, 1).contiguous())
        self.group = group
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
        self.out_features = rows

    def forward(self, x):
        shape = x.shape
        y = torch._weight_int4pack_mm_for_cpu(x.reshape(-1, shape[-1]).to(torch.bfloat16), self.packed, self.group,
                                              self.scale_zero.to(torch.bfloat16)).to(x.dtype)
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y.reshape(*shape[:-1], self.out_features)


def q8_0_round_trip(t, block=32):
    """Quantize and dequantize the last dimension as llama.cpp Q8_0 does: blocks of 32, d = amax / 127
    stored in fp16, q = round(x / d). Used for both weights and (in ggml's Q8_0 dot product) activations."""
    shape = t.shape
    b = t.float().reshape(*shape[:-1], shape[-1] // block, block)
    d = b.abs().amax(-1, keepdim=True) / 127
    q = torch.round(b / torch.where(d == 0, torch.ones_like(d), d))
    return (q * d.half().float()).reshape(shape)


class Q80SimLinear(nn.Module):
    """Numeric stand-in for a llama.cpp Q8_0 matmul on CPU, to put Q8_0 through the quality gate.

    ggml quantizes the weight to Q8_0 and, for the CPU dot product, each activation row to Q8_0
    too, then accumulates in fp32. This keeps the dequantized weight in fp32 and rounds the input
    the same way. It is for quality only: it is slower than either real kernel.
    """

    def __init__(self, linear):
        super().__init__()
        weight = linear.weight.detach()
        out = torch.empty(weight.shape, dtype=torch.float32)
        for row in range(0, weight.shape[0], QUANT_BLOCK_ROWS):
            out[row:row + QUANT_BLOCK_ROWS] = q8_0_round_trip(weight[row:row + QUANT_BLOCK_ROWS])
        self.weight = nn.Parameter(out, requires_grad=False)
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().float(), requires_grad=False)

    def forward(self, x):
        return torch.nn.functional.linear(q8_0_round_trip(x), self.weight, self.bias).to(x.dtype)


MODE = re.compile(r"^(int8w|int4-g(\d+))(?:-head(8|16))?$")


def describe(mode):
    """Return (body quantizer, head quantizer) factories for a weight-only mode string.

    q8_0-sim         llama.cpp Q8_0 numerics (weights and activations), for quality checks only
    int8w            int8 weights everywhere
    int4-gN          int4 weights with group size N everywhere
    ...-head8        but the output head in int8
    ...-head16       but the output head unquantized (stage dtype)
    """
    if mode == "q8_0-sim":
        return Q80SimLinear, Q80SimLinear
    match = MODE.match(mode)
    if not match:
        return None
    body = Int8WeightLinear if match.group(1) == "int8w" else (lambda m, g=int(match.group(2)): Int4WeightLinear(m, g))
    head = {None: body, "8": Int8WeightLinear, "16": None}[match.group(3)]
    return body, head


def apply(stage, mode):
    body, head = describe(mode)
    for parent_name, parent in list(stage.named_modules()):
        for child_name, child in list(parent.named_children()):
            if not isinstance(child, nn.Linear) or child_name == "gate":
                continue  # an MoE router stays in the stage dtype: int8 scores could pick other experts
            full = f"{parent_name}.{child_name}" if parent_name else child_name
            factory = head if full == "lm_head" else body
            if factory is not None:
                setattr(parent, child_name, factory(child))
    if mode == "q8_0-sim":  # llama.cpp also stores the token embedding as Q8_0
        for module in stage.modules():
            if isinstance(module, nn.Embedding):
                module.weight.data = q8_0_round_trip(module.weight.data).to(module.weight.dtype)
    return stage


class Bf16StoredLinear(nn.Module):
    """bf16 weights; single rows use the bf16 kernel, larger batches run in fp32.

    CPUs without AVX-512 BF16 or AMX (such as the Spaces CPU Basic hosts) run
    large bf16 GEMMs several times slower than fp32 GEMMs, while bf16 GEMV for
    decode is still about twice as fast as fp32 because it is bandwidth-bound.
    """

    def __init__(self, linear):
        super().__init__()
        self.weight = nn.Parameter(linear.weight.detach().to(torch.bfloat16), requires_grad=False)
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().to(torch.bfloat16),
                                                                  requires_grad=False)

    def forward(self, x):
        rows = x.numel() // x.shape[-1]
        if rows <= SMALL_BATCH:
            return torch.nn.functional.linear(x, self.weight, self.bias)
        bias = None if self.bias is None else self.bias.float()
        return torch.nn.functional.linear(x.float(), self.weight.float(), bias).to(x.dtype)


def native_bf16():
    """True if this CPU has AVX-512 BF16 or AMX."""
    try:
        flags = Path("/proc/cpuinfo").read_text()
    except OSError:
        return False
    return " avx512_bf16" in flags or " amx_bf16" in flags


def upcast_prefill(stage):
    for parent_name, parent in list(stage.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                setattr(parent, child_name, Bf16StoredLinear(child))
    return stage
