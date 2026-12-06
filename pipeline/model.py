"""Decoder-only transformer stages for Llama, Qwen2, and Qwen3 checkpoints.

A stage owns a contiguous range of decoder layers. The first stage also owns
the token embedding and the last stage owns the final norm and output head.
Each stage keeps a KV cache per session. Math follows the Hugging Face
reference implementations so outputs can be compared with them directly.
"""

import json
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

SUPPORTED = {"llama", "qwen2", "qwen3", "mistral"}


class ModelConfig:
    def __init__(self, raw):
        self.raw = raw
        self.model_type = raw["model_type"]
        if self.model_type not in SUPPORTED:
            raise ValueError(f"unsupported model_type {self.model_type!r}")
        self.hidden = raw["hidden_size"]
        self.intermediate = raw["intermediate_size"]
        self.layers = raw["num_hidden_layers"]
        self.heads = raw["num_attention_heads"]
        self.kv_heads = raw.get("num_key_value_heads") or self.heads
        self.head_dim = raw.get("head_dim") or self.hidden // self.heads
        self.eps = raw["rms_norm_eps"]
        rope = raw.get("rope_parameters") or {}
        self.rope_theta = raw.get("rope_theta") or rope.get("rope_theta", 10000.0)
        scaling = raw.get("rope_scaling") or (rope if rope.get("rope_type", "default") != "default" else None)
        if scaling and scaling.get("rope_type", scaling.get("type")) not in (None, "default"):
            raise ValueError(f"unsupported rope scaling {scaling}")
        self.vocab = raw["vocab_size"]
        self.tied = bool(raw.get("tie_word_embeddings", False))
        self.qkv_bias = bool(raw.get("attention_bias", self.model_type == "qwen2"))
        self.qk_norm = self.model_type == "qwen3"
        if raw.get("use_sliding_window"):
            raise ValueError("sliding-window attention is not supported")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))


class RMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class Rotary:
    def __init__(self, head_dim, theta):
        self.inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim))

    def __call__(self, positions, dtype):
        freqs = positions.float()[:, None] * self.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


class KVCache:
    """Per-session, per-layer keys and values with amortized growth."""

    def __init__(self, layers):
        self.k = [None] * layers
        self.v = [None] * layers
        self.length = 0

    def append(self, index, k, v):
        steps = k.shape[2]
        start = self.length
        if self.k[index] is None or self.k[index].shape[2] < start + steps:
            capacity = max(64, 2 * (start + steps))
            shape = (k.shape[0], k.shape[1], capacity, k.shape[3])
            new_k, new_v = k.new_empty(shape), v.new_empty(shape)
            if self.k[index] is not None:
                new_k[:, :, :start] = self.k[index][:, :, :start]
                new_v[:, :, :start] = self.v[index][:, :, :start]
            self.k[index], self.v[index] = new_k, new_v
        self.k[index][:, :, start:start + steps] = k
        self.v[index][:, :, start:start + steps] = v
        return self.k[index][:, :, :start + steps], self.v[index][:, :, :start + steps]

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self.k + self.v if t is not None)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.hidden, c.heads * c.head_dim, bias=c.qkv_bias)
        self.k_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=c.qkv_bias)
        self.v_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=c.qkv_bias)
        self.o_proj = nn.Linear(c.heads * c.head_dim, c.hidden, bias=False)
        if c.qk_norm:
            self.q_norm = RMSNorm(c.head_dim, c.eps)
            self.k_norm = RMSNorm(c.head_dim, c.eps)

    def forward(self, x, cos, sin, cache, index):
        c = self.c
        batch, steps, _ = x.shape
        q = self.q_proj(x).view(batch, steps, c.heads, c.head_dim)
        k = self.k_proj(x).view(batch, steps, c.kv_heads, c.head_dim)
        v = self.v_proj(x).view(batch, steps, c.kv_heads, c.head_dim)
        if c.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        past = cache.length
        k, v = cache.append(index, k, v)
        if steps == 1:
            mask = None
        else:
            total = past + steps
            rows = torch.arange(past, total)[:, None]
            mask = torch.arange(total)[None, :] <= rows
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1 / math.sqrt(c.head_dim),
                                             enable_gqa=c.kv_heads != c.heads)
        return self.o_proj(out.transpose(1, 2).reshape(batch, steps, c.heads * c.head_dim))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden, c.intermediate, bias=False)
        self.up_proj = nn.Linear(c.hidden, c.intermediate, bias=False)
        self.down_proj = nn.Linear(c.intermediate, c.hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.input_layernorm = RMSNorm(c.hidden, c.eps)
        self.self_attn = Attention(c)
        self.post_attention_layernorm = RMSNorm(c.hidden, c.eps)
        self.mlp = MLP(c)

    def forward(self, x, cos, sin, cache, index):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache, index)
        return x + self.mlp(self.post_attention_layernorm(x))


class Stage(nn.Module):
    """Layers [start, end) of a checkpoint, plus embedding and/or head at the ends."""

    def __init__(self, c, start, end):
        super().__init__()
        self.c, self.start, self.end = c, start, end
        self.first, self.last = start == 0, end == c.layers
        if self.first:
            self.embed_tokens = nn.Embedding(c.vocab, c.hidden)
        self.layers = nn.ModuleList(DecoderLayer(c) for _ in range(start, end))
        if self.last:
            self.norm = RMSNorm(c.hidden, c.eps)
            self.lm_head = nn.Linear(c.hidden, c.vocab, bias=False)
        self.rotary = Rotary(c.head_dim, c.rope_theta)

    def new_cache(self):
        return KVCache(len(self.layers))

    @torch.inference_mode()
    def forward(self, x, cache, logits_for="last"):
        """x: token IDs [B, T] on the first stage, else hidden states [B, T, H].

        Returns hidden states for the next stage, or logits on the last stage
        (for the final position only unless logits_for="all").
        """
        if self.first:
            x = self.embed_tokens(x)
        steps = x.shape[1]
        positions = torch.arange(cache.length, cache.length + steps)
        cos, sin = self.rotary(positions, x.dtype)
        for index, layer in enumerate(self.layers):
            x = layer(x, cos, sin, cache, index)
        cache.length += steps
        if not self.last:
            return x
        if logits_for == "last":
            x = x[:, -1:]
        return self.lm_head(self.norm(x)).float()


def tensor_names(c, start, end):
    """Checkpoint tensor names a stage needs, mapped to its own parameter names."""
    names = {}
    if start == 0:
        names["embed_tokens.weight"] = "model.embed_tokens.weight"
    for local, layer in enumerate(range(start, end)):
        prefix = f"model.layers.{layer}."
        parts = ["input_layernorm.weight", "post_attention_layernorm.weight",
                 "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
                 "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                 "self_attn.o_proj.weight"]
        if c.qkv_bias:
            parts += ["self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"]
        if c.qk_norm:
            parts += ["self_attn.q_norm.weight", "self_attn.k_norm.weight"]
        for part in parts:
            names[f"layers.{local}.{part}"] = prefix + part
    if end == c.layers:
        names["norm.weight"] = "model.norm.weight"
        names["lm_head.weight"] = "model.embed_tokens.weight" if c.tied else "lm_head.weight"
    return names
