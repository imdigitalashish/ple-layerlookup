
from __future__ import annotations

import math
import mmap
import os
import json
from dataclasses import dataclass, asdict
from typing import Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TinyConfig:
    vocab_size: int = 49152
    hidden_size: int = 192
    num_layers: int = 4
    num_heads: int = 3
    head_dim: int = 64
    intermediate_size: int = 384
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True
    use_ple: bool = False
    ple_dim: int = 64


def precompute_rope(head_dim: int, max_seq_len: int, theta: float = 10000.0, device="cpu"):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_seq_len, device=device).float()
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()
    return cos, sin


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    q_rot = torch.cat([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1)
    k_rot = torch.cat([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1)
    return q_rot, k_rot


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).type_as(x) * self.weight


class Attention(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.n_heads = cfg.num_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim ** -0.5
        d = cfg.hidden_size
        assert self.n_heads * self.head_dim == d, \
            f"n_heads*head_dim={self.n_heads*self.head_dim} != hidden_size={d}"
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos[:T], sin[:T])
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        d, f = cfg.hidden_size, cfg.intermediate_size
        self.gate_proj = nn.Linear(d, f, bias=False)
        self.up_proj = nn.Linear(d, f, bias=False)
        self.down_proj = nn.Linear(f, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class PLEGate(nn.Module):
    def __init__(self, d_model: int, ple_dim: int):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.down = nn.Linear(d_model, ple_dim, bias=False)
        self.up = nn.Linear(ple_dim, d_model, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden: torch.Tensor, ple_vec: torch.Tensor) -> torch.Tensor:
        h = self.norm(hidden)
        gate = F.gelu(self.down(h))
        return self.up(gate * ple_vec)


class Block(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.ffn = SwiGLU(cfg)
        self.use_ple = cfg.use_ple
        if self.use_ple:
            self.ple_gate = PLEGate(cfg.hidden_size, cfg.ple_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                ple_vec: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        if self.use_ple and ple_vec is not None:
            x = x + self.ple_gate(x, ple_vec)
        return x


class TinyLM(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

        if cfg.use_ple:
            self.ple_tables = nn.ModuleList([
                nn.Embedding(cfg.vocab_size, cfg.ple_dim)
                for _ in range(cfg.num_layers)
            ])
            for t in self.ple_tables:
                nn.init.normal_(t.weight, std=0.02)
        else:
            self.ple_tables = None

        cos, sin = precompute_rope(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.tie_weights = cfg.tie_word_embeddings
        if not self.tie_weights:
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        else:
            self.lm_head = None

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def num_params(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if (not trainable_only) or p.requires_grad)

    def backbone_params(self) -> int:
        total = 0
        for name, p in self.named_parameters():
            if name.startswith("ple_tables"):
                continue
            total += p.numel()
        return total

    def ple_table_params(self) -> int:
        if self.ple_tables is None:
            return 0
        return sum(t.weight.numel() for t in self.ple_tables)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None,
                use_disk_ple: Optional[callable] = None):
        B, T = input_ids.shape
        cos = self.rope_cos.to(input_ids.device)
        sin = self.rope_sin.to(input_ids.device)
        x = self.tok_embed(input_ids)

        for i, block in enumerate(self.blocks):
            ple_vec = None
            if self.cfg.use_ple:
                if use_disk_ple is not None:
                    ple_vec = use_disk_ple(input_ids, i)
                else:
                    ple_vec = self.ple_tables[i](input_ids)
            x = block(x, cos, sin, ple_vec)

        x = self.norm(x)
        if self.tie_weights:
            logits = x @ self.tok_embed.weight.t()
        else:
            logits = self.lm_head(x)

        loss = None
        if labels is not None:
            sl = logits[:, :-1, :].contiguous()
            sll = labels[:, 1:].contiguous()
            loss = F.cross_entropy(sl.view(-1, sl.size(-1)), sll.view(-1), ignore_index=-100)
        return {"loss": loss, "logits": logits}


    def save_ple_to_disk(self, directory: str, dtype: torch.dtype = torch.float16):
        if not self.cfg.use_ple:
            raise ValueError("Model has no PLE tables")
        os.makedirs(directory, exist_ok=True)
        np_dt = {torch.float16: np.float16, torch.float32: np.float32}[dtype]
        for i, tbl in enumerate(self.ple_tables):
            arr = tbl.weight.detach().cpu().to(torch.float32).numpy().astype(np_dt)
            arr.tofile(os.path.join(directory, f"layer_{i:02d}.bin"))
        meta = {"vocab_size": self.cfg.vocab_size, "ple_dim": self.cfg.ple_dim,
                "num_layers": self.cfg.num_layers, "dtype": str(dtype)}
        with open(os.path.join(directory, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)


class DiskPLETables:
    def __init__(self, directory: str):
        with open(os.path.join(directory, "meta.json")) as f:
            meta = json.load(f)
        self.vocab_size = int(meta["vocab_size"])
        self.ple_dim = int(meta["ple_dim"])
        self.num_layers = int(meta["num_layers"])
        self.dtype_str = meta["dtype"]
        self._np_dtype = np.float16 if "float16" in self.dtype_str else np.float32
        self._itemsize = 2 if "float16" in self.dtype_str else 4
        self._row_bytes = self.ple_dim * self._itemsize
        self._fps, self._mms = [], []
        for i in range(self.num_layers):
            fp = open(os.path.join(directory, f"layer_{i:02d}.bin"), "rb")
            self._fps.append(fp)
            self._mms.append(mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ))

    def lookup(self, token_ids: torch.Tensor, layer_idx: int) -> torch.Tensor:
        flat = token_ids.detach().flatten().cpu().numpy()
        out = np.empty((len(flat), self.ple_dim), dtype=self._np_dtype)
        mm = self._mms[layer_idx]
        rb = self._row_bytes
        for i in range(len(flat)):
            off = int(flat[i]) * rb
            out[i] = np.frombuffer(mm[off:off+rb], dtype=self._np_dtype)
        t = torch.from_numpy(out).to(torch.float32).reshape(*token_ids.shape, self.ple_dim)
        return t.to(token_ids.device)

    def close(self):
        for mm in self._mms:
            mm.close()
        for fp in self._fps:
            fp.close()


if __name__ == "__main__":
    cfg_dense = TinyConfig(use_ple=False)
    cfg_ple = TinyConfig(use_ple=True)

    dense = TinyLM(cfg_dense)
    ple = TinyLM(cfg_ple)
    print(f"Dense  total params: {dense.num_params()/1e6:.2f}M")
    print(f"Dense  backbone:     {dense.backbone_params()/1e6:.2f}M")
    print(f"PLE    total params: {ple.num_params()/1e6:.2f}M")
    print(f"PLE    backbone:     {ple.backbone_params()/1e6:.2f}M  (in VRAM)")
    print(f"PLE    tables:       {ple.ple_table_params()/1e6:.2f}M  (can go to disk)")

    ids = torch.randint(0, cfg_dense.vocab_size, (2, 32))
    with torch.no_grad():
        d_out = dense(ids, labels=ids)
        p_out = ple(ids, labels=ids)
    print(f"Dense forward OK, loss={d_out['loss'].item():.3f}")
    print(f"PLE   forward OK, loss={p_out['loss'].item():.3f}")
