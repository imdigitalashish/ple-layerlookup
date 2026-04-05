
from __future__ import annotations

import json
import mmap
import os
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn


TIED_STRATEGIES = ("int8_lmhead", "untie_fp16", "skip")


def _np_dtype_for(torch_dtype: torch.dtype) -> np.dtype:
    if torch_dtype == torch.float16:
        return np.float16
    if torch_dtype == torch.float32:
        return np.float32
    if torch_dtype == torch.bfloat16:
        return np.float16
    raise ValueError(f"Unsupported dtype for disk embedding: {torch_dtype}")


def _element_size(torch_dtype: torch.dtype) -> int:
    if torch_dtype == torch.float16:
        return 2
    if torch_dtype == torch.bfloat16:
        return 2
    if torch_dtype == torch.float32:
        return 4
    raise ValueError(f"Unsupported dtype: {torch_dtype}")


class DiskEmbedding(nn.Module):

    def __init__(self, bin_path: str, vocab_size: int, embed_dim: int,
                 dtype: torch.dtype = torch.float16):
        super().__init__()
        self.num_embeddings = int(vocab_size)
        self.embedding_dim = int(embed_dim)
        self.dtype = dtype
        self._np_dtype = _np_dtype_for(dtype)
        self._itemsize = _element_size(dtype)
        self._row_bytes = self.embedding_dim * self._itemsize
        self._bin_path = bin_path
        self._output_dtype = dtype if dtype != torch.bfloat16 else torch.float16

        expected = self.num_embeddings * self._row_bytes
        actual = os.path.getsize(bin_path)
        if actual != expected:
            raise ValueError(
                f"File size mismatch at {bin_path}: expected {expected} bytes, "
                f"got {actual} bytes"
            )

        self._fp = open(bin_path, "rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)

        self.register_buffer("_device_marker",
                             torch.zeros(1, dtype=self._output_dtype),
                             persistent=False)

    @property
    def weight(self):
        raise AttributeError(
            "DiskEmbedding stores its weights on disk. Use .lookup_all() to "
            "materialize the full table, or .forward(ids) to look up rows."
        )

    def lookup_all(self) -> torch.Tensor:
        raw = np.frombuffer(self._mm, dtype=self._np_dtype).copy()
        arr = raw.reshape(self.num_embeddings, self.embedding_dim)
        return torch.from_numpy(arr).to(self._output_dtype)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        device = input_ids.device
        flat = input_ids.detach().flatten().cpu().numpy()
        out = np.empty((len(flat), self.embedding_dim), dtype=self._np_dtype)
        mm = self._mm
        row_bytes = self._row_bytes
        for i in range(len(flat)):
            offset = int(flat[i]) * row_bytes
            out[i] = np.frombuffer(mm[offset:offset + row_bytes],
                                    dtype=self._np_dtype)
        t = torch.from_numpy(out).to(self._output_dtype).to(device)
        return t.reshape(*input_ids.shape, self.embedding_dim)

    def extra_repr(self) -> str:
        return (f"num_embeddings={self.num_embeddings}, "
                f"embedding_dim={self.embedding_dim}, "
                f"dtype={self.dtype}, disk={self._bin_path}")

    def close(self):
        try:
            self._mm.close()
            self._fp.close()
        except Exception:
            pass

    def __del__(self):
        self.close()


class Int8Linear(nn.Module):

    def __init__(self, in_features: int, out_features: int, has_bias: bool = False):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer("qweight",
                             torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer("scale",
                             torch.zeros(out_features, dtype=torch.float16))
        self.bias = nn.Parameter(torch.zeros(out_features)) if has_bias else None

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "Int8Linear":
        q = cls(linear.in_features, linear.out_features,
                has_bias=(linear.bias is not None))
        with torch.no_grad():
            W = linear.weight.data.float()
            max_abs = W.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
            scale = max_abs / 127.0
            qW = (W / scale).round().clamp(-128, 127).to(torch.int8)
            q.qweight.copy_(qW)
            q.scale.copy_(scale.squeeze(-1).to(torch.float16))
            if linear.bias is not None:
                q.bias = nn.Parameter(linear.bias.data.clone())
        return q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W = self.qweight.to(x.dtype) * self.scale.to(x.dtype).unsqueeze(-1)
        out = torch.matmul(x, W.t())
        if self.bias is not None:
            out = out + self.bias.to(x.dtype)
        return out

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, dtype=int8")


def save_embedding_bin(tensor: torch.Tensor, path: str,
                       dtype: torch.dtype = torch.float16) -> int:
    np_dt = _np_dtype_for(dtype)
    arr = tensor.detach().cpu().to(torch.float32).numpy().astype(np_dt)
    arr.tofile(path)
    return os.path.getsize(path)


def _detect_tied_weights(model) -> bool:
    try:
        embed = model.get_input_embeddings()
        out = model.get_output_embeddings()
        if out is None or embed is None:
            return False
        return embed.weight.data_ptr() == out.weight.data_ptr()
    except Exception:
        return False


def _current_vram_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1e6
    if torch.backends.mps.is_available():
        return torch.mps.current_allocated_memory() / 1e6
    return 0.0


def _clear_caches():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def model_vram_bytes(model) -> int:
    seen = set()
    total = 0
    for t in list(model.parameters()) + list(model.buffers()):
        key = t.data_ptr()
        if key in seen or key == 0:
            continue
        seen.add(key)
        total += t.numel() * t.element_size()
    return total


@dataclass
class OffloadPlan:
    vocab_size: int
    embedding_dim: int
    tied: bool
    dtype: torch.dtype
    embed_bytes_before: int
    embed_bytes_after: int
    lmhead_bytes_before: int
    lmhead_bytes_after: int

    @property
    def vram_saved(self) -> int:
        before = self.embed_bytes_before + self.lmhead_bytes_before
        after = self.embed_bytes_after + self.lmhead_bytes_after
        return max(0, before - after)

    @property
    def disk_used(self) -> int:
        return self.embed_bytes_before


def plan_offload(model_name_or_path: str,
                 tied_strategy: str = "int8_lmhead",
                 dtype: torch.dtype = torch.float16) -> OffloadPlan:
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_name_or_path)
    vocab = int(cfg.vocab_size)
    dim = int(cfg.hidden_size)
    tied = bool(getattr(cfg, "tie_word_embeddings", False))
    bpp = _element_size(dtype)
    embed_bytes = vocab * dim * bpp

    if not tied:
        return OffloadPlan(
            vocab_size=vocab, embedding_dim=dim, tied=False, dtype=dtype,
            embed_bytes_before=embed_bytes, embed_bytes_after=0,
            lmhead_bytes_before=embed_bytes, lmhead_bytes_after=embed_bytes,
        )

    before = embed_bytes
    if tied_strategy == "int8_lmhead":
        after = vocab * dim * 1 + vocab * 2
        return OffloadPlan(
            vocab_size=vocab, embedding_dim=dim, tied=True, dtype=dtype,
            embed_bytes_before=before, embed_bytes_after=0,
            lmhead_bytes_before=0, lmhead_bytes_after=after,
        )
    if tied_strategy == "untie_fp16":
        return OffloadPlan(
            vocab_size=vocab, embedding_dim=dim, tied=True, dtype=dtype,
            embed_bytes_before=before, embed_bytes_after=0,
            lmhead_bytes_before=0, lmhead_bytes_after=embed_bytes,
        )
    if tied_strategy == "skip":
        return OffloadPlan(
            vocab_size=vocab, embedding_dim=dim, tied=True, dtype=dtype,
            embed_bytes_before=before, embed_bytes_after=before,
            lmhead_bytes_before=0, lmhead_bytes_after=0,
        )
    raise ValueError(f"Unknown tied_strategy: {tied_strategy}")


def analyze(model_name_or_path: str,
            dtype: torch.dtype = torch.float16) -> None:
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_name_or_path)
    tied = bool(getattr(cfg, "tie_word_embeddings", False))

    print("=" * 60)
    print(f"Model: {model_name_or_path}")
    print("=" * 60)
    print(f"  vocab_size:      {cfg.vocab_size:>8,}")
    print(f"  hidden_size:     {cfg.hidden_size:>8,}")
    print(f"  tied_weights:    {tied}")
    print(f"  input dtype:     {dtype}")

    strategies = ["int8_lmhead", "untie_fp16", "skip"] if tied else ["untie"]
    print("\n  Strategy             VRAM saved     Disk used     Notes")
    print("  " + "-" * 66)
    for strat in strategies:
        if not tied and strat == "untie":
            p = plan_offload(model_name_or_path, "int8_lmhead", dtype)
            label = "(untied, embed->disk)"
            saved = p.embed_bytes_before
            disk = p.disk_used
        else:
            p = plan_offload(model_name_or_path, strat, dtype)
            label = {
                "int8_lmhead": "lm_head quantized to int8",
                "untie_fp16": "lm_head copy at fp16 (no win)",
                "skip": "do nothing (no win)",
            }[strat]
            saved = p.vram_saved
            disk = p.disk_used
        print(f"  {strat:<20} {saved/1e6:>8.1f} MB  {disk/1e6:>8.1f} MB   {label}")
    print("=" * 60)


def offload_embeddings(model, cache_dir: str,
                       tied_strategy: str = "int8_lmhead",
                       dtype: torch.dtype = torch.float16,
                       verbose: bool = True):
    if tied_strategy not in TIED_STRATEGIES:
        raise ValueError(
            f"Unknown tied_strategy={tied_strategy!r}. Pick one of {TIED_STRATEGIES}."
        )

    os.makedirs(cache_dir, exist_ok=True)

    _embed_ref = model.get_input_embeddings()
    if _embed_ref is None:
        raise ValueError("Model has no input embeddings accessible via "
                         "get_input_embeddings().")
    vocab_size = int(_embed_ref.num_embeddings)
    embed_dim = int(_embed_ref.embedding_dim)
    device = _embed_ref.weight.device
    is_tied = _detect_tied_weights(model)

    bin_path = os.path.join(cache_dir, "embed.bin")
    file_bytes = save_embedding_bin(_embed_ref.weight, bin_path, dtype=dtype)
    if verbose:
        print(f"[embed_offload] wrote {file_bytes/1e6:.1f} MB to {bin_path}")

    meta = {
        "vocab_size": vocab_size,
        "embedding_dim": embed_dim,
        "dtype": str(dtype),
        "tied": is_tied,
        "strategy": tied_strategy,
    }
    with open(os.path.join(cache_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    def _build_new_lm_head():
        lm = model.get_output_embeddings()
        if tied_strategy == "int8_lmhead":
            out = Int8Linear.from_linear(lm).to(device)
            if verbose:
                print("[embed_offload] replaced lm_head with Int8Linear")
            return out
        if tied_strategy == "untie_fp16":
            out = nn.Linear(embed_dim, vocab_size, bias=(lm.bias is not None))
            out = out.to(device=device, dtype=dtype)
            with torch.no_grad():
                out.weight.copy_(lm.weight.data.to(dtype))
                if lm.bias is not None:
                    out.bias.copy_(lm.bias.data.to(dtype))
            if verbose:
                print("[embed_offload] replaced lm_head with fp16 copy")
            return out
        if tied_strategy == "skip":
            if verbose:
                print("[embed_offload] tied=True, strategy=skip -> no VRAM savings.")
            return None
        raise ValueError(f"Unknown tied_strategy: {tied_strategy}")

    disk_embed = DiskEmbedding(bin_path, vocab_size, embed_dim, dtype=dtype).to(device)

    new_lm_head = None
    if is_tied:
        new_lm_head = _build_new_lm_head()

    del _embed_ref

    if new_lm_head is not None:
        model.set_output_embeddings(new_lm_head)
        if hasattr(model, "config"):
            model.config.tie_word_embeddings = False
    del new_lm_head

    model.set_input_embeddings(disk_embed)
    del disk_embed

    _clear_caches()

    if verbose:
        print("[embed_offload] done")
    return model


def load(model_name_or_path: str, cache_dir: str = "./offload_cache",
         tied_strategy: str = "int8_lmhead",
         dtype: torch.dtype = torch.float16,
         device: Optional[str] = None, **hf_kwargs):
    from transformers import AutoModelForCausalLM
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path, dtype=dtype, **hf_kwargs
    ).to(device)
    return offload_embeddings(model, cache_dir,
                              tied_strategy=tied_strategy, dtype=dtype)


@torch.no_grad()
def verify_equivalence(original_model, offloaded_model, tokenizer=None,
                       input_ids: Optional[torch.Tensor] = None,
                       tol: float = 2e-2) -> float:
    if input_ids is None:
        if tokenizer is None:
            raise ValueError("Provide either input_ids or a tokenizer")
        input_ids = tokenizer("Hello world, this is a test.",
                              return_tensors="pt").input_ids
    device_o = next(original_model.parameters()).device
    device_n = next(offloaded_model.parameters()).device
    out_o = original_model(input_ids.to(device_o)).logits
    out_n = offloaded_model(input_ids.to(device_n)).logits
    diff = (out_o.to("cpu").float() - out_n.to("cpu").float()).abs().max().item()
    return diff


def _main():
    import argparse
    p = argparse.ArgumentParser(description="embed_offload CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("analyze", help="Show expected VRAM savings")
    pa.add_argument("model", type=str)
    pa.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "fp32"])

    po = sub.add_parser("offload", help="Load + offload a model, save cache")
    po.add_argument("model", type=str)
    po.add_argument("--cache_dir", type=str, default="./offload_cache")
    po.add_argument("--strategy", type=str, default="int8_lmhead",
                    choices=list(TIED_STRATEGIES))
    po.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "fp32"])

    args = p.parse_args()
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32

    if args.cmd == "analyze":
        analyze(args.model, dtype=dtype)
    elif args.cmd == "offload":
        load(args.model, cache_dir=args.cache_dir,
             tied_strategy=args.strategy, dtype=dtype)
        print(f"Offloaded model to {args.cache_dir}")


if __name__ == "__main__":
    _main()
