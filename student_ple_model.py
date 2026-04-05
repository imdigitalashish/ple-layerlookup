
from __future__ import annotations

import copy
import json
import math
import mmap
import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


SUPPORTED_MODEL_TYPES = {"llama", "qwen2", "qwen3"}


def count_params(module: nn.Module, trainable_only: bool = False) -> int:
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())


@dataclass
class StudentBuildSpec:
    teacher_name: str
    student_intermediate_size: int
    ple_dim: int = 64
    use_ple: bool = True
    freeze_backbone: bool = False
    dtype: str = "float32"
    model_type: Optional[str] = None


class PLETables(nn.Module):
    def __init__(self, vocab_size: int, ple_dim: int, num_layers: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.ple_dim = ple_dim
        self.num_layers = num_layers
        self.tables = nn.ModuleList([
            nn.Embedding(vocab_size, ple_dim)
            for _ in range(num_layers)
        ])
        for table in self.tables:
            nn.init.normal_(table.weight, mean=0.0, std=0.02)

    def lookup(self, token_ids: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return self.tables[layer_idx](token_ids)

    def save_to_disk(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        for i, table in enumerate(self.tables):
            weights = table.weight.detach().cpu().half().numpy()
            weights.tofile(os.path.join(directory, f"layer_{i:02d}.bin"))
        meta = {
            "vocab_size": self.vocab_size,
            "ple_dim": self.ple_dim,
            "num_layers": self.num_layers,
            "dtype": "float16",
        }
        with open(os.path.join(directory, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)


class PLEGate(nn.Module):
    def __init__(self, d_model: int, ple_dim: int):
        super().__init__()
        self.input_norm = nn.RMSNorm(d_model)
        self.down_proj = nn.Linear(d_model, ple_dim, bias=False)
        self.up_proj = nn.Linear(ple_dim, d_model, bias=False)
        nn.init.normal_(self.down_proj.weight, std=0.02)
        nn.init.zeros_(self.up_proj.weight)

    def forward(self, hidden_state: torch.Tensor, ple_vector: torch.Tensor) -> torch.Tensor:
        h = self.input_norm(hidden_state)
        gate = F.gelu(self.down_proj(h))
        gated = gate * ple_vector
        return self.up_proj(gated)


class DiskPLETables:
    def __init__(self, directory: str):
        with open(os.path.join(directory, "meta.json")) as f:
            meta = json.load(f)
        self.vocab_size = int(meta["vocab_size"])
        self.ple_dim = int(meta["ple_dim"])
        self.num_layers = int(meta["num_layers"])
        self.row_bytes = self.ple_dim * 2
        self.files = []
        self.mmaps = []
        for i in range(self.num_layers):
            path = os.path.join(directory, f"layer_{i:02d}.bin")
            f = open(path, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self.files.append(f)
            self.mmaps.append(mm)

    def lookup(self, token_id: int, layer_idx: int) -> torch.Tensor:
        offset = token_id * self.row_bytes
        raw = self.mmaps[layer_idx][offset: offset + self.row_bytes]
        arr = np.frombuffer(raw, dtype=np.float16).copy()
        return torch.from_numpy(arr).float()

    def lookup_batch(self, token_ids: torch.Tensor, layer_idx: int) -> torch.Tensor:
        mm = self.mmaps[layer_idx]
        flat = token_ids.flatten().numpy()
        out = np.empty((len(flat), self.ple_dim), dtype=np.float16)
        row_bytes = self.row_bytes
        ple_dim = self.ple_dim
        for i in range(len(flat)):
            offset = int(flat[i]) * row_bytes
            out[i] = np.frombuffer(mm[offset:offset + row_bytes], dtype=np.float16)
        return torch.from_numpy(out).float().reshape(*token_ids.shape, ple_dim)

    def close(self):
        for mm in self.mmaps:
            mm.close()
        for f in self.files:
            f.close()


def validate_supported_config(config):
    if config.model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"Unsupported model_type={config.model_type}. Supported: {sorted(SUPPORTED_MODEL_TYPES)}"
        )


def build_student_config(teacher_config, student_intermediate_size: int, num_hidden_layers: Optional[int] = None):
    validate_supported_config(teacher_config)
    cfg = copy.deepcopy(teacher_config)
    cfg.intermediate_size = int(student_intermediate_size)
    if num_hidden_layers is not None:
        cfg.num_hidden_layers = int(num_hidden_layers)
    return cfg


def layer_index_map(num_teacher_layers: int, num_student_layers: int) -> List[int]:
    if num_teacher_layers == num_student_layers:
        return list(range(num_teacher_layers))
    if num_student_layers == 1:
        return [num_teacher_layers - 1]
    return [round(i * (num_teacher_layers - 1) / (num_student_layers - 1)) for i in range(num_student_layers)]


def _copy_tensor(dst: torch.Tensor, src: torch.Tensor):
    if dst.shape != src.shape:
        raise ValueError(f"Shape mismatch: dst={tuple(dst.shape)} src={tuple(src.shape)}")
    with torch.no_grad():
        dst.copy_(src)


def _subsample_indices(src_size: int, dst_size: int) -> torch.Tensor:
    if dst_size > src_size:
        raise ValueError(f"dst_size {dst_size} > src_size {src_size}")
    if dst_size == src_size:
        return torch.arange(src_size)
    idx = torch.linspace(0, src_size - 1, steps=dst_size)
    return idx.round().long()


def _copy_linear_rows(dst_linear: nn.Linear, src_linear: nn.Linear, row_idx: torch.Tensor):
    with torch.no_grad():
        dst_linear.weight.copy_(src_linear.weight[row_idx])
        if dst_linear.bias is not None and src_linear.bias is not None:
            dst_linear.bias.copy_(src_linear.bias[row_idx])


def _copy_linear_cols(dst_linear: nn.Linear, src_linear: nn.Linear, col_idx: torch.Tensor):
    with torch.no_grad():
        dst_linear.weight.copy_(src_linear.weight[:, col_idx])
        if dst_linear.bias is not None and src_linear.bias is not None:
            dst_linear.bias.copy_(src_linear.bias)


def initialize_student_from_teacher(teacher: AutoModelForCausalLM, student: AutoModelForCausalLM):
    tcfg = teacher.config
    scfg = student.config
    validate_supported_config(tcfg)
    validate_supported_config(scfg)

    if scfg.hidden_size != tcfg.hidden_size:
        raise ValueError("Current initializer only supports same hidden_size teacher/student")
    if scfg.num_attention_heads != tcfg.num_attention_heads:
        raise ValueError("Current initializer only supports same num_attention_heads")
    if scfg.num_key_value_heads != tcfg.num_key_value_heads:
        raise ValueError("Current initializer only supports same num_key_value_heads")
    if scfg.vocab_size != tcfg.vocab_size:
        raise ValueError("Current initializer only supports same vocab_size")

    _copy_tensor(student.model.embed_tokens.weight, teacher.model.embed_tokens.weight)
    _copy_tensor(student.model.norm.weight, teacher.model.norm.weight)
    if hasattr(student, "lm_head") and hasattr(teacher, "lm_head"):
        _copy_tensor(student.lm_head.weight, teacher.lm_head.weight)

    mapped_teacher_layers = layer_index_map(tcfg.num_hidden_layers, scfg.num_hidden_layers)

    for s_idx, t_idx in enumerate(mapped_teacher_layers):
        s_layer = student.model.layers[s_idx]
        t_layer = teacher.model.layers[t_idx]

        _copy_tensor(s_layer.input_layernorm.weight, t_layer.input_layernorm.weight)
        _copy_tensor(s_layer.post_attention_layernorm.weight, t_layer.post_attention_layernorm.weight)

        s_layer.self_attn.load_state_dict(t_layer.self_attn.state_dict(), strict=True)

        s_int = student.config.intermediate_size
        t_int = teacher.config.intermediate_size
        if s_int > t_int:
            raise ValueError("Student intermediate_size cannot exceed teacher intermediate_size")
        keep_idx = _subsample_indices(t_int, s_int)

        _copy_linear_rows(s_layer.mlp.gate_proj, t_layer.mlp.gate_proj, keep_idx)
        _copy_linear_rows(s_layer.mlp.up_proj, t_layer.mlp.up_proj, keep_idx)
        _copy_linear_cols(s_layer.mlp.down_proj, t_layer.mlp.down_proj, keep_idx)


def make_causal_mask(attention_mask: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    batch_size, seq_len = attention_mask.shape
    min_val = torch.finfo(dtype).min
    causal = torch.zeros((seq_len, seq_len), device=device, dtype=dtype)
    causal_idx = torch.triu(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=1)
    causal = causal.masked_fill(causal_idx, min_val)
    causal = causal.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1, -1).clone()
    pad_mask = (attention_mask == 0)[:, None, None, :]
    causal = causal.masked_fill(pad_mask, min_val)
    return causal


def manual_backbone_forward(
    backbone_causal_lm: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    ple_lookup: Optional[Callable[[torch.Tensor, int], torch.Tensor]] = None,
    ple_gates: Optional[nn.ModuleList] = None,
) -> torch.Tensor:
    device = input_ids.device
    hidden_states = backbone_causal_lm.model.embed_tokens(input_ids)
    batch_size, seq_len = input_ids.shape
    if attention_mask is None:
        attention_mask = torch.ones(batch_size, seq_len, device=device, dtype=torch.long)
    causal_mask = make_causal_mask(attention_mask, hidden_states.dtype, device)
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
    position_embeddings = backbone_causal_lm.model.rotary_emb(hidden_states, position_ids)

    for layer_idx, layer in enumerate(backbone_causal_lm.model.layers):
        out = layer(
            hidden_states,
            attention_mask=causal_mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
        )
        hidden_states = out[0] if isinstance(out, tuple) else out
        if ple_lookup is not None and ple_gates is not None:
            ple_vec = ple_lookup(input_ids, layer_idx)
            ple_out = ple_gates[layer_idx](hidden_states, ple_vec)
            hidden_states = hidden_states + ple_out

    hidden_states = backbone_causal_lm.model.norm(hidden_states)
    logits = backbone_causal_lm.lm_head(hidden_states)
    return logits


class StudentCausalLM(nn.Module):
    def __init__(self, base_model: AutoModelForCausalLM, tokenizer, teacher_name: str, student_intermediate_size: int):
        super().__init__()
        self.base = base_model
        self.tokenizer = tokenizer
        self.teacher_name = teacher_name
        self.student_intermediate_size = student_intermediate_size
        self.model_type = self.base.config.model_type

    @classmethod
    def from_teacher(
        cls,
        teacher_name: str,
        student_intermediate_size: int,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        tokenizer = AutoTokenizer.from_pretrained(teacher_name)
        teacher = AutoModelForCausalLM.from_pretrained(teacher_name, dtype=dtype).to(device)
        teacher.eval()
        student_config = build_student_config(teacher.config, student_intermediate_size)
        student_base = AutoModelForCausalLM.from_config(student_config).to(device)
        initialize_student_from_teacher(teacher, student_base)
        return cls(student_base, tokenizer, teacher_name, student_intermediate_size)

    def forward(self, input_ids, attention_mask=None, labels=None):
        logits = manual_backbone_forward(self.base, input_ids, attention_mask=attention_mask)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return {"loss": loss, "logits": logits}

    def save(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        self.base.save_pretrained(os.path.join(directory, "backbone"))
        self.tokenizer.save_pretrained(os.path.join(directory, "backbone"))
        meta = {
            "kind": "dense_student",
            "teacher_name": self.teacher_name,
            "student_intermediate_size": self.student_intermediate_size,
            "model_type": self.base.config.model_type,
        }
        with open(os.path.join(directory, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, directory: str, device: str = "cpu", dtype: torch.dtype = torch.float32):
        with open(os.path.join(directory, "meta.json")) as f:
            meta = json.load(f)
        base = AutoModelForCausalLM.from_pretrained(os.path.join(directory, "backbone"), dtype=dtype).to(device)
        tok = AutoTokenizer.from_pretrained(os.path.join(directory, "backbone"))
        return cls(base, tok, meta["teacher_name"], meta["student_intermediate_size"])


class StudentPLECausalLM(nn.Module):
    def __init__(
        self,
        base_model: AutoModelForCausalLM,
        tokenizer,
        teacher_name: str,
        student_intermediate_size: int,
        ple_dim: int = 64,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.base = base_model
        self.tokenizer = tokenizer
        self.teacher_name = teacher_name
        self.student_intermediate_size = student_intermediate_size
        self.ple_dim = ple_dim
        self.model_type = self.base.config.model_type

        self.d_model = self.base.config.hidden_size
        self.num_layers = self.base.config.num_hidden_layers
        self.vocab_size = self.base.config.vocab_size

        self.ple_tables = PLETables(self.vocab_size, ple_dim, self.num_layers)
        self.ple_gates = nn.ModuleList([PLEGate(self.d_model, ple_dim) for _ in range(self.num_layers)])

        if freeze_backbone:
            for p in self.base.parameters():
                p.requires_grad = False

    @classmethod
    def from_teacher(
        cls,
        teacher_name: str,
        student_intermediate_size: int,
        ple_dim: int = 64,
        freeze_backbone: bool = False,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        tokenizer = AutoTokenizer.from_pretrained(teacher_name)
        teacher = AutoModelForCausalLM.from_pretrained(teacher_name, dtype=dtype).to(device)
        teacher.eval()
        student_config = build_student_config(teacher.config, student_intermediate_size)
        student_base = AutoModelForCausalLM.from_config(student_config).to(device)
        initialize_student_from_teacher(teacher, student_base)
        model = cls(
            student_base,
            tokenizer,
            teacher_name=teacher_name,
            student_intermediate_size=student_intermediate_size,
            ple_dim=ple_dim,
            freeze_backbone=freeze_backbone,
        ).to(device)
        return model

    def forward(self, input_ids, attention_mask=None, labels=None):
        logits = manual_backbone_forward(
            self.base,
            input_ids,
            attention_mask=attention_mask,
            ple_lookup=self.ple_tables.lookup,
            ple_gates=self.ple_gates,
        )
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return {"loss": loss, "logits": logits}

    def trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def save(self, directory: str, export_disk_tables: bool = True):
        os.makedirs(directory, exist_ok=True)
        self.base.save_pretrained(os.path.join(directory, "backbone"))
        self.tokenizer.save_pretrained(os.path.join(directory, "backbone"))
        torch.save({
            "tables": self.ple_tables.state_dict(),
            "gates": self.ple_gates.state_dict(),
        }, os.path.join(directory, "ple.pt"))
        if export_disk_tables:
            self.ple_tables.save_to_disk(os.path.join(directory, "ple_disk"))
            torch.save(self.ple_gates.state_dict(), os.path.join(directory, "ple_disk", "gates.pt"))
        meta = {
            "kind": "student_ple",
            "teacher_name": self.teacher_name,
            "student_intermediate_size": self.student_intermediate_size,
            "ple_dim": self.ple_dim,
            "model_type": self.base.config.model_type,
        }
        with open(os.path.join(directory, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, directory: str, device: str = "cpu", dtype: torch.dtype = torch.float32):
        with open(os.path.join(directory, "meta.json")) as f:
            meta = json.load(f)
        base = AutoModelForCausalLM.from_pretrained(os.path.join(directory, "backbone"), dtype=dtype).to(device)
        tok = AutoTokenizer.from_pretrained(os.path.join(directory, "backbone"))
        model = cls(
            base,
            tok,
            teacher_name=meta["teacher_name"],
            student_intermediate_size=meta["student_intermediate_size"],
            ple_dim=meta["ple_dim"],
        ).to(device)
        state = torch.load(os.path.join(directory, "ple.pt"), weights_only=True)
        model.ple_tables.load_state_dict(state["tables"])
        model.ple_gates.load_state_dict(state["gates"])
        return model


class StudentPLEDiskRunner(nn.Module):
    def __init__(self, directory: str, device: str = "cpu", dtype: torch.dtype = torch.float32):
        super().__init__()
        with open(os.path.join(directory, "meta.json")) as f:
            meta = json.load(f)
        self.base = AutoModelForCausalLM.from_pretrained(os.path.join(directory, "backbone"), dtype=dtype).to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(os.path.join(directory, "backbone"))
        self.device = device
        self.ple_dim = int(meta["ple_dim"])
        self.num_layers = self.base.config.num_hidden_layers
        self.d_model = self.base.config.hidden_size
        self.gates = nn.ModuleList([PLEGate(self.d_model, self.ple_dim) for _ in range(self.num_layers)]).to(device)
        gate_state = torch.load(os.path.join(directory, "ple_disk", "gates.pt"), weights_only=True)
        self.gates.load_state_dict(gate_state)
        self.tables = DiskPLETables(os.path.join(directory, "ple_disk"))

    def forward(self, input_ids, attention_mask=None, labels=None):
        ple_lookup = lambda ids, layer_idx: self.tables.lookup_batch(ids.detach().cpu(), layer_idx).to(input_ids.device)
        logits = manual_backbone_forward(
            self.base,
            input_ids,
            attention_mask=attention_mask,
            ple_lookup=ple_lookup,
            ple_gates=self.gates,
        )
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return {"loss": loss, "logits": logits}

    def close(self):
        self.tables.close()


def summarize_model(model_name: str, module: nn.Module):
    total = count_params(module)
    trainable = count_params(module, trainable_only=True)
    print(f"{model_name}: total={total/1e6:.1f}M trainable={trainable/1e6:.1f}M")


class LoRALinear(nn.Module):

    def __init__(self, base_linear: nn.Linear, rank: int, alpha: Optional[float] = None,
                 freeze_base: bool = False):
        super().__init__()
        self.base = base_linear
        self.rank = int(rank)
        self.alpha = float(alpha) if alpha is not None else float(rank)
        self.scaling = self.alpha / self.rank
        in_f = base_linear.in_features
        out_f = base_linear.out_features
        self.lora_A = nn.Linear(in_f, self.rank, bias=False)
        self.lora_B = nn.Linear(self.rank, out_f, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_B(self.lora_A(x)) * self.scaling

    def merged_weight(self) -> torch.Tensor:
        delta = self.lora_B.weight @ self.lora_A.weight * self.scaling
        return self.base.weight.data + delta


def inject_lora(model: nn.Module, target_module_names: List[str], rank: int,
                alpha: Optional[float] = None, freeze_base: bool = False) -> int:
    wrapped = 0
    for parent in model.modules():
        for child_name, child in list(parent.named_children()):
            if child_name in target_module_names and isinstance(child, nn.Linear) \
                    and not isinstance(child, LoRALinear):
                setattr(parent, child_name, LoRALinear(child, rank, alpha, freeze_base))
                wrapped += 1
    return wrapped


def merge_lora_inplace(model: nn.Module) -> int:
    merged = 0
    for parent in model.modules():
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                with torch.no_grad():
                    delta = child.lora_B.weight @ child.lora_A.weight * child.scaling
                    child.base.weight.data.add_(delta)
                setattr(parent, child_name, child.base)
                merged += 1
    return merged


def _target_linear_dims_for_layer(teacher_config, student_intermediate_size: int,
                                  targets: List[str]) -> List[Tuple[int, int]]:
    h = teacher_config.hidden_size
    f = student_intermediate_size
    n_heads = teacher_config.num_attention_heads
    n_kv = teacher_config.num_key_value_heads
    head_dim = getattr(teacher_config, "head_dim", h // n_heads)
    kv_dim = head_dim * n_kv
    q_dim = head_dim * n_heads
    dims = {
        "gate_proj": (h, f),
        "up_proj": (h, f),
        "down_proj": (f, h),
        "q_proj": (h, q_dim),
        "k_proj": (h, kv_dim),
        "v_proj": (h, kv_dim),
        "o_proj": (q_dim, h),
    }
    return [dims[t] for t in targets if t in dims]


def estimate_lora_rank_for_budget(teacher_config, student_intermediate_size: int,
                                  targets: List[str], budget_params: int) -> int:
    per_layer_dims = _target_linear_dims_for_layer(teacher_config, student_intermediate_size, targets)
    per_rank_per_layer = sum(in_f + out_f for (in_f, out_f) in per_layer_dims)
    total_per_rank = per_rank_per_layer * teacher_config.num_hidden_layers
    if total_per_rank <= 0:
        raise ValueError("No valid LoRA targets")
    rank = max(1, round(budget_params / total_per_rank))
    return rank


class StudentLoRACausalLM(nn.Module):

    DEFAULT_TARGETS = ("gate_proj", "up_proj", "down_proj")

    def __init__(self, base_model: AutoModelForCausalLM, tokenizer, teacher_name: str,
                 student_intermediate_size: int, lora_rank: int,
                 lora_targets: Optional[List[str]] = None, lora_alpha: Optional[float] = None):
        super().__init__()
        self.base = base_model
        self.tokenizer = tokenizer
        self.teacher_name = teacher_name
        self.student_intermediate_size = int(student_intermediate_size)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha) if lora_alpha is not None else float(lora_rank)
        self.lora_targets = list(lora_targets or self.DEFAULT_TARGETS)
        self.model_type = self.base.config.model_type

    @classmethod
    def from_teacher(
        cls,
        teacher_name: str,
        student_intermediate_size: int,
        lora_rank: int,
        lora_targets: Optional[List[str]] = None,
        lora_alpha: Optional[float] = None,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        targets = list(lora_targets or cls.DEFAULT_TARGETS)
        tokenizer = AutoTokenizer.from_pretrained(teacher_name)
        teacher = AutoModelForCausalLM.from_pretrained(teacher_name, dtype=dtype).to(device)
        teacher.eval()
        student_config = build_student_config(teacher.config, student_intermediate_size)
        student_base = AutoModelForCausalLM.from_config(student_config).to(device)
        initialize_student_from_teacher(teacher, student_base)
        wrapped = inject_lora(student_base, targets, lora_rank, alpha=lora_alpha, freeze_base=False)
        if wrapped == 0:
            raise ValueError(f"No LoRA targets matched. Wanted: {targets}")
        return cls(
            student_base, tokenizer, teacher_name=teacher_name,
            student_intermediate_size=student_intermediate_size,
            lora_rank=lora_rank, lora_targets=targets, lora_alpha=lora_alpha,
        ).to(device)

    def forward(self, input_ids, attention_mask=None, labels=None):
        logits = manual_backbone_forward(self.base, input_ids, attention_mask=attention_mask)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return {"loss": loss, "logits": logits}

    def save(self, directory: str, merged: bool = True):
        os.makedirs(directory, exist_ok=True)
        self.base.config.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)
        torch.save(self.base.state_dict(), os.path.join(directory, "model.pt"))

        if merged:
            merged_base = copy.deepcopy(self.base)
            num_merged = merge_lora_inplace(merged_base)
            merged_dir = os.path.join(directory, "backbone_merged")
            merged_base.save_pretrained(merged_dir)
            self.tokenizer.save_pretrained(merged_dir)
            print(f"Merged {num_merged} LoRA adapters into backbone_merged/")

        meta = {
            "kind": "student_lora",
            "teacher_name": self.teacher_name,
            "student_intermediate_size": self.student_intermediate_size,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "lora_targets": self.lora_targets,
            "model_type": self.base.config.model_type,
            "has_merged_backbone": merged,
        }
        with open(os.path.join(directory, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, directory: str, device: str = "cpu", dtype: torch.dtype = torch.float32):
        with open(os.path.join(directory, "meta.json")) as f:
            meta = json.load(f)
        config = AutoConfig.from_pretrained(directory)
        base = AutoModelForCausalLM.from_config(config).to(device=device, dtype=dtype)
        inject_lora(base, meta["lora_targets"], meta["lora_rank"], alpha=meta.get("lora_alpha"))
        state = torch.load(os.path.join(directory, "model.pt"), weights_only=True, map_location=device)
        base.load_state_dict(state)
        tok = AutoTokenizer.from_pretrained(directory)
        return cls(base, tok, meta["teacher_name"], meta["student_intermediate_size"],
                   meta["lora_rank"], meta.get("lora_targets"), meta.get("lora_alpha"))


class MergedStudentRunner(nn.Module):

    def __init__(self, directory: str, device: str = "cpu", dtype: torch.dtype = torch.float32):
        super().__init__()
        merged_dir = os.path.join(directory, "backbone_merged")
        if not os.path.exists(merged_dir):
            raise FileNotFoundError(f"No merged backbone at {merged_dir}. "
                                    "Re-save the student with merged=True.")
        self.base = AutoModelForCausalLM.from_pretrained(merged_dir, dtype=dtype).to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(merged_dir)

    def forward(self, input_ids, attention_mask=None, labels=None):
        logits = manual_backbone_forward(self.base, input_ids, attention_mask=attention_mask)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return {"loss": loss, "logits": logits}
