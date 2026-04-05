import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Optional
import os
import mmap
import numpy as np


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

        with open(os.path.join(directory, "meta.txt"), "w") as f:
            f.write(f"vocab_size={self.vocab_size}\n")
            f.write(f"ple_dim={self.ple_dim}\n")
            f.write(f"num_layers={self.num_layers}\n")
            f.write(f"dtype=float16\n")

        total_mb = (self.vocab_size * self.ple_dim * self.num_layers * 2) / 1e6
        print(f"Saved {self.num_layers} PLE tables to {directory} ({total_mb:.1f} MB)")


class PLEGate(nn.Module):
    def __init__(self, d_model: int, ple_dim: int):
        super().__init__()
        self.down_proj = nn.Linear(d_model, ple_dim, bias=False)
        self.up_proj = nn.Linear(ple_dim, d_model, bias=False)
        self.input_norm = nn.RMSNorm(d_model)

        nn.init.normal_(self.down_proj.weight, std=0.02)
        nn.init.zeros_(self.up_proj.weight)

    def forward(self, hidden_state: torch.Tensor, ple_vector: torch.Tensor) -> torch.Tensor:
        h_norm = self.input_norm(hidden_state)
        gate = F.gelu(self.down_proj(h_norm))
        gated = gate * ple_vector
        return self.up_proj(gated)


class PLEModel(nn.Module):
    def __init__(
        self,
        base_model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        ple_dim: int = 64,
        freeze_base: bool = True,
    ):
        super().__init__()

        self.d_model = base_model.config.hidden_size
        self.num_layers = base_model.config.num_hidden_layers
        self.vocab_size = base_model.config.vocab_size
        self.ple_dim = ple_dim

        self.base = base_model
        self.tokenizer = tokenizer
        if freeze_base:
            for param in self.base.parameters():
                param.requires_grad = False

        self.ple_tables = PLETables(self.vocab_size, ple_dim, self.num_layers)
        self.ple_gates = nn.ModuleList([
            PLEGate(self.d_model, ple_dim)
            for _ in range(self.num_layers)
        ])

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        ple_dim: int = 64,
        freeze_base: bool = True,
        torch_dtype=torch.float32,
        device: str = "cpu",
    ):
        print(f"Loading base model: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch_dtype
        ).to(device)

        ple_model = cls(base_model, tokenizer, ple_dim=ple_dim, freeze_base=freeze_base)
        ple_model = ple_model.to(device)

        base_params = sum(p.numel() for p in base_model.parameters())
        ple_table_params = sum(p.numel() for p in ple_model.ple_tables.parameters())
        ple_gate_params = sum(p.numel() for p in ple_model.ple_gates.parameters())
        trainable = sum(p.numel() for p in ple_model.parameters() if p.requires_grad)

        print(f"\n{'='*50}")
        print(f"MODEL SUMMARY")
        print(f"{'='*50}")
        print(f"Base model:      {base_params/1e6:>8.1f}M params (frozen={freeze_base})")
        print(f"PLE tables:      {ple_table_params/1e6:>8.1f}M params ({ple_model.num_layers} layers × {ple_model.vocab_size} vocab × {ple_dim} dim)")
        print(f"PLE gates:       {ple_gate_params/1e6:>8.1f}M params ({ple_model.num_layers} layers × 2 projections)")
        print(f"{'─'*50}")
        print(f"Total:           {(base_params+ple_table_params+ple_gate_params)/1e6:>8.1f}M params")
        print(f"Trainable:       {trainable/1e6:>8.1f}M params")
        print(f"{'─'*50}")
        print(f"VRAM savings at inference (PLE tables → disk):")
        print(f"  Before: {(base_params+ple_table_params+ple_gate_params)*4/1e9:.2f} GB (fp32)")
        print(f"  After:  {(base_params+ple_gate_params)*4/1e9:.2f} GB (fp32)")
        print(f"  PLE on disk: {ple_table_params*2/1e9:.3f} GB (fp16)")
        print(f"  Per-token SSD read: {ple_model.num_layers * ple_dim * 2 / 1024:.1f} KB")
        print(f"{'='*50}\n")

        return ple_model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ):
        device = input_ids.device

        hidden_states = self.base.model.embed_tokens(input_ids)

        batch_size, seq_len = input_ids.shape
        if attention_mask is None:
            attention_mask = torch.ones(batch_size, seq_len, device=device)

        causal_mask = self._make_causal_mask(attention_mask, hidden_states.dtype, device)

        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)

        position_embeddings = self.base.model.rotary_emb(hidden_states, position_ids)

        for layer_idx, layer in enumerate(self.base.model.layers):
            layer_out = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
            hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out

            ple_vec = self.ple_tables.lookup(input_ids, layer_idx)
            ple_contribution = self.ple_gates[layer_idx](hidden_states, ple_vec)
            hidden_states = hidden_states + ple_contribution

        hidden_states = self.base.model.norm(hidden_states)

        logits = self.base.lm_head(hidden_states)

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

    def _make_causal_mask(self, attention_mask, dtype, device):
        batch_size, seq_len = attention_mask.shape
        min_val = torch.finfo(dtype).min

        causal = torch.zeros((seq_len, seq_len), device=device, dtype=dtype)
        causal_mask_indices = torch.triu(
            torch.ones((seq_len, seq_len), device=device, dtype=torch.bool),
            diagonal=1,
        )
        causal = causal.masked_fill(causal_mask_indices, min_val)

        causal = causal.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1, -1).clone()

        pad_mask = (attention_mask == 0)[:, None, None, :]
        causal = causal.masked_fill(pad_mask, min_val)

        return causal

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def save_ple(self, directory: str):
        os.makedirs(directory, exist_ok=True)

        self.ple_tables.save_to_disk(os.path.join(directory, "tables"))

        gate_state = {f"gate_{i}": gate.state_dict()
                      for i, gate in enumerate(self.ple_gates)}
        torch.save(gate_state, os.path.join(directory, "gates.pt"))

        print(f"Saved PLE weights to {directory}")

    def load_ple(self, directory: str):
        gate_state = torch.load(os.path.join(directory, "gates.pt"), weights_only=True)
        for i, gate in enumerate(self.ple_gates):
            gate.load_state_dict(gate_state[f"gate_{i}"])

        table_dir = os.path.join(directory, "tables")
        for i, table in enumerate(self.ple_tables.tables):
            path = os.path.join(table_dir, f"layer_{i:02d}.bin")
            weights = np.fromfile(path, dtype=np.float16).reshape(self.vocab_size, self.ple_dim)
            table.weight.data = torch.from_numpy(weights.copy()).to(table.weight.dtype).to(table.weight.device)

        print(f"Loaded PLE weights from {directory}")


class DiskPLETables:
    def __init__(self, directory: str):
        meta = {}
        with open(os.path.join(directory, "meta.txt")) as f:
            for line in f:
                key, val = line.strip().split("=")
                meta[key] = val

        self.vocab_size = int(meta["vocab_size"])
        self.ple_dim = int(meta["ple_dim"])
        self.num_layers = int(meta["num_layers"])
        self.row_bytes = self.ple_dim * 2

        self.mmaps = []
        self.files = []
        for i in range(self.num_layers):
            path = os.path.join(directory, f"layer_{i:02d}.bin")
            f = open(path, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self.files.append(f)
            self.mmaps.append(mm)

    def lookup(self, token_id: int, layer_idx: int) -> torch.Tensor:
        offset = token_id * self.row_bytes
        raw = self.mmaps[layer_idx][offset : offset + self.row_bytes]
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
            out[i] = np.frombuffer(mm[offset:offset+row_bytes], dtype=np.float16)
        return torch.from_numpy(out).float().reshape(*token_ids.shape, ple_dim)

    def close(self):
        for mm in self.mmaps:
            mm.close()
        for f in self.files:
            f.close()


if __name__ == "__main__":
    print("Creating PLE model from SmolLM2-135M...")
    model = PLEModel.from_pretrained(
        "HuggingFaceTB/SmolLM2-135M",
        ple_dim=64,
        device="cpu"
    )

    tokens = model.tokenizer.encode("Hello world", return_tensors="pt")
    output = model(tokens)
    print(f"Logits shape: {output['logits'].shape}")
    print("Forward pass OK!")
