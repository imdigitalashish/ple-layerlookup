import torch
import time
import gc
import subprocess
import sys
import json
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from ple_model import PLEModel, DiskPLETables, PLEGate
import torch.nn as nn

MODEL_NAME = "HuggingFaceTB/SmolLM2-135M"
PLE_WEIGHTS = "ple_weights"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

PROMPTS = [
    "Hi, what is AI?",
    "The capital of France is",
    "Machine learning is",
    "Once upon a time, there was a",
    "The sun rises in the",
]


def get_vram_mb():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1e6
    if torch.backends.mps.is_available():
        return torch.mps.current_allocated_memory() / 1e6
    return 0.0


def reset_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


@torch.no_grad()
def run_base():
    reset_vram()
    v0 = get_vram_mb()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to(DEVICE)
    model.eval()
    _ = model(torch.tensor([[1, 2, 3]], device=DEVICE))
    v_loaded = get_vram_mb()

    results = []
    peak = v_loaded
    for prompt in PROMPTS:
        ids = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)
        plen = ids.size(1)
        t0 = time.time()
        for _ in range(50):
            logits = model(ids).logits[:, -1, :]
            nid = logits.argmax(-1, keepdim=True)
            ids = torch.cat([ids, nid], dim=1)
            if nid.item() == tokenizer.eos_token_id:
                break
        dt = time.time() - t0
        peak = max(peak, get_vram_mb())
        results.append([prompt, tokenizer.decode(ids[0, plen:], skip_special_tokens=True), dt])
    return {"vram_model": v_loaded - v0, "vram_peak": peak, "results": results}


@torch.no_grad()
def run_ple_vram():
    reset_vram()
    v0 = get_vram_mb()
    model = PLEModel.from_pretrained(MODEL_NAME, ple_dim=64, device=DEVICE)
    model.load_ple(PLE_WEIGHTS)
    model.eval()
    tokenizer = model.tokenizer
    _ = model(torch.tensor([[1, 2, 3]], device=DEVICE))
    v_loaded = get_vram_mb()

    results = []
    peak = v_loaded
    for prompt in PROMPTS:
        ids = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)
        plen = ids.size(1)
        t0 = time.time()
        for _ in range(50):
            logits = model(input_ids=ids)["logits"][:, -1, :]
            nid = logits.argmax(-1, keepdim=True)
            ids = torch.cat([ids, nid], dim=1)
            if nid.item() == tokenizer.eos_token_id:
                break
        dt = time.time() - t0
        peak = max(peak, get_vram_mb())
        results.append([prompt, tokenizer.decode(ids[0, plen:], skip_special_tokens=True), dt])
    return {"vram_model": v_loaded - v0, "vram_peak": peak, "results": results}


@torch.no_grad()
def run_ple_disk():
    reset_vram()
    v0 = get_vram_mb()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to(DEVICE)
    base.eval()

    num_layers = base.config.num_hidden_layers
    d_model = base.config.hidden_size
    ple_dim = 64

    gates = nn.ModuleList([PLEGate(d_model, ple_dim) for _ in range(num_layers)]).to(DEVICE)
    gate_state = torch.load(os.path.join(PLE_WEIGHTS, "gates.pt"), weights_only=True)
    for i, g in enumerate(gates):
        g.load_state_dict(gate_state[f"gate_{i}"])
    gates.eval()

    disk_tables = DiskPLETables(os.path.join(PLE_WEIGHTS, "tables"))

    _ = base(torch.tensor([[1, 2, 3]], device=DEVICE))
    v_loaded = get_vram_mb()

    @torch.no_grad()
    def disk_forward(input_ids):
        hidden = base.model.embed_tokens(input_ids)
        bsz, seq_len = input_ids.shape
        position_ids = torch.arange(seq_len, device=DEVICE).unsqueeze(0)
        pos_emb = base.model.rotary_emb(hidden, position_ids)

        dtype = hidden.dtype
        min_val = torch.finfo(dtype).min
        causal = torch.zeros((seq_len, seq_len), dtype=dtype, device=DEVICE)
        tri = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=DEVICE), diagonal=1)
        causal = causal.masked_fill(tri, min_val)
        causal = causal.unsqueeze(0).unsqueeze(0).expand(bsz, 1, -1, -1)

        ids_cpu = input_ids.cpu()
        for i, layer in enumerate(base.model.layers):
            out = layer(hidden, attention_mask=causal, position_ids=position_ids, position_embeddings=pos_emb)
            hidden = out[0] if isinstance(out, tuple) else out
            ple_vec = disk_tables.lookup_batch(ids_cpu, i).to(DEVICE)
            hidden = hidden + gates[i](hidden, ple_vec)

        hidden = base.model.norm(hidden)
        return base.lm_head(hidden)

    results = []
    peak = v_loaded
    total_ssd_bytes = 0
    for prompt in PROMPTS:
        ids = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)
        plen = ids.size(1)
        t0 = time.time()
        for _ in range(50):
            logits = disk_forward(ids)[:, -1, :]
            nid = logits.argmax(-1, keepdim=True)
            ids = torch.cat([ids, nid], dim=1)
            total_ssd_bytes += num_layers * ids.size(1) * ple_dim * 2
            if nid.item() == tokenizer.eos_token_id:
                break
        dt = time.time() - t0
        peak = max(peak, get_vram_mb())
        results.append([prompt, tokenizer.decode(ids[0, plen:], skip_special_tokens=True), dt])

    disk_tables.close()
    return {"vram_model": v_loaded - v0, "vram_peak": peak, "results": results, "ssd_bytes": total_ssd_bytes}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "driver"

    if mode == "base":
        print("RESULT:" + json.dumps(run_base())); return
    if mode == "ple_vram":
        print("RESULT:" + json.dumps(run_ple_vram())); return
    if mode == "ple_disk":
        print("RESULT:" + json.dumps(run_ple_disk())); return

    print(f"Device: {DEVICE}\n")

    def run_subprocess(mode_name):
        print(f"  Running {mode_name} in isolated subprocess...")
        p = subprocess.run([sys.executable, __file__, mode_name], capture_output=True, text=True)
        for line in p.stdout.split("\n"):
            if line.startswith("RESULT:"):
                return json.loads(line[len("RESULT:"):])
        print("FAILED. stdout/stderr:")
        print(p.stdout[-1500:]); print(p.stderr[-1500:])
        sys.exit(1)

    base = run_subprocess("base")
    ple_vram = run_subprocess("ple_vram")
    ple_disk = run_subprocess("ple_disk")

    print("\n" + "=" * 74)
    print("GENERATION OUTPUTS (greedy, 50 new tokens)")
    print("=" * 74)
    for i, prompt in enumerate(PROMPTS):
        print(f"\n>>> {prompt!r}")
        print(f"\n  [BASE      {base['results'][i][2]:5.2f}s]")
        print(f"  {prompt}{base['results'][i][1]}")
        print(f"\n  [PLE-VRAM  {ple_vram['results'][i][2]:5.2f}s]")
        print(f"  {prompt}{ple_vram['results'][i][1]}")
        print(f"\n  [PLE-DISK  {ple_disk['results'][i][2]:5.2f}s]")
        print(f"  {prompt}{ple_disk['results'][i][1]}")
        print("-" * 74)

    base_t = sum(r[2] for r in base["results"])
    vram_t = sum(r[2] for r in ple_vram["results"])
    disk_t = sum(r[2] for r in ple_disk["results"])

    print("\n" + "=" * 74)
    print("VRAM USAGE (measured on MPS, fp32)")
    print("=" * 74)
    print(f"\n{'Configuration':<30} {'VRAM (MB)':>12} {'vs Base':>12} {'Gen time':>12}")
    print("-" * 70)
    print(f"{'BASE (no PLE)':<30} {base['vram_model']:>12.1f} {'—':>12} {base_t:>10.2f}s")
    print(f"{'PLE (tables in VRAM)':<30} {ple_vram['vram_model']:>12.1f} "
          f"{ple_vram['vram_model']-base['vram_model']:>+11.1f} {vram_t:>10.2f}s")
    print(f"{'PLE (tables on DISK) ⭐':<30} {ple_disk['vram_model']:>12.1f} "
          f"{ple_disk['vram_model']-base['vram_model']:>+11.1f} {disk_t:>10.2f}s")
    print("-" * 70)

    print("\n" + "=" * 74)
    print("THE VRAM REDUCTION")
    print("=" * 74)
    saved = ple_vram['vram_model'] - ple_disk['vram_model']
    pct = saved / ple_vram['vram_model'] * 100
    print(f"\n  PLE-in-VRAM:      {ple_vram['vram_model']:>7.1f} MB")
    print(f"  PLE-on-DISK:      {ple_disk['vram_model']:>7.1f} MB  ⭐ {saved:.0f} MB saved ({pct:.0f}%)")
    print(f"  Base (reference): {base['vram_model']:>7.1f} MB")
    print()
    print(f"  Disk-backed PLE runs at NEAR-BASE VRAM (+{ple_disk['vram_model']-base['vram_model']:.1f} MB for gates)")
    print(f"  While carrying +94.4M parameters worth of per-layer knowledge ON DISK.")
    print()
    print(f"  Disk storage used: ~189 MB (PLE tables, fp16)")
    print(f"  SSD data streamed during all 5 generations: {ple_disk['ssd_bytes']/1e6:.1f} MB")
    print(f"  Per-token SSD read: 30 layers × 64 dims × 2 bytes = 3.8 KB")
    print()


if __name__ == "__main__":
    main()
