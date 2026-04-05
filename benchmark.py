import argparse
import time
import math
import os
import sys
import torch
import torch.nn as nn
import psutil
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from torch.utils.data import DataLoader

from ple_model import PLEModel, DiskPLETables, PLEGate
import torch.nn.functional as F


def get_memory_mb():
    process = psutil.Process()
    return process.memory_info().rss / 1e6


def get_gpu_memory_mb():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1e6
    if torch.backends.mps.is_available():
        return torch.mps.current_allocated_memory() / 1e6
    return 0


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def count_params(model, trainable_only=False):
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    return sum(p.numel() for p in model.parameters()) / 1e6


def prepare_eval_data(tokenizer, num_samples=200, seq_length=256):
    print("Loading WikiText-103 validation set...")
    dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="validation")

    all_ids = []
    for text in dataset["text"]:
        if text.strip():
            ids = tokenizer.encode(text, add_special_tokens=False)
            all_ids.extend(ids)

    chunks = []
    for i in range(0, min(len(all_ids), num_samples * seq_length), seq_length):
        chunk = all_ids[i : i + seq_length]
        if len(chunk) == seq_length:
            chunks.append(torch.tensor(chunk))

    chunks = chunks[:num_samples]
    print(f"  Prepared {len(chunks)} eval sequences of length {seq_length}")
    return chunks


def benchmark_base(model_name, eval_data, device):
    print("\n" + "="*60)
    print("BENCHMARK 1: Base Model (no PLE)")
    print("="*60)

    mem_before = get_memory_mb()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()

    mem_after = get_memory_mb()
    gpu_mem = get_gpu_memory_mb()

    print(f"  Parameters:    {count_params(model):.1f}M")
    print(f"  CPU memory:    {mem_after - mem_before:.0f} MB")
    if torch.cuda.is_available():
        print(f"  GPU memory:    {gpu_mem:.0f} MB")

    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0
    total_tokens = 0
    t_start = time.time()

    with torch.no_grad():
        for chunk in eval_data:
            input_ids = chunk.unsqueeze(0).to(device)
            outputs = model(input_ids=input_ids)
            logits = outputs.logits[:, :-1, :]
            labels = input_ids[:, 1:]

            loss = loss_fn(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
            total_loss += loss.item() * labels.numel()
            total_tokens += labels.numel()

    elapsed = time.time() - t_start
    avg_loss = total_loss / total_tokens
    ppl = math.exp(avg_loss)

    print(f"  Perplexity:    {ppl:.2f}")
    print(f"  Avg loss:      {avg_loss:.4f}")
    print(f"  Eval time:     {elapsed:.1f}s ({total_tokens/elapsed:.0f} tok/s)")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"ppl": ppl, "loss": avg_loss, "mem_cpu": mem_after - mem_before,
            "mem_gpu": gpu_mem, "time": elapsed, "params": count_params(model) if 'model' in dir() else 0}


def benchmark_ple_vram(model_name, eval_data, device, ple_weights=None, ple_dim=64):
    print("\n" + "="*60)
    print("BENCHMARK 2: PLE in VRAM (all tables loaded)")
    print("="*60)

    mem_before = get_memory_mb()

    model = PLEModel.from_pretrained(model_name, ple_dim=ple_dim, device=device)

    if ple_weights and os.path.exists(ple_weights):
        model.load_ple(ple_weights)
        print(f"  Loaded trained PLE weights from {ple_weights}")
    else:
        print(f"  Using UNTRAINED PLE (random init)")

    model.eval()
    mem_after = get_memory_mb()
    gpu_mem = get_gpu_memory_mb()

    total_params = count_params(model)
    ple_table_params = count_params(model.ple_tables)
    ple_gate_params = count_params(model.ple_gates)

    print(f"  Total params:  {total_params:.1f}M")
    print(f"    PLE tables:  {ple_table_params:.1f}M")
    print(f"    PLE gates:   {ple_gate_params:.1f}M")
    print(f"  CPU memory:    {mem_after - mem_before:.0f} MB")
    if torch.cuda.is_available():
        print(f"  GPU memory:    {gpu_mem:.0f} MB")

    total_loss = 0
    total_tokens = 0
    t_start = time.time()

    with torch.no_grad():
        for chunk in eval_data:
            input_ids = chunk.unsqueeze(0).to(device)
            output = model(input_ids=input_ids, labels=input_ids)

            num_tokens = input_ids.size(1) - 1
            total_loss += output["loss"].item() * num_tokens
            total_tokens += num_tokens

    elapsed = time.time() - t_start
    avg_loss = total_loss / total_tokens
    ppl = math.exp(avg_loss)

    print(f"  Perplexity:    {ppl:.2f}")
    print(f"  Avg loss:      {avg_loss:.4f}")
    print(f"  Eval time:     {elapsed:.1f}s ({total_tokens/elapsed:.0f} tok/s)")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"ppl": ppl, "loss": avg_loss, "mem_cpu": mem_after - mem_before,
            "mem_gpu": gpu_mem, "time": elapsed}


def benchmark_ple_disk(model_name, eval_data, device, ple_weights, ple_dim=64):
    print("\n" + "="*60)
    print("BENCHMARK 3: PLE on Disk (memory-mapped from SSD)")
    print("="*60)

    table_dir = os.path.join(ple_weights, "tables")
    if not os.path.exists(table_dir):
        print("  ⚠ No PLE tables on disk. Run training first or use benchmark 2.")
        return None

    mem_before = get_memory_mb()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    base_model.eval()

    num_layers = base_model.config.num_hidden_layers
    d_model = base_model.config.hidden_size

    gates = nn.ModuleList([PLEGate(d_model, ple_dim) for _ in range(num_layers)]).to(device)

    gate_state = torch.load(os.path.join(ple_weights, "gates.pt"), weights_only=True)
    for i, gate in enumerate(gates):
        gate.load_state_dict(gate_state[f"gate_{i}"])
    gates.eval()

    disk_tables = DiskPLETables(table_dir)

    mem_after = get_memory_mb()
    gpu_mem = get_gpu_memory_mb()

    print(f"  Base params in VRAM:  {count_params(base_model):.1f}M")
    print(f"  Gate params in VRAM:  {count_params(gates):.2f}M")
    print(f"  PLE tables:           ON DISK (memory-mapped)")
    print(f"  CPU memory:           {mem_after - mem_before:.0f} MB")
    if torch.cuda.is_available():
        print(f"  GPU memory:           {gpu_mem:.0f} MB (no PLE tables!)")

    total_loss = 0
    total_tokens = 0
    total_ssd_reads = 0
    total_ssd_bytes = 0
    t_start = time.time()

    with torch.no_grad():
        for chunk in eval_data:
            input_ids = chunk.unsqueeze(0).to(device)
            batch_size, seq_len = input_ids.shape

            hidden = base_model.model.embed_tokens(input_ids)

            position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
            position_embeddings = base_model.model.rotary_emb(hidden, position_ids)

            for i, layer in enumerate(base_model.model.layers):
                layer_out = layer(
                    hidden,
                    attention_mask=None,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                )
                hidden = layer_out[0] if isinstance(layer_out, tuple) else layer_out

                ple_vec = disk_tables.lookup_batch(input_ids.cpu(), i).to(device)
                ple_out = gates[i](hidden, ple_vec)
                hidden = hidden + ple_out

                total_ssd_reads += seq_len
                total_ssd_bytes += seq_len * ple_dim * 2

            hidden = base_model.model.norm(hidden)
            logits = base_model.lm_head(hidden)

            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()

            loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
            )

            num_tokens = seq_len - 1
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    elapsed = time.time() - t_start
    avg_loss = total_loss / total_tokens
    ppl = math.exp(avg_loss)

    print(f"  Perplexity:           {ppl:.2f}")
    print(f"  Avg loss:             {avg_loss:.4f}")
    print(f"  Eval time:            {elapsed:.1f}s ({total_tokens/elapsed:.0f} tok/s)")
    print(f"  Total SSD reads:      {total_ssd_reads:,}")
    print(f"  Total SSD data:       {total_ssd_bytes/1e6:.1f} MB")
    print(f"  Avg per token:        {total_ssd_bytes/total_tokens:.0f} bytes")

    disk_tables.close()
    del base_model, gates
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"ppl": ppl, "loss": avg_loss, "mem_cpu": mem_after - mem_before,
            "mem_gpu": gpu_mem, "time": elapsed}


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    eval_data = prepare_eval_data(
        tokenizer,
        num_samples=args.num_samples,
        seq_length=args.seq_length
    )

    results = {}

    results["base"] = benchmark_base(args.model_name, eval_data, device)

    results["ple_vram"] = benchmark_ple_vram(
        args.model_name, eval_data, device,
        ple_weights=args.ple_weights, ple_dim=args.ple_dim
    )

    if args.ple_weights and os.path.exists(os.path.join(args.ple_weights, "tables")):
        results["ple_disk"] = benchmark_ple_disk(
            args.model_name, eval_data, device,
            ple_weights=args.ple_weights, ple_dim=args.ple_dim
        )

    print("\n" + "="*60)
    print("FINAL COMPARISON")
    print("="*60)

    print(f"\n{'Method':<25} {'PPL':>8} {'Loss':>8} {'CPU MB':>8} {'GPU MB':>8} {'Time':>8}")
    print("─" * 75)

    for name, r in results.items():
        if r:
            label = {
                "base": "Base (no PLE)",
                "ple_vram": "PLE in VRAM",
                "ple_disk": "PLE on Disk",
            }[name]
            print(f"{label:<25} {r['ppl']:>8.2f} {r['loss']:>8.4f} {r['mem_cpu']:>8.0f} {r['mem_gpu']:>8.0f} {r['time']:>7.1f}s")

    print("─" * 75)

    if "ple_disk" in results and results["ple_disk"]:
        base_mem = results["base"]["mem_cpu"]
        disk_mem = results["ple_disk"]["mem_cpu"]
        saved = base_mem - disk_mem if disk_mem < base_mem else 0
        print(f"\n  Memory saved by disk-backed PLE: ~{saved:.0f} MB")
        print(f"  That's {saved/base_mem*100:.0f}% less memory for {results['ple_disk']['ppl']:.1f} PPL vs {results['base']['ppl']:.1f} PPL")

    if results["ple_vram"]["ppl"] < results["base"]["ppl"]:
        improvement = results["base"]["ppl"] - results["ple_vram"]["ppl"]
        print(f"\n  PLE improved perplexity by {improvement:.2f} ({improvement/results['base']['ppl']*100:.1f}%)")
    else:
        print(f"\n  Note: PLE hasn't improved perplexity yet.")
        print(f"  This is expected if using untrained PLE weights.")
        print(f"  Run train_ple.py first, then benchmark with --ple_weights")

    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark PLE retrofit")
    parser.add_argument("--model_name", type=str, default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--ple_dim", type=int, default=64)
    parser.add_argument("--ple_weights", type=str, default=None,
                        help="Path to trained PLE weights")
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--seq_length", type=int, default=256)

    args = parser.parse_args()
    main(args)
