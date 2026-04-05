
import argparse
import math
import os
import time

import psutil
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from student_ple_model import (
    StudentCausalLM,
    StudentPLECausalLM,
    StudentPLEDiskRunner,
    StudentLoRACausalLM,
    MergedStudentRunner,
    count_params,
)


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_cpu_mb():
    return psutil.Process().memory_info().rss / 1e6


def get_gpu_mb():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1e6
    if torch.backends.mps.is_available():
        return torch.mps.current_allocated_memory() / 1e6
    return 0.0


def prepare_eval_data(tokenizer, num_samples=100, seq_length=128):
    print("Loading WikiText validation set...")
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="validation")
    all_ids = []
    for text in ds["text"]:
        if text.strip():
            all_ids.extend(tokenizer.encode(text, add_special_tokens=False))
    chunks = []
    for i in range(0, min(len(all_ids), num_samples * seq_length), seq_length):
        chunk = all_ids[i:i + seq_length]
        if len(chunk) == seq_length:
            chunks.append(torch.tensor(chunk))
    print(f"Prepared {len(chunks)} sequences of length {seq_length}")
    return chunks


@torch.no_grad()
def evaluate_model_forward(model, eval_data, device):
    total_loss = 0.0
    total_tokens = 0
    t0 = time.time()
    for chunk in eval_data:
        input_ids = chunk.unsqueeze(0).to(device)
        out = model(input_ids=input_ids, labels=input_ids)
        num_tokens = input_ids.size(1) - 1
        total_loss += out["loss"].item() * num_tokens
        total_tokens += num_tokens
    elapsed = time.time() - t0
    avg_loss = total_loss / total_tokens
    return {
        "loss": avg_loss,
        "ppl": math.exp(avg_loss),
        "time": elapsed,
        "tok_s": total_tokens / elapsed,
    }


def bench_base(model_name, eval_data, device):
    print("\n" + "=" * 60)
    print("BASE DENSE MODEL")
    print("=" * 60)
    cpu0, gpu0 = get_cpu_mb(), get_gpu_mb()
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(device)
    model.eval()
    cpu1, gpu1 = get_cpu_mb(), get_gpu_mb()

    @torch.no_grad()
    def forward(input_ids=None, labels=None):
        out = model(input_ids=input_ids)
        logits = out.logits
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        return {"loss": loss, "logits": logits}

    params_m = count_params(model) / 1e6
    stats = evaluate_model_forward(forward, eval_data, device)
    stats.update({
        "params_m": params_m,
        "weight_mb": params_m * 4,
        "cpu_mb": cpu1 - cpu0,
        "gpu_mb": gpu1 - gpu0,
    })
    print(stats)
    return stats


def bench_dense_student(path, eval_data, device):
    print("\n" + "=" * 60)
    print("DENSE STUDENT")
    print("=" * 60)
    cpu0, gpu0 = get_cpu_mb(), get_gpu_mb()
    model = StudentCausalLM.load(path, device=device)
    model.eval()
    cpu1, gpu1 = get_cpu_mb(), get_gpu_mb()
    params_m = count_params(model.base) / 1e6
    stats = evaluate_model_forward(model, eval_data, device)
    stats.update({
        "params_m": params_m,
        "weight_mb": params_m * 4,
        "cpu_mb": cpu1 - cpu0,
        "gpu_mb": gpu1 - gpu0,
    })
    print(stats)
    return stats


def bench_lora_merged(path, eval_data, device):
    print("\n" + "=" * 60)
    print("STUDENT + LoRA (MERGED INTO DENSE BACKBONE)")
    print("=" * 60)
    cpu0, gpu0 = get_cpu_mb(), get_gpu_mb()
    model = MergedStudentRunner(path, device=device)
    model.eval()
    cpu1, gpu1 = get_cpu_mb(), get_gpu_mb()
    params_m = count_params(model.base) / 1e6
    stats = evaluate_model_forward(model, eval_data, device)
    stats.update({
        "params_m": params_m,
        "weight_mb": params_m * 4,
        "cpu_mb": cpu1 - cpu0,
        "gpu_mb": gpu1 - gpu0,
    })
    print(stats)
    return stats


def bench_student_ple_disk(path, eval_data, device):
    print("\n" + "=" * 60)
    print("STUDENT + PLE (TABLES ON DISK)")
    print("=" * 60)
    cpu0, gpu0 = get_cpu_mb(), get_gpu_mb()
    model = StudentPLEDiskRunner(path, device=device)
    model.eval()
    cpu1, gpu1 = get_cpu_mb(), get_gpu_mb()
    params_m = count_params(model.base) / 1e6 + count_params(model.gates) / 1e6
    stats = evaluate_model_forward(model, eval_data, device)
    stats.update({
        "params_m": params_m,
        "weight_mb": params_m * 4,
        "cpu_mb": cpu1 - cpu0,
        "gpu_mb": gpu1 - gpu0,
    })
    print(stats)
    model.close()
    return stats


def main(args):
    device = get_device()
    print(f"Device: {device}")
    tok = AutoTokenizer.from_pretrained(args.base_model)
    eval_data = prepare_eval_data(tok, num_samples=args.num_samples, seq_length=args.seq_length)

    base = bench_base(args.base_model, eval_data, device)
    dense = bench_dense_student(args.dense_student, eval_data, device)
    ple_disk = bench_student_ple_disk(args.student_ple, eval_data, device)
    lora_merged = None
    if args.student_lora:
        lora_merged = bench_lora_merged(args.student_lora, eval_data, device)

    print("\n" + "=" * 72)
    print("FINAL COMPARISON")
    print("=" * 72)
    print(f"\n{'Method':<32} {'PPL':>8} {'Wt MB':>10} {'Disk MB':>10} {'Time':>8}")
    print("-" * 76)
    print(f"{'Base dense':<32} {base['ppl']:>8.2f} {base['weight_mb']:>10.1f} {'0':>10} {base['time']:>7.2f}s")
    print(f"{'Dense student':<32} {dense['ppl']:>8.2f} {dense['weight_mb']:>10.1f} {'0':>10} {dense['time']:>7.2f}s")
    if lora_merged is not None:
        print(f"{'Dense student + LoRA (merged)':<32} {lora_merged['ppl']:>8.2f} {lora_merged['weight_mb']:>10.1f} {'0':>10} {lora_merged['time']:>7.2f}s")
    print(f"{'Dense student + PLE-disk':<32} {ple_disk['ppl']:>8.2f} {ple_disk['weight_mb']:>10.1f} {'~189':>10} {ple_disk['time']:>7.2f}s")
    print("-" * 76)

    print("\nKey question:")
    print(f"  Does student+PLE beat dense student quality?     {'YES' if ple_disk['ppl'] < dense['ppl'] else 'NO'}")
    print(f"  Is student+PLE below base weight VRAM?           {'YES' if ple_disk['weight_mb'] < base['weight_mb'] else 'NO'}")
    print(f"  Weight VRAM saved vs base:                       {base['weight_mb'] - ple_disk['weight_mb']:+.1f} MB")
    print(f"  Quality gap vs base:                             {ple_disk['ppl'] - base['ppl']:+.2f} PPL")
    if lora_merged is not None:
        print(f"  PLE beats LoRA-merged?                           {'YES' if ple_disk['ppl'] < lora_merged['ppl'] else 'NO'}")
        print(f"  PPL: PLE = {ple_disk['ppl']:.2f}   LoRA-merged = {lora_merged['ppl']:.2f}   (Δ = {ple_disk['ppl']-lora_merged['ppl']:+.2f})")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base_model', type=str, default='HuggingFaceTB/SmolLM2-135M')
    p.add_argument('--dense_student', type=str, required=True)
    p.add_argument('--student_ple', type=str, required=True)
    p.add_argument('--student_lora', type=str, default=None,
                   help='Optional LoRA student checkpoint directory (will use backbone_merged/)')
    p.add_argument('--num_samples', type=int, default=50)
    p.add_argument('--seq_length', type=int, default=128)
    args = p.parse_args()
    main(args)
