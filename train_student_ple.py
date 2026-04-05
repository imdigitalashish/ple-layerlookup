
import argparse
import math
import os
import time
from typing import Optional

import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM

from student_ple_model import (
    StudentCausalLM,
    StudentPLECausalLM,
    StudentLoRACausalLM,
    count_params,
    estimate_lora_rank_for_budget,
)
from transformers import AutoConfig


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=256):
        self.max_length = max_length
        all_ids = []
        print("Tokenizing dataset...")
        for text in texts:
            if text and text.strip():
                ids = tokenizer.encode(text, add_special_tokens=False)
                all_ids.extend(ids)
        self.chunks = []
        for i in range(0, len(all_ids) - max_length, max_length):
            self.chunks.append(all_ids[i:i + max_length])
        print(f"Created {len(self.chunks)} chunks of length {max_length}")
        print(f"Total tokens: {len(all_ids):,}")

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        ids = torch.tensor(self.chunks[idx], dtype=torch.long)
        return {"input_ids": ids, "labels": ids}


@torch.no_grad()
def evaluate_lm(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        out = model(input_ids=input_ids, labels=labels)
        num_tokens = (labels[:, 1:] != -100).sum().item()
        total_loss += out["loss"].item() * num_tokens
        total_tokens += num_tokens
    avg_loss = total_loss / total_tokens
    return avg_loss, math.exp(avg_loss)


@torch.no_grad()
def evaluate_teacher(teacher, loader, device):
    teacher.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        logits = teacher(input_ids=input_ids).logits
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        num_tokens = shift_labels.numel()
        total_loss += loss.item() * num_tokens
        total_tokens += num_tokens
    avg_loss = total_loss / total_tokens
    return avg_loss, math.exp(avg_loss)


def distillation_loss(student_logits, teacher_logits, labels, alpha_ce=0.5, alpha_kl=0.5, temperature=2.0):
    shift_student = student_logits[..., :-1, :].contiguous()
    shift_teacher = teacher_logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()

    ce = F.cross_entropy(
        shift_student.view(-1, shift_student.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )

    s = shift_student / temperature
    t = shift_teacher / temperature
    kl = F.kl_div(
        F.log_softmax(s, dim=-1),
        F.softmax(t, dim=-1),
        reduction="batchmean",
    ) * (temperature ** 2)

    total = alpha_ce * ce + alpha_kl * kl
    return total, ce.detach(), kl.detach()


def build_model(args, device):
    if args.mode == "dense_student":
        model = StudentCausalLM.from_teacher(
            args.teacher_name,
            student_intermediate_size=args.student_intermediate_size,
            device=device,
            dtype=torch.float32,
        )
    elif args.mode == "student_ple":
        model = StudentPLECausalLM.from_teacher(
            args.teacher_name,
            student_intermediate_size=args.student_intermediate_size,
            ple_dim=args.ple_dim,
            freeze_backbone=args.freeze_backbone,
            device=device,
            dtype=torch.float32,
        )
    elif args.mode == "student_lora":
        targets = args.lora_targets.split(",") if args.lora_targets else None
        rank = args.lora_rank
        if args.lora_match_budget is not None:
            tcfg = AutoConfig.from_pretrained(args.teacher_name)
            use_targets = targets or list(StudentLoRACausalLM.DEFAULT_TARGETS)
            rank = estimate_lora_rank_for_budget(
                tcfg, args.student_intermediate_size, use_targets, args.lora_match_budget,
            )
            print(f"Matched LoRA rank to budget {args.lora_match_budget:,}: rank={rank}")
        model = StudentLoRACausalLM.from_teacher(
            args.teacher_name,
            student_intermediate_size=args.student_intermediate_size,
            lora_rank=rank,
            lora_targets=targets,
            lora_alpha=args.lora_alpha,
            device=device,
            dtype=torch.float32,
        )
    else:
        raise ValueError(args.mode)
    return model.to(device)


def save_model(model, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    model.save(output_dir)


def main(args):
    device = get_device()
    print(f"Device: {device}")

    model = build_model(args, device)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher_name, dtype=torch.float32).to(device)
    teacher.eval()

    print("\nMODEL SUMMARY")
    print("=" * 60)
    print(f"Mode:                 {args.mode}")
    print(f"Teacher:              {args.teacher_name}")
    print(f"Student FFN width:    {args.student_intermediate_size}")
    if args.mode == "student_ple":
        print(f"PLE dim:              {args.ple_dim}")
        print(f"Freeze backbone:      {args.freeze_backbone}")
    if args.mode == "student_lora":
        print(f"LoRA rank:            {model.lora_rank}")
        print(f"LoRA alpha:           {model.lora_alpha}")
        print(f"LoRA targets:         {model.lora_targets}")
    print(f"Teacher params:       {count_params(teacher)/1e6:.1f}M")
    print(f"Student params:       {count_params(model)/1e6:.1f}M")
    print(f"Trainable params:     {count_params(model, trainable_only=True)/1e6:.1f}M")
    print("=" * 60)

    print(f"\nLoading dataset: {args.dataset}")
    if args.dataset == "wikitext":
        ds = load_dataset("wikitext", "wikitext-103-raw-v1")
        train_texts = ds["train"]["text"]
        val_texts = ds["validation"]["text"]
    else:
        ds = load_dataset(args.dataset)
        train_texts = ds["train"]["text"]
        val_texts = ds["validation"]["text"]

    if args.max_train_samples:
        train_texts = train_texts[:args.max_train_samples]
    if args.max_eval_samples:
        val_texts = val_texts[:args.max_eval_samples]

    tokenizer = model.tokenizer
    train_dataset = TextDataset(train_texts, tokenizer, max_length=args.seq_length)
    val_dataset = TextDataset(val_texts, tokenizer, max_length=args.seq_length)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, drop_last=True)

    print("\nBASELINES")
    print("=" * 60)
    teacher_loss, teacher_ppl = evaluate_teacher(teacher, val_loader, device)
    print(f"Teacher/base PPL:     {teacher_ppl:.2f}")
    student0_loss, student0_ppl = evaluate_lm(model, val_loader, device)
    print(f"Student init PPL:     {student0_ppl:.2f}")
    print("=" * 60)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = min(100, max(1, total_steps // 10))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_ppl = float("inf")
    log_interval = max(1, len(train_loader) // 10)
    global_step = 0

    print("\nTRAINING")
    print("=" * 60)
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        epoch_tokens = 0
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            with torch.no_grad():
                teacher_logits = teacher(input_ids=input_ids).logits

            student_logits = model(input_ids=input_ids)["logits"]
            loss, ce, kl = distillation_loss(
                student_logits,
                teacher_logits,
                labels,
                alpha_ce=args.alpha_ce,
                alpha_kl=args.alpha_kl,
                temperature=args.temperature,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            num_tokens = labels[:, 1:].numel()
            epoch_loss += loss.item() * num_tokens
            epoch_tokens += num_tokens
            global_step += 1

            if (step + 1) % log_interval == 0:
                avg = epoch_loss / epoch_tokens
                toks_per_sec = epoch_tokens / max(1e-6, (time.time() - t0))
                print(
                    f"Epoch {epoch+1}/{args.epochs} | Step {step+1}/{len(train_loader)} | "
                    f"Loss {avg:.4f} | PPL {math.exp(avg):.2f} | CE {ce.item():.4f} | KL {kl.item():.4f} | "
                    f"LR {scheduler.get_last_lr()[0]:.2e} | {toks_per_sec:.0f} tok/s"
                )

        train_avg = epoch_loss / epoch_tokens
        val_loss, val_ppl = evaluate_lm(model, val_loader, device)
        elapsed = time.time() - t0

        print("-" * 60)
        print(f"Epoch {epoch+1} complete in {elapsed:.0f}s")
        print(f"Train PPL: {math.exp(train_avg):.2f}")
        print(f"Val   PPL: {val_ppl:.2f}")
        print(f"Base  PPL: {teacher_ppl:.2f}")
        print(f"Gap to base: {val_ppl - teacher_ppl:+.2f}")
        print("-" * 60)

        if val_ppl < best_ppl:
            best_ppl = val_ppl
            save_model(model, args.output_dir)
            print(f"✓ Saved best checkpoint to {args.output_dir}")

    print("\nFINAL")
    print("=" * 60)
    print(f"Best student PPL:     {best_ppl:.2f}")
    print(f"Teacher/base PPL:     {teacher_ppl:.2f}")
    print(f"Output dir:           {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher_name", type=str, default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--mode", type=str, choices=["dense_student", "student_ple", "student_lora"], default="student_ple")
    parser.add_argument("--student_intermediate_size", type=int, required=True)
    parser.add_argument("--ple_dim", type=int, default=64)
    parser.add_argument("--freeze_backbone", action="store_true")
    parser.add_argument("--lora_rank", type=int, default=16, help="LoRA rank (ignored if --lora_match_budget is set)")
    parser.add_argument("--lora_alpha", type=float, default=None, help="LoRA alpha (defaults to rank)")
    parser.add_argument("--lora_targets", type=str, default=None,
                        help="Comma-separated module names. Default: gate_proj,up_proj,down_proj")
    parser.add_argument("--lora_match_budget", type=int, default=None,
                        help="If set, pick LoRA rank to match this many trainable params")
    parser.add_argument("--dataset", type=str, default="wikitext")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_length", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--alpha_ce", type=float, default=0.5)
    parser.add_argument("--alpha_kl", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()
    main(args)
