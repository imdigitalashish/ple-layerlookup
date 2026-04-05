import argparse
import time
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import AutoTokenizer
from ple_model import PLEModel


class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=256):
        self.tokenizer = tokenizer
        self.max_length = max_length

        print("Tokenizing dataset...")
        all_ids = []
        for text in texts:
            if text.strip():
                ids = tokenizer.encode(text, add_special_tokens=False)
                all_ids.extend(ids)

        self.chunks = []
        for i in range(0, len(all_ids) - max_length, max_length):
            self.chunks.append(all_ids[i : i + max_length])

        print(f"Created {len(self.chunks)} chunks of length {max_length}")
        print(f"Total tokens: {len(all_ids):,}")

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        ids = torch.tensor(self.chunks[idx], dtype=torch.long)
        return {"input_ids": ids, "labels": ids}


def evaluate(model, eval_loader, device):
    model.eval()
    total_loss = 0
    total_tokens = 0

    with torch.no_grad():
        for batch in eval_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            output = model(input_ids=input_ids, labels=labels)

            num_tokens = (labels[:, 1:] != -100).sum().item()
            total_loss += output["loss"].item() * num_tokens
            total_tokens += num_tokens

    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity


def evaluate_base_model(base_model, tokenizer, eval_loader, device):
    base_model.eval()
    total_loss = 0
    total_tokens = 0
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    with torch.no_grad():
        for batch in eval_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            outputs = base_model(input_ids=input_ids)
            logits = outputs.logits

            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss = loss_fn(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

            num_tokens = (shift_labels != -100).sum().item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity


def main(args):
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Device: {device}")

    model = PLEModel.from_pretrained(
        args.model_name,
        ple_dim=args.ple_dim,
        freeze_base=True,
        device=device,
    )

    print(f"\nLoading dataset: {args.dataset}")
    if args.dataset == "wikitext":
        dataset = load_dataset("wikitext", "wikitext-103-raw-v1")
        train_texts = dataset["train"]["text"]
        val_texts = dataset["validation"]["text"]
    else:
        dataset = load_dataset(args.dataset)
        train_texts = dataset["train"]["text"]
        val_texts = dataset["validation"]["text"]

    if args.max_train_samples:
        train_texts = train_texts[:args.max_train_samples]
    if args.max_eval_samples:
        val_texts = val_texts[:args.max_eval_samples]

    train_dataset = TextDataset(train_texts, model.tokenizer, max_length=args.seq_length)
    val_dataset = TextDataset(val_texts, model.tokenizer, max_length=args.seq_length)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, drop_last=True
    )

    print("\n" + "="*50)
    print("BASELINE (original model, no PLE)")
    print("="*50)
    base_loss, base_ppl = evaluate_base_model(
        model.base, model.tokenizer, val_loader, device
    )
    print(f"  Loss: {base_loss:.4f}  |  Perplexity: {base_ppl:.2f}")

    print("\nPLE model at step 0 (gates initialized near-zero):")
    ple_loss_0, ple_ppl_0 = evaluate(model, val_loader, device)
    print(f"  Loss: {ple_loss_0:.4f}  |  Perplexity: {ple_ppl_0:.2f}")

    trainable_params = model.get_trainable_params()
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    total_steps = len(train_loader) * args.epochs
    warmup_steps = min(100, total_steps // 10)

    def lr_schedule(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)

    print("\n" + "="*50)
    print("TRAINING PLE")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Total steps: {total_steps}")
    print(f"  Trainable params: {sum(p.numel() for p in trainable_params)/1e6:.2f}M")
    print("="*50 + "\n")

    global_step = 0
    best_ppl = float("inf")
    log_interval = max(1, len(train_loader) // 10)

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0
        epoch_tokens = 0
        t_start = time.time()

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            output = model(input_ids=input_ids, labels=labels)
            loss = output["loss"]

            loss.backward()

            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            num_tokens = (labels[:, 1:] != -100).sum().item()
            epoch_loss += loss.item() * num_tokens
            epoch_tokens += num_tokens
            global_step += 1

            if (step + 1) % log_interval == 0:
                avg = epoch_loss / epoch_tokens
                elapsed = time.time() - t_start
                tokens_per_sec = epoch_tokens / elapsed
                lr_now = scheduler.get_last_lr()[0]
                print(
                    f"  Epoch {epoch+1}/{args.epochs} | "
                    f"Step {step+1}/{len(train_loader)} | "
                    f"Loss: {avg:.4f} | "
                    f"PPL: {math.exp(avg):.1f} | "
                    f"LR: {lr_now:.2e} | "
                    f"{tokens_per_sec:.0f} tok/s"
                )

        train_avg = epoch_loss / epoch_tokens
        val_loss, val_ppl = evaluate(model, val_loader, device)
        elapsed = time.time() - t_start

        print(f"\n{'─'*50}")
        print(f"Epoch {epoch+1}/{args.epochs} complete ({elapsed:.0f}s)")
        print(f"  Train loss: {train_avg:.4f}  |  Train PPL: {math.exp(train_avg):.2f}")
        print(f"  Val loss:   {val_loss:.4f}  |  Val PPL:   {val_ppl:.2f}")
        print(f"  Baseline:   {base_loss:.4f}  |  Base PPL:  {base_ppl:.2f}")
        print(f"  Improvement: {base_ppl - val_ppl:.2f} PPL ({(base_ppl-val_ppl)/base_ppl*100:.1f}%)")
        print(f"{'─'*50}\n")

        if val_ppl < best_ppl:
            best_ppl = val_ppl
            model.save_ple(args.output_dir)
            print(f"  ✓ New best! Saved PLE to {args.output_dir}")

    print("\n" + "="*50)
    print("FINAL RESULTS")
    print("="*50)
    print(f"  Baseline PPL (no PLE):  {base_ppl:.2f}")
    print(f"  Best PLE PPL:           {best_ppl:.2f}")
    print(f"  Improvement:            {base_ppl - best_ppl:.2f} ({(base_ppl-best_ppl)/base_ppl*100:.1f}%)")
    print(f"  PLE weights saved to:   {args.output_dir}")
    print("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PLE on an existing model")
    parser.add_argument("--model_name", type=str, default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--dataset", type=str, default="wikitext")
    parser.add_argument("--ple_dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_train_samples", type=int, default=None,
                        help="Limit training samples (for quick testing)")
    parser.add_argument("--max_eval_samples", type=int, default=None,
                        help="Limit eval samples")
    parser.add_argument("--output_dir", type=str, default="ple_weights")

    args = parser.parse_args()
    main(args)
