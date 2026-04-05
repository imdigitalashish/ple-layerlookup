import argparse
import math
import os
import time
from typing import Iterator

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

from tiny_ple import TinyConfig, TinyLM


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def tokenize_corpus(dataset_split, tokenizer, max_chars: int = None) -> list:
    ids = []
    total_chars = 0
    for row in dataset_split:
        txt = row["text"]
        if not txt.strip():
            continue
        ids.extend(tokenizer.encode(txt, add_special_tokens=False))
        total_chars += len(txt)
        if max_chars is not None and total_chars >= max_chars:
            break
    return ids


def batch_iter(token_ids: list, batch_size: int, seq_len: int,
               device: str, seed: int = 0) -> Iterator:
    gen = torch.Generator().manual_seed(seed)
    n = len(token_ids) - seq_len - 1
    ids = torch.tensor(token_ids, dtype=torch.long)
    while True:
        starts = torch.randint(0, n, (batch_size,), generator=gen)
        batch = torch.stack([ids[s:s+seq_len] for s in starts])
        yield batch.to(device)


def eval_perplexity(model, val_ids: list, seq_len: int, batch_size: int, device: str,
                    max_batches: int = 50) -> float:
    model.eval()
    ids = torch.tensor(val_ids, dtype=torch.long)
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for b_start in range(0, max_batches * batch_size * seq_len, batch_size * seq_len):
            batch_chunks = []
            for bi in range(batch_size):
                s = b_start + bi * seq_len
                if s + seq_len >= len(ids):
                    break
                batch_chunks.append(ids[s:s+seq_len])
            if not batch_chunks:
                break
            batch = torch.stack(batch_chunks).to(device)
            out = model(batch, labels=batch)
            n = (batch[:, 1:] != -100).numel()
            total_loss += out["loss"].item() * n
            total_tokens += n
            if b_start // (batch_size * seq_len) + 1 >= max_batches:
                break
    model.train()
    avg = total_loss / max(1, total_tokens)
    return math.exp(avg), avg


def train_one(name: str, cfg: TinyConfig, train_ids, val_ids, args, device):
    print(f"\n{'='*60}\nTRAINING: {name}\n{'='*60}")
    torch.manual_seed(args.seed)
    model = TinyLM(cfg).to(device)
    print(f"Total params:    {model.num_params()/1e6:.2f}M")
    print(f"Backbone (VRAM): {model.backbone_params()/1e6:.2f}M")
    if cfg.use_ple:
        print(f"PLE tables:      {model.ple_table_params()/1e6:.2f}M  (can go to disk)")

    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1,
    )
    total_steps = args.steps
    warmup = max(100, total_steps // 20)

    def lr_at(step):
        if step < warmup:
            return step / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * p))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    train_iter = batch_iter(train_ids, args.batch_size, args.seq_len, device, seed=args.seed)
    log_every = max(10, total_steps // 50)

    losses = []
    t0 = time.time()
    tokens_seen = 0
    for step in range(1, total_steps + 1):
        batch = next(train_iter)
        out = model(batch, labels=batch)
        loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        scheduler.step()
        losses.append(loss.item())
        tokens_seen += batch.numel()

        if step % log_every == 0 or step == total_steps:
            avg = sum(losses[-log_every:]) / len(losses[-log_every:])
            elapsed = time.time() - t0
            tps = tokens_seen / elapsed
            lr_now = scheduler.get_last_lr()[0]
            print(f"step {step:>5}/{total_steps}  loss={avg:.3f}  ppl={math.exp(avg):.1f}  "
                  f"lr={lr_now:.2e}  tok/s={tps:.0f}  elapsed={elapsed:.0f}s")

    val_ppl, val_loss = eval_perplexity(model, val_ids, args.seq_len, args.batch_size, device)
    print(f"\n[{name}] val PPL: {val_ppl:.2f}  (loss {val_loss:.3f})")

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, f"{name}.pt")
    torch.save({
        "cfg": cfg.__dict__,
        "state_dict": model.state_dict(),
        "val_ppl": val_ppl,
        "val_loss": val_loss,
        "total_steps": total_steps,
    }, ckpt_path)
    print(f"Saved checkpoint: {ckpt_path}")

    return model, val_ppl, val_loss


def main(args):
    device = get_device()
    print(f"Device: {device}")

    print("Loading tokenizer...")
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    vocab_size = tok.vocab_size

    print("Loading WikiText-103...")
    ds = load_dataset("wikitext", "wikitext-103-raw-v1")
    print(f"  train rows: {len(ds['train'])}, val rows: {len(ds['validation'])}")

    print("Tokenizing train set...")
    train_ids = tokenize_corpus(ds["train"], tok, max_chars=args.max_train_chars)
    print(f"  train tokens: {len(train_ids):,}")

    print("Tokenizing val set...")
    val_ids = tokenize_corpus(ds["validation"], tok)
    print(f"  val tokens: {len(val_ids):,}")

    base_cfg = TinyConfig(
        vocab_size=vocab_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        head_dim=args.head_dim,
        intermediate_size=args.intermediate_size,
        max_seq_len=args.seq_len,
        ple_dim=args.ple_dim,
    )

    cfg_dense = TinyConfig(**{**base_cfg.__dict__, "use_ple": False})
    cfg_ple = TinyConfig(**{**base_cfg.__dict__, "use_ple": True})

    results = {}
    if not args.only_ple:
        dense_model, d_ppl, d_loss = train_one("dense", cfg_dense, train_ids, val_ids, args, device)
        results["dense"] = {"ppl": d_ppl, "loss": d_loss,
                            "params_m": dense_model.num_params()/1e6,
                            "vram_m": dense_model.backbone_params()/1e6}
        del dense_model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    if not args.only_dense:
        ple_model, p_ppl, p_loss = train_one("ple", cfg_ple, train_ids, val_ids, args, device)
        disk_dir = os.path.join(args.out_dir, "ple_disk")
        ple_model.save_ple_to_disk(disk_dir, dtype=torch.float16)
        print(f"Saved PLE tables to {disk_dir}")
        results["ple"] = {"ppl": p_ppl, "loss": p_loss,
                          "params_m": ple_model.num_params()/1e6,
                          "vram_m": ple_model.backbone_params()/1e6,
                          "disk_m": ple_model.ple_table_params()/1e6}

    print("\n" + "=" * 66)
    print("FINAL RESULTS")
    print("=" * 66)
    print(f"{'model':<8} {'total M':>10} {'VRAM M':>10} {'disk M':>10} {'val PPL':>10}")
    print("-" * 66)
    for name, r in results.items():
        disk_s = f"{r.get('disk_m', 0):.1f}"
        print(f"{name:<8} {r['params_m']:>10.2f} {r['vram_m']:>10.2f} {disk_s:>10} {r['ppl']:>10.2f}")
    if "dense" in results and "ple" in results:
        print("-" * 66)
        delta = results["dense"]["ppl"] - results["ple"]["ppl"]
        print(f"\nPLE vs Dense (same VRAM at inference):")
        print(f"  dense VRAM:  {results['dense']['vram_m']:.2f}M params")
        print(f"  PLE VRAM:    {results['ple']['vram_m']:.2f}M params")
        print(f"  PLE disk:    {results['ple']['disk_m']:.2f}M params")
        print(f"  PPL delta:   {delta:+.2f}   ({'PLE better' if delta > 0 else 'dense better'})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", type=str, default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--out_dir", type=str, default="./runs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max_train_chars", type=int, default=20_000_000,
                   help="Limit how much of WikiText to tokenize (chars). ~5M tokens at default.")
    p.add_argument("--hidden_size", type=int, default=192)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--num_heads", type=int, default=3)
    p.add_argument("--head_dim", type=int, default=64)
    p.add_argument("--intermediate_size", type=int, default=384)
    p.add_argument("--ple_dim", type=int, default=64)
    p.add_argument("--only_dense", action="store_true")
    p.add_argument("--only_ple", action="store_true")
    args = p.parse_args()
    main(args)
