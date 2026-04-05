import argparse
import os
import time
import torch
import gc

from tiny_ple import TinyConfig, TinyLM, DiskPLETables


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = TinyConfig(**ck["cfg"])
    model = TinyLM(cfg)
    model.load_state_dict(ck["state_dict"])
    return model, cfg, ck


def model_weight_mb(model: torch.nn.Module, exclude_prefix: str = "") -> float:
    seen = set()
    tot = 0
    for name, p in list(model.named_parameters()) + list(model.named_buffers()):
        if exclude_prefix and name.startswith(exclude_prefix):
            continue
        if p.data_ptr() in seen or p.data_ptr() == 0:
            continue
        seen.add(p.data_ptr())
        tot += p.numel() * p.element_size()
    return tot / 1e6


def main(args):
    device = get_device()
    print(f"Device: {device}")

    print(f"\nLoading PLE checkpoint from {args.ple_ckpt}")
    ple_model, cfg, ck = load_checkpoint(args.ple_ckpt)
    ple_model.to(device).eval()
    print(f"Trained val PPL: {ck['val_ppl']:.2f}")

    vram_full = model_weight_mb(ple_model)
    vram_backbone = model_weight_mb(ple_model, exclude_prefix="ple_tables")
    vram_tables = vram_full - vram_backbone
    print(f"\nWeight VRAM (full PLE model):      {vram_full:6.1f} MB")
    print(f"Weight VRAM (backbone + gates):    {vram_backbone:6.1f} MB")
    print(f"Weight VRAM (PLE tables only):     {vram_tables:6.1f} MB")

    if args.dense_ckpt and os.path.exists(args.dense_ckpt):
        dense_model, _, dense_ck = load_checkpoint(args.dense_ckpt)
        dense_vram = model_weight_mb(dense_model)
        print(f"\nDense model VRAM:                  {dense_vram:6.1f} MB  (val PPL {dense_ck['val_ppl']:.2f})")
        del dense_model

    print(f"\nLoading disk-backed PLE tables from {args.ple_disk}")
    disk = DiskPLETables(args.ple_disk)

    torch.manual_seed(123)
    test_ids = torch.randint(0, cfg.vocab_size, (4, 64)).to(device)

    with torch.no_grad():
        out_mem = ple_model(test_ids)
        t0 = time.time()
        for _ in range(10):
            out_mem = ple_model(test_ids)
        mem_time = (time.time() - t0) / 10

    def disk_lookup(token_ids, layer_idx):
        return disk.lookup(token_ids, layer_idx).to(out_mem["logits"].dtype)

    with torch.no_grad():
        out_disk = ple_model(test_ids, use_disk_ple=disk_lookup)
        t0 = time.time()
        for _ in range(10):
            out_disk = ple_model(test_ids, use_disk_ple=disk_lookup)
        disk_time = (time.time() - t0) / 10

    diff = (out_mem["logits"] - out_disk["logits"]).abs().max().item()
    print(f"\nDisk-backed vs in-memory PLE:")
    print(f"  max |logit diff|:  {diff:.6e}")
    print(f"  in-mem forward:    {mem_time*1000:.1f} ms")
    print(f"  disk   forward:    {disk_time*1000:.1f} ms")
    print(f"  slowdown:          {(disk_time/mem_time - 1)*100:+.0f}%")

    print("\n" + "=" * 60)
    print("PRACTICAL DEPLOYMENT COMPARISON")
    print("=" * 60)
    print("In-VRAM PLE (tables loaded):")
    print(f"  VRAM: {vram_full:.1f} MB   Disk: 0 MB")
    print("\nPLE with tables on disk:")
    print(f"  VRAM: {vram_backbone:.1f} MB   Disk: {vram_tables/2:.1f} MB (fp16)")
    print("\nDense baseline (same backbone size):")
    if args.dense_ckpt and os.path.exists(args.dense_ckpt):
        print(f"  VRAM: {dense_vram:.1f} MB   Disk: 0 MB")
    print("\nAt ~equal inference VRAM:")
    if args.dense_ckpt and os.path.exists(args.dense_ckpt):
        print(f"  dense PPL:  {dense_ck['val_ppl']:.2f}")
        print(f"  PLE   PPL:  {ck['val_ppl']:.2f}")
        print(f"  Δ:          {dense_ck['val_ppl'] - ck['val_ppl']:+.2f} PPL "
              f"({(1 - ck['val_ppl']/dense_ck['val_ppl'])*100:+.1f}%)")

    disk.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ple_ckpt", default="./runs_real/ple.pt")
    p.add_argument("--dense_ckpt", default="./runs_real/dense.pt")
    p.add_argument("--ple_disk", default="./runs_real/ple_disk")
    args = p.parse_args()
    main(args)
