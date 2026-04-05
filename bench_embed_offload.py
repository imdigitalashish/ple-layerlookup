import argparse
import gc
import os
import shutil
import sys
import subprocess
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_vram_mb():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1e6
    if torch.backends.mps.is_available():
        return torch.mps.current_allocated_memory() / 1e6
    return 0.0


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _clear():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def run_base(model_name, prompt, dtype_name):
    import embed_offload
    dtype = torch.float16 if dtype_name == "fp16" else torch.float32
    device = get_device()
    _clear()
    v0 = get_vram_mb()
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    model.eval()
    theoretical_vram = embed_offload.model_vram_bytes(model) / 1e6
    _ = model(torch.tensor([[1, 2, 3]], device=device))
    v_loaded = get_vram_mb()

    input_ids = tok.encode(prompt, return_tensors="pt").to(device)
    plen = input_ids.size(1)
    t0 = time.time()
    with torch.no_grad():
        for _ in range(50):
            logits = model(input_ids).logits[:, -1, :]
            nid = logits.argmax(-1, keepdim=True)
            input_ids = torch.cat([input_ids, nid], dim=1)
            if nid.item() == tok.eos_token_id:
                break
    dt = time.time() - t0
    text = tok.decode(input_ids[0, plen:], skip_special_tokens=True)

    fixed = torch.tensor([[1, 100, 200, 3000, 42, 17, 5, 9]], device=device)
    with torch.no_grad():
        fixed_logits = model(fixed).logits.cpu().float().numpy().tolist()

    return {
        "vram_before": v0,
        "vram_loaded": v_loaded,
        "vram_model": v_loaded - v0,
        "vram_theoretical": theoretical_vram,
        "text": text,
        "time": dt,
        "fixed_logits_sample": [[round(x, 3) for x in row[:5]] for row in fixed_logits[0][:3]],
    }


def run_offloaded(model_name, prompt, dtype_name, cache_dir, strategy):
    import embed_offload
    dtype = torch.float16 if dtype_name == "fp16" else torch.float32
    device = get_device()

    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)

    _clear()
    v0 = get_vram_mb()
    model = embed_offload.load(model_name, cache_dir=cache_dir,
                               tied_strategy=strategy, dtype=dtype, device=device)
    model.eval()
    tok = AutoTokenizer.from_pretrained(model_name)
    theoretical_vram = embed_offload.model_vram_bytes(model) / 1e6
    _ = model(torch.tensor([[1, 2, 3]], device=device))
    _clear()
    v_loaded = get_vram_mb()

    input_ids = tok.encode(prompt, return_tensors="pt").to(device)
    plen = input_ids.size(1)
    t0 = time.time()
    with torch.no_grad():
        for _ in range(50):
            logits = model(input_ids).logits[:, -1, :]
            nid = logits.argmax(-1, keepdim=True)
            input_ids = torch.cat([input_ids, nid], dim=1)
            if nid.item() == tok.eos_token_id:
                break
    dt = time.time() - t0
    text = tok.decode(input_ids[0, plen:], skip_special_tokens=True)

    fixed = torch.tensor([[1, 100, 200, 3000, 42, 17, 5, 9]], device=device)
    with torch.no_grad():
        fixed_logits = model(fixed).logits.cpu().float().numpy().tolist()

    return {
        "vram_before": v0,
        "vram_loaded": v_loaded,
        "vram_model": v_loaded - v0,
        "vram_theoretical": theoretical_vram,
        "text": text,
        "time": dt,
        "fixed_logits_sample": [[round(x, 3) for x in row[:5]] for row in fixed_logits[0][:3]],
        "cache_dir": cache_dir,
        "cache_size_mb": sum(os.path.getsize(os.path.join(cache_dir, f))
                             for f in os.listdir(cache_dir)) / 1e6,
    }


def _subproc(mode, extra_args):
    cmd = [sys.executable, __file__, "--child", mode] + extra_args
    p = subprocess.run(cmd, capture_output=True, text=True)
    for line in p.stdout.split("\n"):
        if line.startswith("RESULT:"):
            return json.loads(line[len("RESULT:"):])
    print("Subprocess failed:")
    print("STDOUT:", p.stdout[-2000:])
    print("STDERR:", p.stderr[-2000:])
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--prompt", type=str, default="Hi, what is AI?")
    ap.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--strategy", type=str, default="int8_lmhead",
                    choices=["int8_lmhead", "untie_fp16", "skip"])
    ap.add_argument("--cache_dir", type=str, default="./offload_cache_bench")
    ap.add_argument("--child", type=str, default=None)
    ap.add_argument("--model_name", type=str, default=None)
    ap.add_argument("--prompt_text", type=str, default=None)
    ap.add_argument("--dtype_name", type=str, default=None)
    ap.add_argument("--strategy_name", type=str, default=None)
    ap.add_argument("--cache_path", type=str, default=None)
    args = ap.parse_args()

    if args.child == "base":
        r = run_base(args.model_name, args.prompt_text, args.dtype_name)
        print("RESULT:" + json.dumps(r))
        return
    if args.child == "offloaded":
        r = run_offloaded(args.model_name, args.prompt_text, args.dtype_name,
                          args.cache_path, args.strategy_name)
        print("RESULT:" + json.dumps(r))
        return

    device = get_device()
    print(f"Device: {device}")
    print(f"Model:  {args.model}")
    print(f"Dtype:  {args.dtype}")
    print(f"Strategy (if tied): {args.strategy}")
    print()

    import embed_offload
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    embed_offload.analyze(args.model, dtype=dtype)
    print()

    print("Running BASE model in isolated subprocess...")
    base = _subproc("base", [
        "--model_name", args.model, "--prompt_text", args.prompt,
        "--dtype_name", args.dtype,
    ])

    print("Running OFFLOADED model in isolated subprocess...")
    off = _subproc("offloaded", [
        "--model_name", args.model, "--prompt_text", args.prompt,
        "--dtype_name", args.dtype, "--strategy_name", args.strategy,
        "--cache_path", args.cache_dir,
    ])

    print("\n" + "=" * 70)
    print("VRAM COMPARISON")
    print("=" * 70)
    print(f"{'Model':<28} {'Weight MB':>12} {'Alloc MB':>12} {'Δ wt':>10}")
    print("-" * 66)
    print(f"{'Base (no offload)':<28} {base['vram_theoretical']:>12.1f} "
          f"{base['vram_model']:>12.1f} {'—':>10}")
    dw = off['vram_theoretical'] - base['vram_theoretical']
    print(f"{'Offloaded (disk embed)':<28} {off['vram_theoretical']:>12.1f} "
          f"{off['vram_model']:>12.1f} {dw:>+10.1f}")
    print("-" * 66)
    print(f"  Weight VRAM saved: {base['vram_theoretical'] - off['vram_theoretical']:+.1f} MB"
          f" ({(base['vram_theoretical']-off['vram_theoretical'])/base['vram_theoretical']*100:+.1f}%)")
    print(f"  Disk cache used:   {off.get('cache_size_mb', 0):.1f} MB")
    print(f"  (Weight MB = unique parameter storage; Alloc MB = allocator-reported, noisy on MPS)")

    import numpy as np
    a = np.array(base['fixed_logits_sample'])
    b = np.array(off['fixed_logits_sample'])
    max_diff = np.abs(a - b).max()
    print(f"\n  Logits sample comparison (3 tokens × 5 vocab):")
    print(f"    base: {a[0].tolist()}")
    print(f"    off:  {b[0].tolist()}")
    print(f"    max |diff|: {max_diff:.4f}")

    print("\n" + "=" * 70)
    print("GENERATION COMPARISON")
    print("=" * 70)
    print(f"Prompt: {args.prompt!r}")
    print(f"\n[BASE      {base['time']:.2f}s]  {args.prompt}{base['text']}")
    print(f"\n[OFFLOADED {off['time']:.2f}s]  {args.prompt}{off['text']}")

    match = base['text'].strip() == off['text'].strip()
    print(f"\nIdentical generation: {match}")


if __name__ == "__main__":
    main()
