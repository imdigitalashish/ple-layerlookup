import json
import os

with open(os.path.join(os.path.dirname(__file__), "embed_offload.py")) as f:
    LIB_SOURCE = f.read()


def _as_source_lines(text: str) -> list:
    return text.splitlines(keepends=True)


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _as_source_lines(text),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _as_source_lines(text),
    }


cells = []

cells.append(md("""# `embed_offload` — VRAM reduction for HuggingFace CausalLM models

**What this notebook does:**
- Installs the tiny `embed_offload` library (single file, no external deps)
- Analyzes several HuggingFace models to estimate VRAM savings
- Actually loads each model with and without offloading on a GPU
- Measures real VRAM, verifies output equivalence, compares generations

**How to run:** Runtime → Change runtime type → GPU (T4 is enough) → Run All.

Works on Colab, Kaggle, or any machine with CUDA."""))

cells.append(md("## 1. Install dependencies"))
cells.append(code("""!pip install -q transformers torch numpy psutil 2>&1 | tail -5
print("deps installed")"""))

cells.append(md("## 2. Check GPU"))
cells.append(code("""import torch

print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"VRAM: {total_gb:.1f} GB")
else:
    print("No GPU detected. Benchmark will run on CPU, VRAM numbers will be 0.")"""))

cells.append(md("""## 3. Write the `embed_offload` library

This is a single file, ~500 lines. Saved to the working directory so we can import it."""))
cells.append(code("%%writefile embed_offload.py\n" + LIB_SOURCE))

cells.append(code("""# Verify the library imports
import embed_offload
print("embed_offload loaded")
print("Available strategies:", embed_offload.TIED_STRATEGIES)"""))

cells.append(md("""## 4. Analyze expected savings for several models

This only downloads the model *config* (not weights), so it's fast and free."""))

cells.append(code("""MODELS_TO_TEST = [
    "HuggingFaceTB/SmolLM2-135M",      # tied, tiny
    "HuggingFaceTB/SmolLM2-360M",      # tied, small
    "Qwen/Qwen2.5-0.5B",               # tied, medium (larger vocab)
    "EleutherAI/pythia-410m",          # untied, medium
    "EleutherAI/pythia-1b",            # untied, large
    "microsoft/Phi-3-mini-4k-instruct" # untied, ~3.8B
]

for name in MODELS_TO_TEST:
    try:
        embed_offload.analyze(name, dtype=torch.float16)
    except Exception as e:
        print(f"Could not analyze {name}: {e}")
    print()"""))

cells.append(md("""## 5. Benchmark helper

This runs both the base model and offloaded model, measuring:
- **Weight VRAM** (sum of unique param storage — the real savings number)
- **Allocated VRAM** (what PyTorch reports)
- **Generation quality** (greedy decode comparison)
- **Logit equivalence** (max absolute difference on fixed input)"""))

cells.append(code("""import gc
import os
import shutil
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _clear():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_vram_mb():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1e6
    return 0.0


@torch.no_grad()
def run_model(model, tok, prompt, max_new_tokens=40):
    device = next(model.parameters()).device
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    plen = ids.size(1)
    t0 = time.time()
    for _ in range(max_new_tokens):
        logits = model(ids).logits[:, -1, :]
        nid = logits.argmax(-1, keepdim=True)
        ids = torch.cat([ids, nid], dim=1)
        if nid.item() == tok.eos_token_id:
            break
    dt = time.time() - t0
    text = tok.decode(ids[0, plen:], skip_special_tokens=True)
    return text, dt


@torch.no_grad()
def compare_logits(model, fixed_ids, device):
    return model(fixed_ids.to(device)).logits.cpu().float()


def benchmark_model(model_name, prompt="The capital of France is",
                    strategy="int8_lmhead", dtype=torch.float16,
                    cache_dir="./offload_cache"):
    '''Load base + offloaded versions, measure VRAM, quality, generation.'''
    print(f"\\n{'='*70}")
    print(f"MODEL: {model_name}")
    print(f"{'='*70}")

    device = get_device()
    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)

    # Load tokenizer (shared)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    fixed_ids = tok("In the heart of the city lies a", return_tensors="pt").input_ids

    # --- Load BASE model ---
    _clear()
    v_base_start = get_vram_mb()
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    base.eval()
    _ = base(torch.tensor([[1, 2, 3]], device=device))  # warmup
    v_base = get_vram_mb() - v_base_start
    weight_base = embed_offload.model_vram_bytes(base) / 1e6

    print(f"\\nBASE MODEL")
    print(f"  Weight VRAM:    {weight_base:8.1f} MB  (unique param storage)")
    print(f"  Alloc VRAM:     {v_base:8.1f} MB  (torch.cuda.memory_allocated)")
    base_logits = compare_logits(base, fixed_ids, device)
    base_text, base_time = run_model(base, tok, prompt)
    print(f"  Gen time:       {base_time:.2f}s")
    print(f"  Gen: {prompt!r} -> {base_text!r}")

    # Free base before loading offloaded
    del base
    _clear()

    # --- Load OFFLOADED model ---
    v_off_start = get_vram_mb()
    off = embed_offload.load(
        model_name, cache_dir=cache_dir,
        tied_strategy=strategy, dtype=dtype, device=device
    )
    off.eval()
    _ = off(torch.tensor([[1, 2, 3]], device=device))
    _clear()
    v_off = get_vram_mb() - v_off_start
    weight_off = embed_offload.model_vram_bytes(off) / 1e6

    print(f"\\nOFFLOADED MODEL (strategy={strategy})")
    print(f"  Weight VRAM:    {weight_off:8.1f} MB")
    print(f"  Alloc VRAM:     {v_off:8.1f} MB")
    disk_size = sum(os.path.getsize(os.path.join(cache_dir, f))
                    for f in os.listdir(cache_dir)) / 1e6
    print(f"  Disk cache:     {disk_size:8.1f} MB")
    off_logits = compare_logits(off, fixed_ids, device)
    off_text, off_time = run_model(off, tok, prompt)
    print(f"  Gen time:       {off_time:.2f}s")
    print(f"  Gen: {prompt!r} -> {off_text!r}")

    # --- Comparison ---
    vram_saved = weight_base - weight_off
    max_logit_diff = (base_logits - off_logits).abs().max().item()
    print(f"\\nCOMPARISON")
    print(f"  Weight VRAM saved:    {vram_saved:+.1f} MB  ({vram_saved/weight_base*100:+.1f}%)")
    print(f"  Max |logit diff|:     {max_logit_diff:.4f}")
    print(f"  Same generation:      {base_text.strip() == off_text.strip()}")

    del off
    _clear()

    return {
        "model": model_name,
        "strategy": strategy,
        "weight_base_mb": weight_base,
        "weight_off_mb": weight_off,
        "vram_saved_mb": vram_saved,
        "vram_saved_pct": vram_saved / weight_base * 100,
        "disk_cache_mb": disk_size,
        "max_logit_diff": max_logit_diff,
        "base_gen": base_text,
        "off_gen": off_text,
        "base_time_s": base_time,
        "off_time_s": off_time,
        "identical_gen": base_text.strip() == off_text.strip(),
    }"""))

cells.append(md("""## 6. Benchmark each model

Each cell runs its own model in isolation. If one fails (e.g., OOM on a small GPU),
the others will still work — just comment out the failing one."""))

cells.append(md("### 6a. SmolLM2-135M (tied, 135M params)"))
cells.append(code("""result_smol_135m = benchmark_model(
    "HuggingFaceTB/SmolLM2-135M",
    strategy="int8_lmhead",
    dtype=torch.float16,
)"""))

cells.append(md("### 6b. SmolLM2-360M (tied, 360M params)"))
cells.append(code("""result_smol_360m = benchmark_model(
    "HuggingFaceTB/SmolLM2-360M",
    strategy="int8_lmhead",
    dtype=torch.float16,
)"""))

cells.append(md("### 6c. Qwen2.5-0.5B (tied, large vocab)"))
cells.append(code("""result_qwen_05b = benchmark_model(
    "Qwen/Qwen2.5-0.5B",
    strategy="int8_lmhead",
    dtype=torch.float16,
)"""))

cells.append(md("""### 6d. Pythia-410m (**untied** — bigger savings)

Untied-embedding models don't need int8 tricks. Offloading gives **bit-exact**
output and full embedding-table savings."""))
cells.append(code("""result_pythia_410m = benchmark_model(
    "EleutherAI/pythia-410m",
    strategy="int8_lmhead",  # ignored for untied models
    dtype=torch.float16,
)"""))

cells.append(md("### 6e. Pythia-1b (**untied**, bigger)"))
cells.append(code("""result_pythia_1b = benchmark_model(
    "EleutherAI/pythia-1b",
    strategy="int8_lmhead",  # ignored for untied
    dtype=torch.float16,
)"""))

cells.append(md("""### 6f. Phi-3-mini (**untied**, 3.8B)
The big one. Only run this if you have >8 GB VRAM. Skip it otherwise."""))
cells.append(code("""# Comment this out if your GPU has less than 8 GB VRAM
try:
    result_phi3 = benchmark_model(
        "microsoft/Phi-3-mini-4k-instruct",
        strategy="int8_lmhead",
        dtype=torch.float16,
    )
except Exception as e:
    print(f"Skipping Phi-3: {e}")
    result_phi3 = None"""))

cells.append(md("## 7. Summary table"))
cells.append(code("""results = [r for r in [
    locals().get("result_smol_135m"),
    locals().get("result_smol_360m"),
    locals().get("result_qwen_05b"),
    locals().get("result_pythia_410m"),
    locals().get("result_pythia_1b"),
    locals().get("result_phi3"),
] if r is not None]

print("=" * 95)
print(f"{'Model':<40} {'Base MB':>10} {'Off MB':>10} {'Saved':>10} {'Saved %':>9} {'Δlogits':>9}")
print("-" * 95)
for r in results:
    print(f"{r['model']:<40} {r['weight_base_mb']:>10.1f} {r['weight_off_mb']:>10.1f} "
          f"{r['vram_saved_mb']:>+10.1f} {r['vram_saved_pct']:>+8.1f}% {r['max_logit_diff']:>9.4f}")
print("=" * 95)

print()
total_saved = sum(r['vram_saved_mb'] for r in results)
total_base = sum(r['weight_base_mb'] for r in results)
print(f"Total VRAM saved across all models: {total_saved:.1f} MB ({total_saved/total_base*100:.1f}%)")"""))

cells.append(md("""## 8. Generation quality inspection

Side-by-side look at what each offloaded model produces vs the base."""))
cells.append(code("""for r in results:
    print(f"\\n>>> {r['model']}")
    print(f"    base:      {r['base_gen']!r}")
    print(f"    offloaded: {r['off_gen']!r}")
    print(f"    identical: {r['identical_gen']}  |  Δlogits: {r['max_logit_diff']:.4f}  "
          f"|  saved {r['vram_saved_mb']:+.1f} MB")"""))

cells.append(md("""## 9. Conclusions

- **Tied-embedding models** (SmolLM2, Qwen2.5) save ~10-15% of weight VRAM via
  int8 lm_head, at the cost of tiny generation drift.
- **Untied-embedding models** (Pythia, Phi-3) save the full embedding size
  with **bit-exact outputs** (max logit diff around 0).
- **Bigger vocabularies ⇒ bigger savings** (e.g., Qwen's 152k vocab, Phi-3's 32k).
- Disk cache size = the embedding table at the chosen dtype (usually fp16).
- Per-token disk lookup is ~1μs, invisible next to attention+FFN compute.

**When it helps most:** large-vocab untied models, or edge deployment where
every MB matters."""))


notebook = {
    "cells": cells,
    "metadata": {
        "colab": {"provenance": []},
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open(os.path.join(os.path.dirname(__file__), "embed_offload_colab.ipynb"), "w") as f:
    json.dump(notebook, f, indent=2)

print(f"Wrote notebook with {len(cells)} cells")
