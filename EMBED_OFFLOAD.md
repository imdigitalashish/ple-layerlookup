# `embed_offload` — One-line VRAM reduction for HuggingFace CausalLM models

A tiny drop-in library that moves the **input embedding table** of a HF
language model to **mmap'd disk storage**, with per-token lookup.
For models with tied embeddings it also replaces `lm_head` with an
**int8-quantized copy** so you actually save VRAM.

## Why

Most inference stacks (vLLM, Ollama/llama.cpp) either:
- load the entire model into VRAM, or
- mmap the whole model file at the OS level (llama.cpp) without per-tensor control.

The **input embedding table** is a very specific kind of weight:
it is only ever accessed by **indexing** (lookup) — never as a full matmul.
That makes it the cleanest candidate for disk offload with transparent
per-token streaming.

## Installation

This is a single file. Drop `embed_offload.py` next to your project.

Dependencies:
- `torch`
- `transformers`
- `numpy`

## Quickstart

```python
import embed_offload

# 1. See what's offloadable
embed_offload.analyze("HuggingFaceTB/SmolLM2-135M")

# 2. Load a model with its embedding already on disk
model = embed_offload.load(
    "HuggingFaceTB/SmolLM2-135M",
    cache_dir="./offload_cache",
    tied_strategy="int8_lmhead",   # see table below
)

# 3. Use it normally
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
ids = tok("Hi, what is AI?", return_tensors="pt").input_ids.to(model.device)

out = model.generate(ids, max_new_tokens=50)
print(tok.decode(out[0], skip_special_tokens=True))
```

## CLI

```bash
# Analyze expected savings for a model
python embed_offload.py analyze HuggingFaceTB/SmolLM2-135M --dtype fp16

# Offload and cache a model
python embed_offload.py offload HuggingFaceTB/SmolLM2-135M --cache_dir ./cache
```

## How much VRAM do I save?

It depends on whether the model has tied embeddings and what dtype you load
at. `analyze()` tells you exactly.

### Measured on SmolLM2-135M

| Load dtype | Strategy       | Weight VRAM | VRAM saved | Disk used | Generation quality |
|------------|----------------|------------:|-----------:|----------:|:------------------|
| fp16       | *(no offload)* |     269.0 MB |          — |         0 | —                 |
| fp16       | `int8_lmhead`  |     240.8 MB |    28.2 MB |   56.6 MB | tiny drift        |
| fp16       | `untie_fp16`   |     269.0 MB |     0.0 MB |   56.6 MB | **bit-exact**     |
| fp32       | *(no offload)* |     538.1 MB |          — |         0 | —                 |
| fp32       | `int8_lmhead`  |     453.2 MB |    84.8 MB |  113.2 MB | tiny drift        |

### Expected for untied-embedding models (LLaMA-3, Mistral, Phi-3, etc.)
Untied models don't need the int8 trick — you can simply move `embed_tokens`
to disk and keep `lm_head` unchanged in VRAM. **Full embedding-table size
savings, zero quality loss.**

Example: LLaMA 3.2 1B at fp16
- embedding table ≈ 525 MB
- offload saves ~525 MB of VRAM directly, bit-exact outputs

## Strategies

| Strategy        | For tied models | For untied models | Quality | Savings          |
|-----------------|:---------------:|:-----------------:|:-------:|:-----------------|
| `int8_lmhead`   | ✅ recommended  | (unused)          | ~fp16  | embed size × ~0.5 |
| `untie_fp16`    | no savings @fp16| (unused)          | exact   | 0 if fp16 base   |
| `skip`          | no savings      | (unused)          | exact   | 0                |
| *(auto)*        | —               | used for untied   | exact   | full embed size  |

## Drop-in API

### `analyze(model_name_or_path, dtype=torch.float16)`
Prints estimated VRAM savings for each strategy.

### `load(model_name_or_path, cache_dir, tied_strategy, dtype, device=None)`
Loads a HF model and returns it with the input embedding offloaded.

### `offload_embeddings(model, cache_dir, tied_strategy, dtype)`
Mutates an already-loaded HF model in place.

### `verify_equivalence(original, offloaded, tokenizer=None, input_ids=None)`
Runs both models and returns `max |logit diff|`. Sanity-check helper.

### `model_vram_bytes(model)`
Sum of unique-storage bytes for all parameters + buffers. Accurate
"weight VRAM" that ignores allocator caching.

## How it works

### `DiskEmbedding` module
Replaces `nn.Embedding`. Memory-maps a flat binary file of shape
`(vocab_size, embedding_dim)` at the chosen precision. On `forward(input_ids)`:
1. flatten to a list of ids
2. for each id, read a single row directly from the mmap
3. stack into a tensor and move to the input device

Cost per token lookup: ~1 µs on NVMe, invisible next to attention + FFN.

### `Int8Linear` module
Row-quantized `nn.Linear` replacement used only for tied models:
- stores `qweight` as int8 and a per-row fp16 `scale`
- at forward, dequantizes on the fly: `W = qweight * scale`
- saves 4x on that layer's weight memory vs fp32, 2x vs fp16

### Tied-weights handling
When a HF model has `config.tie_word_embeddings=True`, `embed_tokens.weight`
and `lm_head.weight` are the **same tensor**. Disk-offloading the input
embedding doesn't free memory by itself because `lm_head` still needs the
tensor for its output matmul.

`int8_lmhead` breaks the tie by replacing `lm_head` with an `Int8Linear` copy
of the weight. After that, the original shared tensor has no references and
gets freed, leaving only the int8 copy in VRAM.

## Known limitations

- **int8 drift**: the int8-quantized `lm_head` introduces small numerical
  drift (~0.2–0.3 in raw logits). Generation stays coherent but can diverge
  from the fp16 model.
- **MPS allocator**: `torch.mps.current_allocated_memory()` is noisy after
  deallocation. The `analyze` function and `model_vram_bytes` give the true
  weight size.
- **Grad flow**: `DiskEmbedding` is inference-only. Its weight is on disk and
  cannot receive gradients. Don't use this for training.
- **Custom forward graphs**: if a model accesses `.weight` directly on
  `embed_tokens`, that will fail — `DiskEmbedding.weight` deliberately
  raises. Use `.lookup_all()` for debugging.

## When to use this

- You want to run a **slightly-too-big** model on a device with limited VRAM.
- You're OK with a small quality drift (int8) or you have an **untied** model.
- You can tolerate ~1 µs/token extra latency for the disk lookup.

## When NOT to use this

- You need bit-exact outputs **and** your model has tied embeddings at fp16.
  (Use `untie_fp16` for correctness but no savings.)
- You are doing training or fine-tuning.
- The embedding table is already tiny relative to the rest of the model
  (small models, wide FFNs).

## Comparison to existing tools

| Tool           | Offload strategy                                | Per-token lookup |
|----------------|-------------------------------------------------|:---:|
| vLLM           | weights stay in VRAM; optional KV-cache offload | ❌ |
| Ollama / llama.cpp | OS-level mmap of whole GGUF file            | ❌ |
| HF Accelerate  | coarse device_map with `offload_folder`         | ❌ |
| FlexGen        | aggressive tensor streaming (big models)        | partial |
| **embed_offload** | targeted input-embedding offload + int8 lm_head | ✅ |
