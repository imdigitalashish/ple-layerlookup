---
language:
- en
license: mit
library_name: pytorch
tags:
- ple
- per-layer-embeddings
- transformer
- language-model
- memory-offload
- research
---

# PLE LayerLookup Tiny Checkpoints

This Hugging Face repository hosts the **trained artifacts** for the project:

- dense baseline checkpoint
- PLE checkpoint
- exported disk-backed PLE tables

## Related code repository

Code, training scripts, and documentation live here:

- **GitHub**: `https://github.com/imdigitalashish/ple-layerlookup`

---

## What is included here

### Dense baseline
- `dense.pt`

### PLE model
- `ple.pt`

### Disk-backed PLE tables
- `ple_disk/meta.json`
- `ple_disk/layer_00.bin`
- `ple_disk/layer_01.bin`
- `ple_disk/layer_02.bin`
- `ple_disk/layer_03.bin`

---

## Main result

A tiny decoder-only transformer was trained from scratch on WikiText-103 in two versions:

| Model | Inference VRAM | Disk | Validation PPL |
|---|---:|---:|---:|
| Dense baseline | 43.7 MB | 0 MB | 160.39 |
| **PLE (tables on disk)** | 44.1 MB | 25.2 MB | **149.88** |

### Interpretation
- PLE improves validation perplexity by **10.51**
- That is a **6.6% improvement** at essentially the same inference-time VRAM
- The extra token-specific capacity is stored in per-layer tables that can be memory-mapped from disk

---

## How to verify

From the GitHub repo:

```bash
cd ple_fromscratch
python verify_disk.py \
  --ple_ckpt ./runs_real/ple.pt \
  --dense_ckpt ./runs_real/dense.pt \
  --ple_disk ./runs_real/ple_disk
```

If your local file layout differs, point the arguments at the downloaded files.

---

## File meanings

### `dense.pt`
Trained dense baseline checkpoint.

### `ple.pt`
Trained PLE checkpoint with the PLE tables still represented in the model state.

### `ple_disk/`
Exported per-layer PLE lookup tables for disk-backed inference.

---

## Notes

- These artifacts are research checkpoints, not production models.
- They are intended to demonstrate the PLE architecture and disk-backed inference behavior.
- The tokenizer and any upstream model assets remain subject to their own licenses.
