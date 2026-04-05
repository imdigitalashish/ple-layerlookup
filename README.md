# PLE LayerLookup

This repository contains **three related but different lines of work** around reducing accelerator memory for language models:

1. **From-scratch PLE** (`ple_fromscratch/`)  
   A clean, honest reproduction of the **Per-Layer Embedding (PLE)** idea: train a model **from scratch** with one token lookup table per layer, then keep those tables on disk at inference time.

2. **HF embedding offload** (`embed_offload.py`)  
   A practical, drop-in tool for existing Hugging Face causal LMs that moves the **input embedding table** to disk to save VRAM **without retraining**.

3. **Retrofit PLE experiments** (`ple_model.py`, `train_ple.py`, `student_ple_model.py`, etc.)  
   Earlier attempts to add PLE-like capacity onto existing pretrained models. Useful as research history, but **not the final recommended approach**.

---

## Final takeaway

### If your goal is to **prove PLE works**
Use **`ple_fromscratch/`**.

### If your goal is to **reduce VRAM on an existing Hugging Face model today**
Use **`embed_offload.py`**.

### If your goal is to **retrofit PLE onto an already-trained model**
This repo explored that path, but the result was: **it is weaker than the from-scratch PLE setup and generally less compelling than simpler baselines like LoRA**.

---

# 1) Verified final PLE result

The strongest result in this repo is the **from-scratch PLE experiment** in `ple_fromscratch/`.

A tiny decoder-only transformer was trained twice on WikiText-103 using the **same training recipe**:
- once as a normal dense baseline
- once with **PLE built into the architecture from step 0**

## Result

| Model | Inference VRAM | Disk | Validation PPL |
|---|---:|---:|---:|
| Dense baseline | **43.7 MB** | 0 MB | **160.39** |
| **PLE (tables on disk)** | **44.1 MB** | 25.2 MB | **149.88** |

### Interpretation
- **PLE beat dense by 10.51 PPL**
- That is a **6.6% improvement** at essentially the **same inference-time VRAM**
- The extra model capacity lives in **per-layer token tables on disk**, not in accelerator memory

## What this proves

This is the key architectural claim behind PLE:

> A model can keep roughly the same active accelerator footprint as a dense model,
> while storing additional token-specific capacity in per-layer lookup tables on disk.

That claim was **successfully reproduced here** at small scale.

---

# 2) Verified disk-backed PLE behavior

After training the PLE model, the per-layer tables were exported to binary files and reloaded through a memory-mapped disk lookup path.

## Disk verification

- **Max |logit diff|:** `1.36e-03`
- Difference is expected fp16 save/load noise
- In practice, the disk-backed PLE path matches the in-memory path closely

## Memory breakdown

### Dense model
- **43.7 MB** in VRAM
- no disk tables

### PLE model (full in memory)
- **94.4 MB** in VRAM

### PLE model (deployment mode)
- **44.1 MB** in VRAM
- **25.2 MB** of tables on disk (fp16 export)

So the deployed PLE model keeps almost the same VRAM footprint as the dense baseline, while using extra disk capacity for the PLE tables.

---

# 3) Practical VRAM reduction for existing HF models

Separate from PLE, this repo also includes a practical utility:

- **`embed_offload.py`**

This is **not PLE**.

Instead, it saves VRAM in already-trained Hugging Face models by moving the **input embedding table** to disk and, for tied models, optionally replacing `lm_head` with an `Int8Linear` copy.

This path exists because in many real deployments the goal is not to design a new architecture, but to make an **existing model fit in less VRAM**.

## Verified notebook results

These were measured from the executed Colab notebook `embed_offload_colab.ipynb`.

| Model | Base MB | Offloaded MB | Saved | Saved % | Δlogits |
|---|---:|---:|---:|---:|---:|
| HuggingFaceTB/SmolLM2-135M | 269.0 | 240.8 | +28.2 | +10.5% | 0.5469 |
| HuggingFaceTB/SmolLM2-360M | 723.6 | 676.6 | +47.1 | +6.5% | 1.4123 |
| Qwen/Qwen2.5-0.5B | 988.1 | 852.2 | +135.8 | +13.7% | 0.2831 |
| EleutherAI/pythia-410m | 810.7 | 707.6 | +103.0 | +12.7% | 0.0000 |
| EleutherAI/pythia-1b | 2023.6 | 1817.5 | +206.0 | +10.2% | 0.0000 |
| microsoft/Phi-3-mini-4k-instruct | 7642.2 | 7445.2 | +197.0 | +2.6% | 0.0000 |

## Interpretation
- For **untied models**, embedding offload can be **bit-exact** (`Δlogits = 0.0000`)
- For **tied models**, memory savings often require an `int8` lm_head, which can introduce small generation drift
- This is the practical path if you want:  
  **“load model → apply one function → use less VRAM”**

See:
- `embed_offload.py`
- `bench_embed_offload.py`
- `EMBED_OFFLOAD.md`
- `embed_offload_colab.ipynb`

---

# Repository structure

```text
ple-embedding-layer/
├── README.md
│
├── ple_fromscratch/                 # final clean PLE reproduction
│   ├── tiny_ple.py                  # tiny decoder-only LM with optional PLE
│   ├── train.py                     # trains dense vs PLE from scratch
│   ├── verify_disk.py               # verifies disk-backed PLE inference
│   └── runs_real/                   # generated checkpoints / disk tables
│
├── embed_offload.py                 # drop-in HF embedding-offload utility
├── bench_embed_offload.py           # benchmark script for embed_offload
├── EMBED_OFFLOAD.md                 # notes / usage / caveats
├── embed_offload_colab.ipynb        # Colab notebook with saved outputs
├── _build_notebook.py               # notebook generator
├── _execute_and_save.py             # executes notebook and stores outputs
├── _run_notebook_locally.py         # local smoke runner
│
├── ple_model.py                     # earlier retrofit PLE implementation
├── train_ple.py                     # earlier retrofit training script
├── benchmark.py                     # retrofit benchmarking
├── test_correctness.py              # retrofit correctness checks
│
├── student_ple_model.py             # student model experiments with PLE
├── train_student_ple.py             # student + PLE training
├── benchmark_student.py             # student experiment benchmark
│
├── generate.py                      # generation helpers / experiments
├── checkpoints/                     # experiment checkpoints
└── ple_weights/                     # saved PLE weights for older path
```

---

# Recommended entry points

## A. Reproduce the final PLE result
Go to:

```bash
cd ple_fromscratch
```

### Train dense and PLE from scratch
```bash
python train.py --steps 6000 --batch_size 16 --seq_len 128 --lr 3e-4 --out_dir ./runs_real
```

### Verify disk-backed inference
```bash
python verify_disk.py --ple_ckpt ./runs_real/ple.pt --dense_ckpt ./runs_real/dense.pt --ple_disk ./runs_real/ple_disk
```

---

## B. Use the practical HF VRAM reduction path

### Python usage
```python
from embed_offload import load

model, tokenizer = load(
    model_name="EleutherAI/pythia-410m",
    offload_dir="./offload_cache",
    tied_strategy="int8_lmhead",
)
```

### Benchmark it
```bash
python bench_embed_offload.py --model EleutherAI/pythia-410m --offload_dir ./offload_cache
```

### Run the notebook
Open:
```text
embed_offload_colab.ipynb
```

---

# How the from-scratch PLE model works

The PLE variant adds a separate token lookup table to **every decoder layer**.

For token ids `t` at layer `l`:

1. Look up `PLE_l[t]`
2. Gate it using the current hidden state
3. Project it back into model dimension
4. Add it residually to the layer output

In simplified form:

```python
h_norm = RMSNorm(hidden)
gate = GELU(W_down @ h_norm)
ple = PLE_table[layer][token_id]
contribution = W_up @ (gate * ple)
hidden = hidden + contribution
```

## Why this matters

Normal dense transformer weights must stay in VRAM because every token uses them as matrix multiplications.

PLE tables are different:
- only **one row per token per layer** is needed
- so they can be **memory-mapped from disk**
- that makes them more like a retrieval table than a dense compute weight

---

# Notes on the older retrofit experiments

This repo originally explored whether PLE could be **retrofitted** onto an existing pretrained transformer and still be a compelling technique.

## Conclusion from that line of work
- retrofit PLE can work a little
- but it is **not the strongest result in this repo**
- in the tested setup it was **less compelling than LoRA-style adaptation**
- the more meaningful result was to either:
  - use **PLE properly from scratch**, or
  - use **embed offload** for practical VRAM savings on existing models

So the older retrofit code is kept here as research history, not as the main recommendation.

---

# Environment

The work in this repo was run across:
- Apple Silicon / MPS for local experiments
- Colab Tesla T4 for notebook verification of `embed_offload`

Typical Python packages used:

```bash
pip install torch transformers datasets numpy
```

You may also want:

```bash
pip install jupyter notebook accelerate
```

---

# Summary

This repo answers **two different questions**:

## Question 1: Does PLE actually work?
**Yes — when trained from scratch.**

Verified here:
- same inference VRAM as dense baseline
- lower validation perplexity
- extra capacity kept on disk

## Question 2: Can I reduce VRAM on an existing HF model without retraining?
**Yes — with embedding offload.**

Verified here:
- real VRAM savings across multiple Hugging Face models
- exact behavior on untied models
- simple drop-in workflow

---

# Publishing this project

This project is best published as **two linked repositories**:

## GitHub repository
Store here:
- source code
- README and docs
- notebooks
- small config / metadata files
- benchmark tables and result summaries

Do **not** store here:
- checkpoints
- `.pt`, `.bin`, `.safetensors` weight files
- exported disk tables
- large experiment folders

## Hugging Face repository
Store here:
- trained checkpoints
- exported PLE disk tables
- any large model artifacts
- model card with usage instructions

## Recommended split for this repo

### Push to GitHub
- `README.md`
- `EMBED_OFFLOAD.md`
- `embed_offload.py`
- `bench_embed_offload.py`
- `embed_offload_colab.ipynb`
- `_build_notebook.py`
- `_execute_and_save.py`
- `_run_notebook_locally.py`
- `ple_fromscratch/tiny_ple.py`
- `ple_fromscratch/train.py`
- `ple_fromscratch/verify_disk.py`
- retrofit research code (`ple_model.py`, `train_ple.py`, `student_ple_model.py`, etc.)

### Push to Hugging Face
- `ple_fromscratch/runs_real/dense.pt`
- `ple_fromscratch/runs_real/ple.pt`
- `ple_fromscratch/runs_real/ple_disk/meta.json`
- `ple_fromscratch/runs_real/ple_disk/layer_00.bin`
- `ple_fromscratch/runs_real/ple_disk/layer_01.bin`
- `ple_fromscratch/runs_real/ple_disk/layer_02.bin`
- `ple_fromscratch/runs_real/ple_disk/layer_03.bin`

## Cross-link them
After both repos are created, add links in both places:

### In this GitHub README
Repository links:

- **GitHub code**: `https://github.com/imdigitalashish/ple-layerlookup`
- **Hugging Face weights**: `https://huggingface.co/imdigitalashish/ple-layerlookup-tiny`

### In the Hugging Face model card
Add:
- link back to the GitHub code repo
- short explanation of which files are the dense checkpoint, PLE checkpoint, and disk tables
- exact command to reproduce verification

---

# License

Code in this repo is MIT-style unless noted otherwise.
Model weights and tokenizers remain subject to their original upstream licenses.
