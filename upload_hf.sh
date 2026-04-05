#!/usr/bin/env bash
set -euo pipefail

REPO_ID="${1:-imdigitalashish/ple-layerlookup-tiny}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
STAGE_DIR="${ROOT}/.hf_stage"

if ! command -v hf >/dev/null 2>&1; then
  echo "Error: 'hf' CLI not found. Install with: pip install -U huggingface_hub"
  exit 1
fi

if ! hf auth whoami >/dev/null 2>&1; then
  echo "Error: not logged into Hugging Face. Run: hf auth login"
  exit 1
fi

rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR/ple_disk"

cp "$ROOT/ple_fromscratch/runs_real/dense.pt" "$STAGE_DIR/"
cp "$ROOT/ple_fromscratch/runs_real/ple.pt" "$STAGE_DIR/"
cp "$ROOT/ple_fromscratch/runs_real/ple_disk/meta.json" "$STAGE_DIR/ple_disk/"
cp "$ROOT/ple_fromscratch/runs_real/ple_disk/layer_00.bin" "$STAGE_DIR/ple_disk/"
cp "$ROOT/ple_fromscratch/runs_real/ple_disk/layer_01.bin" "$STAGE_DIR/ple_disk/"
cp "$ROOT/ple_fromscratch/runs_real/ple_disk/layer_02.bin" "$STAGE_DIR/ple_disk/"
cp "$ROOT/ple_fromscratch/runs_real/ple_disk/layer_03.bin" "$STAGE_DIR/ple_disk/"
cp "$ROOT/HF_MODEL_CARD.md" "$STAGE_DIR/README.md"

echo "Creating HF repo: $REPO_ID"
hf repo create "$REPO_ID" --type model -y || true

echo "Uploading staged artifacts from $STAGE_DIR"
hf upload "$REPO_ID" "$STAGE_DIR" .

echo
echo "Done. HF repo: https://huggingface.co/$REPO_ID"
