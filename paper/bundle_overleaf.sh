#!/usr/bin/env bash
# Package main.tex, references.bib, and only the vector .pdf figures cited in
# main.tex into a self-contained ZIP ready for Overleaf ("Upload Project").
set -euo pipefail

PAPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$PAPER_DIR/.." && pwd)"
STAGE_DIR="/tmp/overleaf_stage_$$"
OUT_ZIP="$PAPER_DIR/overleaf_ieee_paper.zip"

mkdir -p "$STAGE_DIR/figures"
cp "$PAPER_DIR/main.tex" "$PAPER_DIR/references.bib" "$STAGE_DIR/"

cp \
  "$ROOT_DIR/results/plots/dataset_split_distribution.pdf" \
  "$ROOT_DIR/results/plots/cnn_architecture.pdf" \
  "$ROOT_DIR/results/plots/training_accuracy.pdf" \
  "$ROOT_DIR/results/plots/training_loss.pdf" \
  "$ROOT_DIR/results/plots/roc_curves.pdf" \
  "$ROOT_DIR/results/confusion_matrix.pdf" \
  "$ROOT_DIR/results/gradcam/gradcam_gallery.pdf" \
  "$STAGE_DIR/figures/"

rm -f "$OUT_ZIP"
(cd "$STAGE_DIR" && zip -qr "$OUT_ZIP" main.tex references.bib figures)
rm -rf "$STAGE_DIR"

echo "Created Overleaf upload bundle: $OUT_ZIP"
