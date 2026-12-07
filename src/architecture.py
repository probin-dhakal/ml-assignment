"""
Architecture documentation: layer table, parameter counts, diagram and
``docs/CNN_Architecture.md`` - all generated from the actual Keras model.
"""
from __future__ import annotations

from typing import List

import pandas as pd

from .config import Config
from .model import last_conv_feature_layer, layer_table, parameter_counts
from .utils import get_logger, save_json, savefig

log = get_logger()


def _blocks_from_model(rows: List[dict]) -> List[dict]:
    """Group layers into the major blocks shown in the diagram."""
    blocks, current = [], None
    for r in rows:
        name = r["layer"]
        key = name.split("_")[0] if name.startswith("block") else name
        if name.startswith("fc1"):
            key = "fc1"
        if current is None or current["key"] != key:
            current = {"key": key, "layers": [], "params": 0, "output_shape": r["output_shape"]}
            blocks.append(current)
        current["layers"].append(r["type"])
        current["params"] += r["trainable_params"] + r["non_trainable_params"]
        current["output_shape"] = r["output_shape"]
    return blocks


def plot_architecture(rows: List[dict], cfg: Config) -> None:
    """Publication-style block diagram of the CNN drawn with matplotlib."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    blocks = _blocks_from_model(rows)
    colors = {"mri": "#D9D9D9", "block": "#9DC3E6", "global": "#C5E0B4", "fc1": "#FFE699", "predictions": "#F4B183"}
    labels = []
    for b in blocks:
        k = b["key"]
        if k == "mri_input":
            labels.append(("Input", f"MRI Slice\n{b['output_shape']}", colors["mri"]))
        elif k.startswith("block"):
            n_conv = b["layers"].count("Conv2D")
            filters = b["output_shape"].split("x")[-1]
            desc = f"{n_conv}x[Conv3x3({filters})\nBN, ReLU]\nMaxPool 2x2"
            if "SpatialDropout2D" in b["layers"]:
                desc += f"\nSpatialDrop {cfg.spatial_dropout}"
            labels.append((f"Block {k[5:]}", desc + f"\n-> {b['output_shape']}", colors["block"]))
        elif k == "global_avg_pool":
            labels.append(("GAP", f"Global Avg Pool\n-> {b['output_shape']}", colors["global"]))
        elif k == "fc1":
            labels.append(("Dense", f"Dense({cfg.dense_units})\nBN, ReLU\nDropout {cfg.dropout_rate}", colors["fc1"]))
        elif k == "predictions":
            labels.append(("Output", f"Dense({cfg.num_classes})\nSoftmax", colors["predictions"]))

    n = len(labels)
    fig, ax = plt.subplots(figsize=(1.85 * n, 3.4))
    ax.set_xlim(0, n)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, (title, body, color) in enumerate(labels):
        box = FancyBboxPatch((i + 0.06, 0.14), 0.88, 0.72, boxstyle="round,pad=0.02", fc=color, ec="black", lw=1)
        ax.add_patch(box)
        ax.text(i + 0.5, 0.80, title, ha="center", va="center", fontsize=10, weight="bold")
        ax.text(i + 0.5, 0.46, body, ha="center", va="center", fontsize=7.5)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((i + 0.95, 0.5), (i + 1.05, 0.5), arrowstyle="-|>", mutation_scale=10, lw=1))
    params = parameter_counts_from_rows(rows)
    ax.set_title(f"Custom CNN architecture ({params['total']:,} parameters, {params['trainable']:,} trainable)", fontsize=11)
    savefig(fig, cfg.plots_dir / "cnn_architecture")


def parameter_counts_from_rows(rows: List[dict]) -> dict:
    t = sum(r["trainable_params"] for r in rows)
    nt = sum(r["non_trainable_params"] for r in rows)
    return {"trainable": t, "non_trainable": nt, "total": t + nt}


def document_architecture(model, cfg: Config) -> dict:
    rows = layer_table(model)
    params = parameter_counts(model)
    gradcam_layer = last_conv_feature_layer(model)
    pd.DataFrame(rows).to_csv(cfg.results_dir / "model_layers.csv", index=False)
    plot_architecture(rows, cfg)
    try:  # optional Graphviz rendering (requires the system 'graphviz' package)
        import tensorflow as tf

        tf.keras.utils.plot_model(model, to_file=str(cfg.plots_dir / "cnn_architecture_keras.png"),
                                  show_shapes=True, show_layer_names=True, dpi=200)
    except Exception as exc:  # noqa: BLE001
        log.info("Keras plot_model skipped (%s); matplotlib diagram was generated instead.", type(exc).__name__)

    blocks = _blocks_from_model(rows)
    info = {"parameters": params, "gradcam_layer": gradcam_layer, "blocks": [
        {"block": b["key"], "output_shape": b["output_shape"], "params": b["params"]} for b in blocks]}
    save_json(info, cfg.results_dir / "model_architecture.json")
    if cfg.run_name == "full":
        _write_markdown(rows, blocks, params, gradcam_layer, cfg)
    return info


def _write_markdown(rows, blocks, params, gradcam_layer, cfg: Config) -> None:
    layer_md = "\n".join(
        f"| {r['layer']} | {r['type']} | {r['output_shape']} | {r['trainable_params']:,} | {r['non_trainable_params']:,} |"
        for r in rows)
    block_md = "\n".join(f"| {b['key']} | {b['output_shape']} | {b['params']:,} |" for b in blocks)
    md = f"""# CNN Architecture

*Auto-generated from the Keras model by `python main.py --mode train`. Shapes exclude the batch dimension.*

## Overview

A custom convolutional neural network trained **from scratch** (no pre-trained weights).

* Input: {cfg.input_shape[0]} x {cfg.input_shape[1]} x {cfg.input_shape[2]} RGB image scaled to [0, 1]
* Four convolutional blocks with {cfg.conv_filters} filters and {cfg.convs_per_block} 3x3 convolutions per block
  (each convolution followed by Batch Normalisation and ReLU, each block ended by 2x2 max pooling)
* Spatial dropout ({cfg.spatial_dropout}) after blocks 2-4
* Global Average Pooling -> Dense({cfg.dense_units}) -> BN -> ReLU -> Dropout({cfg.dropout_rate}) -> Dense({cfg.num_classes}) -> Softmax
* L2 weight decay {cfg.l2_weight_decay} on convolution and dense kernels
* Total parameters: **{params['total']:,}** (trainable: {params['trainable']:,}; non-trainable BN statistics: {params['non_trainable']:,})
* Grad-CAM target layer: `{gradcam_layer}`

![CNN architecture](../results/plots/cnn_architecture.png)

```mermaid
flowchart LR
    A["Input 224x224x3"] --> B1["Block 1: Conv 32, BN, ReLU, MaxPool -> 112x112x32"]
    B1 --> B2["Block 2: 2x Conv 64, BN, ReLU, MaxPool, SpatialDropout -> 56x56x64"]
    B2 --> B3["Block 3: 2x Conv 128, BN, ReLU, MaxPool, SpatialDropout -> 28x28x128"]
    B3 --> B4["Block 4: 2x Conv 256, BN, ReLU, MaxPool, SpatialDropout -> 14x14x256"]
    B4 --> G["Global Average Pooling -> 256"]
    G --> D["Dense 256, BN, ReLU, Dropout 0.5"]
    D --> O["Dense 4 + Softmax"]
```

## Design rationale

* **Stacked 3x3 convolutions (blocks 2-4).** Two 3x3 convolutions cover the receptive field of one 5x5
  convolution with fewer parameters and an additional non-linearity; this enlarges the final receptive
  field so that high-level features can cover an entire tumour region. Block 1 uses a single convolution
  because full-resolution convolutions dominate the computational cost.
* **Batch Normalisation** stabilises and accelerates training; convolutions therefore have no bias.
* **Global Average Pooling** replaces flattening, which reduces the head to {cfg.conv_filters[-1]} x {cfg.dense_units}
  weights, limits over-fitting, and preserves spatial feature maps for Grad-CAM.
* **Regularisation**: L2 weight decay, spatial dropout and 50 % dropout in the classifier head, together
  with training-only data augmentation.

## Per-block summary

| Block | Output shape | Parameters |
|---|---|---|
{block_md}

## Layer-by-layer table

| Layer | Type | Output shape | Trainable params | Non-trainable params |
|---|---|---|---|---|
{layer_md}

The same table is available as `results/model_layers.csv`.
"""
    path = cfg.docs_dir / "CNN_Architecture.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(md, encoding="utf-8")
