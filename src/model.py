"""
Custom CNN for 4-class brain-tumour MRI classification (built from scratch).

Architecture (default configuration)::

    Input 224x224x3
    Block 1 : Conv3x3(32)              -> BN -> ReLU -> MaxPool2x2         -> 112x112x32
    Block 2 : [Conv3x3(64)  -> BN -> ReLU] x2 -> MaxPool2x2 -> SpatialDrop -> 56x56x64
    Block 3 : [Conv3x3(128) -> BN -> ReLU] x2 -> MaxPool2x2 -> SpatialDrop -> 28x28x128
    Block 4 : [Conv3x3(256) -> BN -> ReLU] x2 -> MaxPool2x2 -> SpatialDrop -> 14x14x256
    Head    : GlobalAveragePooling -> Dense(256) -> BN -> ReLU -> Dropout(0.5)
              -> Dense(4) -> Softmax

Design rationale
----------------
* The four-block 32/64/128/256 progression follows the suggested baseline.
* Blocks 2-4 stack two 3x3 convolutions (VGG style). Two 3x3 convolutions have
  the receptive field of one 5x5 convolution with fewer parameters and an extra
  non-linearity, enlarging the final receptive field so features can cover a
  whole tumour region. Block 1 keeps one convolution because convolutions at
  full 224x224 resolution are the most expensive.
* Convolutions have no bias because the following BatchNorm adds a learnable
  shift.
* Global Average Pooling instead of Flatten drastically reduces the number of
  parameters in the head (less over-fitting) and keeps spatial feature maps
  that Grad-CAM can use.
* Regularisation: L2 weight decay, light spatial dropout after deeper blocks,
  and 50 % dropout in the classifier head.
"""
from __future__ import annotations

from typing import List

import tensorflow as tf
from tensorflow.keras import layers, regularizers

from .config import Config


def _conv_bn_relu(x, filters: int, kernel_size: int, l2: float, name: str):
    x = layers.Conv2D(filters, kernel_size, padding="same", use_bias=False,
                      kernel_initializer="he_normal",
                      kernel_regularizer=regularizers.l2(l2) if l2 else None,
                      name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(name=f"{name}_relu")(x)


def build_cnn(cfg: Config) -> tf.keras.Model:
    """Build the (uncompiled) custom CNN described in the module docstring."""
    if len(cfg.conv_filters) != len(cfg.convs_per_block):
        raise ValueError("conv_filters and convs_per_block must have the same length")
    inputs = layers.Input(shape=cfg.input_shape, name="mri_input")
    x = inputs
    for b, (filters, n_convs) in enumerate(zip(cfg.conv_filters, cfg.convs_per_block), start=1):
        for k in range(1, n_convs + 1):
            x = _conv_bn_relu(x, filters, cfg.kernel_size, cfg.l2_weight_decay, name=f"block{b}_{k}")
        x = layers.MaxPooling2D(2, name=f"block{b}_pool")(x)
        if b > 1 and cfg.spatial_dropout > 0:
            x = layers.SpatialDropout2D(cfg.spatial_dropout, name=f"block{b}_spatial_dropout")(x)

    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(cfg.dense_units, use_bias=False,
                     kernel_regularizer=regularizers.l2(cfg.l2_weight_decay) if cfg.l2_weight_decay else None,
                     name="fc1")(x)
    x = layers.BatchNormalization(name="fc1_bn")(x)
    x = layers.ReLU(name="fc1_relu")(x)
    x = layers.Dropout(cfg.dropout_rate, name="fc1_dropout")(x)
    outputs = layers.Dense(cfg.num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="BrainTumorCNN")


def compile_model(model: tf.keras.Model, cfg: Config) -> tf.keras.Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def last_conv_feature_layer(model: tf.keras.Model) -> str:
    """Name of the last layer producing a 4-D feature map (target for Grad-CAM).

    We use the output of the final ReLU in the last convolutional block (before
    pooling), i.e. the highest-level spatial features.
    """
    for layer in reversed(model.layers):
        shape = getattr(layer, "output", None)
        if shape is not None and len(layer.output.shape) == 4 and layer.name.endswith("_relu"):
            return layer.name
    raise ValueError("No convolutional feature layer found for Grad-CAM")


def layer_table(model: tf.keras.Model) -> List[dict]:
    """Layer-by-layer description: name, type, output shape and parameter counts."""
    rows = []
    for layer in model.layers:
        trainable = int(sum(tf.size(w).numpy() for w in layer.trainable_weights))
        non_trainable = int(sum(tf.size(w).numpy() for w in layer.non_trainable_weights))
        out_shape = tuple(layer.output.shape[1:]) if hasattr(layer, "output") else ()
        rows.append({
            "layer": layer.name,
            "type": layer.__class__.__name__,
            "output_shape": "x".join(str(s) for s in out_shape),
            "trainable_params": trainable,
            "non_trainable_params": non_trainable,
        })
    return rows


def parameter_counts(model: tf.keras.Model) -> dict:
    trainable = int(sum(tf.size(w).numpy() for w in model.trainable_weights))
    non_trainable = int(sum(tf.size(w).numpy() for w in model.non_trainable_weights))
    return {"trainable": trainable, "non_trainable": non_trainable, "total": trainable + non_trainable}


def load_trained_model(path) -> tf.keras.Model:
    """Load a saved .keras model, with a clear error if it does not exist."""
    from pathlib import Path

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Trained model not found at {path}. Run 'python main.py --mode train' first.")
    return tf.keras.models.load_model(path, compile=False)
