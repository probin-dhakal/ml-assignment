"""
Image preprocessing and augmentation.

A single function, :func:`load_and_preprocess`, is used for training,
validation, testing, single-image prediction and Grad-CAM. This guarantees that
inference-time preprocessing is *exactly* identical to training-time
preprocessing:

    file bytes -> decode (3 channels, RGB) -> bilinear resize to 224x224
               -> float32 in [0, 1]

Augmentation is implemented with Keras preprocessing layers and is applied
**only** to the training ``tf.data`` pipeline (never to validation/test data
and never inside the saved model).
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import tensorflow as tf
from PIL import Image

from .config import Config

RESIZE_METHOD = "bilinear"


def _resize_and_normalize(image_uint8: tf.Tensor, image_size: Tuple[int, int]) -> tf.Tensor:
    """uint8 HxWx3 tensor -> float32 [0, 1] tensor of shape (*image_size, 3)."""
    image = tf.image.resize(image_uint8, image_size, method=RESIZE_METHOD, antialias=True)
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.clip_by_value(image, 0.0, 1.0)
    image.set_shape((image_size[0], image_size[1], 3))
    return image


def decode_image_tf(path: tf.Tensor) -> tf.Tensor:
    """Read and decode an image file into a uint8 RGB tensor (graph-compatible)."""
    raw = tf.io.read_file(path)
    # channels=3 converts grayscale MRI JPEGs to 3-channel RGB by replication.
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    return image


def load_and_preprocess(path: tf.Tensor, image_size: Tuple[int, int]) -> tf.Tensor:
    """Graph-mode preprocessing used by the tf.data pipelines."""
    return _resize_and_normalize(decode_image_tf(path), image_size)


def load_image_for_inference(path: str | Path, image_size: Tuple[int, int]) -> np.ndarray:
    """Eager-mode preprocessing for a single image (prediction / Grad-CAM).

    Uses exactly the same decode + resize + normalisation operations as the
    training pipeline. If TensorFlow cannot decode the format (e.g. TIFF), the
    image is decoded with Pillow, converted to RGB, and then passed through the
    *same* resize/normalise function.

    Returns a float32 array of shape (H, W, 3) in [0, 1].
    Raises FileNotFoundError / ValueError for missing or unreadable files.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    try:
        image = decode_image_tf(tf.constant(str(path)))
    except (tf.errors.InvalidArgumentError, tf.errors.NotFoundError):
        try:
            with Image.open(path) as im:
                image = tf.convert_to_tensor(np.asarray(im.convert("RGB"), dtype=np.uint8))
        except Exception as exc:  # noqa: BLE001 - re-raise with a clear message
            raise ValueError(f"Unreadable or corrupted image: {path} ({exc})") from exc
    return _resize_and_normalize(image, image_size).numpy()


def build_augmentation(cfg: Config) -> tf.keras.Sequential:
    """Mild, anatomy-preserving augmentation for MRI slices.

    * Rotation of +/-10 deg, zoom of +/-10 %, shifts of +/-8 %: simulate small
      differences in head positioning inside the scanner.
    * Horizontal flip: the brain is approximately bilaterally symmetric and
      tumour laterality is not part of the class label, so a left/right flip
      yields a plausible MRI slice of the same class. Vertical flips are NOT
      used because they would produce anatomically implausible images.
    * Small brightness / contrast jitter: simulates scanner intensity
      variations without destroying tissue contrast.
    * Empty regions created by geometric transforms are filled with black,
      matching the MRI background.
    """
    layers = tf.keras.layers
    seed = cfg.seed
    aug = []
    if cfg.aug_horizontal_flip:
        aug.append(layers.RandomFlip("horizontal", seed=seed))
    if cfg.aug_rotation_degrees > 0:
        aug.append(layers.RandomRotation(cfg.aug_rotation_degrees / 360.0, fill_mode="constant", fill_value=0.0, seed=seed))
    if cfg.aug_zoom > 0:
        aug.append(layers.RandomZoom(cfg.aug_zoom, fill_mode="constant", fill_value=0.0, seed=seed))
    if cfg.aug_shift > 0:
        aug.append(layers.RandomTranslation(cfg.aug_shift, cfg.aug_shift, fill_mode="constant", fill_value=0.0, seed=seed))
    if cfg.aug_brightness > 0:
        aug.append(layers.RandomBrightness(cfg.aug_brightness, value_range=(0.0, 1.0), seed=seed))
    if cfg.aug_contrast > 0:
        aug.append(layers.RandomContrast(cfg.aug_contrast, seed=seed))
    return tf.keras.Sequential(aug, name="mri_augmentation")


def augmentation_description(cfg: Config) -> dict:
    return {
        "horizontal_flip": cfg.aug_horizontal_flip,
        "vertical_flip": False,
        "rotation_degrees": cfg.aug_rotation_degrees,
        "zoom_fraction": cfg.aug_zoom,
        "shift_fraction": cfg.aug_shift,
        "brightness_fraction": cfg.aug_brightness,
        "contrast_fraction": cfg.aug_contrast,
        "fill_mode": "constant (black)",
        "applied_to": "training split only",
    }
