"""
Grad-CAM (Selvaraju et al., 2017) for the custom CNN.

The class-discriminative heat-map is computed from the gradients of the class
*logit* (pre-softmax score, which avoids softmax saturation) with respect to
the feature maps of the last convolutional block (``block4_2_relu``, 14x14).

Usage:
    python main.py --mode gradcam --image path/to/mri.jpg   # one image
    python main.py --mode gradcam                            # gallery from the test set

Grad-CAM heat-maps are an interpretability aid only: they show which image
regions most influenced the network's output, NOT where a tumour is, and they
do not establish clinical validity.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__" and __package__ in (None, ""):  # allow `python src/gradcam.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import src  # noqa: F401

    __package__ = "src"

import argparse

import cv2
import numpy as np
import tensorflow as tf

from .config import CLASS_DISPLAY_NAMES, CLASS_NAMES, Config
from .utils import ensure_dirs, get_logger, savefig, set_plot_style

log = get_logger()


class GradCAM:
    """Grad-CAM for a Keras functional model ending in Dense(softmax)."""

    def __init__(self, model: tf.keras.Model, layer_name: str | None = None):
        from .model import last_conv_feature_layer

        self.model = model
        self.layer_name = layer_name or last_conv_feature_layer(model)
        out_layer = model.get_layer("predictions")
        # Penultimate activations + final Dense weights let us compute logits.
        self.grad_model = tf.keras.Model(model.inputs, [model.get_layer(self.layer_name).output, out_layer.input])
        self.kernel, self.bias = out_layer.kernel, out_layer.bias

    def compute(self, image: np.ndarray, class_index: int | None = None):
        """Return (heatmap in [0,1] at feature-map resolution, probabilities, class_index)."""
        x = tf.convert_to_tensor(image[np.newaxis, ...], dtype=tf.float32)
        with tf.GradientTape() as tape:
            features, penultimate = self.grad_model(x, training=False)
            logits = tf.matmul(penultimate, self.kernel) + self.bias
            probs = tf.nn.softmax(logits)
            if class_index is None:
                class_index = int(tf.argmax(logits[0]))
            score = logits[:, class_index]
        grads = tape.gradient(score, features)                 # (1, h, w, c)
        weights = tf.reduce_mean(grads, axis=(1, 2))            # global-average-pooled gradients
        cam = tf.nn.relu(tf.reduce_sum(features[0] * weights[0], axis=-1)).numpy()
        cam = cam / (cam.max() + 1e-8)
        return cam, probs.numpy()[0], class_index


def overlay_heatmap(image: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
    """Upsample the CAM to image size and blend a JET colour map onto the image (both in [0,1])."""
    h, w = image.shape[:2]
    cam_up = cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    cam_up = np.clip(cam_up, 0, 1)
    heat = cv2.applyColorMap(np.uint8(255 * cam_up), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    overlay = np.clip((1 - alpha) * image + alpha * heat, 0, 1)
    return cam_up, overlay


def explain_image(image_path: str | Path, cfg: Config, gradcam: GradCAM | None = None,
                  out_path: Path | None = None, true_label: str | None = None) -> dict:
    """Create a 3-panel figure (input, heat-map, overlay) for a single image."""
    import matplotlib.pyplot as plt

    from .model import load_trained_model
    from .preprocessing import load_image_for_inference

    set_plot_style()
    gradcam = gradcam or GradCAM(load_trained_model(cfg.best_model_path))
    image = load_image_for_inference(image_path, cfg.image_size)
    cam, probs, idx = gradcam.compute(image)
    cam_up, overlay = overlay_heatmap(image, cam)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7))
    axes[0].imshow(image)
    axes[0].set_title("Input (224x224)" + (f"\nTrue: {true_label}" if true_label else ""), fontsize=10)
    im = axes[1].imshow(cam_up, cmap="jet", vmin=0, vmax=1)
    axes[1].set_title(f"Grad-CAM ({gradcam.layer_name})", fontsize=10)
    axes[2].imshow(overlay)
    axes[2].set_title(f"Pred: {CLASS_DISPLAY_NAMES[idx]} ({probs[idx]:.1%})", fontsize=10)
    for ax in axes:
        ax.axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    fig.text(0.5, -0.02, "Interpretability aid only - not a tumour segmentation or a diagnosis.",
             ha="center", fontsize=8, style="italic")

    out_path = out_path or (cfg.gradcam_dir / f"gradcam_{Path(image_path).stem}")
    ensure_dirs(Path(out_path).parent)
    savefig(fig, Path(out_path))
    log.info("Grad-CAM saved to %s.png  (pred=%s, p=%.3f)", out_path, CLASS_NAMES[idx], probs[idx])
    return {"image": str(image_path), "predicted_class": CLASS_NAMES[idx], "confidence": float(probs[idx]),
            "output": str(Path(out_path).with_suffix(".png"))}


def gradcam_gallery(cfg: Config, per_class: int = 2) -> Path:
    """Grid of Grad-CAM overlays for test images: correct examples per class + misclassified ones."""
    import matplotlib.pyplot as plt
    import pandas as pd

    from .data import abs_path, load_split_manifest
    from .model import load_trained_model
    from .preprocessing import load_image_for_inference

    set_plot_style()
    ensure_dirs(cfg.gradcam_dir)
    pred_path = cfg.results_dir / "test_predictions.csv"
    if pred_path.is_file():
        preds = pd.read_csv(pred_path)
    else:  # fall back to manifest (no correctness info)
        m = load_split_manifest(cfg)
        preds = m[m.subset == "test"][["path", "label"]].assign(correct=True)
    rng = np.random.RandomState(cfg.seed)
    picks = []
    for cls in CLASS_NAMES:
        rows = preds[(preds.label == cls) & (preds.correct)]
        picks += [r for _, r in rows.sample(min(per_class, len(rows)), random_state=rng).iterrows()]
    wrong = preds[~preds.correct.astype(bool)]
    picks += [r for _, r in wrong.sample(min(per_class * 2, len(wrong)), random_state=rng).iterrows()]

    gc = GradCAM(load_trained_model(cfg.best_model_path))
    n = len(picks)
    fig, axes = plt.subplots(2, n, figsize=(2.4 * n, 5.6), squeeze=False)
    for k, r in enumerate(picks):
        image = load_image_for_inference(abs_path(r.path), cfg.image_size)
        cam, probs, idx = gc.compute(image)
        _, overlay = overlay_heatmap(image, cam)
        true_disp = CLASS_DISPLAY_NAMES[CLASS_NAMES.index(r.label)]
        axes[0, k].imshow(image)
        axes[0, k].set_title(f"True: {true_disp}", fontsize=8.5, pad=5)
        axes[1, k].imshow(overlay)
        ok = CLASS_NAMES[idx] == r.label
        axes[1, k].set_title(f"Pred: {CLASS_DISPLAY_NAMES[idx]} ({probs[idx]:.0%})", fontsize=8.5,
                             color="green" if ok else "red", pad=5)
        axes[0, k].axis("off")
        axes[1, k].axis("off")
    fig.suptitle("Grad-CAM on test images (top: input, bottom: overlay; red title = misclassified)", y=1.02, fontsize=12)
    fig.tight_layout(h_pad=1.8, w_pad=0.6)
    out = cfg.gradcam_dir / "gradcam_gallery"
    savefig(fig, out)
    log.info("Grad-CAM gallery saved to %s.png", out)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Grad-CAM visualisation for the brain-tumour CNN.")
    parser.add_argument("--image", default=None, help="MRI image path (omit to build a test-set gallery)")
    args = parser.parse_args(argv)
    cfg = Config()
    try:
        if args.image:
            explain_image(args.image, cfg)
        else:
            gradcam_gallery(cfg)
    except (FileNotFoundError, ValueError) as exc:
        log.error(str(exc))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
