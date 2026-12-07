"""
Single-image inference.

Usage (either form works):
    python src/predict.py --image path/to/mri.jpg
    python main.py --mode predict --image path/to/mri.jpg

The image is preprocessed with exactly the same function used during training
(:func:`src.preprocessing.load_image_for_inference`).

DISCLAIMER: the output is the prediction of a research prototype. It is NOT a
medical diagnosis.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__" and __package__ in (None, ""):  # allow `python src/predict.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import src  # noqa: F401

    __package__ = "src"

import argparse

import numpy as np

from .config import CLASS_DISPLAY_NAMES, CLASS_NAMES, Config
from .utils import get_logger, save_json

log = get_logger()

DISCLAIMER = ("Research prototype output - NOT a medical diagnosis. "
              "Consult a qualified radiologist / physician for clinical interpretation.")


def predict_image(image_path: str | Path, cfg: Config | None = None, model=None) -> dict:
    """Return predicted class, confidence and per-class probabilities for one image."""
    from .model import load_trained_model
    from .preprocessing import load_image_for_inference

    cfg = cfg or Config()
    model = model or load_trained_model(cfg.best_model_path)
    image = load_image_for_inference(image_path, cfg.image_size)
    probs = model.predict(image[np.newaxis, ...], verbose=0)[0].astype(float)
    order = np.argsort(probs)[::-1]
    return {
        "image": str(image_path),
        "predicted_class": CLASS_NAMES[order[0]],
        "predicted_display_name": CLASS_DISPLAY_NAMES[order[0]],
        "confidence": float(probs[order[0]]),
        "probabilities": {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))},
        "ranking": [{"rank": r + 1, "class": CLASS_NAMES[i], "display_name": CLASS_DISPLAY_NAMES[i],
                     "probability": float(probs[i])} for r, i in enumerate(order)],
        "disclaimer": DISCLAIMER,
    }


def format_prediction(result: dict) -> str:
    lines = [
        "=" * 60,
        f"Image            : {result['image']}",
        f"Predicted class  : {result['predicted_display_name']}",
        f"Confidence       : {result['confidence']:.2%}",
        "-" * 60,
        "Ranked class probabilities:",
    ]
    for r in result["ranking"]:
        bar = "#" * int(round(r["probability"] * 30))
        lines.append(f"  {r['rank']}. {r['display_name']:<11} {r['probability']:7.2%}  {bar}")
    lines += ["-" * 60, result["disclaimer"], "=" * 60]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Predict the tumour class of a single MRI image.")
    parser.add_argument("--image", required=True, help="Path to an MRI image (jpg/png/...)")
    parser.add_argument("--model", default=None, help="Path to a .keras model (default: models/best_model.keras)")
    parser.add_argument("--output", default=None, help="Optional path to save the prediction as JSON")
    args = parser.parse_args(argv)

    cfg = Config()
    model = None
    if args.model:
        from .model import load_trained_model

        model = load_trained_model(args.model)
    try:
        result = predict_image(args.image, cfg, model)
    except (FileNotFoundError, ValueError) as exc:
        log.error(str(exc))
        return 1
    print(format_prediction(result))
    if args.output:
        save_json(result, Path(args.output))
        log.info("Saved prediction to %s", args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
