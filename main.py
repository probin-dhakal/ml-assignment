"""
Command-line entry point for the Brain Tumor MRI CNN project.

Examples
--------
    python main.py --mode inspect
    python main.py --mode train                    # full experiment
    python main.py --mode train --smoke            # quick pipeline check (writes to smoke_test/)
    python main.py --mode evaluate
    python main.py --mode predict --image path/to/image.jpg
    python main.py --mode gradcam --image path/to/image.jpg
    python main.py --mode gradcam                  # Grad-CAM gallery from the test set
    python main.py --mode all                      # inspect -> train -> evaluate -> gradcam
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import PROJECT_ROOT, Config, smoke_config
from src.utils import get_logger

log = get_logger()


def build_config(args: argparse.Namespace) -> Config:
    cfg = smoke_config() if args.smoke else Config()
    if args.no_leakage_control:
        # Ablation: use the official Training folder without removing train/test near-duplicates.
        cfg.remove_train_test_overlap = False
        cfg.run_name = "no_leakage_control" if not args.smoke else cfg.run_name
        if not args.output_dir and not args.smoke:
            cfg.output_root = PROJECT_ROOT / "experiments" / "no_leakage_control"
    if args.output_dir:
        cfg.output_root = Path(args.output_dir).resolve()
        if cfg.run_name == "full":
            cfg.run_name = cfg.output_root.name
    overrides = {"epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.lr,
                 "seed": args.seed, "dataset_dir": Path(args.dataset_dir).resolve() if args.dataset_dir else None}
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)
    if args.image_size:
        cfg.image_size = (args.image_size, args.image_size)
    return cfg


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Brain Tumor Classification from MRI Images Using a Custom CNN")
    p.add_argument("--mode", required=True, choices=["inspect", "train", "evaluate", "predict", "gradcam", "all"])
    p.add_argument("--image", help="MRI image path (predict / gradcam)")
    p.add_argument("--model", help="Optional .keras model path for predict")
    p.add_argument("--smoke", action="store_true", help="Small, fast run for pipeline verification (outputs in smoke_test/)")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float, help="Initial learning rate")
    p.add_argument("--image-size", type=int, help="Square input size (default 224)")
    p.add_argument("--seed", type=int)
    p.add_argument("--dataset-dir", help="Override automatic dataset discovery")
    p.add_argument("--output-dir", help="Root folder for models/, results/, logs/ (default: project root)")
    p.add_argument("--no-leakage-control", action="store_true",
                   help="Ablation: keep training images that near-duplicate test images")
    p.add_argument("--force-audit", action="store_true", help="Re-run the image audit instead of using the cache")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = build_config(args)
    if cfg.run_name != "full":
        log.warning("Run '%s': outputs go to %s - NOT the main experiment.", cfg.run_name, cfg.output_root)

    try:
        if args.mode in ("inspect", "all"):
            from src.dataset_report import run_inspection

            run_inspection(cfg, force_audit=args.force_audit)
        if args.mode in ("train", "all"):
            from src.train import train

            train(cfg)
        if args.mode in ("evaluate", "all"):
            from src.evaluate import evaluate

            evaluate(cfg)
        if args.mode == "predict":
            if not args.image:
                log.error("--image is required for --mode predict")
                return 2
            from src.predict import format_prediction, predict_image

            model = None
            if args.model:
                from src.model import load_trained_model

                model = load_trained_model(args.model)
            print(format_prediction(predict_image(args.image, cfg, model)))
        if args.mode in ("gradcam", "all"):
            from src.gradcam import explain_image, gradcam_gallery

            if args.image:
                explain_image(args.image, cfg)
            else:
                gradcam_gallery(cfg)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        log.error("%s: %s", type(exc).__name__, exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
