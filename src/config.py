"""
Central configuration for the Brain Tumor MRI CNN project.

All paths are resolved relative to the project root (the parent of ``src/``),
so the project is portable and contains no machine-specific absolute paths.
Every hyper-parameter used in an experiment lives here and is serialised to
``experiment_metadata.json`` at training time for full reproducibility.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

# --------------------------------------------------------------------------- #
# Fixed project locations
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Candidate folder names used for automatic dataset discovery. Matching is
# case-insensitive, so "Training", "train", "TRAIN" etc. are all accepted.
DATASET_DIR_CANDIDATES: Tuple[str, ...] = ("dataset", "data", "Dataset", "brain_tumor_dataset")
TRAIN_DIR_CANDIDATES: Tuple[str, ...] = ("training", "train")
TEST_DIR_CANDIDATES: Tuple[str, ...] = ("testing", "test")

# Canonical class order. The index of each class in this tuple IS the label
# index used by the model. Folder names are mapped onto this order, which keeps
# the class-to-index mapping stable regardless of filesystem ordering.
CLASS_NAMES: Tuple[str, ...] = ("glioma", "meningioma", "notumor", "pituitary")
CLASS_DISPLAY_NAMES: Tuple[str, ...] = ("Glioma", "Meningioma", "No Tumor", "Pituitary")

VALID_IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


@dataclass
class Config:
    """Experiment configuration (all values can be overridden from the CLI)."""

    # ----------------------------- data ---------------------------------- #
    dataset_dir: Optional[Path] = None          # auto-discovered when None
    image_size: Tuple[int, int] = (224, 224)
    channels: int = 3
    validation_split: float = 0.15              # fraction of the official training set
    # Leakage control (see data.py for details). Thresholds were calibrated by
    # visually inspecting candidate pairs at several distances / correlations.
    phash_candidate_threshold: int = 8          # pHash Hamming distance (64-bit) for candidate pairs
    ncc_threshold: float = 0.93                 # NCC of grayscale thumbnails needed to confirm a near duplicate
    ncc_thumbnail_size: int = 64
    remove_train_test_overlap: bool = True      # drop training images that (near-)duplicate test images
    remove_conflicting_labels: bool = True      # drop training duplicates that carry different labels
    deduplicate_train: bool = True              # keep one copy of each exact duplicate group in training

    # ----------------------------- augmentation -------------------------- #
    aug_rotation_degrees: float = 10.0
    aug_zoom: float = 0.10
    aug_shift: float = 0.08                     # fraction of width / height
    aug_horizontal_flip: bool = True            # brain is approximately left/right symmetric
    aug_brightness: float = 0.10                # +/- fraction of [0, 1] range
    aug_contrast: float = 0.10

    # ----------------------------- model --------------------------------- #
    conv_filters: List[int] = field(default_factory=lambda: [32, 64, 128, 256])
    convs_per_block: List[int] = field(default_factory=lambda: [1, 2, 2, 2])
    kernel_size: int = 3
    dense_units: int = 256
    dropout_rate: float = 0.5
    spatial_dropout: float = 0.10               # light dropout after conv blocks 2..4
    l2_weight_decay: float = 1e-4

    # ----------------------------- training ------------------------------ #
    batch_size: int = 32
    epochs: int = 40
    learning_rate: float = 1e-3
    early_stopping_patience: int = 8
    reduce_lr_patience: int = 3
    reduce_lr_factor: float = 0.3
    min_learning_rate: float = 1e-6
    class_weight_mode: str = "auto"             # "auto" | "balanced" | "none"
    class_imbalance_threshold: float = 1.2      # max/min class ratio that triggers weights in "auto"
    seed: int = 42

    # ----------------------------- run control --------------------------- #
    run_name: str = "full"                      # "full" or "smoke"
    max_images_per_class: Optional[int] = None  # subsample (smoke test only)
    output_root: Path = PROJECT_ROOT            # root for models/, results/, logs/

    # ------------------------------------------------------------------ #
    @property
    def input_shape(self) -> Tuple[int, int, int]:
        return (self.image_size[0], self.image_size[1], self.channels)

    @property
    def num_classes(self) -> int:
        return len(CLASS_NAMES)

    @property
    def models_dir(self) -> Path:
        return self.output_root / "models"

    @property
    def results_dir(self) -> Path:
        return self.output_root / "results"

    @property
    def plots_dir(self) -> Path:
        return self.results_dir / "plots"

    @property
    def samples_dir(self) -> Path:
        return self.results_dir / "sample_predictions"

    @property
    def gradcam_dir(self) -> Path:
        return self.results_dir / "gradcam"

    @property
    def dataset_report_dir(self) -> Path:
        return self.results_dir / "dataset_analysis"

    @property
    def logs_dir(self) -> Path:
        return self.output_root / "logs"

    @property
    def docs_dir(self) -> Path:
        return PROJECT_ROOT / "docs" if self.run_name == "full" else self.output_root / "docs"

    @property
    def best_model_path(self) -> Path:
        return self.models_dir / "best_model.keras"

    @property
    def split_manifest_path(self) -> Path:
        return self.results_dir / "data_splits.csv"

    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, Path):
                try:
                    d[k] = str(v.relative_to(PROJECT_ROOT)) or "."
                except ValueError:
                    d[k] = str(v)
        d["input_shape"] = list(self.input_shape)
        d["class_names"] = list(CLASS_NAMES)
        return d


def smoke_config(**overrides) -> Config:
    """A small, fast configuration used only to verify the pipeline end-to-end.

    Results from this configuration are written to ``smoke_test/`` and must NOT
    be reported as experimental results.
    """
    cfg = Config(
        run_name="smoke",
        epochs=2,
        batch_size=16,
        max_images_per_class=60,
        output_root=PROJECT_ROOT / "smoke_test",
        early_stopping_patience=2,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg
