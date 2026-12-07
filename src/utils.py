"""Generic helpers: reproducibility, logging, I/O, timing and plotting style."""
from __future__ import annotations

import json
import logging
import os
import platform
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

# Keep library caches inside the project (portable, works on read-only homes)
# and silence TensorFlow's C++ info logs.
_CACHE = Path(__file__).resolve().parent.parent / ".cache"
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE / "matplotlib"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

LOGGER_NAME = "brain_tumor_cnn"


def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    """Return a module-wide logger that prints concise timestamped messages."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and TensorFlow for reproducible experiments.

    Note: bit-exact determinism on every hardware back-end is not guaranteed by
    TensorFlow, but seeding makes splits, initialisation and augmentation
    sequences repeatable.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
    except ImportError:  # data inspection does not require TensorFlow
        pass


def ensure_dirs(*paths: Path) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def _json_default(obj: Any):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def save_json(data: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=_json_default)


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@contextmanager
def timer(label: str, logger: logging.Logger | None = None) -> Iterator[dict]:
    """Context manager that measures wall-clock time; result stored in dict['seconds']."""
    out: dict = {}
    start = time.perf_counter()
    try:
        yield out
    finally:
        out["seconds"] = time.perf_counter() - start
        (logger or get_logger()).info("%s finished in %.1f s", label, out["seconds"])


def environment_info() -> dict:
    """Capture software / hardware versions for the experiment record."""
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy": np.__version__,
    }
    for mod in ("tensorflow", "sklearn", "pandas", "matplotlib", "seaborn", "PIL", "cv2"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "unknown")
        except ImportError:
            info[mod] = "not installed"
    try:
        import tensorflow as tf

        info["tf_devices"] = [d.device_type + ":" + d.name for d in tf.config.list_physical_devices()]
    except ImportError:
        pass
    return info


def set_plot_style() -> None:
    """Publication-friendly matplotlib defaults (300 dpi, serif-free, readable fonts)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )


def savefig(fig, path: Path) -> None:
    """Save a figure as PNG (300 dpi) and PDF (vector, for LaTeX/IEEE papers)."""
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
