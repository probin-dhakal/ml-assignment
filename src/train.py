"""
Model training pipeline.

Steps: seed -> prepare leakage-aware splits -> tf.data pipelines -> build and
compile CNN -> train with EarlyStopping / ModelCheckpoint / ReduceLROnPlateau
-> save best model, history, curves, architecture documentation and
experiment metadata.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASS_DISPLAY_NAMES, CLASS_NAMES, Config
from .data import _rel, make_tf_dataset, prepare_dataframe, split_counts
from .preprocessing import augmentation_description
from .utils import (
    ensure_dirs,
    environment_info,
    get_logger,
    save_json,
    savefig,
    set_global_seed,
    set_plot_style,
    timer,
)

log = get_logger()


def compute_class_weights(train_labels: np.ndarray, cfg: Config) -> dict | None:
    """Balanced class weights, used only when the class distribution justifies them."""
    counts = np.bincount(train_labels, minlength=cfg.num_classes)
    ratio = counts.max() / max(counts.min(), 1)
    use = cfg.class_weight_mode == "balanced" or (cfg.class_weight_mode == "auto" and ratio > cfg.class_imbalance_threshold)
    log.info("Training class counts %s (max/min ratio %.3f) -> class weights %s",
             dict(zip(CLASS_NAMES, counts.tolist())), ratio, "ON" if use else "OFF")
    if not use:
        return None
    weights = counts.sum() / (cfg.num_classes * counts)
    return {i: float(w) for i, w in enumerate(weights)}


def plot_history(history: pd.DataFrame, cfg: Config, best_epoch: int) -> None:
    import matplotlib.pyplot as plt

    epochs = history.epoch + 1
    for metric, ylabel in (("accuracy", "Accuracy"), ("loss", "Loss")):
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.plot(epochs, history[metric], "o-", ms=3, label=f"Training {ylabel.lower()}")
        ax.plot(epochs, history[f"val_{metric}"], "s-", ms=3, label=f"Validation {ylabel.lower()}")
        ax.axvline(best_epoch, color="gray", ls="--", lw=1, label=f"Best epoch ({best_epoch})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Training and validation {ylabel.lower()}")
        ax.legend()
        savefig(fig, cfg.plots_dir / f"training_{metric}")

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.semilogy(epochs, history["learning_rate"], "o-", ms=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate (log)")
    ax.set_title("Learning-rate schedule (ReduceLROnPlateau)")
    savefig(fig, cfg.plots_dir / "training_learning_rate")


def train(cfg: Config) -> dict:
    import tensorflow as tf

    from .architecture import document_architecture
    from .model import build_cnn, compile_model, load_trained_model, parameter_counts

    set_global_seed(cfg.seed)
    set_plot_style()
    ensure_dirs(cfg.models_dir, cfg.results_dir, cfg.plots_dir, cfg.logs_dir)
    log.info("Run '%s' -> outputs in %s", cfg.run_name, _rel(cfg.output_root))

    # ---------------------------------------------------------------- data
    df, dup_summary, _, layout = prepare_dataframe(cfg)
    df.to_csv(cfg.split_manifest_path, index=False)
    train_df, val_df = df[df.subset == "train"], df[df.subset == "val"]
    counts = split_counts(df)
    log.info("Split sizes: train=%d, val=%d, test=%d (excluded=%d)",
             len(train_df), len(val_df), (df.subset == "test").sum(), (df.subset == "excluded").sum())
    train_ds = make_tf_dataset(train_df, cfg, training=True)
    val_ds = make_tf_dataset(val_df, cfg, training=False)
    class_weight = compute_class_weights(train_df.label_idx.to_numpy(), cfg)

    # ---------------------------------------------------------------- model
    model = compile_model(build_cnn(cfg), cfg)
    model.summary(print_fn=lambda s: log.info(s))
    arch_info = document_architecture(model, cfg)

    history_csv = cfg.logs_dir / "training_history.csv"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(cfg.best_model_path, monitor="val_loss", mode="min",
                                           save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=cfg.early_stopping_patience,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=cfg.reduce_lr_factor,
                                             patience=cfg.reduce_lr_patience, min_lr=cfg.min_learning_rate, verbose=1),
        tf.keras.callbacks.CSVLogger(str(history_csv)),
    ]

    # ---------------------------------------------------------------- train
    started = dt.datetime.now()
    with timer("Training", log) as t:
        hist = model.fit(train_ds, validation_data=val_ds, epochs=cfg.epochs,
                         callbacks=callbacks, class_weight=class_weight, verbose=2)
    history = pd.DataFrame(hist.history)
    history.insert(0, "epoch", np.arange(len(history)))
    if "learning_rate" not in history:
        history["learning_rate"] = np.nan
    history.to_csv(history_csv, index=False)  # overwrite CSVLogger output with the complete record
    best_idx = int(history.val_loss.idxmin())
    best_epoch = best_idx + 1
    plot_history(history, cfg, best_epoch)

    # ------------------------------------------------- verify saved model loads
    reloaded = load_trained_model(cfg.best_model_path)
    assert reloaded.input_shape[1:] == cfg.input_shape, "Saved model has unexpected input shape"
    assert reloaded.output_shape[-1] == cfg.num_classes, "Saved model has unexpected output size"
    probe = next(iter(val_ds))[0][:4]
    diff = float(np.max(np.abs(reloaded.predict(probe, verbose=0) - model.predict(probe, verbose=0))))
    log.info("Reloaded best model verified (max |p_reloaded - p_in_memory| = %.2e)", diff)

    # ---------------------------------------------------------------- metadata
    meta = {
        "project": "Brain Tumor Classification from MRI Images Using CNN",
        "run_name": cfg.run_name,
        "is_smoke_test": cfg.run_name != "full",
        "started_at": started.isoformat(timespec="seconds"),
        "training_seconds": round(t["seconds"], 1),
        "training_minutes": round(t["seconds"] / 60, 2),
        "epochs_requested": cfg.epochs,
        "epochs_completed": int(len(history)),
        "best_epoch": best_epoch,
        "best_val_loss": float(history.val_loss[best_idx]),
        "best_val_accuracy": float(history.val_accuracy[best_idx]),
        "train_accuracy_at_best": float(history.accuracy[best_idx]),
        "final_learning_rate": float(history.learning_rate.iloc[-1]),
        "class_weights": class_weight,
        "split_sizes": {k: int(v) for k, v in counts.loc["Total"].items()},
        "split_per_class": counts.drop(index="Total").to_dict(orient="index"),
        "dataset_root": str(_rel(layout.root)),
        "class_names": list(CLASS_NAMES),
        "class_display_names": list(CLASS_DISPLAY_NAMES),
        "duplicate_summary": dup_summary,
        "preprocessing": {
            "resize": f"{cfg.image_size[0]}x{cfg.image_size[1]} bilinear (antialias)",
            "color": "decoded to 3-channel RGB",
            "normalization": "pixel / 255 -> [0, 1]",
        },
        "augmentation": augmentation_description(cfg),
        "optimizer": {"name": "Adam", "initial_learning_rate": cfg.learning_rate},
        "loss": "sparse_categorical_crossentropy",
        "callbacks": {
            "ModelCheckpoint": "monitor=val_loss, save_best_only",
            "EarlyStopping": f"monitor=val_loss, patience={cfg.early_stopping_patience}, restore_best_weights",
            "ReduceLROnPlateau": f"monitor=val_loss, factor={cfg.reduce_lr_factor}, patience={cfg.reduce_lr_patience}, min_lr={cfg.min_learning_rate}",
        },
        "model": {"parameters": parameter_counts(model), "gradcam_layer": arch_info["gradcam_layer"]},
        "config": cfg.to_dict(),
        "environment": environment_info(),
        "best_model_path": str(_rel(cfg.best_model_path)),
    }
    save_json(meta, cfg.results_dir / "experiment_metadata.json")
    save_json(cfg.to_dict(), cfg.models_dir / "model_config.json")
    log.info("Best epoch %d: val_loss=%.4f val_acc=%.4f", best_epoch, meta["best_val_loss"], meta["best_val_accuracy"])
    return meta
