"""
Evaluation of the best saved model on the independent (official) test set.

Every number written by this module is computed from the model's actual
predictions on the test images listed in ``results/data_splits.csv``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from .config import CLASS_DISPLAY_NAMES, CLASS_NAMES, Config
from .data import _rel, abs_path, load_split_manifest, make_tf_dataset
from .utils import ensure_dirs, get_logger, load_json, save_json, savefig, set_plot_style, timer

log = get_logger()


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_confusion(cm: np.ndarray, path: Path, normalized: bool) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    data = cm.astype(float) / cm.sum(axis=1, keepdims=True) if normalized else cm
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    sns.heatmap(data, annot=True, fmt=".2%" if normalized else "d", cmap="Blues", cbar=True, square=True,
                xticklabels=CLASS_DISPLAY_NAMES, yticklabels=CLASS_DISPLAY_NAMES, ax=ax,
                vmin=0, vmax=1 if normalized else None, annot_kws={"size": 10})
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Normalized confusion matrix (row %)" if normalized else "Confusion matrix (test set)")
    ax.grid(False)
    savefig(fig, path)


def plot_roc(y_true: np.ndarray, probs: np.ndarray, path: Path) -> dict:
    import matplotlib.pyplot as plt

    y_bin = label_binarize(y_true, classes=list(range(len(CLASS_NAMES))))
    fig, ax = plt.subplots(figsize=(5.8, 5))
    aucs = {}
    for i, name in enumerate(CLASS_DISPLAY_NAMES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        aucs[CLASS_NAMES[i]] = float(auc(fpr, tpr))
        ax.plot(fpr, tpr, lw=1.6, label=f"{name} (AUC = {aucs[CLASS_NAMES[i]]:.4f})")
    fpr_m, tpr_m, _ = roc_curve(y_bin.ravel(), probs.ravel())
    aucs["micro_average"] = float(auc(fpr_m, tpr_m))
    ax.plot(fpr_m, tpr_m, "k--", lw=1.2, label=f"Micro-average (AUC = {aucs['micro_average']:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=0.8, ls=":")
    ax.set_xlim(-0.01, 1.0)
    ax.set_ylim(0.0, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("One-vs-rest ROC curves (test set)")
    ax.legend(loc="lower right", fontsize=9)
    savefig(fig, path)
    return aucs


def plot_sample_predictions(pred_df: pd.DataFrame, path: Path, correct: bool, n: int = 12, seed: int = 42) -> int:
    import matplotlib.pyplot as plt
    from PIL import Image

    subset = pred_df[pred_df.correct == correct]
    if subset.empty:
        log.info("No %s predictions to plot.", "correct" if correct else "incorrect")
        return 0
    if correct:  # stratify by class so every class is represented
        per_cls = max(1, n // len(CLASS_NAMES))
        parts = [
            g.sample(min(len(g), per_cls), random_state=seed)
            for _, g in subset.groupby("label", sort=False)
        ]
        subset = pd.concat(parts, ignore_index=True)
    else:        # most confident mistakes are the most informative
        subset = subset.sort_values("confidence", ascending=False).head(n)
    k = len(subset)
    cols = min(6, k)
    rows = int(np.ceil(k / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.5 * cols, 3.1 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), subset.iterrows()):
        with Image.open(abs_path(r.path)) as im:
            ax.imshow(im.convert("RGB"))
        color = "green" if correct else "red"
        ax.set_title(f"True: {r.true_display}\nPred: {r.pred_display} ({r.confidence:.1%})", fontsize=8.5, color=color, pad=6)
    fig.suptitle(("Correct" if correct else "Incorrect (most confident)") + " test-set predictions", y=1.02, fontsize=12)
    fig.tight_layout(h_pad=1.6, w_pad=0.8)
    savefig(fig, path)
    return k


# --------------------------------------------------------------------------- #
# Main evaluation
# --------------------------------------------------------------------------- #
def evaluate(cfg: Config) -> dict:
    from .model import load_trained_model

    set_plot_style()
    ensure_dirs(cfg.results_dir, cfg.plots_dir, cfg.samples_dir)

    manifest = load_split_manifest(cfg)
    test_df = manifest[manifest.subset == "test"].reset_index(drop=True)
    if test_df.empty:
        raise RuntimeError("The split manifest contains no test images.")
    # Guard: evaluation must only use images from the official Testing folder.
    assert (test_df.official_split == "test").all(), "Non-test images found in the evaluation set"
    missing = [p for p in test_df.path if not abs_path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} test images listed in the manifest are missing, e.g. {missing[:3]}")
    log.info("Evaluating on %d official test images", len(test_df))

    model = load_trained_model(cfg.best_model_path)
    assert model.output_shape[-1] == len(CLASS_NAMES)
    ds = make_tf_dataset(test_df, cfg, training=False)
    with timer("Test-set inference", log) as t:
        probs = model.predict(ds, verbose=0)
    y_true = test_df.label_idx.to_numpy()
    y_pred = probs.argmax(axis=1)
    assert len(probs) == len(y_true)

    # ----------------------------------------------------------- metrics
    p_mac, r_mac, f_mac, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    report = classification_report(y_true, y_pred, target_names=list(CLASS_DISPLAY_NAMES), digits=4,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    aucs = plot_roc(y_true, probs, cfg.plots_dir / "roc_curves")
    macro_auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))

    # Sub-group analysis: test images that had a near-duplicate in the ORIGINAL
    # training folder (those training copies were removed before training).
    train_groups = set(manifest.loc[manifest.official_split == "train", "near_group"])
    had_dup = test_df.near_group.isin(train_groups).to_numpy()
    subgroup = {
        "test_images_with_near_duplicate_in_original_training_folder": {
            "count": int(had_dup.sum()),
            "accuracy": float(accuracy_score(y_true[had_dup], y_pred[had_dup])) if had_dup.any() else None},
        "test_images_without_near_duplicate": {
            "count": int((~had_dup).sum()),
            "accuracy": float(accuracy_score(y_true[~had_dup], y_pred[~had_dup])) if (~had_dup).any() else None},
    }

    metrics = {
        "run_name": cfg.run_name,
        "is_smoke_test": cfg.run_name != "full",
        "model_path": str(_rel(cfg.best_model_path)),
        "test_images": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(p_mac), "recall_macro": float(r_mac), "f1_macro": float(f_mac),
        "precision_weighted": float(p_w), "recall_weighted": float(r_w), "f1_weighted": float(f_w),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "matthews_corrcoef": float(matthews_corrcoef(y_true, y_pred)),
        "log_loss": float(log_loss(y_true, probs, labels=list(range(len(CLASS_NAMES))))),
        "roc_auc_macro_ovr": macro_auc,
        "roc_auc_per_class": aucs,
        "per_class": {CLASS_NAMES[i]: {k: float(v) for k, v in report[d].items()} for i, d in enumerate(CLASS_DISPLAY_NAMES)},
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": list(CLASS_NAMES),
        "misclassified": int((y_true != y_pred).sum()),
        "inference_seconds": round(t["seconds"], 2),
        "subgroup_analysis": subgroup,
    }

    # ----------------------------------------------------------- export
    save_json(metrics, cfg.results_dir / "metrics.json")
    save_json(report, cfg.results_dir / "classification_report.json")
    rep_df = pd.DataFrame(report).T
    rep_df.index.name = "class"
    rep_df.to_csv(cfg.results_dir / "classification_report.csv", float_format="%.4f")
    pd.DataFrame(cm, index=CLASS_DISPLAY_NAMES, columns=CLASS_DISPLAY_NAMES).to_csv(cfg.results_dir / "confusion_matrix.csv")
    pd.DataFrame([{k: v for k, v in metrics.items() if not isinstance(v, (dict, list))}]).to_csv(
        cfg.results_dir / "metrics.csv", index=False, float_format="%.6f")

    plot_confusion(cm, cfg.results_dir / "confusion_matrix", normalized=False)
    plot_confusion(cm, cfg.plots_dir / "confusion_matrix_normalized", normalized=True)

    pred_df = test_df[["path", "label", "label_idx"]].copy()
    pred_df["pred_idx"] = y_pred
    pred_df["pred_label"] = [CLASS_NAMES[i] for i in y_pred]
    pred_df["true_display"] = [CLASS_DISPLAY_NAMES[i] for i in y_true]
    pred_df["pred_display"] = [CLASS_DISPLAY_NAMES[i] for i in y_pred]
    pred_df["confidence"] = probs.max(axis=1)
    pred_df["correct"] = y_true == y_pred
    for i, c in enumerate(CLASS_NAMES):
        pred_df[f"prob_{c}"] = probs[:, i]
    pred_df.to_csv(cfg.results_dir / "test_predictions.csv", index=False, float_format="%.6f")
    plot_sample_predictions(pred_df, cfg.samples_dir / "correct_predictions", correct=True, seed=cfg.seed)
    plot_sample_predictions(pred_df, cfg.samples_dir / "incorrect_predictions", correct=False, seed=cfg.seed)

    log.info("Test accuracy %.4f | macro P %.4f R %.4f F1 %.4f | macro AUC %.4f",
             metrics["accuracy"], p_mac, r_mac, f_mac, macro_auc)
    if cfg.run_name == "full":
        write_results_markdown(metrics, rep_df, cfg)
    return metrics


def write_results_markdown(metrics: dict, rep_df: pd.DataFrame, cfg: Config) -> None:
    meta_path = cfg.results_dir / "experiment_metadata.json"
    meta = load_json(meta_path) if meta_path.is_file() else {}
    c = meta.get("config", {})
    rows = "\n".join(
        f"| {idx} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1-score']:.4f} | {int(r['support'])} |"
        for idx, r in rep_df.iterrows() if idx != "accuracy")
    cm = np.array(metrics["confusion_matrix"])
    cm_md = "| True \\ Pred | " + " | ".join(CLASS_DISPLAY_NAMES) + " |\n|---|" + "---|" * len(CLASS_NAMES) + "\n"
    cm_md += "\n".join(f"| {CLASS_DISPLAY_NAMES[i]} | " + " | ".join(str(v) for v in cm[i]) + " |" for i in range(len(cm)))
    auc_md = "\n".join(f"| {k} | {v:.4f} |" for k, v in metrics["roc_auc_per_class"].items())
    sg = metrics["subgroup_analysis"]
    sg_a = sg["test_images_with_near_duplicate_in_original_training_folder"]
    sg_b = sg["test_images_without_near_duplicate"]
    ss = meta.get("split_sizes", {})

    md = f"""# Experimental Results

*Auto-generated by `python main.py --mode evaluate` from the actual predictions of
`{metrics['model_path']}` on the official test set. No value in this file was edited manually.*

## 1. Experimental setup

| Item | Value |
|---|---|
| Training / validation / test images | {ss.get('train', 'n/a')} / {ss.get('val', 'n/a')} / {ss.get('test', 'n/a')} |
| Input size | {c.get('image_size', 'n/a')} RGB, scaled to [0, 1] |
| Optimizer | Adam, initial learning rate {c.get('learning_rate', 'n/a')} |
| Batch size | {c.get('batch_size', 'n/a')} |
| Max epochs / epochs run / best epoch | {c.get('epochs', 'n/a')} / {meta.get('epochs_completed', 'n/a')} / {meta.get('best_epoch', 'n/a')} |
| Loss | Sparse categorical cross-entropy |
| Class weights | {meta.get('class_weights')} |
| Callbacks | EarlyStopping (patience {c.get('early_stopping_patience')}), ReduceLROnPlateau (factor {c.get('reduce_lr_factor')}, patience {c.get('reduce_lr_patience')}), ModelCheckpoint (val_loss) |
| Training time | {meta.get('training_minutes', 'n/a')} min on {meta.get('environment', {}).get('platform', 'n/a')} |
| Best validation accuracy / loss | {meta.get('best_val_accuracy', float('nan')):.4f} / {meta.get('best_val_loss', float('nan')):.4f} |
| Trainable parameters | {meta.get('model', {}).get('parameters', {}).get('trainable', 'n/a')} |
| Random seed | {c.get('seed', 'n/a')} |

## 2. Overall test-set performance ({metrics['test_images']} images)

| Metric | Value |
|---|---|
| Accuracy | **{metrics['accuracy']:.4f}** |
| Balanced accuracy | {metrics['balanced_accuracy']:.4f} |
| Precision (macro) | {metrics['precision_macro']:.4f} |
| Recall (macro) | {metrics['recall_macro']:.4f} |
| F1-score (macro) | {metrics['f1_macro']:.4f} |
| Precision / Recall / F1 (weighted) | {metrics['precision_weighted']:.4f} / {metrics['recall_weighted']:.4f} / {metrics['f1_weighted']:.4f} |
| Cohen's kappa | {metrics['cohen_kappa']:.4f} |
| Matthews correlation coefficient | {metrics['matthews_corrcoef']:.4f} |
| ROC-AUC (macro, one-vs-rest) | {metrics['roc_auc_macro_ovr']:.4f} |
| Log loss | {metrics['log_loss']:.4f} |
| Misclassified images | {metrics['misclassified']} |

## 3. Per-class results

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
{rows}

## 4. Confusion matrix

{cm_md}

![Confusion matrix](../results/confusion_matrix.png)
![Normalized confusion matrix](../results/plots/confusion_matrix_normalized.png)

## 5. ROC / AUC (one-vs-rest)

| Class | AUC |
|---|---|
{auc_md}

![ROC curves](../results/plots/roc_curves.png)

## 6. Training curves

![Accuracy](../results/plots/training_accuracy.png)
![Loss](../results/plots/training_loss.png)
![Learning rate](../results/plots/training_learning_rate.png)

## 7. Leakage sub-group analysis

Training images that were near-duplicates of test images were removed **before** training. The table
shows test accuracy separately for test images that originally had a near-duplicate in the Training
folder and those that did not.

| Test subgroup | Images | Accuracy |
|---|---|---|
| Had a near-duplicate in the original Training folder | {sg_a['count']} | {sg_a['accuracy'] if sg_a['accuracy'] is None else f"{sg_a['accuracy']:.4f}"} |
| No near-duplicate in the Training folder | {sg_b['count']} | {sg_b['accuracy'] if sg_b['accuracy'] is None else f"{sg_b['accuracy']:.4f}"} |

## 8. Sample predictions

![Correct](../results/sample_predictions/correct_predictions.png)
![Incorrect](../results/sample_predictions/incorrect_predictions.png)

Per-image probabilities: `results/test_predictions.csv`.

> These results come from a research prototype evaluated on one public dataset. They do not
> demonstrate clinical validity and must not be used for diagnosis.
"""
    path = cfg.docs_dir / "Experimental_Results.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(md, encoding="utf-8")
    log.info("Wrote %s", _rel(path))
