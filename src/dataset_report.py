"""
Dataset inspection report: statistics, integrity, duplicates and figures.

Run with ``python main.py --mode inspect``. Outputs:

* results/dataset_analysis/dataset_summary.json
* results/dataset_analysis/image_audit.csv          (per-image audit)
* results/dataset_analysis/duplicate_pairs.csv      (all near/exact pairs)
* results/dataset_analysis/split_counts.csv
* results/data_splits.csv                            (train/val/test manifest)
* results/plots/dataset_*.png|pdf                    (figures)
* docs/Dataset_Analysis.md                           (human-readable report)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASS_DISPLAY_NAMES, CLASS_NAMES, Config
from .data import _rel, abs_path, prepare_dataframe, split_counts
from .utils import ensure_dirs, get_logger, save_json, savefig, set_plot_style

log = get_logger()


def _df_to_md(df: pd.DataFrame, index: bool = True) -> str:
    """Minimal Markdown table renderer (avoids the optional 'tabulate' dependency)."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in d.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
    return "\n".join(lines)


def _plot_class_distribution(df: pd.DataFrame, cfg: Config) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    r = df[df.readable.astype(bool)]
    counts = pd.crosstab(r.label, r.official_split).reindex(CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(CLASS_NAMES))
    w = 0.38
    for k, (split, color) in enumerate((("train", "#3274A1"), ("test", "#E1812C"))):
        vals = counts[split].values
        bars = ax.bar(x + (k - 0.5) * w, vals, w, label=f"Official {split}", color=color)
        ax.bar_label(bars, fontsize=9)
    ax.set_xticks(x, CLASS_DISPLAY_NAMES)
    ax.set_ylabel("Number of images")
    ax.set_title("Class distribution of the official dataset splits")
    ax.legend()
    savefig(fig, cfg.plots_dir / "dataset_class_distribution")

    sc = split_counts(df).drop(index="Total")[["train", "val", "test"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    sc.plot(kind="bar", ax=ax, color=["#3274A1", "#3A923A", "#E1812C"], rot=0)
    for c in ax.containers:
        ax.bar_label(c, fontsize=8)
    ax.set_ylabel("Number of images")
    ax.set_title("Images per class in the final train / validation / test subsets")
    ax.legend(["Train", "Validation", "Test"])
    savefig(fig, cfg.plots_dir / "dataset_split_distribution")
    del sns


def _plot_dimensions(df: pd.DataFrame, cfg: Config) -> None:
    import matplotlib.pyplot as plt

    r = df[df.readable.astype(bool)]
    fig, ax = plt.subplots(figsize=(6, 5))
    for cls, disp in zip(CLASS_NAMES, CLASS_DISPLAY_NAMES):
        s = r[r.label == cls]
        ax.scatter(s.width, s.height, s=8, alpha=0.5, label=disp)
    ax.set_xlabel("Width (pixels)")
    ax.set_ylabel("Height (pixels)")
    ax.set_title("Original image dimensions")
    ax.legend(markerscale=2)
    savefig(fig, cfg.plots_dir / "dataset_image_dimensions")


def _plot_samples(df: pd.DataFrame, cfg: Config, per_class: int = 5) -> None:
    import matplotlib.pyplot as plt
    from PIL import Image

    r = df[df.subset == "train"]
    fig, axes = plt.subplots(len(CLASS_NAMES), per_class, figsize=(2.2 * per_class, 2.3 * len(CLASS_NAMES)))
    rng = np.random.RandomState(cfg.seed)
    for i, (cls, disp) in enumerate(zip(CLASS_NAMES, CLASS_DISPLAY_NAMES)):
        paths = r[r.label == cls].path.to_numpy()
        for j, p in enumerate(rng.choice(paths, size=min(per_class, len(paths)), replace=False)):
            ax = axes[i, j]
            with Image.open(abs_path(p)) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if j == 0:
                ax.set_ylabel(disp, fontsize=12)
    fig.suptitle("Representative training MRI slices per class", y=1.0)
    fig.tight_layout()
    savefig(fig, cfg.plots_dir / "dataset_sample_images")


def _plot_duplicate_examples(pairs: pd.DataFrame, cfg: Config, n: int = 6) -> None:
    import matplotlib.pyplot as plt
    from PIL import Image

    cross = pairs[pairs.split_a != pairs.split_b]
    if cross.empty:
        return
    cross = cross.sample(min(n, len(cross)), random_state=cfg.seed).sort_values("ncc", ascending=False)
    fig, axes = plt.subplots(2, len(cross), figsize=(2.4 * len(cross), 5.2), squeeze=False)
    for k, (_, row) in enumerate(cross.iterrows()):
        for r_i, (p, s, lab) in enumerate(((row.path_a, row.split_a, row.label_a), (row.path_b, row.split_b, row.label_b))):
            ax = axes[r_i, k]
            with Image.open(abs_path(p)) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(f"{s}/{lab}\n{Path(p).name}", fontsize=8)
            ax.axis("off")
        axes[1, k].text(0.5, -0.12, f"pHash d={row.hamming}, NCC={row.ncc:.3f}", transform=axes[1, k].transAxes, ha="center", fontsize=8)
    fig.suptitle("Randomly selected train/test near-duplicate pairs (pHash candidates verified by NCC)")
    fig.tight_layout()
    savefig(fig, cfg.plots_dir / "dataset_cross_split_duplicates")


def run_inspection(cfg: Config, force_audit: bool = False) -> dict:
    set_plot_style()
    ensure_dirs(cfg.dataset_report_dir, cfg.plots_dir, cfg.results_dir)
    df, dup_summary, pairs, layout = prepare_dataframe(cfg, force_audit=force_audit)

    r = df[df.readable.astype(bool)]
    official = pd.crosstab(df.label, df.official_split).reindex(CLASS_NAMES)
    counts = split_counts(df)
    corrupted = df[~df.readable.astype(bool)]
    dims = r.groupby(["width", "height"]).size().sort_values(ascending=False)

    summary = {
        "dataset_root": str(_rel(layout.root)),
        "train_dir": str(_rel(layout.train_dir)),
        "test_dir": str(_rel(layout.test_dir)),
        "class_folders": {c: layout.train_class_dirs[c].name for c in CLASS_NAMES},
        "class_to_index": {c: i for i, c in enumerate(CLASS_NAMES)},
        "total_images": int(len(df)),
        "official_train_images": int((df.official_split == "train").sum()),
        "official_test_images": int((df.official_split == "test").sum()),
        "official_per_class": {c: {s: int(official.loc[c, s]) for s in official.columns} for c in CLASS_NAMES},
        "final_subset_counts": {k: int(v) for k, v in counts.loc["Total"].items()},
        "final_per_class": counts.drop(index="Total").to_dict(orient="index"),
        "file_extensions": df.extension.value_counts().to_dict(),
        "image_formats": r["format"].value_counts().to_dict(),
        "color_modes": r["mode"].value_counts().to_dict(),
        "corrupted_images": int(len(corrupted)),
        "corrupted_files": corrupted[["path", "error"]].to_dict(orient="records"),
        "non_image_files_ignored": len(df.attrs.get("non_image_files", [])),
        "dimensions": {
            "unique_sizes": int(len(dims)),
            "width_min": int(r.width.min()), "width_max": int(r.width.max()), "width_mean": float(r.width.mean()),
            "height_min": int(r.height.min()), "height_max": int(r.height.max()), "height_mean": float(r.height.mean()),
            "most_common_sizes": [{"width": int(w), "height": int(h), "count": int(c)} for (w, h), c in dims.head(5).items()],
        },
        "duplicates": dup_summary,
        "exclusions": df[df.subset == "excluded"].exclusion_reason.value_counts().to_dict(),
        "split_policy": {
            "validation_split": cfg.validation_split,
            "method": "StratifiedGroupKFold on the cleaned official training set; groups = near-duplicate clusters",
            "seed": cfg.seed,
            "remove_train_test_overlap": cfg.remove_train_test_overlap,
            "remove_conflicting_labels": cfg.remove_conflicting_labels,
            "deduplicate_train": cfg.deduplicate_train,
            "test_set": "official Testing folder, used unchanged (corrupted files only excluded)",
        },
    }

    # ---- persist artefacts ------------------------------------------------ #
    save_json(summary, cfg.dataset_report_dir / "dataset_summary.json")
    pairs.to_csv(cfg.dataset_report_dir / "duplicate_pairs.csv", index=False)
    counts.to_csv(cfg.dataset_report_dir / "split_counts.csv")
    df.to_csv(cfg.split_manifest_path, index=False)

    _plot_class_distribution(df, cfg)
    _plot_dimensions(df, cfg)
    _plot_samples(df, cfg)
    _plot_duplicate_examples(pairs, cfg)
    if cfg.run_name == "full":
        write_dataset_markdown(summary, counts, official, cfg)

    log.info("Total images: %d | corrupted: %d", summary["total_images"], summary["corrupted_images"])
    log.info("Final subsets: %s", summary["final_subset_counts"])
    log.info("Exact duplicate groups: %d | near-duplicate groups: %d | train images overlapping test: %d",
             dup_summary["exact"]["groups_with_duplicates"], dup_summary["near"]["groups_with_duplicates"],
             dup_summary["near"]["train_images_overlapping_test"])
    return summary


def write_dataset_markdown(summary: dict, counts: pd.DataFrame, official: pd.DataFrame, cfg: Config) -> None:
    d = summary["dimensions"]
    ex, nr = summary["duplicates"]["exact"], summary["duplicates"]["near"]
    official = official.copy()
    official.index = list(CLASS_DISPLAY_NAMES)
    official.loc["Total"] = official.sum()
    official.columns = [f"Official {c}" for c in official.columns]
    excl = "\n".join(f"| {k} | {v} |" for k, v in summary["exclusions"].items()) or "| (none) | 0 |"
    sizes = ", ".join(f"{s['width']}x{s['height']} ({s['count']})" for s in d["most_common_sizes"])
    corrupted = "\n".join(f"- `{c['path']}`: {c['error']}" for c in summary["corrupted_files"]) or "- None detected."

    md = f"""# Dataset Analysis

*Auto-generated by `python main.py --mode inspect`. All numbers are computed from the files on disk.*

## 1. Location and structure

| Item | Value |
|---|---|
| Dataset root | `{summary['dataset_root']}` |
| Training directory | `{summary['train_dir']}` |
| Testing directory | `{summary['test_dir']}` |
| Class folders | {', '.join(f'`{v}`' for v in summary['class_folders'].values())} |
| Class-to-index mapping | {', '.join(f'{k} = {v}' for k, v in summary['class_to_index'].items())} |

## 2. Image counts (official splits)

Total images: **{summary['total_images']}** (training folder: {summary['official_train_images']}, testing folder: {summary['official_test_images']}).

{_df_to_md(official)}

## 3. Image properties

* File extensions: {summary['file_extensions']}
* Decoded formats: {summary['image_formats']}
* Colour modes: {summary['color_modes']} (all images are converted to 3-channel RGB)
* Unique image sizes: {d['unique_sizes']}
* Width: min {d['width_min']}, max {d['width_max']}, mean {d['width_mean']:.1f} px
* Height: min {d['height_min']}, max {d['height_max']}, mean {d['height_mean']:.1f} px
* Most common sizes: {sizes}
* All images are resized to **{cfg.image_size[0]} x {cfg.image_size[1]}** for the CNN.

## 4. Corrupted / unreadable images

Corrupted images: **{summary['corrupted_images']}** (every file was fully decoded with Pillow).

{corrupted}

## 5. Duplicate and near-duplicate audit

* Exact duplicates: byte-identical files (MD5 hash).
* Near duplicates: {summary['duplicates']['near_duplicate_method']}. Exact duplicates are included in the near-duplicate groups.

| Finding | Exact (MD5) | Near (pHash) |
|---|---|---|
| Groups containing >1 image | {ex['groups_with_duplicates']} | {nr['groups_with_duplicates']} |
| Images inside such groups | {ex['images_in_duplicate_groups']} | {nr['images_in_duplicate_groups']} |
| Redundant copies | {ex['redundant_copies']} | {nr['redundant_copies']} |
| Groups only inside Training | {ex['within_train_groups']} | {nr['within_train_groups']} |
| Groups only inside Testing | {ex['within_test_groups']} | {nr['within_test_groups']} |
| Groups spanning Training and Testing | {ex['cross_train_test_groups']} | {nr['cross_train_test_groups']} |
| Training images that duplicate a test image | {ex['train_images_overlapping_test']} | {nr['train_images_overlapping_test']} |
| Test images that duplicate a training image | {ex['test_images_overlapping_train']} | {nr['test_images_overlapping_train']} |
| Groups with conflicting class labels | {ex['groups_with_conflicting_labels']} | {nr['groups_with_conflicting_labels']} |

Candidate pairs from pHash: {summary['duplicates']['candidate_pairs_phash']}; verified near-duplicate pairs: {summary['duplicates']['near_pairs_total']} (cross-split pairs: {summary['duplicates']['near_pairs_cross_split']}).
The full verified pair list (with pHash distance and NCC) is stored in `results/dataset_analysis/duplicate_pairs.csv`.

> **Calibration.** The thresholds (pHash distance <= {cfg.phash_candidate_threshold}, NCC >= {cfg.ncc_threshold}) were chosen by
> visually inspecting random candidate pairs in several distance/correlation bands. pHash alone
> paired different dark, low-contrast slices; the NCC verification removes most of those false
> positives. Verified pairs are mostly re-encoded/re-sized copies of the same slice or adjacent
> slices of the same scan. The method can still miss heavily cropped duplicates and may merge a
> few very similar slices from different patients. Patient identifiers are not available, so
> patient-level separation cannot be guaranteed.

## 6. Leakage-prevention policy and final subsets

{chr(10).join('* ' + k.replace('_', ' ') + ': ' + str(v) for k, v in summary['split_policy'].items())}

Images excluded from training:

| Reason | Count |
|---|---|
{excl}

Final per-class counts used in the experiments:

{_df_to_md(counts)}

The exact assignment of every file is stored in `results/data_splits.csv`.

## 7. Figures

![Class distribution](../results/plots/dataset_class_distribution.png)
![Split distribution](../results/plots/dataset_split_distribution.png)
![Image dimensions](../results/plots/dataset_image_dimensions.png)
![Samples](../results/plots/dataset_sample_images.png)
![Cross-split duplicates](../results/plots/dataset_cross_split_duplicates.png)
"""
    path = cfg.docs_dir / "Dataset_Analysis.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(md, encoding="utf-8")
    log.info("Wrote %s", _rel(path))
