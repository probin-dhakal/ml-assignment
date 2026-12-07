"""
Dataset discovery, integrity auditing, duplicate / leakage analysis, splitting
and ``tf.data`` pipeline construction.

Leakage-prevention policy (all decisions are logged in ``data_splits.csv``):

1. The **official test set is preserved** - every readable test image is used
   for final evaluation and test images are never used for training or model
   selection.
2. Training images that are exact (MD5) or near (perceptual-hash) duplicates
   of any test image are **removed from the training pool**
   (``remove_train_test_overlap``), so the test score is not inflated by
   memorised images.
3. Training images that are (near-)duplicates of each other but carry
   **different labels** are removed (``remove_conflicting_labels``).
4. Exact duplicates inside the training pool are collapsed to one copy
   (``deduplicate_train``).
5. The validation split is drawn from the remaining training pool with
   **stratified group splitting**: all near-duplicates belong to one group and
   therefore land on the same side of the train/validation boundary.
"""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from .config import (
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    DATASET_DIR_CANDIDATES,
    PROJECT_ROOT,
    TEST_DIR_CANDIDATES,
    TRAIN_DIR_CANDIDATES,
    VALID_IMAGE_EXTENSIONS,
    Config,
)
from .utils import get_logger

log = get_logger()

# Folder-name aliases that are mapped onto the canonical class names.
CLASS_ALIASES: Dict[str, str] = {
    "glioma": "glioma",
    "glioma_tumor": "glioma",
    "gliomatumor": "glioma",
    "meningioma": "meningioma",
    "meningioma_tumor": "meningioma",
    "meningiomatumor": "meningioma",
    "notumor": "notumor",
    "no_tumor": "notumor",
    "no tumor": "notumor",
    "no-tumor": "notumor",
    "normal": "notumor",
    "healthy": "notumor",
    "pituitary": "pituitary",
    "pituitary_tumor": "pituitary",
    "pituitarytumor": "pituitary",
}


class DatasetStructureError(RuntimeError):
    """Raised when the dataset layout cannot be determined unambiguously."""


# --------------------------------------------------------------------------- #
# 1. Discovery
# --------------------------------------------------------------------------- #
@dataclass
class DatasetLayout:
    root: Path
    train_dir: Path
    test_dir: Path
    train_class_dirs: Dict[str, Path]   # canonical class -> folder
    test_class_dirs: Dict[str, Path]


def _find_child(parent: Path, candidates: Tuple[str, ...]) -> Optional[Path]:
    matches = [p for p in parent.iterdir() if p.is_dir() and p.name.lower() in candidates]
    if len(matches) > 1:
        raise DatasetStructureError(f"Ambiguous split folders in {parent}: {[m.name for m in matches]}")
    return matches[0] if matches else None


def _map_class_dirs(split_dir: Path) -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    unknown = []
    for p in sorted(split_dir.iterdir()):
        if not p.is_dir() or p.name.startswith("."):
            continue
        canonical = CLASS_ALIASES.get(p.name.lower().strip())
        if canonical is None:
            unknown.append(p.name)
            continue
        if canonical in mapping:
            raise DatasetStructureError(f"Two folders map to class '{canonical}' in {split_dir}")
        mapping[canonical] = p
    missing = [c for c in CLASS_NAMES if c not in mapping]
    if missing or unknown:
        raise DatasetStructureError(
            f"Class folders in {split_dir} do not match the expected 4 classes. "
            f"Missing: {missing}; unrecognised folders: {unknown}"
        )
    return mapping


def discover_dataset(cfg: Config) -> DatasetLayout:
    """Locate the dataset root, its Training/Testing folders and class folders."""
    if cfg.dataset_dir is not None:
        roots = [Path(cfg.dataset_dir)]
    else:
        roots = [PROJECT_ROOT / name for name in DATASET_DIR_CANDIDATES if (PROJECT_ROOT / name).is_dir()]
        # also accept data/<something>/Training layouts
        nested = []
        for r in roots:
            nested += [c for c in r.iterdir() if c.is_dir() and not c.name.startswith(".")]
        roots = roots + nested
    for root in roots:
        if not root.is_dir():
            continue
        train_dir = _find_child(root, TRAIN_DIR_CANDIDATES)
        test_dir = _find_child(root, TEST_DIR_CANDIDATES)
        if train_dir and test_dir:
            layout = DatasetLayout(root, train_dir, test_dir, _map_class_dirs(train_dir), _map_class_dirs(test_dir))
            log.info("Dataset discovered at %s (train=%s, test=%s)", _rel(root), train_dir.name, test_dir.name)
            return layout
    raise DatasetStructureError(
        "Could not find a dataset folder containing both a training and a testing directory. "
        f"Searched: {[str(_rel(r)) for r in roots]}"
    )


def _rel(p: Path) -> Path:
    try:
        return Path(p).resolve().relative_to(PROJECT_ROOT)
    except ValueError:
        return Path(p)


# --------------------------------------------------------------------------- #
# 2. File index
# --------------------------------------------------------------------------- #
def build_file_index(layout: DatasetLayout) -> pd.DataFrame:
    rows = []
    non_image_files = []
    for split, class_dirs in (("train", layout.train_class_dirs), ("test", layout.test_class_dirs)):
        for cls, folder in class_dirs.items():
            for f in sorted(folder.rglob("*")):
                if not f.is_file() or f.name.startswith("."):
                    continue
                if f.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
                    non_image_files.append(str(_rel(f)))
                    continue
                rows.append(
                    {
                        "path": str(_rel(f)),
                        "filename": f.name,
                        "official_split": split,
                        "label": cls,
                        "label_idx": CLASS_NAMES.index(cls),
                        "extension": f.suffix.lower(),
                        "file_bytes": f.stat().st_size,
                    }
                )
    if non_image_files:
        log.warning("Ignored %d non-image files (e.g. %s)", len(non_image_files), non_image_files[:3])
    df = pd.DataFrame(rows)
    df.attrs["non_image_files"] = non_image_files
    return df


def abs_path(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else PROJECT_ROOT / p


# --------------------------------------------------------------------------- #
# 3. Integrity audit (readability, dimensions, hashes)
# --------------------------------------------------------------------------- #
def _audit_one(rel_path: str) -> dict:
    import imagehash

    path = abs_path(rel_path)
    rec = {"path": rel_path, "readable": False, "width": np.nan, "height": np.nan,
           "mode": None, "format": None, "md5": None, "phash": None, "error": None}
    try:
        data = path.read_bytes()
        rec["md5"] = hashlib.md5(data).hexdigest()
        with Image.open(path) as im:
            im.verify()  # structural check
        with Image.open(path) as im:
            im.load()     # full decode check
            rec["width"], rec["height"] = im.size
            rec["mode"], rec["format"] = im.mode, im.format
            rec["phash"] = str(imagehash.phash(im.convert("L"), hash_size=8))
        rec["readable"] = True
    except Exception as exc:  # noqa: BLE001 - any failure means "corrupted"
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def audit_images(df: pd.DataFrame, cache_path: Optional[Path] = None, workers: int = 8) -> pd.DataFrame:
    """Decode every image once; record size, mode, MD5 and perceptual hash.

    Results are cached (keyed on path + file size) to make re-runs fast.
    """
    if cache_path is not None and Path(cache_path).is_file():
        cached = pd.read_csv(cache_path)
        key_now = set(zip(df.path, df.file_bytes))
        key_cached = set(zip(cached.path, cached.file_bytes)) if "file_bytes" in cached else set()
        if key_now == key_cached:
            log.info("Using cached image audit (%s)", _rel(cache_path))
            cols = [c for c in cached.columns if c not in df.columns or c == "path"]
            return df.merge(cached[cols], on="path", how="left")
    log.info("Auditing %d images (decode, dimensions, MD5, pHash)...", len(df))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        recs = list(ex.map(_audit_one, df.path.tolist()))
    audited = df.merge(pd.DataFrame(recs), on="path", how="left")
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        audited.to_csv(cache_path, index=False)
    return audited


# --------------------------------------------------------------------------- #
# 4. Duplicate / near-duplicate analysis
# --------------------------------------------------------------------------- #
class _UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def near_duplicate_pairs(phashes: List[str], threshold: int) -> np.ndarray:
    """All index pairs (i<j) whose 64-bit pHash Hamming distance <= threshold.

    Returns an array of shape (K, 3): [i, j, distance].
    """
    as_int = np.array([int(h, 16) for h in phashes], dtype=np.uint64)
    as_bytes = as_int.view(np.uint8).reshape(-1, 8)
    pairs = []
    for i in range(len(as_bytes) - 1):
        dist = _POPCOUNT8[np.bitwise_xor(as_bytes[i + 1:], as_bytes[i])].sum(axis=1)
        js = np.nonzero(dist <= threshold)[0]
        for j in js:
            pairs.append((i, i + 1 + j, int(dist[j])))
    return np.array(pairs, dtype=np.int64).reshape(-1, 3)


def _standardised_thumbnail(rel_path: str, size: int) -> np.ndarray:
    with Image.open(abs_path(rel_path)) as im:
        t = np.asarray(im.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32).ravel()
    return (t - t.mean()) / (t.std() + 1e-6)


def verify_pairs_ncc(paths: List[str], pairs: np.ndarray, size: int) -> np.ndarray:
    """Normalised cross-correlation of standardised grayscale thumbnails per pair."""
    if len(pairs) == 0:
        return np.zeros(0)
    needed = np.unique(pairs[:, :2])
    with ThreadPoolExecutor(max_workers=8) as ex:
        thumbs = dict(zip(needed, ex.map(lambda i: _standardised_thumbnail(paths[i], size), needed)))
    return np.array([float(np.mean(thumbs[i] * thumbs[j])) for i, j, _ in pairs])


def analyse_duplicates(df: pd.DataFrame, cfg: Config) -> Tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Assign exact/near duplicate group ids and summarise duplicate findings.

    Two-stage near-duplicate detection:
      1. candidate pairs: 64-bit pHash Hamming distance <= ``phash_candidate_threshold``
      2. verification: normalised cross-correlation (NCC) of 64x64 standardised
         grayscale thumbnails >= ``ncc_threshold``.
    pHash alone produced false positives between different dark, low-contrast
    slices; the NCC check removes them while keeping re-encoded / re-sized
    copies and near-identical adjacent slices. Byte-identical files (MD5) are
    always treated as duplicates.

    Adds columns ``exact_group``, ``exact_group_size``, ``near_group``,
    ``near_group_size`` to readable images. Returns (df, summary, pairs_df).
    """
    df = df.copy().reset_index(drop=True)
    ok = df.index[df.readable.astype(bool)].to_numpy()
    sub = df.loc[ok]

    # exact duplicates via MD5
    df["exact_group"] = -1
    df.loc[ok, "exact_group"] = sub.groupby("md5").ngroup().to_numpy()

    # near duplicates: pHash candidates verified by NCC, merged with union-find
    candidates = near_duplicate_pairs(sub.phash.tolist(), cfg.phash_candidate_threshold)
    ncc = verify_pairs_ncc(sub.path.tolist(), candidates, cfg.ncc_thumbnail_size)
    keep = ncc >= cfg.ncc_threshold
    pairs, pair_ncc = candidates[keep], ncc[keep]
    log.info("Near-duplicate candidates (pHash<=%d): %d, verified (NCC>=%.2f): %d",
             cfg.phash_candidate_threshold, len(candidates), cfg.ncc_threshold, len(pairs))
    uf = _UnionFind(len(sub))
    for i, j, _ in pairs:
        uf.union(int(i), int(j))
    exact_local = df.loc[ok, "exact_group"].to_numpy()
    first_of_exact: Dict[int, int] = {}
    for local_idx, g in enumerate(exact_local):
        if g in first_of_exact:
            uf.union(first_of_exact[g], local_idx)
        else:
            first_of_exact[g] = local_idx
    roots = np.array([uf.find(i) for i in range(len(sub))])
    df["near_group"] = -1
    df.loc[ok, "near_group"] = pd.Series(roots).astype("category").cat.codes.to_numpy()

    for col in ("exact_group", "near_group"):
        sizes = df[df[col] >= 0].groupby(col)[col].transform("size")
        df[f"{col}_size"] = 0
        df.loc[sizes.index, f"{col}_size"] = sizes

    # pair table with split / label information
    idx_map = ok
    pairs_df = pd.DataFrame(pairs, columns=["i", "j", "hamming"])
    if len(pairs_df):
        a, b = df.loc[idx_map[pairs_df.i]], df.loc[idx_map[pairs_df.j]]
        pairs_df = pd.DataFrame({
            "path_a": a.path.values, "path_b": b.path.values,
            "split_a": a.official_split.values, "split_b": b.official_split.values,
            "label_a": a.label.values, "label_b": b.label.values,
            "hamming": pairs_df.hamming.values,
            "ncc": np.round(pair_ncc, 4),
            "exact_md5_match": a.md5.values == b.md5.values,
        })
    else:
        pairs_df = pd.DataFrame(columns=["path_a", "path_b", "split_a", "split_b", "label_a", "label_b", "hamming", "ncc", "exact_md5_match"])

    def _group_stats(col: str) -> dict:
        r = df[df.readable.astype(bool)]
        dup = r[r[f"{col}_size"] > 1]
        g = dup.groupby(col)
        splits = g.official_split.agg(lambda s: frozenset(s))
        labels = g.label.nunique()
        out = {
            "groups_with_duplicates": int(g.ngroups),
            "images_in_duplicate_groups": int(len(dup)),
            "redundant_copies": int(len(dup) - g.ngroups),
            "within_train_groups": int(sum(s == frozenset({"train"}) for s in splits)),
            "within_test_groups": int(sum(s == frozenset({"test"}) for s in splits)),
            "cross_train_test_groups": int(sum(s == frozenset({"train", "test"}) for s in splits)),
            "groups_with_conflicting_labels": int((labels > 1).sum()),
        }
        cross_ids = splits[splits == frozenset({"train", "test"})].index
        out["train_images_overlapping_test"] = int(((r[col].isin(cross_ids)) & (r.official_split == "train")).sum())
        out["test_images_overlapping_train"] = int(((r[col].isin(cross_ids)) & (r.official_split == "test")).sum())
        return out

    summary = {
        "near_duplicate_method": (
            f"candidate pairs with 64-bit perceptual-hash (pHash) Hamming distance <= {cfg.phash_candidate_threshold}, "
            f"verified by normalised cross-correlation of {cfg.ncc_thumbnail_size}x{cfg.ncc_thumbnail_size} grayscale "
            f"thumbnails >= {cfg.ncc_threshold}; exact (MD5) duplicates always included"
        ),
        "candidate_pairs_phash": int(len(candidates)),
        "exact": _group_stats("exact_group"),
        "near": _group_stats("near_group"),
        "near_pairs_total": int(len(pairs_df)),
        "near_pairs_cross_split": int((pairs_df.split_a != pairs_df.split_b).sum()) if len(pairs_df) else 0,
    }
    return df, summary, pairs_df


# --------------------------------------------------------------------------- #
# 5. Leakage-aware splitting
# --------------------------------------------------------------------------- #
def make_splits(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Assign every image to train / val / test / excluded (with a reason)."""
    from sklearn.model_selection import StratifiedGroupKFold

    df = df.copy()
    df["subset"] = "excluded"
    df["exclusion_reason"] = ""
    readable = df.readable.astype(bool)
    df.loc[~readable, "exclusion_reason"] = "corrupted/unreadable"

    is_test = readable & (df.official_split == "test")
    df.loc[is_test, "subset"] = "test"

    pool = readable & (df.official_split == "train")
    if cfg.remove_train_test_overlap:
        test_groups = set(df.loc[is_test, "near_group"])
        overlap = pool & df.near_group.isin(test_groups)
        df.loc[overlap, "exclusion_reason"] = "train image (near-)duplicates a test image"
        pool &= ~overlap
    if cfg.remove_conflicting_labels:
        n_labels = df[pool].groupby("near_group").label.nunique()
        conflict_groups = set(n_labels[n_labels > 1].index)
        conflict = pool & df.near_group.isin(conflict_groups)
        df.loc[conflict, "exclusion_reason"] = "duplicate group with conflicting labels"
        pool &= ~conflict
    if cfg.deduplicate_train:
        dup = pool & df[pool].duplicated(subset="exact_group", keep="first").reindex(df.index, fill_value=False)
        df.loc[dup, "exclusion_reason"] = "exact duplicate inside training set (one copy kept)"
        pool &= ~dup

    # Optional sub-sampling (smoke test only)
    if cfg.max_images_per_class:
        rng = np.random.RandomState(cfg.seed)
        for mask_name, mask in (("train", pool), ("test", is_test)):
            n = cfg.max_images_per_class if mask_name == "train" else max(cfg.max_images_per_class // 3, 8)
            keep = []
            for cls in CLASS_NAMES:
                idx = df.index[mask & (df.label == cls)].to_numpy()
                keep.extend(rng.choice(idx, size=min(n, len(idx)), replace=False))
            drop = mask & ~df.index.isin(keep)
            df.loc[drop, "subset"] = "excluded"
            df.loc[drop, "exclusion_reason"] = "not sampled (smoke test subset)"
            if mask_name == "train":
                pool &= ~drop

    # Stratified *group* split -> near-duplicates never straddle train/val
    pool_idx = df.index[pool].to_numpy()
    n_splits = max(2, int(round(1.0 / cfg.validation_split)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=cfg.seed)
    _, val_local = next(sgkf.split(pool_idx, df.loc[pool_idx, "label_idx"], groups=df.loc[pool_idx, "near_group"]))
    df.loc[pool_idx, "subset"] = "train"
    df.loc[pool_idx[val_local], "subset"] = "val"
    df.loc[df.subset != "excluded", "exclusion_reason"] = ""

    # Sanity: no near-duplicate group may appear in more than one of train/val/test
    used = df[df.subset.isin(["train", "val"])]
    assert used.groupby("near_group").subset.nunique().max() == 1, "train/val group leakage"
    if cfg.remove_train_test_overlap:
        assert not set(used.near_group) & set(df.loc[df.subset == "test", "near_group"]), "train/test leakage"
    return df


def prepare_dataframe(cfg: Config, force_audit: bool = False) -> Tuple[pd.DataFrame, dict, pd.DataFrame, DatasetLayout]:
    """Full data preparation: discover -> index -> audit -> duplicates -> splits."""
    layout = discover_dataset(cfg)
    index = build_file_index(layout)
    if index.empty:
        raise DatasetStructureError("No images were found in the dataset folders.")
    # The audit cache is shared between runs (it only depends on the files).
    cache = PROJECT_ROOT / "results" / "dataset_analysis" / "image_audit.csv"
    if force_audit and cache.exists():
        cache.unlink()
    audited = audit_images(index, cache_path=cache)
    audited, dup_summary, pairs = analyse_duplicates(audited, cfg)
    split_df = make_splits(audited, cfg)
    return split_df, dup_summary, pairs, layout


def load_split_manifest(cfg: Config) -> pd.DataFrame:
    """Load the split manifest written during training (guarantees identical test set)."""
    path = cfg.split_manifest_path
    if not path.is_file():
        raise FileNotFoundError(f"Split manifest not found at {path}. Run training first (python main.py --mode train).")
    return pd.read_csv(path)


# --------------------------------------------------------------------------- #
# 6. tf.data pipelines
# --------------------------------------------------------------------------- #
def make_tf_dataset(frame: pd.DataFrame, cfg: Config, training: bool):
    """Build a batched, prefetched tf.data.Dataset from a split DataFrame."""
    import tensorflow as tf

    from .preprocessing import build_augmentation, load_and_preprocess

    paths = [str(abs_path(p)) for p in frame.path]
    labels = frame.label_idx.astype("int32").to_numpy()
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=cfg.seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: (load_and_preprocess(p, cfg.image_size), y), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(cfg.batch_size)
    if training:
        aug = build_augmentation(cfg)
        ds = ds.map(lambda x, y: (tf.clip_by_value(aug(x, training=True), 0.0, 1.0), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def split_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Per-class image counts for each subset (rows = classes)."""
    t = pd.crosstab(df.label, df.subset).reindex(CLASS_NAMES).fillna(0).astype(int)
    for col in ("train", "val", "test", "excluded"):
        if col not in t:
            t[col] = 0
    t = t[["train", "val", "test", "excluded"]]
    t.index = [CLASS_DISPLAY_NAMES[CLASS_NAMES.index(c)] for c in t.index]
    t.loc["Total"] = t.sum()
    return t
