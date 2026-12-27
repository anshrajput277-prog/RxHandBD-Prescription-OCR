"""Dataset discovery, preprocessing, augmentation, split manifests, and audit for RxHandBD."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset


IMG_HEIGHT = 48
IMG_WIDTH = 192
DARK_THRESHOLD = 160
CROP_MARGIN = 4


def extract_id_number(filename_or_id: str) -> int:
    """Extract numeric ID from strings like 'P1116.jpg', 'P0001', etc."""
    stem = Path(str(filename_or_id)).stem
    m = re.search(r"(\d+)", stem)
    return int(m.group(1)) if m else -1


def extract_image_id(filename_or_id: str) -> str:
    return Path(str(filename_or_id)).stem


def discover_and_extract_dataset(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Find/extract RxHandBD train & test labels + image paths inside data_dir."""
    data_dir = Path(data_dir)
    extracted_dir = data_dir / "rxhandbd"

    # Extract zip if not yet extracted (check case-insensitively for both V3 and V1 CSV names)
    def _has_label_csvs() -> bool:
        names = {p.name.lower() for p in data_dir.rglob("*.csv")}
        has_tr = any("train" in n and "label" in n for n in names)
        has_te = any("test" in n and "label" in n for n in names)
        return has_tr and has_te

    zip_candidates = sorted(data_dir.glob("*.zip"))
    if zip_candidates and not _has_label_csvs():
        extracted_dir.mkdir(parents=True, exist_ok=True)
        chosen = None
        for z in zip_candidates:
            if "ml" in z.name.lower() or "rxhandbd.zip" == z.name.lower():
                chosen = z
                break
        if chosen is None:
            chosen = zip_candidates[0]
        print(f"[data] Extracting {chosen} -> {extracted_dir}")
        with zipfile.ZipFile(chosen, "r") as zf:
            zf.extractall(extracted_dir)
        # Check for nested zips
        for nested in list(extracted_dir.rglob("*.zip")):
            print(f"[data] Extracting nested zip {nested}")
            with zipfile.ZipFile(nested, "r") as zf:
                zf.extractall(nested.parent)

    # Search for label CSVs
    csv_files = list(data_dir.rglob("*.csv"))
    train_csv = None
    test_csv = None
    for f in csv_files:
        name = f.name.lower()
        if "train" in name and "label" in name:
            train_csv = f
        elif "test" in name and "label" in name:
            test_csv = f

    if train_csv is None or test_csv is None:
        raise FileNotFoundError(
            f"Could not find train_labels.csv and test_labels.csv under {data_dir}. "
            f"Found CSVs: {[str(c) for c in csv_files]}"
        )

    # Build lookup map of all image files under data_dir
    img_map: Dict[str, Path] = {}
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        for p in data_dir.rglob(ext):
            img_map[p.name] = p
            # Also store relative stem + split hint
            parent_key = f"{p.parent.name}/{p.name}"
            img_map[parent_key] = p

    def load_df(csv_path: Path, split_hint: str) -> pd.DataFrame:
        df = pd.read_csv(csv_path, keep_default_na=False, dtype=str)
        # Normalize column names
        cols = {c.strip().lower(): c for c in df.columns}
        fname_col = None
        label_col = None
        for k, orig in cols.items():
            if any(t in k for t in ("file", "image", "img", "id", "path")):
                if fname_col is None:
                    fname_col = orig
            if any(t in k for t in ("label", "text", "word", "transcription", "ground")):
                if label_col is None:
                    label_col = orig
        if fname_col is None:
            fname_col = df.columns[0]
        if label_col is None:
            label_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]

        records = []
        csv_dir = csv_path.parent
        for _, row in df.iterrows():
            raw_name = str(row[fname_col]).strip()
            label = str(row[label_col])
            if not raw_name or label == "":
                continue

            # Resolve image path
            candidates = [
                csv_dir / raw_name,
                csv_dir / split_hint / raw_name,
                csv_dir / "images" / raw_name,
                csv_dir / f"{split_hint}_images" / raw_name,
                csv_dir / ("Train_Set" if split_hint == "train" else "Test_Set") / raw_name,
            ]
            resolved = None
            for c in candidates:
                if c.exists():
                    resolved = c
                    break
            if resolved is None:
                base = Path(raw_name).name
                if base in img_map:
                    resolved = img_map[base]
                else:
                    for ext in (".jpg", ".jpeg", ".png", ".JPG"):
                        if (base + ext) in img_map:
                            resolved = img_map[base + ext]
                            break
            if resolved is None:
                continue

            img_id = extract_image_id(resolved.name)
            id_num = extract_id_number(resolved.name)
            records.append({
                "id": img_id,
                "id_num": id_num,
                "filename": resolved.name,
                "path": str(resolved.resolve()),
                "label": label,
            })
        out = pd.DataFrame(records)
        out = out.sort_values("id_num").reset_index(drop=True)
        return out

    train_df = load_df(train_csv, "train")
    test_df = load_df(test_csv, "test")
    return train_df, test_df, train_csv.parent


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_validation_splits(
    train_df: pd.DataFrame,
    val_count: int = 669,
    seed: int = 42,
) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]:
    """Build both validation designs from the paper (Section III-C):
    - random: shuffle with seed 42, 85:15 (669 val / 3,794 train)
    - id_block: hold out the 669 highest IDs (e.g. P4910-P5578)
    """
    n = len(train_df)
    if val_count >= n:
        val_count = max(1, int(round(n * 0.15)))

    # Random split (seed 42) - uses Python random.Random(seed) or numpy shuffle
    rng = random.Random(seed)
    indices = list(range(n))
    rng.shuffle(indices)
    val_idx_rand = sorted(indices[:val_count])
    tr_idx_rand = sorted(indices[val_count:])
    rand_train = train_df.iloc[tr_idx_rand].reset_index(drop=True)
    rand_val = train_df.iloc[val_idx_rand].reset_index(drop=True)

    # ID-block split (highest val_count IDs)
    sorted_df = train_df.sort_values("id_num").reset_index(drop=True)
    id_train = sorted_df.iloc[:-val_count].reset_index(drop=True)
    id_val = sorted_df.iloc[-val_count:].reset_index(drop=True)

    return {
        "random": (rand_train, rand_val),
        "id_block": (id_train, id_val),
    }


def audit_dataset(train_df: pd.DataFrame, test_df: pd.DataFrame, check_duplicates: bool = True) -> Dict:
    """Compute Table II dataset and split profile."""
    splits = make_validation_splits(train_df, val_count=min(669, max(1, int(round(len(train_df) * 0.15)))), seed=42)
    rand_tr, rand_val = splits["random"]
    id_tr, id_val = splits["id_block"]

    all_df = pd.concat([train_df, test_df], ignore_index=True)
    all_labels = all_df["label"].tolist()
    train_labels = train_df["label"].tolist()
    test_labels = test_df["label"].tolist()

    train_vocab = set(train_labels)
    test_vocab = set(test_labels)
    union_vocab = train_vocab | test_vocab
    union_ci = {l.lower() for l in union_vocab}
    char_inv = sorted(set("".join(all_labels)))
    train_chars = sorted(set("".join(train_labels)))
    test_only_chars = sorted(set("".join(test_labels)) - set(train_chars))

    lengths = [len(l) for l in all_labels]
    multi_token = sum(1 for l in all_labels if " " in l)
    all_lower = sum(1 for l in all_labels if l == l.lower() and any(ch.isalpha() for ch in l))

    # Seen-rates
    def seen_rate(sub_df: pd.DataFrame, ref_vocab: set, ci: bool = False) -> float:
        if ci:
            rv = {x.lower() for x in ref_vocab}
            return sum(1 for x in sub_df["label"] if x.lower() in rv) / len(sub_df) * 100.0
        return sum(1 for x in sub_df["label"] if x in ref_vocab) / len(sub_df) * 100.0

    # Lowercase distribution by 500-ID bins
    id_bins = []
    if len(all_df) > 0:
        max_id = int(all_df["id_num"].max())
        for start in range(0, max_id + 1, 500):
            end = start + 499
            sub = all_df[(all_df["id_num"] >= start) & (all_df["id_num"] <= end)]
            if len(sub) == 0:
                continue
            lc = sum(1 for l in sub["label"] if l == l.lower() and any(ch.isalpha() for ch in l))
            id_bins.append({
                "range": f"P{start:04d}–P{end:04d}",
                "count": int(len(sub)),
                "lowercase_count": int(lc),
                "lowercase_pct": round(lc / len(sub) * 100.0, 1),
            })

    # Sample image size
    sample_size = None
    if len(all_df) > 0:
        with Image.open(all_df.iloc[0]["path"]) as im:
            sample_size = list(im.size)

    dup_groups = 0
    dup_extra_files = 0
    if check_duplicates:
        hashes: Counter = Counter()
        for p in all_df["path"]:
            hashes[compute_file_sha256(p)] += 1
        dup_groups = sum(1 for _, c in hashes.items() if c > 1)
        dup_extra_files = sum(c - 1 for _, c in hashes.items() if c > 1)

    return {
        "total_images": int(len(all_df)),
        "train_images": int(len(train_df)),
        "test_images": int(len(test_df)),
        "derived_train_images": int(len(rand_tr)),
        "val_images": int(len(rand_val)),
        "train_id_range": f"{train_df.iloc[0]['id']}–{train_df.iloc[-1]['id']}" if len(train_df) else "",
        "test_id_range": f"{test_df.iloc[0]['id']}–{test_df.iloc[-1]['id']}" if len(test_df) else "",
        "id_block_val_range": f"{id_val.iloc[0]['id']}–{id_val.iloc[-1]['id']}" if len(id_val) else "",
        "distinct_train": int(len(train_vocab)),
        "distinct_test": int(len(test_vocab)),
        "distinct_union": int(len(union_vocab)),
        "distinct_union_ci": int(len(union_ci)),
        "char_inventory_size": int(len(char_inv)),
        "train_char_size": int(len(train_chars)),
        "test_only_chars": test_only_chars,
        "char_inventory": "".join(char_inv),
        "label_len_min": int(min(lengths)) if lengths else 0,
        "label_len_max": int(max(lengths)) if lengths else 0,
        "label_len_mean": round(float(np.mean(lengths)), 2) if lengths else 0.0,
        "multi_token_count": int(multi_token),
        "multi_token_pct": round(multi_token / len(all_df) * 100.0, 1) if len(all_df) else 0.0,
        "all_lowercase_count": int(all_lower),
        "all_lowercase_pct": round(all_lower / len(all_df) * 100.0, 1) if len(all_df) else 0.0,
        "seen_rate_random_val": round(seen_rate(rand_val, set(rand_tr["label"])), 1),
        "seen_rate_id_block_val": round(seen_rate(id_val, set(id_tr["label"])), 1),
        "seen_rate_test": round(seen_rate(test_df, train_vocab), 1),
        "seen_rate_ci_random_val": round(seen_rate(rand_val, set(rand_tr["label"]), ci=True), 1),
        "seen_rate_ci_id_block_val": round(seen_rate(id_val, set(id_tr["label"]), ci=True), 1),
        "seen_rate_ci_test": round(seen_rate(test_df, train_vocab, ci=True), 1),
        "sample_image_size": sample_size,
        "duplicate_hash_groups": int(dup_groups),
        "duplicate_extra_files": int(dup_extra_files),
        "lowercase_by_id_bin": id_bins,
    }


def preprocess_pil_image(
    img: Image.Image,
    dark_threshold: int = DARK_THRESHOLD,
    margin: int = CROP_MARGIN,
    target_h: int = IMG_HEIGHT,
    target_w: int = IMG_WIDTH,
    return_intermediates: bool = False,
):
    """Exact paper preprocessing (Section IV-A):
    1. Convert to grayscale
    2. Crop to bounding box of pixels darker than 160 (+ 4-pixel margin)
    3. Resize to 48 x 192
    4. Invert pixel values so ink is positive and scale to [-1, 1]
    """
    gray = img.convert("L")
    arr = np.asarray(gray, dtype=np.uint8)
    # Paper uses fixed threshold 160 on white-background Mendeley V3 crops (median >= 220).
    # On gray-paper Zenodo V1 crops (median ~158-190), fall back to median - 40 so background
    # pixels do not defeat bounding-box cropping.
    bg = float(np.median(arr))
    eff_threshold = dark_threshold if bg >= 220.0 else max(40.0, bg - 40.0)
    mask = arr < eff_threshold
    if mask.any():
        ys, xs = np.where(mask)
        y0 = max(0, int(ys.min()) - margin)
        y1 = min(arr.shape[0], int(ys.max()) + 1 + margin)
        x0 = max(0, int(xs.min()) - margin)
        x1 = min(arr.shape[1], int(xs.max()) + 1 + margin)
        cropped = gray.crop((x0, y0, x1, y1))
        bbox = (x0, y0, x1, y1)
    else:
        cropped = gray
        bbox = (0, 0, arr.shape[1], arr.shape[0])

    resized = cropped.resize((target_w, target_h), resample=Image.BILINEAR)
    r_arr = np.asarray(resized, dtype=np.float32)
    # Invert so ink (dark=0) becomes +1 and background (white=255) becomes -1
    scaled = (255.0 - r_arr) / 127.5 - 1.0  # [-1, 1]

    if return_intermediates:
        return scaled, {
            "gray": gray,
            "bbox": bbox,
            "cropped": cropped,
            "resized": resized,
        }
    return scaled


def apply_mild_augmentation(img: Image.Image, rng: random.Random) -> Image.Image:
    """Mild augmentation ablation matching Section V:
    +-3 deg rotation, shear, scale, translation, stroke thickening/thinning, contrast jitter.
    """
    gray = img.convert("L")
    w, h = gray.size

    # Random contrast jitter
    if rng.random() < 0.7:
        factor = rng.uniform(0.8, 1.25)
        gray = ImageEnhance.Contrast(gray).enhance(factor)

    # Stroke thickening (MinFilter expands dark ink) or thinning (MaxFilter shrinks dark ink)
    r_morph = rng.random()
    if r_morph < 0.25:
        gray = gray.filter(ImageFilter.MinFilter(3))
    elif r_morph < 0.50:
        gray = gray.filter(ImageFilter.MaxFilter(3))

    # Affine transform: rotation (+-3 deg), shear, scale, translation
    angle = rng.uniform(-3.0, 3.0)
    rad = np.deg2rad(angle)
    cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
    scale = rng.uniform(0.95, 1.05)
    shear = rng.uniform(-0.06, 0.06)
    tx = rng.uniform(-0.03 * w, 0.03 * w)
    ty = rng.uniform(-0.04 * h, 0.04 * h)

    # Center coordinates
    cx, cy = w / 2.0, h / 2.0
    inv_s = 1.0 / scale
    a = inv_s * (cos_a + shear * sin_a)
    b = inv_s * (-sin_a + shear * cos_a)
    d = inv_s * sin_a
    e = inv_s * cos_a
    c = cx - a * cx - b * cy - tx
    f = cy - d * cx - e * cy - ty

    gray = gray.transform(
        (w, h),
        Image.AFFINE,
        (a, b, c, d, e, f),
        resample=Image.BILINEAR,
        fillcolor=255,
    )
    return gray


class RxHandBDDataset(Dataset):
    """PyTorch Dataset returning (tensor [1,48,192], encoded_label, label_str, id_str)."""

    def __init__(
        self,
        df: pd.DataFrame,
        vocab,
        augment: bool = False,
        cache_images: bool = True,
        seed: int = 0,
    ):
        self.df = df.reset_index(drop=True)
        self.vocab = vocab
        self.augment = augment
        self.cache_images = cache_images
        self.base_seed = seed
        self._cropped_cache: Dict[int, Image.Image] = {}
        self._tensor_cache: Dict[int, np.ndarray] = {}

        if cache_images:
            for i in range(len(self.df)):
                path = self.df.iloc[i]["path"]
                with Image.open(path) as im:
                    scaled, inter = preprocess_pil_image(im, return_intermediates=True)
                if augment:
                    # Cache cropped grayscale for fast per-epoch augmentation
                    self._cropped_cache[i] = inter["cropped"].copy()
                else:
                    self._tensor_cache[i] = scaled

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        label = row["label"]
        img_id = row["id"]

        if self.augment:
            if idx in self._cropped_cache:
                crop = self._cropped_cache[idx].copy()
            else:
                with Image.open(row["path"]) as im:
                    _, inter = preprocess_pil_image(im, return_intermediates=True)
                crop = inter["cropped"]
            rng = random.Random()
            aug_crop = apply_mild_augmentation(crop, rng)
            resized = aug_crop.resize((IMG_WIDTH, IMG_HEIGHT), resample=Image.BILINEAR)
            r_arr = np.asarray(resized, dtype=np.float32)
            scaled = (255.0 - r_arr) / 127.5 - 1.0
        else:
            if idx in self._tensor_cache:
                scaled = self._tensor_cache[idx]
            else:
                with Image.open(row["path"]) as im:
                    scaled = preprocess_pil_image(im)

        tensor = torch.from_numpy(scaled).unsqueeze(0)  # (1, 48, 192)
        enc = self.vocab.encode(label)
        return tensor, enc, label, img_id


def ctc_collate_fn(batch):
    """Collate batch for nn.CTCLoss; handles validation/test samples with OOV chars."""
    tensors = torch.stack([b[0] for b in batch], dim=0)
    labels = [b[2] for b in batch]
    ids = [b[3] for b in batch]
    encs = [b[1] for b in batch]

    # For training batches, all chars are in vocab
    valid_targets = []
    target_lengths = []
    for e in encs:
        if e is None:
            valid_targets.append([])
            target_lengths.append(0)
        else:
            valid_targets.append(e)
            target_lengths.append(len(e))

    flat_targets = torch.tensor(
        [idx for seq in valid_targets for idx in seq],
        dtype=torch.long,
    )
    target_lengths_t = torch.tensor(target_lengths, dtype=torch.long)
    return tensors, flat_targets, target_lengths_t, labels, ids


def save_split_manifests(train_df: pd.DataFrame, test_df: pd.DataFrame, out_dir: Path) -> None:
    """Save deterministic split manifests matching the paper's supplementary material."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = make_validation_splits(train_df, val_count=min(669, max(1, int(round(len(train_df) * 0.15)))), seed=42)
    rand_tr, rand_val = splits["random"]
    id_tr, id_val = splits["id_block"]
    rand_tr[["id", "filename", "label"]].to_csv(out_dir / "random_train.csv", index=False)
    rand_val[["id", "filename", "label"]].to_csv(out_dir / "random_val.csv", index=False)
    id_tr[["id", "filename", "label"]].to_csv(out_dir / "id_block_train.csv", index=False)
    id_val[["id", "filename", "label"]].to_csv(out_dir / "id_block_val.csv", index=False)
    test_df[["id", "filename", "label"]].to_csv(out_dir / "test.csv", index=False)
