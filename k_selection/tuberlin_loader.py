"""
tuberlin_loader.py

Fetches, caches, and preprocesses sketches from the TU-Berlin Sketch Dataset
(Eitz, Hays & Alexa, SIGGRAPH 2012; 250 object categories, 20,000 human-drawn
sketches) via HuggingFace Parquet shards (`sdiaeyu6n/tu-berlin`).

Design highlights:
  - Caches lightweight validation + test Parquet shards (~115 MB total, 4,000
    sketches across all 250 categories) under `data/tuberlin_cache/`.
  - Selects 60 diverse categories spanning 6 geometric families (matching the
    structure of `quickdraw_loader.DEFAULT_CATEGORIES` with heavy semantic
    overlap for clean cross-domain comparison).
  - Applies complexity-stratified sampling per category (ranked by ink-pixel
    density) so each category spans simple to intricate drawings.
  - Preprocesses 1111x1111 grayscale PNGs with stroke-preserving `MinFilter(3)`
    before `LANCZOS` downscaling to 512x512 RGB so thin hand-drawn strokes
    remain unbroken through Lee medial-axis thinning.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import requests

HF_PARQUET_URLS: dict[str, str] = {
    "validation.parquet": "https://huggingface.co/datasets/sdiaeyu6n/tu-berlin/resolve/main/data/validation-00000-of-00001.parquet",
    "test.parquet": "https://huggingface.co/datasets/sdiaeyu6n/tu-berlin/resolve/main/data/test-00000-of-00001.parquet",
}
HF_INFO_URL = "https://datasets-server.huggingface.co/info?dataset=sdiaeyu6n/tu-berlin"

# 60 verified TU-Berlin categories across 6 geometric families (10 per family)
DEFAULT_TUBERLIN_CATEGORIES: list[str] = [
    # 1. Smooth / Organic Silhouettes (10)
    "apple", "cloud", "pear", "banana", "shark",
    "mushroom", "dolphin", "penguin", "duck", "snail",
    # 2. Spiky / High-Frequency Shapes (10)
    "hedgehog", "cactus", "crown", "pineapple", "palm tree",
    "butterfly", "crab", "spider", "dragon", "scorpion",
    # 3. Architectural / Geometric Structures (10)
    "house", "castle", "bridge", "bookshelf", "windmill",
    "skyscraper", "tent", "barn", "church", "armchair",
    # 4. Vehicles / Multi-Component Objects (10)
    "bicycle", "airplane", "helicopter", "sailboat", "submarine",
    "motorbike", "train", "tractor", "bus", "hot air balloon",
    # 5. Musical Instruments / Fine Tools (10)
    "guitar", "violin", "piano", "scissors", "key",
    "umbrella", "hammer", "camera", "alarm clock", "harp",
    # 6. Detailed Animals & Flora (10)
    "cat", "dog", "horse", "elephant", "giraffe",
    "owl", "kangaroo", "octopus", "tree", "rooster",
]


def ensure_tuberlin_cache(cache_dir: str | Path = "data/tuberlin_cache") -> tuple[list[Path], list[str]]:
    """Ensures TU-Berlin parquet shards and label names are cached locally."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    parquet_paths: list[Path] = []
    for fname, url in HF_PARQUET_URLS.items():
        local_f = cache_path / fname
        if not local_f.exists():
            print(f"Downloading TU-Berlin shard '{fname}' from HuggingFace...")
            with requests.get(url, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                with open(local_f, "wb") as out_f:
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        if chunk:
                            out_f.write(chunk)
        parquet_paths.append(local_f)

    names_file = cache_path / "label_names.json"
    if not names_file.exists():
        info = requests.get(HF_INFO_URL, timeout=30).json()
        names = info["dataset_info"]["default"]["features"]["label"]["names"]
        names_file.write_text(json.dumps(names, indent=2), encoding="utf-8")
    else:
        names = json.loads(names_file.read_text(encoding="utf-8"))

    return parquet_paths, names


def preprocess_tuberlin_png(
    raw_bytes: bytes,
    save_path: str | Path,
    canvas_size: int = 512,
) -> Path:
    """
    Converts a raw 1111x1111 TU-Berlin PNG byte payload into a crisp, unbroken
    `canvas_size x canvas_size` black-on-white RGB PNG suitable for thinning.
    """
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(io.BytesIO(raw_bytes)).convert("L")
    # Light 3x3 min-filter thickens 1-2px strokes before downscaling to prevent breaks
    if min(im.size) > canvas_size:
        im = im.filter(ImageFilter.MinFilter(3))
    im_resized = im.resize((canvas_size, canvas_size), Image.Resampling.LANCZOS)
    im_resized.convert("RGB").save(out)
    return out


def _estimate_ink_complexity(raw_bytes: bytes) -> float:
    """Fast proxy for sketch complexity (fraction of dark ink pixels)."""
    im = Image.open(io.BytesIO(raw_bytes)).convert("L")
    arr = np.asarray(im, dtype=np.uint8)
    return float((arr < 200).mean())


def load_tuberlin_sketches(
    output_dir: str | Path,
    categories: Iterable[str] | None = None,
    per_category: int = 6,
    cache_dir: str | Path = "data/tuberlin_cache",
    canvas_size: int = 512,
    stratify_by_complexity: bool = True,
) -> list[dict]:
    """
    Loads complexity-stratified TU-Berlin sketches across `categories`, saves
    preprocessed 512x512 `original.png` files under `output_dir`, and returns
    work-item dicts compatible with `dataset_builder.build_k_sweep_dataset`.
    """
    parquet_paths, label_names = ensure_tuberlin_cache(cache_dir)
    name_to_id = {name: idx for idx, name in enumerate(label_names)}

    frames = [pd.read_parquet(p) for p in parquet_paths]
    df_all = pd.concat(frames, ignore_index=True)

    cats = list(categories) if categories else list(DEFAULT_TUBERLIN_CATEGORIES)
    out_root = Path(output_dir)
    work_items: list[dict] = []

    for cat in cats:
        if cat not in name_to_id:
            raise ValueError(f"Unknown TU-Berlin category '{cat}'.")
        lbl_id = name_to_id[cat]
        sub = df_all[df_all["label"] == lbl_id].reset_index(drop=True)
        if len(sub) == 0:
            continue

        # Sort by ink complexity and pick evenly spaced strata
        if stratify_by_complexity and len(sub) > per_category:
            complexities = [_estimate_ink_complexity(row["image"]["bytes"]) for _, row in sub.iterrows()]
            order = np.argsort(complexities)
            # Trim extreme bottom/top 5% outliers when pool is big enough
            if len(order) >= per_category + 2:
                lo = 1
                hi = len(order) - 2
            else:
                lo = 0
                hi = len(order) - 1
            pick_pos = np.linspace(lo, hi, per_category).round().astype(int)
            selected_indices = [int(order[p]) for p in pick_pos]
        else:
            selected_indices = list(range(min(per_category, len(sub))))

        slug = cat.strip().lower().replace(" ", "_")
        for rank_idx, row_idx in enumerate(selected_indices):
            row = sub.iloc[row_idx]
            sketch_id = f"tb_{slug}_{rank_idx:03d}_{row_idx:02d}"
            sketch_dir = out_root / slug / sketch_id
            orig_path = sketch_dir / "original.png"
            preprocess_tuberlin_png(
                row["image"]["bytes"],
                save_path=orig_path,
                canvas_size=canvas_size,
            )
            work_items.append({
                "sketch_id": sketch_id,
                "category": cat,
                "source": "tuberlin",
                "image_path": str(orig_path),
                "sketch_dir": str(sketch_dir),
            })

    return work_items
