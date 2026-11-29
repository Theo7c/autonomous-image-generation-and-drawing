"""
quickdraw_loader.py

Streams recognized vector sketches directly from Google's public Quick, Draw!
simplified NDJSON dataset (Cloud Storage), caches lightweight subsets locally,
and rasterizes polylines into clean high-contrast black-on-white PNGs tailored
for Lee's medial-axis thinning in Step 1 (`path_generation.graph_formulation`).
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw
import requests

QUICKDRAW_BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified"

# 60 verified diverse Quick, Draw! categories spanning 6 geometric families:
# organic silhouettes, spiky/high-curvature, architecture/straight lines,
# multi-component vehicles/detail, tools/instruments, and animals/flora.
DEFAULT_CATEGORIES: list[str] = [
    # Organic curves & silhouettes
    "apple", "cloud", "pear", "banana", "whale",
    "mushroom", "dolphin", "penguin", "duck", "snail",
    # Spiky & high-curvature
    "hedgehog", "cactus", "crown", "star", "pineapple",
    "snowflake", "lightning", "crab", "spider", "dragon",
    # Architecture & straight lines
    "house", "castle", "bridge", "lighthouse", "windmill",
    "skyscraper", "tent", "barn", "church", "The Eiffel Tower",
    # Multi-component & vehicles
    "bicycle", "eyeglasses", "butterfly", "sailboat", "helicopter",
    "airplane", "train", "tractor", "bus", "hot air balloon",
    # Instruments & tools
    "guitar", "violin", "piano", "scissors", "key",
    "umbrella", "hammer", "camera", "clock", "fish",
    # Animals & flora
    "cat", "dog", "horse", "elephant", "giraffe",
    "owl", "flamingo", "octopus", "tree", "flower",
]


def _slugify(category: str) -> str:
    return category.strip().lower().replace(" ", "_")


def _sketch_complexity_key(rec: dict) -> tuple[int, int]:
    """Returns `(num_strokes, total_points)` for complexity-stratified sampling."""
    drawing = rec.get("drawing", [])
    n_strokes = len(drawing)
    n_pts = sum(len(s[0]) for s in drawing if len(s) >= 2)
    return (n_strokes, n_pts)


def fetch_quickdraw_category(
    category: str,
    count: int = 10,
    cache_dir: str | Path = "data/quickdraw_cache",
    recognized_only: bool = True,
    min_strokes: int = 1,
    max_strokes: int | None = None,
    diverse_sample: bool = True,
    pool_multiplier: int = 20,
    timeout: float = 30.0,
) -> list[dict]:
    """
    Streams sketches for `category` from the Google Quick, Draw! simplified
    NDJSON bucket and caches the subset locally.

    When `diverse_sample=True`, scans a lightweight pool (`max(count * pool_multiplier, 120)`
    recognized records, typically <100 KB) and selects `count` sketches evenly
    stratified by `(num_strokes, total_points)` so even sketches within the same
    category span simple to complex drawings rather than near-duplicates.

    Args:
        category: Quick, Draw! category name (e.g. 'cat', 'bicycle', 'The Eiffel Tower').
        count: Number of sketches to return.
        cache_dir: Directory for local `.ndjson` cache files.
        recognized_only: Keep only sketches recognized by Google's classifier.
        min_strokes: Minimum stroke count filter (drops empty/degenerate sketches).
        max_strokes: Optional maximum stroke count filter.
        diverse_sample: If True, stratify across stroke-complexity quantiles.
        pool_multiplier: Candidate pool factor when `diverse_sample=True`.
        timeout: HTTP timeout in seconds.

    Returns:
        List of Quick, Draw! sketch dicts containing 'key_id', 'word', 'drawing', etc.
    """
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    slug = _slugify(category)
    cache_file = cache_root / f"{slug}.ndjson"

    target_pool = max(count * pool_multiplier, 120) if (diverse_sample and count > 1) else count
    records: list[dict] = []
    seen_ids: set[str] = set()

    def _matches(rec: dict) -> bool:
        if recognized_only and not rec.get("recognized", True):
            return False
        drawing = rec.get("drawing", [])
        if len(drawing) < min_strokes:
            return False
        if max_strokes is not None and len(drawing) > max_strokes:
            return False
        return True

    # 1. Read existing local cache first
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key_id = str(rec.get("key_id", len(records)))
                if key_id in seen_ids:
                    continue
                if _matches(rec):
                    records.append(rec)
                    seen_ids.add(key_id)
                if len(records) >= target_pool:
                    break

    # 2. Stream remaining records directly from Google Cloud Storage if pool is smaller than needed
    if len(records) < target_pool:
        url = f"{QUICKDRAW_BASE_URL}/{quote(category.strip())}.ndjson"
        with requests.get(url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with open(cache_file, "a", encoding="utf-8") as out_f:
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    rec = json.loads(raw_line)
                    key_id = str(rec.get("key_id", len(records)))
                    if key_id in seen_ids:
                        continue
                    if _matches(rec):
                        out_f.write(json.dumps(rec) + "\n")
                        records.append(rec)
                        seen_ids.add(key_id)
                    if len(records) >= target_pool:
                        break

    if not diverse_sample or len(records) <= count:
        return records[:count]

    # Stratify evenly from the 5th to 95th complexity percentile (avoids extreme outliers)
    records_sorted = sorted(records, key=_sketch_complexity_key)
    lo = int(0.05 * (len(records_sorted) - 1))
    hi = int(0.95 * (len(records_sorted) - 1))
    pick_idxs = np.unique(np.round(np.linspace(lo, hi, count)).astype(int))
    return [records_sorted[int(i)] for i in pick_idxs]


def render_quickdraw_sketch(
    drawing: list[list[list[float]]],
    save_path: str | Path | None = None,
    canvas_size: int = 512,
    margin: int = 40,
    stroke_width: int = 6,
) -> Image.Image:
    """
    Renders a Quick, Draw! vector stroke sequence `[[xs, ys], ...]` onto a
    high-contrast black-on-white grayscale PNG normalized to fit comfortably
    inside `canvas_size x canvas_size`.

    Args:
        drawing: Quick, Draw! stroke list, where each stroke is `[x_coords, y_coords]`.
        save_path: Optional output path to save the rendered PNG.
        canvas_size: Square output resolution in pixels (default 512).
        margin: Outer whitespace border in pixels (default 40).
        stroke_width: Rendered pen stroke thickness in pixels (default 6).

    Returns:
        PIL grayscale (`'L'`) Image with black strokes (0) on white background (255).
    """
    all_x: list[float] = []
    all_y: list[float] = []
    for stroke in drawing:
        if len(stroke) >= 2 and len(stroke[0]) > 0:
            all_x.extend(stroke[0])
            all_y.extend(stroke[1])

    if not all_x:
        raise ValueError("Quick, Draw! sketch contains no coordinate points.")

    x_arr = np.asarray(all_x, dtype=float)
    y_arr = np.asarray(all_y, dtype=float)
    min_x, max_x = float(x_arr.min()), float(x_arr.max())
    min_y, max_y = float(y_arr.min()), float(y_arr.max())
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)

    usable = max(16.0, float(canvas_size - 2 * margin))
    scale = usable / max(span_x, span_y)
    offset_x = (canvas_size - span_x * scale) / 2.0
    offset_y = (canvas_size - span_y * scale) / 2.0

    img = Image.new("L", (canvas_size, canvas_size), color=255)
    draw = ImageDraw.Draw(img)
    r = max(1, stroke_width // 2)

    for stroke in drawing:
        if len(stroke) < 2:
            continue
        xs, ys = stroke[0], stroke[1]
        if len(xs) == 0:
            continue
        pts = [
            ((float(x) - min_x) * scale + offset_x, (float(y) - min_y) * scale + offset_y)
            for x, y in zip(xs, ys)
        ]
        if len(pts) == 1:
            px, py = pts[0]
            draw.ellipse((px - r, py - r, px + r, py + r), fill=0)
        else:
            draw.line(pts, fill=0, width=stroke_width, joint="curve")
            for px, py in pts:
                draw.ellipse((px - r, py - r, px + r, py + r), fill=0)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out)

    return img


def load_local_sketches(input_dir: str | Path) -> list[dict]:
    """
    Discovers raster sketches (`.png`, `.jpg`, `.jpeg`, `.bmp`) in `input_dir`
    (recursively) and wraps them in a uniform metadata format matching Quick, Draw!
    entries so `dataset_builder.py` can process local sketches seamlessly.
    """
    root = Path(input_dir)
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    items: list[dict] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in exts:
            category = path.parent.name if path.parent != root else "local"
            items.append({
                "sketch_id": f"{_slugify(category)}_{path.stem}",
                "category": category,
                "source": "local",
                "image_path": str(path),
            })
    return items
