"""
gemini_judge.py

Automated multimodal VLM judge using Google's free-tier Gemini API to evaluate
5 Fourier-smoothed one-line drawing candidates against their original sketch.

Key anti-bias & free-tier design features:
  - Evaluates all 5 candidates + original sketch in ONE multimodal API call per
    sketch (conserving free-tier RPM/RPD quotas).
  - Shuffles the 5 candidates into neutral slots (Option A..E) using a
    deterministic per-sketch seed and hides true K values so Gemini judges pure
    visual quality rather than anchoring on K order.
  - Enforces strict JSON output (`responseMimeType: "application/json"` +
    `responseSchema`) returning 1-100 quality scores for every option, the best
    option, and a concise rationale.
  - Built-in RPM rate-limiting, exponential backoff on HTTP 429/503, and
    incremental checkpointing so interrupted runs resume cleanly.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import requests

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_MODEL = "gemini-2.5-flash"
OPTION_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _encode_image_b64(image_path: str | Path) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def shuffle_candidates_for_sketch(
    sketch_id: str,
    candidates: list[dict],
    seed_salt: int = 42,
) -> list[tuple[str, dict]]:
    """
    Deterministically shuffles candidate reconstructions into neutral Option A..E
    slots so presentation order does not bias VLM scores.
    """
    if len(candidates) > len(OPTION_LETTERS):
        raise ValueError(f"At most {len(OPTION_LETTERS)} candidates supported per call.")
    digest = hashlib.sha256(f"{seed_salt}:{sketch_id}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    return [(OPTION_LETTERS[i], cand) for i, cand in enumerate(shuffled)]


def build_judge_request_payload(
    original_image_path: str | Path,
    slot_candidates: list[tuple[str, dict]],
    category: str = "",
) -> dict:
    """
    Constructs the multimodal Gemini `generateContent` JSON request body with
    strict structured output schema for 1-100 scoring of every option.
    """
    letters = [letter for letter, _ in slot_candidates]
    letters_csv = ", ".join(letters)
    subject_hint = f" (subject: '{category}')" if category else ""

    prompt_intro = (
        f"You are an expert evaluator of continuous single-line artistic drawings{subject_hint}.\n"
        "You will be shown the ORIGINAL input sketch first, followed by "
        f"{len(slot_candidates)} single-line Fourier-smoothed candidate drawings labeled "
        f"Option {letters[0]} through Option {letters[-1]}.\n\n"
        "Evaluate each candidate on a scale from 1 to 100 based on:\n"
        "  1. Semantic recognizability & fidelity to the original sketch.\n"
        "  2. Smoothness & artistic continuous-line aesthetic appeal (penalize severe "
        "over-smoothing that loses identity AND excessive jagged noise/messy artifacts).\n\n"
        f"Score EVERY option ({letters_csv}) as an integer in [1, 100], pick the single "
        "overall `best_option`, and provide a concise `rationale` (1-2 sentences)."
    )

    parts: list[dict] = [
        {"text": prompt_intro},
        {"text": "ORIGINAL INPUT SKETCH:"},
        {
            "inline_data": {
                "mime_type": "image/png",
                "data": _encode_image_b64(original_image_path),
            }
        },
    ]

    for letter, cand in slot_candidates:
        parts.append({"text": f"OPTION {letter}:"})
        parts.append({
            "inline_data": {
                "mime_type": "image/png",
                "data": _encode_image_b64(cand["image_path"]),
            }
        })

    score_properties = {
        letter: {
            "type": "INTEGER",
            "description": f"Overall quality score (1-100) for Option {letter}.",
        }
        for letter in letters
    }

    response_schema = {
        "type": "OBJECT",
        "properties": {
            "scores": {
                "type": "OBJECT",
                "properties": score_properties,
                "required": letters,
            },
            "best_option": {
                "type": "STRING",
                "enum": letters,
            },
            "rationale": {
                "type": "STRING",
            },
        },
        "required": ["scores", "best_option", "rationale"],
    }

    return {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
            "responseSchema": response_schema,
        },
    }


def parse_judge_response(
    raw_json_text: str,
    sketch_id: str,
    category: str,
    slot_candidates: list[tuple[str, dict]],
    model_name: str,
) -> tuple[list[dict], dict]:
    """
    Validates Gemini's structured JSON response and maps neutral Option A..E
    scores back to the true Fourier cutoff values K.

    Returns:
        Tuple of (`score_rows` for ai_scores.csv, `summary_row` for ai_best_k.csv).
    """
    parsed = json.loads(raw_json_text)
    scores_map = parsed["scores"]
    best_letter = str(parsed["best_option"]).strip().upper()
    rationale = str(parsed.get("rationale", "")).strip()

    rows: list[dict] = []
    for letter, cand in slot_candidates:
        if letter not in scores_map:
            raise ValueError(f"Missing score for Option {letter} in Gemini response.")
        score_val = float(np.clip(float(scores_map[letter]), 1.0, 100.0))
        rows.append({
            "sketch_id": sketch_id,
            "category": category,
            "k": int(cand["k"]),
            "ai_score": score_val,
            "is_best": letter == best_letter,
            "presented_slot": letter,
            "achieved_accuracy": float(cand.get("achieved_accuracy", np.nan)),
            "smoothness": float(cand.get("smoothness", np.nan)),
            "model": model_name,
            "rationale": rationale,
        })

    # Assign 1..N rank (1 = highest score)
    order = np.argsort([-r["ai_score"] for r in rows])
    for rank_idx, row_idx in enumerate(order, start=1):
        rows[row_idx]["rank"] = rank_idx

    rows.sort(key=lambda r: r["k"])

    # Compute summary targets for direct K regression
    ks = np.array([r["k"] for r in rows], dtype=float)
    scores = np.array([r["ai_score"] for r in rows], dtype=float)
    best_row = next((r for r in rows if r["is_best"]), rows[int(np.argmax(scores))])

    # Temperature-scaled softmax weighted K in log-space (smooth continuous target)
    centered = (scores - np.max(scores)) / 10.0
    weights = np.exp(centered)
    weights /= np.sum(weights)
    score_weighted_k = float(np.exp(np.sum(weights * np.log(ks))))

    summary = {
        "sketch_id": sketch_id,
        "category": category,
        "best_k": int(best_row["k"]),
        "best_score": float(best_row["ai_score"]),
        "top_scored_k": int(rows[int(np.argmax(scores))]["k"]),
        "max_score": float(np.max(scores)),
        "min_score": float(np.min(scores)),
        "score_spread": float(np.max(scores) - np.min(scores)),
        "score_weighted_k": score_weighted_k,
        "model": model_name,
        "rationale": rationale,
    }
    return rows, summary


def _call_gemini_api(
    payload: dict,
    api_key: str,
    model: str = DEFAULT_MODEL,
    max_retries: int = 5,
    timeout: float = 90.0,
) -> str:
    """Calls Gemini REST `generateContent` with exponential backoff on 429/503."""
    url = f"{GEMINI_API_BASE}/{model}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }

    for attempt in range(max_retries):
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code == 200:
            body = resp.json()
            candidates = body.get("candidates", [])
            if not candidates:
                raise RuntimeError(f"Gemini returned no candidates: {body}")
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts).strip()
            if not text:
                raise RuntimeError(f"Gemini returned empty text payload: {body}")
            return text

        if resp.status_code in (429, 500, 503) and attempt < max_retries - 1:
            wait_s = min(60.0, (2 ** attempt) * 4.0)
            print(f"  [Rate limit / transient {resp.status_code}] Sleeping {wait_s:.1f}s before retry...")
            time.sleep(wait_s)
            continue

        raise RuntimeError(f"Gemini API error HTTP {resp.status_code}: {resp.text[:400]}")

    raise RuntimeError("Exceeded max_retries calling Gemini API.")


def _simulate_dry_run_response(slot_candidates: list[tuple[str, dict]]) -> str:
    """Produces a deterministic schema-valid response for `--dry-run` verification."""
    scores: dict[str, int] = {}
    for letter, cand in slot_candidates:
        acc = float(cand.get("achieved_accuracy", 0.05))
        smo = float(cand.get("smoothness", 0.05))
        # Balanced heuristic purely for dry-run pipeline verification
        score = int(np.clip(round(92.0 - 380.0 * acc - 140.0 * smo), 10, 98))
        scores[letter] = score
    best_letter = max(scores, key=lambda k: scores[k])
    return json.dumps({
        "scores": scores,
        "best_option": best_letter,
        "rationale": "Dry-run synthetic evaluation verifying multimodal payload and schema mapping.",
    })


def judge_dataset_with_gemini(
    manifest_path: str | Path,
    output_dir: str | Path | None = None,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    rpm: float = 10.0,
    max_sketches: int | None = None,
    dry_run: bool = False,
) -> dict[str, Path]:
    """
    Iterates through all sketches in `manifest.json`, evaluates each sketch's
    5 K-reconstructions with Gemini (1-100 scale), checkpoints incrementally,
    and writes `ai_scores.csv` and `ai_best_k.csv`.
    """
    manifest_file = Path(manifest_path)
    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    out_root = Path(output_dir) if output_dir is not None else manifest_file.parent
    out_root.mkdir(parents=True, exist_ok=True)
    scores_csv = out_root / "ai_scores.csv"
    best_k_csv = out_root / "ai_best_k.csv"
    checkpoint_jsonl = out_root / "gemini_checkpoint.jsonl"

    resolved_key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
    if not dry_run and not resolved_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable is not set. "
            "Export your Google AI Studio free-tier key (`export GEMINI_API_KEY=...`) "
            "or run with `--dry-run` to test without API calls."
        )

    # Load any existing checkpoint rows for seamless resume
    all_score_rows: list[dict] = []
    all_summary_rows: list[dict] = []
    completed_ids: set[str] = set()
    if checkpoint_jsonl.exists():
        with open(checkpoint_jsonl, "r", encoding="utf-8") as ck_f:
            for line in ck_f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                completed_ids.add(rec["summary"]["sketch_id"])
                all_score_rows.extend(rec["scores"])
                all_summary_rows.append(rec["summary"])
        print(f"Resuming from checkpoint: {len(completed_ids)} sketches already judged.")

    sketches = manifest.get("sketches", [])
    if max_sketches is not None:
        sketches = sketches[:max_sketches]

    min_interval_s = 60.0 / max(rpm, 0.1) if not dry_run else 0.0
    last_call_t = 0.0

    for idx, entry in enumerate(sketches, start=1):
        sketch_id = entry["sketch_id"]
        if sketch_id in completed_ids:
            continue

        category = entry.get("category", "")
        candidates = entry["candidates"]
        slot_candidates = shuffle_candidates_for_sketch(sketch_id, candidates)
        payload = build_judge_request_payload(
            original_image_path=entry["original_image_path"],
            slot_candidates=slot_candidates,
            category=category,
        )

        # Respect free-tier RPM limit
        if not dry_run and last_call_t > 0.0:
            elapsed = time.monotonic() - last_call_t
            if elapsed < min_interval_s:
                time.sleep(min_interval_s - elapsed)

        print(f"[{idx}/{len(sketches)}] Judging {sketch_id} ({category}) via {model}{'[DRY-RUN]' if dry_run else ''}...")
        if dry_run:
            raw_text = _simulate_dry_run_response(slot_candidates)
        else:
            last_call_t = time.monotonic()
            raw_text = _call_gemini_api(payload, api_key=resolved_key, model=model)

        score_rows, summary_row = parse_judge_response(
            raw_json_text=raw_text,
            sketch_id=sketch_id,
            category=category,
            slot_candidates=slot_candidates,
            model_name=f"{model}-dry-run" if dry_run else model,
        )

        with open(checkpoint_jsonl, "a", encoding="utf-8") as ck_f:
            ck_f.write(json.dumps({"scores": score_rows, "summary": summary_row}) + "\n")

        all_score_rows.extend(score_rows)
        all_summary_rows.append(summary_row)
        completed_ids.add(sketch_id)
        print(
            f"  -> Best K={summary_row['best_k']} (score={summary_row['best_score']:.0f}/100, "
            f"weighted K={summary_row['score_weighted_k']:.1f})"
        )

    pd.DataFrame(all_score_rows).to_csv(scores_csv, index=False)
    pd.DataFrame(all_summary_rows).to_csv(best_k_csv, index=False)
    print(f"\nSaved Gemini scores to '{scores_csv}' and per-sketch best K to '{best_k_csv}'.")
    return {
        "ai_scores_csv": scores_csv,
        "ai_best_k_csv": best_k_csv,
        "checkpoint_jsonl": checkpoint_jsonl,
    }


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate 5 Fourier K candidates per sketch on a 1-100 scale via Gemini free-tier API."
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to manifest.json produced by k_selection.dataset_builder.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for ai_scores.csv, ai_best_k.csv, and checkpoint (defaults to manifest folder).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Gemini model ID (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--rpm",
        type=float,
        default=10.0,
        help="Max requests per minute to stay within free-tier rate limits (default: 10).",
    )
    parser.add_argument(
        "--max-sketches",
        type=int,
        default=None,
        help="Optional cap on number of sketches to judge in this run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Assemble real base64 payloads & test schema parsing without calling the Gemini API.",
    )
    return parser


if __name__ == "__main__":
    args = _build_cli().parse_args()
    judge_dataset_with_gemini(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        model=args.model,
        rpm=args.rpm,
        max_sketches=args.max_sketches,
        dry_run=args.dry_run,
    )
