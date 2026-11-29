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
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import queue
import random
import threading
import time

import numpy as np
import pandas as pd
import requests

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_MODEL = "gemini-3.8-flash"
# Active multimodal Gemini Flash models to cycle across while staying strictly within free-tier per-model quotas
DEFAULT_FREE_MODELS: list[str] = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
]
OPTION_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _load_api_key_from_dotenv(env_path: Path | None = None) -> str:
    """Reads GEMINI_API_KEY from a local `.env` file without requiring python-dotenv."""
    candidates = [env_path] if env_path is not None else [Path.cwd() / ".env", Path(__file__).resolve().parent.parent / ".env"]
    for path in candidates:
        if path is None or not path.exists():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "GEMINI_API_KEY":
                return v.strip().strip('"').strip("'")
    return ""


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


class _RateLimitError(RuntimeError):
    """Raised when a specific Gemini model hits HTTP 429/503 quota limits."""


def _call_gemini_api_once(
    payload: dict,
    api_key: str,
    model: str = DEFAULT_MODEL,
    timeout: float = 90.0,
) -> str:
    """Single Gemini REST `generateContent` attempt; raises `_RateLimitError` on 429/503."""
    url = f"{GEMINI_API_BASE}/{model}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if resp.status_code == 200:
        body = resp.json()
        candidates = body.get("candidates", [])
        if not candidates:
            raise RuntimeError(f"Gemini ({model}) returned no candidates: {body}")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts).strip()
        if not text:
            raise RuntimeError(f"Gemini ({model}) returned empty text payload: {body}")
        return text

    if resp.status_code in (429, 500, 503):
        raise _RateLimitError(f"HTTP {resp.status_code} on {model}: {resp.text[:250]}")

    raise RuntimeError(f"Gemini API error HTTP {resp.status_code} on {model}: {resp.text[:400]}")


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
    model: str | None = None,
    models: list[str] | None = None,
    api_key: str | None = None,
    rpm_per_model: float = 4.0,
    rpm: float | None = None,
    max_sketches: int | None = None,
    parallel_models: bool = False,
    dry_run: bool = False,
) -> dict[str, Path]:
    """
    Iterates through all sketches in `manifest.json`, evaluates each sketch's
    5 K-reconstructions with Gemini (1-100 scale), cycling round-robin across
    `models` with per-model RPM pacing and automatic 429 cooldown failover.
    Checkpoints incrementally and writes `ai_scores.csv` and `ai_best_k.csv`.
    """
    manifest_file = Path(manifest_path)
    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    out_root = Path(output_dir) if output_dir is not None else manifest_file.parent
    out_root.mkdir(parents=True, exist_ok=True)
    scores_csv = out_root / "ai_scores.csv"
    best_k_csv = out_root / "ai_best_k.csv"
    checkpoint_jsonl = out_root / "gemini_checkpoint.jsonl"

    if models:
        model_pool = list(models)
    elif model:
        model_pool = [model]
    else:
        model_pool = list(DEFAULT_FREE_MODELS)

    effective_rpm = float(rpm if rpm is not None else rpm_per_model)
    min_interval_s = 60.0 / max(effective_rpm, 0.1) if not dry_run else 0.0

    resolved_key = api_key or os.environ.get("GEMINI_API_KEY", "").strip() or _load_api_key_from_dotenv()
    if not dry_run and not resolved_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable is not set (and not found in .env). "
            "Set GEMINI_API_KEY in your environment or .env file, "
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
        print(f"Resuming from checkpoint: {len(completed_ids)} sketches already judged.", flush=True)

    sketches = manifest.get("sketches", [])
    if max_sketches is not None:
        sketches = sketches[:max_sketches]

    pending: list[tuple[int, dict]] = [
        (idx, entry)
        for idx, entry in enumerate(sketches, start=1)
        if entry["sketch_id"] not in completed_ids
    ]

    if not pending:
        pd.DataFrame(all_score_rows).to_csv(scores_csv, index=False)
        pd.DataFrame(all_summary_rows).to_csv(best_k_csv, index=False)
        print("All requested sketches already judged in checkpoint.", flush=True)
        return {
            "ai_scores_csv": scores_csv,
            "ai_best_k_csv": best_k_csv,
            "checkpoint_jsonl": checkpoint_jsonl,
        }

    # Per-model rate-limit timestamps and cooldown timers
    last_call_by_model: dict[str, float] = {m: 0.0 for m in model_pool}
    cooldown_until: dict[str, float] = {m: 0.0 for m in model_pool}
    io_lock = threading.Lock()

    def _record_result(score_rows: list[dict], summary_row: dict) -> None:
        with io_lock:
            with open(checkpoint_jsonl, "a", encoding="utf-8") as ck_f:
                ck_f.write(json.dumps({"scores": score_rows, "summary": summary_row}) + "\n")
            all_score_rows.extend(score_rows)
            all_summary_rows.append(summary_row)
            completed_ids.add(summary_row["sketch_id"])
            print(
                f"  -> [{len(completed_ids)}/{len(sketches)}] {summary_row['sketch_id']} "
                f"({summary_row['model']}): Best K={summary_row['best_k']} "
                f"(score={summary_row['best_score']:.0f}/100, weighted K={summary_row['score_weighted_k']:.1f})",
                flush=True,
            )
            if len(completed_ids) % 20 == 0:
                pd.DataFrame(all_score_rows).to_csv(scores_csv, index=False)
                pd.DataFrame(all_summary_rows).to_csv(best_k_csv, index=False)

    if parallel_models and not dry_run and len(model_pool) > 1:
        work_q: queue.Queue[tuple[int, dict]] = queue.Queue()
        for item in pending:
            work_q.put(item)

        def _model_worker(assigned_model: str, stagger_s: float) -> None:
            if stagger_s > 0:
                time.sleep(stagger_s)
            last_t = 0.0
            while True:
                try:
                    idx, entry = work_q.get_nowait()
                except queue.Empty:
                    return
                sketch_id = entry["sketch_id"]
                category = entry.get("category", "")
                slot_candidates = shuffle_candidates_for_sketch(sketch_id, entry["candidates"])
                payload = build_judge_request_payload(
                    original_image_path=entry["original_image_path"],
                    slot_candidates=slot_candidates,
                    category=category,
                )
                raw_text = ""
                for attempt in range(6):
                    if last_t > 0.0:
                        elapsed = time.monotonic() - last_t
                        if elapsed < min_interval_s:
                            time.sleep(min_interval_s - elapsed)
                    last_t = time.monotonic()
                    try:
                        raw_text = _call_gemini_api_once(payload, api_key=resolved_key, model=assigned_model)
                        break
                    except _RateLimitError as exc:
                        wait_s = min(90.0, 20.0 * (2 ** min(attempt, 2)))
                        print(f"  [RateLimit] {assigned_model} on {sketch_id}: {exc} -> sleeping {wait_s:.0f}s", flush=True)
                        time.sleep(wait_s)
                else:
                    raise RuntimeError(f"Model {assigned_model} exhausted retries on {sketch_id}.")

                score_rows, summary_row = parse_judge_response(
                    raw_json_text=raw_text,
                    sketch_id=sketch_id,
                    category=category,
                    slot_candidates=slot_candidates,
                    model_name=assigned_model,
                )
                _record_result(score_rows, summary_row)
                work_q.task_done()

        with ThreadPoolExecutor(max_workers=len(model_pool)) as pool:
            futures = [
                pool.submit(_model_worker, m, i * 0.6)
                for i, m in enumerate(model_pool)
            ]
            for fut in as_completed(futures):
                fut.result()
    else:
        rr_cursor = 0
        for idx, entry in pending:
            sketch_id = entry["sketch_id"]
            category = entry.get("category", "")
            candidates = entry["candidates"]
            slot_candidates = shuffle_candidates_for_sketch(sketch_id, candidates)
            payload = build_judge_request_payload(
                original_image_path=entry["original_image_path"],
                slot_candidates=slot_candidates,
                category=category,
            )

            chosen_model = model_pool[rr_cursor % len(model_pool)]
            rr_cursor += 1

            if dry_run:
                print(f"[{idx}/{len(sketches)}] Judging {sketch_id} ({category}) via {chosen_model}[DRY-RUN]...", flush=True)
                raw_text = _simulate_dry_run_response(slot_candidates)
                used_model = f"{chosen_model}-dry-run"
            else:
                raw_text = ""
                used_model = chosen_model
                for attempt in range(max(6, len(model_pool) * 3)):
                    now = time.monotonic()
                    ordered = [
                        model_pool[(rr_cursor - 1 + offset) % len(model_pool)]
                        for offset in range(len(model_pool))
                    ]
                    ready_models = [m for m in ordered if cooldown_until[m] <= now]
                    if not ready_models:
                        soonest = min(ordered, key=lambda m: cooldown_until[m])
                        sleep_s = max(0.5, cooldown_until[soonest] - now)
                        print(f"  [All models cooling down] Sleeping {sleep_s:.1f}s for {soonest}...", flush=True)
                        time.sleep(sleep_s)
                        cand_model = soonest
                    else:
                        cand_model = ready_models[0]

                    if last_call_by_model[cand_model] > 0.0:
                        elapsed = time.monotonic() - last_call_by_model[cand_model]
                        if elapsed < min_interval_s:
                            time.sleep(min_interval_s - elapsed)

                    print(f"[{idx}/{len(sketches)}] Judging {sketch_id} ({category}) via {cand_model}...", flush=True)
                    last_call_by_model[cand_model] = time.monotonic()
                    try:
                        raw_text = _call_gemini_api_once(payload, api_key=resolved_key, model=cand_model)
                        used_model = cand_model
                        break
                    except _RateLimitError as exc:
                        cooldown_s = min(90.0, 15.0 * (2 ** min(attempt, 3)))
                        cooldown_until[cand_model] = time.monotonic() + cooldown_s
                        print(f"  [Failover] {exc} -> cooling {cand_model} for {cooldown_s:.0f}s, switching model...", flush=True)
                else:
                    raise RuntimeError(f"All models failed/rate-limited while judging {sketch_id}.")

            score_rows, summary_row = parse_judge_response(
                raw_json_text=raw_text,
                sketch_id=sketch_id,
                category=category,
                slot_candidates=slot_candidates,
                model_name=used_model,
            )
            _record_result(score_rows, summary_row)

    pd.DataFrame(all_score_rows).to_csv(scores_csv, index=False)
    pd.DataFrame(all_summary_rows).to_csv(best_k_csv, index=False)
    print(f"\nSaved Gemini scores to '{scores_csv}' and per-sketch best K to '{best_k_csv}'.", flush=True)
    return {
        "ai_scores_csv": scores_csv,
        "ai_best_k_csv": best_k_csv,
        "checkpoint_jsonl": checkpoint_jsonl,
    }


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate 5 Fourier K candidates per sketch on a 1-100 scale via Gemini API."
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
        "--models",
        nargs="+",
        default=DEFAULT_FREE_MODELS,
        help=f"One or more Gemini models to cycle across (default: {' '.join(DEFAULT_FREE_MODELS)}).",
    )
    parser.add_argument(
        "--rpm",
        type=float,
        default=4.0,
        help="Max requests per minute PER MODEL to stay strictly within free-tier quotas (default: 4).",
    )
    parser.add_argument(
        "--max-sketches",
        type=int,
        default=None,
        help="Optional cap on number of sketches to judge in this run.",
    )
    parser.add_argument(
        "--parallel-models",
        action="store_true",
        help="Run one worker thread per model in parallel, each strictly enforcing its own --rpm limit.",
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
        models=args.models,
        rpm_per_model=args.rpm,
        max_sketches=args.max_sketches,
        parallel_models=args.parallel_models,
        dry_run=args.dry_run,
    )
