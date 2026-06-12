#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import requests
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI
from PIL import Image


ROOT = Path("/file/share/data_jyz/uav")
STAGE2 = ROOT / "generation_workspace/outputs/birmingham/stage2"
SOURCE_DIR = STAGE2 / "03_nb2_default_coastline_inputs_v1"
SOURCE_MANIFEST = SOURCE_DIR / "manifest.json"
DEFAULT_OUTDIR = STAGE2 / "04_nb2_closed_loop_review_v1"
NB2_SCRIPT = ROOT / "scripts/nano_banana_2_backend_pool.py"
ENV_FILE = ROOT / "generation_workspace/run_configs/image_backend.env"
REVIEWER_SCRIPT = ROOT / "generation_workspace/scripts/stage2/reviewer/auto_image_reviewer.py"
RUNNER_SCRIPT = ROOT / "generation_workspace/scripts/stage2/nb2_runner.py"
EXPORTER_SCRIPT = ROOT / "generation_workspace/scripts/stage2/03_export_nb2_default_coastline_inputs.py"

if str(REVIEWER_SCRIPT.parent) not in sys.path:
    sys.path.insert(0, str(REVIEWER_SCRIPT.parent))
if str(RUNNER_SCRIPT.parent) not in sys.path:
    sys.path.insert(0, str(RUNNER_SCRIPT.parent))

from sam3_river_mask import DEFAULT_SAM_SERVICE_URL, SamTextPromptClient  # noqa: E402
from writeback_common import center_mask_padded_from_row, resolve_source_invalid_local  # noqa: E402


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


DEFAULT_PROXY = parse_env_file(ENV_FILE).get("IMAGE_PROXY")


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


reviewer = load_module("stage2_auto_image_reviewer", REVIEWER_SCRIPT)
runner = load_module("stage2_nb2_default_runner", RUNNER_SCRIPT)
exporter = load_module("stage2_export_nb2_default_inputs", EXPORTER_SCRIPT)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Closed-loop NB2 generation with hard-fail reviewer gates and serial retry candidates."
    )
    parser.add_argument("--manifest", type=Path, default=SOURCE_MANIFEST)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--env-file", type=Path, default=ENV_FILE)
    parser.add_argument("--proxy", default=DEFAULT_PROXY)
    parser.add_argument("--no-proxy", action="store_true")
    parser.add_argument("--local-nb2-service-url", default=None)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--backend-timeout", type=float, default=300.0)
    parser.add_argument("--backend-pool-file", type=Path, default=None)
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=1,
        help="Internal Vertex retries per candidate. Closed-loop runs default to 1 so total attempts are controlled by --max-candidates-per-window.",
    )
    parser.add_argument(
        "--upstream-max-retries",
        type=int,
        default=0,
        help="Retries inside one NB2 backend-pool invocation before the closed-loop runner moves to the next candidate.",
    )
    parser.add_argument("--backend-max-parallel-backends", type=int, default=2)
    parser.add_argument("--backend-hedge-delay-sec", type=float, default=20.0)
    parser.add_argument("--backend-attempt-timeout-slop-sec", type=float, default=20.0)
    parser.add_argument("--backend-max-cooldown-sec", type=float, default=1800.0)
    parser.add_argument("--backend-fatal-cooldown-sec", type=float, default=3600.0)
    parser.add_argument("--first-candidates", type=int, default=1)
    parser.add_argument("--rescue-candidates", type=int, default=3)
    parser.add_argument(
        "--max-candidates-per-window",
        type=int,
        default=3,
        help="Total serial NB2 candidates per window. Stops early on first accepted candidate.",
    )
    parser.add_argument("--generation-workers", type=int, default=3)
    parser.add_argument("--review-workers", type=int, default=3)
    parser.add_argument("--sleep-between-attempts-sec", type=float, default=20.0)
    parser.add_argument(
        "--upstream-failure-cooldown-sec",
        type=float,
        default=15.0,
        help="Sleep after a candidate whose NB2 generation hit upstream retryable failures before trying the next candidate.",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--no-resume", action="store_true", help="Ignore an existing closed_loop_results_partial.json.")

    parser.add_argument("--backend", choices=("responses", "codex"), default="responses")
    parser.add_argument("--fallback-backend", choices=("none", "codex"), default="none")
    parser.add_argument("--model", default=None)
    parser.add_argument("--codex-config", type=Path, default=reviewer.DEFAULT_CODEX_CONFIG)
    parser.add_argument("--codex-auth", type=Path, default=reviewer.DEFAULT_CODEX_AUTH)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--user-agent", default="codex-cli/0.129.0")
    parser.add_argument("--header", action="append", default=[])
    parser.add_argument("--votes", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--review-policy", choices=("balanced", "high_precision"), default="high_precision")
    parser.add_argument("--image-detail", choices=("low", "high", "auto"), default="low")
    parser.add_argument("--responses-max-image-side", type=int, default=768)
    parser.add_argument("--responses-image-mode", choices=("compact", "full"), default="compact")
    parser.add_argument("--codex-image-mode", choices=("compact", "full"), default="compact")
    parser.add_argument("--accept-score-threshold", type=int, default=70)
    parser.add_argument("--accept-confidence-threshold", type=float, default=0.70)
    parser.add_argument("--outside-change-ratio-hard-fail", type=float, default=0.0)
    parser.add_argument("--water-change-ratio-hard-fail", type=float, default=0.0)
    parser.add_argument("--residual-magenta-hard-fail", type=int, default=1)
    parser.add_argument("--enable-region-threshold-gate", dest="enable_region_threshold_gate", action="store_true")
    parser.add_argument("--disable-region-threshold-gate", dest="enable_region_threshold_gate", action="store_false")
    parser.add_argument("--region-gate-mode", choices=("single_metric", "sea_quality"), default="sea_quality")
    parser.add_argument("--region-threshold-metric", default="sea_changed_gt25_ratio")
    parser.add_argument("--region-threshold-value", type=float, default=0.02)
    parser.add_argument("--sea-p95-maxchan-threshold", type=float, default=15.0)
    parser.add_argument("--sea-changed-gt10-ratio-threshold", type=float, default=0.07)
    parser.add_argument("--land-changed-gt25-ratio-threshold", type=float, default=0.0)
    parser.add_argument("--enable-land-tamper-gate", dest="enable_land_tamper_gate", action="store_true")
    parser.add_argument("--disable-land-tamper-gate", dest="enable_land_tamper_gate", action="store_false")
    parser.add_argument("--land-largest-component-gt25-ratio-threshold", type=float, default=0.01)
    parser.add_argument("--enable-hard-edge-vlm-gate", dest="enable_hard_edge_vlm_gate", action="store_true")
    parser.add_argument("--disable-hard-edge-vlm-gate", dest="enable_hard_edge_vlm_gate", action="store_false")
    parser.add_argument("--hard-edge-votes", type=int, default=3)
    parser.add_argument("--hard-edge-image-detail", choices=("low", "high", "auto"), default="high")
    parser.add_argument("--hard-edge-max-image-side", type=int, default=768)
    parser.add_argument("--hard-edge-reference-sheet", type=Path, default=reviewer.DEFAULT_HARD_EDGE_REFERENCE)
    parser.add_argument("--sea-mask", type=Path, default=reviewer.DEFAULT_SEA_MASK)
    parser.add_argument("--river-mask", type=Path, default=reviewer.DEFAULT_RIVER_MASK)
    parser.add_argument("--enable-river-color-gate", dest="enable_river_color_gate", action="store_true")
    parser.add_argument("--disable-river-color-gate", dest="enable_river_color_gate", action="store_false")
    parser.add_argument("--river-color-gate-summary", type=Path, default=reviewer.DEFAULT_RIVER_COLOR_GATE_SUMMARY)
    parser.add_argument("--enable-context-stability-gate", dest="enable_context_stability_gate", action="store_true")
    parser.add_argument("--disable-context-stability-gate", dest="enable_context_stability_gate", action="store_false")
    parser.add_argument("--context-outside-gt25-threshold", type=float, default=0.20)
    parser.add_argument("--context-window32-max-mean-threshold", type=float, default=80.0)
    parser.add_argument("--context-block-median-shift-threshold", type=float, default=2.0)
    parser.add_argument("--context-block-p90-shift-threshold", type=float, default=5.0)
    parser.add_argument("--context-block-soft-shift-threshold", type=float, default=1.0)
    parser.add_argument("--context-block-soft-p90-threshold", type=float, default=3.0)
    parser.add_argument("--context-block-soft-coherence-threshold", type=float, default=0.80)
    parser.add_argument("--sam-service-url", default=DEFAULT_SAM_SERVICE_URL)
    parser.add_argument("--sam-timeout", type=float, default=60.0)
    parser.set_defaults(
        enable_region_threshold_gate=True,
        enable_land_tamper_gate=True,
        enable_hard_edge_vlm_gate=True,
        enable_river_color_gate=True,
        enable_context_stability_gate=True,
    )
    return parser.parse_args()


def selected_rows(source: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = list(source.get("selected") or [])
    if args.sample_id:
        wanted = set(args.sample_id)
        rows = [
            row
            for row in rows
            if str(row.get("stem")) in wanted
            or f"coastline_extra_{int(row.get('index', -1)):02d}" in wanted
            or str(row.get("index")) in wanted
        ]
    if args.limit:
        rows = rows[: args.limit]
    return rows


def load_json_file(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def upsert_tile_record(manifest: dict[str, Any], tile_record: dict[str, Any]) -> None:
    tiles = list(manifest.get("tiles") or [])
    idx = int(tile_record["index"])
    for pos, existing in enumerate(tiles):
        if int(existing.get("index", -1)) == idx:
            tiles[pos] = tile_record
            manifest["tiles"] = tiles
            return
    tiles.append(tile_record)
    manifest["tiles"] = tiles


def persist_partial(manifest: dict[str, Any], partial_path: Path, tile_record: dict[str, Any] | None = None) -> None:
    if tile_record is not None:
        upsert_tile_record(manifest, tile_record)
    manifest["completed_count"] = sum(1 for tile in manifest.get("tiles", []) if tile.get("status") == "completed")
    manifest["failed_count"] = sum(
        1
        for tile in manifest.get("tiles", [])
        if tile.get("status") in {"failed_after_attempts", "failed_after_rescue"}
    )
    partial_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def reviewer_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        backend=args.backend,
        fallback_backend=args.fallback_backend,
        model=args.model,
        codex_config=args.codex_config,
        codex_auth=args.codex_auth,
        base_url=args.base_url,
        api_key=args.api_key,
        user_agent=args.user_agent,
        header=args.header,
        votes=args.votes,
        temperature=args.temperature,
        timeout=args.timeout,
        workers=1,
        review_policy=args.review_policy,
        image_detail=args.image_detail,
        responses_max_image_side=args.responses_max_image_side,
        responses_image_mode=args.responses_image_mode,
        codex_image_mode=args.codex_image_mode,
        gate_only=True,
        accept_score_threshold=args.accept_score_threshold,
        accept_confidence_threshold=args.accept_confidence_threshold,
        outside_change_ratio_hard_fail=args.outside_change_ratio_hard_fail,
        water_change_ratio_hard_fail=args.water_change_ratio_hard_fail,
        residual_magenta_hard_fail=args.residual_magenta_hard_fail,
        enable_region_threshold_gate=args.enable_region_threshold_gate,
        region_gate_mode=args.region_gate_mode,
        region_threshold_metric=args.region_threshold_metric,
        region_threshold_value=args.region_threshold_value,
        sea_p95_maxchan_threshold=args.sea_p95_maxchan_threshold,
        sea_changed_gt10_ratio_threshold=args.sea_changed_gt10_ratio_threshold,
        land_changed_gt25_ratio_threshold=args.land_changed_gt25_ratio_threshold,
        enable_land_tamper_gate=args.enable_land_tamper_gate,
        land_largest_component_gt25_ratio_threshold=args.land_largest_component_gt25_ratio_threshold,
        enable_hard_edge_vlm_gate=args.enable_hard_edge_vlm_gate,
        hard_edge_votes=args.hard_edge_votes,
        hard_edge_image_detail=args.hard_edge_image_detail,
        hard_edge_max_image_side=args.hard_edge_max_image_side,
        hard_edge_reference_sheet=args.hard_edge_reference_sheet,
        sea_mask=args.sea_mask,
        river_mask=args.river_mask,
        enable_river_color_gate=args.enable_river_color_gate,
        river_color_gate_summary=args.river_color_gate_summary,
        enable_context_stability_gate=args.enable_context_stability_gate,
        context_outside_gt25_threshold=args.context_outside_gt25_threshold,
        context_window32_max_mean_threshold=args.context_window32_max_mean_threshold,
        context_block_median_shift_threshold=args.context_block_median_shift_threshold,
        context_block_p90_shift_threshold=args.context_block_p90_shift_threshold,
        context_block_soft_shift_threshold=args.context_block_soft_shift_threshold,
        context_block_soft_p90_threshold=args.context_block_soft_p90_threshold,
        context_block_soft_coherence_threshold=args.context_block_soft_coherence_threshold,
    )


def candidate_prefix(row: dict[str, Any], wave: str, candidate_index: int) -> str:
    name = f"coastline_extra_{int(row['index']):02d}"
    return f"{name}_{wave}_cand{candidate_index:02d}_magenta_dilate3_seapad32_nb2"


def load_mask(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def save_mask(path: Path, mask: np.ndarray) -> None:
    Image.fromarray(mask.astype(np.uint8) * 255, "L").save(path)


def row_tile_type(row: dict[str, Any]) -> str:
    value = row.get("tile_type")
    text = str(value).strip().lower() if value is not None else ""
    if text in {"land", "river", "sea", "estuary"}:
        return text
    raise KeyError(f"selected row is missing a valid tile_type: {row.get('window_index')}")


def row_prompt_path(row: dict[str, Any], source_prompt: Path) -> Path:
    prompt_value = row.get("prompt_path")
    if prompt_value:
        return Path(str(prompt_value)).resolve()
    return source_prompt


def mask_overlay(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.42) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    col = np.array(color, dtype=np.float32)
    out[mask] = out[mask] * (1.0 - alpha) + col * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def finalize_candidate_with_sam(
    row: dict[str, Any],
    candidate: dict[str, Any],
    *,
    sam_client: SamTextPromptClient,
) -> dict[str, Any]:
    sample_dir = Path(candidate["outdir"])
    prefix = str(candidate["prefix"])
    original = Image.open(row["outputs"]["rgb"]).convert("RGB")
    raw = Image.open(candidate["output_image"]).convert("RGB")
    if raw.size != original.size:
        raw = raw.resize(original.size, Image.Resampling.LANCZOS)
    original_arr = np.asarray(original)
    raw_arr = np.asarray(raw)
    invalid = load_mask(row["outputs"]["invalid_mask"])
    sea_mask_path = row["outputs"].get("outside_mask") or row["outputs"].get("sea_mask")
    if not sea_mask_path:
        raise KeyError("outside_mask")
    sea = load_mask(sea_mask_path)
    if invalid.shape != original_arr.shape[:2] or sea.shape != original_arr.shape[:2]:
        raise ValueError(
            f"mask shape mismatch for {prefix}: invalid={invalid.shape} sea={sea.shape} rgb={original_arr.shape[:2]}"
        )

    sam_dir = sample_dir / "sam3_river"
    sam_result = sam_client.infer_best(raw_arr, sam_dir)
    if sam_result.mask is None:
        raise RuntimeError(f"SAM3 returned no river mask for {prefix}")
    sam_mask = sam_result.mask
    if sam_mask.shape != original_arr.shape[:2]:
        raise ValueError(f"SAM mask shape mismatch for {prefix}: {sam_mask.shape} vs {original_arr.shape[:2]}")

    final_invalid = invalid | sam_mask
    final_writeback_mask = exporter.make_writeback_mask(final_invalid, sea)
    final_arr = original_arr.copy()
    final_arr[final_writeback_mask] = raw_arr[final_writeback_mask]

    sam_mask_path = sam_dir / "sam3_river_mask_corrected_little_bitorder.png"
    sam_overlay_path = sam_dir / "sam3_river_overlay_on_nb2_corrected_little_bitorder.png"
    request_path = sam_dir / "request.json"
    response_path = sam_dir / "response.json"
    final_invalid_path = sample_dir / f"{prefix}_final_invalid_for_writeback.png"
    final_writeback_mask_path = sample_dir / f"{prefix}_final_writeback_mask.png"
    final_writeback_composite_path = sample_dir / f"{prefix}_final_writeback_composite.png"
    final_writeback_overlay_path = sample_dir / f"{prefix}_final_writeback_overlay.png"

    save_mask(sam_mask_path, sam_mask)
    Image.fromarray(mask_overlay(raw_arr, sam_mask, (0, 210, 255)), "RGB").save(sam_overlay_path)
    request_path.write_text(
        json.dumps(
            {
                "service_url": sam_client.service_url,
                "text_prompt": sam_result.prompt,
                "image_shape": list(raw_arr.shape),
                "mode": "best_of_prompt_set",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    response_path.write_text(json.dumps(sam_result.raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_mask(final_invalid_path, final_invalid)
    save_mask(final_writeback_mask_path, final_writeback_mask)
    Image.fromarray(final_arr, "RGB").save(final_writeback_composite_path)
    Image.fromarray(mask_overlay(original_arr, final_writeback_mask, (255, 210, 0)), "RGB").save(final_writeback_overlay_path)

    return {
        "status": "completed",
        "service_url": sam_client.service_url,
        "prompt": sam_result.prompt,
        "sam_mask_pixels": int(sam_mask.sum()),
        "final_invalid_pixels": int(final_invalid.sum()),
        "final_writeback_mask_pixels": int(final_writeback_mask.sum()),
        "extra_final_writeback_mask_pixels": int((final_writeback_mask & ~load_mask(row["outputs"]["writeback_mask"])).sum())
        if row["outputs"].get("writeback_mask")
        else int((final_writeback_mask & ~load_mask(row["outputs"]["visual_mask"])).sum()),
        "outputs": {
            "sam_request": str(request_path.resolve()),
            "sam_response": str(response_path.resolve()),
            "sam_mask": str(sam_mask_path.resolve()),
            "sam_overlay_on_nb2": str(sam_overlay_path.resolve()),
            "sam_fallback_summary": str((sam_dir / "fallback_summary.json").resolve()),
            "final_invalid_for_writeback": str(final_invalid_path.resolve()),
            "final_writeback_mask": str(final_writeback_mask_path.resolve()),
            "final_writeback_composite": str(final_writeback_composite_path.resolve()),
            "final_writeback_overlay": str(final_writeback_overlay_path.resolve()),
        },
    }


def finalize_candidate_without_sam(row: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    sample_dir = Path(candidate["outdir"])
    prefix = str(candidate["prefix"])
    original = Image.open(row["outputs"]["rgb"]).convert("RGB")
    raw = Image.open(candidate["output_image"]).convert("RGB")
    if raw.size != original.size:
        raw = raw.resize(original.size, Image.Resampling.LANCZOS)
    original_arr = np.asarray(original)
    raw_arr = np.asarray(raw)
    invalid = load_mask(row["outputs"]["invalid_mask"])
    writeback_mask_path = row["outputs"].get("writeback_mask") or row["outputs"]["visual_mask"]
    exported_writeback_mask = load_mask(writeback_mask_path)
    final_writeback_mask = exported_writeback_mask
    if row_tile_type(row) == "sea":
        final_writeback_mask = center_mask_padded_from_row(row, exported_writeback_mask.shape) & (
            resolve_source_invalid_local(row) | exported_writeback_mask
        )
    if invalid.shape != original_arr.shape[:2] or final_writeback_mask.shape != original_arr.shape[:2]:
        raise ValueError(
            f"mask shape mismatch for {prefix}: invalid={invalid.shape} writeback={final_writeback_mask.shape} rgb={original_arr.shape[:2]}"
        )
    final_invalid = invalid.copy()
    final_arr = original_arr.copy()
    final_arr[final_writeback_mask] = raw_arr[final_writeback_mask]

    final_invalid_path = sample_dir / f"{prefix}_final_invalid_for_writeback.png"
    final_writeback_mask_path = sample_dir / f"{prefix}_final_writeback_mask.png"
    final_writeback_composite_path = sample_dir / f"{prefix}_final_writeback_composite.png"
    final_writeback_overlay_path = sample_dir / f"{prefix}_final_writeback_overlay.png"
    save_mask(final_invalid_path, final_invalid)
    save_mask(final_writeback_mask_path, final_writeback_mask)
    Image.fromarray(final_arr, "RGB").save(final_writeback_composite_path)
    Image.fromarray(mask_overlay(original_arr, final_writeback_mask, (255, 210, 0)), "RGB").save(final_writeback_overlay_path)
    return {
        "status": "completed",
        "service_url": None,
        "prompt": None,
        "sam_mask_pixels": 0,
        "final_invalid_pixels": int(final_invalid.sum()),
        "final_writeback_mask_pixels": int(final_writeback_mask.sum()),
        "extra_final_writeback_mask_pixels": 0,
        "outputs": {
            "sam_request": None,
            "sam_response": None,
            "sam_mask": None,
            "sam_overlay_on_nb2": None,
            "sam_fallback_summary": None,
            "final_invalid_for_writeback": str(final_invalid_path.resolve()),
            "final_writeback_mask": str(final_writeback_mask_path.resolve()),
            "final_writeback_composite": str(final_writeback_composite_path.resolve()),
            "final_writeback_overlay": str(final_writeback_overlay_path.resolve()),
        },
    }


def run_nb2_candidate(
    row: dict[str, Any],
    *,
    wave: str,
    candidate_index: int,
    outdir: Path,
    source_prompt: Path,
    env: dict[str, str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    name = f"coastline_extra_{int(row['index']):02d}"
    tile_type = row_tile_type(row)
    prompt_path = row_prompt_path(row, source_prompt)
    sample_dir = outdir / name / wave / f"cand{candidate_index:02d}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    prefix = candidate_prefix(row, wave, candidate_index)
    output_image = sample_dir / f"{prefix}_00.png"
    stdout_path = sample_dir / f"{prefix}.stdout.json"
    stderr_path = sample_dir / f"{prefix}.stderr.txt"

    task = {
        "name": name,
        "index": int(row["index"]),
        "stem": row["stem"],
        "window_index": int(row["window_index"]),
        "tile_type": tile_type,
        "xyxy": [int(row["x0"]), int(row["y0"]), int(row["x1"]), int(row["y1"])],
        "repeat": candidate_index,
        "wave": wave,
        "candidate_index": candidate_index,
        "prompt_path": str(prompt_path),
        "input": row["outputs"]["input"],
        "rgb": row["outputs"]["rgb"],
        "visual_mask": row["outputs"]["visual_mask"],
        "writeback_mask": row["outputs"].get("writeback_mask"),
        "invalid_mask": row["outputs"].get("invalid_mask"),
        "river_mask": row["outputs"].get("river_mask"),
        "outside_mask": row["outputs"].get("outside_mask"),
        "sea_mask": row["outputs"].get("sea_mask"),
        "overlay": row["outputs"]["overlay"],
        "visual_mask_pixels": int(row["visual_mask_pixels"]),
        "extra_visual_mask_pixels": int(row["extra_visual_mask_pixels"]),
        "writeback_mask_pixels": int(row.get("writeback_mask_pixels", row["visual_mask_pixels"])),
        "extra_writeback_mask_pixels": int(row.get("extra_writeback_mask_pixels", 0)),
        "outdir": str(sample_dir.resolve()),
        "prefix": prefix,
    }

    status = "skipped"
    attempts: list[dict[str, Any]] = []
    input_images = [str(row["outputs"]["input"])]
    if args.force or not output_image.exists():
        status = "failed"
        for attempt in range(1, args.max_attempts + 1):
            start = time.time()
            if args.local_nb2_service_url:
                payload = {
                    "prompt": prompt_path.read_text(encoding="utf-8").strip(),
                    "images": input_images,
                    "output_dir": str(sample_dir.resolve()),
                    "output_prefix": prefix,
                    "aspect_ratio": "1:1",
                    "image_size": "1K",
                    "save_raw_response": True,
                    "max_retries": int(args.upstream_max_retries),
                }
                try:
                    resp = requests.post(
                        str(args.local_nb2_service_url).rstrip("/") + "/generate",
                        json=payload,
                        timeout=float(args.timeout),
                    )
                    stdout_path.write_text(resp.text, encoding="utf-8")
                    stderr_path.write_text("" if resp.ok else f"HTTP {resp.status_code}\n", encoding="utf-8")
                    returncode = 0 if resp.ok else 1
                except Exception as exc:  # noqa: BLE001
                    stdout_path.write_text("", encoding="utf-8")
                    stderr_path.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
                    returncode = 1
            else:
                cmd = [
                    sys.executable,
                    str(NB2_SCRIPT),
                    "--prompt-file",
                    str(prompt_path),
                    "--output-dir",
                    str(sample_dir),
                    "--output-prefix",
                    prefix,
                    "--aspect-ratio",
                    "1:1",
                    "--image-size",
                    "1K",
                    "--timeout",
                    str(args.backend_timeout),
                    "--max-retries",
                    str(args.upstream_max_retries),
                    "--max-parallel-backends",
                    str(args.backend_max_parallel_backends),
                    "--hedge-delay-sec",
                    str(args.backend_hedge_delay_sec),
                    "--attempt-timeout-slop-sec",
                    str(args.backend_attempt_timeout_slop_sec),
                    "--max-cooldown-sec",
                    str(args.backend_max_cooldown_sec),
                    "--fatal-cooldown-sec",
                    str(args.backend_fatal_cooldown_sec),
                    "--raw-response",
                ]
                for image_path in input_images:
                    cmd.extend(["--image", image_path])
                if args.backend_pool_file is not None:
                    cmd.extend(["--backend-pool-file", str(args.backend_pool_file.resolve())])
                if args.no_proxy:
                    cmd.append("--no-proxy")
                elif args.proxy:
                    cmd.extend(["--proxy", args.proxy])
                proc = subprocess.run(
                    cmd,
                    cwd=str(ROOT),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
                stdout_path.write_text(proc.stdout, encoding="utf-8")
                stderr_path.write_text(proc.stderr, encoding="utf-8")
                returncode = proc.returncode
            attempt_record = {
                "attempt": attempt,
                "elapsed_sec": round(time.time() - start, 2),
                "returncode": returncode,
                "status": "completed" if returncode == 0 and output_image.exists() else "failed",
            }
            attempts.append(attempt_record)
            if attempt_record["status"] == "completed":
                status = "completed"
                break
            if attempt < args.max_attempts:
                time.sleep(args.sleep_between_attempts_sec)
    elif output_image.exists():
        status = "completed"

    result = {
        **task,
        "status": status,
        "returncode": 0 if status == "completed" else 1,
        "attempts": attempts,
        "output_image": str(output_image.resolve()),
        "stdout": str(stdout_path.resolve()),
        "stderr": str(stderr_path.resolve()),
        "raw_response": str((sample_dir / f"{prefix}_response.json").resolve()),
    }
    generation_meta = load_json_file(stdout_path)
    if generation_meta is not None:
        result["generation_meta"] = generation_meta
        if "upstream_attempt_count" in generation_meta:
            result["upstream_attempt_count"] = generation_meta.get("upstream_attempt_count")
        if "upstream_failure_count" in generation_meta:
            result["upstream_failure_count"] = generation_meta.get("upstream_failure_count")
        if "upstream_retry_count" in generation_meta:
            result["upstream_retry_count"] = generation_meta.get("upstream_retry_count")
        if generation_meta.get("status") == "failed":
            result["failure_kind"] = "upstream"
            if "error" in generation_meta:
                result["generation_error"] = generation_meta.get("error")
    if status == "completed":
        result.update(runner.make_review(row, result))
    return result


def review_candidates(
    candidates: list[dict[str, Any]],
    args: argparse.Namespace,
    cfg: Any,
    client: OpenAI | None,
) -> list[dict[str, Any]]:
    completed = [c for c in candidates if c.get("status") == "completed"]
    r_args_template = reviewer_args(args)

    def review_one(pair: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        order, record = pair
        r_args = argparse.Namespace(**vars(r_args_template))
        sample = reviewer.normalize_sample(record, order)
        review = reviewer.review_sample(sample, r_args, cfg, client)
        return {**record, "screening_review": review}

    with ThreadPoolExecutor(max_workers=max(1, min(args.review_workers, len(completed) or 1))) as executor:
        reviewed = list(executor.map(review_one, list(enumerate(completed))))

    by_key = {(r["wave"], r["candidate_index"]): r for r in reviewed}
    merged: list[dict[str, Any]] = []
    for candidate in candidates:
        merged.append(by_key.get((candidate["wave"], candidate["candidate_index"]), candidate))
    return merged


def review_success(candidate: dict[str, Any]) -> bool:
    review = candidate.get("screening_review") or {}
    return bool(review.get("keep"))


def choose_success(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    successes = [c for c in candidates if review_success(c)]
    if not successes:
        return None
    return max(
        successes,
        key=lambda c: (
            float((c.get("screening_review") or {}).get("score") or 0),
            float((c.get("screening_review") or {}).get("confidence") or 0.0),
        ),
    )


def run_wave(
    row: dict[str, Any],
    *,
    wave: str,
    count: int,
    outdir: Path,
    source_prompt: Path,
    env: dict[str, str],
    args: argparse.Namespace,
    cfg: Any,
    client: OpenAI,
) -> list[dict[str, Any]]:
    indices = list(range(count))

    def generate(index: int) -> dict[str, Any]:
        return run_nb2_candidate(
            row,
            wave=wave,
            candidate_index=index,
            outdir=outdir,
            source_prompt=source_prompt,
            env=env,
            args=args,
        )

    with ThreadPoolExecutor(max_workers=max(1, min(args.generation_workers, count))) as executor:
        generated = list(executor.map(generate, indices))
    return review_candidates(generated, args, cfg, client)


def main() -> int:
    args = parse_args()
    if args.clean and args.outdir.exists():
        shutil.rmtree(args.outdir)
    args.outdir.mkdir(parents=True, exist_ok=True)

    source = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = selected_rows(source, args)
    if not rows:
        raise SystemExit("No selected rows to process")
    source_prompt_value = source.get("prompt")
    source_prompt = Path(source_prompt_value).resolve() if source_prompt_value else None
    env = os.environ.copy()
    env.update(runner.parse_env_file(args.env_file))

    cfg = reviewer.load_codex_openai_config(args.codex_config, args.codex_auth)
    r_args = reviewer_args(args)
    client = reviewer.create_openai_client(cfg, r_args)
    sam_client = SamTextPromptClient(args.sam_service_url, timeout=args.sam_timeout)

    manifest: dict[str, Any] = {
        "method": "closed-loop NB2 generation: serial candidates with tile-type-aware prompt/reviewer/finalize dispatch, stop on first fully accepted candidate",
        "source_manifest": str(args.manifest.resolve()),
        "prompt_catalog": source.get("prompt_catalog"),
        "default_prompt": str(source_prompt) if source_prompt is not None else None,
        "env_file_used": str(args.env_file.resolve()),
        "proxy": args.proxy,
        "sam_service_url": args.sam_service_url,
        "first_candidates": args.first_candidates,
        "rescue_candidates": args.rescue_candidates,
        "max_candidates_per_window": args.max_candidates_per_window,
        "reviewer": {
            "region_threshold_gate": {
                "enabled": args.enable_region_threshold_gate,
                "mode": args.region_gate_mode,
                "metric": args.region_threshold_metric,
                "threshold": args.region_threshold_value,
                "sea_p95_maxchan_threshold": args.sea_p95_maxchan_threshold,
                "sea_changed_gt10_ratio_threshold": args.sea_changed_gt10_ratio_threshold,
                "land_changed_gt25_ratio_threshold": args.land_changed_gt25_ratio_threshold,
                "legacy_outside_change_ratio_hard_fail": args.outside_change_ratio_hard_fail,
                "legacy_water_change_ratio_hard_fail": args.water_change_ratio_hard_fail,
            },
            "land_tamper_gate": {
                "enabled": args.enable_land_tamper_gate,
                "applies_to": "all_tile_types",
                "land_largest_component_gt25_ratio_threshold": args.land_largest_component_gt25_ratio_threshold,
            },
            "hard_edge_vlm_gate": {
                "enabled": args.enable_hard_edge_vlm_gate,
                "votes": args.hard_edge_votes,
                "reference_sheet": str(args.hard_edge_reference_sheet),
            },
            "context_stability_gate": {
                "enabled": args.enable_context_stability_gate,
                "applies_to": "all_tile_types",
                "shift_region": "outside_writeback_land_context_when_sea_mask_available_else_outside_writeback_valid_non_invalid_non_river_context",
                "outside_changed_gt25_threshold": args.context_outside_gt25_threshold,
                "outside_window32_max_mean_threshold": args.context_window32_max_mean_threshold,
                "block_median_shift_px_threshold": args.context_block_median_shift_threshold,
                "block_p90_shift_px_threshold": args.context_block_p90_shift_threshold,
                "block_soft_shift_px_threshold": args.context_block_soft_shift_threshold,
                "block_soft_p90_shift_px_threshold": args.context_block_soft_p90_threshold,
                "block_soft_coherence_threshold": args.context_block_soft_coherence_threshold,
            },
            "ordinary_vlm_votes": args.votes,
            "gate_only": True,
            "verification_required": False,
            "region_gate_hard_fail": True,
            "hard_edge_gate_hard_fail": True,
        },
        "tiles": [],
    }
    partial_path = args.outdir / "closed_loop_results_partial.json"
    if partial_path.exists() and not args.no_resume:
        previous = json.loads(partial_path.read_text(encoding="utf-8"))
        manifest["tiles"] = list(previous.get("tiles") or [])
        print(f"resume: loaded {len(manifest['tiles'])} existing tile records from {partial_path}", flush=True)
    existing_by_index = {int(tile["index"]): tile for tile in manifest["tiles"]}
    finished_indices = {
        int(tile["index"])
        for tile in manifest["tiles"]
        if tile.get("status") in {"completed", "failed_after_attempts", "failed_after_rescue"}
    }

    for order, row in enumerate(rows, 1):
        if int(row["index"]) in finished_indices:
            print(f"[{order}/{len(rows)}] coastline_extra_{int(row['index']):02d}: already finished, skip", flush=True)
            continue
        tile_record: dict[str, Any] = existing_by_index.get(int(row["index"])) or {
            "index": int(row["index"]),
            "name": f"coastline_extra_{int(row['index']):02d}",
            "stem": row["stem"],
            "xyxy": [int(row["x0"]), int(row["y0"]), int(row["x1"]), int(row["y1"])],
            "waves": [],
            "status": "in_progress",
            "selected_candidate": None,
        }
        attempted_count = sum(len(wave.get("candidates", [])) for wave in tile_record.get("waves", []))
        success = None
        max_candidates = max(1, int(args.max_candidates_per_window))
        for candidate_index in range(attempted_count, max_candidates):
            print(
                f"[{order}/{len(rows)}] {tile_record['name']}: attempt {candidate_index + 1}/{max_candidates}",
                flush=True,
            )
            generated = run_nb2_candidate(
                row,
                wave="attempt",
                candidate_index=candidate_index,
                outdir=args.outdir,
                source_prompt=source_prompt,
                env=env,
                args=args,
            )
            if (
                candidate_index < max_candidates - 1
                and int(generated.get("upstream_failure_count") or 0) > 0
                and float(getattr(args, "upstream_failure_cooldown_sec", 0.0)) > 0
            ):
                time.sleep(float(args.upstream_failure_cooldown_sec))
            reviewed = review_candidates([generated], args, cfg, client)
            tile_record["waves"].append({"wave": "attempt", "candidates": reviewed})
            persist_partial(manifest, partial_path, tile_record)
            success = choose_success(reviewed)
            if success is None:
                continue
            try:
                tile_type = row_tile_type(row)
                if tile_type in {"river", "estuary"}:
                    finalize = finalize_candidate_with_sam(row, success, sam_client=sam_client)
                else:
                    finalize = finalize_candidate_without_sam(row, success)
            except Exception as exc:
                success["post_review_writeback"] = {"status": "failed", "error": str(exc)}
                success = None
                persist_partial(manifest, partial_path, tile_record)
                continue
            success["post_review_writeback"] = finalize
            outputs = finalize["outputs"]
            success["writeback_mask"] = outputs["final_writeback_mask"]
            success["writeback_composite"] = outputs["final_writeback_composite"]
            success["visualmask_composite"] = outputs["final_writeback_composite"]
            success["final_writeback_mask"] = outputs["final_writeback_mask"]
            success["final_invalid_for_writeback"] = outputs["final_invalid_for_writeback"]
            success["final_writeback_composite"] = outputs["final_writeback_composite"]
            success["sam_mask"] = outputs["sam_mask"]
            persist_partial(manifest, partial_path, tile_record)
            break
        if success is not None:
            tile_record["status"] = "completed"
            tile_record["selected_candidate"] = {
                "wave": success["wave"],
                "candidate_index": success["candidate_index"],
                "visualmask_composite": success.get("visualmask_composite"),
                "writeback_composite": success.get("writeback_composite"),
                "writeback_mask": success.get("writeback_mask"),
                "raw_output": success.get("output_image"),
                "review": success.get("review"),
                "final_writeback_composite": success.get("final_writeback_composite"),
                "final_writeback_mask": success.get("final_writeback_mask"),
                "final_invalid_for_writeback": success.get("final_invalid_for_writeback"),
                "sam_mask": success.get("sam_mask"),
                "screening_review": success.get("screening_review"),
                "post_review_writeback": success.get("post_review_writeback"),
            }
        else:
            tile_record["status"] = "failed_after_attempts"
        persist_partial(manifest, partial_path, tile_record)
        existing_by_index[int(tile_record["index"])] = tile_record
        print(f"[{order}/{len(rows)}] {tile_record['name']}: {tile_record['status']}", flush=True)

    manifest["completed_count"] = sum(1 for tile in manifest["tiles"] if tile["status"] == "completed")
    manifest["failed_count"] = sum(1 for tile in manifest["tiles"] if tile["status"] != "completed")
    all_candidates = [
        candidate
        for tile in manifest["tiles"]
        for wave in tile.get("waves", [])
        for candidate in wave.get("candidates", [])
    ]
    manifest["candidate_generation_failed_count"] = sum(1 for candidate in all_candidates if candidate.get("status") == "failed")
    manifest["candidate_upstream_failure_attempt_count"] = sum(int(candidate.get("upstream_failure_count") or 0) for candidate in all_candidates)
    manifest["candidate_review_reject_count"] = sum(
        1
        for candidate in all_candidates
        if candidate.get("status") == "completed"
        and not bool((candidate.get("screening_review") or {}).get("keep"))
    )
    manifest["candidate_post_review_writeback_fail_count"] = sum(
        1
        for candidate in all_candidates
        if candidate.get("status") == "completed"
        and bool((candidate.get("screening_review") or {}).get("keep"))
        and ((candidate.get("post_review_writeback") or {}).get("status") == "failed")
    )
    (args.outdir / "closed_loop_results.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "outdir": str(args.outdir.resolve()),
                "closed_loop_results": str((args.outdir / "closed_loop_results.json").resolve()),
                "completed_count": manifest["completed_count"],
                "failed_count": manifest["failed_count"],
                "candidate_generation_failed_count": manifest["candidate_generation_failed_count"],
                "candidate_upstream_failure_attempt_count": manifest["candidate_upstream_failure_attempt_count"],
                "candidate_review_reject_count": manifest["candidate_review_reject_count"],
                "candidate_post_review_writeback_fail_count": manifest["candidate_post_review_writeback_fail_count"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if manifest["failed_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
