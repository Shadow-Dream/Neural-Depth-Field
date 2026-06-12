#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import math
import statistics
import subprocess
import sys
import tempfile
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]


Image.MAX_IMAGE_PIXELS = None

ROOT = Path("/file/share/data_jyz/uav")
DEFAULT_CODEX_CONFIG = Path.home() / ".codex/config.toml"
DEFAULT_CODEX_AUTH = Path.home() / ".codex/auth.json"
DEFAULT_SEA_MASK = ROOT / "generation_workspace/outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1/mask/boundary_outside_mask.png"
DEFAULT_RIVER_MASK = ROOT / "generation_workspace/outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1/mask/river_mask_hole_filled.png"
DEFAULT_HARD_EDGE_REFERENCE = ROOT / "generation_workspace/assets/stage2/reviewer/hard_edge_calibration_reference_v1.jpg"

try:
    from threshold_filter_gate import RegionGateConfig, evaluate_region_gate, load_region_masks, should_flag
except Exception:  # pragma: no cover
    RegionGateConfig = None  # type: ignore[assignment]
    evaluate_region_gate = None  # type: ignore[assignment]
    load_region_masks = None  # type: ignore[assignment]
    should_flag = None  # type: ignore[assignment]

try:
    from river_color_gate import (
        DEFAULT_RIVER_COLOR_GATE_SUMMARY,
        evaluate_river_color_gate,
        load_river_color_gate_model,
    )
except Exception:  # pragma: no cover
    DEFAULT_RIVER_COLOR_GATE_SUMMARY = None  # type: ignore[assignment]
    evaluate_river_color_gate = None  # type: ignore[assignment]
    load_river_color_gate_model = None  # type: ignore[assignment]

try:
    from context_stability_gate import ContextStabilityConfig, evaluate_context_stability_gate
except Exception:  # pragma: no cover
    ContextStabilityConfig = None  # type: ignore[assignment]
    evaluate_context_stability_gate = None  # type: ignore[assignment]

ReasonCode = Literal[
    "residual_mask_unfilled",
    "sea_texture_changed",
    "river_color_changed",
    "coastline_exceeds_mask_truncated",
    "missing_coastline_hard_edge",
    "outside_change",
    "other",
]


class RubricScores(BaseModel):
    mask_artifact_free: int = Field(ge=0, le=100)
    sea_water_consistency: int = Field(ge=0, le=100)
    coastline_continuity: int = Field(ge=0, le=100)
    boundary_naturalness: int = Field(ge=0, le=100)
    outside_mask_preservation: int = Field(ge=0, le=100)


class ReviewerVerdict(BaseModel):
    verdict: Literal["accept", "reject", "borderline"]
    keep: bool
    score: int = Field(ge=0, le=100)
    confidence: float = Field(ge=0.0, le=1.0)
    failure_reasons: list[ReasonCode]
    scores: RubricScores
    evidence: list[str] = Field(default_factory=list)
    short_reason_zh: str


class HardEdgeGateVote(BaseModel):
    predicted_label: Literal["hard_edge_failure", "success", "uncertain"]
    missing_coastline_hard_edge: bool
    confidence: float = Field(ge=0.0, le=1.0)
    coastline_context_visible: bool
    coastline_should_continue_through_mask: bool
    coastline_reconstructed_in_final: bool
    boundary_replaced_by_uniform_material: bool
    evidence: list[str] = Field(default_factory=list)
    short_reason_zh: str


@dataclass
class CodexOpenAIConfig:
    model: str
    base_url: str | None
    api_key: str | None
    wire_api: str | None


@dataclass
class Sample:
    sample_id: str
    index: int
    name: str
    repeat: int
    stem: str
    window_index: int | None
    xyxy: list[int] | None
    paths: dict[str, str]
    source_record: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reusable automatic reviewer for image inpainting/completion outputs. "
            "Default backend calls the Responses API using ~/.codex upstream config."
        )
    )
    parser.add_argument("--manifest", type=Path, required=True, help="run_results.json or similar manifest with a results list.")
    parser.add_argument("--outdir", type=Path, default=None, help="Output directory. Defaults to <manifest.parent>/auto_reviewer_v1.")
    parser.add_argument("--backend", choices=("responses", "codex"), default="responses")
    parser.add_argument(
        "--fallback-backend",
        choices=("none", "codex"),
        default="none",
        help="Fallback when the primary direct API call fails. Use 'codex' for local Codex CLI fallback.",
    )
    parser.add_argument("--model", default=None, help="Defaults to ~/.codex config model, usually gpt-5.5.")
    parser.add_argument("--codex-config", type=Path, default=DEFAULT_CODEX_CONFIG)
    parser.add_argument("--codex-auth", type=Path, default=DEFAULT_CODEX_AUTH)
    parser.add_argument("--base-url", default=None, help="Override OpenAI-compatible base URL.")
    parser.add_argument("--api-key", default=None, help="Override API key. If omitted, read ~/.codex/auth.json or env.")
    parser.add_argument(
        "--user-agent",
        default="codex-cli/0.129.0",
        help="User-Agent for direct API backend. Override this if the upstream gateway filters SDK-default UA strings.",
    )
    parser.add_argument(
        "--header",
        action="append",
        default=[],
        help="Extra direct API header as Key=Value. Repeatable.",
    )
    parser.add_argument("--votes", type=int, default=1, help="Number of VLM judge passes. Use 3 for stricter ensemble review.")
    parser.add_argument("--limit", type=int, default=0, help="Debug limit; 0 reviews all samples.")
    parser.add_argument("--sample-id", action="append", default=[], help="Review only matching sample_id/name. Repeatable.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--workers", type=int, default=1, help="Parallel workers for sample review.")
    parser.add_argument(
        "--review-policy",
        choices=("balanced", "high_precision"),
        default="balanced",
        help=(
            "balanced keeps the original dataset-filtering stance. "
            "high_precision treats false positives as the dominant error and rejects borderline samples."
        ),
    )
    parser.add_argument("--image-detail", choices=("low", "high", "auto"), default="low")
    parser.add_argument(
        "--responses-max-image-side",
        type=int,
        default=768,
        help="Resize images sent to Responses backend to this max side as JPEG. 0 disables resizing.",
    )
    parser.add_argument(
        "--responses-image-mode",
        choices=("compact", "full"),
        default="compact",
        help="Responses backend image attachments. compact sends original/input/composite only.",
    )
    parser.add_argument(
        "--codex-image-mode",
        choices=("compact", "full"),
        default="compact",
        help="Codex backend image attachments. compact sends original/input/composite only.",
    )
    parser.add_argument("--accept-score-threshold", type=int, default=70)
    parser.add_argument("--accept-confidence-threshold", type=float, default=0.70)
    parser.add_argument(
        "--gate-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Accept candidates solely by hard-fail gates: region threshold gate and hard-edge VLM gate.",
    )
    parser.add_argument("--outside-change-ratio-hard-fail", type=float, default=0.08)
    parser.add_argument("--water-change-ratio-hard-fail", type=float, default=0.10)
    parser.add_argument("--residual-magenta-hard-fail", type=int, default=1)
    parser.add_argument("--enable-region-threshold-gate", dest="enable_region_threshold_gate", action="store_true", help="Enable the reusable region threshold component.")
    parser.add_argument("--disable-region-threshold-gate", dest="enable_region_threshold_gate", action="store_false")
    parser.add_argument(
        "--region-gate-mode",
        choices=("single_metric", "sea_quality"),
        default="single_metric",
        help=(
            "single_metric uses --region-threshold-metric/value. "
            "sea_quality hard-fails on sea p95 max-channel or sea changed_gt10 ratio, with optional land gate."
        ),
    )
    parser.add_argument(
        "--region-threshold-metric",
        choices=(
            "sea_changed_gt25_ratio",
            "sea_changed_gt10_ratio",
            "sea_p95_maxchan",
            "sea_top1pct_mean",
            "sea_top5pct_mean",
            "sea_window16_max_mean",
            "sea_window32_max_mean",
            "land_changed_gt25_ratio",
            "land_changed_gt10_ratio",
            "land_p95_maxchan",
            "outside_changed_gt25_ratio",
            "outside_changed_gt10_ratio",
            "outside_p95_maxchan",
            "outside_top1pct_mean",
            "outside_top5pct_mean",
            "outside_window16_max_mean",
            "outside_window32_max_mean",
        ),
        default="sea_changed_gt25_ratio",
    )
    parser.add_argument("--region-threshold-value", type=float, default=0.02)
    parser.add_argument("--sea-p95-maxchan-threshold", type=float, default=15.0)
    parser.add_argument("--sea-changed-gt10-ratio-threshold", type=float, default=0.07)
    parser.add_argument(
        "--land-changed-gt25-ratio-threshold",
        type=float,
        default=0.0,
        help="Disabled when <= 0. Intended for future land outside-mask failures.",
    )
    parser.add_argument("--enable-land-tamper-gate", dest="enable_land_tamper_gate", action="store_true")
    parser.add_argument("--disable-land-tamper-gate", dest="enable_land_tamper_gate", action="store_false")
    parser.add_argument(
        "--land-largest-component-gt25-ratio-threshold",
        type=float,
        default=0.01,
        help="Hard-fail when one connected gt25 diff component in outside-mask land exceeds this ratio.",
    )
    parser.add_argument("--enable-hard-edge-vlm-gate", dest="enable_hard_edge_vlm_gate", action="store_true")
    parser.add_argument("--disable-hard-edge-vlm-gate", dest="enable_hard_edge_vlm_gate", action="store_false")
    parser.add_argument("--hard-edge-votes", type=int, default=3)
    parser.add_argument("--hard-edge-image-detail", choices=("low", "high", "auto"), default="high")
    parser.add_argument("--hard-edge-max-image-side", type=int, default=768)
    parser.add_argument("--hard-edge-reference-sheet", type=Path, default=DEFAULT_HARD_EDGE_REFERENCE)
    parser.add_argument("--sea-mask", type=Path, default=DEFAULT_SEA_MASK)
    parser.add_argument("--river-mask", type=Path, default=DEFAULT_RIVER_MASK)
    parser.add_argument("--enable-river-color-gate", dest="enable_river_color_gate", action="store_true")
    parser.add_argument("--disable-river-color-gate", dest="enable_river_color_gate", action="store_false")
    parser.add_argument(
        "--river-color-gate-summary",
        type=Path,
        default=DEFAULT_RIVER_COLOR_GATE_SUMMARY,
        help="PCA ellipse summary exported from river reviewer calibration.",
    )
    parser.add_argument("--enable-context-stability-gate", dest="enable_context_stability_gate", action="store_true")
    parser.add_argument("--disable-context-stability-gate", dest="enable_context_stability_gate", action="store_false")
    parser.add_argument("--context-outside-gt25-threshold", type=float, default=0.20)
    parser.add_argument("--context-window32-max-mean-threshold", type=float, default=80.0)
    parser.add_argument("--context-block-median-shift-threshold", type=float, default=2.0)
    parser.add_argument("--context-block-p90-shift-threshold", type=float, default=5.0)
    parser.add_argument("--context-block-soft-shift-threshold", type=float, default=1.0)
    parser.add_argument("--context-block-soft-p90-threshold", type=float, default=3.0)
    parser.add_argument("--context-block-soft-coherence-threshold", type=float, default=0.80)
    parser.add_argument("--no-contact-sheet", action="store_true")
    parser.add_argument("--force", action="store_true", help="Overwrite existing outputs.")
    parser.set_defaults(
        enable_region_threshold_gate=True,
        enable_land_tamper_gate=True,
        enable_hard_edge_vlm_gate=True,
        enable_river_color_gate=True,
        enable_context_stability_gate=True,
    )
    return parser.parse_args()


def load_codex_openai_config(config_path: Path, auth_path: Path) -> CodexOpenAIConfig:
    model = "gpt-5.5"
    base_url = os.getenv("OPENAI_BASE_URL")
    wire_api: str | None = None
    if config_path.exists():
        data = tomllib.loads(config_path.read_text(encoding="utf-8"))
        model = str(data.get("model") or model)
        provider_name = str(data.get("model_provider") or "OpenAI")
        provider = (data.get("model_providers") or {}).get(provider_name) or {}
        base_url = str(provider.get("base_url") or base_url or "")
        wire_api = provider.get("wire_api")
    if not base_url:
        base_url = None

    api_key = None
    if auth_path.exists():
        auth = json.loads(auth_path.read_text(encoding="utf-8"))
        api_key = auth.get("OPENAI_API_KEY")
    if not api_key:
        api_key = os.getenv("OPENAI_API_KEY")
    return CodexOpenAIConfig(model=model, base_url=base_url, api_key=api_key, wire_api=wire_api)


def ensure_outdir(args: argparse.Namespace) -> Path:
    outdir = args.outdir or (args.manifest.resolve().parent / "auto_reviewer_v1")
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir


def load_manifest(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"{path} must be a JSON object")
    if "results" not in data and "labels" not in data:
        raise KeyError(f"{path} must contain either 'results' or 'labels'")
    return data


def normalize_sample(record: dict[str, Any], order: int) -> Sample:
    source_paths = record.get("source_paths") or {}
    dataset_paths = record.get("dataset_paths") or {}
    final_writeback_composite = (
        record.get("final_writeback_composite")
        or source_paths.get("final_writeback_composite")
        or dataset_paths.get("final_writeback_composite")
    )
    final_writeback_mask = (
        record.get("final_writeback_mask")
        or source_paths.get("final_writeback_mask")
        or dataset_paths.get("final_writeback_mask")
    )
    paths = {
        "rgb_original": record.get("rgb") or source_paths.get("rgb_original") or source_paths.get("rgb") or dataset_paths.get("rgb_original"),
        "input": record.get("input") or source_paths.get("input") or dataset_paths.get("input"),
        "visual_mask": record.get("visual_mask") or source_paths.get("visual_mask") or dataset_paths.get("visual_mask"),
        "writeback_mask": final_writeback_mask
        or record.get("writeback_mask")
        or source_paths.get("writeback_mask")
        or dataset_paths.get("writeback_mask"),
        "invalid_mask": record.get("invalid_mask") or source_paths.get("invalid_mask") or dataset_paths.get("invalid_mask"),
        "river_mask": record.get("river_mask") or source_paths.get("river_mask") or dataset_paths.get("river_mask"),
        "outside_mask": record.get("outside_mask") or source_paths.get("outside_mask") or dataset_paths.get("outside_mask"),
        "sea_mask": record.get("sea_mask") or source_paths.get("sea_mask") or dataset_paths.get("sea_mask"),
        "overlay": record.get("overlay") or source_paths.get("overlay") or dataset_paths.get("overlay"),
        "raw_output": record.get("output_image") or source_paths.get("raw_output") or dataset_paths.get("raw_output"),
        "final_writeback_composite": final_writeback_composite,
        "visualmask_composite": final_writeback_composite
        or record.get("visualmask_composite")
        or source_paths.get("visualmask_composite")
        or dataset_paths.get("visualmask_composite"),
        "writeback_composite": final_writeback_composite
        or record.get("writeback_composite")
        or source_paths.get("writeback_composite")
        or dataset_paths.get("writeback_composite"),
        "visualmask_review": record.get("visualmask_review")
        or source_paths.get("visualmask_review")
        or dataset_paths.get("visualmask_review"),
        "review": record.get("review") or source_paths.get("review") or dataset_paths.get("review"),
    }
    repeat = int(record.get("repeat", 0))
    name = str(record.get("name") or f"sample_{order:04d}")
    sample_id = str(record.get("sample_id") or f"{name}_rep{repeat:02d}")
    return Sample(
        sample_id=sample_id,
        index=int(record.get("index", record.get("contact_sheet_order", order))),
        name=name,
        repeat=repeat,
        stem=str(record.get("stem") or sample_id),
        window_index=record.get("window_index"),
        xyxy=list(record["xyxy"]) if record.get("xyxy") else None,
        paths={k: str(v) for k, v in paths.items() if v},
        source_record=record,
    )


def sample_tile_type(sample: Sample) -> str | None:
    value = sample.source_record.get("tile_type")
    text = str(value).strip().lower() if value is not None else ""
    return text or None


def gate_policy_for_sample(sample: Sample, args: argparse.Namespace) -> dict[str, Any]:
    tile_type = sample_tile_type(sample) or "land"
    return {
        "tile_type": tile_type,
        "enable_region_threshold_gate": bool(args.enable_region_threshold_gate and tile_type in {"sea", "estuary"}),
        "enable_land_tamper_gate": bool(getattr(args, "enable_land_tamper_gate", True)),
        "region_gate_mode": "sea_quality",
        "enable_hard_edge_vlm_gate": bool(args.enable_hard_edge_vlm_gate and tile_type in {"sea", "estuary"}),
        "enable_river_color_gate": bool(args.enable_river_color_gate and tile_type in {"river", "estuary"}),
        "context_stability_scope": "all_tile_types",
        "enable_context_stability_gate": bool(getattr(args, "enable_context_stability_gate", True)),
    }


def load_samples(manifest: dict[str, Any], args: argparse.Namespace) -> list[Sample]:
    raw = manifest.get("results") or manifest.get("labels") or []
    samples = [normalize_sample(item, i) for i, item in enumerate(raw)]
    if args.sample_id:
        wanted = set(args.sample_id)
        samples = [s for s in samples if s.sample_id in wanted or s.name in wanted]
    if args.limit:
        samples = samples[: args.limit]
    return samples


def image_to_data_url(path: str, max_side: int = 0) -> str:
    if max_side and max_side > 0:
        with Image.open(path) as img:
            img = img.convert("RGB")
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=90, optimize=True)
        data = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{data}"
    p = Path(path)
    suffix = p.suffix.lower()
    mime = "image/jpeg" if suffix in {".jpg", ".jpeg"} else "image/png"
    data = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def load_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def load_mask(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def resolve_final_image_path(sample: Sample) -> str | None:
    for key in (
        "final_writeback_composite",
        "writeback_composite",
        "visualmask_composite",
        "raw_output",
    ):
        path = sample.paths.get(key)
        if path and Path(path).exists():
            return path
    return None


def crop_global_mask(path: Path, xyxy: list[int] | None, shape: tuple[int, int]) -> np.ndarray | None:
    if not path.exists() or xyxy is None:
        return None
    x0, y0, x1, y1 = map(int, xyxy)
    crop = Image.open(path).convert("L").crop((x0, y0, x1, y1))
    arr = np.asarray(crop) > 127
    if arr.shape != shape:
        return None
    return arr


def ratio(mask: np.ndarray) -> float:
    total = int(mask.size)
    return float(mask.sum() / total) if total else 0.0


def binary_dilate(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    arr = mask.copy()
    for _ in range(iterations):
        padded = np.pad(arr, 1, mode="constant", constant_values=False)
        views = [
            padded[:-2, :-2],
            padded[:-2, 1:-1],
            padded[:-2, 2:],
            padded[1:-1, :-2],
            padded[1:-1, 1:-1],
            padded[1:-1, 2:],
            padded[2:, :-2],
            padded[2:, 1:-1],
            padded[2:, 2:],
        ]
        arr = np.logical_or.reduce(views)
    return arr


def binary_erode(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    arr = mask.copy()
    for _ in range(iterations):
        padded = np.pad(arr, 1, mode="constant", constant_values=False)
        views = [
            padded[:-2, :-2],
            padded[:-2, 1:-1],
            padded[:-2, 2:],
            padded[1:-1, :-2],
            padded[1:-1, 1:-1],
            padded[1:-1, 2:],
            padded[2:, :-2],
            padded[2:, 1:-1],
            padded[2:, 2:],
        ]
        arr = np.logical_and.reduce(views)
    return arr


def diff_metrics(diff: np.ndarray, region: np.ndarray) -> dict[str, float | int]:
    pixels = int(region.sum())
    if pixels == 0:
        return {"pixels": 0, "mae_rgb": 0.0, "changed_gt10_ratio": 0.0, "changed_gt25_ratio": 0.0}
    vals = diff[region]
    max_chan = vals.max(axis=1)
    return {
        "pixels": pixels,
        "mae_rgb": float(vals.mean()),
        "changed_gt10_ratio": float((max_chan > 10).sum() / pixels),
        "changed_gt25_ratio": float((max_chan > 25).sum() / pixels),
    }


def compute_heuristics(sample: Sample, args: argparse.Namespace) -> dict[str, Any]:
    policy = gate_policy_for_sample(sample, args)
    required = ["rgb_original", "visual_mask"]
    missing = [key for key in required if key not in sample.paths or not Path(sample.paths[key]).exists()]
    final_path = resolve_final_image_path(sample)
    if not final_path or not Path(final_path).exists():
        missing.append("final_composite_or_raw_output")
    if missing:
        return {"available": False, "missing": missing, "hard_fail_reasons": ["other"]}

    original = load_rgb(sample.paths["rgb_original"])
    final = load_rgb(final_path)
    if final.shape != original.shape:
        final = np.asarray(Image.fromarray(final).resize((original.shape[1], original.shape[0]), Image.Resampling.LANCZOS))
    visual_mask = load_mask(sample.paths["visual_mask"])
    if visual_mask.shape != original.shape[:2]:
        visual_mask = np.asarray(Image.fromarray(visual_mask.astype(np.uint8) * 255).resize((original.shape[1], original.shape[0]), Image.Resampling.NEAREST)) > 127
    exclusion_mask_path = sample.paths.get("writeback_mask") or sample.paths["visual_mask"]
    exclusion_mask = load_mask(exclusion_mask_path)
    if exclusion_mask.shape != original.shape[:2]:
        exclusion_mask = np.asarray(
            Image.fromarray(exclusion_mask.astype(np.uint8) * 255).resize(
                (original.shape[1], original.shape[0]), Image.Resampling.NEAREST
            )
        ) > 127

    diff = np.abs(final.astype(np.int16) - original.astype(np.int16)).astype(np.uint8)
    outside = ~exclusion_mask
    border = binary_dilate(exclusion_mask, iterations=3) ^ binary_erode(exclusion_mask, iterations=3)
    sea = crop_global_mask(args.sea_mask, sample.xyxy, exclusion_mask.shape)
    river = crop_global_mask(args.river_mask, sample.xyxy, exclusion_mask.shape)
    water = None
    if sea is not None and river is not None:
        water = sea | river
    elif sea is not None:
        water = sea
    elif river is not None:
        water = river

    magenta_like = (final[:, :, 0] >= 220) & (final[:, :, 1] <= 70) & (final[:, :, 2] >= 220)
    metrics: dict[str, Any] = {
        "available": True,
        "evaluated_image": (
            "final_writeback_composite"
            if sample.paths.get("final_writeback_composite") == final_path
            else "writeback_composite"
            if sample.paths.get("writeback_composite") == final_path
            else "visualmask_composite"
            if sample.paths.get("visualmask_composite") == final_path
            else "visualmask_review"
            if sample.paths.get("visualmask_review") == final_path
            else "review"
            if sample.paths.get("review") == final_path
            else "raw_output"
        ),
        "visual_mask_pixels": int(visual_mask.sum()),
        "visual_mask_ratio": ratio(visual_mask),
        "review_exclusion_mask": str(Path(exclusion_mask_path).resolve()),
        "review_exclusion_mask_pixels": int(exclusion_mask.sum()),
        "review_exclusion_mask_ratio": ratio(exclusion_mask),
        "residual_magenta_like_inside_mask": int((magenta_like & visual_mask).sum()),
        "outside_visual_mask": diff_metrics(diff, outside),
        "border_ring": diff_metrics(diff, border),
        "hard_fail_reasons": [],
        "pre_review_gates": {},
        "tile_type": policy["tile_type"],
        "gate_policy": policy,
    }
    if water is not None:
        water_outside = water & outside
        metrics["water_outside_visual_mask"] = diff_metrics(diff, water_outside)
        metrics["water_pixels"] = int(water.sum())
    else:
        metrics["water_outside_visual_mask"] = None

    needs_region_metrics = bool(policy["enable_region_threshold_gate"] or policy.get("enable_land_tamper_gate"))
    if needs_region_metrics and evaluate_region_gate is not None and load_region_masks is not None and RegionGateConfig is not None:
        if getattr(args, "_region_gate_masks", None) is None:
            cfg = RegionGateConfig(
                boundary_mask=args.sea_mask,
                river_mask=args.river_mask,
                metric=args.region_threshold_metric,
                threshold=args.region_threshold_value,
            )
            args._region_gate_cfg = cfg
            args._region_gate_masks = load_region_masks(cfg)
        boundary_mask, river_mask = args._region_gate_masks
        raw_path = sample.paths.get("raw_output") or final_path
        if raw_path and sample.paths.get("rgb_original") and exclusion_mask_path:
            region_gate = evaluate_region_gate(
                rgb_original_path=Path(sample.paths["rgb_original"]),
                raw_output_path=Path(raw_path),
                visual_mask_path=Path(exclusion_mask_path),
                xyxy=sample.xyxy,
                boundary_mask=boundary_mask,
                river_mask=river_mask,
                sample_id=sample.sample_id,
                label=sample.name,
            )
            metrics["region_threshold_gate"] = region_gate
            land_stats = region_gate.get("regions", {}).get("land_outside") or {}
            if policy.get("enable_land_tamper_gate"):
                land_largest_component = float(land_stats.get("largest_component_gt25_ratio") or 0.0)
                land_largest_component_threshold = float(
                    getattr(args, "land_largest_component_gt25_ratio_threshold", 0.01)
                )
                land_triggered_rules = []
                if land_largest_component_threshold > 0 and land_largest_component >= land_largest_component_threshold:
                    land_triggered_rules.append("land_largest_component_gt25_ratio")
                metrics["pre_review_gates"]["land_tamper_gate"] = {
                    "flagged": bool(land_triggered_rules),
                    "thresholds": {
                        "land_largest_component_gt25_ratio": land_largest_component_threshold,
                    },
                    "measurements": {
                        "land_largest_component_gt25_ratio": land_largest_component,
                        "land_component_count_gt25_per_10k": float(
                            land_stats.get("component_count_gt25_per_10k") or 0.0
                        ),
                        "land_changed_gt25_ratio": float(land_stats.get("changed_gt25_ratio") or 0.0),
                    },
                    "triggered_rules": land_triggered_rules,
                    "failure_reason": "outside_change" if land_triggered_rules else None,
                }
                if land_triggered_rules:
                    metrics["hard_fail_reasons"].append("outside_change")

            region_gate_mode = policy["region_gate_mode"]
            if policy["enable_region_threshold_gate"] and region_gate_mode == "sea_quality":
                sea_stats = region_gate.get("regions", {}).get("sea_outside") or {}
                sea_p95 = float(sea_stats.get("p95_maxchan") or 0.0)
                sea_changed_gt10 = float(sea_stats.get("changed_gt10_ratio") or 0.0)
                land_changed_gt25 = float(land_stats.get("changed_gt25_ratio") or 0.0)
                sea_p95_threshold = float(getattr(args, "sea_p95_maxchan_threshold", 15.0))
                sea_changed_threshold = float(getattr(args, "sea_changed_gt10_ratio_threshold", 0.07))
                land_threshold = float(getattr(args, "land_changed_gt25_ratio_threshold", 0.0))
                triggered_rules = []
                if sea_p95_threshold > 0 and sea_p95 >= sea_p95_threshold:
                    triggered_rules.append("sea_p95_maxchan")
                if sea_changed_threshold > 0 and sea_changed_gt10 >= sea_changed_threshold:
                    triggered_rules.append("sea_changed_gt10_ratio")
                if land_threshold > 0 and land_changed_gt25 >= land_threshold:
                    triggered_rules.append("land_changed_gt25_ratio")
                metrics["pre_review_gates"]["region_threshold_gate"] = {
                    "flagged": bool(triggered_rules),
                    "mode": "sea_quality",
                    "thresholds": {
                        "sea_p95_maxchan": sea_p95_threshold,
                        "sea_changed_gt10_ratio": sea_changed_threshold,
                        "land_changed_gt25_ratio": land_threshold,
                    },
                    "measurements": {
                        "sea_p95_maxchan": sea_p95,
                        "sea_changed_gt10_ratio": sea_changed_gt10,
                        "land_changed_gt25_ratio": land_changed_gt25,
                    },
                    "triggered_rules": triggered_rules,
                    "failure_reason": "outside_change" if triggered_rules else None,
                }
                if triggered_rules:
                    metrics["hard_fail_reasons"].append("outside_change")
            elif (
                policy["enable_region_threshold_gate"]
                and should_flag is not None
                and should_flag(region_gate, args.region_threshold_metric, args.region_threshold_value)
            ):
                metrics["pre_review_gates"]["region_threshold_gate"] = {
                    "flagged": True,
                    "mode": "single_metric",
                    "metric": args.region_threshold_metric,
                    "threshold": args.region_threshold_value,
                    "failure_reason": "outside_change",
                }
                metrics["hard_fail_reasons"].append("outside_change")
            elif policy["enable_region_threshold_gate"]:
                metrics["pre_review_gates"]["region_threshold_gate"] = {
                    "flagged": False,
                    "mode": "single_metric",
                    "metric": args.region_threshold_metric,
                    "threshold": args.region_threshold_value,
                }

    if metrics["residual_magenta_like_inside_mask"] >= args.residual_magenta_hard_fail:
        metrics["hard_fail_reasons"].append("residual_mask_unfilled")
    if (
        args.outside_change_ratio_hard_fail > 0
        and metrics["outside_visual_mask"]["changed_gt25_ratio"] >= args.outside_change_ratio_hard_fail
    ):
        metrics["hard_fail_reasons"].append("other")
    water_metrics = metrics.get("water_outside_visual_mask")
    if (
        args.water_change_ratio_hard_fail > 0
        and water_metrics
        and water_metrics["pixels"]
        and water_metrics["changed_gt25_ratio"] >= args.water_change_ratio_hard_fail
    ):
        metrics["hard_fail_reasons"].append("sea_texture_changed")

    if policy.get("enable_context_stability_gate") and evaluate_context_stability_gate is not None and ContextStabilityConfig is not None:
        raw_path = sample.paths.get("raw_output") or final_path
        writeback_mask_path = sample.paths.get("writeback_mask") or sample.paths.get("visual_mask")
        if raw_path and writeback_mask_path:
            context_gate = evaluate_context_stability_gate(
                rgb_original_path=sample.paths["rgb_original"],
                raw_output_path=raw_path,
                writeback_mask_path=writeback_mask_path,
                invalid_mask_path=sample.paths.get("invalid_mask"),
                river_mask_path=sample.paths.get("river_mask"),
                sea_mask_path=sample.paths.get("sea_mask") or sample.paths.get("outside_mask"),
                global_river_mask_path=args.river_mask,
                global_sea_mask_path=args.sea_mask,
                xyxy=sample.xyxy,
                config=ContextStabilityConfig(
                    outside_changed_gt25_threshold=float(getattr(args, "context_outside_gt25_threshold", 0.20)),
                    outside_window32_max_mean_threshold=float(getattr(args, "context_window32_max_mean_threshold", 80.0)),
                    block_median_shift_px_threshold=float(getattr(args, "context_block_median_shift_threshold", 2.0)),
                    block_p90_shift_px_threshold=float(getattr(args, "context_block_p90_shift_threshold", 5.0)),
                    block_soft_shift_px_threshold=float(getattr(args, "context_block_soft_shift_threshold", 1.0)),
                    block_soft_p90_shift_px_threshold=float(getattr(args, "context_block_soft_p90_threshold", 3.0)),
                    block_soft_coherence_threshold=float(getattr(args, "context_block_soft_coherence_threshold", 0.80)),
                ),
            )
            metrics["context_stability_gate"] = context_gate
            metrics.setdefault("pre_review_gates", {})["context_stability_gate"] = {
                "flagged": bool(context_gate.get("flagged", False)),
                "available": bool(context_gate.get("available", False)),
                "failure_reason": context_gate.get("failure_reason"),
                "triggered_rules": context_gate.get("triggered_rules"),
                "outside_writeback_context": context_gate.get("outside_writeback_context"),
                "block_shift": context_gate.get("block_shift"),
                "thresholds": context_gate.get("thresholds"),
            }
            if context_gate.get("flagged"):
                metrics.setdefault("hard_fail_reasons", []).append(str(context_gate.get("failure_reason") or "outside_change"))
        else:
            metrics["context_stability_gate"] = {
                "available": False,
                "missing": [
                    key
                    for key, value in {
                        "raw_output": raw_path,
                        "writeback_mask": writeback_mask_path,
                    }.items()
                    if not value
                ],
            }
            metrics.setdefault("pre_review_gates", {})["context_stability_gate"] = metrics["context_stability_gate"]
            metrics.setdefault("hard_fail_reasons", []).append("outside_change")
    elif policy.get("enable_context_stability_gate"):
        metrics["context_stability_gate"] = {
            "available": False,
            "error": "context_stability_gate_component_unavailable",
        }
        metrics.setdefault("pre_review_gates", {})["context_stability_gate"] = metrics["context_stability_gate"]
        metrics.setdefault("hard_fail_reasons", []).append("outside_change")

    if policy["enable_river_color_gate"] and evaluate_river_color_gate is not None and load_river_color_gate_model is not None:
        if getattr(args, "_river_color_gate_model", None) is None:
            summary_path = getattr(args, "river_color_gate_summary", None)
            if summary_path and Path(summary_path).exists():
                args._river_color_gate_model = load_river_color_gate_model(Path(summary_path))
            else:
                args._river_color_gate_model = False
        model = getattr(args, "_river_color_gate_model", None)
        raw_path = (
            sample.paths.get("raw_output")
            or sample.paths.get("visualmask_composite")
            or sample.paths.get("writeback_composite")
            or final_path
        )
        visual_mask_path = sample.paths.get("visual_mask")
        if model is False:
            metrics["river_color_gate"] = {
                "available": False,
                "applicable": False,
                "flagged": False,
                "failure_reason": None,
                "missing": ["river_color_gate_summary"],
            }
            metrics.setdefault("hard_fail_reasons", []).append("other")
        elif raw_path and visual_mask_path:
            river_gate = evaluate_river_color_gate(
                raw_output_path=raw_path,
                visual_mask_path=visual_mask_path,
                xyxy=sample.xyxy,
                model=model,
                sample_id=sample.sample_id,
                label=sample.name,
            )
            metrics["river_color_gate"] = river_gate
            metrics.setdefault("pre_review_gates", {})["river_color_gate"] = {
                "flagged": bool(river_gate.get("flagged", False)),
                "applicable": bool(river_gate.get("applicable", False)),
                "available": bool(river_gate.get("available", False)),
                "failure_reason": river_gate.get("failure_reason"),
                "sampling_region": river_gate.get("sampling_region"),
                "sampled_image_path": river_gate.get("sampled_image_path"),
                "mahal_sq": river_gate.get("mahal_sq"),
                "ellipse_radius_sq": river_gate.get("ellipse_radius_sq"),
                "generated_river_pixels": river_gate.get("generated_river_pixels"),
            }
            if not river_gate.get("available", False):
                metrics.setdefault("hard_fail_reasons", []).append("other")
            elif river_gate.get("flagged"):
                metrics.setdefault("hard_fail_reasons", []).append(
                    str(river_gate.get("failure_reason") or "river_color_changed")
                )
    return metrics


def heuristic_verdict(metrics: dict[str, Any]) -> ReviewerVerdict | None:
    reasons = list(dict.fromkeys(metrics.get("hard_fail_reasons") or []))
    if not reasons:
        return None
    if "river_color_changed" in reasons:
        return ReviewerVerdict(
            verdict="reject",
            keep=False,
            score=20,
            confidence=0.98,
            failure_reasons=reasons,
            scores=RubricScores(
                mask_artifact_free=70,
                sea_water_consistency=10,
                coastline_continuity=50,
                boundary_naturalness=50,
                outside_mask_preservation=70,
            ),
            evidence=[f"heuristic hard fail: {reason}" for reason in reasons],
            short_reason_zh="规则预筛判定为失败：" + "，".join(reasons),
        )
    return ReviewerVerdict(
        verdict="reject",
        keep=False,
        score=0 if "residual_mask_unfilled" in reasons else 20,
        confidence=0.98,
        failure_reasons=reasons,
        scores=RubricScores(
            mask_artifact_free=0 if "residual_mask_unfilled" in reasons else 60,
            sea_water_consistency=20 if "sea_texture_changed" in reasons else 60,
            coastline_continuity=50,
            boundary_naturalness=50,
            outside_mask_preservation=20 if ("other" in reasons or "outside_change" in reasons) else 70,
        ),
        evidence=[f"heuristic hard fail: {reason}" for reason in reasons],
        short_reason_zh="规则预筛判定为失败：" + "，".join(reasons),
    )


def prompt_for_sample(sample: Sample, metrics: dict[str, Any], variant: int) -> str:
    emphasis = [
        "Use a balanced dataset-filtering perspective. Reject only when a concrete visible defect is present.",
        "Pay special attention to coastline continuity and whether the coastline is clipped by the mask boundary.",
        "Pay special attention to sea/water color, material, and texture consistency around and inside the completed region.",
    ][variant % 3]
    metrics_json = json.dumps(metrics, ensure_ascii=False, indent=2)
    policy_text = """
Policy: balanced screening.
Reject only when a concrete visible defect is present. Do not reject harmless mild smoothing or tiny local variation.
""".strip()
    if getattr(prompt_for_sample, "_review_policy", "balanced") == "high_precision":
        policy_text = """
Policy: high-precision screening.
False positives are the dominant risk: accepting a bad completion is much worse than rejecting a usable one.
Use the original RGB, magenta-mask input, overlay/raw output if present, and final composite to compare the exact masked area.
Reject borderline samples. Accept only when the completed masked region is clearly good.
For water/sea cases, compare the filled water inside the mask against the immediately adjacent unmasked water. If hue, brightness, sediment tone, ripple/noise frequency, or texture looks noticeably different, reject as sea_texture_changed.
For coastline/shoreline cases, trace the shoreline through the masked area. If the boundary stops at the mask edge, looks clipped by the mask, becomes a hard edge, or fails to reconstruct a plausible coastline, reject.
Do not let unchanged non-mask pixels compensate for a bad fill inside the mask.
""".strip()
    return f"""
You are an automatic reviewer for top-down satellite / orthophoto inpainting results.

Task: decide whether this generated image should be kept as a successful completion sample.
{emphasis}
{policy_text}

Images are attached in this order when available:
1. original RGB context before completion
2. model input with magenta visual mask
3. final composite after writeback/compositing
4. raw model output may appear in full mode

Sample metadata:
- sample_id: {sample.sample_id}
- name: {sample.name}
- repeat: {sample.repeat}
- window_index: {sample.window_index}
- xyxy: {sample.xyxy}

Heuristic signals are recorded below for traceability:
{metrics_json}

Important:
- The deterministic region threshold gate and hard-edge VLM gate are hard-fail prefilters.
- If this ordinary VLM review is running, those hard-fail gates have already passed or were disabled.
- If a pre-review gate passes but you see a concrete defect, reject anyway.

Acceptance criteria:
- Accept only if the final composite looks like a plausible, continuous orthophoto and is safe for downstream dataset use.
- Reject if any magenta/pink mask artifact remains.
- Reject if the water/sea material, hue, texture frequency, or wave/sediment appearance changes noticeably.
- Reject if the river color inside the repaired region drifts outside the accepted river-material color range.
- Reject if a coastline/shoreline/riverbank appears to continue beyond the visual mask but is clipped or truncated by the mask boundary.
- Reject if the coastline is not reconstructed and the result becomes a hard straight edge or artificial boundary.
- Reject if mask-outside regions change noticeably.
- Reject if the output changes non-masked context enough to create visible scene drift.
- Do not reject only because the filled region is large, mildly synthetic-looking, or less detailed than the original.
- Do not use "other" unless there is a specific visible defect not covered by the named reasons.
- If there is no concrete defect matching the allowed failure reasons, set failure_reasons to [].

Allowed failure_reasons:
- residual_mask_unfilled
- sea_texture_changed
- river_color_changed
- coastline_exceeds_mask_truncated
- missing_coastline_hard_edge
- outside_change
- other

Return only the structured verdict. Use Chinese in short_reason_zh.
""".strip()


def image_attachments(sample: Sample, *, compact: bool = False) -> list[tuple[str, str]]:
    final_path = resolve_final_image_path(sample)
    ordered = [
        ("original_rgb", "rgb_original"),
        ("input_magenta_mask", "input"),
        ("overlay_or_mask", "overlay"),
        ("raw_output", "raw_output"),
        ("final_composite", None),
    ]
    if compact:
        ordered = [
            ("original_rgb", "rgb_original"),
            ("input_magenta_mask", "input"),
            ("final_composite", None),
        ]
    attachments: list[tuple[str, str]] = []
    for label, key in ordered:
        path = final_path if key is None else sample.paths.get(key)
        if path and Path(path).exists():
            attachments.append((label, path))
    return attachments


def hard_edge_gate_prompt(sample: Sample) -> str:
    return f"""
You are judging exactly one pre-review gate for top-down satellite / orthophoto inpainting:
missing_coastline_hard_edge.

Images are attached in this order:
0. calibration_reference: labeled examples from this dataset.
1. original_rgb: scene context before the completion.
2. mask_input: the model input; magenta/red/pink marks the repaired region.
3. mask_overlay: use it only to localize the repaired region and water/land context.
4. final_composite: final result after repaired pixels were written back.

Sample metadata:
- sample_id: {sample.sample_id}
- name: {sample.name}
- repeat: {sample.repeat}
- xyxy: {sample.xyxy}

First use the calibration_reference examples to calibrate this dataset-specific boundary:
- Some hard_edge_failure examples still contain a visible straight urban waterfront line; they are failures because the coastline/land-water geometry was not truly reconstructed through the repaired mask and became a hard, simplified, fill-derived boundary.
- Some success examples may also contain smooth or engineered edges; they are successes when the boundary is visibly supported by surrounding context and the repaired area does not erase or clip the expected coastline structure.

Classify as hard_edge_failure when the repaired region should contain a continued coastline, shoreline, riverbank, or land-water boundary, but the final image does not reconstruct a plausible continuation and instead leaves a hard artificial cut, a mask-shaped edge, or a uniform sea/land fill boundary.

Classify as success when the final image contains a plausible continued land-water boundary, or when the context does not clearly require a coastline to cross the repaired region.

Ignore other defects for this gate: water color mismatch, outside-mask changes, residual mask color, blur, and general realism are not the target unless they directly erase the coastline boundary.
Use uncertain only if the images are unreadable or the repaired region cannot be located. If the repaired boundary may be a mask-like hard cut and you cannot verify it is a real seawall/quay continuation, choose hard_edge_failure.

Return only the structured verdict. Use Chinese in short_reason_zh.
""".strip()


def hard_edge_image_attachments(sample: Sample, reference_sheet: Path) -> list[tuple[str, str]]:
    final_path = resolve_final_image_path(sample)
    ordered: list[tuple[str, str | None]] = [
        ("calibration_reference", str(reference_sheet) if reference_sheet.exists() else None),
        ("original_rgb", sample.paths.get("rgb_original")),
        ("mask_input", sample.paths.get("input")),
        ("mask_overlay", sample.paths.get("overlay")),
        ("final_composite", final_path),
    ]
    return [(label, path) for label, path in ordered if path and Path(path).exists()]


def judge_hard_edge_gate_responses(client: OpenAI, sample: Sample, args: argparse.Namespace, model: str) -> HardEdgeGateVote:
    schema = json.dumps(HardEdgeGateVote.model_json_schema(), ensure_ascii=False, indent=2)
    prompt = hard_edge_gate_prompt(sample) + "\n\nReturn one JSON object only. It must satisfy this JSON Schema:\n" + schema
    content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
    for label, path in hard_edge_image_attachments(sample, args.hard_edge_reference_sheet):
        content.append({"type": "input_text", "text": f"Image: {label}"})
        content.append(
            {
                "type": "input_image",
                "image_url": image_to_data_url(path, args.hard_edge_max_image_side),
                "detail": args.hard_edge_image_detail,
            }
        )
    response = client.responses.create(
        model=model,
        input=[{"type": "message", "role": "user", "content": content}],
        temperature=args.temperature,
        max_output_tokens=1200,
        store=False,
        timeout=args.timeout,
    )
    text = getattr(response, "output_text", "") or ""
    try:
        return HardEdgeGateVote.model_validate_json(text)
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return HardEdgeGateVote.model_validate_json(text[start : end + 1])
        raise RuntimeError(f"Hard-edge gate returned non-JSON output: {text[:1000]}")


def aggregate_hard_edge_gate(votes: list[HardEdgeGateVote]) -> dict[str, Any]:
    labels = [v.predicted_label for v in votes]
    hard_votes = labels.count("hard_edge_failure")
    success_votes = labels.count("success")
    uncertain_votes = labels.count("uncertain")
    if hard_votes >= 1:
        predicted = "hard_edge_failure"
    elif success_votes > hard_votes and success_votes >= uncertain_votes:
        predicted = "success"
    else:
        predicted = "uncertain"
    return {
        "available": True,
        "predicted_label": predicted,
        "flagged": predicted != "success",
        "failure_reason": "missing_coastline_hard_edge" if predicted == "hard_edge_failure" else None,
        "confidence": float(statistics.mean(v.confidence for v in votes)) if votes else 0.0,
        "vote_labels": labels,
        "hard_edge_votes": hard_votes,
        "success_votes": success_votes,
        "uncertain_votes": uncertain_votes,
        "votes": [v.model_dump() for v in votes],
    }


def run_hard_edge_vlm_gate(sample: Sample, args: argparse.Namespace, client: OpenAI | None, model: str) -> dict[str, Any]:
    policy = gate_policy_for_sample(sample, args)
    if not policy["enable_hard_edge_vlm_gate"]:
        return {"available": False, "disabled": True}
    if client is None:
        return {"available": False, "error": "Responses client unavailable"}
    required = ["rgb_original", "input"]
    final_path = resolve_final_image_path(sample)
    missing = [key for key in required if not sample.paths.get(key) or not Path(sample.paths[key]).exists()]
    if not final_path:
        missing.append("final_composite")
    if missing:
        return {"available": False, "missing": missing}
    try:
        votes = [
            judge_hard_edge_gate_responses(client, sample, args, model)
            for _ in range(max(1, int(args.hard_edge_votes)))
        ]
        return aggregate_hard_edge_gate(votes)
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {str(exc)[:500]}"}


def create_openai_client(cfg: CodexOpenAIConfig, args: argparse.Namespace) -> OpenAI:
    api_key = args.api_key or cfg.api_key
    if not api_key:
        raise RuntimeError("Missing API key. Pass --api-key, set OPENAI_API_KEY, or configure ~/.codex/auth.json")
    base_url = args.base_url or cfg.base_url
    kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    headers = {
        "User-Agent": args.user_agent,
        "X-Title": "Codex",
        "HTTP-Referer": "https://chatgpt.com/codex",
    }
    for item in args.header:
        if "=" not in item:
            raise ValueError(f"--header must be Key=Value, got {item!r}")
        key, value = item.split("=", 1)
        headers[key.strip()] = value.strip()
    kwargs["default_headers"] = headers
    return OpenAI(**kwargs)


def judge_responses(client: OpenAI, sample: Sample, prompt: str, args: argparse.Namespace, model: str) -> ReviewerVerdict:
    schema = json.dumps(ReviewerVerdict.model_json_schema(), ensure_ascii=False, indent=2)
    prompt = (
        prompt
        + "\n\nReturn one JSON object only. Do not wrap it in Markdown. "
        + "It must satisfy this JSON Schema:\n"
        + schema
    )
    content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
    for label, path in image_attachments(sample, compact=args.responses_image_mode == "compact"):
        content.append(
            {
                "type": "input_image",
                "image_url": image_to_data_url(path, args.responses_max_image_side),
                "detail": args.image_detail,
            }
        )
    response = client.responses.create(
        model=model,
        input=[{"type": "message", "role": "user", "content": content}],
        temperature=args.temperature,
        max_output_tokens=900,
        store=False,
        timeout=args.timeout,
    )
    text = getattr(response, "output_text", "") or ""
    try:
        return ReviewerVerdict.model_validate_json(text)
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return ReviewerVerdict.model_validate_json(text[start : end + 1])
        raise RuntimeError(f"Responses API returned non-JSON output: {text[:1000]}")


def judge_codex(sample: Sample, prompt: str, args: argparse.Namespace, model: str) -> ReviewerVerdict:
    with tempfile.TemporaryDirectory(prefix="auto_reviewer_codex_") as tmp:
        tmpdir = Path(tmp)
        schema_path = tmpdir / "schema.json"
        last_path = tmpdir / "last_message.json"
        schema_path.write_text(json.dumps(ReviewerVerdict.model_json_schema(), ensure_ascii=False, indent=2), encoding="utf-8")
        cmd = [
            "codex",
            "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "--output-schema",
            str(schema_path),
            "--output-last-message",
            str(last_path),
            "-m",
            model,
        ]
        for _, path in image_attachments(sample, compact=args.codex_image_mode == "compact"):
            cmd.extend(["-i", path])
        cmd.append("-")
        proc = subprocess.run(
            cmd,
            input=prompt,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(ROOT),
            timeout=args.timeout,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                "codex exec failed "
                f"returncode={proc.returncode}\n"
                f"stdout:\n{proc.stdout[-4000:]}\n"
                f"stderr:\n{proc.stderr[-4000:]}"
            )
        return ReviewerVerdict.model_validate_json(last_path.read_text(encoding="utf-8"))


def aggregate_verdicts(verdicts: list[ReviewerVerdict], args: argparse.Namespace) -> dict[str, Any]:
    labels = [v.verdict for v in verdicts]
    keep_votes = sum(1 for v in verdicts if v.verdict == "accept" and v.keep)
    reject_votes = len(verdicts) - keep_votes
    scores = [int(v.score) for v in verdicts]
    confidences = [float(v.confidence) for v in verdicts]
    reasons: list[str] = []
    evidence: list[str] = []
    for verdict in verdicts:
        for reason in verdict.failure_reasons:
            if reason not in reasons:
                reasons.append(reason)
        evidence.extend(verdict.evidence[:3])

    score = int(round(statistics.median(scores)))
    confidence = float(statistics.mean(confidences))
    # The visible failure reasons are the strongest signal for this dataset.
    # Some VLM calls return "borderline" despite high score and no concrete defect.
    keep = not reasons and score >= args.accept_score_threshold and confidence >= args.accept_confidence_threshold
    final_verdict = "accept" if keep else "reject"
    return {
        "final_verdict": final_verdict,
        "keep": keep,
        "score": score,
        "confidence": confidence,
        "failure_reasons": reasons,
        "votes": [v.model_dump() for v in verdicts],
        "vote_labels": labels,
        "keep_votes": keep_votes,
        "reject_votes": reject_votes,
        "evidence": evidence[:8],
    }


def review_sample(sample: Sample, args: argparse.Namespace, cfg: CodexOpenAIConfig, client: OpenAI | None) -> dict[str, Any]:
    metrics = compute_heuristics(sample, args)
    model = args.model or cfg.model
    hard_edge_gate = run_hard_edge_vlm_gate(sample, args, client, model)
    metrics.setdefault("pre_review_gates", {})["hard_edge_vlm_gate"] = {
        key: value for key, value in hard_edge_gate.items() if key != "votes"
    }
    metrics["hard_edge_vlm_gate"] = hard_edge_gate
    if (
        args.enable_hard_edge_vlm_gate
        and not hard_edge_gate.get("disabled", False)
        and not hard_edge_gate.get("available", False)
    ):
        metrics.setdefault("hard_fail_reasons", []).append("other")
    elif hard_edge_gate.get("flagged"):
        metrics.setdefault("hard_fail_reasons", []).append(
            str(hard_edge_gate.get("failure_reason") or "missing_coastline_hard_edge")
        )
    metrics["hard_fail_reasons"] = list(dict.fromkeys(metrics.get("hard_fail_reasons") or []))

    prefilter_verdict = heuristic_verdict(metrics)
    if prefilter_verdict is not None:
        return {
            "sample_id": sample.sample_id,
            "name": sample.name,
            "repeat": sample.repeat,
            "stem": sample.stem,
            "window_index": sample.window_index,
            "xyxy": sample.xyxy,
            "paths": sample.paths,
            "backend": args.backend,
            "fallback_backend": args.fallback_backend,
            "model": model,
            "heuristics": metrics,
            "final_verdict": prefilter_verdict.verdict,
            "keep": prefilter_verdict.keep,
            "score": prefilter_verdict.score,
            "confidence": prefilter_verdict.confidence,
            "failure_reasons": prefilter_verdict.failure_reasons,
            "votes": [prefilter_verdict.model_dump()],
            "vote_labels": [prefilter_verdict.verdict],
            "keep_votes": 0,
            "reject_votes": 1,
            "evidence": prefilter_verdict.evidence,
            "hard_fail_short_circuit": True,
        }

    if getattr(args, "gate_only", True):
        gate_confidence = 1.0
        if hard_edge_gate.get("available", False):
            gate_confidence = float(hard_edge_gate.get("confidence") or 0.0)
            if not math.isfinite(gate_confidence):
                gate_confidence = 0.0
        gate_confidence = max(0.0, min(1.0, gate_confidence))
        return {
            "sample_id": sample.sample_id,
            "name": sample.name,
            "repeat": sample.repeat,
            "stem": sample.stem,
            "window_index": sample.window_index,
            "xyxy": sample.xyxy,
            "paths": sample.paths,
            "backend": args.backend,
            "fallback_backend": args.fallback_backend,
            "model": model,
            "heuristics": metrics,
            "final_verdict": "accept",
            "keep": True,
            "score": int(round(gate_confidence * 100)),
            "confidence": gate_confidence,
            "failure_reasons": [],
            "votes": [],
            "vote_labels": ["gate_only_accept"],
            "keep_votes": 1,
            "reject_votes": 0,
            "evidence": ["gate-only pass: deterministic pre-review gates passed"],
            "gate_only": True,
        }

    verdicts: list[ReviewerVerdict] = []
    for vote in range(max(1, args.votes)):
        prompt_for_sample._review_policy = args.review_policy
        prompt = prompt_for_sample(sample, metrics, vote)
        if args.backend == "responses":
            if client is None:
                raise RuntimeError("Responses backend requires an OpenAI client")
            try:
                verdicts.append(judge_responses(client, sample, prompt, args, model))
            except Exception as exc:
                if args.fallback_backend != "codex":
                    raise
                fallback_verdict = judge_codex(sample, prompt, args, model)
                fallback_verdict.evidence.insert(0, f"responses_backend_failed_then_codex_fallback: {type(exc).__name__}: {str(exc)[:240]}")
                verdicts.append(fallback_verdict)
        elif args.backend == "codex":
            verdicts.append(judge_codex(sample, prompt, args, model))
        else:
            raise ValueError(args.backend)

    aggregate = aggregate_verdicts(verdicts, args)
    return {
        "sample_id": sample.sample_id,
        "name": sample.name,
        "repeat": sample.repeat,
        "stem": sample.stem,
        "window_index": sample.window_index,
        "xyxy": sample.xyxy,
        "paths": sample.paths,
        "backend": args.backend,
        "fallback_backend": args.fallback_backend,
        "model": model,
        "heuristics": metrics,
        **aggregate,
    }


def write_outputs(results: list[dict[str, Any]], outdir: Path, args: argparse.Namespace, cfg: CodexOpenAIConfig) -> dict[str, Any]:
    counts = {
        "sample_count": len(results),
        "keep_count": sum(1 for r in results if r["keep"]),
        "reject_count": sum(1 for r in results if not r["keep"]),
    }
    reason_counts: dict[str, int] = {}
    for result in results:
        for reason in result.get("failure_reasons") or []:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    summary = {
        "method": "heuristic prefilter plus structured VLM judge",
        "backend": args.backend,
        "model": args.model or cfg.model,
        "base_url": args.base_url or cfg.base_url,
        "wire_api": cfg.wire_api,
        "votes": args.votes,
        "pre_review_gates": {
            "region_threshold_gate": {
                "enabled": args.enable_region_threshold_gate,
                "mode": args.region_gate_mode,
                "metric": args.region_threshold_metric,
                "threshold": args.region_threshold_value,
                "sea_p95_maxchan_threshold": args.sea_p95_maxchan_threshold,
                "sea_changed_gt10_ratio_threshold": args.sea_changed_gt10_ratio_threshold,
                "land_changed_gt25_ratio_threshold": args.land_changed_gt25_ratio_threshold,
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
                "max_image_side": args.hard_edge_max_image_side,
            },
            "river_color_gate": {
                "enabled": args.enable_river_color_gate,
                "summary_path": str(args.river_color_gate_summary) if args.river_color_gate_summary else None,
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
            "hard_fail_short_circuit": True,
            "gate_only": args.gate_only,
            "final_vlm_runs_after_gates_pass": not args.gate_only,
        },
        "workers": args.workers,
        "thresholds": {
            "accept_score_threshold": args.accept_score_threshold,
            "accept_confidence_threshold": args.accept_confidence_threshold,
            "outside_change_ratio_hard_fail": args.outside_change_ratio_hard_fail,
            "water_change_ratio_hard_fail": args.water_change_ratio_hard_fail,
        },
        "counts": counts,
        "failure_reasons": dict(sorted(reason_counts.items())),
    }
    manifest = {"summary": summary, "results": results}
    (outdir / "review_results.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (outdir / "review_results.jsonl").open("w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
    with (outdir / "review_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "name",
                "repeat",
                "keep",
                "final_verdict",
                "score",
                "confidence",
                "failure_reasons",
                "backend",
                "model",
                "visualmask_composite",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "sample_id": result["sample_id"],
                    "name": result["name"],
                    "repeat": result["repeat"],
                    "keep": result["keep"],
                    "final_verdict": result["final_verdict"],
                    "score": result["score"],
                    "confidence": f"{result['confidence']:.3f}",
                    "failure_reasons": "|".join(result.get("failure_reasons") or []),
                    "backend": result["backend"],
                    "model": result.get("model") or "",
                    "visualmask_composite": result.get("paths", {}).get("visualmask_composite", ""),
                }
            )
    return summary


def font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def thumb(path: str, width: int = 220) -> Image.Image:
    im = Image.open(path).convert("RGB")
    return im.resize((width, round(im.height * width / im.width)), Image.Resampling.LANCZOS)


def text_panel(text: str, width: int = 360, height: int = 220) -> Image.Image:
    im = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(im)
    f = font(14)
    y = 8
    for raw in text.splitlines():
        line = raw
        while len(line) > 48:
            draw.text((8, y), line[:48], fill=(0, 0, 0), font=f)
            y += 18
            line = line[48:]
        draw.text((8, y), line, fill=(0, 0, 0), font=f)
        y += 18
        if y > height - 24:
            break
    return im


def make_contact_sheet(results: list[dict[str, Any]], outdir: Path) -> str:
    rows: list[Image.Image] = []
    for result in results:
        panels: list[Image.Image] = []
        for key in ("rgb_original", "input", "raw_output", "visualmask_composite"):
            path = result.get("paths", {}).get(key)
            if path and Path(path).exists():
                panels.append(thumb(path))
        verdict = "KEEP" if result["keep"] else "REJECT"
        text = (
            f"{verdict} score={result['score']} conf={result['confidence']:.2f}\n"
            f"{result['sample_id']}\n"
            f"reasons: {','.join(result.get('failure_reasons') or []) or '-'}\n"
            f"backend: {result['backend']}"
        )
        panels.append(text_panel(text))
        row = Image.new("RGB", (sum(p.width for p in panels) + 8 * (len(panels) - 1), max(p.height for p in panels)), "white")
        x = 0
        for panel in panels:
            row.paste(panel, (x, 0))
            x += panel.width + 8
        rows.append(row)

    if not rows:
        return ""
    sheet = Image.new("RGB", (max(row.width for row in rows), sum(row.height for row in rows) + 8 * (len(rows) - 1)), "white")
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height + 8
    path = outdir / "review_contact_sheet.png"
    sheet.save(path)
    return str(path.resolve())


def main() -> int:
    args = parse_args()
    outdir = ensure_outdir(args)
    if (outdir / "review_results.json").exists() and not args.force:
        raise SystemExit(f"{outdir / 'review_results.json'} exists; pass --force to overwrite")

    cfg = load_codex_openai_config(args.codex_config, args.codex_auth)
    manifest = load_manifest(args.manifest)
    samples = load_samples(manifest, args)
    if not samples:
        raise SystemExit("No samples selected")

    client = create_openai_client(cfg, args) if (args.backend == "responses" or args.enable_hard_edge_vlm_gate) else None
    results: list[dict[str, Any]] = []
    if args.workers <= 1:
        for idx, sample in enumerate(samples, 1):
            result = review_sample(sample, args, cfg, client)
            results.append(result)
            (outdir / "review_results_partial.json").write_text(
                json.dumps({"results": results}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"[{idx}/{len(samples)}] {sample.sample_id}: {result['final_verdict']} score={result['score']}")
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            parallel_results = list(executor.map(lambda s: review_sample(s, args, cfg, client), samples))
        for idx, (sample, result) in enumerate(zip(samples, parallel_results), 1):
            results.append(result)
            (outdir / "review_results_partial.json").write_text(
                json.dumps({"results": results}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"[{idx}/{len(samples)}] {sample.sample_id}: {result['final_verdict']} score={result['score']}")

    summary = write_outputs(results, outdir, args, cfg)
    contact_sheet = "" if args.no_contact_sheet else make_contact_sheet(results, outdir)
    print(
        json.dumps(
            {
                "outdir": str(outdir.resolve()),
                "summary": summary,
                "review_results": str((outdir / "review_results.json").resolve()),
                "review_csv": str((outdir / "review_results.csv").resolve()),
                "contact_sheet": contact_sheet,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
