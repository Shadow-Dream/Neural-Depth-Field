#!/usr/bin/env python3
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]


Image.MAX_IMAGE_PIXELS = None


@dataclass
class ContextStabilityConfig:
    outside_changed_gt25_threshold: float = 0.20
    outside_window32_max_mean_threshold: float = 80.0
    block_median_shift_px_threshold: float = 2.0
    block_p90_shift_px_threshold: float = 5.0
    block_soft_shift_px_threshold: float = 1.0
    block_soft_p90_shift_px_threshold: float = 3.0
    block_soft_coherence_threshold: float = 0.80
    block_size: int = 160
    min_block_valid_ratio: float = 0.65


def load_rgb(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32)


def load_mask(path: str | Path, shape: tuple[int, int] | None = None) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("L")) > 127
    if shape is not None and arr.shape != shape:
        arr = np.asarray(
            Image.fromarray(arr.astype(np.uint8) * 255, "L").resize(
                (shape[1], shape[0]), Image.Resampling.NEAREST
            )
        ) > 127
    return arr


def gray(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def crop_global_mask(path: str | Path | None, xyxy: list[int] | None, shape: tuple[int, int]) -> np.ndarray:
    out = np.zeros(shape, dtype=bool)
    if not path or xyxy is None:
        return out
    p = Path(path)
    if not p.exists():
        return out
    x0, y0, x1, y1 = map(int, xyxy)
    crop = Image.open(p).convert("L").crop((x0, y0, x1, y1))
    arr = np.asarray(crop) > 127
    if arr.shape != shape:
        arr = np.asarray(
            Image.fromarray(arr.astype(np.uint8) * 255, "L").resize(
                (shape[1], shape[0]), Image.Resampling.NEAREST
            )
        ) > 127
    return arr


def sliding_window_max_mean(values: np.ndarray, region: np.ndarray, window: int = 32, min_coverage: float = 0.8) -> float:
    if values.shape != region.shape or values.shape[0] < window or values.shape[1] < window:
        return 0.0
    values_f = values.astype(np.float32) * region.astype(np.float32)
    region_f = region.astype(np.float32)
    sum_pad = np.pad(values_f, ((1, 0), (1, 0)), mode="constant", constant_values=0)
    cnt_pad = np.pad(region_f, ((1, 0), (1, 0)), mode="constant", constant_values=0)
    sum_i = sum_pad.cumsum(axis=0).cumsum(axis=1)
    cnt_i = cnt_pad.cumsum(axis=0).cumsum(axis=1)
    sums = sum_i[window:, window:] - sum_i[:-window, window:] - sum_i[window:, :-window] + sum_i[:-window, :-window]
    counts = cnt_i[window:, window:] - cnt_i[:-window, window:] - cnt_i[window:, :-window] + cnt_i[:-window, :-window]
    valid = counts >= (window * window * min_coverage)
    if not np.any(valid):
        return 0.0
    return float((sums[valid] / counts[valid]).max())


def phase_shift(original: np.ndarray, raw: np.ndarray, valid: np.ndarray) -> tuple[float, float, float, float] | None:
    if cv2 is None or valid.mean() < 0.20:
        return None
    a = original.copy()
    b = raw.copy()
    a[~valid] = float(a[valid].mean())
    b[~valid] = float(b[valid].mean())
    h, w = a.shape
    window = cv2.createHanningWindow((w, h), cv2.CV_32F) * valid.astype(np.float32)
    if float(window.sum()) < 1.0:
        return None
    (dx, dy), response = cv2.phaseCorrelate(a, b, window)
    mag = math.sqrt(float(dx) * float(dx) + float(dy) * float(dy))
    return float(dx), float(dy), float(mag), float(response)


def block_shift_metrics(original: np.ndarray, raw: np.ndarray, valid: np.ndarray, config: ContextStabilityConfig) -> dict[str, Any]:
    if cv2 is None:
        return {"available": False, "reason": "cv2_unavailable"}
    kernel = np.ones((7, 7), np.uint8)
    eroded = cv2.erode(valid.astype(np.uint8), kernel, iterations=1).astype(bool)
    if eroded.mean() >= 0.20:
        valid = eroded
    shifts: list[tuple[float, float, float, float]] = []
    h, w = original.shape
    block = int(config.block_size)
    for y in range(0, h - block + 1, block):
        for x in range(0, w - block + 1, block):
            local_valid = valid[y : y + block, x : x + block]
            if float(local_valid.mean()) < config.min_block_valid_ratio:
                continue
            shift = phase_shift(
                original[y : y + block, x : x + block],
                raw[y : y + block, x : x + block],
                local_valid,
            )
            if shift is None:
                continue
            dx, dy, mag, response = shift
            if response > 0.02 and mag < 80.0:
                shifts.append((dx, dy, mag, response))
    if not shifts:
        return {"available": True, "block_count": 0, "median_shift_px": 0.0, "p90_shift_px": 0.0, "coherence": 0.0}
    dxs = np.asarray([s[0] for s in shifts], dtype=np.float32)
    dys = np.asarray([s[1] for s in shifts], dtype=np.float32)
    mags = np.asarray([s[2] for s in shifts], dtype=np.float32)
    med_dx = float(np.median(dxs))
    med_dy = float(np.median(dys))
    dist = np.sqrt((dxs - med_dx) ** 2 + (dys - med_dy) ** 2)
    return {
        "available": True,
        "block_count": int(len(shifts)),
        "median_dx": med_dx,
        "median_dy": med_dy,
        "median_shift_px": float(np.median(mags)),
        "p75_shift_px": float(np.percentile(mags, 75)),
        "p90_shift_px": float(np.percentile(mags, 90)),
        "coherence": float((dist < 3.0).mean()),
    }


def evaluate_context_stability_gate(
    *,
    rgb_original_path: str | Path,
    raw_output_path: str | Path,
    writeback_mask_path: str | Path,
    invalid_mask_path: str | Path | None = None,
    river_mask_path: str | Path | None = None,
    sea_mask_path: str | Path | None = None,
    global_river_mask_path: str | Path | None = None,
    global_sea_mask_path: str | Path | None = None,
    xyxy: list[int] | None = None,
    config: ContextStabilityConfig | None = None,
) -> dict[str, Any]:
    cfg = config or ContextStabilityConfig()
    original = load_rgb(rgb_original_path)
    raw = load_rgb(raw_output_path)
    if raw.shape != original.shape:
        raw = np.asarray(
            Image.fromarray(raw.astype(np.uint8), "RGB").resize((original.shape[1], original.shape[0]), Image.Resampling.LANCZOS)
        ).astype(np.float32)
    shape = original.shape[:2]
    writeback = load_mask(writeback_mask_path, shape)
    invalid = load_mask(invalid_mask_path, shape) if invalid_mask_path and Path(invalid_mask_path).exists() else np.zeros(shape, dtype=bool)
    if river_mask_path and Path(river_mask_path).exists():
        river = load_mask(river_mask_path, shape)
    else:
        river = crop_global_mask(global_river_mask_path, xyxy, shape)
    sea_available = bool(
        (sea_mask_path and Path(sea_mask_path).exists())
        or (global_sea_mask_path and Path(global_sea_mask_path).exists() and xyxy is not None)
    )
    if sea_mask_path and Path(sea_mask_path).exists():
        sea = load_mask(sea_mask_path, shape)
    else:
        sea = crop_global_mask(global_sea_mask_path, xyxy, shape)

    valid_context = ~(invalid | river)
    outside_writeback_context = valid_context & ~writeback
    if sea_available:
        shift_context = outside_writeback_context & ~sea
        shift_context_region = "outside_writeback_land_context"
    else:
        shift_context = outside_writeback_context
        shift_context_region = "outside_writeback_valid_context_no_sea_mask"
    max_diff = np.abs(raw - original).max(axis=2).astype(np.float32)

    outside_vals = max_diff[outside_writeback_context]
    outside = {
        "pixels": int(outside_writeback_context.sum()),
        "changed_gt10_ratio": float((outside_vals > 10).mean()) if outside_vals.size else 0.0,
        "changed_gt25_ratio": float((outside_vals > 25).mean()) if outside_vals.size else 0.0,
        "p95_maxchan": float(np.percentile(outside_vals, 95)) if outside_vals.size else 0.0,
        "window32_max_mean": sliding_window_max_mean(max_diff, outside_writeback_context, 32),
    }
    block = block_shift_metrics(gray(original), gray(raw), shift_context, cfg)
    block["region"] = shift_context_region
    block["valid_ratio"] = float(shift_context.mean())

    local_tamper_flag = (
        outside["changed_gt25_ratio"] >= cfg.outside_changed_gt25_threshold
        or outside["window32_max_mean"] >= cfg.outside_window32_max_mean_threshold
    )
    shift_flag = False
    if block.get("available"):
        median_shift = float(block.get("median_shift_px") or 0.0)
        p90_shift = float(block.get("p90_shift_px") or 0.0)
        coherence = float(block.get("coherence") or 0.0)
        shift_flag = (
            median_shift >= cfg.block_median_shift_px_threshold
            or p90_shift >= cfg.block_p90_shift_px_threshold
            or (
                median_shift >= cfg.block_soft_shift_px_threshold
                and p90_shift >= cfg.block_soft_p90_shift_px_threshold
                and coherence >= cfg.block_soft_coherence_threshold
            )
        )

    triggered: list[str] = []
    if shift_flag:
        triggered.append("context_shift")
    if local_tamper_flag:
        triggered.append("context_local_tamper")
    return {
        "available": True,
        "flagged": bool(triggered),
        "failure_reason": "outside_change" if triggered else None,
        "triggered_rules": triggered,
        "outside_writeback_context": outside,
        "block_shift": block,
        "thresholds": {
            "outside_changed_gt25_ratio": cfg.outside_changed_gt25_threshold,
            "outside_window32_max_mean": cfg.outside_window32_max_mean_threshold,
            "block_median_shift_px": cfg.block_median_shift_px_threshold,
            "block_p90_shift_px": cfg.block_p90_shift_px_threshold,
            "block_soft_shift_px": cfg.block_soft_shift_px_threshold,
            "block_soft_p90_shift_px": cfg.block_soft_p90_shift_px_threshold,
            "block_soft_coherence": cfg.block_soft_coherence_threshold,
        },
    }
