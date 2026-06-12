#!/usr/bin/env python3
from __future__ import annotations

import math
import re
import json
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

DEFAULT_BOUNDARY_MASK = Path(
    "/file/share/data_jyz/uav/generation_workspace/outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1/mask/boundary_outside_mask.png"
)
DEFAULT_RIVER_MASK = Path(
    "/file/share/data_jyz/uav/generation_workspace/outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1/mask/river_mask_hole_filled.png"
)

STEM_XYXY_RE = re.compile(r"_r(?P<y0>\d+)_(?P<y1>\d+)_c(?P<x0>\d+)_(?P<x1>\d+)$")


@dataclass
class RegionGateConfig:
    boundary_mask: Path = DEFAULT_BOUNDARY_MASK
    river_mask: Path = DEFAULT_RIVER_MASK
    metric: str = "sea_changed_gt25_ratio"
    threshold: float = 0.02


def load_bool_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def parse_xyxy(stem: str) -> list[int] | None:
    m = STEM_XYXY_RE.search(stem)
    if not m:
        return None
    y0 = int(m.group("y0"))
    y1 = int(m.group("y1"))
    x0 = int(m.group("x0"))
    x1 = int(m.group("x1"))
    return [x0, y0, x1, y1]


def normalize_xyxy(record: dict[str, Any]) -> list[int] | None:
    xyxy = record.get("xyxy")
    if isinstance(xyxy, list) and len(xyxy) == 4:
        return [int(v) for v in xyxy]
    stem = str(record.get("stem") or "")
    return parse_xyxy(stem)


def crop_mask_with_padding(mask: np.ndarray | None, xyxy: list[int] | None, out_shape: tuple[int, int]) -> np.ndarray:
    out = np.zeros(out_shape, dtype=bool)
    if mask is None or xyxy is None:
        return out
    x0, y0, x1, y1 = map(int, xyxy)
    h, w = mask.shape
    out_h, out_w = out_shape
    sx0 = max(0, x0)
    sy0 = max(0, y0)
    sx1 = min(w, x1)
    sy1 = min(h, y1)
    if sx0 >= sx1 or sy0 >= sy1:
        return out
    dx0 = sx0 - x0
    dy0 = sy0 - y0
    width = min(sx1 - sx0, out_w - dx0)
    height = min(sy1 - sy0, out_h - dy0)
    if width <= 0 or height <= 0:
        return out
    crop = mask[sy0 : sy0 + height, sx0 : sx0 + width]
    out[dy0 : dy0 + height, dx0 : dx0 + width] = crop
    return out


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


def diff_maps(raw: np.ndarray, original: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    diff = np.abs(raw.astype(np.int16) - original.astype(np.int16)).astype(np.uint8)
    max_chan = diff.max(axis=2)
    mean_chan = diff.mean(axis=2)
    return max_chan, mean_chan


def topk_mean(values: np.ndarray, region: np.ndarray, ratio: float) -> float:
    vals = values[region]
    if vals.size == 0:
        return 0.0
    k = max(1, int(math.ceil(vals.size * ratio)))
    if k >= vals.size:
        return float(vals.mean())
    idx = np.argpartition(vals, -k)[-k:]
    return float(vals[idx].mean())


def sliding_window_max_mean(values: np.ndarray, region: np.ndarray, window: int, min_coverage: float = 0.9) -> float:
    if window <= 0 or values.shape != region.shape:
        return 0.0
    area = window * window
    if values.shape[0] < window or values.shape[1] < window:
        return 0.0
    region_f = region.astype(np.float32)
    values_f = values.astype(np.float32) * region_f
    sum_pad = np.pad(values_f, ((1, 0), (1, 0)), mode="constant", constant_values=0)
    reg_pad = np.pad(region_f, ((1, 0), (1, 0)), mode="constant", constant_values=0)
    sum_integral = sum_pad.cumsum(axis=0).cumsum(axis=1)
    reg_integral = reg_pad.cumsum(axis=0).cumsum(axis=1)
    sums = (
        sum_integral[window:, window:]
        - sum_integral[:-window, window:]
        - sum_integral[window:, :-window]
        + sum_integral[:-window, :-window]
    )
    counts = (
        reg_integral[window:, window:]
        - reg_integral[:-window, window:]
        - reg_integral[window:, :-window]
        + reg_integral[:-window, :-window]
    )
    valid = counts >= (area * min_coverage)
    if not np.any(valid):
        return 0.0
    means = np.zeros_like(sums, dtype=np.float32)
    means[valid] = sums[valid] / counts[valid]
    return float(means[valid].max())


def connected_component_stats(changed: np.ndarray, region: np.ndarray) -> tuple[float, float]:
    pixels = int(region.sum())
    if pixels <= 0 or not np.any(changed & region):
        return 0.0, 0.0
    mask = (changed & region).astype(np.uint8)
    if cv2 is not None:
        num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels <= 1:
            return 0.0, 0.0
        areas = stats[1:, cv2.CC_STAT_AREA]
        return float(int(areas.max()) / pixels), float(len(areas) / pixels * 10000.0)

    # Fallback only used when OpenCV is unavailable.
    seen = np.zeros(mask.shape, dtype=bool)
    largest = 0
    count = 0
    ys, xs = np.where(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if seen[y0, x0]:
            continue
        count += 1
        area = 0
        stack = [(y0, x0)]
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            area += 1
            for yy in range(max(0, y - 1), min(mask.shape[0], y + 2)):
                for xx in range(max(0, x - 1), min(mask.shape[1], x + 2)):
                    if mask[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
        largest = max(largest, area)
    return float(largest / pixels), float(count / pixels * 10000.0)


def region_stats(max_values: np.ndarray, mean_values: np.ndarray, region: np.ndarray) -> dict[str, float | int]:
    pixels = int(region.sum())
    if pixels == 0:
        return {
            "pixels": 0,
            "mean_rgb": 0.0,
            "mean_maxchan": 0.0,
            "changed_gt10_ratio": 0.0,
            "changed_gt25_ratio": 0.0,
            "p95_maxchan": 0.0,
            "top1pct_mean": 0.0,
            "top5pct_mean": 0.0,
            "window16_max_mean": 0.0,
            "window32_max_mean": 0.0,
            "largest_component_gt25_ratio": 0.0,
            "component_count_gt25_per_10k": 0.0,
        }
    max_vals = max_values[region]
    mean_vals = mean_values[region]
    largest_component, component_count = connected_component_stats(max_values > 25, region)
    return {
        "pixels": pixels,
        "mean_rgb": float(mean_vals.mean()),
        "mean_maxchan": float(max_vals.mean()),
        "changed_gt10_ratio": float((max_vals > 10).sum() / pixels),
        "changed_gt25_ratio": float((max_vals > 25).sum() / pixels),
        "p95_maxchan": float(np.percentile(max_vals, 95)),
        "top1pct_mean": topk_mean(max_values, region, 0.01),
        "top5pct_mean": topk_mean(max_values, region, 0.05),
        "window16_max_mean": sliding_window_max_mean(max_values, region, 16),
        "window32_max_mean": sliding_window_max_mean(max_values, region, 32),
        "largest_component_gt25_ratio": largest_component,
        "component_count_gt25_per_10k": component_count,
    }


def classify_tile(boundary_outside: np.ndarray, river: np.ndarray) -> str:
    has_boundary_outside = bool(boundary_outside.any())
    has_river = bool(river.any())
    if not has_boundary_outside and not has_river:
        return "land"
    if not has_boundary_outside and has_river:
        return "riverbank"
    if has_boundary_outside and not has_river:
        return "coast"
    return "estuary"


def evaluate_region_gate(
    *,
    rgb_original_path: Path,
    raw_output_path: Path,
    visual_mask_path: Path,
    xyxy: list[int] | None,
    boundary_mask: np.ndarray | None,
    river_mask: np.ndarray | None,
    sample_id: str = "",
    label: str = "",
    is_success: bool | None = None,
    failure_reasons: list[str] | None = None,
) -> dict[str, Any]:
    original = load_rgb(rgb_original_path)
    raw = load_rgb(raw_output_path)
    if raw.shape != original.shape:
        raw = np.asarray(Image.fromarray(raw).resize((original.shape[1], original.shape[0]), Image.Resampling.LANCZOS))
    visual_mask = load_bool_mask(visual_mask_path)
    if visual_mask.shape != original.shape[:2]:
        visual_mask = np.asarray(
            Image.fromarray(visual_mask.astype(np.uint8) * 255).resize(
                (original.shape[1], original.shape[0]), Image.Resampling.NEAREST
            )
        ) > 127

    boundary_crop = crop_mask_with_padding(boundary_mask, xyxy, visual_mask.shape)
    river_crop = crop_mask_with_padding(river_mask, xyxy, visual_mask.shape)
    tile_type = classify_tile(boundary_crop, river_crop)

    outside = ~visual_mask
    sea_outside = outside & boundary_crop
    river_outside = outside & river_crop
    land_outside = outside & ~boundary_crop & ~river_crop

    max_chan, mean_chan = diff_maps(raw, original)
    return {
        "sample_id": sample_id,
        "label": label,
        "is_success": is_success,
        "failure_reasons": list(failure_reasons or []),
        "tile_type": tile_type,
        "xyxy": xyxy,
        "regions": {
            "outside": region_stats(max_chan, mean_chan, outside),
            "sea_outside": region_stats(max_chan, mean_chan, sea_outside),
            "river_outside": region_stats(max_chan, mean_chan, river_outside),
            "land_outside": region_stats(max_chan, mean_chan, land_outside),
        },
    }


def metric_value(sample: dict[str, Any], metric: str) -> float:
    sea = sample["regions"].get("sea_outside") or {}
    land = sample["regions"].get("land_outside") or {}
    outside = sample["regions"].get("outside") or {}
    if metric.startswith("sea_"):
        region = sea
    elif metric.startswith("land_"):
        region = land
    else:
        region = outside
    key = metric.split("_", 1)[1]
    return float(region.get(key, 0.0))


def should_flag(sample: dict[str, Any], metric: str, threshold: float) -> bool:
    return metric_value(sample, metric) >= threshold


def summarize(samples: list[dict[str, Any]], metric: str, threshold: float) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for sample in samples:
        flagged = should_flag(sample, metric, threshold)
        if sample["is_success"]:
            if flagged:
                fp += 1
            else:
                tn += 1
        else:
            if flagged:
                tp += 1
            else:
                fn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    keep_rate = (tn + fn) / len(samples) if samples else 0.0
    return {
        "metric": metric,
        "threshold": threshold,
        "flagged_count": tp + fp,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "keep_rate": keep_rate,
    }


def candidate_thresholds(values: list[float]) -> list[float]:
    uniq = sorted(set(float(v) for v in values))
    thresholds = [0.0]
    thresholds.extend(math.nextafter(v, math.inf) for v in uniq)
    return sorted(set(thresholds))


def load_samples_from_labels(labels_path: Path) -> list[dict[str, Any]]:
    data = json.loads(labels_path.read_text(encoding="utf-8"))
    samples: list[dict[str, Any]] = []
    for rec in data["labels"]:
        source_paths = rec.get("source_paths") or {}
        dataset_paths = rec.get("dataset_paths") or {}
        rgb = dataset_paths.get("rgb_original") or source_paths.get("rgb_original")
        raw = dataset_paths.get("raw_output") or source_paths.get("raw_output")
        visual = dataset_paths.get("visual_mask") or source_paths.get("visual_mask")
        if not rgb or not raw or not visual:
            continue
        samples.append(
            {
                "sample_id": str(rec.get("sample_id")),
                "label": str(rec.get("label", "")),
                "is_success": bool(rec.get("is_success")),
                "stem": str(rec.get("stem", "")),
                "xyxy": normalize_xyxy(rec),
                "rgb_original": Path(rgb),
                "raw_output": Path(raw),
                "visual_mask": Path(visual),
                "failure_reasons": list(rec.get("failure_reasons") or []),
                "source": rec,
            }
        )
    return samples


def load_region_masks(config: RegionGateConfig) -> tuple[np.ndarray | None, np.ndarray | None]:
    boundary_mask = load_bool_mask(config.boundary_mask) if config.boundary_mask.exists() else None
    river_mask = load_bool_mask(config.river_mask) if config.river_mask.exists() else None
    return boundary_mask, river_mask


def build_sweep_report(
    samples: list[dict[str, Any]],
    config: RegionGateConfig,
    *,
    processed_samples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    boundary_mask, river_mask = load_region_masks(config)
    metrics = processed_samples
    if metrics is None:
        metrics = [
            evaluate_region_gate(
                rgb_original_path=sample["rgb_original"],
                raw_output_path=sample["raw_output"],
                visual_mask_path=sample["visual_mask"],
                xyxy=sample["xyxy"],
                boundary_mask=boundary_mask,
                river_mask=river_mask,
                sample_id=sample["sample_id"],
                label=sample["label"],
                is_success=sample["is_success"],
                failure_reasons=sample["failure_reasons"],
            )
            for sample in samples
        ]

    metrics = [m for m in metrics if m.get("xyxy") is not None]
    metrics_by_name = {
        "sea_changed_gt25_ratio": [m["regions"]["sea_outside"]["changed_gt25_ratio"] for m in metrics],
        "sea_changed_gt10_ratio": [m["regions"]["sea_outside"]["changed_gt10_ratio"] for m in metrics],
        "sea_top1pct_mean": [m["regions"]["sea_outside"]["top1pct_mean"] for m in metrics],
        "sea_top5pct_mean": [m["regions"]["sea_outside"]["top5pct_mean"] for m in metrics],
        "sea_window16_max_mean": [m["regions"]["sea_outside"]["window16_max_mean"] for m in metrics],
        "sea_window32_max_mean": [m["regions"]["sea_outside"]["window32_max_mean"] for m in metrics],
        "outside_window16_max_mean": [m["regions"]["outside"]["window16_max_mean"] for m in metrics],
        "outside_window32_max_mean": [m["regions"]["outside"]["window32_max_mean"] for m in metrics],
        "outside_top1pct_mean": [m["regions"]["outside"]["top1pct_mean"] for m in metrics],
        "outside_top5pct_mean": [m["regions"]["outside"]["top5pct_mean"] for m in metrics],
        "outside_changed_gt25_ratio": [m["regions"]["outside"]["changed_gt25_ratio"] for m in metrics],
        "outside_changed_gt10_ratio": [m["regions"]["outside"]["changed_gt10_ratio"] for m in metrics],
    }

    sweeps: dict[str, list[dict[str, Any]]] = {}
    best_by_metric: dict[str, dict[str, Any] | None] = {}
    best_zero_fp_by_metric: dict[str, dict[str, Any] | None] = {}
    for metric, values in metrics_by_name.items():
        thresholds = candidate_thresholds(values)
        rows = [summarize(metrics, metric, thr) for thr in thresholds]
        sweeps[metric] = rows
        best_by_metric[metric] = max(rows, key=lambda s: (s["recall"], -s["fp"], -s["threshold"])) if rows else None
        zero_fp = [s for s in rows if s["fp"] == 0]
        best_zero_fp_by_metric[metric] = max(zero_fp, key=lambda s: (s["tp"], -s["threshold"])) if zero_fp else None

    by_failure_reason: dict[str, int] = {}
    by_tile_type: dict[str, int] = {}
    for m in metrics:
        if not m["is_success"]:
            for reason in m.get("failure_reasons") or []:
                by_failure_reason[reason] = by_failure_reason.get(reason, 0) + 1
        by_tile_type[m["tile_type"]] = by_tile_type.get(m["tile_type"], 0) + 1

    operational = summarize(metrics, config.metric, config.threshold)
    return {
        "sample_count": len(samples),
        "processed_count": len(metrics),
        "success_count": sum(1 for s in metrics if s["is_success"]),
        "failure_count": sum(1 for s in metrics if not s["is_success"]),
        "tile_types": by_tile_type,
        "failure_reasons": dict(sorted(by_failure_reason.items())),
        "operational_metric": config.metric,
        "operational_threshold": float(config.threshold),
        "operational_summary": operational,
        "best_by_metric": best_by_metric,
        "best_zero_fp_by_metric": best_zero_fp_by_metric,
        "sweep": sweeps,
        "metrics": metrics,
    }
