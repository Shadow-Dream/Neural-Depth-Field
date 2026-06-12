#!/usr/bin/env python3
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


Image.MAX_IMAGE_PIXELS = None

ROOT = Path("/file/share/data_jyz/uav")
DEFAULT_RIVER_COLOR_GATE_SUMMARY = (
    ROOT
    / "generation_workspace/outputs/birmingham/stage2/develop/river_color_review_dataset_20260514_pca_v1/summary.json"
)


@dataclass
class RiverColorGateModel:
    summary_path: Path
    river_core_mask_path: Path
    pca_mean_rgb: np.ndarray
    pca_components: np.ndarray
    ellipse_center_pc: np.ndarray
    ellipse_cov_pc: np.ndarray
    ellipse_cov_inv_pc: np.ndarray
    ellipse_radius_sq: float
    ellipse_margin_scale: float


def load_rgb(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def load_mask(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if mask.shape == shape:
        return mask
    return (
        np.asarray(
            Image.fromarray(mask.astype(np.uint8) * 255).resize(
                (shape[1], shape[0]),
                Image.Resampling.NEAREST,
            )
        )
        > 127
    )


def crop_global_mask(path: Path, xyxy: list[int] | None, shape: tuple[int, int]) -> np.ndarray | None:
    if not path.exists() or xyxy is None:
        return None
    x0, y0, x1, y1 = map(int, xyxy)
    crop = Image.open(path).convert("L").crop((x0, y0, x1, y1))
    arr = np.asarray(crop) > 127
    if arr.shape != shape:
        return None
    return arr


def region_mean_rgb(rgb: np.ndarray, region: np.ndarray) -> np.ndarray:
    if not np.any(region):
        return np.zeros(3, dtype=np.float64)
    vals = rgb[region].astype(np.float64)
    return vals.mean(axis=0)


def load_river_color_gate_model(summary_path: Path) -> RiverColorGateModel:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    river_core_mask_path = Path(summary["river_core_mask"]).resolve()
    pca = summary["pca"]
    ellipse = summary["ellipse"]
    ellipse_cov = np.asarray(ellipse["covariance_pc"], dtype=np.float64)
    return RiverColorGateModel(
        summary_path=summary_path.resolve(),
        river_core_mask_path=river_core_mask_path,
        pca_mean_rgb=np.asarray(pca["input_mean_rgb"], dtype=np.float64),
        pca_components=np.asarray(pca["components"], dtype=np.float64),
        ellipse_center_pc=np.asarray(ellipse["center_pc"], dtype=np.float64),
        ellipse_cov_pc=ellipse_cov,
        ellipse_cov_inv_pc=np.linalg.pinv(ellipse_cov),
        ellipse_radius_sq=float(ellipse["radius_sq"]),
        ellipse_margin_scale=float(ellipse["margin_scale"]),
    )


def evaluate_river_color_gate(
    *,
    raw_output_path: str | Path,
    visual_mask_path: str | Path,
    xyxy: list[int] | None,
    model: RiverColorGateModel,
    sample_id: str | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    raw = load_rgb(raw_output_path)
    river_core = crop_global_mask(model.river_core_mask_path, xyxy, raw.shape[:2])
    if river_core is None:
        return {
            "available": False,
            "applicable": False,
            "flagged": False,
            "failure_reason": None,
            "sample_id": sample_id,
            "label": label,
            "missing": ["river_core_mask_crop"],
        }

    river_core_pixels = int(river_core.sum())
    if river_core_pixels == 0:
        return {
            "available": True,
            "applicable": False,
            "flagged": False,
            "failure_reason": None,
            "sample_id": sample_id,
            "label": label,
            "river_core_pixels": 0,
            "generated_river_pixels": 0,
            "reason": "local_stage1_river_core_empty",
        }

    # Reviewer policy: sample the whole Stage 1 eroded river core on the raw
    # generated image. visual_mask only describes the inpaint prompt region and
    # must not clip the river-color evaluation region.
    region = river_core
    generated_river_pixels = int(region.sum())
    mean_rgb = region_mean_rgb(raw, region)
    centered_rgb = mean_rgb - model.pca_mean_rgb
    pc = centered_rgb @ model.pca_components.T
    diff_pc = pc - model.ellipse_center_pc
    mahal_sq = float(diff_pc.T @ model.ellipse_cov_inv_pc @ diff_pc)
    flagged = mahal_sq > model.ellipse_radius_sq

    return {
        "available": True,
        "applicable": True,
        "flagged": flagged,
        "failure_reason": "river_color_changed" if flagged else None,
        "sample_id": sample_id,
        "label": label,
        "sampled_image_path": str(Path(raw_output_path).resolve()),
        "summary_path": str(model.summary_path),
        "river_core_mask_path": str(model.river_core_mask_path),
        "river_core_pixels": river_core_pixels,
        "generated_river_pixels": generated_river_pixels,
        "sampled_river_pixels": int(region.sum()),
        "sampling_region": "river_core",
        "mean_rgb": [float(v) for v in mean_rgb.tolist()],
        "pc": [float(v) for v in pc.tolist()],
        "ellipse_center_pc": [float(v) for v in model.ellipse_center_pc.tolist()],
        "ellipse_covariance_pc": model.ellipse_cov_pc.tolist(),
        "ellipse_margin_scale": model.ellipse_margin_scale,
        "ellipse_radius_sq": model.ellipse_radius_sq,
        "mahal_sq": mahal_sq,
        "mahal": float(np.sqrt(max(0.0, mahal_sq))),
    }
