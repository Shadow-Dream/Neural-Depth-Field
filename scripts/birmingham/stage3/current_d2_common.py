#!/usr/bin/env python3
from __future__ import annotations

import cv2
import numpy as np
import torch


EPS = 1.0e-6
DEPTH_KNN_DIAMETER = 3
DEPTH_ERODE_DIAMETER = 9
DEPTH_KNN_K = 5
CAMERA_MARGIN_ALPHA = 0.25
CAMERA_MARGIN_MIN_M = 5.0
CAMERA_MARGIN_MAX_M = 30.0
CAMERA_RANGE_QUANTILES = (0.01, 0.99)


def dilate(mask: np.ndarray, diameter: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(diameter), int(diameter)))
    return cv2.dilate(
        mask.astype(np.uint8),
        kernel,
        iterations=1,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)


def final_depth_invalid(raw_valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw_invalid = ~raw_valid
    knn_fill = dilate(raw_valid, DEPTH_KNN_DIAMETER) & raw_invalid
    remaining = raw_invalid & (~knn_fill)
    final_invalid = dilate(remaining, DEPTH_ERODE_DIAMETER)
    return final_invalid, knn_fill, remaining


def local_depth_knn_fill(height: np.ndarray, valid: np.ndarray, fill_mask: np.ndarray) -> np.ndarray:
    filled = height.copy()
    ys, xs = np.nonzero(fill_mask)
    if len(ys) == 0:
        return filled

    h, w = height.shape
    radius = DEPTH_KNN_DIAMETER // 2
    offsets = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            offsets.append((dy * dy + dx * dx, dy, dx))
    offsets.sort()

    count = np.zeros(len(ys), dtype=np.int16)
    weight_sum = np.zeros(len(ys), dtype=np.float32)
    value_sum = np.zeros(len(ys), dtype=np.float32)
    for dist2, dy, dx in offsets:
        if int((count < DEPTH_KNN_K).sum()) == 0:
            break
        sy = ys + dy
        sx = xs + dx
        inside = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w) & (count < DEPTH_KNN_K)
        if not np.any(inside):
            continue
        supported = inside.copy()
        supported[inside] = valid[sy[inside], sx[inside]]
        if not np.any(supported):
            continue
        weight = 1.0 / max(float(dist2), 1.0)
        value_sum[supported] += height[sy[supported], sx[supported]].astype(np.float32) * weight
        weight_sum[supported] += weight
        count[supported] += 1

    ok = count > 0
    filled[ys[ok], xs[ok]] = value_sum[ok] / weight_sum[ok]
    return filled


def camera_height_for_crop(height: np.ndarray, valid: np.ndarray) -> tuple[float, dict]:
    vals = height[valid].astype(np.float64)
    if vals.size == 0:
        raise ValueError("No valid height pixels for camera height.")
    zmax = float(vals.max())
    zmin = float(vals.min())
    q_lo, q_hi = np.quantile(vals, CAMERA_RANGE_QUANTILES)
    robust_range = max(float(q_hi - q_lo), 0.0)
    margin = max(CAMERA_MARGIN_MIN_M, CAMERA_MARGIN_ALPHA * robust_range)
    margin = min(margin, CAMERA_MARGIN_MAX_M)
    return zmax + float(margin), {
        "height_min_m": zmin,
        "height_max_m": zmax,
        "height_q01_m": float(q_lo),
        "height_q99_m": float(q_hi),
        "camera_margin_m": float(margin),
    }


def depth_to_disparity_np(depth: np.ndarray) -> np.ndarray:
    disp = np.zeros_like(depth, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > EPS)
    disp[valid] = 1.0 / depth[valid]
    return disp


def sample_prompt_depth(camera_depth: np.ndarray, valid: np.ndarray, *, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    prompt = np.zeros_like(camera_depth, dtype=np.float32)
    ys, xs = np.nonzero(valid & np.isfinite(camera_depth) & (camera_depth > EPS))
    if ys.size == 0:
        return prompt, np.zeros_like(valid, dtype=bool)
    rng = np.random.default_rng(seed)
    take = min(int(n), int(ys.size))
    chosen = rng.choice(ys.size, size=take, replace=False)
    mask = np.zeros_like(valid, dtype=bool)
    mask[ys[chosen], xs[chosen]] = True
    prompt[mask] = camera_depth[mask]
    return prompt, mask


def torch_image_from_rgb(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0


def colorize_height(height: np.ndarray, valid: np.ndarray) -> np.ndarray:
    vals = height[valid & np.isfinite(height)]
    if vals.size == 0:
        lo, hi = 0.0, 1.0
    else:
        lo, hi = np.percentile(vals, [1, 99])
        if hi <= lo:
            hi = lo + 1.0
    norm = np.clip((height.astype(np.float32) - float(lo)) / (float(hi - lo) + EPS), 0.0, 1.0)
    norm = np.nan_to_num(norm, nan=0.0, posinf=1.0, neginf=0.0)
    gray = (norm * 255.0).astype(np.uint8)
    vis = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    vis = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    vis[~valid] = np.array([255, 0, 0], dtype=np.uint8)
    return vis
