#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


Image.MAX_IMAGE_PIXELS = None

ROOT = Path("/file/share/data_jyz/uav")
WORKSPACE = ROOT / "generation_workspace"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merge completed-RGB SAM3 sea/river masks, classify the region outside "
            "the enclosing water ring as water, and prefill city-scale water depth."
        )
    )
    parser.add_argument("--city", default="birmingham")
    parser.add_argument("--sam3-root", type=Path, default=None)
    parser.add_argument("--rgb-canvas", type=Path, default=None)
    parser.add_argument("--height-source", type=Path, default=None)
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument("--base-height-m", type=float, default=3.1)
    parser.add_argument("--delta-clip-m", type=float, default=0.18)
    parser.add_argument("--review-max-dim", type=int, default=2400)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def default_sam3_root(city: str) -> Path:
    return WORKSPACE / "outputs" / city / "stage3" / "01_water_sam3_masks_stage2_completed_v1"


def default_rgb_canvas(city: str) -> Path:
    return (
        WORKSPACE
        / "outputs"
        / city
        / "stage2"
        / "develop"
        / "land_completion_mainline_v1_round09_writeback"
        / "canvas"
        / "rgb_canvas.png"
    )


def default_height_source(city: str) -> Path:
    return (
        WORKSPACE
        / "outputs"
        / city
        / "stage2"
        / "01_aligned_small_holes_rgb_height_knn_then_erode_v1"
        / "height"
        / "stage2_01_height_knn_prefilled.npy"
    )


def default_outdir(city: str) -> Path:
    return WORKSPACE / "outputs" / city / "stage3" / "02_water_prefilled_depth_stage2_completed_v1"


def require(path: Path, label: str) -> Path:
    path = path.resolve()
    if not path.exists():
        raise SystemExit(f"missing {label}: {path}")
    return path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(path)


def load_sam3_manifest(sam3_root: Path) -> dict[str, Any]:
    summary_path = require(sam3_root / "summary.json", "SAM3 summary")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if int(summary.get("failed_count", 0)) != 0:
        raise SystemExit(f"SAM3 summary has failed tasks: {summary_path}")
    results = summary.get("results") or []
    if not results:
        raise SystemExit(f"SAM3 summary has no results: {summary_path}")
    return summary


def merge_window_masks(results: list[dict[str, Any]], shape_hw: tuple[int, int]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    h, w = shape_hw
    full = np.zeros((h, w), dtype=bool)
    rows: list[dict[str, Any]] = []
    for item in sorted(results, key=lambda r: (int(r["window_index"]), str(r.get("target_type", "")))):
        if item.get("status") == "failed":
            raise SystemExit(f"refusing failed SAM3 result: window {item.get('window_index')}")
        x0, y0, x1, y1 = (int(item[k]) for k in ("x0", "y0", "x1", "y1"))
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise SystemExit(f"bad window bounds for {item.get('window_index')}: {(x0, y0, x1, y1)} in {(w, h)}")
        mask_path = require(Path(item["mask"]), f"SAM3 mask window {item.get('window_index')}")
        mask = np.asarray(Image.open(mask_path).convert("L")) > 0
        expected = (y1 - y0, x1 - x0)
        if mask.shape != expected:
            raise SystemExit(f"mask shape mismatch: {mask_path} got {mask.shape}, expected {expected}")
        before = int(full[y0:y1, x0:x1].sum())
        full[y0:y1, x0:x1] |= mask
        after = int(full[y0:y1, x0:x1].sum())
        rows.append(
            {
                "window_index": int(item["window_index"]),
                "target_type": item.get("target_type"),
                "source_tile_type": item.get("source_tile_type"),
                "xyxy": [x0, y0, x1, y1],
                "mask": str(mask_path),
                "mask_pixels": int(mask.sum()),
                "new_full_pixels": after - before,
            }
        )
    return full, rows


def flood_fill_outside_nonwater(sam3_water_mask: np.ndarray) -> np.ndarray:
    h, w = sam3_water_mask.shape
    flood = (~sam3_water_mask).astype(np.uint8)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)

    for x in range(w):
        if flood[0, x] == 1:
            cv2.floodFill(flood, ff_mask, (x, 0), 2, flags=4)
        if flood[h - 1, x] == 1:
            cv2.floodFill(flood, ff_mask, (x, h - 1), 2, flags=4)
    for y in range(h):
        if flood[y, 0] == 1:
            cv2.floodFill(flood, ff_mask, (0, y), 2, flags=4)
        if flood[y, w - 1] == 1:
            cv2.floodFill(flood, ff_mask, (w - 1, y), 2, flags=4)

    return flood == 2


def sample_masked(arr: np.ndarray, mask: np.ndarray, *, stride: int = 8, max_count: int = 5_000_000) -> np.ndarray:
    values = arr[::stride, ::stride][mask[::stride, ::stride]]
    if values.size == 0:
        values = arr[mask]
    if values.size > max_count:
        rng = np.random.default_rng(12345)
        values = values[rng.choice(values.size, size=max_count, replace=False)]
    return values


def robust_norm_inplace(arr: np.ndarray, mask: np.ndarray, *, low: float, high: float) -> tuple[float, float]:
    values = sample_masked(arr, mask)
    lo, hi = np.percentile(values, [low, high]).astype(np.float32)
    if not np.isfinite(lo) or not np.isfinite(hi) or float(hi - lo) < 1e-6:
        lo, hi = np.float32(0.0), np.float32(1.0)
    arr -= lo
    arr /= np.float32(hi - lo)
    np.clip(arr, 0.0, 1.0, out=arr)
    return float(lo), float(hi)


def compute_rgb_delta(rgb_canvas: Path, water_mask: np.ndarray, clip_m: float) -> tuple[np.ndarray, dict[str, Any]]:
    bgr = cv2.imread(str(rgb_canvas), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"failed to read RGB canvas: {rgb_canvas}")
    b = bgr[:, :, 0]
    g = bgr[:, :, 1]
    r = bgr[:, :, 2]

    lum = (0.299 * r.astype(np.float32) + 0.587 * g.astype(np.float32) + 0.114 * b.astype(np.float32))
    lum_stats = robust_norm_inplace(lum, water_mask, low=2.0, high=98.0)
    delta = (lum - np.float32(0.5)) * np.float32(0.10)
    del lum

    hueish = (b.astype(np.float32) - g.astype(np.float32)) / np.float32(255.0)
    hue_stats = robust_norm_inplace(hueish, water_mask, low=2.0, high=98.0)
    delta += (hueish - np.float32(0.5)) * np.float32(0.06)
    del hueish

    lum2 = (0.299 * r.astype(np.float32) + 0.587 * g.astype(np.float32) + 0.114 * b.astype(np.float32))
    grad = np.zeros_like(lum2, dtype=np.float32)
    np.subtract(lum2[:, 1:], lum2[:, :-1], out=grad[:, 1:])
    np.abs(grad, out=grad)
    tmp = np.empty((lum2.shape[0] - 1, lum2.shape[1]), dtype=np.float32)
    np.subtract(lum2[1:, :], lum2[:-1, :], out=tmp)
    np.abs(tmp, out=tmp)
    grad[1:, :] += tmp
    del tmp, lum2, bgr
    grad_stats = robust_norm_inplace(grad, water_mask, low=5.0, high=99.0)
    delta += (grad - np.float32(0.5)) * np.float32(0.04)
    del grad

    delta = cv2.GaussianBlur(delta, (0, 0), sigmaX=5.0, sigmaY=5.0)
    np.clip(delta, -float(clip_m), float(clip_m), out=delta)
    delta[~water_mask] = np.float32(0.0)
    water_values = sample_masked(delta, water_mask, stride=4)
    stats = {
        "formula": "clip(0.10*(luminance_p2_p98_norm-0.5) + 0.06*((B-G)_p2_p98_norm-0.5) + 0.04*(luminance_gradient_p5_p99_norm-0.5), +/-delta_clip_m), gaussian_sigma_5",
        "luminance_p2_p98": list(lum_stats),
        "blue_minus_green_p2_p98": list(hue_stats),
        "gradient_p5_p99": list(grad_stats),
        "delta_clip_m": float(clip_m),
        "water_delta_sample_min_max_mean": [
            float(water_values.min()),
            float(water_values.max()),
            float(water_values.mean()),
        ],
        "water_delta_sample_percentiles": np.percentile(water_values, [1, 5, 50, 95, 99]).round(6).tolist(),
    }
    return delta.astype(np.float32, copy=False), stats


def resize_for_review(arr: np.ndarray, max_dim: int, interpolation: int) -> np.ndarray:
    h, w = arr.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(h, w)))
    if scale >= 1.0:
        return arr
    return cv2.resize(arr, (int(round(w * scale)), int(round(h * scale))), interpolation=interpolation)


def save_review_images(
    outdir: Path,
    rgb_canvas: Path,
    sam3_mask: np.ndarray,
    outside_mask: np.ndarray,
    water_mask: np.ndarray,
    delta: np.ndarray,
    height: np.ndarray,
    max_dim: int,
) -> None:
    review_dir = outdir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)

    bgr = cv2.imread(str(rgb_canvas), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"failed to read RGB canvas: {rgb_canvas}")
    rgb_small = cv2.cvtColor(resize_for_review(bgr, max_dim, cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    sam3_small = resize_for_review(sam3_mask.astype(np.uint8), max_dim, cv2.INTER_NEAREST).astype(bool)
    outside_small = resize_for_review(outside_mask.astype(np.uint8), max_dim, cv2.INTER_NEAREST).astype(bool)
    water_small = resize_for_review(water_mask.astype(np.uint8), max_dim, cv2.INTER_NEAREST).astype(bool)

    overlay = rgb_small.copy()
    overlay[outside_small] = (0.55 * overlay[outside_small] + 0.45 * np.array([0, 210, 255])).astype(np.uint8)
    overlay[sam3_small] = (0.55 * overlay[sam3_small] + 0.45 * np.array([0, 90, 255])).astype(np.uint8)
    Image.fromarray(overlay).save(review_dir / "water_prefill_components_overlay_max2400.png")

    mask_rgb = np.zeros_like(rgb_small)
    mask_rgb[outside_small] = np.array([0, 210, 255], dtype=np.uint8)
    mask_rgb[sam3_small] = np.array([0, 90, 255], dtype=np.uint8)
    Image.fromarray(mask_rgb).save(review_dir / "water_prefill_components_mask_max2400.png")

    delta_small = resize_for_review(delta, max_dim, cv2.INTER_AREA)
    dmin, dmax = -0.18, 0.18
    delta_u8 = np.clip((delta_small - dmin) / (dmax - dmin), 0.0, 1.0)
    delta_u8 = (delta_u8 * 255.0).astype(np.uint8)
    delta_color = cv2.applyColorMap(delta_u8, cv2.COLORMAP_TURBO)
    delta_color = cv2.cvtColor(delta_color, cv2.COLOR_BGR2RGB)
    delta_color[~water_small] = rgb_small[~water_small]
    Image.fromarray(delta_color).save(review_dir / "water_prefill_delta_overlay_max2400.png")

    height_vis = np.nan_to_num(height, nan=0.0).astype(np.float32, copy=False)
    height_small = resize_for_review(height_vis, max_dim, cv2.INTER_AREA)
    valid_small = water_small | np.isfinite(resize_for_review(height, max_dim, cv2.INTER_NEAREST))
    vals = height_small[valid_small]
    lo, hi = np.percentile(vals, [1.0, 99.0]) if vals.size else (0.0, 1.0)
    if float(hi - lo) < 1e-6:
        hi = lo + 1.0
    height_u8 = np.clip((height_small - lo) / (hi - lo), 0.0, 1.0)
    height_u8 = (height_u8 * 255.0).astype(np.uint8)
    height_color = cv2.cvtColor(cv2.applyColorMap(height_u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    height_color[~valid_small] = 0
    Image.fromarray(height_color).save(review_dir / "water_prefilled_height_preview_max2400.png")


def make_readme(summary: dict[str, Any]) -> str:
    return f"""# Water/River Depth Prefill

This artifact pre-fills depth/height for water pixels before later Stage 3 depth completion.

## What Was Done

- Merged all SAM3 masks from sea outer windows and all river/estuary windows.
- Treated the region outside the merged water ring as water by flood filling non-water pixels from the full-canvas border.
- Built `water_prefill_mask = sam3_window_water_mask OR outside_ring_default_water_mask`.
- Set every `water_prefill_mask` pixel to a finite depth/height value of `3.1m + rgb_delta`.
- `rgb_delta` is deterministic and small: {summary['delta']['formula']}.
- Validity is represented by finite depth/height values. No separate depth-valid mask is required for these prefilled water pixels.

## Outputs

- Height/depth NPY: `{summary['outputs']['height_prefilled']}`
- Depth hardlink/copy: `{summary['outputs']['depth_prefilled']}`
- Delta NPY: `{summary['outputs']['delta']}`
- Full water mask: `{summary['outputs']['water_prefill_mask']}`
- SAM3-only mask: `{summary['outputs']['sam3_window_water_mask']}`
- Outside-ring default-water mask: `{summary['outputs']['outside_ring_default_water_mask']}`
- Review images: `{summary['outputs']['review_dir']}`

## Downstream Contract

Later Stage 3 scripts should use this prefilled height/depth file as the base input instead of the original Stage 2 KNN-prefilled height source when completing remaining non-water invalid pixels.
Sea and river pixels covered by `water_prefill_mask` have already been initialized and should not be re-targeted as unknown depth unless a later explicit water-depth refinement step is requested.
"""


def main() -> int:
    args = parse_args()
    sam3_root = require(args.sam3_root or default_sam3_root(args.city), "SAM3 root")
    rgb_canvas = require(args.rgb_canvas or default_rgb_canvas(args.city), "completed RGB canvas")
    height_source = require(args.height_source or default_height_source(args.city), "height source")
    outdir = (args.outdir or default_outdir(args.city)).resolve()

    if outdir.exists() and any(outdir.iterdir()) and not args.force:
        raise SystemExit(f"refusing to overwrite non-empty outdir without --force: {outdir}")
    for sub in ("mask", "height", "depth", "review", "tables"):
        (outdir / sub).mkdir(parents=True, exist_ok=True)

    rgb_probe = Image.open(rgb_canvas)
    w, h = rgb_probe.size
    height = np.load(height_source).astype(np.float32, copy=True)
    if height.shape != (h, w):
        raise SystemExit(f"height shape {height.shape} does not match RGB {(h, w)}")

    sam3_summary = load_sam3_manifest(sam3_root)
    sam3_mask, window_rows = merge_window_masks(sam3_summary["results"], (h, w))
    outside_mask = flood_fill_outside_nonwater(sam3_mask)
    water_mask = sam3_mask | outside_mask

    delta, delta_stats = compute_rgb_delta(rgb_canvas, water_mask, float(args.delta_clip_m))
    height[water_mask] = np.float32(args.base_height_m) + delta[water_mask]

    mask_dir = outdir / "mask"
    height_dir = outdir / "height"
    depth_dir = outdir / "depth"
    table_dir = outdir / "tables"
    save_mask(mask_dir / "sam3_window_water_mask.png", sam3_mask)
    save_mask(mask_dir / "outside_ring_default_water_mask.png", outside_mask)
    save_mask(mask_dir / "water_prefill_mask.png", water_mask)
    np.save(height_dir / "stage3_water_prefilled_height_m.npy", height)
    np.save(height_dir / "stage3_water_prefill_delta_m.npy", delta)

    depth_path = depth_dir / "stage3_water_prefilled_depth_m.npy"
    height_path = height_dir / "stage3_water_prefilled_height_m.npy"
    if depth_path.exists():
        depth_path.unlink()
    try:
        os.link(height_path, depth_path)
    except OSError:
        np.save(depth_path, height)

    window_csv = table_dir / "merged_sam3_window_masks.csv"
    with window_csv.open("w", encoding="utf-8") as f:
        f.write("window_index,target_type,source_tile_type,x0,y0,x1,y1,mask_pixels,new_full_pixels,mask\n")
        for row in window_rows:
            x0, y0, x1, y1 = row["xyxy"]
            f.write(
                f"{row['window_index']},{row.get('target_type')},{row.get('source_tile_type')},"
                f"{x0},{y0},{x1},{y1},{row['mask_pixels']},{row['new_full_pixels']},{row['mask']}\n"
            )

    finite_before = np.isfinite(np.load(height_source, mmap_mode="r"))
    summary = {
        "city": args.city,
        "status": "completed",
        "rgb_canvas": str(rgb_canvas),
        "height_source": str(height_source),
        "sam3_root": str(sam3_root),
        "shape_hw": [h, w],
        "base_height_m": float(args.base_height_m),
        "validity_policy": "finite height/depth values are valid; no separate depth-valid mask is written",
        "counts": {
            "total_pixels": int(h * w),
            "sam3_window_water_pixels": int(sam3_mask.sum()),
            "outside_ring_default_water_pixels": int(outside_mask.sum()),
            "water_prefill_pixels": int(water_mask.sum()),
            "remaining_nonwater_pixels": int((~water_mask).sum()),
            "finite_before_pixels": int(finite_before.sum()),
            "finite_after_pixels": int(np.isfinite(height).sum()),
            "newly_valid_pixels": int((~finite_before & np.isfinite(height)).sum()),
            "sam3_window_count": len(window_rows),
        },
        "delta": delta_stats,
        "outputs": {
            "height_prefilled": str(height_path),
            "depth_prefilled": str(depth_path),
            "delta": str((height_dir / "stage3_water_prefill_delta_m.npy").resolve()),
            "sam3_window_water_mask": str((mask_dir / "sam3_window_water_mask.png").resolve()),
            "outside_ring_default_water_mask": str((mask_dir / "outside_ring_default_water_mask.png").resolve()),
            "water_prefill_mask": str((mask_dir / "water_prefill_mask.png").resolve()),
            "merged_window_table": str(window_csv.resolve()),
            "review_dir": str((outdir / "review").resolve()),
        },
    }

    save_review_images(outdir, rgb_canvas, sam3_mask, outside_mask, water_mask, delta, height, int(args.review_max_dim))
    write_json(outdir / "summary.json", summary)
    (outdir / "README.md").write_text(make_readme(summary), encoding="utf-8")
    write_json(WORKSPACE / "outputs" / args.city / "stage3" / "water_prefilled_depth_current.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
