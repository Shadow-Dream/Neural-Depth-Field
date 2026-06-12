#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = None

WORKSPACE = Path("/file/share/data_jyz/uav/generation_workspace")
DEFAULT_RGB = WORKSPACE / (
    "outputs/birmingham/stage3/develop/"
    "single_window_river_win0356_manual_rgb_completion_v1/"
    "win0356_manual_completed_rgb_raw_on_final_writeback_mask.png"
)
DEFAULT_HEIGHT = WORKSPACE / (
    "outputs/birmingham/stage3/develop/"
    "single_window_river_win0356_inputs_v1/"
    "win0356_height_depth_crop_stage2_01.npy"
)
DEFAULT_INPUT_SUMMARY = WORKSPACE / (
    "outputs/birmingham/stage3/develop/"
    "single_window_river_win0356_inputs_v1/"
    "summary.json"
)
DEFAULT_WATER_MASK = WORKSPACE / (
    "outputs/birmingham/stage3/develop/"
    "single_window_river_win0356_sam3_water_fill_holes_v1/"
    "win0356_sam3_water_filled_close_r07_area_le_01024.png"
)
DEFAULT_OUT_DIR = WORKSPACE / "outputs/birmingham/stage3/02_initial_input_win0356_riversam3_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build Stage3 initial input package for win0356: RGB, height with RiverSAM3 water "
            "set valid at 3.1m plus small RGB-derived residual, invalid mask, point cloud, and mask."
        )
    )
    parser.add_argument("--rgb", type=Path, default=DEFAULT_RGB)
    parser.add_argument("--height", type=Path, default=DEFAULT_HEIGHT)
    parser.add_argument("--water-mask", type=Path, default=DEFAULT_WATER_MASK)
    parser.add_argument("--input-summary", type=Path, default=DEFAULT_INPUT_SUMMARY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--base-height-m", type=float, default=3.1)
    parser.add_argument("--residual-amp-m", type=float, default=0.035)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def save_mask(path: Path, mask: np.ndarray) -> None:
    Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(path)


def colorize_height(height: np.ndarray, valid: np.ndarray) -> np.ndarray:
    vals = height[valid]
    lo = float(np.percentile(vals, 1)) if vals.size else 0.0
    hi = float(np.percentile(vals, 99)) if vals.size else 1.0
    norm = np.zeros(height.shape, dtype=np.float32)
    if vals.size:
        norm[valid] = np.clip((height[valid] - lo) / max(hi - lo, 1.0e-6), 0.0, 1.0)
    r = np.clip(1.5 * norm - 0.25, 0, 1)
    g = np.clip(1.5 - np.abs(2.0 * norm - 1.0), 0, 1)
    b = np.clip(1.25 - 1.5 * norm, 0, 1)
    out = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    out[~valid] = np.array([255, 0, 255], dtype=np.uint8)
    return out


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.6) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    out[mask] = out[mask] * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def robust_zero_mean(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros(values.shape, dtype=np.float32)
    vals = values[mask].astype(np.float32)
    if vals.size == 0:
        return out
    lo, hi = np.percentile(vals, [5, 95])
    if hi - lo < 1.0e-6:
        return out
    scaled = np.clip((values - lo) / (hi - lo), 0.0, 1.0) * 2.0 - 1.0
    scaled = scaled.astype(np.float32)
    scaled[mask] -= float(scaled[mask].mean())
    max_abs = float(np.max(np.abs(scaled[mask]))) if vals.size else 0.0
    if max_abs > 1.0e-6:
        scaled[mask] /= max_abs
    out[mask] = scaled[mask]
    return out


def rgb_water_residual(rgb: np.ndarray, water_mask: np.ndarray, *, amp_m: float) -> np.ndarray:
    rgb_f = rgb.astype(np.float32) / 255.0
    luma = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    saturation = hsv[:, :, 1] / 255.0

    low_luma = cv2.GaussianBlur(luma, ksize=(0, 0), sigmaX=14.0, sigmaY=14.0)
    low_sat = cv2.GaussianBlur(saturation, ksize=(0, 0), sigmaX=10.0, sigmaY=10.0)
    grad_x = cv2.Sobel(low_luma, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(low_luma, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.GaussianBlur(np.sqrt(grad_x * grad_x + grad_y * grad_y), ksize=(0, 0), sigmaX=4.0, sigmaY=4.0)

    luma_term = robust_zero_mean(low_luma, water_mask)
    sat_term = robust_zero_mean(low_sat, water_mask)
    grad_term = robust_zero_mean(grad, water_mask)
    residual = 0.60 * luma_term + 0.25 * sat_term + 0.15 * grad_term
    if int(water_mask.sum()) > 0:
        residual[water_mask] -= float(residual[water_mask].mean())
        max_abs = float(np.max(np.abs(residual[water_mask])))
        if max_abs > 1.0e-6:
            residual[water_mask] = residual[water_mask] / max_abs * float(amp_m)
    residual[~water_mask] = 0.0
    return np.clip(residual, -float(amp_m), float(amp_m)).astype(np.float32)


def write_binary_ply(path: Path, rgb: np.ndarray, height: np.ndarray, valid: np.ndarray, summary: dict) -> int:
    coord = summary["coordinate_system"]
    pixel_size = float(coord["pixel_size_m"])
    global_left, global_top = [float(v) for v in coord["global_top_left_xy"]]
    off_x, off_y = [int(v) for v in coord["original_canvas_offset_xy"]]
    win = summary["window"]
    x0 = int(win["x0"])
    y0 = int(win["y0"])

    ys, xs = np.nonzero(valid)
    px = x0 + xs
    py = y0 + ys
    world_x = global_left + (px - off_x + 0.5) * pixel_size
    world_y = global_top - (py - off_y + 0.5) * pixel_size
    world_z = height[ys, xs]
    colors = rgb[ys, xs]

    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    vertices = np.empty(len(xs), dtype=dtype)
    vertices["x"] = world_x.astype(np.float32)
    vertices["y"] = world_y.astype(np.float32)
    vertices["z"] = world_z.astype(np.float32)
    vertices["red"] = colors[:, 0]
    vertices["green"] = colors[:, 1]
    vertices["blue"] = colors[:, 2]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(xs)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    with path.open("wb") as f:
        f.write(header)
        vertices.tofile(f)
    return int(len(xs))


def top_right_valid_component(valid: np.ndarray) -> np.ndarray:
    labels_count, labels, _stats, _centroids = cv2.connectedComponentsWithStats(valid.astype(np.uint8), connectivity=8)
    if labels_count <= 1:
        return np.zeros(valid.shape, dtype=bool)
    seed_label = int(labels[0, valid.shape[1] - 1])
    if seed_label == 0:
        return np.zeros(valid.shape, dtype=bool)
    return labels == seed_label


def save_review_sheet(
    path: Path,
    *,
    rgb: np.ndarray,
    water_mask: np.ndarray,
    top_right_invalidated: np.ndarray,
    residual: np.ndarray,
    height: np.ndarray,
    invalid: np.ndarray,
) -> None:
    residual_vis = np.zeros((*residual.shape, 3), dtype=np.uint8)
    if int(water_mask.sum()) > 0:
        vals = residual[water_mask]
        amp = max(float(np.max(np.abs(vals))), 1.0e-6)
        norm = np.zeros(residual.shape, dtype=np.float32)
        norm[water_mask] = np.clip((residual[water_mask] / amp + 1.0) * 0.5, 0.0, 1.0)
        residual_vis[:, :, 0] = (norm * 255).astype(np.uint8)
        residual_vis[:, :, 2] = ((1.0 - norm) * 255).astype(np.uint8)
        residual_vis[:, :, 1] = (np.clip(1.0 - np.abs(norm - 0.5) * 2.0, 0.0, 1.0) * 255).astype(np.uint8)
    residual_vis[~water_mask] = [0, 0, 0]

    panels = [
        (rgb, "RGB initial input"),
        (overlay_mask(rgb, water_mask, (255, 220, 0)), "RiverSAM3 r07 water mask"),
        (residual_vis, "RGB-derived water residual"),
        (colorize_height(height, ~invalid), "height after water prefill"),
        ((invalid.astype(np.uint8) * 255).repeat(3).reshape((*invalid.shape, 3)), "height invalid mask after"),
        (
            overlay_mask(
                overlay_mask(rgb, invalid, (255, 0, 255), 0.5),
                top_right_invalidated,
                (255, 255, 0),
                0.8,
            ),
            "remaining invalid; top-right BFS yellow",
        ),
    ]

    def panel(arr: np.ndarray, label: str) -> Image.Image:
        im = Image.fromarray(arr).resize((384, 384), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(im)
        draw.rectangle((0, 0, 383, 30), fill=(0, 0, 0))
        draw.text((8, 8), label, fill=(255, 255, 255))
        return im

    sheet = Image.new("RGB", (384 * 3, 384 * 2), (0, 0, 0))
    for idx, (arr, label) in enumerate(panels):
        sheet.paste(panel(arr, label), ((idx % 3) * 384, (idx // 3) * 384))
    sheet.save(path)


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        raise SystemExit(f"refusing to overwrite non-empty output dir without --force: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    rgb = np.asarray(Image.open(args.rgb).convert("RGB")).copy()
    height_before = np.load(args.height).astype(np.float32)
    water_mask = np.asarray(Image.open(args.water_mask).convert("L")) > 127
    input_summary = json.loads(args.input_summary.read_text(encoding="utf-8"))

    if height_before.shape != water_mask.shape or height_before.shape != rgb.shape[:2]:
        raise ValueError(f"shape mismatch: rgb={rgb.shape}, height={height_before.shape}, mask={water_mask.shape}")

    residual = rgb_water_residual(rgb, water_mask, amp_m=args.residual_amp_m)
    height_after = height_before.copy()
    valid_before = np.isfinite(height_before) & (height_before > 1.0e-6)
    height_after[water_mask] = np.float32(args.base_height_m) + residual[water_mask]
    valid_after_water = np.isfinite(height_after) & (height_after > 1.0e-6)
    top_right_invalidated = top_right_valid_component(valid_after_water)
    height_after[top_right_invalidated] = np.nan
    valid_after = np.isfinite(height_after) & (height_after > 1.0e-6)
    invalid_after = ~valid_after
    newly_valid = water_mask & ~valid_before & valid_after
    changed = water_mask & (
        ~valid_before | (np.abs(height_after - height_before) > 1.0e-6)
    )

    rgb_path = out_dir / "win0356_rgb_initial_input.png"
    height_path = out_dir / "win0356_height_initial_input.npy"
    invalid_path = out_dir / "win0356_height_invalid_mask_initial_input.png"
    valid_path = out_dir / "win0356_height_valid_mask_initial_input.png"
    water_mask_path = out_dir / "win0356_riversam3_water_mask_close_r07_area_le_01024.png"
    residual_path = out_dir / "win0356_water_rgb_residual_m.npy"
    residual_vis_path = out_dir / "win0356_water_rgb_residual_vis.png"
    height_vis_path = out_dir / "win0356_height_initial_input_vis.png"
    changed_path = out_dir / "win0356_water_height_changed_mask.png"
    newly_valid_path = out_dir / "win0356_water_newly_valid_mask.png"
    top_right_invalidated_path = out_dir / "win0356_top_right_bfs_invalidated_mask.png"
    overlay_path = out_dir / "win0356_rgb_water_mask_overlay.png"
    invalid_overlay_path = out_dir / "win0356_rgb_remaining_invalid_overlay.png"
    ply_path = out_dir / "win0356_initial_input_point_cloud_world_rgb_binary.ply"
    review_path = out_dir / "win0356_stage3_initial_input_review_sheet.png"

    shutil.copy2(args.rgb, rgb_path)
    save_mask(water_mask_path, water_mask)
    np.save(height_path, height_after.astype(np.float32))
    np.save(residual_path, residual.astype(np.float32))
    save_mask(invalid_path, invalid_after)
    save_mask(valid_path, valid_after)
    save_mask(changed_path, changed)
    save_mask(newly_valid_path, newly_valid)
    save_mask(top_right_invalidated_path, top_right_invalidated)
    Image.fromarray(colorize_height(height_after, valid_after), mode="RGB").save(height_vis_path)
    Image.fromarray(overlay_mask(rgb, water_mask, (255, 220, 0)), mode="RGB").save(overlay_path)
    Image.fromarray(overlay_mask(rgb, invalid_after, (255, 0, 255), 0.5), mode="RGB").save(invalid_overlay_path)

    residual_vis = np.zeros((*residual.shape, 3), dtype=np.uint8)
    if int(water_mask.sum()) > 0:
        vals = residual[water_mask]
        amp = max(float(np.max(np.abs(vals))), 1.0e-6)
        norm = np.zeros(residual.shape, dtype=np.float32)
        norm[water_mask] = np.clip((residual[water_mask] / amp + 1.0) * 0.5, 0.0, 1.0)
        residual_vis[:, :, 0] = (norm * 255).astype(np.uint8)
        residual_vis[:, :, 2] = ((1.0 - norm) * 255).astype(np.uint8)
        residual_vis[:, :, 1] = (np.clip(1.0 - np.abs(norm - 0.5) * 2.0, 0.0, 1.0) * 255).astype(np.uint8)
    residual_vis[~water_mask] = [0, 0, 0]
    Image.fromarray(residual_vis, mode="RGB").save(residual_vis_path)

    vertex_count = write_binary_ply(ply_path, rgb, height_after, valid_after, input_summary)
    save_review_sheet(
        review_path,
        rgb=rgb,
        water_mask=water_mask,
        top_right_invalidated=top_right_invalidated,
        residual=residual,
        height=height_after,
        invalid=invalid_after,
    )

    water_heights = height_after[water_mask & np.isfinite(height_after)]
    residual_vals = residual[water_mask]
    inv_y, inv_x = np.nonzero(top_right_invalidated)
    top_right_bbox = None
    if inv_x.size:
        top_right_bbox = [int(inv_x.min()), int(inv_y.min()), int(inv_x.max() + 1), int(inv_y.max() + 1)]
    summary = {
        "role": "stage3_initial_input_single_window_mainline",
        "window": input_summary["window"],
        "method": (
            "Use the selected RiverSAM3 close-r07 water mask. Set all selected water pixels valid at "
            "3.1m plus a small zero-mean RGB-derived residual from smoothed luminance, saturation, "
            "and luminance-gradient terms. Then invalidate the connected valid component reachable "
            "from the top-right corner, because that patch is also generated late-stage content."
        ),
        "inputs": {
            "rgb": str(args.rgb.resolve()),
            "height_prior": str(args.height.resolve()),
            "water_mask": str(args.water_mask.resolve()),
            "input_summary": str(args.input_summary.resolve()),
        },
        "settings": {
            "base_height_m": float(args.base_height_m),
            "residual_amp_m": float(args.residual_amp_m),
            "residual_terms": "0.60 smoothed luminance + 0.25 smoothed saturation + 0.15 smoothed luminance-gradient; normalized in mask and clamped.",
        },
        "stats": {
            "crop_size_wh": [int(rgb.shape[1]), int(rgb.shape[0])],
            "water_mask_pixels": int(water_mask.sum()),
            "top_right_bfs_invalidated_pixels": int(top_right_invalidated.sum()),
            "top_right_bfs_invalidated_bbox_xyxy": top_right_bbox,
            "valid_pixels_before": int(valid_before.sum()),
            "invalid_pixels_before": int((~valid_before).sum()),
            "valid_pixels_after": int(valid_after.sum()),
            "invalid_pixels_after": int(invalid_after.sum()),
            "newly_valid_water_pixels": int(newly_valid.sum()),
            "changed_water_pixels": int(changed.sum()),
            "water_height_min_m": float(water_heights.min()) if water_heights.size else None,
            "water_height_max_m": float(water_heights.max()) if water_heights.size else None,
            "water_height_mean_m": float(water_heights.mean()) if water_heights.size else None,
            "water_height_std_m": float(water_heights.std()) if water_heights.size else None,
            "water_residual_min_m": float(residual_vals.min()) if residual_vals.size else None,
            "water_residual_max_m": float(residual_vals.max()) if residual_vals.size else None,
            "water_residual_mean_m": float(residual_vals.mean()) if residual_vals.size else None,
            "water_residual_std_m": float(residual_vals.std()) if residual_vals.size else None,
            "point_cloud_vertices": vertex_count,
        },
        "outputs": {
            "rgb": str(rgb_path),
            "height_npy": str(height_path),
            "height_invalid_mask": str(invalid_path),
            "height_valid_mask": str(valid_path),
            "water_mask": str(water_mask_path),
            "water_rgb_residual_npy": str(residual_path),
            "water_rgb_residual_vis": str(residual_vis_path),
            "height_vis": str(height_vis_path),
            "water_height_changed_mask": str(changed_path),
            "water_newly_valid_mask": str(newly_valid_path),
            "top_right_bfs_invalidated_mask": str(top_right_invalidated_path),
            "water_mask_overlay": str(overlay_path),
            "remaining_invalid_overlay": str(invalid_overlay_path),
            "point_cloud_ply": str(ply_path),
            "review_sheet": str(review_path),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    current_manifest = out_dir.parent / "initial_input_current.json"
    current_manifest.write_text(
        json.dumps(
            {
                "city": "birmingham",
                "stage": "stage3",
                "current_initial_input": str((out_dir / "summary.json").resolve()),
                "output_dir": str(out_dir.resolve()),
                "window_index": int(input_summary["window"]["window_index"]),
                "rgb": summary["outputs"]["rgb"],
                "height_npy": summary["outputs"]["height_npy"],
                "height_invalid_mask": summary["outputs"]["height_invalid_mask"],
                "water_mask": summary["outputs"]["water_mask"],
                "point_cloud_ply": summary["outputs"]["point_cloud_ply"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary["stats"], ensure_ascii=False, indent=2))
    print(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
