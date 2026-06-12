#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


Image.MAX_IMAGE_PIXELS = None

WORKSPACE = Path("/file/share/data_jyz/uav/generation_workspace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply Stage 1 water base height plus material residual to one Stage 3 river crop."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--base-height-m", type=float, default=3.1)
    parser.add_argument(
        "--river-mask-name",
        default="win0021_river_mask_hole_filled.png",
        help="River mask inside input-dir; nonzero pixels receive the water height.",
    )
    parser.add_argument(
        "--height-name",
        default="win0021_height_depth_crop_stage2_01.npy",
        help="Input height/depth NPY inside input-dir.",
    )
    parser.add_argument(
        "--rgb-name",
        default="win0021_rgb_crop_from_latest_stage2.png",
        help="Input RGB crop inside input-dir.",
    )
    parser.add_argument(
        "--stage1-residual",
        type=Path,
        default=WORKSPACE
        / "outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1/height/stage1_water_height_residual_m.npy",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def save_mask(path: Path, mask: np.ndarray) -> None:
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)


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


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    out[mask] = out[mask] * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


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


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    outdir = args.outdir.resolve()
    if outdir.exists() and any(outdir.iterdir()) and not args.force:
        raise SystemExit(f"refusing to overwrite non-empty outdir without --force: {outdir}")
    outdir.mkdir(parents=True, exist_ok=True)

    input_summary = json.loads((input_dir / "summary.json").read_text(encoding="utf-8"))
    win = input_summary["window"]
    x0, y0, x1, y1 = [int(win[k]) for k in ("x0", "y0", "x1", "y1")]

    rgb = np.asarray(Image.open(input_dir / args.rgb_name).convert("RGB")).copy()
    height_before = np.load(input_dir / args.height_name).astype(np.float32)
    river_mask = np.asarray(Image.open(input_dir / args.river_mask_name).convert("L")) > 127
    residual_full = np.load(args.stage1_residual, mmap_mode="r")
    residual = np.asarray(residual_full[y0:y1, x0:x1], dtype=np.float32)

    if height_before.shape != river_mask.shape:
        raise ValueError(f"shape mismatch: height={height_before.shape} river={river_mask.shape}")
    if residual.shape != height_before.shape:
        raise ValueError(f"shape mismatch: residual={residual.shape} height={height_before.shape}")

    height_after = height_before.copy()
    delta = np.zeros_like(height_after, dtype=np.float32)
    delta[river_mask] = residual[river_mask]
    height_after[river_mask] = np.float32(args.base_height_m) + delta[river_mask]
    valid_after = np.isfinite(height_after) & (height_after > 1.0e-6)
    newly_valid = valid_after & ~(np.isfinite(height_before) & (height_before > 1.0e-6))
    changed = np.isfinite(height_after) & (
        (~np.isfinite(height_before)) | (np.abs(height_after - height_before) > 1.0e-6)
    )

    stem = f"win{int(win['window_index']):04d}"
    height_after_path = outdir / f"{stem}_height_after_river_3p1m_residual.npy"
    delta_path = outdir / f"{stem}_river_height_delta_m.npy"
    height_vis_path = outdir / f"{stem}_height_after_river_3p1m_residual_vis.png"
    changed_path = outdir / f"{stem}_river_height_changed_mask.png"
    newly_valid_path = outdir / f"{stem}_river_newly_valid_mask.png"
    overlay_path = outdir / f"{stem}_rgb_river_height_changed_overlay.png"
    ply_path = outdir / f"{stem}_height_after_river_point_cloud_world_rgb_binary.ply"

    np.save(height_after_path, height_after.astype(np.float32))
    np.save(delta_path, delta.astype(np.float32))
    Image.fromarray(colorize_height(height_after, valid_after), mode="RGB").save(height_vis_path)
    save_mask(changed_path, changed)
    save_mask(newly_valid_path, newly_valid)
    Image.fromarray(overlay_mask(rgb, changed, (0, 255, 255), 0.55), mode="RGB").save(overlay_path)
    vertex_count = write_binary_ply(ply_path, rgb, height_after, valid_after, input_summary)

    river_vals = height_after[river_mask]
    delta_vals = delta[river_mask]
    summary = {
        "input_summary": str((input_dir / "summary.json").resolve()),
        "window": win,
        "method": (
            "Set river_mask_hole_filled pixels to base 3.1m plus Stage 1 water material residual. "
            "The residual is the saved material-synchronized height delta from Stage 1."
        ),
        "base_height_m": float(args.base_height_m),
        "stage1_residual_source": str(args.stage1_residual.resolve()),
        "stats": {
            "river_pixels": int(river_mask.sum()),
            "changed_pixels": int(changed.sum()),
            "newly_valid_pixels": int(newly_valid.sum()),
            "valid_pixels_before": int((np.isfinite(height_before) & (height_before > 1.0e-6)).sum()),
            "valid_pixels_after": int(valid_after.sum()),
            "river_height_min_m": float(river_vals.min()) if river_vals.size else None,
            "river_height_max_m": float(river_vals.max()) if river_vals.size else None,
            "river_height_mean_m": float(river_vals.mean()) if river_vals.size else None,
            "river_delta_min_m": float(delta_vals.min()) if delta_vals.size else None,
            "river_delta_max_m": float(delta_vals.max()) if delta_vals.size else None,
            "river_delta_mean_m": float(delta_vals.mean()) if delta_vals.size else None,
            "river_delta_std_m": float(delta_vals.std()) if delta_vals.size else None,
            "point_cloud_vertices": vertex_count,
        },
        "outputs": {
            "height_after_npy": str(height_after_path),
            "river_delta_npy": str(delta_path),
            "height_after_vis": str(height_vis_path),
            "river_height_changed_mask": str(changed_path),
            "river_newly_valid_mask": str(newly_valid_path),
            "rgb_river_height_changed_overlay": str(overlay_path),
            "point_cloud_ply": str(ply_path),
        },
    }
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
