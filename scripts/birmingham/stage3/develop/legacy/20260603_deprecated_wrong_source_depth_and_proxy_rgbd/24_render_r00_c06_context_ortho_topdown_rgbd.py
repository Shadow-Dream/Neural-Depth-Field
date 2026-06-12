#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData


ROOT = Path("/data/data_jyz/uav/generation_workspace")
EXTRACT_SUMMARY = ROOT / "outputs/birmingham/stage3/develop/20260603_r00_c06_context_2048_pruned_overlay_extract_v1/summary.json"
DEFAULT_OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260603_r00_c06_context_ortho_topdown_rgbd_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render a develop-only orthographic top-down RGB-D product for the extracted "
            "r00_c06 2048x2048 context point cloud."
        )
    )
    parser.add_argument("--extract-summary", type=Path, default=EXTRACT_SUMMARY)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--render-source", choices=["overlay", "raw", "generated"], default="overlay")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_ply_arrays(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ply = PlyData.read(str(path), mmap=True)
    vertex = ply["vertex"].data
    points = np.stack(
        [
            np.asarray(vertex["x"], dtype=np.float32),
            np.asarray(vertex["y"], dtype=np.float32),
            np.asarray(vertex["z"], dtype=np.float32),
        ],
        axis=1,
    )
    colors = np.stack(
        [
            np.asarray(vertex["red"], dtype=np.uint8),
            np.asarray(vertex["green"], dtype=np.uint8),
            np.asarray(vertex["blue"], dtype=np.uint8),
        ],
        axis=1,
    )
    return points, colors


def encode_depth_u8(depth_m: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros(depth_m.shape, dtype=np.uint8)
    valid = mask > 0
    if not np.any(valid):
        return out
    lo = float(depth_m[valid].min())
    hi = float(depth_m[valid].max())
    if hi <= lo + 1.0e-6:
        out[valid] = 255
        return out
    norm = 1.0 - ((depth_m[valid] - lo) / (hi - lo))
    out[valid] = np.clip(norm * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    extract = load_json(args.extract_summary)
    outputs = extract["outputs"]
    bbox = extract["selection"]["context_world_xy_edges"]
    pixel_xyxy = extract["selection"]["context_pixel_xyxy"]
    width = int(pixel_xyxy[2] - pixel_xyxy[0])
    height = int(pixel_xyxy[3] - pixel_xyxy[1])
    world_x_min = float(bbox["world_x_min_edge"])
    world_x_max = float(bbox["world_x_max_edge"])
    world_y_min = float(bbox["world_y_min_edge"])
    world_y_max = float(bbox["world_y_max_edge"])
    pixel_size_x = (world_x_max - world_x_min) / float(width)
    pixel_size_y = (world_y_max - world_y_min) / float(height)

    ply_path = Path(outputs[f"{args.render_source}_ply"])
    points, colors = load_ply_arrays(ply_path)

    cols = np.floor((points[:, 0] - world_x_min) / pixel_size_x).astype(np.int64)
    rows = np.floor((world_y_max - points[:, 1]) / pixel_size_y).astype(np.int64)
    inside = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    points = points[inside]
    colors = colors[inside]
    cols = cols[inside]
    rows = rows[inside]

    lin = rows * width + cols
    order = np.lexsort((lin, points[:, 2]))
    lin_sorted = lin[order]
    pts_sorted = points[order]
    cols_sorted = colors[order]

    unique_lin, first_idx = np.unique(lin_sorted, return_index=True)
    top_idx = np.empty_like(first_idx)
    top_idx[:-1] = first_idx[1:] - 1
    top_idx[-1] = len(lin_sorted) - 1

    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    depth_m = np.zeros((height, width), dtype=np.float32)
    mask = np.zeros((height, width), dtype=np.uint8)

    top_lin = lin_sorted[top_idx]
    top_points = pts_sorted[top_idx]
    top_colors = cols_sorted[top_idx]
    rr = top_lin // width
    cc = top_lin % width
    rgb[rr, cc] = top_colors
    depth_m[rr, cc] = top_points[:, 2]
    mask[rr, cc] = 255

    rgb_path = args.outdir / f"{args.render_source}_rgb.png"
    depth_npy_path = args.outdir / f"{args.render_source}_depth_m.npy"
    depth_png_path = args.outdir / f"{args.render_source}_depth.png"
    mask_path = args.outdir / f"{args.render_source}_mask.png"
    Image.fromarray(rgb).save(rgb_path)
    np.save(depth_npy_path, depth_m.astype(np.float32))
    Image.fromarray(encode_depth_u8(depth_m, mask)).save(depth_png_path)
    Image.fromarray(mask).save(mask_path)

    valid = mask > 0
    summary = {
        "role": "r00_c06_context_ortho_topdown_rgbd",
        "develop_only": True,
        "do_not_use_as_default": True,
        "inputs": {
            "extract_summary": str(args.extract_summary),
            "render_source": args.render_source,
            "source_ply": str(ply_path),
        },
        "projection": {
            "type": "orthographic_topdown",
            "image_size_wh": [width, height],
            "context_pixel_xyxy": pixel_xyxy,
            "context_world_xy_edges": bbox,
            "pixel_size_xy_m": [pixel_size_x, pixel_size_y],
            "depth_semantics": "top_visible_surface_elevation_m",
        },
        "counts": {
            "input_points": int(len(points)),
            "written_pixels": int(valid.sum()),
            "coverage_ratio": float(valid.mean()),
        },
        "depth_range_m": {
            "min": float(depth_m[valid].min()) if np.any(valid) else None,
            "max": float(depth_m[valid].max()) if np.any(valid) else None,
        },
        "outputs": {
            "rgb_png": str(rgb_path),
            "depth_npy": str(depth_npy_path),
            "depth_png": str(depth_png_path),
            "mask_png": str(mask_path),
        },
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
