#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path("/data/data_jyz/uav/generation_workspace")
INITIAL_SUMMARY = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/01_initial_input_win0356_v1/summary.json"
SUPERRES_CURRENT = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/manifests/superres_current.json"
CURRENT_DEPTH = ROOT / "outputs/birmingham/stage3/70_win0356_blank_canvas_center_writeback_v1/height/win0356_blank_canvas_center_writeback_height_4096.npy"
OUT = ROOT / "outputs/birmingham/stage3/71_win0356_current_rgb_depth_pointcloud_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the current win0356 4K RGB + 4K depth as a world-coordinate RGB point cloud.")
    parser.add_argument("--initial-summary", type=Path, default=INITIAL_SUMMARY)
    parser.add_argument("--superres-current", type=Path, default=SUPERRES_CURRENT)
    parser.add_argument("--depth", type=Path, default=CURRENT_DEPTH)
    parser.add_argument("--outdir", type=Path, default=OUT)
    parser.add_argument("--chunk-rows", type=int, default=128)
    return parser.parse_args()


def normalize_shared_path(path: str | Path) -> Path:
    text = str(path)
    prefix = "/file/share/data_jyz/uav/generation_workspace"
    if text.startswith(prefix):
        text = str(ROOT) + text[len(prefix) :]
    return Path(text)


def write_binary_ply_stream(
    path: Path,
    rgb: np.ndarray,
    height: np.ndarray,
    valid: np.ndarray,
    *,
    win_x0: float,
    win_y0: float,
    global_left: float,
    global_top: float,
    off_x: float,
    off_y: float,
    pixel_size_m: float,
    chunk_rows: int,
) -> int:
    h, w = height.shape
    superres_factor = 4.0
    pixel_size_4k_m = pixel_size_m / superres_factor
    vertex_count = int(valid.sum())
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {vertex_count}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")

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

    with path.open("wb") as f:
        f.write(header)
        for row0 in range(0, h, chunk_rows):
            row1 = min(row0 + chunk_rows, h)
            valid_chunk = valid[row0:row1]
            if not valid_chunk.any():
                continue
            ys_local, xs = np.nonzero(valid_chunk)
            ys = ys_local + row0
            world_x = global_left + (win_x0 - off_x) * pixel_size_m + (xs.astype(np.float32) + 0.5) * pixel_size_4k_m
            world_y = global_top - (win_y0 - off_y) * pixel_size_m - (ys.astype(np.float32) + 0.5) * pixel_size_4k_m
            world_z = height[ys, xs].astype(np.float32)
            colors = rgb[ys, xs]
            vertex = np.empty(len(xs), dtype=dtype)
            vertex["x"] = world_x.astype(np.float32)
            vertex["y"] = world_y.astype(np.float32)
            vertex["z"] = world_z
            vertex["red"] = colors[:, 0]
            vertex["green"] = colors[:, 1]
            vertex["blue"] = colors[:, 2]
            vertex.tofile(f)
    return vertex_count


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    initial = json.loads(args.initial_summary.read_text(encoding="utf-8"))
    superres = json.loads(args.superres_current.read_text(encoding="utf-8"))
    rgb_path = normalize_shared_path(superres["rgb_4096_nb2"])
    depth_path = args.depth.resolve()

    rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
    height = np.load(depth_path).astype(np.float32)
    if rgb.shape[:2] != height.shape:
        raise ValueError(f"RGB/depth shape mismatch: rgb={rgb.shape[:2]} depth={height.shape}")

    valid = np.isfinite(height) & (height > 1.0e-6)
    coord = initial["coordinate_system"]
    win = initial["window"]
    pixel_size_m = float(coord["pixel_size_m"])
    global_left, global_top = [float(v) for v in coord["global_top_left_xy"]]
    off_x, off_y = [float(v) for v in coord["original_canvas_offset_xy"]]
    win_x0 = float(win["x0"])
    win_y0 = float(win["y0"])

    ply_path = args.outdir / "win0356_current_rgb_depth_world_rgb_binary.ply"
    vertex_count = write_binary_ply_stream(
        ply_path,
        rgb,
        height,
        valid,
        win_x0=win_x0,
        win_y0=win_y0,
        global_left=global_left,
        global_top=global_top,
        off_x=off_x,
        off_y=off_y,
        pixel_size_m=pixel_size_m,
        chunk_rows=int(args.chunk_rows),
    )

    vals = height[valid]
    summary = {
        "role": "win0356_current_rgb_depth_pointcloud",
        "rgb_4096": str(rgb_path),
        "depth_4096": str(depth_path),
        "point_cloud_ply": str(ply_path),
        "window_xyxy": [int(win["x0"]), int(win["y0"]), int(win["x1"]), int(win["y1"])],
        "coordinate_system": {
            "pixel_size_m_original": pixel_size_m,
            "pixel_size_m_4k": pixel_size_m / 4.0,
            "global_top_left_xy": [global_left, global_top],
            "original_canvas_offset_xy": [off_x, off_y],
            "mapping": "x = global_left + (win_x0 - off_x) * pixel_size_m + (x_4k + 0.5) * pixel_size_m_4k; y = global_top - (win_y0 - off_y) * pixel_size_m - (y_4k + 0.5) * pixel_size_m_4k; z = height_m",
        },
        "stats": {
            "image_shape_hw": list(height.shape),
            "valid_pixels": vertex_count,
            "invalid_pixels": int((~valid).sum()),
            "valid_ratio": float(valid.mean()),
            "height_min_m": float(vals.min()) if vals.size else None,
            "height_max_m": float(vals.max()) if vals.size else None,
            "height_p01_m": float(np.percentile(vals, 1)) if vals.size else None,
            "height_p50_m": float(np.percentile(vals, 50)) if vals.size else None,
            "height_p99_m": float(np.percentile(vals, 99)) if vals.size else None,
        },
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
