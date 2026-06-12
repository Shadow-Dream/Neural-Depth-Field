#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData


ROOT = Path("/data/data_jyz/uav/generation_workspace")
CURRENT_PLY = ROOT / "outputs/birmingham/stage3/06_stage2_window_pointcloud_multiview_dense_v1/win0356/win0356_rgb_pointcloud_world_rgb_binary.ply"
SENSAT_TRAIN = Path("/data/data_jyz/uav/SensatUrban/ply/train")
OUT = ROOT / "outputs/birmingham/stage3/07_win0356_overlay_on_sensaturban_raw_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overlay current win0356 RGB point cloud onto the original SensatUrban Birmingham raw PLY crop.")
    parser.add_argument("--current-ply", type=Path, default=CURRENT_PLY)
    parser.add_argument("--sensat-train-dir", type=Path, default=SENSAT_TRAIN)
    parser.add_argument("--outdir", type=Path, default=OUT)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--fov-deg", type=float, default=60.0)
    parser.add_argument("--views", nargs="+", default=["0,60", "45,60", "90,60", "135,60"])
    return parser.parse_args()


def parse_views(specs: list[str]) -> list[tuple[float, float]]:
    out = []
    for spec in specs:
        az, el = spec.split(",", 1)
        out.append((float(az), float(el)))
    return out


def read_xyzrgb(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ply = PlyData.read(str(path), mmap=True)
    v = ply["vertex"].data
    pts = np.stack(
        [
            np.asarray(v["x"], dtype=np.float32),
            np.asarray(v["y"], dtype=np.float32),
            np.asarray(v["z"], dtype=np.float32),
        ],
        axis=1,
    )
    cols = np.stack(
        [
            np.asarray(v["red"], dtype=np.uint8),
            np.asarray(v["green"], dtype=np.uint8),
            np.asarray(v["blue"], dtype=np.uint8),
        ],
        axis=1,
    )
    return pts, cols


def safe_unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n <= 1e-8:
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)
    return (v / n).astype(np.float32)


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    fwd = safe_unit(target - eye)
    right = safe_unit(np.cross(fwd, up))
    true_up = np.cross(right, fwd).astype(np.float32)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = right
    m[1, :3] = true_up
    m[2, :3] = -fwd
    m[0, 3] = -float(np.dot(right, eye))
    m[1, 3] = -float(np.dot(true_up, eye))
    m[2, 3] = float(np.dot(fwd, eye))
    return m


def perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def project_points(points: np.ndarray, eye: np.ndarray, target: np.ndarray, up: np.ndarray, width: int, height: int, fovy_deg: float):
    view = look_at(eye, target, up)
    proj = perspective(fovy_deg, width / float(height), 0.1, 5000.0)
    vh = np.concatenate([points, np.ones((len(points), 1), dtype=np.float32)], axis=1)
    cam = (view @ vh.T).T[:, :3]
    clip = (proj @ (view @ vh.T)).T
    w_clip = clip[:, 3]
    valid = w_clip > 1e-6
    ndc = np.zeros((len(points), 3), dtype=np.float32)
    ndc[valid] = clip[valid, :3] / w_clip[valid, None]
    valid &= (ndc[:, 0] >= -1.0) & (ndc[:, 0] <= 1.0) & (ndc[:, 1] >= -1.0) & (ndc[:, 1] <= 1.0)
    depth = (-cam[:, 2]).astype(np.float32)
    valid &= depth > 0.0
    px = ((ndc[:, 0] + 1.0) * 0.5 * (width - 1)).astype(np.int32)
    py = ((1.0 - (ndc[:, 1] + 1.0) * 0.5) * (height - 1)).astype(np.int32)
    return valid, px, py, depth


def zbuffer_render(colors: np.ndarray, keep: np.ndarray, px: np.ndarray, py: np.ndarray, depth: np.ndarray, width: int, height: int):
    order = np.flatnonzero(keep)
    order = order[np.argsort(depth[order])[::-1]]
    rgb = np.full((height, width, 3), 255, dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)
    for i in order:
        x = px[i]
        y = py[i]
        if x < 0 or x >= width or y < 0 or y >= height:
            continue
        rgb[y, x] = colors[i]
        mask[y, x] = 255
    return rgb, mask


def write_xyzrgb(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    dtype = np.dtype(
        [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    )
    vertex = np.empty(len(points), dtype=dtype)
    vertex["x"] = points[:, 0]
    vertex["y"] = points[:, 1]
    vertex["z"] = points[:, 2]
    vertex["red"] = colors[:, 0]
    vertex["green"] = colors[:, 1]
    vertex["blue"] = colors[:, 2]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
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
        vertex.tofile(f)


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    current_pts, current_cols = read_xyzrgb(args.current_ply)
    xmin, xmax = float(current_pts[:, 0].min()), float(current_pts[:, 0].max())
    ymin, ymax = float(current_pts[:, 1].min()), float(current_pts[:, 1].max())

    raw_pts_list = []
    raw_cols_list = []
    used_blocks = []
    for ply_path in sorted(args.sensat_train_dir.glob("birmingham_block_*.ply")):
        pts, cols = read_xyzrgb(ply_path)
        keep = (
            (pts[:, 0] >= xmin)
            & (pts[:, 0] <= xmax)
            & (pts[:, 1] >= ymin)
            & (pts[:, 1] <= ymax)
        )
        if keep.any():
            raw_pts_list.append(pts[keep])
            raw_cols_list.append(cols[keep])
            used_blocks.append(str(ply_path))

    if not raw_pts_list:
        raise RuntimeError("No raw SensatUrban points overlapped the current point cloud bbox.")

    raw_pts = np.concatenate(raw_pts_list, axis=0)
    raw_cols = np.concatenate(raw_cols_list, axis=0)
    overlay_pts = np.concatenate([raw_pts, current_pts], axis=0)
    overlay_cols = np.concatenate([raw_cols, current_cols], axis=0)

    raw_ply = args.outdir / "sensaturban_raw_crop_world_rgb_binary.ply"
    current_ply = args.outdir / "current_dense_crop_world_rgb_binary.ply"
    overlay_ply = args.outdir / "sensaturban_raw_plus_current_overlay_world_rgb_binary.ply"
    write_xyzrgb(raw_ply, raw_pts, raw_cols)
    write_xyzrgb(current_ply, current_pts, current_cols)
    write_xyzrgb(overlay_ply, overlay_pts, overlay_cols)

    bounds_min = overlay_pts.min(axis=0)
    bounds_max = overlay_pts.max(axis=0)
    center = (bounds_min + bounds_max) * 0.5
    extents = bounds_max - bounds_min
    target = center.copy()
    target[2] = center[2] - 0.05 * extents[2]
    radius = 0.883 * max(extents[0], extents[1]) * 0.5
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    render_sets = [
        ("raw", raw_pts, raw_cols),
        ("current", current_pts, current_cols),
        ("overlay", overlay_pts, overlay_cols),
    ]
    view_records = []
    for azimuth_deg, elevation_deg in parse_views(args.views):
        az = math.radians(azimuth_deg)
        el = math.radians(elevation_deg)
        eye = np.array(
            [
                target[0] + radius * math.cos(az),
                target[1] + radius * math.sin(az),
                target[2] + radius * math.tan(el),
            ],
            dtype=np.float32,
        )
        per_view = {"azimuth_deg": azimuth_deg, "elevation_deg": elevation_deg}
        for tag, pts, cols in render_sets:
            keep, px, py, depth = project_points(pts, eye, target, up, args.width, args.height, args.fov_deg)
            rgb, mask = zbuffer_render(cols, keep, px, py, depth, args.width, args.height)
            stem = f"view_az{int(azimuth_deg):03d}_e{int(elevation_deg):02d}_{tag}"
            rgb_path = args.outdir / f"{stem}_rgb.png"
            mask_path = args.outdir / f"{stem}_mask.png"
            Image.fromarray(rgb).save(rgb_path)
            Image.fromarray(mask).save(mask_path)
            per_view[f"{tag}_rgb"] = str(rgb_path)
            per_view[f"{tag}_mask"] = str(mask_path)
        view_records.append(per_view)

    summary = {
        "role": "overlay_current_ply_onto_sensaturban_raw",
        "current_ply": str(args.current_ply),
        "sensaturban_train_dir": str(args.sensat_train_dir),
        "used_raw_blocks": used_blocks,
        "bbox_xy": [xmin, xmax, ymin, ymax],
        "counts": {
            "raw_crop_points": int(len(raw_pts)),
            "current_points": int(len(current_pts)),
            "overlay_points": int(len(overlay_pts)),
        },
        "outputs": {
            "raw_crop_ply": str(raw_ply),
            "current_ply_copy": str(current_ply),
            "overlay_ply": str(overlay_ply),
        },
        "views": view_records,
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
