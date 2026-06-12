#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData
from scipy.spatial import cKDTree


ROOT = Path("/data/data_jyz/uav/generation_workspace")
BASE = ROOT / "outputs/birmingham/stage3/07_win0356_overlay_on_sensaturban_raw_v1"
RAW_PLY = BASE / "sensaturban_raw_crop_world_rgb_binary.ply"
CURRENT_PLY = BASE / "current_dense_crop_world_rgb_binary.ply"
OUT = ROOT / "outputs/birmingham/stage3/08_overlay_pointcloud_density_only_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prune current generated points by pure 3D local density in the merged overlay point cloud, then rebuild overlay."
    )
    parser.add_argument("--raw-ply", type=Path, default=RAW_PLY)
    parser.add_argument("--current-ply", type=Path, default=CURRENT_PLY)
    parser.add_argument("--outdir", type=Path, default=OUT)
    parser.add_argument("--density-radius-m", type=float, default=0.45)
    parser.add_argument("--min-neighbors", type=int, default=24)
    parser.add_argument("--chunk-size", type=int, default=50000)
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


def read_binary_xyzrgb_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ply = PlyData.read(str(path), mmap=True)
    v = ply["vertex"].data
    points = np.stack(
        [
            np.asarray(v["x"], dtype=np.float32),
            np.asarray(v["y"], dtype=np.float32),
            np.asarray(v["z"], dtype=np.float32),
        ],
        axis=1,
    )
    colors = np.stack(
        [
            np.asarray(v["red"], dtype=np.uint8),
            np.asarray(v["green"], dtype=np.uint8),
            np.asarray(v["blue"], dtype=np.uint8),
        ],
        axis=1,
    )
    return points, colors


def write_binary_xyzrgb_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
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
    dtype = np.dtype(
        [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    )
    packed = np.empty(len(points), dtype=dtype)
    packed["x"] = points[:, 0]
    packed["y"] = points[:, 1]
    packed["z"] = points[:, 2]
    packed["red"] = colors[:, 0]
    packed["green"] = colors[:, 1]
    packed["blue"] = colors[:, 2]
    with path.open("wb") as f:
        f.write(header)
        packed.tofile(f)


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


def zbuffer_render(colors: np.ndarray, keep: np.ndarray, px: np.ndarray, py: np.ndarray, depth: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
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


def render_point_sets(
    outdir: Path,
    render_sets: list[tuple[str, np.ndarray, np.ndarray]],
    width: int,
    height: int,
    fov_deg: float,
    views: list[tuple[float, float]],
) -> list[dict]:
    all_points = np.concatenate([pts for _, pts, _ in render_sets], axis=0)
    bounds_min = all_points.min(axis=0)
    bounds_max = all_points.max(axis=0)
    center = (bounds_min + bounds_max) * 0.5
    extents = bounds_max - bounds_min
    target = center.copy()
    target[2] = center[2] - 0.05 * extents[2]
    radius = 0.883 * max(extents[0], extents[1]) * 0.5
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    records = []
    for azimuth_deg, elevation_deg in views:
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
            keep, px, py, depth = project_points(pts, eye, target, up, width, height, fov_deg)
            rgb, mask = zbuffer_render(cols, keep, px, py, depth, width, height)
            stem = f"view_az{int(azimuth_deg):03d}_e{int(elevation_deg):02d}_{tag}"
            rgb_path = outdir / f"{stem}_rgb.png"
            mask_path = outdir / f"{stem}_mask.png"
            Image.fromarray(rgb).save(rgb_path)
            Image.fromarray(mask).save(mask_path)
            per_view[f"{tag}_rgb"] = str(rgb_path)
            per_view[f"{tag}_mask"] = str(mask_path)
        records.append(per_view)
    return records


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    raw_pts, raw_cols = read_binary_xyzrgb_ply(args.raw_ply)
    current_pts, current_cols = read_binary_xyzrgb_ply(args.current_ply)
    merged_pts = np.concatenate([raw_pts, current_pts], axis=0)

    tree = cKDTree(merged_pts.astype(np.float64, copy=False))
    counts = np.zeros(current_pts.shape[0], dtype=np.int32)
    for start in range(0, current_pts.shape[0], int(args.chunk_size)):
        end = min(start + int(args.chunk_size), current_pts.shape[0])
        counts[start:end] = tree.query_ball_point(
            current_pts[start:end].astype(np.float64, copy=False),
            r=float(args.density_radius_m),
            return_length=True,
            workers=-1,
        )
    keep_current = counts >= int(args.min_neighbors)

    pruned_current_pts = current_pts[keep_current]
    pruned_current_cols = current_cols[keep_current]
    overlay_pts = np.concatenate([raw_pts, pruned_current_pts], axis=0)
    overlay_cols = np.concatenate([raw_cols, pruned_current_cols], axis=0)

    raw_out = args.outdir / "sensaturban_raw_crop_world_rgb_binary.ply"
    current_out = args.outdir / "current_dense_crop_world_rgb_binary.ply"
    current_pruned_out = args.outdir / "current_dense_crop_pruned_world_rgb_binary.ply"
    overlay_out = args.outdir / "sensaturban_raw_plus_current_overlay_pruned_world_rgb_binary.ply"
    write_binary_xyzrgb_ply(raw_out, raw_pts, raw_cols)
    write_binary_xyzrgb_ply(current_out, current_pts, current_cols)
    write_binary_xyzrgb_ply(current_pruned_out, pruned_current_pts, pruned_current_cols)
    write_binary_xyzrgb_ply(overlay_out, overlay_pts, overlay_cols)

    views = render_point_sets(
        args.outdir,
        [
            ("raw", raw_pts, raw_cols),
            ("current", current_pts, current_cols),
            ("overlay_pruned", overlay_pts, overlay_cols),
        ],
        width=int(args.width),
        height=int(args.height),
        fov_deg=float(args.fov_deg),
        views=parse_views(args.views),
    )

    removed = int(current_pts.shape[0] - pruned_current_pts.shape[0])
    summary = {
        "role": "overlay_pointcloud_density_only",
        "inputs": {
            "raw_ply": str(args.raw_ply),
            "current_ply": str(args.current_ply),
        },
        "algorithm": {
            "name": "keep_raw_fixed__prune_current_by_merged_xyz_density_only",
            "steps": [
                "Keep all raw SensatUrban points unchanged.",
                "For each current point, count exact xyz neighbors in merged(raw+current).",
                "Keep current points whose merged xyz neighborhood count exceeds the density threshold.",
                "Rebuild overlay as raw + kept current points.",
            ],
            "density_radius_m": float(args.density_radius_m),
            "min_neighbors": int(args.min_neighbors),
            "neighbor_count_quantiles": {
                "p01": float(np.percentile(counts, 1)),
                "p50": float(np.percentile(counts, 50)),
                "p90": float(np.percentile(counts, 90)),
                "p99": float(np.percentile(counts, 99)),
                "max": int(np.max(counts)),
            },
        },
        "counts": {
            "raw_points_kept": int(raw_pts.shape[0]),
            "current_points_input": int(current_pts.shape[0]),
            "current_points_kept": int(pruned_current_pts.shape[0]),
            "current_points_removed": removed,
            "current_removed_ratio": float(removed / max(1, current_pts.shape[0])),
            "overlay_points_input": int(raw_pts.shape[0] + current_pts.shape[0]),
            "overlay_points_kept": int(overlay_pts.shape[0]),
            "overlay_points_removed": removed,
        },
        "outputs": {
            "raw_ply_copy": str(raw_out),
            "current_ply_copy": str(current_out),
            "current_pruned_ply": str(current_pruned_out),
            "overlay_pruned_ply": str(overlay_out),
        },
        "views": views,
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
