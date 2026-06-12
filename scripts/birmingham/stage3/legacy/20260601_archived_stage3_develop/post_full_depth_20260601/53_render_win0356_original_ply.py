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
INITIAL_SUMMARY = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/01_initial_input_win0356_v1/summary.json"
OUT = ROOT / "outputs/birmingham/stage3/88_win0356_original_ply_render_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render the original win0356 PLY directly with no culling.")
    parser.add_argument("--summary", type=Path, default=INITIAL_SUMMARY)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--fov-deg", type=float, default=60.0)
    parser.add_argument("--azimuth-deg", type=float, default=0.0)
    parser.add_argument("--elevation-deg", type=float, default=60.0)
    parser.add_argument("--outdir", type=Path, default=OUT)
    return parser.parse_args()


def safe_unit(v: np.ndarray) -> np.ndarray:
    if v.ndim == 1:
        n = float(np.linalg.norm(v))
        if not np.isfinite(n) or n <= 1e-8:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        return (v / n).astype(np.float32)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return (v / np.clip(n, 1e-8, None)).astype(np.float32)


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


def zbuffer_render(points: np.ndarray, colors: np.ndarray, keep: np.ndarray, px: np.ndarray, py: np.ndarray, depth: np.ndarray, width: int, height: int):
    order = np.flatnonzero(keep)
    order = order[np.argsort(depth[order])[::-1]]
    rgb = np.full((height, width, 3), 255, dtype=np.uint8)
    depth_img = np.zeros((height, width), dtype=np.float32)
    mask = np.zeros((height, width), dtype=np.uint8)
    for i in order:
        x = px[i]
        y = py[i]
        if x < 0 or x >= width or y < 0 or y >= height:
            continue
        rgb[y, x] = colors[i]
        depth_img[y, x] = depth[i]
        mask[y, x] = 255
    return rgb, depth_img, mask


def depth_to_u8(depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    valid = mask > 0
    out = np.zeros(depth.shape, dtype=np.uint8)
    if not valid.any():
        return out
    vals = depth[valid]
    near = float(np.percentile(vals, 1))
    far = float(np.percentile(vals, 99))
    if not np.isfinite(near) or not np.isfinite(far) or far <= near:
        near = float(vals.min())
        far = float(vals.max()) if float(vals.max()) > near else near + 1.0
    d = np.clip(depth, near, far)
    norm = np.zeros_like(depth, dtype=np.float32)
    norm[valid] = (far - d[valid]) / (far - near + 1e-6)
    out[valid] = np.clip(norm[valid] * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    ply_path = Path(summary["outputs"]["point_cloud_ply"])

    ply = PlyData.read(str(ply_path), mmap=True)
    v = ply["vertex"].data
    points = np.stack([np.asarray(v["x"], dtype=np.float32), np.asarray(v["y"], dtype=np.float32), np.asarray(v["z"], dtype=np.float32)], axis=1)
    colors = np.stack([np.asarray(v["red"], dtype=np.uint8), np.asarray(v["green"], dtype=np.uint8), np.asarray(v["blue"], dtype=np.uint8)], axis=1)

    bounds_min = points.min(axis=0)
    bounds_max = points.max(axis=0)
    center = (bounds_min + bounds_max) * 0.5
    extents = bounds_max - bounds_min
    target = center.copy()
    target[2] = center[2] - 0.05 * extents[2]
    horizontal_radius = 0.883 * max(extents[0], extents[1]) * 0.5
    az = math.radians(float(args.azimuth_deg))
    el = math.radians(float(args.elevation_deg))
    eye = np.array([
        target[0] + horizontal_radius * math.cos(az),
        target[1] + horizontal_radius * math.sin(az),
        target[2] + horizontal_radius * math.tan(el),
    ], dtype=np.float32)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    valid_proj, px, py, depth = project_points(points, eye, target, up, args.width, args.height, args.fov_deg)
    rgb, depth_img, mask = zbuffer_render(points, colors, valid_proj, px, py, depth, args.width, args.height)

    stem = f"view_az{int(args.azimuth_deg):03d}_e{int(args.elevation_deg):02d}_original_ply"
    Image.fromarray(rgb).save(args.outdir / f"{stem}_rgb.png")
    np.save(args.outdir / f"{stem}_depth.npy", depth_img.astype(np.float32))
    Image.fromarray(depth_to_u8(depth_img, mask)).save(args.outdir / f"{stem}_depth.png")
    Image.fromarray(mask).save(args.outdir / f"{stem}_mask.png")

    out = {
        "role": "win0356_original_ply_render",
        "ply": str(ply_path),
        "image_size": [int(args.width), int(args.height)],
        "fov_deg": float(args.fov_deg),
        "azimuth_deg": float(args.azimuth_deg),
        "elevation_deg": float(args.elevation_deg),
        "eye_world": eye.tolist(),
        "target_world": target.tolist(),
        "outputs": {
            "rgb": str(args.outdir / f"{stem}_rgb.png"),
            "depth": str(args.outdir / f"{stem}_depth.npy"),
            "depth_vis": str(args.outdir / f"{stem}_depth.png"),
            "mask": str(args.outdir / f"{stem}_mask.png"),
        },
    }
    (args.outdir / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
