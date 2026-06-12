#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path("/data/data_jyz/uav/generation_workspace")
INITIAL_CURRENT = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/manifests/initial_input_current.json"
SUPERRES_CURRENT = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/manifests/superres_current.json"
CURRENT_DEPTH = ROOT / "outputs/birmingham/stage3/70_win0356_blank_canvas_center_writeback_v1/height/win0356_blank_canvas_center_writeback_height_4096.npy"
OUT = ROOT / "outputs/birmingham/stage3/75_win0356_pointcloud_backfill_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill original win0356 point cloud with current dense 4K points inside invalid/water regions, then render one direct view.")
    parser.add_argument("--initial-current", type=Path, default=INITIAL_CURRENT)
    parser.add_argument("--superres-current", type=Path, default=SUPERRES_CURRENT)
    parser.add_argument("--current-depth", type=Path, default=CURRENT_DEPTH)
    parser.add_argument("--outdir", type=Path, default=OUT)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--fov-deg", type=float, default=60.0)
    parser.add_argument("--azimuth-deg", type=float, default=0.0)
    parser.add_argument("--elevation-deg", type=float, default=60.0)
    return parser.parse_args()


def normalize_shared_path(path: str | Path) -> Path:
    text = str(path)
    prefix = "/file/share/data_jyz/uav/generation_workspace"
    if text.startswith(prefix):
        text = str(ROOT) + text[len(prefix) :]
    return Path(text)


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
    valid = w_clip > 1.0e-6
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
    norm[valid] = (far - d[valid]) / (far - near + 1.0e-6)
    out[valid] = np.clip(norm[valid] * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def write_binary_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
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
    vertex = np.empty(len(points), dtype=dtype)
    vertex["x"] = points[:, 0].astype(np.float32)
    vertex["y"] = points[:, 1].astype(np.float32)
    vertex["z"] = points[:, 2].astype(np.float32)
    vertex["red"] = colors[:, 0]
    vertex["green"] = colors[:, 1]
    vertex["blue"] = colors[:, 2]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(vertex)}\n"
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


def grid_world_xyz(h: int, w: int, *, pixel_size_m: float, global_left: float, global_top: float, off_x: float, off_y: float, win_x0: float, win_y0: float):
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    world_x = global_left + (win_x0 - off_x) * pixel_size_m + (grid_x + 0.5) * pixel_size_m
    world_y = global_top - (win_y0 - off_y) * pixel_size_m - (grid_y + 0.5) * pixel_size_m
    return world_x, world_y


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    initial_current = json.loads(args.initial_current.read_text(encoding="utf-8"))
    initial_summary = json.loads(normalize_shared_path(initial_current["current_initial_input"]).read_text(encoding="utf-8"))
    superres = json.loads(args.superres_current.read_text(encoding="utf-8"))

    rgb_orig = np.asarray(Image.open(Path(initial_current["rgb"])).convert("RGB"), dtype=np.uint8)
    height_orig = np.load(initial_current["height_npy"]).astype(np.float32)
    invalid_orig = np.asarray(Image.open(Path(initial_current["height_invalid_mask"])).convert("L")) > 127
    water_orig = np.asarray(Image.open(Path(initial_current["water_mask"])).convert("L")) > 127

    rgb_4k_path = normalize_shared_path(superres["rgb_4096_nb2"])
    rgb_4k = np.asarray(Image.open(rgb_4k_path).convert("RGB"), dtype=np.uint8)
    height_4k = np.load(args.current_depth).astype(np.float32)

    if rgb_orig.shape[:2] != height_orig.shape:
        raise ValueError("Original RGB/height mismatch")
    if rgb_4k.shape[:2] != height_4k.shape:
        raise ValueError("Current 4K RGB/height mismatch")

    replacement_mask_orig = invalid_orig | water_orig
    replacement_mask_4k = np.repeat(np.repeat(replacement_mask_orig, 4, axis=0), 4, axis=1)

    valid_orig = np.isfinite(height_orig) & (height_orig > 1.0e-6) & (~replacement_mask_orig)
    valid_4k = np.isfinite(height_4k) & (height_4k > 1.0e-6) & replacement_mask_4k

    coord = initial_summary["coordinate_system"]
    win = initial_summary["window"]
    global_left, global_top = [float(v) for v in coord["global_top_left_xy"]]
    off_x, off_y = [float(v) for v in coord["original_canvas_offset_xy"]]
    win_x0 = float(win["x0"])
    win_y0 = float(win["y0"])

    world_x_orig, world_y_orig = grid_world_xyz(
        height_orig.shape[0], height_orig.shape[1],
        pixel_size_m=float(coord["pixel_size_m"]),
        global_left=global_left,
        global_top=global_top,
        off_x=off_x,
        off_y=off_y,
        win_x0=win_x0,
        win_y0=win_y0,
    )
    world_x_4k, world_y_4k = grid_world_xyz(
        height_4k.shape[0], height_4k.shape[1],
        pixel_size_m=float(coord["pixel_size_m"]) / 4.0,
        global_left=global_left,
        global_top=global_top,
        off_x=off_x,
        off_y=off_y,
        win_x0=win_x0,
        win_y0=win_y0,
    )

    ys, xs = np.nonzero(valid_orig)
    pts_orig = np.stack([world_x_orig[ys, xs], world_y_orig[ys, xs], height_orig[ys, xs]], axis=1).astype(np.float32)
    col_orig = rgb_orig[ys, xs]

    ys4, xs4 = np.nonzero(valid_4k)
    pts_4k = np.stack([world_x_4k[ys4, xs4], world_y_4k[ys4, xs4], height_4k[ys4, xs4]], axis=1).astype(np.float32)
    col_4k = rgb_4k[ys4, xs4]

    points = np.concatenate([pts_orig, pts_4k], axis=0)
    colors = np.concatenate([col_orig, col_4k], axis=0)

    ply_path = args.outdir / "win0356_backfilled_world_rgb_binary.ply"
    write_binary_ply(ply_path, points, colors)

    bounds_min = points.min(axis=0)
    bounds_max = points.max(axis=0)
    center = (bounds_min + bounds_max) * 0.5
    extents = bounds_max - bounds_min
    target = center.copy()
    target[2] = center[2] - 0.05 * extents[2]
    horizontal_radius = 0.883 * max(extents[0], extents[1]) * 0.5
    az = math.radians(float(args.azimuth_deg))
    el = math.radians(float(args.elevation_deg))
    eye = np.array(
        [
            target[0] + horizontal_radius * math.cos(az),
            target[1] + horizontal_radius * math.sin(az),
            target[2] + horizontal_radius * math.tan(el),
        ],
        dtype=np.float32,
    )
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    valid_proj, px, py, depth = project_points(points, eye, target, up, args.width, args.height, args.fov_deg)
    rgb_img, depth_img, mask_img = zbuffer_render(points, colors, valid_proj, px, py, depth, args.width, args.height)

    stem = f"view_az{int(args.azimuth_deg):03d}_e{int(args.elevation_deg):02d}_backfilled"
    Image.fromarray(rgb_img).save(args.outdir / f"{stem}_rgb.png")
    np.save(args.outdir / f"{stem}_depth.npy", depth_img.astype(np.float32))
    Image.fromarray(depth_to_u8(depth_img, mask_img)).save(args.outdir / f"{stem}_depth.png")
    Image.fromarray(mask_img).save(args.outdir / f"{stem}_mask.png")
    Image.fromarray((replacement_mask_orig.astype(np.uint8) * 255)).save(args.outdir / "replacement_mask_orig.png")
    Image.fromarray((replacement_mask_4k.astype(np.uint8) * 255)).save(args.outdir / "replacement_mask_4k.png")

    summary = {
        "role": "win0356_pointcloud_backfill",
        "original_rgb": str(initial_current["rgb"]),
        "original_height": str(initial_current["height_npy"]),
        "original_invalid_mask": str(initial_current["height_invalid_mask"]),
        "original_water_mask": str(initial_current["water_mask"]),
        "current_rgb_4k": str(rgb_4k_path),
        "current_height_4k": str(args.current_depth.resolve()),
        "merged_pointcloud_ply": str(ply_path),
        "stats": {
            "original_kept_points": int(len(pts_orig)),
            "current_backfill_points": int(len(pts_4k)),
            "merged_points": int(len(points)),
        },
        "view": {
            "image_size": [int(args.width), int(args.height)],
            "fov_deg": float(args.fov_deg),
            "azimuth_deg": float(args.azimuth_deg),
            "elevation_deg": float(args.elevation_deg),
            "eye_world": eye.tolist(),
            "target_world": target.tolist(),
            "horizontal_radius": float(horizontal_radius),
        },
        "outputs": {
            "rgb": str(args.outdir / f"{stem}_rgb.png"),
            "depth": str(args.outdir / f"{stem}_depth.npy"),
            "depth_vis": str(args.outdir / f"{stem}_depth.png"),
            "mask": str(args.outdir / f"{stem}_mask.png"),
            "replacement_mask_orig": str(args.outdir / "replacement_mask_orig.png"),
            "replacement_mask_4k": str(args.outdir / "replacement_mask_4k.png"),
        },
        "method": "Keep original point cloud outside (invalid OR water) regions. Remove all original points inside those regions. Backfill those regions using the current 4K RGB+depth dense point cloud. Render directly with z-buffer only and no culling.",
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
