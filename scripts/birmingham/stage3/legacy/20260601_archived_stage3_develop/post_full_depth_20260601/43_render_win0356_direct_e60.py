#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path("/data/data_jyz/uav/generation_workspace")
INITIAL_SUMMARY = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/01_initial_input_win0356_v1/summary.json"
SUPERRES_CURRENT = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/manifests/superres_current.json"
DEPTH_4K = ROOT / "outputs/birmingham/stage3/70_win0356_blank_canvas_center_writeback_v1/height/win0356_blank_canvas_center_writeback_height_4096.npy"
OUT = ROOT / "outputs/birmingham/stage3/73_win0356_render_e60_direct_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Direct render win0356 4K RGB+depth with no culling.")
    parser.add_argument("--initial-summary", type=Path, default=INITIAL_SUMMARY)
    parser.add_argument("--superres-current", type=Path, default=SUPERRES_CURRENT)
    parser.add_argument("--depth", type=Path, default=DEPTH_4K)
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
    norm[valid] = (far - d[valid]) / (far - near + 1e-6)
    out[valid] = np.clip(norm[valid] * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    initial = json.loads(args.initial_summary.read_text(encoding="utf-8"))
    superres = json.loads(args.superres_current.read_text(encoding="utf-8"))
    rgb_path = normalize_shared_path(superres["rgb_4096_nb2"])
    rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
    height = np.load(args.depth).astype(np.float32)
    valid = np.isfinite(height) & (height > 1.0e-6)
    h, w = height.shape
    if rgb.shape[:2] != (h, w):
        raise ValueError(f"RGB/depth mismatch: rgb={rgb.shape[:2]} depth={(h,w)}")

    coord = initial["coordinate_system"]
    win = initial["window"]
    pixel_size_m = float(coord["pixel_size_m"])
    pixel_size_4k_m = pixel_size_m / 4.0
    global_left, global_top = [float(v) for v in coord["global_top_left_xy"]]
    off_x, off_y = [float(v) for v in coord["original_canvas_offset_xy"]]
    win_x0 = float(win["x0"])
    win_y0 = float(win["y0"])

    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    world_x = global_left + (win_x0 - off_x) * pixel_size_m + (grid_x + 0.5) * pixel_size_4k_m
    world_y = global_top - (win_y0 - off_y) * pixel_size_m - (grid_y + 0.5) * pixel_size_4k_m
    points = np.stack([world_x, world_y, height], axis=-1).reshape(-1, 3).astype(np.float32)
    colors = rgb.reshape(-1, 3)
    valid_flat = valid.reshape(-1)

    valid_points = points[valid_flat]
    bounds_min = valid_points.min(axis=0)
    bounds_max = valid_points.max(axis=0)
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
    keep = valid_flat & valid_proj
    rgb_img, depth_img, mask_img = zbuffer_render(points, colors, keep, px, py, depth, args.width, args.height)

    stem = f"view_az{int(args.azimuth_deg):03d}_e{int(args.elevation_deg):02d}_direct"
    Image.fromarray(rgb_img).save(args.outdir / f"{stem}_rgb.png")
    np.save(args.outdir / f"{stem}_depth.npy", depth_img.astype(np.float32))
    Image.fromarray(depth_to_u8(depth_img, mask_img)).save(args.outdir / f"{stem}_depth.png")
    Image.fromarray(mask_img).save(args.outdir / f"{stem}_mask.png")

    summary = {
        "role": "win0356_direct_render",
        "rgb_4096": str(rgb_path),
        "depth_4096": str(args.depth.resolve()),
        "window_xyxy": [int(win["x0"]), int(win["y0"]), int(win["x1"]), int(win["y1"])],
        "image_size": [int(args.width), int(args.height)],
        "fov_deg": float(args.fov_deg),
        "azimuth_deg": float(args.azimuth_deg),
        "elevation_deg": float(args.elevation_deg),
        "eye_world": eye.tolist(),
        "target_world": target.tolist(),
        "horizontal_radius": float(horizontal_radius),
        "stats": {
            "valid_ratio_points": float(valid_flat.mean()),
            "observed_ratio_pixels": float((mask_img > 0).mean()),
        },
        "outputs": {
            "rgb": str(args.outdir / f"{stem}_rgb.png"),
            "depth": str(args.outdir / f"{stem}_depth.npy"),
            "depth_vis": str(args.outdir / f"{stem}_depth.png"),
            "mask": str(args.outdir / f"{stem}_mask.png"),
        },
        "method": "Direct point rendering from the dense 4K RGB+height field with z-buffer only. No backface culling. No occlusion invalidation.",
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
