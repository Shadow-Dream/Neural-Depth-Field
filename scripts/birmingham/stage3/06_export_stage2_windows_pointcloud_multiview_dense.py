#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path("/data/data_jyz/uav/generation_workspace")
RGB_PATH = ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
HEIGHT_PATH = ROOT / "outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1/height/stage3_d2_fixed_window_completed_height_m.npy"
BASE_HEIGHT_PATH = ROOT / "outputs/birmingham/stage3/02_water_prefilled_depth_stage2_completed_v1/height/stage3_water_prefilled_height_m.npy"
WINDOWS_PATH = ROOT / "outputs/birmingham/stage2/02_nb2_rgb_1k_dfs_window_plan_v1/tables/windows.json"
STAGE1_SUMMARY = ROOT / "outputs/birmingham/stage1/02_native_boundary_pad1q_v1/summary.json"
OUT = ROOT / "outputs/birmingham/stage3/06_stage2_window_pointcloud_multiview_dense_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export RGB point clouds and multiview renders for win0356 plus three random 1k windows.")
    parser.add_argument("--rgb", type=Path, default=RGB_PATH)
    parser.add_argument("--height", type=Path, default=HEIGHT_PATH)
    parser.add_argument("--base-height", type=Path, default=BASE_HEIGHT_PATH)
    parser.add_argument("--windows", type=Path, default=WINDOWS_PATH)
    parser.add_argument("--stage1-summary", type=Path, default=STAGE1_SUMMARY)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seed", type=int, default=20260601)
    parser.add_argument("--window-index", type=int, default=356)
    parser.add_argument("--extra-count", type=int, default=3)
    parser.add_argument("--render-width", type=int, default=1280)
    parser.add_argument("--render-height", type=int, default=960)
    parser.add_argument("--fov-deg", type=float, default=60.0)
    parser.add_argument("--views", nargs="+", default=["0,60", "45,60", "90,60", "135,60"])
    return parser.parse_args()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def pick_windows(windows: list[dict], focus_idx: int, extra_count: int, seed: int) -> list[dict]:
    focus = None
    others = []
    for w in windows:
        idx = int(w["window_index"])
        if idx == focus_idx:
            focus = w
        else:
            others.append(w)
    if focus is None:
        raise ValueError(f"window {focus_idx} not found")
    rng = random.Random(seed)
    chosen = rng.sample(others, extra_count)
    return [focus, *chosen]


def parse_views(specs: list[str]) -> list[tuple[float, float]]:
    out = []
    for spec in specs:
        az, el = spec.split(",", 1)
        out.append((float(az), float(el)))
    return out


def write_binary_xyzrgb_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    dtype = np.dtype(
        [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    )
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
    vertex = np.empty(len(points), dtype=dtype)
    vertex["x"] = points[:, 0]
    vertex["y"] = points[:, 1]
    vertex["z"] = points[:, 2]
    vertex["red"] = colors[:, 0]
    vertex["green"] = colors[:, 1]
    vertex["blue"] = colors[:, 2]
    with path.open("wb") as f:
        f.write(header)
        vertex.tofile(f)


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


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rgb_bgr = cv2.imread(str(args.rgb), cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise FileNotFoundError(args.rgb)
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    pred_height = np.load(args.height).astype(np.float32)
    base_height = np.load(args.base_height).astype(np.float32)
    height = np.where(np.isfinite(pred_height), pred_height, base_height)
    windows = load_json(args.windows)
    stage1 = load_json(args.stage1_summary)
    settings = stage1["settings"]
    pixel_size_m = float(settings["pixel_size_m"])
    global_left, global_top = [float(v) for v in settings["global_top_left_xy"]]
    off_x, off_y = [float(v) for v in settings["original_canvas_offset_xy"]]

    chosen = pick_windows(windows, int(args.window_index), int(args.extra_count), int(args.seed))
    views = parse_views(args.views)

    summary_records = []
    for w in chosen:
        idx = int(w["window_index"])
        x0, y0, x1, y1 = [int(w[k]) for k in ("x0", "y0", "x1", "y1")]
        crop_rgb = rgb[y0:y1, x0:x1]
        crop_h = height[y0:y1, x0:x1]
        valid = np.isfinite(crop_h) & (crop_h > 1e-6)

        xs = np.arange(crop_rgb.shape[1], dtype=np.float32)
        ys = np.arange(crop_rgb.shape[0], dtype=np.float32)
        grid_x, grid_y = np.meshgrid(xs, ys)
        world_x = global_left + (x0 - off_x) * pixel_size_m + (grid_x + 0.5) * pixel_size_m
        world_y = global_top - (y0 - off_y) * pixel_size_m - (grid_y + 0.5) * pixel_size_m
        points = np.stack([world_x[valid], world_y[valid], crop_h[valid]], axis=1).astype(np.float32)
        colors = crop_rgb[valid]

        outdir = args.out / f"win{idx:04d}"
        outdir.mkdir(parents=True, exist_ok=True)
        ply_path = outdir / f"win{idx:04d}_rgb_pointcloud_world_rgb_binary.ply"
        write_binary_xyzrgb_ply(ply_path, points, colors)

        bounds_min = points.min(axis=0)
        bounds_max = points.max(axis=0)
        center = (bounds_min + bounds_max) * 0.5
        extents = bounds_max - bounds_min
        target = center.copy()
        target[2] = center[2] - 0.05 * extents[2]
        horizontal_radius = 0.883 * max(extents[0], extents[1]) * 0.5
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        view_outputs = []
        for azimuth_deg, elevation_deg in views:
            az = math.radians(azimuth_deg)
            el = math.radians(elevation_deg)
            eye = np.array(
                [
                    target[0] + horizontal_radius * math.cos(az),
                    target[1] + horizontal_radius * math.sin(az),
                    target[2] + horizontal_radius * math.tan(el),
                ],
                dtype=np.float32,
            )
            keep, px, py, depth_vals = project_points(
                points, eye, target, up, int(args.render_width), int(args.render_height), float(args.fov_deg)
            )
            rgb_img, mask = zbuffer_render(colors, keep, px, py, depth_vals, int(args.render_width), int(args.render_height))
            stem = f"view_az{int(azimuth_deg):03d}_e{int(elevation_deg):02d}"
            Image.fromarray(rgb_img).save(outdir / f"{stem}_rgb.png")
            Image.fromarray(mask).save(outdir / f"{stem}_mask.png")
            view_outputs.append(
                {
                    "azimuth_deg": azimuth_deg,
                    "elevation_deg": elevation_deg,
                    "rgb": str(outdir / f"{stem}_rgb.png"),
                    "mask": str(outdir / f"{stem}_mask.png"),
                }
            )

        summary_records.append(
            {
                "window_index": idx,
                "crop_xyxy": [x0, y0, x1, y1],
                "valid_pixels": int(valid.sum()),
                "total_pixels": int(valid.size),
                "valid_ratio": float(valid.mean()),
                "point_cloud_ply": str(ply_path),
                "views": view_outputs,
            }
        )

    summary = {
        "role": "stage2_window_pointcloud_multiview",
        "source_rgb": str(args.rgb),
        "source_height": str(args.height),
        "source_base_height": str(args.base_height),
        "dense_height_rule": "dense_height = where(isfinite(pred_height), pred_height, base_height)",
        "window_plan": str(args.windows),
        "pixel_size_m": pixel_size_m,
        "xy_z_ratio": "1:1 in meters",
        "selected_windows": [int(w["window_index"]) for w in chosen],
        "records": summary_records,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
