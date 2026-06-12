#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


ROOT = Path("/data/data_jyz/uav/generation_workspace")
RGB_PATH = ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
HEIGHT_PATH = ROOT / "outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1/height/stage3_d2_fixed_window_completed_height_m.npy"
STAGE1_SUMMARY = ROOT / "outputs/birmingham/stage1/02_native_boundary_pad1q_v1/summary.json"
OUT = ROOT / "outputs/birmingham/stage3/09_birmingham_full_scene_render_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render the current Birmingham full-city point-cloud scene directly from "
            "the global RGB canvas and completed height raster using a chunked z-buffer pass."
        )
    )
    parser.add_argument("--rgb", type=Path, default=RGB_PATH)
    parser.add_argument("--height", type=Path, default=HEIGHT_PATH)
    parser.add_argument("--stage1-summary", type=Path, default=STAGE1_SUMMARY)
    parser.add_argument("--outdir", type=Path, default=OUT)
    parser.add_argument("--tag", default="birmingham_full_scene")
    parser.add_argument("--image-width", type=int, default=2048)
    parser.add_argument("--image-height", type=int, default=1536)
    parser.add_argument("--fov-deg", type=float, default=60.0)
    parser.add_argument("--znear", type=float, default=1.0)
    parser.add_argument("--zfar", type=float, default=10000.0)
    parser.add_argument("--eye", type=float, nargs=3)
    parser.add_argument("--target", type=float, nargs=3)
    parser.add_argument("--up", type=float, nargs=3, default=[0.0, 0.0, 1.0])
    parser.add_argument("--azimuth-deg", type=float, default=0.0)
    parser.add_argument("--elevation-deg", type=float, default=60.0)
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--sample-step", type=int, default=1)
    parser.add_argument("--max-tiles", type=int)
    parser.add_argument("--min-height-m", type=float, default=1.0e-6)
    parser.add_argument("--background-rgb", type=int, nargs=3, default=[255, 255, 255])
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n <= 1.0e-8:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return v / n


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    forward = safe_unit(target - eye)
    right = safe_unit(np.cross(forward, up))
    true_up = np.cross(right, forward)
    rotation = np.stack([right, true_up, -forward], axis=0).astype(np.float64)
    translation = (-rotation @ eye).astype(np.float64)
    return rotation, translation


def iter_tiles(height: np.ndarray, tile_size: int):
    h, w = height.shape
    tile_index = 0
    for y0 in range(0, h, tile_size):
        y1 = min(h, y0 + tile_size)
        for x0 in range(0, w, tile_size):
            x1 = min(w, x0 + tile_size)
            yield tile_index, y0, y1, x0, x1
            tile_index += 1


def compute_scene_bounds(
    height: np.ndarray,
    *,
    pixel_size_m: float,
    global_left: float,
    global_top: float,
    off_x: float,
    off_y: float,
    tile_size: int,
    min_height_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = height.shape
    z_min = math.inf
    z_max = -math.inf
    for _, y0, y1, x0, x1 in iter_tiles(height, tile_size):
        crop = np.asarray(height[y0:y1, x0:x1], dtype=np.float32)
        valid = np.isfinite(crop) & (crop > min_height_m)
        if not valid.any():
            continue
        vals = crop[valid]
        z_min = min(z_min, float(vals.min()))
        z_max = max(z_max, float(vals.max()))
    if not np.isfinite(z_min) or not np.isfinite(z_max):
        raise ValueError("No finite height values found in the global raster.")

    x_first = global_left + ((0.0 - off_x) + 0.5) * pixel_size_m
    x_last = global_left + (((w - 1.0) - off_x) + 0.5) * pixel_size_m
    y_first = global_top - ((0.0 - off_y) + 0.5) * pixel_size_m
    y_last = global_top - (((h - 1.0) - off_y) + 0.5) * pixel_size_m
    bounds_min = np.array([min(x_first, x_last), min(y_first, y_last), z_min], dtype=np.float64)
    bounds_max = np.array([max(x_first, x_last), max(y_first, y_last), z_max], dtype=np.float64)
    return bounds_min, bounds_max


def build_auto_camera(bounds_min: np.ndarray, bounds_max: np.ndarray, azimuth_deg: float, elevation_deg: float) -> tuple[np.ndarray, np.ndarray]:
    center = (bounds_min + bounds_max) * 0.5
    extents = np.maximum(bounds_max - bounds_min, 1.0e-6)
    target = center.copy()
    target[2] = bounds_min[2] + 0.35 * extents[2]
    horizontal_radius = 0.95 * max(float(extents[0]), float(extents[1]))
    az = math.radians(float(azimuth_deg))
    el = math.radians(float(elevation_deg))
    eye = np.array(
        [
            target[0] + horizontal_radius * math.cos(az),
            target[1] + horizontal_radius * math.sin(az),
            target[2] + horizontal_radius * math.tan(el),
        ],
        dtype=np.float64,
    )
    return eye, target


def encode_depth_u8(depth: np.ndarray, valid_mask: np.ndarray, znear: float, zfar: float) -> np.ndarray:
    out = np.zeros(depth.shape, dtype=np.uint8)
    if not valid_mask.any():
        return out
    denom = max(float(zfar - znear), 1.0e-6)
    clipped = np.clip(depth[valid_mask], float(znear), float(zfar))
    norm = 1.0 - ((clipped - float(znear)) / denom)
    out[valid_mask] = np.clip(norm * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def reduce_tile_to_pixels(linear_idx: np.ndarray, depth: np.ndarray) -> np.ndarray:
    order = np.lexsort((depth, linear_idx))
    sorted_linear = linear_idx[order]
    first = np.ones(len(order), dtype=bool)
    if len(order) > 1:
        first[1:] = sorted_linear[1:] != sorted_linear[:-1]
    return order[first]


def render_full_scene(args: argparse.Namespace) -> dict:
    rgb = np.asarray(Image.open(args.rgb).convert("RGB"), dtype=np.uint8)
    height = np.load(args.height, mmap_mode="r")
    if height.ndim != 2:
        raise ValueError(f"Expected 2D height raster, got shape {height.shape}")
    if rgb.shape[:2] != height.shape:
        raise ValueError(f"RGB/height mismatch: rgb={rgb.shape[:2]} height={height.shape}")

    stage1 = load_json(args.stage1_summary)
    settings = stage1["settings"]
    pixel_size_m = float(settings["pixel_size_m"])
    global_left, global_top = [float(v) for v in settings["global_top_left_xy"]]
    off_x, off_y = [float(v) for v in settings["original_canvas_offset_xy"]]

    bounds_min, bounds_max = compute_scene_bounds(
        height,
        pixel_size_m=pixel_size_m,
        global_left=global_left,
        global_top=global_top,
        off_x=off_x,
        off_y=off_y,
        tile_size=int(args.tile_size),
        min_height_m=float(args.min_height_m),
    )

    up = np.asarray(args.up, dtype=np.float64)
    if args.eye is not None and args.target is not None:
        eye = np.asarray(args.eye, dtype=np.float64)
        target = np.asarray(args.target, dtype=np.float64)
        camera_mode = "explicit"
    elif args.eye is None and args.target is None:
        eye, target = build_auto_camera(bounds_min, bounds_max, float(args.azimuth_deg), float(args.elevation_deg))
        camera_mode = "auto_from_bbox"
    else:
        raise ValueError("Either specify both --eye and --target, or specify neither.")

    rotation, translation = look_at(eye, target, up)
    image_w = int(args.image_width)
    image_h = int(args.image_height)
    aspect = image_w / float(image_h)
    f = 1.0 / math.tan(math.radians(float(args.fov_deg)) * 0.5)
    proj_x = f / aspect
    proj_y = f

    total_pixels = image_w * image_h
    depth_buffer = np.full(total_pixels, np.inf, dtype=np.float32)
    color_buffer = np.tile(np.asarray(args.background_rgb, dtype=np.uint8), (total_pixels, 1))
    mask_buffer = np.zeros(total_pixels, dtype=np.uint8)

    processed_tiles = 0
    contributing_tiles = 0
    valid_source_points = 0
    projected_source_points = 0
    written_pixels = 0

    for tile_index, y0, y1, x0, x1 in iter_tiles(height, int(args.tile_size)):
        if args.max_tiles is not None and processed_tiles >= int(args.max_tiles):
            break
        processed_tiles += 1

        crop_h = np.asarray(height[y0:y1:int(args.sample_step), x0:x1:int(args.sample_step)], dtype=np.float32)
        valid = np.isfinite(crop_h) & (crop_h > float(args.min_height_m))
        if not valid.any():
            continue
        contributing_tiles += 1
        valid_source_points += int(valid.sum())

        crop_rgb = rgb[y0:y1:int(args.sample_step), x0:x1:int(args.sample_step)]
        xs = np.arange(x0, x1, int(args.sample_step), dtype=np.float64)
        ys = np.arange(y0, y1, int(args.sample_step), dtype=np.float64)
        grid_x, grid_y = np.meshgrid(xs, ys)
        world_x = global_left + ((grid_x - off_x) + 0.5) * pixel_size_m
        world_y = global_top - ((grid_y - off_y) + 0.5) * pixel_size_m

        points = np.stack([world_x[valid], world_y[valid], crop_h[valid]], axis=1).astype(np.float64)
        colors = crop_rgb[valid]

        cam = points @ rotation.T + translation[None, :]
        depth = (-cam[:, 2]).astype(np.float32)
        keep = (depth > float(args.znear)) & (depth < float(args.zfar))
        if not keep.any():
            continue

        cam = cam[keep]
        depth = depth[keep]
        colors = colors[keep]
        x_ndc = (cam[:, 0] * proj_x) / depth
        y_ndc = (cam[:, 1] * proj_y) / depth
        keep_frustum = (
            (x_ndc >= -1.0)
            & (x_ndc <= 1.0)
            & (y_ndc >= -1.0)
            & (y_ndc <= 1.0)
        )
        if not keep_frustum.any():
            continue

        depth = depth[keep_frustum]
        colors = colors[keep_frustum]
        x_ndc = x_ndc[keep_frustum]
        y_ndc = y_ndc[keep_frustum]
        projected_source_points += int(depth.size)

        px = ((x_ndc + 1.0) * 0.5 * (image_w - 1)).astype(np.int32)
        py = ((1.0 - (y_ndc + 1.0) * 0.5) * (image_h - 1)).astype(np.int32)
        linear_idx = py.astype(np.int64) * image_w + px.astype(np.int64)

        chosen = reduce_tile_to_pixels(linear_idx, depth)
        candidate_idx = linear_idx[chosen]
        candidate_depth = depth[chosen]
        candidate_colors = colors[chosen]

        replace = candidate_depth < depth_buffer[candidate_idx]
        if not replace.any():
            continue

        write_idx = candidate_idx[replace]
        depth_buffer[write_idx] = candidate_depth[replace]
        color_buffer[write_idx] = candidate_colors[replace]
        mask_buffer[write_idx] = 255
        written_pixels += int(replace.sum())

        if processed_tiles % 8 == 0:
            print(
                json.dumps(
                    {
                        "processed_tiles": processed_tiles,
                        "contributing_tiles": contributing_tiles,
                        "valid_source_points": valid_source_points,
                        "projected_source_points": projected_source_points,
                        "written_pixels": written_pixels,
                    }
                ),
                flush=True,
            )

    depth_img = depth_buffer.reshape(image_h, image_w)
    rgb_img = color_buffer.reshape(image_h, image_w, 3)
    mask_img = mask_buffer.reshape(image_h, image_w)
    valid_mask = np.isfinite(depth_img) & (mask_img > 0)
    depth_out = np.zeros_like(depth_img, dtype=np.float32)
    depth_out[valid_mask] = depth_img[valid_mask]

    view_matrix = np.eye(4, dtype=np.float64)
    view_matrix[:3, :3] = rotation
    view_matrix[:3, 3] = translation

    return {
        "camera_mode": camera_mode,
        "eye": eye,
        "target": target,
        "up": up,
        "view_matrix": view_matrix,
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
        "rgb_img": rgb_img,
        "depth_img": depth_out,
        "mask_img": mask_img,
        "depth_u8": encode_depth_u8(depth_out, valid_mask, float(args.znear), float(args.zfar)),
        "stats": {
            "processed_tiles": processed_tiles,
            "contributing_tiles": contributing_tiles,
            "valid_source_points": valid_source_points,
            "projected_source_points": projected_source_points,
            "written_pixels": written_pixels,
            "observed_pixels": int(valid_mask.sum()),
        },
        "settings": {
            "pixel_size_m": pixel_size_m,
            "global_top_left_xy": [global_left, global_top],
            "original_canvas_offset_xy": [off_x, off_y],
        },
    }


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    result = render_full_scene(args)

    tag = str(args.tag)
    rgb_path = args.outdir / f"{tag}_rgb.png"
    depth_npy_path = args.outdir / f"{tag}_depth_m.npy"
    depth_png_path = args.outdir / f"{tag}_depth.png"
    mask_path = args.outdir / f"{tag}_mask.png"
    summary_path = args.outdir / f"{tag}_summary.json"

    Image.fromarray(result["rgb_img"]).save(rgb_path)
    np.save(depth_npy_path, result["depth_img"].astype(np.float32))
    Image.fromarray(result["depth_u8"]).save(depth_png_path)
    Image.fromarray(result["mask_img"]).save(mask_path)

    summary = {
        "role": "birmingham_full_scene_pointcloud_render",
        "rgb": str(args.rgb),
        "height": str(args.height),
        "stage1_summary": str(args.stage1_summary),
        "image_size": [int(args.image_width), int(args.image_height)],
        "fov_deg": float(args.fov_deg),
        "znear": float(args.znear),
        "zfar": float(args.zfar),
        "sample_step": int(args.sample_step),
        "tile_size": int(args.tile_size),
        "max_tiles": None if args.max_tiles is None else int(args.max_tiles),
        "camera_mode": result["camera_mode"],
        "eye_world_xyz": result["eye"].tolist(),
        "target_world_xyz": result["target"].tolist(),
        "up_world_xyz": result["up"].tolist(),
        "view_matrix_world_to_camera": result["view_matrix"].tolist(),
        "scene_bounds_min_xyz": result["bounds_min"].tolist(),
        "scene_bounds_max_xyz": result["bounds_max"].tolist(),
        "raster_settings": result["settings"],
        "stats": result["stats"],
        "outputs": {
            "rgb": str(rgb_path),
            "depth_npy": str(depth_npy_path),
            "depth_png": str(depth_png_path),
            "mask": str(mask_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"summary": str(summary_path), **result["stats"]}, indent=2))


if __name__ == "__main__":
    main()
