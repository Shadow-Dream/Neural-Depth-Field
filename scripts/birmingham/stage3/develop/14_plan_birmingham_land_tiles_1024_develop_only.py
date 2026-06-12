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
HEIGHT_PATH = ROOT / "outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1/height/stage3_d2_fixed_window_completed_height_m.npy"
WATER_MASK_PATH = ROOT / "outputs/birmingham/stage3/02_water_prefilled_depth_stage2_completed_v1/mask/water_prefill_mask.png"
STAGE1_SUMMARY = ROOT / "outputs/birmingham/stage1/02_native_boundary_pad1q_v1/summary.json"
OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260602_birmingham_land_tiles_1024_fourview_develop_only_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Develop-only tile planner. Divide Birmingham into uniform 1024x1024 pixel tiles, "
            "keep only land tiles, and precompute four 60-degree-down-from-horizontal oblique cameras per tile. "
            "This is temporary develop work and must not become the default pipeline."
        )
    )
    parser.add_argument("--height", type=Path, default=HEIGHT_PATH)
    parser.add_argument("--water-mask", type=Path, default=WATER_MASK_PATH)
    parser.add_argument("--stage1-summary", type=Path, default=STAGE1_SUMMARY)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--tile-size-px", type=int, default=1024)
    parser.add_argument("--fov-deg", type=float, default=60.0)
    parser.add_argument("--view-elevation-deg", type=float, default=60.0)
    parser.add_argument("--min-height-m", type=float, default=1.0e-6)
    parser.add_argument(
        "--azimuths-deg",
        type=float,
        nargs="+",
        default=[0.0, 90.0, 180.0, 270.0],
        help="Four oblique views around each tile, measured in the world XY plane.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def iter_tiles(height_shape: tuple[int, int], tile_size_px: int):
    height, width = height_shape
    tile_index = 0
    for y0 in range(0, height, tile_size_px):
        y1 = min(height, y0 + tile_size_px)
        for x0 in range(0, width, tile_size_px):
            x1 = min(width, x0 + tile_size_px)
            yield tile_index, y0, y1, x0, x1
            tile_index += 1


def pixel_bbox_to_world_bbox(
    *,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    pixel_size_m: float,
    global_left: float,
    global_top: float,
    off_x: float,
    off_y: float,
    z_min: float,
    z_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    xs = np.array([x0, x1 - 1], dtype=np.float64)
    ys = np.array([y0, y1 - 1], dtype=np.float64)
    world_x = global_left + ((xs - off_x) + 0.5) * pixel_size_m
    world_y = global_top - ((ys - off_y) + 0.5) * pixel_size_m
    bbox_min = np.array([world_x.min(), world_y.min(), z_min], dtype=np.float64)
    bbox_max = np.array([world_x.max(), world_y.max(), z_max], dtype=np.float64)
    return bbox_min, bbox_max


def make_view(
    *,
    target: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    fov_deg: float,
    elevation_deg: float,
    azimuth_deg: float,
) -> dict:
    extents = np.maximum(bbox_max - bbox_min, 1.0e-6)
    radius = float(np.linalg.norm(extents * 0.5))
    half_fov_rad = math.radians(float(fov_deg)) * 0.5
    distance = max((radius / math.sin(max(half_fov_rad, 1.0e-6))) * 1.15, extents[0], extents[1], extents[2] * 2.0)

    azimuth_rad = math.radians(float(azimuth_deg))
    elevation_rad = math.radians(float(elevation_deg))
    direction = np.array(
        [
            math.cos(elevation_rad) * math.cos(azimuth_rad),
            math.cos(elevation_rad) * math.sin(azimuth_rad),
            math.sin(elevation_rad),
        ],
        dtype=np.float64,
    )
    eye = target + direction * distance
    return {
        "tag": f"az{int(round(azimuth_deg)) % 360:03d}",
        "azimuth_deg": float(azimuth_deg),
        "elevation_deg": float(elevation_deg),
        "pitch_semantics": "degrees_down_from_horizontal",
        "distance_m": float(distance),
        "eye_xyz": eye.tolist(),
        "target_xyz": target.tolist(),
        "up_xyz": [0.0, 0.0, 1.0],
    }


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    height = np.load(args.height, mmap_mode="r")
    if height.ndim != 2:
        raise ValueError(f"Expected 2D height raster, got shape {height.shape}")
    water_mask = np.asarray(Image.open(args.water_mask).convert("L"), dtype=np.uint8) > 0
    if water_mask.shape != height.shape:
        raise ValueError(f"Water mask/height mismatch: water={water_mask.shape}, height={height.shape}")

    stage1 = load_json(args.stage1_summary)
    settings = stage1["settings"]
    pixel_size_m = float(settings["pixel_size_m"])
    global_left, global_top = [float(v) for v in settings["global_top_left_xy"]]
    off_x, off_y = [float(v) for v in settings["original_canvas_offset_xy"]]

    valid_height = np.isfinite(height) & (height > float(args.min_height_m))
    land_mask = valid_height & (~water_mask)

    all_tiles = 0
    kept_tiles = 0
    kept_views = 0
    tiles: list[dict] = []

    for tile_index, y0, y1, x0, x1 in iter_tiles(height.shape, int(args.tile_size_px)):
        all_tiles += 1
        tile_land = land_mask[y0:y1, x0:x1]
        land_pixels = int(tile_land.sum())
        if land_pixels == 0:
            continue

        tile_height = np.asarray(height[y0:y1, x0:x1], dtype=np.float32)
        z_values = tile_height[tile_land]
        z_min = float(z_values.min())
        z_max = float(z_values.max())
        bbox_min, bbox_max = pixel_bbox_to_world_bbox(
            x0=x0,
            x1=x1,
            y0=y0,
            y1=y1,
            pixel_size_m=pixel_size_m,
            global_left=global_left,
            global_top=global_top,
            off_x=off_x,
            off_y=off_y,
            z_min=z_min,
            z_max=z_max,
        )
        target = (bbox_min + bbox_max) * 0.5
        views = [
            make_view(
                target=target,
                bbox_min=bbox_min,
                bbox_max=bbox_max,
                fov_deg=float(args.fov_deg),
                elevation_deg=float(args.view_elevation_deg),
                azimuth_deg=float(azimuth_deg),
            )
            for azimuth_deg in args.azimuths_deg
        ]
        kept_tiles += 1
        kept_views += len(views)

        tile_entry = {
            "tile_index": tile_index,
            "tile_tag": f"r{(y0 // int(args.tile_size_px)):02d}_c{(x0 // int(args.tile_size_px)):02d}",
            "row": y0 // int(args.tile_size_px),
            "col": x0 // int(args.tile_size_px),
            "pixel_xyxy": [x0, y0, x1, y1],
            "world_bbox_xyz_min": bbox_min.tolist(),
            "world_bbox_xyz_max": bbox_max.tolist(),
            "target_xyz": target.tolist(),
            "land_pixels": land_pixels,
            "tile_pixels": int((y1 - y0) * (x1 - x0)),
            "land_fraction": float(land_pixels / ((y1 - y0) * (x1 - x0))),
            "land_z_min_m": z_min,
            "land_z_max_m": z_max,
            "views": views,
        }
        tiles.append(tile_entry)

    summary = {
        "role": "birmingham_land_tiles_1024_fourview_develop_only",
        "develop_only": True,
        "do_not_use_as_default": True,
        "deprecation_note": (
            "Temporary develop branch for visual review. "
            "After review, this 1024x1024 tile rule must not become the default pipeline setting."
        ),
        "inputs": {
            "height": str(args.height),
            "water_mask": str(args.water_mask),
            "stage1_summary": str(args.stage1_summary),
        },
        "settings": {
            "tile_size_px": int(args.tile_size_px),
            "fov_deg": float(args.fov_deg),
            "view_pitch_deg_down_from_horizontal": float(args.view_elevation_deg),
            "azimuths_deg": [float(v) for v in args.azimuths_deg],
            "min_height_m": float(args.min_height_m),
        },
        "counts": {
            "all_grid_tiles": all_tiles,
            "land_tiles": kept_tiles,
            "planned_views": kept_views,
        },
        "outputs": {
            "plan_json": str(args.outdir / "plan.json"),
        },
        "tiles": tiles,
    }
    (args.outdir / "plan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "tiles"}, indent=2))


if __name__ == "__main__":
    main()
