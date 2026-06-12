#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData


Image.MAX_IMAGE_PIXELS = None


ROOT = Path("/data/data_jyz/uav/generation_workspace")
RGB_PATH = ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
HEIGHT_PATH = ROOT / "outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1/height/stage3_d2_fixed_window_completed_height_m.npy"
WATER_MASK_PATH = ROOT / "outputs/birmingham/stage3/02_water_prefilled_depth_stage2_completed_v1/mask/water_prefill_mask.png"
STAGE1_SUMMARY = ROOT / "outputs/birmingham/stage1/02_native_boundary_pad1q_v1/summary.json"
SENSAT_ROOT = Path("/data/data_jyz/uav/SensatUrban/ply")
OUT = ROOT / "outputs/birmingham/stage3/10_birmingham_full_overlay_base_v1"


VERTEX_DTYPE = np.dtype(
    [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the full-city overlay base by removing Stage 3 water-region raw "
            "SensatUrban points and appending the generated Birmingham full-city point cloud."
        )
    )
    parser.add_argument("--rgb", type=Path, default=RGB_PATH)
    parser.add_argument("--height", type=Path, default=HEIGHT_PATH)
    parser.add_argument("--water-mask", type=Path, default=WATER_MASK_PATH)
    parser.add_argument("--stage1-summary", type=Path, default=STAGE1_SUMMARY)
    parser.add_argument("--sensat-root", type=Path, default=SENSAT_ROOT)
    parser.add_argument("--outdir", type=Path, default=OUT)
    parser.add_argument("--generated-sample-step", type=int, default=1)
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--min-height-m", type=float, default=1.0e-6)
    parser.add_argument("--max-generated-tiles", type=int)
    parser.add_argument("--raw-block-limit", type=int)
    parser.add_argument("--generated-mode", choices=["all", "water-only"], default="all")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_xyzrgb(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ply = PlyData.read(str(path), mmap=True)
    vertex = ply["vertex"].data
    pts = np.stack(
        [
            np.asarray(vertex["x"], dtype=np.float32),
            np.asarray(vertex["y"], dtype=np.float32),
            np.asarray(vertex["z"], dtype=np.float32),
        ],
        axis=1,
    )
    cols = np.stack(
        [
            np.asarray(vertex["red"], dtype=np.uint8),
            np.asarray(vertex["green"], dtype=np.uint8),
            np.asarray(vertex["blue"], dtype=np.uint8),
        ],
        axis=1,
    )
    return pts, cols


def resolve_raw_block_paths(stage1_summary: dict, sensat_root: Path) -> list[Path]:
    block_names = [str(block["map_name"]) for block in stage1_summary["blocks"]]
    search_dirs = [sensat_root / "train", sensat_root / "test"]
    out: list[Path] = []
    missing: list[str] = []
    for name in block_names:
        found = None
        for d in search_dirs:
            candidate = d / f"{name}.ply"
            if candidate.exists():
                found = candidate
                break
        if found is None:
            missing.append(name)
        else:
            out.append(found)
    if missing:
        raise FileNotFoundError(f"Missing raw Birmingham PLY blocks: {missing}")
    return out


def iter_tiles(height_shape: tuple[int, int], tile_size: int):
    h, w = height_shape
    tile_index = 0
    for y0 in range(0, h, tile_size):
        y1 = min(h, y0 + tile_size)
        for x0 in range(0, w, tile_size):
            x1 = min(w, x0 + tile_size)
            yield tile_index, y0, y1, x0, x1
            tile_index += 1


def write_ply_header(f, vertex_count: int) -> None:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {int(vertex_count)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    f.write(header)


def append_xyzrgb(f, points: np.ndarray, colors: np.ndarray) -> None:
    vertex = np.empty(len(points), dtype=VERTEX_DTYPE)
    vertex["x"] = points[:, 0]
    vertex["y"] = points[:, 1]
    vertex["z"] = points[:, 2]
    vertex["red"] = colors[:, 0]
    vertex["green"] = colors[:, 1]
    vertex["blue"] = colors[:, 2]
    vertex.tofile(f)


def raw_points_in_water_mask(
    points: np.ndarray,
    water_mask: np.ndarray,
    *,
    pixel_size_m: float,
    global_left: float,
    global_top: float,
    off_x: float,
    off_y: float,
) -> np.ndarray:
    cols = np.floor(((points[:, 0].astype(np.float64) - global_left) / pixel_size_m) + off_x).astype(np.int64)
    rows = np.floor(((global_top - points[:, 1].astype(np.float64)) / pixel_size_m) + off_y).astype(np.int64)
    inside = (
        (rows >= 0)
        & (rows < water_mask.shape[0])
        & (cols >= 0)
        & (cols < water_mask.shape[1])
    )
    out = np.zeros(len(points), dtype=bool)
    if inside.any():
        out[inside] = water_mask[rows[inside], cols[inside]]
    return out


def generated_tile_arrays(
    *,
    rgb_image: Image.Image,
    height: np.memmap,
    water_mask: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    step: int,
    pixel_size_m: float,
    global_left: float,
    global_top: float,
    off_x: float,
    off_y: float,
    min_height_m: float,
    generated_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    crop_h = np.asarray(height[y0:y1:step, x0:x1:step], dtype=np.float32)
    valid = np.isfinite(crop_h) & (crop_h > min_height_m)
    if generated_mode == "water-only":
        crop_water = water_mask[y0:y1:step, x0:x1:step]
        valid &= crop_water
    if not valid.any():
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

    crop_rgb = np.asarray(rgb_image.crop((x0, y0, x1, y1)).convert("RGB"), dtype=np.uint8)
    if step != 1:
        crop_rgb = crop_rgb[::step, ::step]

    xs = np.arange(x0, x1, step, dtype=np.float64)
    ys = np.arange(y0, y1, step, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    world_x = global_left + ((grid_x - off_x) + 0.5) * pixel_size_m
    world_y = global_top - ((grid_y - off_y) + 0.5) * pixel_size_m
    points = np.stack([world_x[valid], world_y[valid], crop_h[valid]], axis=1).astype(np.float32)
    colors = crop_rgb[valid]
    return points, colors


def count_generated_points(
    *,
    rgb_image: Image.Image,
    height: np.memmap,
    water_mask: np.ndarray,
    tile_size: int,
    step: int,
    pixel_size_m: float,
    global_left: float,
    global_top: float,
    off_x: float,
    off_y: float,
    min_height_m: float,
    generated_mode: str,
    max_generated_tiles: int | None,
) -> tuple[int, int]:
    total = 0
    processed_tiles = 0
    for tile_index, y0, y1, x0, x1 in iter_tiles(height.shape, tile_size):
        if max_generated_tiles is not None and processed_tiles >= max_generated_tiles:
            break
        processed_tiles += 1
        points, _ = generated_tile_arrays(
            rgb_image=rgb_image,
            height=height,
            water_mask=water_mask,
            y0=y0,
            y1=y1,
            x0=x0,
            x1=x1,
            step=step,
            pixel_size_m=pixel_size_m,
            global_left=global_left,
            global_top=global_top,
            off_x=off_x,
            off_y=off_y,
            min_height_m=min_height_m,
            generated_mode=generated_mode,
        )
        total += int(len(points))
        if processed_tiles % 8 == 0:
            print(json.dumps({"phase": "count_generated", "processed_tiles": processed_tiles, "count": total}), flush=True)
    return total, processed_tiles


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    stage1_summary = load_json(args.stage1_summary)
    settings = stage1_summary["settings"]
    pixel_size_m = float(settings["pixel_size_m"])
    global_left, global_top = [float(v) for v in settings["global_top_left_xy"]]
    off_x, off_y = [float(v) for v in settings["original_canvas_offset_xy"]]

    water_mask = np.asarray(Image.open(args.water_mask).convert("L"), dtype=np.uint8) > 0
    height = np.load(args.height, mmap_mode="r")
    if height.shape != water_mask.shape:
        raise ValueError(f"height/water mask shape mismatch: {height.shape} vs {water_mask.shape}")

    rgb_image = Image.open(args.rgb)
    if rgb_image.size != (height.shape[1], height.shape[0]):
        raise ValueError(f"rgb/height size mismatch: {rgb_image.size} vs {(height.shape[1], height.shape[0])}")

    raw_block_paths = resolve_raw_block_paths(stage1_summary, args.sensat_root)
    if args.raw_block_limit is not None:
        raw_block_paths = raw_block_paths[: int(args.raw_block_limit)]

    raw_total_points = 0
    raw_removed_points = 0
    raw_kept_points = 0
    raw_block_stats: list[dict] = []
    for idx, path in enumerate(raw_block_paths):
        pts, _ = read_xyzrgb(path)
        in_water = raw_points_in_water_mask(
            pts,
            water_mask,
            pixel_size_m=pixel_size_m,
            global_left=global_left,
            global_top=global_top,
            off_x=off_x,
            off_y=off_y,
        )
        total = int(len(pts))
        removed = int(in_water.sum())
        kept = total - removed
        raw_total_points += total
        raw_removed_points += removed
        raw_kept_points += kept
        raw_block_stats.append(
            {
                "block_index": idx,
                "ply": str(path),
                "raw_total_points": total,
                "raw_removed_water_points": removed,
                "raw_kept_points": kept,
            }
        )
        print(json.dumps({"phase": "count_raw", "block": path.name, "raw_total": total, "raw_removed": removed, "raw_kept": kept}), flush=True)

    generated_count, processed_generated_tiles = count_generated_points(
        rgb_image=rgb_image,
        height=height,
        water_mask=water_mask,
        tile_size=int(args.tile_size),
        step=int(args.generated_sample_step),
        pixel_size_m=pixel_size_m,
        global_left=global_left,
        global_top=global_top,
        off_x=off_x,
        off_y=off_y,
        min_height_m=float(args.min_height_m),
        generated_mode=str(args.generated_mode),
        max_generated_tiles=None if args.max_generated_tiles is None else int(args.max_generated_tiles),
    )

    raw_out = args.outdir / "sensaturban_raw_water_removed_world_rgb_binary.ply"
    generated_out = args.outdir / "birmingham_generated_full_scene_world_rgb_binary.ply"
    overlay_out = args.outdir / "sensaturban_raw_water_removed_plus_generated_overlay_world_rgb_binary.ply"

    with raw_out.open("wb") as f_raw, generated_out.open("wb") as f_gen, overlay_out.open("wb") as f_overlay:
        write_ply_header(f_raw, raw_kept_points)
        write_ply_header(f_gen, generated_count)
        write_ply_header(f_overlay, raw_kept_points + generated_count)

        raw_written = 0
        for idx, path in enumerate(raw_block_paths):
            pts, cols = read_xyzrgb(path)
            in_water = raw_points_in_water_mask(
                pts,
                water_mask,
                pixel_size_m=pixel_size_m,
                global_left=global_left,
                global_top=global_top,
                off_x=off_x,
                off_y=off_y,
            )
            keep = ~in_water
            if keep.any():
                kept_pts = pts[keep]
                kept_cols = cols[keep]
                append_xyzrgb(f_raw, kept_pts, kept_cols)
                append_xyzrgb(f_overlay, kept_pts, kept_cols)
                raw_written += int(len(kept_pts))
            print(json.dumps({"phase": "write_raw", "block_index": idx, "block": path.name, "raw_written_points": raw_written}), flush=True)

        generated_written = 0
        generated_tile_stats: list[dict] = []
        processed_tiles = 0
        for tile_index, y0, y1, x0, x1 in iter_tiles(height.shape, int(args.tile_size)):
            if args.max_generated_tiles is not None and processed_tiles >= int(args.max_generated_tiles):
                break
            processed_tiles += 1
            points, colors = generated_tile_arrays(
                rgb_image=rgb_image,
                height=height,
                water_mask=water_mask,
                y0=y0,
                y1=y1,
                x0=x0,
                x1=x1,
                step=int(args.generated_sample_step),
                pixel_size_m=pixel_size_m,
                global_left=global_left,
                global_top=global_top,
                off_x=off_x,
                off_y=off_y,
                min_height_m=float(args.min_height_m),
                generated_mode=str(args.generated_mode),
            )
            if len(points) > 0:
                append_xyzrgb(f_gen, points, colors)
                append_xyzrgb(f_overlay, points, colors)
                generated_written += int(len(points))
            generated_tile_stats.append(
                {
                    "tile_index": tile_index,
                    "xyxy": [x0, y0, x1, y1],
                    "generated_points": int(len(points)),
                }
            )
            if processed_tiles % 8 == 0 or len(points) > 0:
                print(
                    json.dumps(
                        {
                            "phase": "write_generated",
                            "tile_index": tile_index,
                            "processed_tiles": processed_tiles,
                            "generated_written_points": generated_written,
                        }
                    ),
                    flush=True,
                )

    summary = {
        "role": "birmingham_full_overlay_base",
        "definition": "Remove all raw SensatUrban points whose XY projects into the current Stage 3 merged water prefill mask, then append the generated Birmingham full-scene point cloud built from promoted RGB + completed height.",
        "inputs": {
            "rgb": str(args.rgb),
            "height": str(args.height),
            "water_mask": str(args.water_mask),
            "stage1_summary": str(args.stage1_summary),
            "sensat_root": str(args.sensat_root),
            "resolved_raw_blocks": [str(p) for p in raw_block_paths],
        },
        "settings": {
            "pixel_size_m": pixel_size_m,
            "global_top_left_xy": [global_left, global_top],
            "original_canvas_offset_xy": [off_x, off_y],
            "generated_sample_step": int(args.generated_sample_step),
            "tile_size": int(args.tile_size),
            "generated_mode": str(args.generated_mode),
            "min_height_m": float(args.min_height_m),
            "max_generated_tiles": None if args.max_generated_tiles is None else int(args.max_generated_tiles),
            "raw_block_limit": None if args.raw_block_limit is None else int(args.raw_block_limit),
        },
        "counts": {
            "raw_total_points": int(raw_total_points),
            "raw_removed_water_points": int(raw_removed_points),
            "raw_kept_points": int(raw_kept_points),
            "generated_points": int(generated_count),
            "overlay_points": int(raw_kept_points + generated_count),
            "processed_generated_tiles": int(processed_generated_tiles),
            "generated_written_points": int(generated_written),
            "raw_written_points": int(raw_written),
        },
        "outputs": {
            "raw_water_removed_ply": str(raw_out),
            "generated_ply": str(generated_out),
            "overlay_ply": str(overlay_out),
        },
        "raw_block_stats": raw_block_stats,
        "generated_tile_stats_head": generated_tile_stats[:64],
    }
    summary_path = args.outdir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"summary": str(summary_path), **summary["counts"]}, indent=2))


if __name__ == "__main__":
    main()
