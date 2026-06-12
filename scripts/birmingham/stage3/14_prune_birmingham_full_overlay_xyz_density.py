#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import laspy
import numpy as np
from PIL import Image
from plyfile import PlyData
from scipy.spatial import cKDTree


Image.MAX_IMAGE_PIXELS = None


ROOT = Path("/data/data_jyz/uav/generation_workspace")
RGB_PATH = ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
HEIGHT_PATH = ROOT / "outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1/height/stage3_d2_fixed_window_completed_height_m.npy"
STAGE1_SUMMARY = ROOT / "outputs/birmingham/stage1/02_native_boundary_pad1q_v1/summary.json"
RAW_PLY = ROOT / "outputs/birmingham/stage3/10_birmingham_full_overlay_base_v1/sensaturban_raw_water_removed_world_rgb_binary.ply"
RAW_TILE_DIR = ROOT / "outputs/birmingham/stage3/14_birmingham_raw_water_removed_tiled_las_v1/tiles"
OUTDIR = ROOT / "outputs/birmingham/stage3/16_birmingham_full_overlay_xyz_density_overlap_center_pruned_v1"

VERTEX_DTYPE = np.dtype(
    [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prune the full-city generated Birmingham overlay by exact xyz neighborhood support: "
            "keep raw points fixed, and keep generated points whose merged(raw+generated) xyz "
            "neighborhood count exceeds the density threshold."
        )
    )
    parser.add_argument("--rgb", type=Path, default=RGB_PATH)
    parser.add_argument("--height", type=Path, default=HEIGHT_PATH)
    parser.add_argument("--stage1-summary", type=Path, default=STAGE1_SUMMARY)
    parser.add_argument("--raw-ply", type=Path, default=RAW_PLY)
    parser.add_argument("--raw-tile-dir", type=Path, default=RAW_TILE_DIR)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--tile-size-px", type=int, default=1024)
    parser.add_argument("--overlap-border-px", type=int)
    parser.add_argument("--density-radius-m", type=float, default=0.45)
    parser.add_argument("--min-neighbors", type=int, default=24)
    parser.add_argument("--min-height-m", type=float, default=1.0e-6)
    parser.add_argument("--max-target-tiles", type=int)
    parser.add_argument("--start-target-tile", type=int, default=0)
    parser.add_argument("--keep-temp", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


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


def append_xyzrgb_body(f, points: np.ndarray, colors: np.ndarray) -> None:
    packed = np.empty(len(points), dtype=VERTEX_DTYPE)
    packed["x"] = points[:, 0]
    packed["y"] = points[:, 1]
    packed["z"] = points[:, 2]
    packed["red"] = colors[:, 0]
    packed["green"] = colors[:, 1]
    packed["blue"] = colors[:, 2]
    packed.tofile(f)


def raw_ply_body_offset_and_count(path: Path) -> tuple[int, int]:
    ply = PlyData.read(str(path), mmap=True)
    count = int(ply["vertex"].count)
    with path.open("rb") as f:
        offset = 0
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError(f"Unexpected EOF while reading header: {path}")
            offset += len(line)
            if line.rstrip(b"\r\n") == b"end_header":
                break
    return offset, count


def copy_file_body(src: Path, dst_file, start_offset: int, chunk_bytes: int = 64 * 1024 * 1024) -> None:
    with src.open("rb") as f:
        f.seek(start_offset)
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            dst_file.write(chunk)


def build_axis_chunks(length: int, tile_size_px: int, overlap_border_px: int) -> list[tuple[int, int, int, int]]:
    prune_chunk_size_px = tile_size_px - 2 * overlap_border_px
    if prune_chunk_size_px <= 0:
        raise ValueError(
            f"tile_size_px must exceed 2 * overlap_border_px, got tile_size_px={tile_size_px}, "
            f"overlap_border_px={overlap_border_px}"
        )
    chunks = []
    prune0 = 0
    while prune0 < length:
        prune1 = min(length, prune0 + prune_chunk_size_px)
        win0 = max(0, prune0 - overlap_border_px)
        win1 = min(length, prune1 + overlap_border_px)
        chunks.append((win0, win1, prune0, prune1))
        prune0 = prune1
    return chunks


def iter_overlap_windows(height_shape: tuple[int, int], tile_size_px: int, overlap_border_px: int):
    h, w = height_shape
    y_chunks = build_axis_chunks(h, tile_size_px, overlap_border_px)
    x_chunks = build_axis_chunks(w, tile_size_px, overlap_border_px)
    tile_index = 0
    for row, (win_y0, win_y1, prune_y0, prune_y1) in enumerate(y_chunks):
        for col, (win_x0, win_x1, prune_x0, prune_x1) in enumerate(x_chunks):
            yield {
                "tile_index": tile_index,
                "row": row,
                "col": col,
                "window_xyxy": [win_x0, win_y0, win_x1, win_y1],
                "prune_xyxy": [prune_x0, prune_y0, prune_x1, prune_y1],
            }
            tile_index += 1


@dataclass(frozen=True)
class RawTileMeta:
    key: str
    path: Path
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    point_count: int


def parse_raw_tile_metas(tile_dir: Path) -> dict[str, RawTileMeta]:
    metas: dict[str, RawTileMeta] = {}
    for path in sorted(tile_dir.glob("tile_r*_c*.las")):
        with laspy.open(path) as src:
            header = src.header
            metas[path.stem] = RawTileMeta(
                key=path.stem,
                path=path,
                bbox_min=np.asarray(header.mins, dtype=np.float32),
                bbox_max=np.asarray(header.maxs, dtype=np.float32),
                point_count=int(header.point_count),
            )
    if not metas:
        raise FileNotFoundError(f"No raw LAS tiles found in {tile_dir}")
    return metas


def overlapping_raw_tiles(metas: dict[str, RawTileMeta], bbox_min_xy: tuple[float, float], bbox_max_xy: tuple[float, float]) -> list[RawTileMeta]:
    x0, y0 = bbox_min_xy
    x1, y1 = bbox_max_xy
    out = []
    for meta in metas.values():
        mx0, my0 = float(meta.bbox_min[0]), float(meta.bbox_min[1])
        mx1, my1 = float(meta.bbox_max[0]), float(meta.bbox_max[1])
        if mx1 < x0 or mx0 > x1 or my1 < y0 or my0 > y1:
            continue
        out.append(meta)
    out.sort(key=lambda item: item.key)
    return out


def read_raw_subset(metas: list[RawTileMeta], bbox_min_xy: tuple[float, float], bbox_max_xy: tuple[float, float]) -> tuple[np.ndarray, int]:
    x0, y0 = bbox_min_xy
    x1, y1 = bbox_max_xy
    chunks = []
    total_seen = 0
    for meta in metas:
        las = laspy.read(meta.path)
        pts = np.stack(
            [
                np.asarray(las.x, dtype=np.float32),
                np.asarray(las.y, dtype=np.float32),
                np.asarray(las.z, dtype=np.float32),
            ],
            axis=1,
        )
        total_seen += int(pts.shape[0])
        keep = (
            (pts[:, 0] >= x0)
            & (pts[:, 0] <= x1)
            & (pts[:, 1] >= y0)
            & (pts[:, 1] <= y1)
        )
        if keep.any():
            chunks.append(pts[keep])
    if not chunks:
        return np.empty((0, 3), dtype=np.float32), total_seen
    return np.concatenate(chunks, axis=0), total_seen


def generated_points_for_tile(
    *,
    rgb: np.ndarray,
    height: np.memmap,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    target_x0: int,
    target_x1: int,
    target_y0: int,
    target_y1: int,
    pixel_size_m: float,
    global_left: float,
    global_top: float,
    off_x: float,
    off_y: float,
    min_height_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    crop_h = np.asarray(height[y0:y1, x0:x1], dtype=np.float32)
    valid = np.isfinite(crop_h) & (crop_h > min_height_m)
    if not valid.any():
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint8),
            np.empty((0,), dtype=bool),
        )
    crop_rgb = rgb[y0:y1, x0:x1]
    xs = np.arange(x0, x1, dtype=np.float64)
    ys = np.arange(y0, y1, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    world_x = global_left + ((grid_x - off_x) + 0.5) * pixel_size_m
    world_y = global_top - ((grid_y - off_y) + 0.5) * pixel_size_m
    points = np.stack([world_x[valid], world_y[valid], crop_h[valid]], axis=1).astype(np.float32)
    colors = crop_rgb[valid]

    target_mask = (
        (grid_x >= float(target_x0))
        & (grid_x < float(target_x1))
        & (grid_y >= float(target_y0))
        & (grid_y < float(target_y1))
    )
    target_points = target_mask[valid]
    return points, colors, target_points


def write_vertex_bin(path: Path, points: np.ndarray, colors: np.ndarray) -> int:
    packed = np.empty(len(points), dtype=VERTEX_DTYPE)
    packed["x"] = points[:, 0]
    packed["y"] = points[:, 1]
    packed["z"] = points[:, 2]
    packed["red"] = colors[:, 0]
    packed["green"] = colors[:, 1]
    packed["blue"] = colors[:, 2]
    with path.open("wb") as f:
        packed.tofile(f)
    return int(len(points))


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    temp_dir = args.outdir / "generated_kept_tile_bins"
    temp_dir.mkdir(parents=True, exist_ok=True)

    stage1 = load_json(args.stage1_summary)
    settings = stage1["settings"]
    pixel_size_m = float(settings["pixel_size_m"])
    global_left, global_top = [float(v) for v in settings["global_top_left_xy"]]
    off_x, off_y = [float(v) for v in settings["original_canvas_offset_xy"]]

    rgb = np.asarray(Image.open(args.rgb).convert("RGB"), dtype=np.uint8)
    height = np.load(args.height, mmap_mode="r")
    if height.ndim != 2:
        raise ValueError(f"Expected 2D height raster, got shape {height.shape}")
    if rgb.shape[:2] != height.shape:
        raise ValueError(f"RGB/height mismatch: rgb={rgb.shape[:2]} height={height.shape}")

    raw_tile_metas = parse_raw_tile_metas(args.raw_tile_dir)
    radius = float(args.density_radius_m)
    pixel_margin = int(math.ceil(radius / pixel_size_m))
    overlap_border_px = int(args.overlap_border_px) if args.overlap_border_px is not None else pixel_margin
    if overlap_border_px < pixel_margin:
        raise ValueError(
            f"overlap_border_px must be >= pixel_margin so the prune region has full xyz support: "
            f"overlap_border_px={overlap_border_px}, pixel_margin={pixel_margin}"
        )
    prune_chunk_size_px = int(args.tile_size_px) - 2 * overlap_border_px
    if prune_chunk_size_px <= 0:
        raise ValueError(
            f"tile_size_px must exceed 2 * overlap_border_px, got tile_size_px={args.tile_size_px}, "
            f"overlap_border_px={overlap_border_px}"
        )

    total_generated_input = 0
    total_generated_kept = 0
    total_raw_subset_seen = 0
    total_raw_subset_used = 0
    tile_rows = []
    temp_bins: list[tuple[int, Path, int]] = []

    processed_tiles = 0
    for window in iter_overlap_windows(height.shape, int(args.tile_size_px), overlap_border_px):
        tile_index = int(window["tile_index"])
        if tile_index < int(args.start_target_tile):
            continue
        if args.max_target_tiles is not None and processed_tiles >= int(args.max_target_tiles):
            break
        processed_tiles += 1

        win_x0, win_y0, win_x1, win_y1 = [int(v) for v in window["window_xyxy"]]
        prune_x0, prune_y0, prune_x1, prune_y1 = [int(v) for v in window["prune_xyxy"]]

        gen_points, gen_colors, is_target = generated_points_for_tile(
            rgb=rgb,
            height=height,
            x0=win_x0,
            x1=win_x1,
            y0=win_y0,
            y1=win_y1,
            target_x0=prune_x0,
            target_x1=prune_x1,
            target_y0=prune_y0,
            target_y1=prune_y1,
            pixel_size_m=pixel_size_m,
            global_left=global_left,
            global_top=global_top,
            off_x=off_x,
            off_y=off_y,
            min_height_m=float(args.min_height_m),
        )
        target_points = gen_points[is_target]
        target_colors = gen_colors[is_target]
        target_count = int(target_points.shape[0])
        total_generated_input += target_count

        world_x0 = global_left + ((win_x0 - off_x) + 0.5) * pixel_size_m
        world_x1 = global_left + (((win_x1 - 1) - off_x) + 0.5) * pixel_size_m
        world_y0 = global_top - (((win_y1 - 1) - off_y) + 0.5) * pixel_size_m
        world_y1 = global_top - ((win_y0 - off_y) + 0.5) * pixel_size_m
        bbox_min_xy = (min(world_x0, world_x1), min(world_y0, world_y1))
        bbox_max_xy = (max(world_x0, world_x1), max(world_y0, world_y1))

        overlapping = overlapping_raw_tiles(raw_tile_metas, bbox_min_xy, bbox_max_xy)
        raw_subset, raw_seen = read_raw_subset(overlapping, bbox_min_xy, bbox_max_xy)
        total_raw_subset_seen += raw_seen
        total_raw_subset_used += int(raw_subset.shape[0])

        if target_count == 0:
            kept_points = np.empty((0, 3), dtype=np.float32)
            kept_colors = np.empty((0, 3), dtype=np.uint8)
            kept_count = 0
        else:
            merged_points = np.concatenate([raw_subset, gen_points], axis=0)
            tree = cKDTree(merged_points.astype(np.float64, copy=False))
            counts = tree.query_ball_point(
                target_points.astype(np.float64, copy=False),
                r=radius,
                return_length=True,
                workers=-1,
            )
            keep = counts >= int(args.min_neighbors)
            kept_points = target_points[keep]
            kept_colors = target_colors[keep]
            kept_count = int(kept_points.shape[0])

        total_generated_kept += kept_count
        bin_path = temp_dir / f"tile_{tile_index:03d}.bin"
        write_vertex_bin(bin_path, kept_points, kept_colors)
        temp_bins.append((tile_index, bin_path, kept_count))

        row = {
            "tile_index": tile_index,
            "row": int(window["row"]),
            "col": int(window["col"]),
            "window_xyxy": [win_x0, win_y0, win_x1, win_y1],
            "prune_xyxy": [prune_x0, prune_y0, prune_x1, prune_y1],
            "raw_tile_keys": [meta.key for meta in overlapping],
            "raw_points_bbox_used": int(raw_subset.shape[0]),
            "generated_points_target": target_count,
            "generated_points_kept": kept_count,
            "generated_points_removed": int(target_count - kept_count),
            "generated_keep_ratio": float(kept_count / max(1, target_count)),
        }
        tile_rows.append(row)
        print(json.dumps({"phase": "prune_tile", **row}), flush=True)

    total_generated_removed = total_generated_input - total_generated_kept
    generated_pruned_ply = args.outdir / "birmingham_generated_full_scene_xyz_density_pruned_world_rgb_binary.ply"
    overlay_pruned_ply = args.outdir / "sensaturban_raw_water_removed_plus_generated_overlay_xyz_density_pruned_world_rgb_binary.ply"

    with generated_pruned_ply.open("wb") as f:
        write_ply_header(f, total_generated_kept)
        for _, bin_path, _ in sorted(temp_bins):
            with bin_path.open("rb") as src:
                shutil.copyfileobj(src, f, length=64 * 1024 * 1024)

    raw_body_offset, raw_vertex_count = raw_ply_body_offset_and_count(args.raw_ply)
    with overlay_pruned_ply.open("wb") as f:
        write_ply_header(f, raw_vertex_count + total_generated_kept)
        copy_file_body(args.raw_ply, f, raw_body_offset)
        for _, bin_path, _ in sorted(temp_bins):
            with bin_path.open("rb") as src:
                shutil.copyfileobj(src, f, length=64 * 1024 * 1024)

    summary = {
        "role": "birmingham_full_overlay_xyz_density_pruned",
        "inputs": {
            "rgb": str(args.rgb),
            "height": str(args.height),
            "stage1_summary": str(args.stage1_summary),
            "raw_ply": str(args.raw_ply),
            "raw_tile_dir": str(args.raw_tile_dir),
        },
        "algorithm": {
            "name": "keep_raw_fixed__prune_generated_by_merged_xyz_density_only__overlap_center_only",
            "steps": [
                "Keep all raw SensatUrban water-removed points unchanged.",
                "Split the full raster into contiguous prune chunks, and surround each chunk with a non-prunable overlap border.",
                "For each processing window, count exact xyz neighbors in merged(raw + generated-window).",
                "Keep generated points in the prune chunk whose merged xyz neighborhood count is at least the density threshold.",
                "Never delete generated points that only lie in the overlap border of the current window.",
                "Rebuild overlay as raw + kept generated points.",
            ],
            "density_radius_m": radius,
            "min_neighbors": int(args.min_neighbors),
            "tile_size_px": int(args.tile_size_px),
            "overlap_border_px": overlap_border_px,
            "prune_chunk_size_px": prune_chunk_size_px,
            "pixel_margin": pixel_margin,
            "min_height_m": float(args.min_height_m),
        },
        "counts": {
            "raw_points_kept": raw_vertex_count,
            "generated_points_input": int(total_generated_input),
            "generated_points_kept": int(total_generated_kept),
            "generated_points_removed": int(total_generated_removed),
            "generated_removed_ratio": float(total_generated_removed / max(1, total_generated_input)),
            "overlay_points_input": int(raw_vertex_count + total_generated_input),
            "overlay_points_kept": int(raw_vertex_count + total_generated_kept),
            "overlay_points_removed": int(total_generated_removed),
            "processed_target_tiles": processed_tiles,
            "raw_points_seen_in_overlapping_tiles": int(total_raw_subset_seen),
            "raw_points_used_after_xy_bbox_filter": int(total_raw_subset_used),
        },
        "outputs": {
            "generated_pruned_ply": str(generated_pruned_ply),
            "overlay_pruned_ply": str(overlay_pruned_ply),
            "temp_tile_bins_dir": str(temp_dir),
        },
        "tile_rows": tile_rows,
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    if not args.keep_temp:
        shutil.rmtree(temp_dir)


if __name__ == "__main__":
    main()
