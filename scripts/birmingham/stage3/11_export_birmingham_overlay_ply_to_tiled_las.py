#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import laspy
import numpy as np
from plyfile import PlyData


ROOT = Path("/data/data_jyz/uav/generation_workspace")
DEFAULT_OVERLAY_PLY = (
    ROOT
    / "outputs/birmingham/stage3/10_birmingham_full_overlay_base_v1"
    / "sensaturban_raw_water_removed_plus_generated_overlay_world_rgb_binary.ply"
)
DEFAULT_STAGE1_SUMMARY = ROOT / "outputs/birmingham/stage1/02_native_boundary_pad1q_v1/summary.json"
DEFAULT_OUTDIR = ROOT / "outputs/birmingham/stage3/11_birmingham_overlay_tiled_las_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export the accepted Birmingham full-scene overlay PLY into world-XY tiled LAS files "
            "so PotreeConverter can build an out-of-core octree scene."
        )
    )
    parser.add_argument("--overlay-ply", type=Path, default=DEFAULT_OVERLAY_PLY)
    parser.add_argument("--stage1-summary", type=Path, default=DEFAULT_STAGE1_SUMMARY)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--tile-size-m", type=float, default=128.0)
    parser.add_argument("--las-scale", type=float, default=0.001)
    parser.add_argument("--chunk-points", type=int, default=2_000_000)
    parser.add_argument(
        "--sample-step",
        type=int,
        default=1,
        help="Keep one point every N points from the overlay PLY. Use >1 for faster benchmarking exports.",
    )
    parser.add_argument("--max-chunks", type=int)
    parser.add_argument("--min-z", type=float)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def world_bounds_from_stage1(summary: dict) -> dict[str, float]:
    settings = summary["settings"]
    pixel_size = float(settings["pixel_size_m"])
    global_left, global_top = map(float, settings["global_top_left_xy"])
    padded_w, padded_h = map(int, settings["padded_size_wh"])
    off_x, off_y = map(float, settings["original_canvas_offset_xy"])

    world_left = global_left - off_x * pixel_size
    world_top = global_top + off_y * pixel_size
    world_right = world_left + padded_w * pixel_size
    world_bottom = world_top - padded_h * pixel_size

    return {
        "pixel_size_m": pixel_size,
        "world_left": world_left,
        "world_top": world_top,
        "world_right": world_right,
        "world_bottom": world_bottom,
        "padded_width_px": padded_w,
        "padded_height_px": padded_h,
        "offset_x_px": off_x,
        "offset_y_px": off_y,
    }


class TileLasWriter:
    def __init__(self, path: Path, *, scale: float, x_offset: float, y_offset: float, z_offset: float) -> None:
        self.path = path
        self.header = laspy.LasHeader(point_format=3, version="1.4")
        self.header.scales = np.array([scale, scale, scale], dtype=np.float64)
        self.header.offsets = np.array([x_offset, y_offset, z_offset], dtype=np.float64)
        self.writer = laspy.open(str(path), mode="w", header=self.header)
        self.point_count = 0

    def write(self, points_xyz: np.ndarray, colors_rgb: np.ndarray) -> None:
        record = laspy.ScaleAwarePointRecord.zeros(len(points_xyz), header=self.header)
        record.x = np.asarray(points_xyz[:, 0], dtype=np.float64)
        record.y = np.asarray(points_xyz[:, 1], dtype=np.float64)
        record.z = np.asarray(points_xyz[:, 2], dtype=np.float64)
        colors_16 = np.asarray(colors_rgb, dtype=np.uint16) * 257
        record.red = colors_16[:, 0]
        record.green = colors_16[:, 1]
        record.blue = colors_16[:, 2]
        self.writer.write_points(record)
        self.point_count += len(points_xyz)

    def close(self) -> None:
        self.writer.close()


def chunk_slice(start: int, stop: int, sample_step: int) -> slice:
    if sample_step <= 1:
        return slice(start, stop)
    first = (sample_step - (start % sample_step)) % sample_step
    return slice(start + first, stop, sample_step)


def main() -> None:
    args = parse_args()
    started = time.perf_counter()

    args.outdir.mkdir(parents=True, exist_ok=True)
    tiles_dir = args.outdir / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    stage1 = load_json(args.stage1_summary)
    bounds = world_bounds_from_stage1(stage1)
    world_left = bounds["world_left"]
    world_top = bounds["world_top"]
    world_right = bounds["world_right"]
    world_bottom = bounds["world_bottom"]

    tile_cols = int(math.ceil((world_right - world_left) / args.tile_size_m))
    tile_rows = int(math.ceil((world_top - world_bottom) / args.tile_size_m))

    ply = PlyData.read(str(args.overlay_ply), mmap=True)
    vertex = ply["vertex"].data
    total_points = len(vertex)

    writers: dict[tuple[int, int], TileLasWriter] = {}
    tile_counts: dict[tuple[int, int], int] = defaultdict(int)
    chunks_processed = 0
    points_seen = 0
    points_sampled = 0
    points_written = 0
    points_outside_bounds = 0
    points_filtered_min_z = 0

    try:
        for start in range(0, total_points, args.chunk_points):
            if args.max_chunks is not None and chunks_processed >= args.max_chunks:
                break

            stop = min(total_points, start + args.chunk_points)
            raw_count = stop - start
            points_seen += raw_count
            view = vertex[chunk_slice(start, stop, args.sample_step)]
            chunks_processed += 1

            if len(view) == 0:
                continue

            x = np.asarray(view["x"], dtype=np.float64)
            y = np.asarray(view["y"], dtype=np.float64)
            z = np.asarray(view["z"], dtype=np.float64)
            colors = np.stack(
                [
                    np.asarray(view["red"], dtype=np.uint8),
                    np.asarray(view["green"], dtype=np.uint8),
                    np.asarray(view["blue"], dtype=np.uint8),
                ],
                axis=1,
            )
            points_sampled += len(x)

            valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
            if args.min_z is not None:
                min_z_valid = z >= args.min_z
                points_filtered_min_z += int((valid & ~min_z_valid).sum())
                valid &= min_z_valid
            if not valid.all():
                x = x[valid]
                y = y[valid]
                z = z[valid]
                colors = colors[valid]

            if len(x) == 0:
                continue

            cols = np.floor((x - world_left) / args.tile_size_m).astype(np.int64)
            rows = np.floor((world_top - y) / args.tile_size_m).astype(np.int64)
            inside = (cols >= 0) & (cols < tile_cols) & (rows >= 0) & (rows < tile_rows)

            if not inside.all():
                points_outside_bounds += int((~inside).sum())
                x = x[inside]
                y = y[inside]
                z = z[inside]
                colors = colors[inside]
                cols = cols[inside]
                rows = rows[inside]

            if len(x) == 0:
                continue

            points = np.stack([x, y, z], axis=1).astype(np.float32, copy=False)
            tile_ids = rows * tile_cols + cols

            for tile_id in np.unique(tile_ids):
                mask = tile_ids == tile_id
                tile_points = points[mask]
                tile_colors = colors[mask]
                row = int(tile_id // tile_cols)
                col = int(tile_id % tile_cols)
                key = (row, col)

                writer = writers.get(key)
                if writer is None:
                    tile_min_x = world_left + col * args.tile_size_m
                    tile_max_y = world_top - row * args.tile_size_m
                    writer = TileLasWriter(
                        tiles_dir / f"tile_r{row:03d}_c{col:03d}.las",
                        scale=args.las_scale,
                        x_offset=tile_min_x,
                        y_offset=tile_max_y - args.tile_size_m,
                        z_offset=0.0,
                    )
                    writers[key] = writer

                writer.write(tile_points, tile_colors)
                count = len(tile_points)
                tile_counts[key] += count
                points_written += count

    finally:
        for writer in writers.values():
            writer.close()

    elapsed_s = time.perf_counter() - started
    active_tiles = [
        {
            "row": row,
            "col": col,
            "filename": f"tile_r{row:03d}_c{col:03d}.las",
            "points": count,
        }
        for (row, col), count in sorted(tile_counts.items())
    ]

    summary = {
        "role": "birmingham_overlay_ply_to_tiled_las",
        "inputs": {
            "overlay_ply": str(args.overlay_ply),
            "stage1_summary": str(args.stage1_summary),
        },
        "settings": {
            "tile_size_m": args.tile_size_m,
            "las_scale": args.las_scale,
            "chunk_points": args.chunk_points,
            "sample_step": args.sample_step,
            "max_chunks": args.max_chunks,
            "min_z": args.min_z,
        },
        "world_bounds": bounds,
        "tile_grid": {
            "tile_cols": tile_cols,
            "tile_rows": tile_rows,
            "possible_tile_count": tile_cols * tile_rows,
        },
        "counts": {
            "overlay_points_total": int(total_points),
            "raw_points_seen": int(points_seen),
            "sampled_points_considered": int(points_sampled),
            "points_written": int(points_written),
            "points_outside_bounds": int(points_outside_bounds),
            "points_filtered_min_z": int(points_filtered_min_z),
            "active_tile_count": len(active_tiles),
            "chunks_processed": chunks_processed,
        },
        "outputs": {
            "tiles_dir": str(tiles_dir),
        },
        "active_tiles_head": active_tiles[:20],
        "elapsed_s": elapsed_s,
    }

    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
