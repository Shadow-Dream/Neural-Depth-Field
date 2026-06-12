#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData


ROOT = Path("/data/data_jyz/uav/generation_workspace")
PLAN_JSON = ROOT / "outputs/birmingham/stage3/develop/20260602_birmingham_land_tiles_1024_fourview_develop_only_v1/plan.json"
STAGE1_SUMMARY = ROOT / "outputs/birmingham/stage1/02_native_boundary_pad1q_v1/summary.json"
RAW_PLY = ROOT / "outputs/birmingham/stage3/10_birmingham_full_overlay_base_v1/sensaturban_raw_water_removed_world_rgb_binary.ply"
GENERATED_PLY = ROOT / "outputs/birmingham/stage3/16_birmingham_full_overlay_xyz_density_overlap_center_pruned_v1/birmingham_generated_full_scene_xyz_density_pruned_world_rgb_binary.ply"
DEFAULT_OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260603_r00_c06_context_2048_pruned_overlay_extract_v1"

VERTEX_DTYPE = np.dtype(
    [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Develop-only extraction. Export the 2048x2048 context point cloud around the r00_c06 tile center "
            "from the pruned Birmingham overlay."
        )
    )
    parser.add_argument("--plan-json", type=Path, default=PLAN_JSON)
    parser.add_argument("--stage1-summary", type=Path, default=STAGE1_SUMMARY)
    parser.add_argument("--raw-ply", type=Path, default=RAW_PLY)
    parser.add_argument("--generated-ply", type=Path, default=GENERATED_PLY)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--tile-tag", default="r00_c06")
    parser.add_argument("--context-size-px", type=int, default=2048)
    parser.add_argument("--chunk-points", type=int, default=2_000_000)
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


def write_xyzrgb(path: Path, xyzrgb: np.ndarray) -> None:
    with path.open("wb") as f:
        write_ply_header(f, int(len(xyzrgb)))
        xyzrgb.tofile(f)


def pixel_bbox_to_world_edges(
    *,
    pixel_xyxy: list[int],
    pixel_size_m: float,
    global_left: float,
    global_top: float,
    off_x: float,
    off_y: float,
) -> dict[str, float]:
    x0, y0, x1, y1 = pixel_xyxy
    world_x0 = global_left + (x0 - off_x) * pixel_size_m
    world_x1 = global_left + (x1 - off_x) * pixel_size_m
    world_y1 = global_top - (y0 - off_y) * pixel_size_m
    world_y0 = global_top - (y1 - off_y) * pixel_size_m
    return {
        "world_x_min_edge": float(min(world_x0, world_x1)),
        "world_x_max_edge": float(max(world_x0, world_x1)),
        "world_y_min_edge": float(min(world_y0, world_y1)),
        "world_y_max_edge": float(max(world_y0, world_y1)),
    }


def build_context_pixel_bbox(tile_xyxy: list[int], full_w: int, full_h: int, context_size_px: int) -> list[int]:
    x0, y0, x1, y1 = tile_xyxy
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    half = 0.5 * int(context_size_px)
    out_x0 = int(round(cx - half))
    out_y0 = int(round(cy - half))
    out_x0 = min(max(out_x0, 0), max(0, full_w - int(context_size_px)))
    out_y0 = min(max(out_y0, 0), max(0, full_h - int(context_size_px)))
    out_x1 = out_x0 + int(context_size_px)
    out_y1 = out_y0 + int(context_size_px)
    return [out_x0, out_y0, out_x1, out_y1]


def filter_ply_to_bbox(path: Path, bbox_edges: dict[str, float], chunk_points: int) -> np.ndarray:
    ply = PlyData.read(str(path), mmap=True)
    vertex = ply["vertex"].data
    total = len(vertex)
    kept_chunks = []
    x_min = float(bbox_edges["world_x_min_edge"])
    x_max = float(bbox_edges["world_x_max_edge"])
    y_min = float(bbox_edges["world_y_min_edge"])
    y_max = float(bbox_edges["world_y_max_edge"])

    for start in range(0, total, int(chunk_points)):
        stop = min(total, start + int(chunk_points))
        view = vertex[start:stop]
        x = np.asarray(view["x"], dtype=np.float32)
        y = np.asarray(view["y"], dtype=np.float32)
        keep = (x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)
        if not keep.any():
            continue
        chunk = np.empty(int(keep.sum()), dtype=VERTEX_DTYPE)
        chunk["x"] = x[keep]
        chunk["y"] = y[keep]
        chunk["z"] = np.asarray(view["z"], dtype=np.float32)[keep]
        chunk["red"] = np.asarray(view["red"], dtype=np.uint8)[keep]
        chunk["green"] = np.asarray(view["green"], dtype=np.uint8)[keep]
        chunk["blue"] = np.asarray(view["blue"], dtype=np.uint8)[keep]
        kept_chunks.append(chunk)

    if not kept_chunks:
        return np.empty((0,), dtype=VERTEX_DTYPE)
    return np.concatenate(kept_chunks, axis=0)


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    plan = load_json(args.plan_json)
    tile = next((item for item in plan["tiles"] if item["tile_tag"] == args.tile_tag), None)
    if tile is None:
        raise RuntimeError(f"Unknown tile_tag: {args.tile_tag}")

    stage1 = load_json(args.stage1_summary)
    settings = stage1["settings"]
    full_w, full_h = [int(v) for v in settings["padded_size_wh"]]
    pixel_size_m = float(settings["pixel_size_m"])
    global_left, global_top = [float(v) for v in settings["global_top_left_xy"]]
    off_x, off_y = [float(v) for v in settings["original_canvas_offset_xy"]]

    context_pixel_xyxy = build_context_pixel_bbox(
        tile_xyxy=[int(v) for v in tile["pixel_xyxy"]],
        full_w=full_w,
        full_h=full_h,
        context_size_px=int(args.context_size_px),
    )
    bbox_edges = pixel_bbox_to_world_edges(
        pixel_xyxy=context_pixel_xyxy,
        pixel_size_m=pixel_size_m,
        global_left=global_left,
        global_top=global_top,
        off_x=off_x,
        off_y=off_y,
    )

    raw_xyzrgb = filter_ply_to_bbox(args.raw_ply, bbox_edges, int(args.chunk_points))
    generated_xyzrgb = filter_ply_to_bbox(args.generated_ply, bbox_edges, int(args.chunk_points))
    overlay_xyzrgb = np.concatenate([raw_xyzrgb, generated_xyzrgb], axis=0)

    raw_out = args.outdir / f"{args.tile_tag}_context2048_raw_water_removed_world_rgb_binary.ply"
    generated_out = args.outdir / f"{args.tile_tag}_context2048_generated_pruned_world_rgb_binary.ply"
    overlay_out = args.outdir / f"{args.tile_tag}_context2048_overlay_pruned_world_rgb_binary.ply"
    write_xyzrgb(raw_out, raw_xyzrgb)
    write_xyzrgb(generated_out, generated_xyzrgb)
    write_xyzrgb(overlay_out, overlay_xyzrgb)

    summary = {
        "role": "r00_c06_context_2048_pruned_overlay_extract",
        "develop_only": True,
        "do_not_use_as_default": True,
        "inputs": {
            "plan_json": str(args.plan_json),
            "stage1_summary": str(args.stage1_summary),
            "raw_ply": str(args.raw_ply),
            "generated_ply": str(args.generated_ply),
        },
        "selection": {
            "tile_tag": args.tile_tag,
            "tile_pixel_xyxy": tile["pixel_xyxy"],
            "context_size_px": int(args.context_size_px),
            "context_pixel_xyxy": context_pixel_xyxy,
            "context_world_xy_edges": bbox_edges,
        },
        "counts": {
            "raw_points": int(len(raw_xyzrgb)),
            "generated_points": int(len(generated_xyzrgb)),
            "overlay_points": int(len(overlay_xyzrgb)),
        },
        "outputs": {
            "raw_ply": str(raw_out),
            "generated_ply": str(generated_out),
            "overlay_ply": str(overlay_out),
        },
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
