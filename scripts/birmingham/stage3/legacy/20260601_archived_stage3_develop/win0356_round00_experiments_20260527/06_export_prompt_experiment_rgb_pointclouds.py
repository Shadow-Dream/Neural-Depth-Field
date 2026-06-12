#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


Image.MAX_IMAGE_PIXELS = None

WORKSPACE = Path(__file__).resolve().parents[4]
STAGE3 = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527"
PROMPT_ROOT = STAGE3 / "05_prompt_depth_experiments_win0356_v1"
INITIAL_SUMMARY = STAGE3 / "01_initial_input_win0356_v1/summary.json"
REPEAT = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export world-scale RGB PLY point clouds from Stage3 prompt experiment completed elevations."
    )
    parser.add_argument("--prompt-root", type=Path, default=PROMPT_ROOT)
    parser.add_argument("--initial-summary", type=Path, default=INITIAL_SUMMARY)
    parser.add_argument("--repeat", type=int, default=REPEAT)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def valid_height(height: np.ndarray) -> np.ndarray:
    return np.isfinite(height) & (height > 1.0e-6)


def write_binary_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype="<f4")
    rgb = np.asarray(rgb, dtype=np.uint8)
    if xyz.shape[0] != rgb.shape[0]:
        raise ValueError(f"xyz/rgb point count mismatch: {xyz.shape[0]} vs {rgb.shape[0]}")
    vertex = np.empty(
        xyz.shape[0],
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    vertex["x"] = xyz[:, 0]
    vertex["y"] = xyz[:, 1]
    vertex["z"] = xyz[:, 2]
    vertex["red"] = rgb[:, 0]
    vertex["green"] = rgb[:, 1]
    vertex["blue"] = rgb[:, 2]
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


def tile_world_xyz(
    height: np.ndarray,
    valid: np.ndarray,
    tile_box_4k: list[int],
    coord_summary: dict,
) -> np.ndarray:
    coord = coord_summary["coordinate_system"]
    win = coord_summary["window"]
    pixel_size_m = float(coord["pixel_size_m"])
    superres_factor = 4.0
    pixel_size_4k_m = pixel_size_m / superres_factor
    global_left, global_top = [float(v) for v in coord["global_top_left_xy"]]
    off_x, off_y = [float(v) for v in coord["original_canvas_offset_xy"]]
    win_x0 = float(win["x0"])
    win_y0 = float(win["y0"])
    tile_x0, tile_y0, _tile_x1, _tile_y1 = [float(v) for v in tile_box_4k]

    ys, xs = np.nonzero(valid)
    # 4K pixel centers are 1/4 of the original 0.1m grid. Do not apply the
    # original +0.5 pixel-center term again; the 4K center is (index + 0.5) / 4.
    world_x = (
        global_left
        + (win_x0 - off_x) * pixel_size_m
        + (tile_x0 + xs.astype(np.float32) + 0.5) * pixel_size_4k_m
    )
    world_y = (
        global_top
        - (win_y0 - off_y) * pixel_size_m
        - (tile_y0 + ys.astype(np.float32) + 0.5) * pixel_size_4k_m
    )
    world_z = height[ys, xs].astype(np.float32)
    return np.stack([world_x.astype(np.float32), world_y.astype(np.float32), world_z], axis=1)


def export_one(
    *,
    tile: dict,
    strategy: dict,
    prompt_root: Path,
    coord_summary: dict,
    repeat: int,
    force: bool,
) -> dict:
    tile_id = tile["tile_id"]
    strategy_name = strategy["name"]
    tile_dir = prompt_root / "tiles" / tile_id
    rgb_path = Path(tile["rgb"])
    depth_path = tile_dir / "strategies" / strategy_name / f"repeat_{repeat:02d}" / "infinidepth" / "18_completed_elevation.npy"
    ply_path = tile_dir / f"{strategy_name}.ply"
    if ply_path.exists() and not force:
        return {
            "tile_id": tile_id,
            "strategy": strategy_name,
            "repeat": repeat,
            "status": "skipped_exists",
            "rgb": str(rgb_path),
            "completed_elevation": str(depth_path),
            "ply": str(ply_path),
        }
    if not rgb_path.exists():
        raise FileNotFoundError(rgb_path)
    if not depth_path.exists():
        raise FileNotFoundError(depth_path)

    rgb_img = Image.open(rgb_path).convert("RGB")
    rgb = np.asarray(rgb_img, dtype=np.uint8)
    height = np.load(depth_path).astype(np.float32)
    if height.shape != rgb.shape[:2]:
        raise ValueError(f"{tile_id}/{strategy_name}: height {height.shape} does not match rgb {rgb.shape[:2]}")
    valid = valid_height(height)
    xyz = tile_world_xyz(height, valid, tile["box_xyxy_4k"], coord_summary)
    colors = rgb[np.nonzero(valid)]
    write_binary_ply(ply_path, xyz, colors)
    vals = height[valid]
    return {
        "tile_id": tile_id,
        "strategy": strategy_name,
        "repeat": repeat,
        "status": "ok",
        "rgb": str(rgb_path),
        "completed_elevation": str(depth_path),
        "ply": str(ply_path),
        "points": int(xyz.shape[0]),
        "height_min_m": float(vals.min()) if vals.size else None,
        "height_max_m": float(vals.max()) if vals.size else None,
        "world_x_min": float(xyz[:, 0].min()) if xyz.size else None,
        "world_x_max": float(xyz[:, 0].max()) if xyz.size else None,
        "world_y_min": float(xyz[:, 1].min()) if xyz.size else None,
        "world_y_max": float(xyz[:, 1].max()) if xyz.size else None,
        "world_z_min": float(xyz[:, 2].min()) if xyz.size else None,
        "world_z_max": float(xyz[:, 2].max()) if xyz.size else None,
    }


def main() -> int:
    args = parse_args()
    prompt_root = args.prompt_root.resolve()
    summary = read_json(prompt_root / "summary.json")
    coord_summary = read_json(args.initial_summary.resolve())
    records = []
    for tile in summary["selected_tiles"]:
        for strategy in summary["strategies"]:
            records.append(
                export_one(
                    tile=tile,
                    strategy=strategy,
                    prompt_root=prompt_root,
                    coord_summary=coord_summary,
                    repeat=int(args.repeat),
                    force=bool(args.force),
                )
            )

    out = {
        "role": "stage3_prompt_experiment_rgb_pointcloud_exports",
        "prompt_root": str(prompt_root),
        "source_summary": str(prompt_root / "summary.json"),
        "initial_summary": str(args.initial_summary.resolve()),
        "repeat_used": int(args.repeat),
        "coordinate_mode": (
            "world coordinates; x/y from Stage3 initial mapping with 4K pixel size 0.025m; "
            "z is completed elevation in meters"
        ),
        "records": records,
    }
    out_path = prompt_root / "rgb_pointcloud_summary.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"summary": str(out_path), "exports": len(records), "ok": sum(r["status"] == "ok" for r in records)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
