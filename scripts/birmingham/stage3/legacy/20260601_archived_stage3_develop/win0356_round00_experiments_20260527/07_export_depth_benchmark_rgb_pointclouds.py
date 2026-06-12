#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image


Image.MAX_IMAGE_PIXELS = None

WORKSPACE = Path(__file__).resolve().parents[4]
BENCH_ROOT = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/depth_benchmark_round00"
PROMPT_ROOT = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/05_prompt_depth_experiments_win0356_v1"

ROUND00_INPUTS = {
    "win0000": WORKSPACE
    / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round00_inputs/crops/round_next_00_win0000_r00512_01536_c04864_05888_rgb.png",
    "win0002": WORKSPACE
    / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round00_inputs/crops/round_next_01_win0002_r00512_01536_c05888_06912_rgb.png",
    "win0007": WORKSPACE
    / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round00_inputs/crops/round_next_02_win0007_r01024_02048_c06912_07936_rgb.png",
    "win0009": WORKSPACE
    / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round00_inputs/crops/round_next_03_win0009_r01024_02048_c07936_08960_rgb.png",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export RGB PLY point clouds from round00 depth benchmark maps.")
    parser.add_argument("--outdir", type=Path, default=BENCH_ROOT / "pointclouds")
    parser.add_argument("--stride", type=int, default=1, help="Pixel stride. Default exports every valid pixel.")
    parser.add_argument(
        "--z-mode",
        choices=["raw", "robust_norm"],
        default="robust_norm",
        help="raw uses model depth directly; robust_norm maps each depth map p02-p98 into 0..100.",
    )
    parser.add_argument("--norm-z-scale", type=float, default=100.0)
    parser.add_argument("--export-uniform-completion", action="store_true", default=True)
    return parser.parse_args()


def load_depth(path: Path) -> np.ndarray:
    arr = np.asarray(np.load(path), dtype=np.float32).squeeze()
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D depth: {path} got {arr.shape}")
    return arr


def resize_depth(depth: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if depth.shape == (size[1], size[0]):
        return depth
    return np.asarray(Image.fromarray(depth.astype(np.float32), mode="F").resize(size, Image.Resampling.BILINEAR))


def z_values(depth: np.ndarray, mode: str, scale: float) -> tuple[np.ndarray, dict]:
    valid = np.isfinite(depth)
    vals = depth[valid]
    if vals.size == 0:
        raise ValueError("No finite depth values")
    stats = {
        "min": float(vals.min()),
        "max": float(vals.max()),
        "p02": float(np.percentile(vals, 2)),
        "p50": float(np.percentile(vals, 50)),
        "p98": float(np.percentile(vals, 98)),
    }
    if mode == "raw":
        return depth.astype(np.float32), {**stats, "z_mode": mode}
    lo, hi = stats["p02"], stats["p98"]
    z = np.zeros(depth.shape, dtype=np.float32)
    z[valid] = np.clip((depth[valid] - lo) / max(hi - lo, 1.0e-6), 0.0, 1.0) * float(scale)
    return z, {**stats, "z_mode": mode, "z_scale": float(scale), "z_lo": lo, "z_hi": hi}


def write_binary_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype="<f4")
    rgb = np.asarray(rgb, dtype=np.uint8)
    if xyz.shape[0] != rgb.shape[0]:
        raise ValueError(f"xyz/rgb count mismatch: {xyz.shape[0]} vs {rgb.shape[0]}")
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


def export_ortho_pointcloud(
    *,
    rgb_path: Path,
    depth_path: Path,
    out_path: Path,
    method: str,
    window_id: str,
    z_mode: str,
    z_scale: float,
    stride: int,
) -> dict:
    rgb_img = Image.open(rgb_path).convert("RGB")
    rgb = np.asarray(rgb_img)
    depth = resize_depth(load_depth(depth_path), rgb_img.size)
    z, z_stats = z_values(depth, z_mode, z_scale)
    valid = np.isfinite(depth)
    yy, xx = np.mgrid[0 : depth.shape[0] : stride, 0 : depth.shape[1] : stride]
    keep = valid[yy, xx]
    xs = xx[keep].astype(np.float32)
    ys = yy[keep].astype(np.float32)
    zs = z[yy, xx][keep].astype(np.float32)
    colors = rgb[yy, xx][keep]
    xyz = np.stack([xs, ys, zs], axis=1)
    write_binary_ply(out_path, xyz, colors)
    return {
        "method": method,
        "window_id": window_id,
        "rgb": str(rgb_path),
        "depth": str(depth_path),
        "ply": str(out_path),
        "points": int(xyz.shape[0]),
        "shape_hw": [int(depth.shape[0]), int(depth.shape[1])],
        "coordinate_mode": "orthographic_image_grid_x_col_y_row_z_depth",
        "stride": int(stride),
        **z_stats,
    }


def round00_depth_jobs() -> list[tuple[str, str, Path, Path]]:
    jobs: list[tuple[str, str, Path, Path]] = []
    for win, rgb_path in ROUND00_INPUTS.items():
        jobs.append(("da3small", win, rgb_path, BENCH_ROOT / "da3/raw" / f"{win}_da3small_depth.npy"))
        jobs.append(
            (
                "infinidepth_no_prompt",
                win,
                rgb_path,
                BENCH_ROOT / "infinidepth" / f"infinidepth_InfiniDepth_{win}_raw_depth.npy",
            )
        )
    return jobs


def uniform_completion_jobs() -> list[tuple[str, str, Path, Path]]:
    jobs: list[tuple[str, str, Path, Path]] = []
    if not PROMPT_ROOT.exists():
        return jobs
    for depth_path in sorted(PROMPT_ROOT.glob("tiles/*/strategies/original_random1500/repeat_00/infinidepth/18_completed_elevation.npy")):
        tile_dir = depth_path.parents[4]
        tile = tile_dir.name
        rgb_path = tile_dir / "inputs" / f"{tile}_rgb_nb2_4k.png"
        if not rgb_path.exists():
            continue
        safe_tile = re.sub(r"[^A-Za-z0-9_.-]+", "_", tile)
        jobs.append(("infinidepth_uniform_completion", safe_tile, rgb_path, depth_path))
    return jobs


def main() -> int:
    args = parse_args()
    outdir = args.outdir.resolve()
    records = []
    for method, win, rgb_path, depth_path in round00_depth_jobs():
        if not rgb_path.exists() or not depth_path.exists():
            records.append(
                {
                    "method": method,
                    "window_id": win,
                    "rgb": str(rgb_path),
                    "depth": str(depth_path),
                    "status": "missing_input",
                }
            )
            continue
        ply_path = outdir / method / f"{method}_{win}_{args.z_mode}_rgb_pointcloud.ply"
        records.append(
            {
                "status": "ok",
                **export_ortho_pointcloud(
                    rgb_path=rgb_path,
                    depth_path=depth_path,
                    out_path=ply_path,
                    method=method,
                    window_id=win,
                    z_mode=args.z_mode,
                    z_scale=args.norm_z_scale,
                    stride=max(1, int(args.stride)),
                ),
            }
        )

    if args.export_uniform_completion:
        for method, tile, rgb_path, depth_path in uniform_completion_jobs():
            ply_path = outdir / method / f"{method}_{tile}_{args.z_mode}_rgb_pointcloud.ply"
            records.append(
                {
                    "status": "ok",
                    **export_ortho_pointcloud(
                        rgb_path=rgb_path,
                        depth_path=depth_path,
                        out_path=ply_path,
                        method=method,
                        window_id=tile,
                        z_mode=args.z_mode,
                        z_scale=args.norm_z_scale,
                        stride=max(1, int(args.stride)),
                    ),
                    "source_strategy": "original_random1500",
                    "source_repeat": 0,
                    "source_output": "18_completed_elevation.npy",
                }
            )

    summary = {
        "outdir": str(outdir),
        "z_mode": args.z_mode,
        "norm_z_scale": float(args.norm_z_scale),
        "stride": int(args.stride),
        "records": records,
    }
    summary_path = outdir / "pointcloud_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": str(summary_path), "ok": sum(r.get("status") == "ok" for r in records)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
