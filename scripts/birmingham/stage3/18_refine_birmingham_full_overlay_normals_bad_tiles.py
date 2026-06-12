#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/data/data_jyz/uav/generation_workspace")
BASELINE_DIR = ROOT / "outputs/birmingham/stage3/17_birmingham_full_overlay_normals_v1"
STRICT_SCRIPT = ROOT / "scripts/stage3/17_estimate_birmingham_full_overlay_normals.py"
DEFAULT_OUTDIR = ROOT / "outputs/birmingham/stage3/18_birmingham_full_overlay_normals_refined_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Refine low-quality full-city overlay-normal tiles with stricter parameters, then merge a final "
            "normals-bearing overlay PLY that prefers refined bins over the baseline run."
        )
    )
    parser.add_argument("--baseline-dir", type=Path, default=BASELINE_DIR)
    parser.add_argument("--strict-script", type=Path, default=STRICT_SCRIPT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--sample-p10-threshold", type=float, default=0.92)
    parser.add_argument("--edge-p10-threshold", type=float, default=0.92)
    parser.add_argument("--support-margin-m", type=float, default=4.0)
    parser.add_argument("--support-voxel-m", type=float, default=0.12)
    parser.add_argument("--pc-knn", type=int, default=48)
    parser.add_argument("--vote-knn", type=int, default=16)
    parser.add_argument("--assign-knn", type=int, default=1)
    parser.add_argument("--sample-validate-points", type=int, default=8192)
    parser.add_argument("--max-tiles", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def merge_bins_to_ply(bin_paths: list[Path], point_count: int, out_ply: Path) -> None:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {point_count}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "end_header\n"
    ).encode("ascii")
    with out_ply.open("wb") as fout:
        fout.write(header)
        for path in bin_paths:
            with path.open("rb") as fin:
                while True:
                    chunk = fin.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    fout.write(chunk)


def rerun_one_tile(tile_key: str, args: argparse.Namespace, rerun_root: Path) -> tuple[str, dict]:
    run_dir = rerun_root / tile_key
    cmd = [
        sys.executable,
        str(args.strict_script),
        "--pilot-tiles", tile_key,
        "--skip-merge",
        "--support-margin-m", str(args.support_margin_m),
        "--support-voxel-m", str(args.support_voxel_m),
        "--pc-knn", str(args.pc_knn),
        "--vote-knn", str(args.vote_knn),
        "--assign-knn", str(args.assign_knn),
        "--sample-validate-points", str(args.sample_validate_points),
        "--outdir", str(run_dir),
    ]
    subprocess.run(cmd, check=True)
    rerun_summary = load_json(run_dir / "summary.json")
    return tile_key, rerun_summary["tiles"][0]


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    tile_summary_paths = sorted(glob.glob(str(args.baseline_dir / "tile_runs" / "*" / "summary.json")))
    if not tile_summary_paths:
        raise FileNotFoundError(f"No baseline tile summaries found under {args.baseline_dir}")
    baseline_tiles = [load_json(Path(p)) for p in tile_summary_paths]
    baseline_tiles.sort(key=lambda d: d["tile_key"])

    selected = []
    for tile in baseline_tiles:
        sample_p10 = float(tile["sample_abs_dot_vs_exact_p10"])
        edge_p10 = tile["edge_validation"]["edge_abs_dot_p10"]
        edge_p10 = float(edge_p10) if edge_p10 is not None else 1.0
        if sample_p10 < float(args.sample_p10_threshold) or edge_p10 < float(args.edge_p10_threshold):
            selected.append(tile["tile_key"])
    if args.max_tiles is not None:
        selected = selected[: int(args.max_tiles)]

    rerun_root = args.outdir / "strict_reruns"
    rerun_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    refined_summaries: dict[str, dict] = {}

    if selected:
        with cf.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
            futs = [ex.submit(rerun_one_tile, tile_key, args, rerun_root) for tile_key in selected]
            for fut in cf.as_completed(futs):
                tile_key, refined = fut.result()
                refined_summaries[tile_key] = refined

    final_tiles = []
    selected_set = set(selected)
    for tile in baseline_tiles:
        if tile["tile_key"] in selected_set:
            final_tiles.append(refined_summaries[tile["tile_key"]])
        else:
            final_tiles.append(tile)
    final_tiles.sort(key=lambda d: d["tile_key"])

    bin_paths = [Path(tile["output_bin"]) for tile in final_tiles]
    point_count_total = int(sum(int(tile["point_count_core"]) for tile in final_tiles))
    out_ply = args.outdir / "birmingham_full_overlay_xyz_density_pruned_with_normals_refined_world_rgb_binary.ply"
    merge_bins_to_ply(bin_paths, point_count_total, out_ply)

    final_sample_p10 = sorted(float(tile["sample_abs_dot_vs_exact_p10"]) for tile in final_tiles)
    final_edge_p10 = sorted(float(tile["edge_validation"]["edge_abs_dot_p10"]) for tile in final_tiles if tile["edge_validation"]["edge_abs_dot_p10"] is not None)
    summary = {
        "role": "birmingham_full_overlay_normals_refined",
        "baseline_dir": str(args.baseline_dir),
        "strict_settings": {
            "sample_p10_threshold": float(args.sample_p10_threshold),
            "edge_p10_threshold": float(args.edge_p10_threshold),
            "support_margin_m": float(args.support_margin_m),
            "support_voxel_m": float(args.support_voxel_m),
            "pc_knn": int(args.pc_knn),
            "vote_knn": int(args.vote_knn),
            "assign_knn": int(args.assign_knn),
            "sample_validate_points": int(args.sample_validate_points),
        },
        "counts": {
            "baseline_tile_count": len(baseline_tiles),
            "refined_tile_count": len(selected),
            "point_count_total": point_count_total,
        },
        "strict_validation": {
            "worst_sample_abs_dot_vs_exact_p10": final_sample_p10[0],
            "median_sample_abs_dot_vs_exact_p10": final_sample_p10[len(final_sample_p10) // 2],
            "worst_edge_abs_dot_p10": final_edge_p10[0] if final_edge_p10 else None,
            "median_edge_abs_dot_p10": final_edge_p10[len(final_edge_p10) // 2] if final_edge_p10 else None,
        },
        "outputs": {
            "refined_overlay_normals_ply": str(out_ply),
            "strict_reruns_dir": str(rerun_root),
        },
        "elapsed_s": time.perf_counter() - started,
        "refined_tile_keys": selected,
    }
    save_json(args.outdir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
