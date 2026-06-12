#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/data/data_jyz/uav/generation_workspace")
BASELINE_SUMMARY = ROOT / "outputs/birmingham/stage3/17_birmingham_full_overlay_normals_v1/summary.json"
REFINED_SUMMARY = ROOT / "outputs/birmingham/stage3/18_birmingham_full_overlay_normals_refined_v1/summary.json"
STRICT_SCRIPT = ROOT / "scripts/stage3/17_estimate_birmingham_full_overlay_normals.py"
DEFAULT_OUTDIR = ROOT / "outputs/birmingham/stage3/19_birmingham_full_overlay_normals_refined_residual_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Third-pass refinement for Birmingham full-city overlay normals. "
            "Start from the current authoritative stage17+stage18 tile set, rerun only residual weak tiles "
            "with stricter parameters, then merge a new authoritative full-city normals PLY."
        )
    )
    parser.add_argument("--baseline-summary", type=Path, default=BASELINE_SUMMARY)
    parser.add_argument("--refined-summary", type=Path, default=REFINED_SUMMARY)
    parser.add_argument("--strict-script", type=Path, default=STRICT_SCRIPT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--sample-p10-threshold", type=float, default=0.92)
    parser.add_argument("--edge-p10-threshold", type=float, default=0.92)
    parser.add_argument("--support-margin-m", type=float, default=8.0)
    parser.add_argument("--support-voxel-m", type=float, default=0.06)
    parser.add_argument("--pc-knn", type=int, default=96)
    parser.add_argument("--vote-knn", type=int, default=32)
    parser.add_argument("--assign-knn", type=int, default=1)
    parser.add_argument("--sample-validate-points", type=int, default=16384)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-tiles", type=int, default=None)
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
                shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)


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


def current_authoritative_tiles(baseline_summary: dict, refined_summary: dict) -> tuple[list[dict], set[str]]:
    baseline_tiles = {tile["tile_key"]: tile for tile in baseline_summary["tiles"]}
    stage18_keys = set(refined_summary["refined_tile_keys"])
    authoritative: list[dict] = []
    for key in sorted(baseline_tiles.keys()):
        if key in stage18_keys:
            s = load_json(
                Path(refined_summary["outputs"]["strict_reruns_dir"]) / key / "summary.json"
            )["tiles"][0]
            authoritative.append(s)
        else:
            authoritative.append(baseline_tiles[key])
    return authoritative, stage18_keys


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    baseline_summary = load_json(args.baseline_summary)
    refined_summary = load_json(args.refined_summary)
    authoritative_tiles, stage18_keys = current_authoritative_tiles(baseline_summary, refined_summary)
    authoritative_map = {tile["tile_key"]: tile for tile in authoritative_tiles}

    residual_keys: list[str] = []
    residual_before: list[dict] = []
    for tile in authoritative_tiles:
        sample_p10 = float(tile["sample_abs_dot_vs_exact_p10"])
        edge_p10_raw = tile["edge_validation"]["edge_abs_dot_p10"]
        edge_p10 = float(edge_p10_raw) if edge_p10_raw is not None else 1.0
        if sample_p10 < float(args.sample_p10_threshold) or edge_p10 < float(args.edge_p10_threshold):
            residual_keys.append(tile["tile_key"])
            residual_before.append(
                {
                    "tile_key": tile["tile_key"],
                    "sample_abs_dot_vs_exact_p10": sample_p10,
                    "edge_abs_dot_p10": edge_p10,
                    "point_count_core": int(tile["point_count_core"]),
                    "source_before": "stage18" if tile["tile_key"] in stage18_keys else "stage17",
                }
            )
    if args.max_tiles is not None:
        residual_keys = residual_keys[: int(args.max_tiles)]
        residual_before = residual_before[: int(args.max_tiles)]

    rerun_root = args.outdir / "ultra_reruns"
    rerun_root.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    rerun_summaries: dict[str, dict] = {}
    if residual_keys:
        with cf.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
            futs = [ex.submit(rerun_one_tile, tile_key, args, rerun_root) for tile_key in residual_keys]
            for fut in cf.as_completed(futs):
                tile_key, tile_summary = fut.result()
                rerun_summaries[tile_key] = tile_summary

    final_tiles: list[dict] = []
    final_compare_rows: list[dict] = []
    residual_set = set(residual_keys)
    for key in sorted(authoritative_map.keys()):
        before = authoritative_map[key]
        after = rerun_summaries[key] if key in residual_set else before
        final_tiles.append(after)
        if key in residual_set:
            final_compare_rows.append(
                {
                    "tile_key": key,
                    "point_count_core": int(after["point_count_core"]),
                    "before_sample_abs_dot_vs_exact_p10": float(before["sample_abs_dot_vs_exact_p10"]),
                    "after_sample_abs_dot_vs_exact_p10": float(after["sample_abs_dot_vs_exact_p10"]),
                    "before_edge_abs_dot_p10": float(before["edge_validation"]["edge_abs_dot_p10"]) if before["edge_validation"]["edge_abs_dot_p10"] is not None else None,
                    "after_edge_abs_dot_p10": float(after["edge_validation"]["edge_abs_dot_p10"]) if after["edge_validation"]["edge_abs_dot_p10"] is not None else None,
                    "before_core_ref_dot_p10": float(before["core_ref_dot_p10"]),
                    "after_core_ref_dot_p10": float(after["core_ref_dot_p10"]),
                }
            )

    final_tiles.sort(key=lambda t: t["tile_key"])
    point_count_total = int(sum(int(tile["point_count_core"]) for tile in final_tiles))
    bin_paths = [Path(tile["output_bin"]) for tile in final_tiles]
    out_ply = args.outdir / "birmingham_full_overlay_xyz_density_pruned_with_normals_authoritative_world_rgb_binary.ply"
    merge_bins_to_ply(bin_paths, point_count_total, out_ply)

    sample_p10s = sorted(float(tile["sample_abs_dot_vs_exact_p10"]) for tile in final_tiles)
    sample_p50s = sorted(float(tile["sample_abs_dot_vs_exact_p50"]) for tile in final_tiles)
    edge_p10s = sorted(float(tile["edge_validation"]["edge_abs_dot_p10"]) for tile in final_tiles if tile["edge_validation"]["edge_abs_dot_p10"] is not None)
    edge_p50s = sorted(float(tile["edge_validation"]["edge_abs_dot_p50"]) for tile in final_tiles if tile["edge_validation"]["edge_abs_dot_p50"] is not None)
    unit_error_max = max(float(tile["unit_error_max"]) for tile in final_tiles)
    finite_normals_ok_all = all(bool(tile["finite_normals_ok"]) for tile in final_tiles)

    worst_tiles = sorted(
        (
            {
                "tile_key": tile["tile_key"],
                "sample_abs_dot_vs_exact_p10": float(tile["sample_abs_dot_vs_exact_p10"]),
                "edge_abs_dot_p10": float(tile["edge_validation"]["edge_abs_dot_p10"]) if tile["edge_validation"]["edge_abs_dot_p10"] is not None else None,
                "core_ref_dot_p10": float(tile["core_ref_dot_p10"]),
                "point_count_core": int(tile["point_count_core"]),
            }
            for tile in final_tiles
        ),
        key=lambda r: (r["sample_abs_dot_vs_exact_p10"], 1.0 if r["edge_abs_dot_p10"] is None else r["edge_abs_dot_p10"]),
    )[:25]

    summary = {
        "role": "birmingham_full_overlay_normals_residual_refined",
        "inputs": {
            "baseline_summary": str(args.baseline_summary),
            "refined_summary": str(args.refined_summary),
        },
        "strict_settings": {
            "sample_p10_threshold": float(args.sample_p10_threshold),
            "edge_p10_threshold": float(args.edge_p10_threshold),
            "support_margin_m": float(args.support_margin_m),
            "support_voxel_m": float(args.support_voxel_m),
            "pc_knn": int(args.pc_knn),
            "vote_knn": int(args.vote_knn),
            "assign_knn": int(args.assign_knn),
            "sample_validate_points": int(args.sample_validate_points),
            "workers": int(args.workers),
        },
        "counts": {
            "baseline_tile_count": len(baseline_summary["tiles"]),
            "stage18_refined_tile_count": len(stage18_keys),
            "stage19_rerun_tile_count": len(residual_keys),
            "point_count_total": point_count_total,
            "finite_normals_ok_all_tiles": bool(finite_normals_ok_all),
        },
        "strict_validation": {
            "worst_sample_abs_dot_vs_exact_p10": sample_p10s[0],
            "median_sample_abs_dot_vs_exact_p10": sample_p10s[len(sample_p10s) // 2],
            "worst_sample_abs_dot_vs_exact_p50": sample_p50s[0],
            "median_sample_abs_dot_vs_exact_p50": sample_p50s[len(sample_p50s) // 2],
            "worst_edge_abs_dot_p10": edge_p10s[0] if edge_p10s else None,
            "median_edge_abs_dot_p10": edge_p10s[len(edge_p10s) // 2] if edge_p10s else None,
            "worst_edge_abs_dot_p50": edge_p50s[0] if edge_p50s else None,
            "median_edge_abs_dot_p50": edge_p50s[len(edge_p50s) // 2] if edge_p50s else None,
            "max_unit_error_all_tiles": unit_error_max,
        },
        "outputs": {
            "authoritative_overlay_normals_ply": str(out_ply),
            "ultra_reruns_dir": str(rerun_root),
        },
        "elapsed_s": time.perf_counter() - started,
        "rerun_tile_keys": residual_keys,
        "rerun_before_after": final_compare_rows,
        "worst_tiles": worst_tiles,
    }
    save_json(args.outdir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
