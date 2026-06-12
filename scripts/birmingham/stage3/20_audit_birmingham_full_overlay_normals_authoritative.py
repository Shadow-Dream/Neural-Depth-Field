#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path("/data/data_jyz/uav/generation_workspace")
DEFAULT_STAGE17 = ROOT / "outputs/birmingham/stage3/17_birmingham_full_overlay_normals_v1/summary.json"
DEFAULT_STAGE18 = ROOT / "outputs/birmingham/stage3/18_birmingham_full_overlay_normals_refined_v1/summary.json"
DEFAULT_STAGE19 = ROOT / "outputs/birmingham/stage3/19_birmingham_full_overlay_normals_refined_residual_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit the current authoritative full-city Birmingham overlay normals set by combining "
            "stage17 baseline, stage18 strict reruns, and any available stage19 residual reruns."
        )
    )
    parser.add_argument("--stage17-summary", type=Path, default=DEFAULT_STAGE17)
    parser.add_argument("--stage18-summary", type=Path, default=DEFAULT_STAGE18)
    parser.add_argument("--stage19-root", type=Path, default=DEFAULT_STAGE19)
    parser.add_argument("--sample-p10-threshold", type=float, default=0.92)
    parser.add_argument("--edge-p10-threshold", type=float, default=0.92)
    parser.add_argument("--sample-ply-points", type=int, default=200000)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def percentile_sorted(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("Empty values")
    if len(values) == 1:
        return float(values[0])
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    frac = pos - lo
    return float(values[lo] * (1.0 - frac) + values[hi] * frac)


def parse_ply_header(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        header_bytes = bytearray()
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Unexpected EOF while reading PLY header: {path}")
            header_bytes.extend(line)
            if line == b"end_header\n":
                break
    header_text = header_bytes.decode("ascii")
    vertex_count = None
    for line in header_text.splitlines():
        if line.startswith("element vertex "):
            vertex_count = int(line.split()[-1])
            break
    if vertex_count is None:
        raise ValueError(f"No vertex count in PLY header: {path}")
    return vertex_count, len(header_bytes)


def sample_merged_ply(path: Path, header_bytes: int, vertex_count: int, sample_points: int) -> dict:
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("nx", "<f4"),
            ("ny", "<f4"),
            ("nz", "<f4"),
        ]
    )
    itemsize = dtype.itemsize
    if vertex_count <= 0:
        raise ValueError(f"Invalid vertex_count={vertex_count} for {path}")
    n = min(int(sample_points), int(vertex_count))
    idx = np.linspace(0, vertex_count - 1, num=n, dtype=np.int64)
    with path.open("rb") as f:
        arr = np.empty(n, dtype=dtype)
        for i, j in enumerate(idx):
            f.seek(header_bytes + int(j) * itemsize)
            arr[i] = np.frombuffer(f.read(itemsize), dtype=dtype, count=1)[0]
    normals = np.column_stack([arr["nx"], arr["ny"], arr["nz"]]).astype(np.float32, copy=False)
    lengths = np.linalg.norm(normals, axis=1)
    finite_xyz = np.isfinite(np.column_stack([arr["x"], arr["y"], arr["z"]])).all(axis=1)
    finite_normals = np.isfinite(normals).all(axis=1)
    return {
        "sample_count": int(n),
        "finite_xyz_all": bool(finite_xyz.all()),
        "finite_normals_all": bool(finite_normals.all()),
        "normal_length_min": float(lengths.min()),
        "normal_length_p01": float(np.percentile(lengths, 1)),
        "normal_length_p50": float(np.percentile(lengths, 50)),
        "normal_length_p99": float(np.percentile(lengths, 99)),
        "normal_length_max": float(lengths.max()),
        "max_abs_unit_error": float(np.abs(lengths - 1.0).max()),
    }


def main() -> None:
    args = parse_args()
    stage17 = load_json(args.stage17_summary)
    stage18 = load_json(args.stage18_summary)
    stage19_summary = load_json(args.stage19_root / "summary.json")

    stage17_map = {tile["tile_key"]: tile for tile in stage17["tiles"]}
    stage18_keys = set(stage18["refined_tile_keys"])
    stage18_reruns_dir = Path(stage18["outputs"]["strict_reruns_dir"])
    stage19_reruns_dir = args.stage19_root / "ultra_reruns"

    rows = []
    source_counts = {"stage17": 0, "stage18": 0, "stage19": 0}
    for key in sorted(stage17_map.keys()):
        if (stage19_reruns_dir / key / "summary.json").exists():
            tile = load_json(stage19_reruns_dir / key / "summary.json")["tiles"][0]
            source = "stage19"
        elif key in stage18_keys:
            tile = load_json(stage18_reruns_dir / key / "summary.json")["tiles"][0]
            source = "stage18"
        else:
            tile = stage17_map[key]
            source = "stage17"
        source_counts[source] += 1
        rows.append(
            {
                "tile_key": key,
                "source": source,
                "point_count_core": int(tile["point_count_core"]),
                "sample_p10": float(tile["sample_abs_dot_vs_exact_p10"]),
                "sample_p50": float(tile["sample_abs_dot_vs_exact_p50"]),
                "sample_p90": float(tile["sample_abs_dot_vs_exact_p90"]),
                "edge_p10": float(tile["edge_validation"]["edge_abs_dot_p10"]) if tile["edge_validation"]["edge_abs_dot_p10"] is not None else None,
                "edge_p50": float(tile["edge_validation"]["edge_abs_dot_p50"]) if tile["edge_validation"]["edge_abs_dot_p50"] is not None else None,
                "edge_p90": float(tile["edge_validation"]["edge_abs_dot_p90"]) if tile["edge_validation"]["edge_abs_dot_p90"] is not None else None,
                "core_ref_p10": float(tile["core_ref_dot_p10"]),
                "unit_error_max": float(tile["unit_error_max"]),
                "finite_normals_ok": bool(tile["finite_normals_ok"]),
                "output_bin": tile["output_bin"],
            }
        )

    sample_p10s = sorted(r["sample_p10"] for r in rows)
    sample_p50s = sorted(r["sample_p50"] for r in rows)
    sample_p90s = sorted(r["sample_p90"] for r in rows)
    edge_p10s = sorted(r["edge_p10"] for r in rows if r["edge_p10"] is not None)
    edge_p50s = sorted(r["edge_p50"] for r in rows if r["edge_p50"] is not None)
    edge_p90s = sorted(r["edge_p90"] for r in rows if r["edge_p90"] is not None)
    core_ref_p10s = sorted(r["core_ref_p10"] for r in rows)

    residual = [
        r for r in rows
        if r["sample_p10"] < float(args.sample_p10_threshold)
        or (r["edge_p10"] is not None and r["edge_p10"] < float(args.edge_p10_threshold))
    ]
    residual.sort(key=lambda r: (r["sample_p10"], 1.0 if r["edge_p10"] is None else r["edge_p10"]))

    worst25 = residual[:25] if residual else sorted(rows, key=lambda r: (r["sample_p10"], 1.0 if r["edge_p10"] is None else r["edge_p10"]))[:25]

    summary = {
        "role": "birmingham_full_overlay_normals_authoritative_audit",
        "inputs": {
            "stage17_summary": str(args.stage17_summary),
            "stage18_summary": str(args.stage18_summary),
            "stage19_root": str(args.stage19_root),
        },
        "thresholds": {
            "sample_p10": float(args.sample_p10_threshold),
            "edge_p10": float(args.edge_p10_threshold),
        },
        "counts": {
            "tile_count": len(rows),
            "source_counts": source_counts,
            "residual_bad_tile_count": len(residual),
            "finite_normals_ok_all_tiles": all(r["finite_normals_ok"] for r in rows),
        },
        "strict_validation": {
            "sample_p10_min": min(sample_p10s),
            "sample_p10_p10": percentile_sorted(sample_p10s, 0.10),
            "sample_p10_p25": percentile_sorted(sample_p10s, 0.25),
            "sample_p10_median": percentile_sorted(sample_p10s, 0.50),
            "sample_p10_p75": percentile_sorted(sample_p10s, 0.75),
            "sample_p10_p90": percentile_sorted(sample_p10s, 0.90),
            "sample_p50_min": min(sample_p50s),
            "sample_p50_median": percentile_sorted(sample_p50s, 0.50),
            "sample_p90_min": min(sample_p90s),
            "sample_p90_median": percentile_sorted(sample_p90s, 0.50),
            "edge_p10_min": min(edge_p10s) if edge_p10s else None,
            "edge_p10_p10": percentile_sorted(edge_p10s, 0.10) if edge_p10s else None,
            "edge_p10_median": percentile_sorted(edge_p10s, 0.50) if edge_p10s else None,
            "edge_p50_min": min(edge_p50s) if edge_p50s else None,
            "edge_p50_median": percentile_sorted(edge_p50s, 0.50) if edge_p50s else None,
            "edge_p90_min": min(edge_p90s) if edge_p90s else None,
            "edge_p90_median": percentile_sorted(edge_p90s, 0.50) if edge_p90s else None,
            "core_ref_p10_min": min(core_ref_p10s),
            "core_ref_p10_median": percentile_sorted(core_ref_p10s, 0.50),
            "max_unit_error_all_tiles": max(r["unit_error_max"] for r in rows),
        },
        "worst_tiles": worst25,
        "residual_bad_tiles": residual,
    }

    merged_ply = Path(stage19_summary["outputs"]["authoritative_overlay_normals_ply"])
    vertex_count_header, header_bytes = parse_ply_header(merged_ply)
    expected_points = int(sum(r["point_count_core"] for r in rows))
    expected_size = header_bytes + expected_points * 27
    summary["merged_ply_validation"] = {
        "path": str(merged_ply),
        "vertex_count_header": int(vertex_count_header),
        "point_count_expected_from_tiles": expected_points,
        "header_matches_expected": bool(vertex_count_header == expected_points),
        "file_size_bytes": int(merged_ply.stat().st_size),
        "expected_file_size_bytes": int(expected_size),
        "file_size_matches_expected": bool(merged_ply.stat().st_size == expected_size),
        "sampled_content": sample_merged_ply(
            merged_ply,
            header_bytes=header_bytes,
            vertex_count=vertex_count_header,
            sample_points=int(args.sample_ply_points),
        ),
    }

    if args.out is not None:
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
