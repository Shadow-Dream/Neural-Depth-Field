#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean sparse 3D outliers from an RGB PLY using voxel support.")
    parser.add_argument("--input-ply", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--voxel-size", type=float, default=0.2)
    parser.add_argument("--min-support-points", type=int, default=32)
    parser.add_argument("--min-voxel-count", type=int, default=1)
    return parser.parse_args()


def read_binary_xyzrgb_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as f:
        header_lines: list[str] = []
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError(f"Unexpected EOF while reading header: {path}")
            text = line.decode("ascii", errors="strict").rstrip("\n")
            header_lines.append(text)
            if text == "end_header":
                break

        fmt = None
        vertex_count = None
        props: list[tuple[str, str]] = []
        in_vertex = False
        for line in header_lines:
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element "):
                parts = line.split()
                in_vertex = len(parts) >= 3 and parts[1] == "vertex"
                if in_vertex:
                    vertex_count = int(parts[2])
            elif in_vertex and line.startswith("property "):
                parts = line.split()
                if len(parts) == 3:
                    props.append((parts[1], parts[2]))

        if fmt != "binary_little_endian":
            raise RuntimeError(f"Unsupported PLY format: {fmt}")
        if vertex_count is None:
            raise RuntimeError("Missing vertex count in PLY header")

        type_map = {
            "float": "<f4",
            "float32": "<f4",
            "double": "<f8",
            "uchar": "u1",
            "uint8": "u1",
            "char": "i1",
            "int8": "i1",
            "ushort": "<u2",
            "uint16": "<u2",
            "short": "<i2",
            "int16": "<i2",
            "uint": "<u4",
            "uint32": "<u4",
            "int": "<i4",
            "int32": "<i4",
        }
        dtype = np.dtype([(name, type_map[typ]) for typ, name in props])
        data = np.fromfile(f, dtype=dtype, count=vertex_count)

    points = np.stack(
        [
            np.asarray(data["x"], dtype=np.float32),
            np.asarray(data["y"], dtype=np.float32),
            np.asarray(data["z"], dtype=np.float32),
        ],
        axis=1,
    )
    colors = np.stack(
        [
            np.asarray(data["red"], dtype=np.uint8),
            np.asarray(data["green"], dtype=np.uint8),
            np.asarray(data["blue"], dtype=np.uint8),
        ],
        axis=1,
    )
    return points, colors


def write_binary_xyzrgb_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    assert points.shape[0] == colors.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {points.shape[0]}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    packed = np.empty(points.shape[0], dtype=dtype)
    packed["x"] = points[:, 0].astype(np.float32, copy=False)
    packed["y"] = points[:, 1].astype(np.float32, copy=False)
    packed["z"] = points[:, 2].astype(np.float32, copy=False)
    packed["red"] = colors[:, 0].astype(np.uint8, copy=False)
    packed["green"] = colors[:, 1].astype(np.uint8, copy=False)
    packed["blue"] = colors[:, 2].astype(np.uint8, copy=False)
    with path.open("wb") as f:
        f.write(header)
        packed.tofile(f)


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    points, colors = read_binary_xyzrgb_ply(args.input_ply)
    xyz = points.astype(np.float32, copy=False)
    voxel = float(args.voxel_size)

    mins = xyz.min(axis=0)
    ijk = np.floor((xyz - mins[None, :]) / voxel).astype(np.int32)
    dims = ijk.max(axis=0) + 1
    nx, ny, nz = map(int, dims.tolist())

    flat = ijk[:, 0] + nx * (ijk[:, 1] + ny * ijk[:, 2])
    voxel_ids, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)

    grid = np.zeros((nz, ny, nx), dtype=np.uint16)
    ix = voxel_ids % nx
    iy = (voxel_ids // nx) % ny
    iz = voxel_ids // (nx * ny)
    grid[iz, iy, ix] = np.minimum(counts, np.iinfo(np.uint16).max).astype(np.uint16)

    padded = np.pad(grid, ((1, 1), (1, 1), (1, 1)), mode="constant")
    support = np.zeros_like(grid, dtype=np.uint32)
    for dz in range(3):
        z_slice = slice(dz, dz + nz)
        for dy in range(3):
            y_slice = slice(dy, dy + ny)
            for dx in range(3):
                x_slice = slice(dx, dx + nx)
                support += padded[z_slice, y_slice, x_slice]

    keep_voxel = (grid >= int(args.min_voxel_count)) & (support >= int(args.min_support_points))
    keep_lookup = keep_voxel[iz, iy, ix]
    keep_points = keep_lookup[inverse]

    kept_points = points[keep_points]
    kept_colors = colors[keep_points]
    out_ply = args.outdir / f"{args.tag}.ply"
    write_binary_xyzrgb_ply(out_ply, kept_points, kept_colors)

    summary = {
        "role": "clean_ply_3d_outliers",
        "input_ply": str(args.input_ply),
        "output_ply": str(out_ply),
        "voxel_size": voxel,
        "min_support_points": int(args.min_support_points),
        "min_voxel_count": int(args.min_voxel_count),
        "input_points": int(points.shape[0]),
        "kept_points": int(kept_points.shape[0]),
        "removed_points": int(points.shape[0] - kept_points.shape[0]),
        "removed_ratio": float(1.0 - (kept_points.shape[0] / max(1, points.shape[0]))),
        "grid_dims_zyx": [int(nz), int(ny), int(nx)],
        "occupied_voxels": int(voxel_ids.shape[0]),
        "kept_voxels": int(keep_voxel.sum()),
        "support_stats": {
            "min": int(support[grid > 0].min()),
            "p01": float(np.percentile(support[grid > 0], 1)),
            "p50": float(np.percentile(support[grid > 0], 50)),
            "p99": float(np.percentile(support[grid > 0], 99)),
            "max": int(support[grid > 0].max()),
        },
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
