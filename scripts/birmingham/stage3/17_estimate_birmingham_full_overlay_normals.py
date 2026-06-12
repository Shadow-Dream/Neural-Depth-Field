#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import laspy
import numpy as np
from scipy.spatial import cKDTree


ROOT = Path("/data/data_jyz/uav/generation_workspace")
DEFAULT_TILES_DIR = ROOT / "outputs/birmingham/stage3/develop/20260603_pruned_overlay_tiled_las_develop_only_v1/tiles"
DEFAULT_HEIGHT = ROOT / "outputs/birmingham/stage3/develop/CURRENT_FULL_GENERATED_HEIGHT.npy"
DEFAULT_STAGE1_SUMMARY = ROOT / "outputs/birmingham/stage1/02_native_boundary_pad1q_v1/summary.json"
DEFAULT_OUTDIR = ROOT / "outputs/birmingham/stage3/17_birmingham_full_overlay_normals_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate full-city normals for the current Birmingham pruned overlay point cloud. "
            "The pipeline is tilewise and resumable: expand each core LAS tile with a narrow support border, "
            "build a voxel support cloud, estimate PCA normals on support points, orient them with dense full-city "
            "generated raster normals plus neighbor voting, assign normals back to every original point, "
            "run strict validation, and merge all tiles into one normals-bearing binary PLY."
        )
    )
    parser.add_argument("--tiles-dir", type=Path, default=DEFAULT_TILES_DIR)
    parser.add_argument("--height", type=Path, default=DEFAULT_HEIGHT)
    parser.add_argument("--stage1-summary", type=Path, default=DEFAULT_STAGE1_SUMMARY)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--support-margin-m", type=float, default=2.0)
    parser.add_argument("--support-voxel-m", type=float, default=0.25)
    parser.add_argument("--pc-knn", type=int, default=24)
    parser.add_argument("--vote-knn", type=int, default=8)
    parser.add_argument("--assign-knn", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=100000)
    parser.add_argument("--pilot-tiles", nargs="*", default=None, help="Optional subset like tile_r003_c005 tile_r003_c006")
    parser.add_argument("--max-tiles", type=int, default=None)
    parser.add_argument("--sample-validate-points", type=int, default=4096)
    parser.add_argument("--edge-strip-m", type=float, default=1.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-merge", action="store_true")
    return parser.parse_args()


@dataclass(frozen=True)
class TileMeta:
    key: str
    row: int
    col: int
    path: Path
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    point_count: int


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def safe_unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(n, 1.0e-8, None)


def parse_tile_metas(tiles_dir: Path) -> list[TileMeta]:
    metas: list[TileMeta] = []
    for path in sorted(tiles_dir.glob("tile_r*_c*.las")):
        parts = path.stem.split("_")
        row = int(parts[1][1:])
        col = int(parts[2][1:])
        with laspy.open(path) as src:
            header = src.header
            metas.append(
                TileMeta(
                    key=path.stem,
                    row=row,
                    col=col,
                    path=path,
                    bbox_min=np.asarray(header.mins, dtype=np.float32),
                    bbox_max=np.asarray(header.maxs, dtype=np.float32),
                    point_count=int(header.point_count),
                )
            )
    if not metas:
        raise FileNotFoundError(f"No LAS tiles found in {tiles_dir}")
    return metas


def tile_lookup(metas: list[TileMeta]) -> dict[tuple[int, int], TileMeta]:
    return {(m.row, m.col): m for m in metas}


def read_las_xyz_rgb(path: Path) -> tuple[np.ndarray, np.ndarray]:
    las = laspy.read(path)
    xyz = np.stack(
        [
            np.asarray(las.x, dtype=np.float32),
            np.asarray(las.y, dtype=np.float32),
            np.asarray(las.z, dtype=np.float32),
        ],
        axis=1,
    )
    rgb = np.stack(
        [
            np.asarray(las.red, dtype=np.uint16) // 257,
            np.asarray(las.green, dtype=np.uint16) // 257,
            np.asarray(las.blue, dtype=np.uint16) // 257,
        ],
        axis=1,
    ).astype(np.uint8, copy=False)
    return xyz, rgb


def filter_xy_bbox(xyz: np.ndarray, bbox_min: np.ndarray, bbox_max: np.ndarray) -> np.ndarray:
    return (
        (xyz[:, 0] >= bbox_min[0]) & (xyz[:, 0] <= bbox_max[0]) &
        (xyz[:, 1] >= bbox_min[1]) & (xyz[:, 1] <= bbox_max[1])
    )


def gather_support_points(
    meta: TileMeta,
    lookup: dict[tuple[int, int], TileMeta],
    support_margin_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    expanded_min = meta.bbox_min.copy()
    expanded_max = meta.bbox_max.copy()
    expanded_min[:2] -= float(support_margin_m)
    expanded_max[:2] += float(support_margin_m)
    xyz_parts: list[np.ndarray] = []
    rgb_parts: list[np.ndarray] = []
    core_mask_parts: list[np.ndarray] = []
    for rr in range(meta.row - 1, meta.row + 2):
        for cc in range(meta.col - 1, meta.col + 2):
            nei = lookup.get((rr, cc))
            if nei is None:
                continue
            xyz, rgb = read_las_xyz_rgb(nei.path)
            if nei.key != meta.key:
                keep = filter_xy_bbox(xyz, expanded_min, expanded_max)
                xyz = xyz[keep]
                rgb = rgb[keep]
                core_mask = np.zeros((xyz.shape[0],), dtype=bool)
            else:
                core_mask = np.ones((xyz.shape[0],), dtype=bool)
            if xyz.size == 0:
                continue
            xyz_parts.append(xyz)
            rgb_parts.append(rgb)
            core_mask_parts.append(core_mask)
    if not xyz_parts:
        raise RuntimeError(f"No support points gathered for {meta.key}")
    xyz_all = np.concatenate(xyz_parts, axis=0)
    rgb_all = np.concatenate(rgb_parts, axis=0)
    core_mask_all = np.concatenate(core_mask_parts, axis=0)
    return xyz_all, rgb_all, core_mask_all


def voxel_downsample_points(points_xyz: np.ndarray, voxel_size: float) -> tuple[np.ndarray, np.ndarray]:
    voxel_size = float(voxel_size)
    local_min = points_xyz.min(axis=0)
    q = np.floor((points_xyz - local_min[None, :]) / voxel_size).astype(np.int32)
    span = q.max(axis=0).astype(np.int64) + 1
    stride_y = span[0]
    stride_z = span[0] * span[1]
    keys = q[:, 0].astype(np.int64) + q[:, 1].astype(np.int64) * stride_y + q[:, 2].astype(np.int64) * stride_z
    uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    support = np.zeros((len(uniq), 3), dtype=np.float64)
    np.add.at(support, inv, points_xyz.astype(np.float64))
    support /= counts[:, None].astype(np.float64)
    return support.astype(np.float32), counts.astype(np.int32)


def estimate_pca_normals(points_xyz: np.ndarray, k: int, chunk_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tree = cKDTree(points_xyz)
    n_points = points_xyz.shape[0]
    normals = np.zeros((n_points, 3), dtype=np.float32)
    curvature = np.zeros((n_points,), dtype=np.float32)
    neighbor_radius = np.zeros((n_points,), dtype=np.float32)
    for start in range(0, n_points, chunk_size):
        end = min(start + chunk_size, n_points)
        pts = points_xyz[start:end]
        dists, idx = tree.query(pts, k=min(int(k), n_points), workers=-1)
        if dists.ndim == 1:
            dists = dists[:, None]
            idx = idx[:, None]
        nbr = points_xyz[idx]
        center = nbr.mean(axis=1, keepdims=True)
        diff = nbr - center
        cov = np.einsum("bni,bnj->bij", diff, diff) / max(nbr.shape[1], 1)
        evals, evecs = np.linalg.eigh(cov)
        nrm = evecs[:, :, 0]
        nrm = safe_unit(nrm)
        normals[start:end] = nrm.astype(np.float32)
        curvature[start:end] = (evals[:, 0] / np.clip(evals.sum(axis=1), 1.0e-8, None)).astype(np.float32)
        neighbor_radius[start:end] = dists[:, -1].astype(np.float32)
    return normals, curvature, neighbor_radius


def sample_reference_normals(points_xyz: np.ndarray, height: np.memmap, pixel_size: float, global_left: float, global_top: float, off_x: float, off_y: float) -> np.ndarray:
    h, w = height.shape
    px = ((points_xyz[:, 0] - global_left) / pixel_size) + off_x - 0.5
    py = ((global_top - points_xyz[:, 1]) / pixel_size) + off_y - 0.5
    ix = np.clip(np.rint(px).astype(np.int64), 1, w - 2)
    iy = np.clip(np.rint(py).astype(np.int64), 1, h - 2)
    h_l = height[iy, ix - 1].astype(np.float32)
    h_r = height[iy, ix + 1].astype(np.float32)
    h_u = height[iy - 1, ix].astype(np.float32)
    h_d = height[iy + 1, ix].astype(np.float32)
    dzdx = (h_r - h_l) / (2.0 * pixel_size)
    dzdy = (h_u - h_d) / (2.0 * pixel_size)
    ref = np.stack([-dzdx, -dzdy, np.ones_like(dzdx, dtype=np.float32)], axis=1)
    return safe_unit(ref).astype(np.float32)


def orient_normals_with_reference_and_vote(
    points_xyz: np.ndarray,
    normals: np.ndarray,
    curvature: np.ndarray,
    ref_normals: np.ndarray,
    vote_k: int,
    chunk_size: int,
) -> tuple[np.ndarray, dict]:
    dots_ref = np.sum(normals * ref_normals, axis=1).astype(np.float32)
    oriented = normals.copy()
    flip_ref = dots_ref < 0.0
    oriented[flip_ref] *= -1.0
    ref_alignment = np.abs(dots_ref).astype(np.float32)
    confidence = np.clip(1.0 - curvature, 0.0, 1.0) * np.clip(ref_alignment, 0.0, 1.0)

    tree = cKDTree(points_xyz)
    n_points = points_xyz.shape[0]
    total_flips_vote = 0
    for _pass in range(2):
        pass_flips = 0
        updated = oriented.copy()
        for start in range(0, n_points, chunk_size):
            end = min(start + chunk_size, n_points)
            pts = points_xyz[start:end]
            dists, idx = tree.query(pts, k=min(int(vote_k), n_points), workers=-1)
            if dists.ndim == 1:
                dists = dists[:, None]
                idx = idx[:, None]
            nei_n = oriented[idx]
            nei_w = (1.0 / np.clip(dists, 1.0e-4, None)) * np.clip(confidence[idx], 1.0e-3, None)
            vote = np.sum(nei_n * nei_w[..., None], axis=1)
            vote = safe_unit(vote)
            dots = np.sum(updated[start:end] * vote, axis=1)
            flip = dots < 0.0
            updated[start:end][flip] *= -1.0
            pass_flips += int(flip.sum())
        oriented = updated
        total_flips_vote += pass_flips
        if pass_flips == 0:
            break

    summary = {
        "ref_dot_before_min": float(dots_ref.min()),
        "ref_dot_before_p10": float(np.percentile(dots_ref, 10)),
        "ref_dot_before_p50": float(np.percentile(dots_ref, 50)),
        "ref_dot_before_p90": float(np.percentile(dots_ref, 90)),
        "ref_flip_count": int(flip_ref.sum()),
        "vote_flip_count_total": int(total_flips_vote),
        "confidence_mean": float(confidence.mean()),
        "confidence_p10": float(np.percentile(confidence, 10)),
        "confidence_p50": float(np.percentile(confidence, 50)),
        "confidence_p90": float(np.percentile(confidence, 90)),
    }
    return oriented.astype(np.float32), summary


def assign_normals_from_support(
    core_xyz: np.ndarray,
    support_xyz: np.ndarray,
    support_normals: np.ndarray,
    assign_knn: int,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    tree = cKDTree(support_xyz)
    n_points = core_xyz.shape[0]
    normals = np.zeros((n_points, 3), dtype=np.float32)
    nn_dist = np.zeros((n_points,), dtype=np.float32)
    for start in range(0, n_points, chunk_size):
        end = min(start + chunk_size, n_points)
        pts = core_xyz[start:end]
        dists, idx = tree.query(pts, k=min(int(assign_knn), support_xyz.shape[0]), workers=-1)
        if dists.ndim == 1:
            dists = dists[:, None]
            idx = idx[:, None]
        weights = 1.0 / np.clip(dists.astype(np.float32), 1.0e-4, None)
        weights /= np.clip(weights.sum(axis=1, keepdims=True), 1.0e-8, None)
        nrm = np.sum(support_normals[idx] * weights[..., None], axis=1)
        normals[start:end] = safe_unit(nrm).astype(np.float32)
        nn_dist[start:end] = dists[:, 0].astype(np.float32)
    return normals, nn_dist


def compute_exact_sample_normals(
    sample_xyz: np.ndarray,
    support_xyz_full: np.ndarray,
    k: int,
) -> np.ndarray:
    tree = cKDTree(support_xyz_full)
    dists, idx = tree.query(sample_xyz, k=min(int(k), support_xyz_full.shape[0]), workers=-1)
    if dists.ndim == 1:
        dists = dists[:, None]
        idx = idx[:, None]
    nbr = support_xyz_full[idx]
    center = nbr.mean(axis=1, keepdims=True)
    diff = nbr - center
    cov = np.einsum("bni,bnj->bij", diff, diff) / max(nbr.shape[1], 1)
    evals, evecs = np.linalg.eigh(cov)
    normals = evecs[:, :, 0]
    return safe_unit(normals).astype(np.float32)


def edge_mask(core_xyz: np.ndarray, bbox_min: np.ndarray, bbox_max: np.ndarray, edge_strip_m: float) -> np.ndarray:
    d_left = core_xyz[:, 0] - bbox_min[0]
    d_right = bbox_max[0] - core_xyz[:, 0]
    d_top = bbox_max[1] - core_xyz[:, 1]
    d_bottom = core_xyz[:, 1] - bbox_min[1]
    return np.minimum.reduce([d_left, d_right, d_top, d_bottom]) <= float(edge_strip_m)


def write_tile_bin(out_path: Path, xyz: np.ndarray, rgb: np.ndarray, normals: np.ndarray) -> None:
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
        ],
        align=False,
    )
    arr = np.empty((xyz.shape[0],), dtype=dtype)
    arr["x"] = xyz[:, 0]
    arr["y"] = xyz[:, 1]
    arr["z"] = xyz[:, 2]
    arr["red"] = rgb[:, 0]
    arr["green"] = rgb[:, 1]
    arr["blue"] = rgb[:, 2]
    arr["nx"] = normals[:, 0]
    arr["ny"] = normals[:, 1]
    arr["nz"] = normals[:, 2]
    with out_path.open("wb") as f:
        arr.tofile(f)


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


def process_tile(
    meta: TileMeta,
    lookup: dict[tuple[int, int], TileMeta],
    height: np.memmap,
    pixel_size: float,
    global_left: float,
    global_top: float,
    off_x: float,
    off_y: float,
    args: argparse.Namespace,
    tile_outdir: Path,
) -> dict:
    started = time.perf_counter()
    support_xyz_full, support_rgb_full, core_mask_full = gather_support_points(meta, lookup, args.support_margin_m)
    core_xyz = support_xyz_full[core_mask_full]
    core_rgb = support_rgb_full[core_mask_full]

    support_xyz, voxel_counts = voxel_downsample_points(support_xyz_full, args.support_voxel_m)
    support_normals_unoriented, support_curvature, support_neighbor_radius = estimate_pca_normals(
        points_xyz=support_xyz,
        k=args.pc_knn,
        chunk_size=args.chunk_size,
    )
    ref_normals = sample_reference_normals(
        points_xyz=support_xyz,
        height=height,
        pixel_size=pixel_size,
        global_left=global_left,
        global_top=global_top,
        off_x=off_x,
        off_y=off_y,
    )
    support_normals, orientation_summary = orient_normals_with_reference_and_vote(
        points_xyz=support_xyz,
        normals=support_normals_unoriented,
        curvature=support_curvature,
        ref_normals=ref_normals,
        vote_k=args.vote_knn,
        chunk_size=args.chunk_size,
    )
    core_normals, nn_dist = assign_normals_from_support(
        core_xyz=core_xyz,
        support_xyz=support_xyz,
        support_normals=support_normals,
        assign_knn=args.assign_knn,
        chunk_size=args.chunk_size,
    )

    finite_ok = bool(np.isfinite(core_normals).all())
    length = np.linalg.norm(core_normals, axis=1)
    unit_error = np.abs(length - 1.0)
    core_ref = sample_reference_normals(
        points_xyz=core_xyz,
        height=height,
        pixel_size=pixel_size,
        global_left=global_left,
        global_top=global_top,
        off_x=off_x,
        off_y=off_y,
    )
    core_ref_dot = np.sum(core_normals * core_ref, axis=1)

    rng = np.random.default_rng(meta.row * 1000 + meta.col + 20260603)
    sample_n = min(int(args.sample_validate_points), core_xyz.shape[0])
    sample_idx = rng.choice(core_xyz.shape[0], size=sample_n, replace=False)
    exact_normals = compute_exact_sample_normals(core_xyz[sample_idx], support_xyz_full, k=args.pc_knn)
    exact_ref = sample_reference_normals(
        points_xyz=core_xyz[sample_idx],
        height=height,
        pixel_size=pixel_size,
        global_left=global_left,
        global_top=global_top,
        off_x=off_x,
        off_y=off_y,
    )
    flip = np.sum(exact_normals * exact_ref, axis=1) < 0.0
    exact_normals[flip] *= -1.0
    approx_vs_exact = np.abs(np.sum(core_normals[sample_idx] * exact_normals, axis=1))

    edge = edge_mask(core_xyz[sample_idx], meta.bbox_min, meta.bbox_max, args.edge_strip_m)
    edge_stats = {
        "edge_sample_count": int(edge.sum()),
        "edge_abs_dot_p10": float(np.percentile(approx_vs_exact[edge], 10)) if np.any(edge) else None,
        "edge_abs_dot_p50": float(np.percentile(approx_vs_exact[edge], 50)) if np.any(edge) else None,
        "edge_abs_dot_p90": float(np.percentile(approx_vs_exact[edge], 90)) if np.any(edge) else None,
    }

    tile_outdir.mkdir(parents=True, exist_ok=True)
    bin_path = tile_outdir / f"{meta.key}_with_normals.bin"
    write_tile_bin(bin_path, core_xyz, core_rgb, core_normals)

    summary = {
        "tile_key": meta.key,
        "row": meta.row,
        "col": meta.col,
        "point_count_core": int(core_xyz.shape[0]),
        "point_count_support_full": int(support_xyz_full.shape[0]),
        "point_count_support_voxel": int(support_xyz.shape[0]),
        "support_voxel_counts_p50": float(np.percentile(voxel_counts, 50)),
        "support_voxel_counts_p90": float(np.percentile(voxel_counts, 90)),
        "support_voxel_counts_max": int(voxel_counts.max()),
        "finite_normals_ok": finite_ok,
        "unit_error_max": float(unit_error.max()),
        "unit_error_p99": float(np.percentile(unit_error, 99)),
        "support_curvature_p50": float(np.percentile(support_curvature, 50)),
        "support_curvature_p90": float(np.percentile(support_curvature, 90)),
        "support_neighbor_radius_p50_m": float(np.percentile(support_neighbor_radius, 50)),
        "support_neighbor_radius_p90_m": float(np.percentile(support_neighbor_radius, 90)),
        "assign_nn_dist_p50_m": float(np.percentile(nn_dist, 50)),
        "assign_nn_dist_p90_m": float(np.percentile(nn_dist, 90)),
        "core_ref_dot_p10": float(np.percentile(core_ref_dot, 10)),
        "core_ref_dot_p50": float(np.percentile(core_ref_dot, 50)),
        "core_ref_dot_p90": float(np.percentile(core_ref_dot, 90)),
        "sample_abs_dot_vs_exact_p10": float(np.percentile(approx_vs_exact, 10)),
        "sample_abs_dot_vs_exact_p50": float(np.percentile(approx_vs_exact, 50)),
        "sample_abs_dot_vs_exact_p90": float(np.percentile(approx_vs_exact, 90)),
        "sample_abs_dot_vs_exact_mean": float(approx_vs_exact.mean()),
        "orientation_summary": orientation_summary,
        "edge_validation": edge_stats,
        "output_bin": str(bin_path),
        "elapsed_s": time.perf_counter() - started,
        "status": "ok",
    }
    save_json(tile_outdir / "summary.json", summary)
    return summary


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    tile_runs_dir = args.outdir / "tile_runs"
    tile_runs_dir.mkdir(parents=True, exist_ok=True)

    stage1 = load_json(args.stage1_summary)
    settings = stage1["settings"]
    pixel_size = float(settings["pixel_size_m"])
    global_left, global_top = [float(v) for v in settings["global_top_left_xy"]]
    off_x, off_y = [float(v) for v in settings["original_canvas_offset_xy"]]
    height = np.load(args.height, mmap_mode="r")
    if height.ndim != 2:
        raise ValueError(f"Expected 2D height raster, got {height.shape}")

    metas = parse_tile_metas(args.tiles_dir)
    lookup = tile_lookup(metas)
    if args.pilot_tiles:
        keep = set(args.pilot_tiles)
        metas = [m for m in metas if m.key in keep]
        if not metas:
            raise ValueError("No pilot tiles matched")
    if args.max_tiles is not None:
        metas = metas[: int(args.max_tiles)]

    started_all = time.perf_counter()
    tile_summaries: list[dict] = []
    processed_bins: list[Path] = []
    total_points = 0

    for meta in metas:
        tile_outdir = tile_runs_dir / meta.key
        tile_summary_path = tile_outdir / "summary.json"
        if args.resume and tile_summary_path.exists():
            summary = load_json(tile_summary_path)
        else:
            summary = process_tile(
                meta=meta,
                lookup=lookup,
                height=height,
                pixel_size=pixel_size,
                global_left=global_left,
                global_top=global_top,
                off_x=off_x,
                off_y=off_y,
                args=args,
                tile_outdir=tile_outdir,
            )
        tile_summaries.append(summary)
        processed_bins.append(Path(summary["output_bin"]))
        total_points += int(summary["point_count_core"])
        save_json(
            args.outdir / "progress.json",
            {
                "processed_tiles": len(tile_summaries),
                "processed_points": total_points,
                "last_tile": meta.key,
                "elapsed_s": time.perf_counter() - started_all,
            },
        )

    all_finite_ok = all(bool(s["finite_normals_ok"]) for s in tile_summaries)
    p10_exact = float(np.percentile([s["sample_abs_dot_vs_exact_p10"] for s in tile_summaries], 50)) if tile_summaries else None
    p50_exact = float(np.percentile([s["sample_abs_dot_vs_exact_p50"] for s in tile_summaries], 50)) if tile_summaries else None
    p90_exact = float(np.percentile([s["sample_abs_dot_vs_exact_p90"] for s in tile_summaries], 50)) if tile_summaries else None

    outputs = {
        "tile_runs_dir": str(tile_runs_dir),
    }
    if (not args.skip_merge) and processed_bins:
        out_ply = args.outdir / "birmingham_full_overlay_xyz_density_pruned_with_normals_world_rgb_binary.ply"
        merge_bins_to_ply(processed_bins, total_points, out_ply)
        outputs["overlay_normals_ply"] = str(out_ply)

    summary = {
        "role": "birmingham_full_overlay_normals",
        "inputs": {
            "tiles_dir": str(args.tiles_dir),
            "height": str(args.height),
            "stage1_summary": str(args.stage1_summary),
        },
        "settings": {
            "support_margin_m": float(args.support_margin_m),
            "support_voxel_m": float(args.support_voxel_m),
            "pc_knn": int(args.pc_knn),
            "vote_knn": int(args.vote_knn),
            "assign_knn": int(args.assign_knn),
            "chunk_size": int(args.chunk_size),
            "sample_validate_points": int(args.sample_validate_points),
            "edge_strip_m": float(args.edge_strip_m),
        },
        "counts": {
            "tile_count": len(tile_summaries),
            "point_count_total": int(total_points),
            "finite_normals_ok_all_tiles": bool(all_finite_ok),
        },
        "strict_validation": {
            "median_tile_sample_abs_dot_vs_exact_p10": p10_exact,
            "median_tile_sample_abs_dot_vs_exact_p50": p50_exact,
            "median_tile_sample_abs_dot_vs_exact_p90": p90_exact,
            "worst_tile_by_sample_p10": min(tile_summaries, key=lambda s: s["sample_abs_dot_vs_exact_p10"])["tile_key"] if tile_summaries else None,
            "worst_tile_sample_abs_dot_vs_exact_p10": min([s["sample_abs_dot_vs_exact_p10"] for s in tile_summaries]) if tile_summaries else None,
            "max_unit_error_all_tiles": max([s["unit_error_max"] for s in tile_summaries]) if tile_summaries else None,
        },
        "outputs": outputs,
        "elapsed_s": time.perf_counter() - started_all,
        "tiles": tile_summaries,
    }
    save_json(args.outdir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
