#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import laspy
import moderngl
import numpy as np
from flask import Flask, jsonify, request
from PIL import Image
from scipy.spatial import cKDTree


Image.MAX_IMAGE_PIXELS = None


ROOT = Path("/data/data_jyz/uav/generation_workspace")
PLAN_JSON = ROOT / "outputs/birmingham/stage3/develop/20260602_birmingham_land_tiles_1024_fourview_develop_only_v1/plan.json"
LAS_TILES_DIR = ROOT / "outputs/birmingham/stage3/develop/20260603_pruned_overlay_tiled_las_develop_only_v1/tiles"
BASELINE_NORMALS_TILE_RUNS = ROOT / "outputs/birmingham/stage3/17_birmingham_full_overlay_normals_v1/tile_runs"
STRICT_RERUNS_DIR = ROOT / "outputs/birmingham/stage3/18_birmingham_full_overlay_normals_refined_v1/strict_reruns"
CURRENT_RASTER_POINTER = ROOT / "outputs/birmingham/stage3/CURRENT_FULL_GENERATED_RASTER.json"
STAGE1_SUMMARY = ROOT / "outputs/birmingham/stage1/02_native_boundary_pad1q_v1/summary.json"
GLOBAL_RGB = ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
OUTDIR = ROOT / "outputs/birmingham/stage3/21_birmingham_opengl_render_service_overlay_multiview_v1"
TILE_DTYPE = np.dtype(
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Mainline Birmingham overlay point-cloud multiview OpenGL render service. "
            "This is the default and only accepted method for perspective or oblique multiview "
            "rendering of the overlay point cloud: backface culling plus occlusion culling against "
            "the currently visible z-monotonic mesh surface, using a nearest-visible-surface distance "
            "threshold."
        )
    )
    parser.add_argument("--plan-json", type=Path, default=PLAN_JSON)
    parser.add_argument("--las-tiles-dir", type=Path, default=LAS_TILES_DIR)
    parser.add_argument("--baseline-normals-tile-runs", type=Path, default=BASELINE_NORMALS_TILE_RUNS)
    parser.add_argument("--strict-reruns-dir", type=Path, default=STRICT_RERUNS_DIR)
    parser.add_argument("--current-raster-pointer", type=Path, default=CURRENT_RASTER_POINTER)
    parser.add_argument("--stage1-summary", type=Path, default=STAGE1_SUMMARY)
    parser.add_argument("--global-rgb", type=Path, default=GLOBAL_RGB)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18894)
    parser.add_argument("--backend", default="egl")
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--default-image-width", type=int, default=2048)
    parser.add_argument("--default-image-height", type=int, default=1536)
    parser.add_argument("--default-fov-deg", type=float, default=60.0)
    parser.add_argument("--default-znear", type=float, default=1.0)
    parser.add_argument("--default-zfar", type=float, default=10000.0)
    parser.add_argument("--default-point-size-px", type=float, default=1.0)
    parser.add_argument("--default-background-rgb", type=int, nargs=3, default=[0, 0, 0])
    parser.add_argument("--default-projection-error-threshold-m", type=float, default=0.5)
    parser.add_argument("--default-mesh-visibility-epsilon-m", type=float, default=0.2)
    parser.add_argument("--expand-frustum-m", type=float, default=32.0)
    parser.add_argument("--gpu-cache-gb", type=float, default=8.0)
    parser.add_argument("--mesh-cache-gb", type=float, default=4.0)
    parser.add_argument("--zmono-pixel-size-m", type=float, default=0.1)
    parser.add_argument("--zmono-z-step-m", type=float, default=0.1)
    parser.add_argument("--zmono-z-margin-m", type=float, default=5.0)
    parser.add_argument("--zmono-footprint-pad-m", type=float, default=24.0)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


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
    }


def safe_unit(v: np.ndarray) -> np.ndarray:
    if v.ndim == 1:
        norm = float(np.linalg.norm(v))
        if not np.isfinite(norm) or norm <= 1.0e-8:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        return (v / norm).astype(np.float32)
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    return (v / np.clip(norm, 1.0e-8, None)).astype(np.float32)


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = safe_unit(target - eye)
    right = safe_unit(np.cross(forward, up))
    true_up = np.cross(right, forward).astype(np.float32)
    view = np.eye(4, dtype=np.float32)
    view[0, :3] = right
    view[1, :3] = true_up
    view[2, :3] = -forward
    view[0, 3] = -float(np.dot(right, eye))
    view[1, 3] = -float(np.dot(true_up, eye))
    view[2, 3] = float(np.dot(forward, eye))
    return view


def perspective(fov_deg: float, aspect: float, znear: float, zfar: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(float(fov_deg)) * 0.5)
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = f / aspect
    proj[1, 1] = f
    proj[2, 2] = (zfar + znear) / (znear - zfar)
    proj[2, 3] = (2.0 * zfar * znear) / (znear - zfar)
    proj[3, 2] = -1.0
    return proj


def extract_frustum_planes(matrix: np.ndarray) -> np.ndarray:
    planes = np.stack(
        [
            matrix[3] + matrix[0],
            matrix[3] - matrix[0],
            matrix[3] + matrix[1],
            matrix[3] - matrix[1],
            matrix[3] + matrix[2],
            matrix[3] - matrix[2],
        ],
        axis=0,
    ).astype(np.float32)
    norms = np.linalg.norm(planes[:, :3], axis=1, keepdims=True)
    planes /= np.clip(norms, 1.0e-8, None)
    return planes


def aabb_intersects_frustum(planes: np.ndarray, bbox_min: np.ndarray, bbox_max: np.ndarray) -> bool:
    for plane in planes:
        p = np.where(plane[:3] >= 0.0, bbox_max, bbox_min)
        if float(np.dot(plane[:3], p) + plane[3]) < 0.0:
            return False
    return True


def linearize_depth(depth_buffer: np.ndarray, znear: float, zfar: float) -> np.ndarray:
    z_ndc = depth_buffer * 2.0 - 1.0
    denom = zfar + znear - z_ndc * (zfar - znear)
    return (2.0 * znear * zfar / np.clip(denom, 1.0e-6, None)).astype(np.float32)


def encode_depth_u8(depth_m: np.ndarray, mask: np.ndarray, znear: float, zfar: float) -> np.ndarray:
    out = np.zeros(depth_m.shape, dtype=np.uint8)
    valid = mask > 0
    if not np.any(valid):
        return out
    clipped = np.clip(depth_m[valid], znear, zfar)
    norm = 1.0 - ((clipped - znear) / max(zfar - znear, 1.0e-6))
    out[valid] = np.clip(norm * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def unproject_depth_to_world(depth_m: np.ndarray, mask_u8: np.ndarray, proj: np.ndarray, inv_view: np.ndarray) -> np.ndarray:
    h, w = depth_m.shape
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    x_ndc = ((xx + 0.5) / float(w)) * 2.0 - 1.0
    y_ndc = 1.0 - ((yy + 0.5) / float(h)) * 2.0

    depth = depth_m.astype(np.float32)
    valid = (mask_u8 > 0) & np.isfinite(depth) & (depth > 0.0)
    world = np.zeros((h, w, 3), dtype=np.float32)
    if not np.any(valid):
        return world

    x_eye = x_ndc[valid] * depth[valid] / float(proj[0, 0])
    y_eye = y_ndc[valid] * depth[valid] / float(proj[1, 1])
    z_eye = -depth[valid]
    eye_pts = np.stack([x_eye, y_eye, z_eye, np.ones_like(z_eye)], axis=1).astype(np.float32)
    world_pts_h = eye_pts @ inv_view.T
    world_pts = (world_pts_h[:, :3] / np.clip(world_pts_h[:, 3:4], 1.0e-8, None)).astype(np.float32)
    world.reshape(-1, 3)[np.flatnonzero(valid.reshape(-1))] = world_pts
    return world


def closest_point_on_triangle_batch(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.sum(ab * ap, axis=1)
    d2 = np.sum(ac * ap, axis=1)

    out = np.empty_like(p)

    mask = (d1 <= 0.0) & (d2 <= 0.0)
    out[mask] = a[mask]

    bp = p - b
    d3 = np.sum(ab * bp, axis=1)
    d4 = np.sum(ac * bp, axis=1)
    mask_b = (d3 >= 0.0) & (d4 <= d3)
    out[mask_b] = b[mask_b]

    vc = d1 * d4 - d3 * d2
    mask_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0) & (~mask) & (~mask_b)
    v = np.zeros_like(d1, dtype=np.float32)
    denom = np.clip(d1 - d3, 1.0e-8, None)
    v[mask_ab] = d1[mask_ab] / denom[mask_ab]
    out[mask_ab] = a[mask_ab] + v[mask_ab, None] * ab[mask_ab]

    cp = p - c
    d5 = np.sum(ab * cp, axis=1)
    d6 = np.sum(ac * cp, axis=1)
    mask_c = (d6 >= 0.0) & (d5 <= d6) & (~mask) & (~mask_b) & (~mask_ab)
    out[mask_c] = c[mask_c]

    vb = d5 * d2 - d1 * d6
    mask_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0) & (~mask) & (~mask_b) & (~mask_ab) & (~mask_c)
    w = np.zeros_like(d1, dtype=np.float32)
    denom = np.clip(d2 - d6, 1.0e-8, None)
    w[mask_ac] = d2[mask_ac] / denom[mask_ac]
    out[mask_ac] = a[mask_ac] + w[mask_ac, None] * ac[mask_ac]

    va = d3 * d6 - d5 * d4
    mask_bc = (
        (va <= 0.0)
        & ((d4 - d3) >= 0.0)
        & ((d5 - d6) >= 0.0)
        & (~mask)
        & (~mask_b)
        & (~mask_ab)
        & (~mask_c)
        & (~mask_ac)
    )
    denom = np.clip((d4 - d3) + (d5 - d6), 1.0e-8, None)
    w2 = np.zeros_like(d1, dtype=np.float32)
    w2[mask_bc] = (d4[mask_bc] - d3[mask_bc]) / denom[mask_bc]
    out[mask_bc] = b[mask_bc] + w2[mask_bc, None] * (c[mask_bc] - b[mask_bc])

    mask_face = ~(mask | mask_b | mask_ab | mask_c | mask_ac | mask_bc)
    denom_face = np.clip((va + vb + vc), 1.0e-8, None)
    v_face = np.zeros_like(d1, dtype=np.float32)
    w_face = np.zeros_like(d1, dtype=np.float32)
    v_face[mask_face] = vb[mask_face] / denom_face[mask_face]
    w_face[mask_face] = vc[mask_face] / denom_face[mask_face]
    out[mask_face] = a[mask_face] + ab[mask_face] * v_face[mask_face, None] + ac[mask_face] * w_face[mask_face, None]
    return out


def project_to_local_zmono_solid_mesh(
    crop: HeightCrop,
    world_xyz: np.ndarray,
    pixel_size_m: float,
    neighbor_radius: int = 1,
    batch_size: int = 8192,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = world_xyz.shape[0]
    out = np.zeros((n, 3), dtype=np.float32)
    dist = np.full(n, np.inf, dtype=np.float32)

    x = world_xyz[:, 0]
    y = world_xyz[:, 1]
    gx = (x - crop.world_x_min) / pixel_size_m
    gy = (crop.world_y_max - y) / pixel_size_m
    cell_x = np.floor(gx).astype(np.int32)
    cell_y = np.floor(gy).astype(np.int32)
    inside = (
        (cell_x >= 0)
        & (cell_y >= 0)
        & (cell_x < crop.height_m.shape[1])
        & (cell_y < crop.height_m.shape[0])
    )
    if not np.any(inside):
        return out, dist, inside

    h, w = crop.height_m.shape
    x_edges = crop.world_x_min + np.arange(w + 1, dtype=np.float32) * pixel_size_m
    y_edges_desc = crop.world_y_max - np.arange(h + 1, dtype=np.float32) * pixel_size_m
    z_base = float(crop.height_m.min() - 2.0 * pixel_size_m)

    valid_ids = np.flatnonzero(inside)
    for start in range(0, valid_ids.size, batch_size):
        ids = valid_ids[start:start + batch_size]
        p = world_xyz[ids].astype(np.float32, copy=False)
        best_d2 = np.full(ids.shape[0], np.inf, dtype=np.float32)
        best_pt = np.zeros((ids.shape[0], 3), dtype=np.float32)
        bx = cell_x[ids]
        by = cell_y[ids]

        for dy in range(-neighbor_radius, neighbor_radius + 1):
            for dx in range(-neighbor_radius, neighbor_radius + 1):
                cx = np.clip(bx + dx, 0, w - 1)
                cy = np.clip(by + dy, 0, h - 1)

                x0 = x_edges[cx]
                x1 = x_edges[cx + 1]
                y0 = y_edges_desc[cy]
                y1 = y_edges_desc[cy + 1]
                zt = crop.height_m[cy, cx]

                a0 = np.column_stack([x0, y0, zt]).astype(np.float32, copy=False)
                b0 = np.column_stack([x0, y1, zt]).astype(np.float32, copy=False)
                c0 = np.column_stack([x1, y0, zt]).astype(np.float32, copy=False)
                q0 = closest_point_on_triangle_batch(p, a0, b0, c0)
                d20 = np.sum((q0 - p) ** 2, axis=1)
                upd0 = d20 < best_d2
                best_d2[upd0] = d20[upd0]
                best_pt[upd0] = q0[upd0]

                a1 = np.column_stack([x1, y0, zt]).astype(np.float32, copy=False)
                b1 = np.column_stack([x0, y1, zt]).astype(np.float32, copy=False)
                c1 = np.column_stack([x1, y1, zt]).astype(np.float32, copy=False)
                q1 = closest_point_on_triangle_batch(p, a1, b1, c1)
                d21 = np.sum((q1 - p) ** 2, axis=1)
                upd1 = d21 < best_d2
                best_d2[upd1] = d21[upd1]
                best_pt[upd1] = q1[upd1]

                # Vertical wall between left/right neighboring cells.
                if w > 1:
                    wx = np.clip(bx + dx, 0, w - 2)
                    wy = np.clip(by + dy, 0, h - 1)
                    zl = crop.height_m[wy, wx]
                    zr = crop.height_m[wy, wx + 1]
                    z0w = np.minimum(zl, zr)
                    z1w = np.maximum(zl, zr)
                    wall_valid = (z1w - z0w) > 1.0e-4
                    if np.any(wall_valid):
                        xw = x_edges[wx + 1]
                        ytw = y_edges_desc[wy]
                        ybw = y_edges_desc[wy + 1]
                        wa0 = np.column_stack([xw, ytw, z0w]).astype(np.float32, copy=False)
                        wb0 = np.column_stack([xw, ybw, z0w]).astype(np.float32, copy=False)
                        wc0 = np.column_stack([xw, ytw, z1w]).astype(np.float32, copy=False)
                        q0w = closest_point_on_triangle_batch(p, wa0, wb0, wc0)
                        d20w = np.sum((q0w - p) ** 2, axis=1)
                        upd0w = wall_valid & (d20w < best_d2)
                        best_d2[upd0w] = d20w[upd0w]
                        best_pt[upd0w] = q0w[upd0w]

                        wa1 = np.column_stack([xw, ytw, z1w]).astype(np.float32, copy=False)
                        wb1 = np.column_stack([xw, ybw, z0w]).astype(np.float32, copy=False)
                        wc1 = np.column_stack([xw, ybw, z1w]).astype(np.float32, copy=False)
                        q1w = closest_point_on_triangle_batch(p, wa1, wb1, wc1)
                        d21w = np.sum((q1w - p) ** 2, axis=1)
                        upd1w = wall_valid & (d21w < best_d2)
                        best_d2[upd1w] = d21w[upd1w]
                        best_pt[upd1w] = q1w[upd1w]

                # Vertical wall between top/bottom neighboring cells.
                if h > 1:
                    hx = np.clip(bx + dx, 0, w - 1)
                    hy = np.clip(by + dy, 0, h - 2)
                    zt0 = crop.height_m[hy, hx]
                    zb0 = crop.height_m[hy + 1, hx]
                    z0h = np.minimum(zt0, zb0)
                    z1h = np.maximum(zt0, zb0)
                    wall_valid = (z1h - z0h) > 1.0e-4
                    if np.any(wall_valid):
                        yh = y_edges_desc[hy + 1]
                        xl = x_edges[hx]
                        xr = x_edges[hx + 1]
                        ha0 = np.column_stack([xl, yh, z0h]).astype(np.float32, copy=False)
                        hb0 = np.column_stack([xr, yh, z0h]).astype(np.float32, copy=False)
                        hc0 = np.column_stack([xl, yh, z1h]).astype(np.float32, copy=False)
                        q0h = closest_point_on_triangle_batch(p, ha0, hb0, hc0)
                        d20h = np.sum((q0h - p) ** 2, axis=1)
                        upd0h = wall_valid & (d20h < best_d2)
                        best_d2[upd0h] = d20h[upd0h]
                        best_pt[upd0h] = q0h[upd0h]

                        ha1 = np.column_stack([xl, yh, z1h]).astype(np.float32, copy=False)
                        hb1 = np.column_stack([xr, yh, z0h]).astype(np.float32, copy=False)
                        hc1 = np.column_stack([xr, yh, z1h]).astype(np.float32, copy=False)
                        q1h = closest_point_on_triangle_batch(p, ha1, hb1, hc1)
                        d21h = np.sum((q1h - p) ** 2, axis=1)
                        upd1h = wall_valid & (d21h < best_d2)
                        best_d2[upd1h] = d21h[upd1h]
                        best_pt[upd1h] = q1h[upd1h]

        # Boundary skirts for points near crop edges.
        north = by == 0
        south = by == (h - 1)
        west = bx == 0
        east = bx == (w - 1)
        if np.any(north):
            x0 = x_edges[bx]
            x1 = x_edges[bx + 1]
            yw = np.full(ids.shape[0], crop.world_y_max, dtype=np.float32)
            z1 = crop.height_m[0, bx]
            a = np.column_stack([x0, yw, np.full(ids.shape[0], z_base, dtype=np.float32)]).astype(np.float32, copy=False)
            b = np.column_stack([x1, yw, np.full(ids.shape[0], z_base, dtype=np.float32)]).astype(np.float32, copy=False)
            c = np.column_stack([x0, yw, z1]).astype(np.float32, copy=False)
            q = closest_point_on_triangle_batch(p, a, b, c)
            d2 = np.sum((q - p) ** 2, axis=1)
            upd = north & (d2 < best_d2)
            best_d2[upd] = d2[upd]
            best_pt[upd] = q[upd]
            a = np.column_stack([x0, yw, z1]).astype(np.float32, copy=False)
            b = np.column_stack([x1, yw, np.full(ids.shape[0], z_base, dtype=np.float32)]).astype(np.float32, copy=False)
            c = np.column_stack([x1, yw, z1]).astype(np.float32, copy=False)
            q = closest_point_on_triangle_batch(p, a, b, c)
            d2 = np.sum((q - p) ** 2, axis=1)
            upd = north & (d2 < best_d2)
            best_d2[upd] = d2[upd]
            best_pt[upd] = q[upd]

        if np.any(south):
            x0 = x_edges[bx]
            x1 = x_edges[bx + 1]
            yw = np.full(ids.shape[0], crop.world_y_min, dtype=np.float32)
            z1 = crop.height_m[h - 1, bx]
            a = np.column_stack([x0, yw, np.full(ids.shape[0], z_base, dtype=np.float32)]).astype(np.float32, copy=False)
            b = np.column_stack([x1, yw, np.full(ids.shape[0], z_base, dtype=np.float32)]).astype(np.float32, copy=False)
            c = np.column_stack([x0, yw, z1]).astype(np.float32, copy=False)
            q = closest_point_on_triangle_batch(p, a, b, c)
            d2 = np.sum((q - p) ** 2, axis=1)
            upd = south & (d2 < best_d2)
            best_d2[upd] = d2[upd]
            best_pt[upd] = q[upd]
            a = np.column_stack([x0, yw, z1]).astype(np.float32, copy=False)
            b = np.column_stack([x1, yw, np.full(ids.shape[0], z_base, dtype=np.float32)]).astype(np.float32, copy=False)
            c = np.column_stack([x1, yw, z1]).astype(np.float32, copy=False)
            q = closest_point_on_triangle_batch(p, a, b, c)
            d2 = np.sum((q - p) ** 2, axis=1)
            upd = south & (d2 < best_d2)
            best_d2[upd] = d2[upd]
            best_pt[upd] = q[upd]

        if np.any(west):
            y0 = y_edges_desc[by]
            y1 = y_edges_desc[by + 1]
            xw = np.full(ids.shape[0], crop.world_x_min, dtype=np.float32)
            z1 = crop.height_m[by, 0]
            a = np.column_stack([xw, y0, np.full(ids.shape[0], z_base, dtype=np.float32)]).astype(np.float32, copy=False)
            b = np.column_stack([xw, y1, np.full(ids.shape[0], z_base, dtype=np.float32)]).astype(np.float32, copy=False)
            c = np.column_stack([xw, y0, z1]).astype(np.float32, copy=False)
            q = closest_point_on_triangle_batch(p, a, b, c)
            d2 = np.sum((q - p) ** 2, axis=1)
            upd = west & (d2 < best_d2)
            best_d2[upd] = d2[upd]
            best_pt[upd] = q[upd]
            a = np.column_stack([xw, y0, z1]).astype(np.float32, copy=False)
            b = np.column_stack([xw, y1, np.full(ids.shape[0], z_base, dtype=np.float32)]).astype(np.float32, copy=False)
            c = np.column_stack([xw, y1, z1]).astype(np.float32, copy=False)
            q = closest_point_on_triangle_batch(p, a, b, c)
            d2 = np.sum((q - p) ** 2, axis=1)
            upd = west & (d2 < best_d2)
            best_d2[upd] = d2[upd]
            best_pt[upd] = q[upd]

        if np.any(east):
            y0 = y_edges_desc[by]
            y1 = y_edges_desc[by + 1]
            xw = np.full(ids.shape[0], crop.world_x_max, dtype=np.float32)
            z1 = crop.height_m[by, w - 1]
            a = np.column_stack([xw, y0, np.full(ids.shape[0], z_base, dtype=np.float32)]).astype(np.float32, copy=False)
            b = np.column_stack([xw, y1, np.full(ids.shape[0], z_base, dtype=np.float32)]).astype(np.float32, copy=False)
            c = np.column_stack([xw, y0, z1]).astype(np.float32, copy=False)
            q = closest_point_on_triangle_batch(p, a, b, c)
            d2 = np.sum((q - p) ** 2, axis=1)
            upd = east & (d2 < best_d2)
            best_d2[upd] = d2[upd]
            best_pt[upd] = q[upd]
            a = np.column_stack([xw, y0, z1]).astype(np.float32, copy=False)
            b = np.column_stack([xw, y1, np.full(ids.shape[0], z_base, dtype=np.float32)]).astype(np.float32, copy=False)
            c = np.column_stack([xw, y1, z1]).astype(np.float32, copy=False)
            q = closest_point_on_triangle_batch(p, a, b, c)
            d2 = np.sum((q - p) ** 2, axis=1)
            upd = east & (d2 < best_d2)
            best_d2[upd] = d2[upd]
            best_pt[upd] = q[upd]

        out[ids] = best_pt
        dist[ids] = np.sqrt(np.clip(best_d2, 0.0, None))
    return out, dist, inside


def project_world_to_screen(world_xyz: np.ndarray, mvp: np.ndarray, view: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pts_h = np.concatenate([world_xyz.astype(np.float32), np.ones((world_xyz.shape[0], 1), dtype=np.float32)], axis=1)
    clip = pts_h @ mvp.T
    eye_pts = pts_h @ view.T
    w = clip[:, 3]
    valid = np.abs(w) > 1.0e-8
    ndc = np.zeros((world_xyz.shape[0], 3), dtype=np.float32)
    ndc[valid] = clip[valid, :3] / w[valid, None]
    px = ((ndc[:, 0] + 1.0) * 0.5 * width - 0.5).astype(np.float32)
    py = ((1.0 - ndc[:, 1]) * 0.5 * height - 0.5).astype(np.float32)
    cam_depth = (-eye_pts[:, 2]).astype(np.float32)
    depth_valid = valid & np.isfinite(ndc[:, 2]) & np.isfinite(cam_depth) & (cam_depth > 0.0)
    return px, py, ndc[:, 2], cam_depth, depth_valid


def nearest_visible_mesh_distance(
    front_points_xyz: np.ndarray,
    visible_mesh_world_xyz: np.ndarray,
) -> np.ndarray:
    if front_points_xyz.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    if visible_mesh_world_xyz.shape[0] == 0:
        return np.full((front_points_xyz.shape[0],), np.inf, dtype=np.float32)
    tree = cKDTree(visible_mesh_world_xyz.astype(np.float32, copy=False))
    dist, _ = tree.query(front_points_xyz.astype(np.float32, copy=False), k=1, workers=-1)
    return np.asarray(dist, dtype=np.float32)


def projection_visible_mask(
    projected_mesh_xyz: np.ndarray,
    mesh_depth: np.ndarray,
    mesh_mask: np.ndarray,
    mvp: np.ndarray,
    view: np.ndarray,
    width: int,
    height: int,
    visibility_epsilon_m: float,
) -> np.ndarray:
    px, py, _z_ndc, cam_depth, valid = project_world_to_screen(projected_mesh_xyz, mvp, view, width, height)
    if not np.any(valid):
        return np.zeros(projected_mesh_xyz.shape[0], dtype=bool)

    out = np.zeros(projected_mesh_xyz.shape[0], dtype=bool)
    xi = np.rint(px[valid]).astype(np.int32)
    yi = np.rint(py[valid]).astype(np.int32)
    in_bounds = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
    valid_idx = np.flatnonzero(valid)
    valid_idx = valid_idx[in_bounds]
    xi = xi[in_bounds]
    yi = yi[in_bounds]
    if valid_idx.size == 0:
        return out

    point_depth = cam_depth[valid_idx]
    mesh_valid = mesh_mask > 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            xs = np.clip(xi + dx, 0, width - 1)
            ys = np.clip(yi + dy, 0, height - 1)
            neigh_valid = mesh_valid[ys, xs]
            neigh_depth = mesh_depth[ys, xs]
            visible = neigh_valid & (np.abs(neigh_depth - point_depth) <= visibility_epsilon_m)
            out[valid_idx[visible]] = True
    return out


def to_array3(name: str, value: Any, default: list[float] | tuple[float, float, float] | None = None) -> np.ndarray:
    if value is None:
        if default is None:
            raise ValueError(f"Missing required field: {name}")
        value = default
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"Field {name} must be a length-3 array")
    return np.asarray([float(v) for v in value], dtype=np.float32)


def now_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


@dataclass(frozen=True)
class TileMeta:
    key: str
    row: int
    col: int
    bbox_core_min: np.ndarray
    bbox_core_max: np.ndarray
    bbox_query_min: np.ndarray
    bbox_query_max: np.ndarray
    point_count: int
    normals_bin: Path
    normals_source: str


@dataclass(frozen=True)
class HeightCrop:
    row0: int
    row1: int
    col0: int
    col1: int
    world_x_min: float
    world_x_max: float
    world_y_min: float
    world_y_max: float
    height_m: np.ndarray
    rgb_u8: np.ndarray


class AuthoritativeHeightRaster:
    def __init__(self, pointer_json: Path, stage1_summary: Path, rgb_path: Path, expected_pixel_size_m: float) -> None:
        pointer = load_json(pointer_json)
        stage1 = load_json(stage1_summary)
        bounds = world_bounds_from_stage1(stage1)
        self.pixel_size_m = float(bounds["pixel_size_m"])
        if abs(self.pixel_size_m - float(expected_pixel_size_m)) > 1.0e-6:
            raise ValueError(
                f"Expected zmono pixel size {expected_pixel_size_m}, got authoritative raster pixel size {self.pixel_size_m}"
            )
        self.world_left = float(bounds["world_left"])
        self.world_top = float(bounds["world_top"])
        self.world_right = float(bounds["world_right"])
        self.world_bottom = float(bounds["world_bottom"])
        self.height_path = Path(pointer["authoritative_height_npy"])
        self.height_m = np.load(self.height_path).astype(np.float32)
        self.rgb_path = Path(rgb_path)
        self.rgb_u8 = np.asarray(Image.open(self.rgb_path).convert("RGB"), dtype=np.uint8)
        if self.height_m.ndim != 2:
            raise ValueError(f"Expected 2D authoritative height raster, got shape {self.height_m.shape}")
        if not np.isfinite(self.height_m).all():
            raise ValueError("Authoritative full generated height raster must be fully finite for z-monotonic mesh use")
        if self.rgb_u8.shape[:2] != self.height_m.shape:
            raise ValueError(f"Authoritative RGB shape {self.rgb_u8.shape[:2]} does not match height shape {self.height_m.shape}")
        self.height_h = int(self.height_m.shape[0])
        self.height_w = int(self.height_m.shape[1])

    def crop_world_bbox(self, x_min: float, y_min: float, x_max: float, y_max: float) -> HeightCrop:
        x_min = max(float(x_min), self.world_left)
        x_max = min(float(x_max), self.world_right)
        y_min = max(float(y_min), self.world_bottom)
        y_max = min(float(y_max), self.world_top)
        if not (x_max > x_min and y_max > y_min):
            raise ValueError("Requested z-monotonic crop does not overlap authoritative height raster")

        col0 = max(0, int(math.floor((x_min - self.world_left) / self.pixel_size_m)))
        col1 = min(self.height_w, int(math.ceil((x_max - self.world_left) / self.pixel_size_m)))
        row0 = max(0, int(math.floor((self.world_top - y_max) / self.pixel_size_m)))
        row1 = min(self.height_h, int(math.ceil((self.world_top - y_min) / self.pixel_size_m)))
        if row1 <= row0 or col1 <= col0:
            raise ValueError("Requested z-monotonic crop collapsed to empty pixel slice")

        crop = self.height_m[row0:row1, col0:col1].copy()
        crop_rgb = self.rgb_u8[row0:row1, col0:col1].copy()
        world_x_min = self.world_left + col0 * self.pixel_size_m
        world_x_max = self.world_left + col1 * self.pixel_size_m
        world_y_max = self.world_top - row0 * self.pixel_size_m
        world_y_min = self.world_top - row1 * self.pixel_size_m
        return HeightCrop(
            row0=row0,
            row1=row1,
            col0=col0,
            col1=col1,
            world_x_min=world_x_min,
            world_x_max=world_x_max,
            world_y_min=world_y_min,
            world_y_max=world_y_max,
            height_m=crop,
            rgb_u8=crop_rgb,
        )


class GpuNormalTile:
    def __init__(self, renderer: "PointRenderer", points_xyz: np.ndarray, colors_u8: np.ndarray, normals_xyz: np.ndarray) -> None:
        self.pos_vbo = renderer.ctx.buffer(np.asarray(points_xyz, dtype=np.float32).tobytes())
        self.color_vbo = renderer.ctx.buffer(np.asarray(colors_u8, dtype=np.uint8).tobytes())
        self.normal_vbo = renderer.ctx.buffer(np.asarray(normals_xyz, dtype=np.float32).tobytes())
        self.vao = renderer.ctx.vertex_array(
            renderer.prog,
            [
                (self.pos_vbo, "3f", "in_position"),
                (self.color_vbo, "3u1", "in_color_u8"),
                (self.normal_vbo, "3f", "in_normal"),
            ],
        )
        self.point_count = int(points_xyz.shape[0])
        self.bytes_used = self.pos_vbo.size + self.color_vbo.size + self.normal_vbo.size

    def release(self) -> None:
        self.vao.release()
        self.pos_vbo.release()
        self.color_vbo.release()
        self.normal_vbo.release()


class NormalTileGpuCache:
    def __init__(self, metas: dict[str, TileMeta], max_bytes: int, verbose: bool = False) -> None:
        self.metas = metas
        self.max_bytes = int(max_bytes)
        self.verbose = verbose
        self.cache: OrderedDict[str, GpuNormalTile] = OrderedDict()
        self.cache_bytes = 0
        self.cache_points = 0
        self.read_count = 0
        self.hit_count = 0

    def _read_tile(self, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        meta = self.metas[key]
        arr = np.fromfile(meta.normals_bin, dtype=TILE_DTYPE)
        if arr.size != meta.point_count:
            raise ValueError(
                f"Point count mismatch for {key}: header={meta.point_count} bin={arr.size} path={meta.normals_bin}"
            )
        points = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32, copy=False)
        colors = np.column_stack([arr["red"], arr["green"], arr["blue"]]).astype(np.uint8, copy=False)
        normals = np.column_stack([arr["nx"], arr["ny"], arr["nz"]]).astype(np.float32, copy=False)
        return points, colors, safe_unit(normals)

    def get(self, key: str, renderer: "PointRenderer") -> GpuNormalTile:
        cached = self.cache.get(key)
        if cached is not None:
            self.hit_count += 1
            self.cache.move_to_end(key)
            return cached

        points, colors, normals = self._read_tile(key)
        tile = GpuNormalTile(renderer, points, colors, normals)
        while self.cache and self.cache_bytes + tile.bytes_used > self.max_bytes:
            _, evict_tile = self.cache.popitem(last=False)
            self.cache_bytes -= evict_tile.bytes_used
            self.cache_points -= evict_tile.point_count
            evict_tile.release()
        self.cache[key] = tile
        self.cache_bytes += tile.bytes_used
        self.cache_points += tile.point_count
        self.read_count += 1
        return tile

    def info(self) -> dict[str, Any]:
        return {
            "tile_count_cached": len(self.cache),
            "cache_bytes": int(self.cache_bytes),
            "cache_points": int(self.cache_points),
            "read_count": int(self.read_count),
            "hit_count": int(self.hit_count),
            "max_bytes": int(self.max_bytes),
        }

    def release(self) -> None:
        for tile in self.cache.values():
            tile.release()
        self.cache.clear()
        self.cache_bytes = 0
        self.cache_points = 0


class GpuHeightfieldMesh:
    def __init__(self, renderer: "PointRenderer", vertices_xyz: np.ndarray, colors_u8: np.ndarray, faces_ijk: np.ndarray) -> None:
        self.pos_vbo = renderer.ctx.buffer(np.asarray(vertices_xyz, dtype=np.float32).tobytes())
        self.color_vbo = renderer.ctx.buffer((np.asarray(colors_u8, dtype=np.float32) / 255.0).tobytes())
        self.ibo = renderer.ctx.buffer(np.asarray(faces_ijk, dtype=np.uint32).reshape(-1).tobytes())
        self.vao = renderer.ctx.vertex_array(
            renderer.mesh_prog,
            [(self.pos_vbo, "3f", "in_position"), (self.color_vbo, "3f", "in_color")],
            index_buffer=self.ibo,
            index_element_size=4,
        )
        self.vertex_count = int(vertices_xyz.shape[0])
        self.face_count = int(faces_ijk.shape[0])
        self.bytes_used = self.pos_vbo.size + self.color_vbo.size + self.ibo.size

    def release(self) -> None:
        self.vao.release()
        self.pos_vbo.release()
        self.color_vbo.release()
        self.ibo.release()


class HeightfieldMeshGpuCache:
    def __init__(self, raster: AuthoritativeHeightRaster, max_bytes: int, verbose: bool = False) -> None:
        self.raster = raster
        self.max_bytes = int(max_bytes)
        self.verbose = verbose
        self.cache: OrderedDict[str, GpuHeightfieldMesh] = OrderedDict()
        self.cache_bytes = 0
        self.read_count = 0
        self.hit_count = 0

    def _build_mesh(self, crop: HeightCrop) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        px = self.raster.pixel_size_m
        h, w = crop.height_m.shape
        z_base = float(crop.height_m.min() - 2.0 * px)
        verts_parts: list[np.ndarray] = []
        color_parts: list[np.ndarray] = []
        face_parts: list[np.ndarray] = []
        vertex_offset = 0

        def append_quads(quad_vertices: np.ndarray, quad_colors: np.ndarray) -> None:
            nonlocal vertex_offset
            if quad_vertices.size == 0:
                return
            qn = quad_vertices.shape[0]
            verts = quad_vertices.reshape(-1, 3).astype(np.float32, copy=False)
            cols = quad_colors.reshape(-1, 3).astype(np.uint8, copy=False)
            base = np.arange(vertex_offset, vertex_offset + qn * 4, 4, dtype=np.uint32)
            faces = np.concatenate(
                [
                    np.stack([base + 0, base + 1, base + 2], axis=1),
                    np.stack([base + 2, base + 1, base + 3], axis=1),
                ],
                axis=0,
            ).astype(np.uint32, copy=False)
            verts_parts.append(verts)
            color_parts.append(cols)
            face_parts.append(faces)
            vertex_offset += qn * 4

        x_edges = crop.world_x_min + np.arange(w + 1, dtype=np.float32) * px
        y_edges_desc = crop.world_y_max - np.arange(h + 1, dtype=np.float32) * px

        # Top surface: piecewise-constant per 0.1m pixel cell.
        x0, x1 = np.meshgrid(x_edges[:-1], x_edges[1:], indexing="xy")
        y0, y1 = np.meshgrid(y_edges_desc[:-1], y_edges_desc[1:], indexing="xy")
        # meshgrid above returns [h+?]; rebuild explicitly to match (h,w)
        x0 = np.broadcast_to(x_edges[:-1][None, :], (h, w))
        x1 = np.broadcast_to(x_edges[1:][None, :], (h, w))
        y_top = np.broadcast_to(y_edges_desc[:-1][:, None], (h, w))
        y_bottom = np.broadcast_to(y_edges_desc[1:][:, None], (h, w))
        z_top = crop.height_m
        cell_rgb = crop.rgb_u8.astype(np.uint8, copy=False)
        top_quads = np.stack(
            [
                np.stack([x0, y_top, z_top], axis=-1),
                np.stack([x0, y_bottom, z_top], axis=-1),
                np.stack([x1, y_top, z_top], axis=-1),
                np.stack([x1, y_bottom, z_top], axis=-1),
            ],
            axis=2,
        ).reshape(-1, 4, 3)
        top_colors = np.repeat(cell_rgb[:, :, None, :], 4, axis=2).reshape(-1, 4, 3)
        append_quads(top_quads, top_colors)

        # Vertical walls between horizontal neighbors.
        if w > 1:
            z_l = crop.height_m[:, :-1]
            z_r = crop.height_m[:, 1:]
            wall_mask = np.abs(z_l - z_r) > 1.0e-4
            if np.any(wall_mask):
                rows, cols = np.nonzero(wall_mask)
                x_wall = crop.world_x_min + (cols + 1).astype(np.float32) * px
                y_top_w = crop.world_y_max - rows.astype(np.float32) * px
                y_bot_w = y_top_w - px
                z0 = np.minimum(z_l[wall_mask], z_r[wall_mask]).astype(np.float32, copy=False)
                z1 = np.maximum(z_l[wall_mask], z_r[wall_mask]).astype(np.float32, copy=False)
                wall_quads_x = np.stack(
                    [
                        np.stack([x_wall, y_top_w, z0], axis=-1),
                        np.stack([x_wall, y_bot_w, z0], axis=-1),
                        np.stack([x_wall, y_top_w, z1], axis=-1),
                        np.stack([x_wall, y_bot_w, z1], axis=-1),
                    ],
                    axis=1,
                )
                wall_rgb = crop.rgb_u8[rows, cols].copy()
                choose_right = z_r[wall_mask] >= z_l[wall_mask]
                wall_rgb[choose_right] = crop.rgb_u8[rows, cols + 1][choose_right]
                append_quads(wall_quads_x, np.repeat(wall_rgb[:, None, :], 4, axis=1))

        # Vertical walls between vertical neighbors.
        if h > 1:
            z_t = crop.height_m[:-1, :]
            z_b = crop.height_m[1:, :]
            wall_mask = np.abs(z_t - z_b) > 1.0e-4
            if np.any(wall_mask):
                rows, cols = np.nonzero(wall_mask)
                y_wall = crop.world_y_max - (rows + 1).astype(np.float32) * px
                x_left = crop.world_x_min + cols.astype(np.float32) * px
                x_right = x_left + px
                z0 = np.minimum(z_t[wall_mask], z_b[wall_mask]).astype(np.float32, copy=False)
                z1 = np.maximum(z_t[wall_mask], z_b[wall_mask]).astype(np.float32, copy=False)
                wall_quads_y = np.stack(
                    [
                        np.stack([x_left, y_wall, z0], axis=-1),
                        np.stack([x_right, y_wall, z0], axis=-1),
                        np.stack([x_left, y_wall, z1], axis=-1),
                        np.stack([x_right, y_wall, z1], axis=-1),
                    ],
                    axis=1,
                )
                wall_rgb = crop.rgb_u8[rows, cols].copy()
                choose_bottom = z_b[wall_mask] >= z_t[wall_mask]
                wall_rgb[choose_bottom] = crop.rgb_u8[rows + 1, cols][choose_bottom]
                append_quads(wall_quads_y, np.repeat(wall_rgb[:, None, :], 4, axis=1))

        # Boundary skirts down to a low base plane so crop edges don't stay open.
        north = crop.height_m[0, :]
        south = crop.height_m[-1, :]
        west = crop.height_m[:, 0]
        east = crop.height_m[:, -1]
        append_quads(
            np.stack(
                [
                    np.stack([x_edges[:-1], np.full(w, crop.world_y_max, dtype=np.float32), np.full(w, z_base, dtype=np.float32)], axis=-1),
                    np.stack([x_edges[1:], np.full(w, crop.world_y_max, dtype=np.float32), np.full(w, z_base, dtype=np.float32)], axis=-1),
                    np.stack([x_edges[:-1], np.full(w, crop.world_y_max, dtype=np.float32), north.astype(np.float32, copy=False)], axis=-1),
                    np.stack([x_edges[1:], np.full(w, crop.world_y_max, dtype=np.float32), north.astype(np.float32, copy=False)], axis=-1),
                ],
                axis=1,
            ),
            np.repeat(crop.rgb_u8[0, :, :][:, None, :], 4, axis=1),
        )
        append_quads(
            np.stack(
                [
                    np.stack([x_edges[:-1], np.full(w, crop.world_y_min, dtype=np.float32), np.full(w, z_base, dtype=np.float32)], axis=-1),
                    np.stack([x_edges[1:], np.full(w, crop.world_y_min, dtype=np.float32), np.full(w, z_base, dtype=np.float32)], axis=-1),
                    np.stack([x_edges[:-1], np.full(w, crop.world_y_min, dtype=np.float32), south.astype(np.float32, copy=False)], axis=-1),
                    np.stack([x_edges[1:], np.full(w, crop.world_y_min, dtype=np.float32), south.astype(np.float32, copy=False)], axis=-1),
                ],
                axis=1,
            ),
            np.repeat(crop.rgb_u8[-1, :, :][:, None, :], 4, axis=1),
        )
        append_quads(
            np.stack(
                [
                    np.stack([np.full(h, crop.world_x_min, dtype=np.float32), y_edges_desc[:-1], np.full(h, z_base, dtype=np.float32)], axis=-1),
                    np.stack([np.full(h, crop.world_x_min, dtype=np.float32), y_edges_desc[1:], np.full(h, z_base, dtype=np.float32)], axis=-1),
                    np.stack([np.full(h, crop.world_x_min, dtype=np.float32), y_edges_desc[:-1], west.astype(np.float32, copy=False)], axis=-1),
                    np.stack([np.full(h, crop.world_x_min, dtype=np.float32), y_edges_desc[1:], west.astype(np.float32, copy=False)], axis=-1),
                ],
                axis=1,
            ),
            np.repeat(crop.rgb_u8[:, 0, :][:, None, :], 4, axis=1),
        )
        append_quads(
            np.stack(
                [
                    np.stack([np.full(h, crop.world_x_max, dtype=np.float32), y_edges_desc[:-1], np.full(h, z_base, dtype=np.float32)], axis=-1),
                    np.stack([np.full(h, crop.world_x_max, dtype=np.float32), y_edges_desc[1:], np.full(h, z_base, dtype=np.float32)], axis=-1),
                    np.stack([np.full(h, crop.world_x_max, dtype=np.float32), y_edges_desc[:-1], east.astype(np.float32, copy=False)], axis=-1),
                    np.stack([np.full(h, crop.world_x_max, dtype=np.float32), y_edges_desc[1:], east.astype(np.float32, copy=False)], axis=-1),
                ],
                axis=1,
            ),
            np.repeat(crop.rgb_u8[:, -1, :][:, None, :], 4, axis=1),
        )

        vertices = np.concatenate(verts_parts, axis=0).astype(np.float32, copy=False)
        colors = np.concatenate(color_parts, axis=0).astype(np.uint8, copy=False)
        faces = np.concatenate(face_parts, axis=0).astype(np.uint32, copy=False)
        return vertices, colors, faces

    def get(self, renderer: "PointRenderer", crop: HeightCrop) -> GpuHeightfieldMesh:
        key = f"r{crop.row0}_{crop.row1}_c{crop.col0}_{crop.col1}"
        cached = self.cache.get(key)
        if cached is not None:
            self.hit_count += 1
            self.cache.move_to_end(key)
            return cached

        vertices, colors, faces = self._build_mesh(crop)
        mesh = GpuHeightfieldMesh(renderer, vertices, colors, faces)
        while self.cache and self.cache_bytes + mesh.bytes_used > self.max_bytes:
            _, evict_mesh = self.cache.popitem(last=False)
            self.cache_bytes -= evict_mesh.bytes_used
            evict_mesh.release()
        self.cache[key] = mesh
        self.cache_bytes += mesh.bytes_used
        self.read_count += 1
        return mesh

    def info(self) -> dict[str, Any]:
        return {
            "mesh_count_cached": len(self.cache),
            "cache_bytes": int(self.cache_bytes),
            "read_count": int(self.read_count),
            "hit_count": int(self.hit_count),
            "max_bytes": int(self.max_bytes),
        }

    def release(self) -> None:
        for mesh in self.cache.values():
            mesh.release()
        self.cache.clear()
        self.cache_bytes = 0


class PointRenderer:
    def __init__(self, *, width: int, height: int, backend: str, gpu: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self.backend = backend
        self.gpu = int(gpu)
        self.ctx = moderngl.create_context(standalone=True, backend=backend, gpu=gpu)
        self.ctx.enable_only(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
        self.prog = self.ctx.program(
            vertex_shader="""
                #version 330
                uniform mat4 u_mvp;
                uniform vec3 u_eye;
                uniform float u_point_size;
                in vec3 in_position;
                in uvec3 in_color_u8;
                in vec3 in_normal;
                out vec3 v_color;
                out float v_facing;
                void main() {
                    gl_Position = u_mvp * vec4(in_position, 1.0);
                    gl_PointSize = u_point_size;
                    vec3 to_camera = normalize(u_eye - in_position);
                    v_facing = dot(normalize(in_normal), to_camera);
                    v_color = vec3(in_color_u8) / 255.0;
                }
            """,
            fragment_shader="""
                #version 330
                uniform int u_backface_cull;
                in vec3 v_color;
                in float v_facing;
                out vec4 fragColor;
                void main() {
                    if (u_backface_cull != 0 && v_facing <= 0.0) {
                        discard;
                    }
                    fragColor = vec4(v_color, 1.0);
                }
            """,
        )
        self.mesh_prog = self.ctx.program(
            vertex_shader="""
                #version 330
                uniform mat4 u_mvp;
                in vec3 in_position;
                in vec3 in_color;
                out vec3 v_color;
                void main() {
                    gl_Position = u_mvp * vec4(in_position, 1.0);
                    v_color = in_color;
                }
            """,
            fragment_shader="""
                #version 330
                in vec3 v_color;
                out vec4 fragColor;
                void main() {
                    fragColor = vec4(v_color, 1.0);
                }
            """,
        )
        self.current_size: tuple[int, int] | None = None
        self.color_tex: moderngl.Texture | None = None
        self.depth_tex: moderngl.Texture | None = None
        self.fbo: moderngl.Framebuffer | None = None
        self.ensure_framebuffer(width, height)

    def ensure_framebuffer(self, width: int, height: int) -> None:
        width = int(width)
        height = int(height)
        if self.current_size == (width, height):
            return
        if self.fbo is not None:
            self.fbo.release()
        if self.color_tex is not None:
            self.color_tex.release()
        if self.depth_tex is not None:
            self.depth_tex.release()
        self.color_tex = self.ctx.texture((width, height), components=4, dtype="f1")
        self.depth_tex = self.ctx.depth_texture((width, height))
        self.fbo = self.ctx.framebuffer(color_attachments=[self.color_tex], depth_attachment=self.depth_tex)
        self.fbo.use()
        self.width = width
        self.height = height
        self.current_size = (width, height)

    def info(self) -> dict[str, Any]:
        return {
            "gl_vendor": self.ctx.info.get("GL_VENDOR"),
            "gl_renderer": self.ctx.info.get("GL_RENDERER"),
            "gl_version": self.ctx.info.get("GL_VERSION"),
            "backend": self.backend,
            "gpu": self.gpu,
        }

    def _read_color_depth(self, *, height: int, width: int, znear: float, zfar: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.fbo is not None
        assert self.depth_tex is not None
        color = np.frombuffer(self.fbo.read(components=3, alignment=1), dtype=np.uint8).reshape(height, width, 3)
        depth_raw = np.frombuffer(self.depth_tex.read(), dtype=np.float32).reshape(height, width)
        color = np.flipud(color)
        depth_raw = np.flipud(depth_raw)
        mask = (depth_raw < 0.999999).astype(np.uint8) * 255
        depth_m = np.zeros((height, width), dtype=np.float32)
        if np.any(mask):
            depth_m[mask > 0] = linearize_depth(depth_raw[mask > 0], znear, zfar)
        return color, depth_m, mask

    def render_gpu_tiles(
        self,
        *,
        tiles: list[GpuNormalTile],
        mvp: np.ndarray,
        eye: np.ndarray,
        point_size_px: float,
        width: int,
        height: int,
        znear: float,
        zfar: float,
        background_rgb: tuple[int, int, int],
        backface_cull: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.ensure_framebuffer(width, height)
        assert self.fbo is not None
        assert self.depth_tex is not None
        bg = tuple(float(v) / 255.0 for v in background_rgb)
        self.fbo.clear(*bg, 1.0, depth=1.0)
        self.prog["u_mvp"].write(np.asarray(mvp.T, dtype=np.float32).tobytes())
        self.prog["u_eye"].value = tuple(float(v) for v in eye)
        self.prog["u_point_size"].value = float(point_size_px)
        self.prog["u_backface_cull"].value = int(bool(backface_cull))
        for tile in tiles:
            tile.vao.render(mode=moderngl.POINTS)
        return self._read_color_depth(height=height, width=width, znear=znear, zfar=zfar)

    def render_heightfield_mesh(
        self,
        *,
        mesh: GpuHeightfieldMesh,
        mvp: np.ndarray,
        width: int,
        height: int,
        znear: float,
        zfar: float,
        background_rgb: tuple[int, int, int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.ensure_framebuffer(width, height)
        assert self.fbo is not None
        bg = tuple(float(v) / 255.0 for v in background_rgb)
        self.fbo.clear(*bg, 1.0, depth=1.0)
        self.mesh_prog["u_mvp"].write(np.asarray(mvp.T, dtype=np.float32).tobytes())
        mesh.vao.render(mode=moderngl.TRIANGLES)
        return self._read_color_depth(height=height, width=width, znear=znear, zfar=zfar)

    def release(self) -> None:
        if self.fbo is not None:
            self.fbo.release()
        if self.color_tex is not None:
            self.color_tex.release()
        if self.depth_tex is not None:
            self.depth_tex.release()
        self.prog.release()
        self.mesh_prog.release()
        self.ctx.release()


class SceneService:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.plan = load_json(args.plan_json) if args.plan_json.exists() else None
        self.plan_by_tile = {tile["tile_tag"]: tile for tile in self.plan["tiles"]} if self.plan is not None else {}
        self.height_raster = AuthoritativeHeightRaster(
            pointer_json=args.current_raster_pointer,
            stage1_summary=args.stage1_summary,
            rgb_path=args.global_rgb,
            expected_pixel_size_m=float(args.zmono_pixel_size_m),
        )
        self.renderer = PointRenderer(
            width=int(args.default_image_width),
            height=int(args.default_image_height),
            backend=args.backend,
            gpu=int(args.gpu),
        )
        self.tile_metas = self._parse_tile_metas(
            tiles_dir=args.las_tiles_dir,
            baseline_tile_runs=args.baseline_normals_tile_runs,
            strict_reruns_dir=args.strict_reruns_dir,
            expand_frustum_m=float(args.expand_frustum_m),
        )
        self.tile_cache = NormalTileGpuCache(
            self.tile_metas,
            max_bytes=int(float(args.gpu_cache_gb) * (1024 ** 3)),
            verbose=bool(args.verbose),
        )
        self.mesh_cache = HeightfieldMeshGpuCache(
            self.height_raster,
            max_bytes=int(float(args.mesh_cache_gb) * (1024 ** 3)),
            verbose=bool(args.verbose),
        )

    def _build_normals_bin_map(self, baseline_tile_runs: Path, strict_reruns_dir: Path) -> dict[str, tuple[Path, str]]:
        out: dict[str, tuple[Path, str]] = {}
        for summary_path in sorted(baseline_tile_runs.glob("tile_r*_c*/summary.json")):
            summary = load_json(summary_path)
            out[str(summary["tile_key"])] = (Path(summary["output_bin"]), "baseline_stage3_17")
        if strict_reruns_dir.exists():
            for summary_path in sorted(strict_reruns_dir.glob("tile_r*_c*/summary.json")):
                summary = load_json(summary_path)
                tile_summary = summary["tiles"][0]
                out[str(tile_summary["tile_key"])] = (Path(tile_summary["output_bin"]), "strict_rerun_stage3_18")
        if not out:
            raise FileNotFoundError("No normals tile summaries found")
        return out

    def _parse_tile_metas(self, tiles_dir: Path, baseline_tile_runs: Path, strict_reruns_dir: Path, expand_frustum_m: float) -> dict[str, TileMeta]:
        bin_map = self._build_normals_bin_map(baseline_tile_runs, strict_reruns_dir)
        metas: dict[str, TileMeta] = {}
        for path in sorted(tiles_dir.glob("tile_r*_c*.las")):
            key = path.stem
            if key not in bin_map:
                raise FileNotFoundError(f"Missing normals bin for {key}")
            parts = key.split("_")
            row = int(parts[1][1:])
            col = int(parts[2][1:])
            with laspy.open(path) as src:
                header = src.header
                bbox_core_min = np.asarray(header.mins, dtype=np.float32)
                bbox_core_max = np.asarray(header.maxs, dtype=np.float32)
                bbox_query_min = bbox_core_min - float(expand_frustum_m)
                bbox_query_max = bbox_core_max + float(expand_frustum_m)
                bin_path, source = bin_map[key]
                metas[key] = TileMeta(
                    key=key,
                    row=row,
                    col=col,
                    bbox_core_min=bbox_core_min,
                    bbox_core_max=bbox_core_max,
                    bbox_query_min=bbox_query_min,
                    bbox_query_max=bbox_query_max,
                    point_count=int(header.point_count),
                    normals_bin=bin_path,
                    normals_source=source,
                )
        if not metas:
            raise FileNotFoundError(f"No LAS tiles found in {tiles_dir}")
        return metas

    def renderer_info(self) -> dict[str, Any]:
        info = self.renderer.info()
        info.update(
            {
                "tile_count": len(self.tile_metas),
                "gpu_cache": self.tile_cache.info(),
                "mesh_cache": self.mesh_cache.info(),
                "authoritative_height": {
                    "path": str(self.height_raster.height_path),
                    "shape_hw": [self.height_raster.height_h, self.height_raster.height_w],
                    "pixel_size_m": self.height_raster.pixel_size_m,
                    "rgb_path": str(self.height_raster.rgb_path),
                },
            }
        )
        return info

    def _build_camera_from_payload(self, payload: dict[str, Any]) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
        preset = payload.get("preset")
        if preset is not None:
            if self.plan is None:
                raise ValueError("preset rendering requires a loaded plan_json")
            if not isinstance(preset, dict):
                raise ValueError("preset must be an object")
            tile_tag = str(preset["tile_tag"])
            view_tag = str(preset["view_tag"])
            tile = self.plan_by_tile.get(tile_tag)
            if tile is None:
                raise ValueError(f"Unknown tile_tag: {tile_tag}")
            matches = [view for view in tile["views"] if view["tag"] == view_tag]
            if not matches:
                raise ValueError(f"Unknown view_tag {view_tag} for tile {tile_tag}")
            view = matches[0]
            eye = np.asarray(view["eye_xyz"], dtype=np.float32)
            target = np.asarray(view["target_xyz"], dtype=np.float32)
            up = np.asarray(view["up_xyz"], dtype=np.float32)
            return f"{tile_tag}_{view_tag}", eye, target, up

        tag = str(payload.get("tag", now_tag()))
        eye = to_array3("eye_xyz", payload.get("eye_xyz"))
        target = to_array3("target_xyz", payload.get("target_xyz"))
        up = to_array3("up_xyz", payload.get("up_xyz"), default=[0.0, 0.0, 1.0])
        return tag, eye, target, up

    def _select_keys(self, planes: np.ndarray) -> list[str]:
        picked = [meta.key for meta in self.tile_metas.values() if aabb_intersects_frustum(planes, meta.bbox_query_min, meta.bbox_query_max)]
        picked.sort()
        if not picked:
            raise RuntimeError("No tile normals bins intersect the requested camera frustum")
        return picked

    def _select_zmono_crop(
        self,
        *,
        keys: list[str],
        eye: np.ndarray,
        target: np.ndarray,
        up: np.ndarray,
        fov_deg: float,
        aspect: float,
    ) -> HeightCrop:
        candidate_min_z = float(min(self.tile_metas[key].bbox_core_min[2] for key in keys))
        plane_z = candidate_min_z - float(self.args.zmono_z_margin_m)

        forward = safe_unit(target - eye)
        right = safe_unit(np.cross(forward, up))
        true_up = safe_unit(np.cross(right, forward))
        tan_y = math.tan(math.radians(float(fov_deg)) * 0.5)
        tan_x = tan_y * float(aspect)

        samples_xy: list[np.ndarray] = [eye[:2], target[:2]]
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                ray_dir = safe_unit(forward + sx * tan_x * right + sy * tan_y * true_up)
                dz = float(ray_dir[2])
                if dz >= -1.0e-6:
                    continue
                t = (plane_z - float(eye[2])) / dz
                if t <= 0.0 or not np.isfinite(t):
                    continue
                hit = eye + ray_dir * t
                samples_xy.append(hit[:2])

        if len(samples_xy) < 4:
            mins = np.stack([self.tile_metas[key].bbox_query_min for key in keys], axis=0)
            maxs = np.stack([self.tile_metas[key].bbox_query_max for key in keys], axis=0)
            x_min = float(mins[:, 0].min())
            y_min = float(mins[:, 1].min())
            x_max = float(maxs[:, 0].max())
            y_max = float(maxs[:, 1].max())
        else:
            pts = np.stack(samples_xy, axis=0)
            pad = float(self.args.zmono_footprint_pad_m)
            x_min = float(pts[:, 0].min() - pad)
            y_min = float(pts[:, 1].min() - pad)
            x_max = float(pts[:, 0].max() + pad)
            y_max = float(pts[:, 1].max() + pad)

        return self.height_raster.crop_world_bbox(
            x_min=x_min,
            y_min=y_min,
            x_max=x_max,
            y_max=y_max,
        )

    def _render_one(self, payload: dict[str, Any]) -> dict[str, Any]:
        tag, eye, target, up = self._build_camera_from_payload(payload)
        width = int(payload.get("image_width", self.args.default_image_width))
        height = int(payload.get("image_height", self.args.default_image_height))
        fov_deg = float(payload.get("fov_deg", self.args.default_fov_deg))
        znear = float(payload.get("znear", self.args.default_znear))
        zfar = float(payload.get("zfar", self.args.default_zfar))
        point_size_px = float(payload.get("point_size_px", self.args.default_point_size_px))
        background_rgb = tuple(int(v) for v in payload.get("background_rgb", self.args.default_background_rgb))
        projection_error_threshold_m = float(
            payload.get("projection_error_threshold_m", self.args.default_projection_error_threshold_m)
        )
        mesh_visibility_epsilon_m = float(
            payload.get("mesh_visibility_epsilon_m", self.args.default_mesh_visibility_epsilon_m)
        )

        view = look_at(eye, target, up)
        inv_view = np.linalg.inv(view).astype(np.float32)
        proj = perspective(fov_deg, width / float(height), znear, zfar)
        mvp = proj @ view
        planes = extract_frustum_planes(mvp)

        t_select0 = time.perf_counter()
        keys = self._select_keys(planes)
        t_select1 = time.perf_counter()

        t_cache0 = time.perf_counter()
        tiles = [self.tile_cache.get(key, self.renderer) for key in keys]
        t_cache1 = time.perf_counter()

        t_zmono0 = time.perf_counter()
        zmono_crop = self._select_zmono_crop(
            keys=keys,
            eye=eye,
            target=target,
            up=up,
            fov_deg=fov_deg,
            aspect=width / float(height),
        )
        zmono_mesh = self.mesh_cache.get(self.renderer, zmono_crop)
        t_zmono1 = time.perf_counter()

        t_render0 = time.perf_counter()
        points_full_rgb, points_full_depth, points_full_mask = self.renderer.render_gpu_tiles(
            tiles=tiles,
            mvp=mvp,
            eye=eye,
            point_size_px=point_size_px,
            width=width,
            height=height,
            znear=znear,
            zfar=zfar,
            background_rgb=background_rgb,
            backface_cull=False,
        )
        front_rgb, front_depth, front_mask = self.renderer.render_gpu_tiles(
            tiles=tiles,
            mvp=mvp,
            eye=eye,
            point_size_px=point_size_px,
            width=width,
            height=height,
            znear=znear,
            zfar=zfar,
            background_rgb=background_rgb,
            backface_cull=True,
        )
        zmono_rgb, zmono_depth, zmono_mask = self.renderer.render_heightfield_mesh(
            mesh=zmono_mesh,
            mvp=mvp,
            width=width,
            height=height,
            znear=znear,
            zfar=zfar,
            background_rgb=background_rgb,
        )
        t_render1 = time.perf_counter()

        t_post0 = time.perf_counter()
        front_world = unproject_depth_to_world(front_depth, front_mask, proj, inv_view)
        front_valid = front_mask > 0
        front_points = front_world[front_valid]
        visible_mesh_world = unproject_depth_to_world(zmono_depth, zmono_mask, proj, inv_view)
        visible_mesh_points = visible_mesh_world[zmono_mask > 0]

        projection_error = np.full(front_depth.shape, np.nan, dtype=np.float32)
        projection_visible = np.zeros(front_depth.shape, dtype=bool)
        projected_surface_mask = np.zeros(front_depth.shape, dtype=bool)
        if front_points.shape[0] > 0:
            errors = nearest_visible_mesh_distance(front_points, visible_mesh_points)
            flat_valid = np.flatnonzero(front_valid.reshape(-1))
            projection_error.reshape(-1)[flat_valid] = errors
            projection_visible.reshape(-1)[flat_valid] = np.isfinite(errors)
            projected_surface_mask.reshape(-1)[flat_valid] = np.isfinite(errors)

        keep_mask = front_valid & np.isfinite(projection_error) & (projection_error <= projection_error_threshold_m)
        reject_mask = front_valid & (~keep_mask)
        final_mask = keep_mask
        final_rgb = np.zeros_like(front_rgb)
        final_rgb[:, :, 0] = background_rgb[0]
        final_rgb[:, :, 1] = background_rgb[1]
        final_rgb[:, :, 2] = background_rgb[2]
        final_rgb[final_mask] = front_rgb[final_mask]
        final_depth = np.zeros_like(front_depth)
        final_depth[final_mask] = front_depth[final_mask]
        t_post1 = time.perf_counter()

        render_dir = self.args.outdir / "requests" / tag
        render_dir.mkdir(parents=True, exist_ok=True)
        outputs = {
            "points_full_rgb_png": render_dir / "points_full_rgb.png",
            "points_full_mask_png": render_dir / "points_full_mask.png",
            "points_full_depth_png": render_dir / "points_full_depth.png",
            "points_full_depth_npy": render_dir / "points_full_depth.npy",
            "frontface_rgb_png": render_dir / "frontface_rgb.png",
            "frontface_mask_png": render_dir / "frontface_mask.png",
            "frontface_depth_png": render_dir / "frontface_depth.png",
            "frontface_depth_npy": render_dir / "frontface_depth.npy",
            "zmono_mesh_rgb_png": render_dir / "zmono_mesh_rgb.png",
            "zmono_mesh_mask_png": render_dir / "zmono_mesh_mask.png",
            "zmono_mesh_depth_png": render_dir / "zmono_mesh_depth.png",
            "zmono_mesh_depth_npy": render_dir / "zmono_mesh_depth.npy",
            "projection_error_png": render_dir / "projection_error.png",
            "projection_error_npy": render_dir / "projection_error.npy",
            "projection_visible_png": render_dir / "projection_visible.png",
            "projected_surface_mask_png": render_dir / "projected_surface_mask.png",
            "rejected_png": render_dir / "rejected.png",
            "final_rgb_png": render_dir / "final_rgb.png",
            "final_mask_png": render_dir / "final_mask.png",
            "final_depth_png": render_dir / "final_depth.png",
            "final_depth_npy": render_dir / "final_depth.npy",
            "meta_json": render_dir / "meta.json",
        }
        Image.fromarray(points_full_rgb).save(outputs["points_full_rgb_png"])
        Image.fromarray(points_full_mask).save(outputs["points_full_mask_png"])
        Image.fromarray(encode_depth_u8(points_full_depth, points_full_mask, znear, zfar)).save(outputs["points_full_depth_png"])
        np.save(outputs["points_full_depth_npy"], points_full_depth.astype(np.float32))
        Image.fromarray(front_rgb).save(outputs["frontface_rgb_png"])
        Image.fromarray(front_mask).save(outputs["frontface_mask_png"])
        Image.fromarray(encode_depth_u8(front_depth, front_mask, znear, zfar)).save(outputs["frontface_depth_png"])
        np.save(outputs["frontface_depth_npy"], front_depth.astype(np.float32))
        Image.fromarray(zmono_rgb).save(outputs["zmono_mesh_rgb_png"])
        Image.fromarray(zmono_mask).save(outputs["zmono_mesh_mask_png"])
        Image.fromarray(encode_depth_u8(zmono_depth, zmono_mask, znear, zfar)).save(outputs["zmono_mesh_depth_png"])
        np.save(outputs["zmono_mesh_depth_npy"], zmono_depth.astype(np.float32))
        proj_err_vis = np.zeros_like(front_rgb)
        finite_err = np.isfinite(projection_error) & front_valid
        if np.any(finite_err):
            denom = max(projection_error_threshold_m, 1.0e-6)
            norm = np.clip(projection_error / denom, 0.0, 1.0)
            proj_err_vis[..., 0] = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
            proj_err_vis[..., 1] = np.clip((1.0 - norm) * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(proj_err_vis).save(outputs["projection_error_png"])
        np.save(outputs["projection_error_npy"], projection_error.astype(np.float32))
        Image.fromarray((projection_visible.astype(np.uint8) * 255)).save(outputs["projection_visible_png"])
        Image.fromarray((projected_surface_mask.astype(np.uint8) * 255)).save(outputs["projected_surface_mask_png"])
        rejected_rgb = np.zeros_like(front_rgb)
        rejected_rgb[reject_mask] = np.array([255, 64, 64], dtype=np.uint8)
        Image.fromarray(rejected_rgb).save(outputs["rejected_png"])
        Image.fromarray(final_rgb).save(outputs["final_rgb_png"])
        Image.fromarray((final_mask.astype(np.uint8) * 255)).save(outputs["final_mask_png"])
        Image.fromarray(encode_depth_u8(final_depth, (final_mask.astype(np.uint8) * 255), znear, zfar)).save(outputs["final_depth_png"])
        np.save(outputs["final_depth_npy"], final_depth.astype(np.float32))

        candidate_points = int(sum(self.tile_metas[key].point_count for key in keys))
        summary = {
            "tag": tag,
            "camera": {
                "eye_xyz": eye.tolist(),
                "target_xyz": target.tolist(),
                "up_xyz": up.tolist(),
                "fov_deg": fov_deg,
                "znear": znear,
                "zfar": zfar,
                "pitch_semantics": "degrees_down_from_horizontal",
            },
            "image": {
                "width": width,
                "height": height,
                "point_size_px": point_size_px,
                "background_rgb": list(background_rgb),
            },
            "culling": {
                "backface_cull": True,
                "visibility_rule": "keep if frontface point is within threshold of the currently visible zmonotonic mesh surface point set reconstructed from the mesh z-buffer",
                "projection_error_threshold_m": projection_error_threshold_m,
                "mesh_visibility_epsilon_m": mesh_visibility_epsilon_m,
                "surface_projection_variant": "nearest_visible_mesh_surface_point_distance_only",
                "zmono_surface_semantics": "dense_0p1m_xy_zmonotonic_solid_mesh_with_top_surface_vertical_walls_and_boundary_skirts_without_invalid_fill_or_downsample",
                "default_for": "overlay point cloud perspective or oblique multiview rendering",
            },
            "candidate_tile_count": len(keys),
            "candidate_tile_keys": keys,
            "candidate_points": candidate_points,
            "normals_sources": {key: self.tile_metas[key].normals_source for key in keys},
            "zmono_crop": {
                "pixel_xyxy": [zmono_crop.col0, zmono_crop.row0, zmono_crop.col1, zmono_crop.row1],
                "shape_hw": [int(zmono_crop.height_m.shape[0]), int(zmono_crop.height_m.shape[1])],
                "world_xy_edges": [
                    zmono_crop.world_x_min,
                    zmono_crop.world_x_max,
                    zmono_crop.world_y_min,
                    zmono_crop.world_y_max,
                ],
                "mesh_vertex_count": int(zmono_mesh.vertex_count),
                "mesh_face_count": int(zmono_mesh.face_count),
                "z_step_m": float(self.args.zmono_z_step_m),
            },
            "pixel_stats": {
                "points_full_written_pixels": int((points_full_mask > 0).sum()),
                "frontface_written_pixels": int((front_mask > 0).sum()),
                "zmono_mesh_written_pixels": int((zmono_mask > 0).sum()),
                "projected_surface_pixels": int(projected_surface_mask.sum()),
                "projection_visible_pixels": int(projection_visible.sum()),
                "rejected_pixels": int(reject_mask.sum()),
                "final_written_pixels": int(final_mask.sum()),
                "frontface_keep_ratio_vs_full_points": float((front_mask > 0).sum() / max((points_full_mask > 0).sum(), 1)),
                "final_keep_ratio_vs_frontface": float(final_mask.sum() / max((front_mask > 0).sum(), 1)),
                "projection_error_p50_m": float(np.nanmedian(projection_error)) if np.any(np.isfinite(projection_error)) else None,
                "projection_error_p90_m": float(np.nanpercentile(projection_error[np.isfinite(projection_error)], 90)) if np.any(np.isfinite(projection_error)) else None,
            },
            "timing_ms": {
                "select": (t_select1 - t_select0) * 1000.0,
                "cache_load": (t_cache1 - t_cache0) * 1000.0,
                "zmono_mesh_prepare": (t_zmono1 - t_zmono0) * 1000.0,
                "render_total": (t_render1 - t_render0) * 1000.0,
                "postprocess": (t_post1 - t_post0) * 1000.0,
            },
            "outputs": {name: str(path) for name, path in outputs.items()},
            "renderer": self.renderer_info(),
        }
        outputs["meta_json"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    def render(self, payload: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        summary = self._render_one(payload)
        summary["timing_ms"]["request_total"] = (time.perf_counter() - started) * 1000.0
        return summary


def create_app(service: SceneService) -> Flask:
    app = Flask(__name__)

    @app.get("/healthz")
    def healthz():
        return jsonify(
            {
                "ok": True,
                "role": "birmingham_overlay_multiview_render_service_mainline",
                "default_method": "backface_cull_plus_nearest_visible_zmono_surface_occlusion_cull",
                "camera_semantics": {
                    "pitch_definition": "degrees_down_from_horizontal",
                    "preset_plan_value_deg": 60.0,
                },
                "renderer": service.renderer_info(),
                "plan_counts": self_counts(service.plan),
            }
        )

    @app.post("/render")
    def render_one():
        payload = request.get_json(force=True, silent=False)
        try:
            summary = service.render(payload or {})
            return jsonify({"ok": True, "result": summary})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    return app


def self_counts(plan: dict) -> dict:
    if plan is None:
        return {"tile_plan_semantics": "degrees_down_from_horizontal", "preset_plan_loaded": False}
    counts = dict(plan.get("counts", {}))
    counts["tile_plan_semantics"] = "60deg_down_from_horizontal"
    counts["preset_plan_loaded"] = True
    return counts


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    service = SceneService(args)
    app = create_app(service)
    startup = {
        "role": "birmingham_overlay_multiview_render_service_mainline",
        "default_method": "backface_cull_plus_nearest_visible_zmono_surface_occlusion_cull",
        "startup_utc": now_tag(),
        "renderer": service.renderer_info(),
        "plan_counts": self_counts(service.plan),
        "service": {
            "host": args.host,
            "port": args.port,
            "gpu_cache_gb": float(args.gpu_cache_gb),
            "mesh_cache_gb": float(args.mesh_cache_gb),
        },
        "hard_rules": [
            "For any future request that asks for multiview, oblique, or perspective rendering of the Birmingham overlay point cloud, use this service first.",
            "Do not route multiview overlay rendering requests to Potree, the old normals-cull develop line, or the deprecated mesh-depth-threshold line.",
            "Keep backface culling enabled and use nearest_visible_mesh_surface_point_distance_only occlusion culling with the default 0.5m threshold unless the user explicitly overrides it."
        ],
    }
    (args.outdir / "startup.json").write_text(json.dumps(startup, indent=2), encoding="utf-8")
    print(json.dumps(startup, indent=2))
    app.run(host=args.host, port=args.port, threaded=False, debug=False)


if __name__ == "__main__":
    main()
