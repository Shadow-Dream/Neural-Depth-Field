#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare RGB-space KNN + projected-region-dilate + magenta invalid overlay.")
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--depth", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--render-summary", type=Path, required=True)
    parser.add_argument("--dense-summary", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--region-dilate-radius", type=int, default=0)
    parser.add_argument("--supervision-erode-radius", type=int, default=16)
    parser.add_argument("--tag", required=True)
    return parser.parse_args()


def safe_unit(v: np.ndarray) -> np.ndarray:
    if v.ndim == 1:
        n = float(np.linalg.norm(v))
        if not np.isfinite(n) or n <= 1e-8:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        return (v / n).astype(np.float32)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return (v / np.clip(n, 1e-8, None)).astype(np.float32)


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    fwd = safe_unit(target - eye)
    right = safe_unit(np.cross(fwd, up))
    true_up = np.cross(right, fwd).astype(np.float32)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = right
    m[1, :3] = true_up
    m[2, :3] = -fwd
    m[0, 3] = -float(np.dot(right, eye))
    m[1, 3] = -float(np.dot(true_up, eye))
    m[2, 3] = float(np.dot(fwd, eye))
    return m


def perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def project_points(points: np.ndarray, eye: np.ndarray, target: np.ndarray, up: np.ndarray, width: int, height: int, fovy_deg: float):
    view = look_at(eye, target, up)
    proj = perspective(fovy_deg, width / float(height), 0.1, 5000.0)
    vh = np.concatenate([points, np.ones((len(points), 1), dtype=np.float32)], axis=1)
    cam = (view @ vh.T).T[:, :3]
    clip = (proj @ (view @ vh.T)).T
    w_clip = clip[:, 3]
    valid = w_clip > 1.0e-6
    ndc = np.zeros((len(points), 3), dtype=np.float32)
    ndc[valid] = clip[valid, :3] / w_clip[valid, None]
    valid &= (ndc[:, 0] >= -1.0) & (ndc[:, 0] <= 1.0) & (ndc[:, 1] >= -1.0) & (ndc[:, 1] <= 1.0)
    depth = (-cam[:, 2]).astype(np.float32)
    valid &= depth > 0.0
    px = ((ndc[:, 0] + 1.0) * 0.5 * (width - 1)).astype(np.int32)
    py = ((1.0 - (ndc[:, 1] + 1.0) * 0.5) * (height - 1)).astype(np.int32)
    return valid, px, py, depth


def local_knn_fill_rgb(rgb: np.ndarray, valid: np.ndarray, fill_mask: np.ndarray, kernel_size: int, knn_k: int) -> np.ndarray:
    radius = kernel_size // 2
    padded_rgb = np.pad(rgb, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    padded_valid = np.pad(valid, ((radius, radius), (radius, radius)), mode="constant", constant_values=False)
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    dist2_grid = (yy * yy + xx * xx).astype(np.float32)
    out = rgb.copy()
    ys, xs = np.nonzero(fill_mask)
    for y, x in zip(ys.tolist(), xs.tolist()):
        vwin = padded_valid[y : y + kernel_size, x : x + kernel_size]
        if not np.any(vwin):
            continue
        coords = np.column_stack(np.nonzero(vwin))
        d2 = dist2_grid[vwin]
        order = np.argsort(d2)[:knn_k]
        coords = coords[order]
        d2 = d2[order]
        colors = padded_rgb[y + coords[:, 0], x + coords[:, 1]].astype(np.float32)
        weights = 1.0 / np.maximum(d2, 1.0)
        out[y, x] = np.clip(np.sum(colors * weights[:, None], axis=0) / np.sum(weights), 0, 255)
    return out.astype(np.uint8)


def local_knn_fill_scalar(values: np.ndarray, valid: np.ndarray, fill_mask: np.ndarray, kernel_size: int, knn_k: int) -> np.ndarray:
    radius = kernel_size // 2
    padded_values = np.pad(values, ((radius, radius), (radius, radius)), mode="edge")
    padded_valid = np.pad(valid, ((radius, radius), (radius, radius)), mode="constant", constant_values=False)
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    dist2_grid = (yy * yy + xx * xx).astype(np.float32)
    out = values.copy().astype(np.float32)
    ys, xs = np.nonzero(fill_mask)
    for y, x in zip(ys.tolist(), xs.tolist()):
        vwin = padded_valid[y : y + kernel_size, x : x + kernel_size]
        if not np.any(vwin):
            continue
        vals = padded_values[y : y + kernel_size, x : x + kernel_size][vwin].astype(np.float32)
        d2 = dist2_grid[vwin]
        order = np.argsort(d2)[:knn_k]
        vals = vals[order]
        d2 = d2[order]
        weights = 1.0 / np.maximum(d2, 1.0)
        out[y, x] = float(np.sum(vals * weights) / np.sum(weights))
    return out


def depth_to_vis(depth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.zeros(depth.shape, dtype=np.uint8)
    vals = depth[valid & np.isfinite(depth)]
    if vals.size == 0:
        return out
    lo = float(np.percentile(vals, 1))
    hi = float(np.percentile(vals, 99))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(vals.min())
        hi = float(vals.max()) if float(vals.max()) > lo else lo + 1.0
    norm = np.zeros_like(depth, dtype=np.float32)
    ok = valid & np.isfinite(depth)
    norm[ok] = np.clip((hi - depth[ok]) / (hi - lo + 1e-6), 0.0, 1.0)
    out[ok] = np.clip(norm[ok] * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def save_mask(mask: np.ndarray, path: Path) -> None:
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)


def build_projected_region_mask(dense_summary_path: Path, render_summary_path: Path, out_hw: tuple[int, int], chunk_rows: int = 128) -> np.ndarray:
    dense_summary = json.loads(dense_summary_path.read_text(encoding="utf-8"))
    render_summary = json.loads(render_summary_path.read_text(encoding="utf-8"))

    dense = np.load(dense_summary["depth_4096"]).astype(np.float32)
    h4, w4 = dense.shape
    H, W = out_hw

    coord = dense_summary["coordinate_system"]
    pixel_size = float(coord["pixel_size_m_4k"])
    global_left, global_top = [float(v) for v in coord["global_top_left_xy"]]
    off_x, off_y = [float(v) for v in coord["original_canvas_offset_xy"]]
    win_x0, win_y0, _win_x1, _win_y1 = [float(v) for v in dense_summary["window_xyxy"]]

    eye = np.array(render_summary["eye_world"], dtype=np.float32)
    target = np.array(render_summary["target_world"], dtype=np.float32)
    fov_deg = float(render_summary["fov_deg"])
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    mask = np.zeros((H, W), dtype=bool)
    xs_full = np.arange(w4, dtype=np.float32)
    world_x = global_left + (win_x0 - off_x) * 0.1 + (xs_full + 0.5) * pixel_size
    for row0 in range(0, h4, chunk_rows):
        row1 = min(row0 + chunk_rows, h4)
        ys_full = np.arange(row0, row1, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(world_x, ys_full, indexing="xy")
        world_y = global_top - (win_y0 - off_y) * 0.1 - (grid_y + 0.5) * pixel_size
        world_z = dense[row0:row1].astype(np.float32)
        pts = np.stack([grid_x.reshape(-1), world_y.reshape(-1), world_z.reshape(-1)], axis=1)
        valid, px, py, _ = project_points(pts, eye, target, up, W, H, fov_deg)
        if np.any(valid):
            mask[py[valid], px[valid]] = True
    return mask


def main() -> None:
    args = parse_args()
    if args.kernel_size % 2 != 1 or args.kernel_size < 3:
        raise ValueError("--kernel-size must be odd and >= 3")
    args.outdir.mkdir(parents=True, exist_ok=True)

    rgb = np.asarray(Image.open(args.rgb).convert("RGB"), dtype=np.uint8)
    depth = np.load(args.depth).astype(np.float32)
    observed_mask = np.asarray(Image.open(args.mask).convert("L")) > 127
    if depth.shape != rgb.shape[:2] or observed_mask.shape != rgb.shape[:2]:
        raise ValueError("RGB/depth/mask shape mismatch")

    invalid0 = ~observed_mask
    kernel = np.ones((args.kernel_size, args.kernel_size), dtype=np.uint8)
    has_valid_neighbor = cv2.dilate(observed_mask.astype(np.uint8), kernel, iterations=1) > 0
    fill_mask = invalid0 & has_valid_neighbor

    rgb_knn = local_knn_fill_rgb(rgb, observed_mask, fill_mask, int(args.kernel_size), int(args.knn_k))
    depth_knn = local_knn_fill_scalar(depth, observed_mask, fill_mask, int(args.kernel_size), int(args.knn_k))
    valid_after_knn = observed_mask | fill_mask

    region_mask = build_projected_region_mask(args.dense_summary, args.render_summary, out_hw=depth.shape)
    if int(args.region_dilate_radius) > 0:
        r = int(args.region_dilate_radius)
        dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        region_mask = cv2.dilate(region_mask.astype(np.uint8), dil_kernel, iterations=1) > 0

    supervision_mask = valid_after_knn.copy()
    if int(args.supervision_erode_radius) > 0:
        r = int(args.supervision_erode_radius)
        ero_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        supervision_mask = cv2.erode(supervision_mask.astype(np.uint8), ero_kernel, iterations=1) > 0

    invalid_inside = region_mask & (~supervision_mask)

    rgb_magenta = rgb_knn.copy()
    rgb_magenta[invalid_inside] = np.array([255, 0, 255], dtype=np.uint8)

    depth_vis = depth_to_vis(depth_knn, valid_after_knn)
    region_vis = (region_mask.astype(np.uint8) * 255)
    invalid_vis = (invalid_inside.astype(np.uint8) * 255)

    Image.fromarray(rgb_knn).save(args.outdir / f"{args.tag}_01_rgb_knn5.png")
    np.save(args.outdir / f"{args.tag}_02_depth_knn5.npy", depth_knn.astype(np.float32))
    Image.fromarray(depth_vis).save(args.outdir / f"{args.tag}_02_depth_knn5_vis.png")
    save_mask(valid_after_knn, args.outdir / f"{args.tag}_03_valid_after_knn.png")
    save_mask(supervision_mask, args.outdir / f"{args.tag}_03b_supervision_mask_eroded.png")
    save_mask(region_mask, args.outdir / f"{args.tag}_04_projected_region_mask_dilated.png")
    save_mask(invalid_inside, args.outdir / f"{args.tag}_05_invalid_inside_region.png")
    Image.fromarray(rgb_magenta).save(args.outdir / f"{args.tag}_06_rgb_invalid_inside_magenta.png")

    tiles = [
        ("Raw RGB", rgb),
        ("KNN RGB", rgb_knn),
        ("Projected Region", np.stack([region_vis] * 3, axis=-1)),
        ("Invalid Inside", np.stack([invalid_vis] * 3, axis=-1)),
        ("Magenta Overlay", rgb_magenta),
        ("Depth KNN", np.stack([depth_vis] * 3, axis=-1)),
    ]
    pad = 20
    label_h = 34
    tile_h, tile_w = rgb.shape[:2]
    cols = 3
    rows = 2
    canvas = Image.new("RGB", (cols * tile_w + (cols + 1) * pad, rows * (tile_h + label_h) + (rows + 1) * pad), "white")
    draw = ImageDraw.Draw(canvas)
    for idx, (label, arr) in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        x = pad + c * (tile_w + pad)
        y = pad + r * (tile_h + label_h + pad)
        draw.text((x, y), label, fill=(0, 0, 0))
        canvas.paste(Image.fromarray(arr), (x, y + label_h))
    review_path = args.outdir / f"{args.tag}_07_review_sheet.png"
    canvas.save(review_path)

    summary = {
        "role": "rgbspace_projected_region_magenta",
        "rgb": str(args.rgb),
        "depth": str(args.depth),
        "mask": str(args.mask),
        "render_summary": str(args.render_summary),
        "dense_summary": str(args.dense_summary),
        "kernel_size": int(args.kernel_size),
        "knn_k": int(args.knn_k),
        "region_dilate_radius": int(args.region_dilate_radius),
        "supervision_erode_radius": int(args.supervision_erode_radius),
        "shape_hw": list(depth.shape),
        "raw_invalid_pixels": int(invalid0.sum()),
        "knn_filled_pixels": int(fill_mask.sum()),
        "projected_region_pixels": int(region_mask.sum()),
        "supervision_pixels_after_erode": int(supervision_mask.sum()),
        "invalid_inside_region_pixels": int(invalid_inside.sum()),
        "outputs": {
            "rgb_knn": str(args.outdir / f"{args.tag}_01_rgb_knn5.png"),
            "depth_knn": str(args.outdir / f"{args.tag}_02_depth_knn5.npy"),
            "depth_knn_vis": str(args.outdir / f"{args.tag}_02_depth_knn5_vis.png"),
            "valid_after_knn": str(args.outdir / f"{args.tag}_03_valid_after_knn.png"),
            "supervision_mask_eroded": str(args.outdir / f"{args.tag}_03b_supervision_mask_eroded.png"),
            "projected_region_mask_dilated": str(args.outdir / f"{args.tag}_04_projected_region_mask_dilated.png"),
            "invalid_inside_region": str(args.outdir / f"{args.tag}_05_invalid_inside_region.png"),
            "rgb_magenta": str(args.outdir / f"{args.tag}_06_rgb_invalid_inside_magenta.png"),
            "review_sheet": str(review_path),
        },
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
