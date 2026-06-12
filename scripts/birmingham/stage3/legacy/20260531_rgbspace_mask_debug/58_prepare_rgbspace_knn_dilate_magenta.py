#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare RGB-space KNN+dilate+magenta invalid overlays from rendered RGB/depth/mask.")
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--depth", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--tag", required=True)
    return parser.parse_args()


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


def fill_holes(mask: np.ndarray) -> np.ndarray:
    mask_u8 = (mask.astype(np.uint8) * 255)
    h, w = mask_u8.shape
    flood = mask_u8.copy()
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    filled = cv2.bitwise_or(mask_u8, holes)
    return filled > 0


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


def main() -> None:
    args = parse_args()
    if args.kernel_size % 2 != 1 or args.kernel_size < 3:
        raise ValueError("--kernel-size must be odd and >= 3")
    args.outdir.mkdir(parents=True, exist_ok=True)

    rgb = np.asarray(Image.open(args.rgb).convert("RGB"), dtype=np.uint8)
    depth = np.load(args.depth).astype(np.float32)
    mask = np.asarray(Image.open(args.mask).convert("L")) > 127
    if depth.shape != rgb.shape[:2] or mask.shape != rgb.shape[:2]:
        raise ValueError("RGB/depth/mask shape mismatch")

    invalid0 = ~mask
    kernel = np.ones((args.kernel_size, args.kernel_size), dtype=np.uint8)
    has_valid_neighbor = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1) > 0
    fill_mask = invalid0 & has_valid_neighbor

    rgb_knn = local_knn_fill_rgb(rgb, mask, fill_mask, int(args.kernel_size), int(args.knn_k))
    depth_knn = local_knn_fill_scalar(depth, mask, fill_mask, int(args.kernel_size), int(args.knn_k))
    valid_knn = mask | fill_mask

    region_seed = cv2.dilate(valid_knn.astype(np.uint8), kernel, iterations=1) > 0
    region_inside = fill_holes(region_seed)
    invalid_inside = region_inside & (~valid_knn)

    rgb_magenta = rgb_knn.copy()
    rgb_magenta[invalid_inside] = np.array([255, 0, 255], dtype=np.uint8)

    depth_vis = depth_to_vis(depth_knn, valid_knn)
    region_vis = (region_inside.astype(np.uint8) * 255)
    invalid_vis = (invalid_inside.astype(np.uint8) * 255)

    Image.fromarray(rgb_knn).save(args.outdir / f"{args.tag}_01_rgb_knn5.png")
    np.save(args.outdir / f"{args.tag}_02_depth_knn5.npy", depth_knn.astype(np.float32))
    Image.fromarray(depth_vis).save(args.outdir / f"{args.tag}_02_depth_knn5_vis.png")
    save_mask(valid_knn, args.outdir / f"{args.tag}_03_valid_after_knn.png")
    save_mask(region_inside, args.outdir / f"{args.tag}_04_inside_region_dilate_fill.png")
    save_mask(invalid_inside, args.outdir / f"{args.tag}_05_invalid_inside_region.png")
    Image.fromarray(rgb_magenta).save(args.outdir / f"{args.tag}_06_rgb_invalid_inside_magenta.png")

    tiles = [
        ("Raw RGB", rgb),
        ("KNN RGB", rgb_knn),
        ("Inside Region", np.stack([region_vis] * 3, axis=-1)),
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
        "role": "rgbspace_knn_dilate_magenta",
        "rgb": str(args.rgb),
        "depth": str(args.depth),
        "mask": str(args.mask),
        "kernel_size": int(args.kernel_size),
        "knn_k": int(args.knn_k),
        "shape_hw": list(depth.shape),
        "raw_invalid_pixels": int(invalid0.sum()),
        "knn_filled_pixels": int(fill_mask.sum()),
        "invalid_inside_region_pixels": int(invalid_inside.sum()),
        "outputs": {
            "rgb_knn": str(args.outdir / f"{args.tag}_01_rgb_knn5.png"),
            "depth_knn": str(args.outdir / f"{args.tag}_02_depth_knn5.npy"),
            "depth_knn_vis": str(args.outdir / f"{args.tag}_02_depth_knn5_vis.png"),
            "valid_after_knn": str(args.outdir / f"{args.tag}_03_valid_after_knn.png"),
            "inside_region": str(args.outdir / f"{args.tag}_04_inside_region_dilate_fill.png"),
            "invalid_inside_region": str(args.outdir / f"{args.tag}_05_invalid_inside_region.png"),
            "rgb_magenta": str(args.outdir / f"{args.tag}_06_rgb_invalid_inside_magenta.png"),
            "review_sheet": str(review_path),
        },
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
