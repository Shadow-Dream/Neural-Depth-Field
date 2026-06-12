#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree


Image.MAX_IMAGE_PIXELS = None


ROOT = Path("/data/data_jyz/uav/generation_workspace")
INPUT_SUMMARY = ROOT / "outputs/birmingham/stage3/develop/20260603_random512_oblique_angle_compare_develop_only_v1/summary.json"
DEFAULT_OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260603_random512_oblique_angle_compare_develop_only_v1/knn_dilate_fill_e45_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Develop-only image-plane repair for the 45-degree random 512 oblique renders: "
            "regularize the render mask with close+dilate, then fill newly covered pixels with KNN."
        )
    )
    parser.add_argument("--input-summary", type=Path, default=INPUT_SUMMARY)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--target-angle", type=float, default=45.0)
    parser.add_argument("--close-kernel", type=int, default=5)
    parser.add_argument("--close-iterations", type=int, default=1)
    parser.add_argument("--dilate-kernel", type=int, default=3)
    parser.add_argument("--dilate-iterations", type=int, default=1)
    parser.add_argument("--knn-k", type=int, default=4)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def ensure_odd(v: int) -> int:
    return v if v % 2 == 1 else v + 1


def encode_depth_preview(depth_m: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros(depth_m.shape, dtype=np.uint8)
    valid = mask > 0
    if not np.any(valid):
        return out
    lo = float(depth_m[valid].min())
    hi = float(depth_m[valid].max())
    denom = max(hi - lo, 1.0e-6)
    norm = 1.0 - ((depth_m[valid] - lo) / denom)
    out[valid] = np.clip(norm * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def knn_fill(
    rgb: np.ndarray,
    depth: np.ndarray,
    valid_mask: np.ndarray,
    target_mask: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    valid_yx = np.argwhere(valid_mask > 0)
    fill_yx = np.argwhere(target_mask > 0)
    if fill_yx.size == 0:
        return rgb.copy(), depth.copy()
    if valid_yx.size == 0:
        raise RuntimeError("No valid pixels available for KNN fill")

    tree = cKDTree(valid_yx.astype(np.float32))
    query_k = min(int(k), len(valid_yx))
    distances, indices = tree.query(fill_yx.astype(np.float32), k=query_k)
    if query_k == 1:
        distances = distances[:, None]
        indices = indices[:, None]

    weights = 1.0 / np.clip(distances, 1.0, None)
    weights_sum = weights.sum(axis=1, keepdims=True)
    weights = weights / np.clip(weights_sum, 1.0e-8, None)

    src_yx = valid_yx[indices]
    src_rgb = rgb[src_yx[..., 0], src_yx[..., 1], :].astype(np.float32)
    src_depth = depth[src_yx[..., 0], src_yx[..., 1]].astype(np.float32)

    filled_rgb = rgb.copy()
    filled_depth = depth.copy()
    rgb_values = np.sum(src_rgb * weights[..., None], axis=1)
    depth_values = np.sum(src_depth * weights, axis=1)
    filled_rgb[fill_yx[:, 0], fill_yx[:, 1], :] = np.clip(np.round(rgb_values), 0, 255).astype(np.uint8)
    filled_depth[fill_yx[:, 0], fill_yx[:, 1]] = depth_values.astype(np.float32)
    return filled_rgb, filled_depth


def add_label(image: Image.Image, text: str) -> Image.Image:
    out = image.convert("RGB")
    draw = ImageDraw.Draw(out)
    draw.rectangle((0, 0, out.width, 34), fill=(0, 0, 0))
    draw.text((10, 9), text, fill=(255, 255, 255))
    return out


def build_pair_sheet(before: Path, after: Path, label: str, outpath: Path) -> None:
    before_img = add_label(Image.open(before).convert("RGB"), f"{label} before")
    after_img = add_label(Image.open(after).convert("RGB"), f"{label} after")
    sheet = Image.new("RGB", (before_img.width * 2, before_img.height), (16, 16, 16))
    sheet.paste(before_img, (0, 0))
    sheet.paste(after_img, (before_img.width, 0))
    outpath.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(outpath)


def build_contact_sheet(paths: list[Path], labels: list[str], rows: int, cols: int, outpath: Path) -> None:
    if not paths:
        raise RuntimeError("No images to compose")
    images = [add_label(Image.open(path).convert("RGB"), label) for path, label in zip(paths, labels)]
    w, h = images[0].size
    sheet = Image.new("RGB", (cols * w, rows * h), (16, 16, 16))
    for idx, image in enumerate(images):
        r = idx // cols
        c = idx % cols
        sheet.paste(image, (c * w, r * h))
    outpath.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(outpath)


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    rgb_dir = args.outdir / "rgb"
    depth_dir = args.outdir / "depth"
    mask_dir = args.outdir / "mask"
    review_dir = args.outdir / "review"
    meta_dir = args.outdir / "meta"
    for path in [rgb_dir, depth_dir, mask_dir, review_dir, meta_dir]:
        path.mkdir(parents=True, exist_ok=True)

    summary = load_json(args.input_summary)
    rows = [row for row in summary["rows"] if abs(float(row["pitch_deg_down_from_horizontal"]) - float(args.target_angle)) < 1.0e-6]
    if not rows:
        raise RuntimeError(f"No rows found for angle {args.target_angle}")

    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ensure_odd(int(args.close_kernel)), ensure_odd(int(args.close_kernel))))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ensure_odd(int(args.dilate_kernel)), ensure_odd(int(args.dilate_kernel))))

    processed_rows: list[dict] = []
    pair_paths: list[Path] = []
    pair_labels: list[str] = []
    after_paths: list[Path] = []
    after_labels: list[str] = []

    for row in sorted(rows, key=lambda item: item["tile_tag"]):
        rgb_path = Path(row["rgb_path"])
        mask_path = ROOT / row["render_result"]["outputs"]["mask_png"]
        depth_path = ROOT / row["render_result"]["outputs"]["depth_npy"]

        rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
        mask_u8 = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
        depth_m = np.load(depth_path)

        closed = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, close_kernel, iterations=int(args.close_iterations))
        refined = cv2.dilate(closed, dilate_kernel, iterations=int(args.dilate_iterations))
        fill_mask = ((refined > 0) & (mask_u8 == 0)).astype(np.uint8) * 255

        filled_rgb, filled_depth = knn_fill(
            rgb=rgb,
            depth=depth_m,
            valid_mask=mask_u8,
            target_mask=fill_mask,
            k=int(args.knn_k),
        )
        final_mask = np.maximum(mask_u8, fill_mask).astype(np.uint8)
        depth_preview = encode_depth_preview(filled_depth, final_mask)

        stem = rgb_path.stem
        out_rgb = rgb_dir / f"{stem}_knn_dilate.png"
        out_depth_png = depth_dir / f"{stem}_knn_dilate_depth.png"
        out_depth_npy = depth_dir / f"{stem}_knn_dilate_depth.npy"
        out_mask = mask_dir / f"{stem}_knn_dilate_mask.png"
        out_pair = review_dir / f"{stem}_before_after.png"

        Image.fromarray(filled_rgb).save(out_rgb)
        Image.fromarray(depth_preview).save(out_depth_png)
        np.save(out_depth_npy, filled_depth.astype(np.float32))
        Image.fromarray(final_mask).save(out_mask)
        build_pair_sheet(rgb_path, out_rgb, stem, out_pair)

        processed = {
            "tile_tag": row["tile_tag"],
            "azimuth_deg": float(row["azimuth_deg"]),
            "pitch_deg_down_from_horizontal": float(row["pitch_deg_down_from_horizontal"]),
            "input_rgb": str(rgb_path),
            "input_mask": str(mask_path),
            "input_depth": str(depth_path),
            "output_rgb": str(out_rgb),
            "output_depth_png": str(out_depth_png),
            "output_depth_npy": str(out_depth_npy),
            "output_mask": str(out_mask),
            "before_after_pair": str(out_pair),
            "counts": {
                "orig_valid_pixels": int((mask_u8 > 0).sum()),
                "filled_pixels_added": int((fill_mask > 0).sum()),
                "final_valid_pixels": int((final_mask > 0).sum()),
            },
        }
        save_json(meta_dir / f"{stem}.json", processed)
        processed_rows.append(processed)
        pair_paths.append(out_pair)
        pair_labels.append(stem)
        after_paths.append(out_rgb)
        after_labels.append(stem)

    build_contact_sheet(pair_paths, pair_labels, rows=2, cols=2, outpath=review_dir / "before_after_contact_sheet.png")
    build_contact_sheet(after_paths, after_labels, rows=2, cols=2, outpath=review_dir / "after_only_contact_sheet.png")

    result = {
        "role": "random512_oblique_angle_compare_e45_knn_dilate_fill",
        "develop_only": True,
        "do_not_use_as_default": True,
        "inputs": {
            "input_summary": str(args.input_summary),
            "target_angle": float(args.target_angle),
        },
        "settings": {
            "close_kernel": int(ensure_odd(int(args.close_kernel))),
            "close_iterations": int(args.close_iterations),
            "dilate_kernel": int(ensure_odd(int(args.dilate_kernel))),
            "dilate_iterations": int(args.dilate_iterations),
            "knn_k": int(args.knn_k),
        },
        "counts": {
            "image_count": len(processed_rows),
            "filled_pixels_added_total": int(sum(row["counts"]["filled_pixels_added"] for row in processed_rows)),
            "filled_pixels_added_avg": float(sum(row["counts"]["filled_pixels_added"] for row in processed_rows) / max(1, len(processed_rows))),
        },
        "outputs": {
            "rgb_dir": str(rgb_dir),
            "depth_dir": str(depth_dir),
            "mask_dir": str(mask_dir),
            "review_dir": str(review_dir),
            "before_after_contact_sheet": str(review_dir / "before_after_contact_sheet.png"),
            "after_only_contact_sheet": str(review_dir / "after_only_contact_sheet.png"),
        },
        "rows": processed_rows,
    }
    save_json(args.outdir / "summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
