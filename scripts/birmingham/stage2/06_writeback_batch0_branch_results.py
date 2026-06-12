#!/usr/bin/env python3
from __future__ import annotations

import json
import shutil
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from writeback_common import compute_center_branch_local, center_mask_from_row


Image.MAX_IMAGE_PIXELS = None

WORKSPACE = Path("/file/share/data_jyz/uav/generation_workspace")

INPUT_MANIFEST = WORKSPACE / "outputs/birmingham/stage2/develop/batch0_rerun_context_stability_input_v1/manifest.json"
RUN_RESULTS = WORKSPACE / "outputs/birmingham/stage2/develop/batch0_rerun_context_stability_nb2_run_v1/closed_loop_results.json"
DEFAULT_CENTER_ONLY_OUTDIR = WORKSPACE / "outputs/birmingham/stage2/develop/batch0_rerun_context_stability_nb2_center_only_writeback_v1"
DEFAULT_SAM_BLEND_OUTDIR = WORKSPACE / "outputs/birmingham/stage2/develop/batch0_rerun_context_stability_nb2_writeback_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write back accepted batch0 NB2 candidates to a canvas.")
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument("--mode", choices=("sam_blend", "center_only"), default="center_only")
    args = parser.parse_args()
    if args.outdir is None:
        args.outdir = DEFAULT_CENTER_ONLY_OUTDIR if args.mode == "center_only" else DEFAULT_SAM_BLEND_OUTDIR
    return args


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_mask(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def save_mask(path: Path, mask: np.ndarray) -> None:
    Image.fromarray(mask.astype(np.uint8) * 255, "L").save(path)


def center_weight_map(shape: tuple[int, int], center_xyxy_local: list[int]) -> np.ndarray:
    h, w = shape
    y, x = np.mgrid[0:h, 0:w]
    cx0, cy0, cx1, cy1 = map(int, center_xyxy_local)
    dx = np.maximum.reduce([cx0 - x, x - (cx1 - 1), np.zeros_like(x)]).astype(np.float32)
    dy = np.maximum.reduce([cy0 - y, y - (cy1 - 1), np.zeros_like(y)]).astype(np.float32)
    dist = np.sqrt(dx * dx + dy * dy)

    corners = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], dtype=np.float32)
    center_pts = np.array([[cx0, cy0], [cx1 - 1, cy0], [cx0, cy1 - 1], [cx1 - 1, cy1 - 1]], dtype=np.float32)
    max_dist = 0.0
    for px, py in center_pts:
        d = np.sqrt(((corners[:, 0] - px) ** 2 + (corners[:, 1] - py) ** 2)).max()
        max_dist = max(max_dist, float(d))
    if max_dist <= 0:
        return np.ones(shape, dtype=np.float32)
    return (1.0 - np.clip(dist / max_dist, 0.0, 1.0)).astype(np.float32)


def overlay(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.55) -> Image.Image:
    out = image.astype(np.float32).copy()
    col = np.array(color, dtype=np.float32)
    out[mask] = out[mask] * (1.0 - alpha) + col * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def save_overlay_thumbnail(path: Path, image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], max_side: int = 2400) -> None:
    h, w = image.shape[:2]
    scale = min(max_side / max(h, w), 1.0)
    if scale < 1.0:
        size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        small_img = np.asarray(Image.fromarray(image, "RGB").resize(size, Image.Resampling.BILINEAR))
        small_mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255, "L").resize(size, Image.Resampling.NEAREST)) > 127
    else:
        small_img = image
        small_mask = mask
    overlay(small_img, small_mask, color, alpha=0.55).save(path)


def padded_crop_rgb(image: np.ndarray, box: tuple[int, int, int, int], fill: tuple[int, int, int] = (190, 190, 190)) -> np.ndarray:
    x0, y0, x1, y1 = box
    h, w = image.shape[:2]
    out = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
    out[:, :] = np.array(fill, dtype=np.uint8)

    sx0 = max(0, x0)
    sy0 = max(0, y0)
    sx1 = min(w, x1)
    sy1 = min(h, y1)
    if sx0 >= sx1 or sy0 >= sy1:
        return out

    dx0 = sx0 - x0
    dy0 = sy0 - y0
    out[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = image[sy0:sy1, sx0:sx1]
    return out


def padded_crop_mask(mask: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    h, w = mask.shape[:2]
    out = np.zeros((y1 - y0, x1 - x0), dtype=bool)

    sx0 = max(0, x0)
    sy0 = max(0, y0)
    sx1 = min(w, x1)
    sy1 = min(h, y1)
    if sx0 >= sx1 or sy0 >= sy1:
        return out

    dx0 = sx0 - x0
    dy0 = sy0 - y0
    out[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = mask[sy0:sy1, sx0:sx1]
    return out


def draw_window_guides(image: Image.Image, x0: int, y0: int, row: dict, label: str) -> None:
    draw = ImageDraw.Draw(image)
    # Crop-local box for the 1024 window.
    draw.rectangle([512, 512, 1535, 1535], outline=(0, 255, 90), width=4)
    cx0, cy0, cx1, cy1 = map(int, row["center_xyxy_local"])
    draw.rectangle([512 + cx0, 512 + cy0, 512 + cx1 - 1, 512 + cy1 - 1], outline=(255, 220, 0), width=3)
    draw.text((18, 16), label, fill=(255, 255, 255), stroke_fill=(0, 0, 0), stroke_width=3)
    if x0 < 0 or y0 < 0:
        draw.text((18, 48), "gray padding = outside canvas", fill=(255, 255, 255), stroke_fill=(0, 0, 0), stroke_width=3)


def make_visualizations(
    outdir: Path,
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    changed: np.ndarray,
    windows: list[dict],
    rows_by_index: dict[int, dict],
) -> None:
    vis_dir = outdir / "window_2048_visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)
    for item in windows:
        row = rows_by_index[int(item["tile_index"])]
        x0, y0, x1, y1 = map(int, item["xyxy"])
        crop_box = (x0 - 512, y0 - 512, x1 + 512, y1 + 512)
        status = item.get("writeback_status", "applied")

        before_crop = padded_crop_rgb(before_rgb, crop_box)
        after_crop = padded_crop_rgb(after_rgb, crop_box)
        changed_crop = padded_crop_mask(changed, crop_box)

        after_img = Image.fromarray(after_crop, "RGB")
        draw_window_guides(after_img, crop_box[0], crop_box[1], row, f"{item['name']} after writeback ({status})")
        after_img.save(vis_dir / f"{item['name']}_after_writeback_2048.png")

        changed_img = overlay(after_crop, changed_crop, (255, 0, 255), alpha=0.45)
        draw_window_guides(changed_img, crop_box[0], crop_box[1], row, f"{item['name']} changed overlay ({status})")
        changed_img.save(vis_dir / f"{item['name']}_changed_overlay_2048.png")

        before_img = Image.fromarray(before_crop, "RGB")
        draw_window_guides(before_img, crop_box[0], crop_box[1], row, f"{item['name']} before")
        sheet = Image.new("RGB", (4096, 2048), (220, 220, 220))
        sheet.paste(before_img, (0, 0))
        sheet.paste(after_img, (2048, 0))
        sheet.save(vis_dir / f"{item['name']}_before_after_2048.png")


def main() -> int:
    args = parse_args()
    outdir = args.outdir.resolve()
    if outdir.exists():
        shutil.rmtree(outdir)
    canvas_dir = outdir / "canvas"
    mask_dir = outdir / "masks"
    canvas_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_json(INPUT_MANIFEST)
    run = load_json(RUN_RESULTS)
    rows_by_index = {int(row["index"]): row for row in manifest["selected"]}

    base_rgb_path = Path(manifest["source_rgb"])
    base_invalid_path = Path(manifest["source_invalid"])
    before_rgb = np.asarray(Image.open(base_rgb_path).convert("RGB"))
    rgb = before_rgb.copy()
    invalid = load_mask(base_invalid_path)

    changed = np.zeros(invalid.shape, dtype=bool)
    center_writeback = np.zeros(invalid.shape, dtype=bool)
    outside_sam_blended = np.zeros(invalid.shape, dtype=bool)
    replaced_river_mask = np.zeros(invalid.shape, dtype=bool)
    invalid_cleared = np.zeros(invalid.shape, dtype=bool)

    applied: list[dict] = []
    skipped: list[dict] = []

    for tile in run["tiles"]:
        if tile.get("status") != "completed" or not tile.get("selected_candidate"):
            row = rows_by_index[int(tile["index"])]
            skipped.append(
                {
                    "tile_index": int(tile["index"]),
                    "name": tile["name"],
                    "window_index": int(row["window_index"]),
                    "xyxy": [int(row["x0"]), int(row["y0"]), int(row["x1"]), int(row["y1"])],
                    "status": tile.get("status"),
                    "writeback_status": "skipped",
                }
            )
            continue

        idx = int(tile["index"])
        row = rows_by_index[idx]
        selected = tile["selected_candidate"]
        raw_path = Path(selected["raw_output"])
        sam_mask_path = selected.get("sam_mask")
        if not sam_mask_path or not Path(sam_mask_path).exists():
            raise FileNotFoundError(f"accepted tile {tile['name']} has no SAM3 mask: {sam_mask_path}")

        x0, y0, x1, y1 = map(int, (row["x0"], row["y0"], row["x1"], row["y1"]))
        raw = np.asarray(Image.open(raw_path).convert("RGB"))
        sam_local = load_mask(sam_mask_path)
        source_invalid_local = load_mask(row["outputs"]["source_invalid_mask"])
        exported_writeback_local = load_mask(row["outputs"]["writeback_mask"])

        expected_shape = (y1 - y0, x1 - x0)
        if (
            raw.shape[:2] != expected_shape
            or sam_local.shape != expected_shape
            or source_invalid_local.shape != expected_shape
            or exported_writeback_local.shape != expected_shape
        ):
            raise ValueError(
                f"shape mismatch for {tile['name']}: raw={raw.shape[:2]} sam={sam_local.shape} "
                f"source_invalid={source_invalid_local.shape} writeback={exported_writeback_local.shape} expected={expected_shape}"
            )

        center_mask = center_mask_from_row(row, expected_shape)

        crop_rgb = rgb[y0:y1, x0:x1]
        crop_invalid = invalid[y0:y1, x0:x1]

        center_local = compute_center_branch_local(
            str(row.get("tile_type", "")).lower(),
            center_mask,
            source_invalid_local,
            exported_writeback_local,
            sam_local,
        )
        outside_local = sam_local & (~center_mask) if args.mode == "sam_blend" else np.zeros_like(sam_local)
        center_invalid_clear_local = center_local & crop_invalid

        if np.any(center_local):
            crop_rgb[center_local] = raw[center_local]
            crop_invalid[center_invalid_clear_local] = False

        if np.any(outside_local):
            weights = center_weight_map(expected_shape, row["center_xyxy_local"])
            alpha = weights[outside_local][..., None]
            blended = crop_rgb[outside_local].astype(np.float32) * (1.0 - alpha) + raw[outside_local].astype(np.float32) * alpha
            crop_rgb[outside_local] = np.clip(blended, 0, 255).astype(np.uint8)
        else:
            weights = None

        local_changed = center_local | outside_local
        changed[y0:y1, x0:x1] |= local_changed
        center_writeback[y0:y1, x0:x1] |= center_local
        outside_sam_blended[y0:y1, x0:x1] |= outside_local
        replaced_river_mask[y0:y1, x0:x1] |= outside_local
        invalid_cleared[y0:y1, x0:x1] |= center_invalid_clear_local

        applied.append(
            {
                "tile_index": idx,
                "name": tile["name"],
                "window_index": int(row["window_index"]),
                "xyxy": [x0, y0, x1, y1],
                "center_xyxy_local": row["center_xyxy_local"],
                "candidate_index": int(selected["candidate_index"]),
                "raw_output": str(raw_path.resolve()),
                "sam_mask_path": str(Path(sam_mask_path).resolve()),
                "source_invalid_mask": row["outputs"]["source_invalid_mask"],
                "exported_writeback_mask": row["outputs"]["writeback_mask"],
                "center_writeback_pixels": int(center_local.sum()),
                "center_invalid_cleared_pixels": int(center_invalid_clear_local.sum()),
                "center_source_invalid_pixels": int((center_mask & source_invalid_local).sum()),
                "center_exported_writeback_pixels": int((center_mask & exported_writeback_local).sum()),
                "outside_sam_blended_pixels": int(outside_local.sum()),
                "sam_pixels_total": int(sam_local.sum()),
                "changed_pixels_total": int(local_changed.sum()),
                "outside_alpha_min": float(weights[outside_local].min())
                if np.any(outside_local)
                else None,
                "outside_alpha_max": float(weights[outside_local].max())
                if np.any(outside_local)
                else None,
                "writeback_status": "applied",
            }
        )

    Image.fromarray(rgb, "RGB").save(canvas_dir / "rgb_canvas.png")
    save_mask(canvas_dir / "invalid_mask.png", invalid)
    save_mask(mask_dir / "changed_mask.png", changed)
    save_mask(mask_dir / "center_writeback_mask.png", center_writeback)
    save_mask(mask_dir / "invalid_cleared_mask.png", invalid_cleared)
    save_mask(mask_dir / "outside_sam_blended_mask.png", outside_sam_blended)
    save_mask(mask_dir / "replaced_river_mask.png", replaced_river_mask)
    save_overlay_thumbnail(canvas_dir / "changed_overlay_max2400.png", rgb, changed, (255, 0, 255))
    save_overlay_thumbnail(canvas_dir / "center_writeback_overlay_max2400.png", rgb, center_writeback, (255, 220, 0))
    save_overlay_thumbnail(canvas_dir / "outside_sam_blended_overlay_max2400.png", rgb, outside_sam_blended, (0, 180, 255))

    make_visualizations(outdir, before_rgb, rgb, changed, applied + skipped, rows_by_index)

    summary = {
        "method": {
            "base_canvas": "stage1 RGB/invalid from the input manifest",
            "mode": args.mode,
            "center_branch": "center_mask AND (source_invalid_before_window_knn OR exported_writeback_mask OR SAM3)",
            "invalid_update": "Only center_branch pixels are cleared in invalid_mask. Outside-center SAM3 blending changes RGB only and remains invalid.",
            "outside_center_branch": "SAM3 AND NOT center_mask, alpha blended over the current canvas with alpha from center_weight_map; visible only to later river/estuary input export via replaced_river_mask.",
            "not_used": "selected_candidate.final_writeback_mask is intentionally not used for canvas writeback",
        },
        "inputs": {
            "manifest": str(INPUT_MANIFEST.resolve()),
            "run_results": str(RUN_RESULTS.resolve()),
            "base_rgb": str(base_rgb_path.resolve()),
            "base_invalid": str(base_invalid_path.resolve()),
        },
        "applied_window_count": len(applied),
        "skipped_window_count": len(skipped),
        "applied_windows": applied,
        "skipped_windows": skipped,
        "outputs": {
            "rgb_canvas": str((canvas_dir / "rgb_canvas.png").resolve()),
            "invalid_mask": str((canvas_dir / "invalid_mask.png").resolve()),
            "changed_mask": str((mask_dir / "changed_mask.png").resolve()),
            "center_writeback_mask": str((mask_dir / "center_writeback_mask.png").resolve()),
            "invalid_cleared_mask": str((mask_dir / "invalid_cleared_mask.png").resolve()),
            "outside_sam_blended_mask": str((mask_dir / "outside_sam_blended_mask.png").resolve()),
            "replaced_river_mask": str((mask_dir / "replaced_river_mask.png").resolve()),
            "window_2048_visualizations": str((outdir / "window_2048_visualizations").resolve()),
        },
    }
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
