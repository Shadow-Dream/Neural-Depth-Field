#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = None


ROOT = Path("/data/data_jyz/uav/generation_workspace")
SOURCE_SUMMARY = ROOT / "outputs/birmingham/stage3/develop/20260604_random512_e45_zmono_occlusion_compare_develop_only_v1/summary.json"
OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260604_random512_e45_zmono_occlusion_threshold_sweep_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize z-monotonic occlusion culling under multiple thresholds by coloring removed pixels. "
            "Larger thresholds are painted first, smaller thresholds are painted later. Develop-only."
        )
    )
    parser.add_argument("--source-summary", type=Path, default=SOURCE_SUMMARY)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.8, 0.5, 0.3, 0.2, 0.1])
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_occlusion_invalid_mask(mesh_depth: np.ndarray, pc_depth: np.ndarray, pc_observed_mask: np.ndarray, threshold_m: float) -> np.ndarray:
    mesh_valid = mesh_depth > 0
    valid_stack = []
    depth_stack = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            shifted_valid = np.roll(mesh_valid, shift=(dy, dx), axis=(0, 1))
            shifted_depth = np.roll(mesh_depth, shift=(dy, dx), axis=(0, 1))
            if dy > 0:
                shifted_valid[:dy, :] = False
                shifted_depth[:dy, :] = 0.0
            elif dy < 0:
                shifted_valid[dy:, :] = False
                shifted_depth[dy:, :] = 0.0
            if dx > 0:
                shifted_valid[:, :dx] = False
                shifted_depth[:, :dx] = 0.0
            elif dx < 0:
                shifted_valid[:, dx:] = False
                shifted_depth[:, dx:] = 0.0
            valid_stack.append(shifted_valid)
            depth_stack.append(shifted_depth)
    valid_neigh = np.stack(valid_stack, axis=0)
    depth_neigh = np.stack(depth_stack, axis=0)
    has_valid_mesh_neighbor = valid_neigh.any(axis=0)
    all_valid_neighbors_closer = np.logical_or(~valid_neigh, depth_neigh < (pc_depth[None, :, :] - threshold_m)).all(axis=0)
    return (pc_observed_mask > 0) & has_valid_mesh_neighbor & all_valid_neighbors_closer


def tile_to_cell_image(images: list[Image.Image], labels: list[str], spacing: int = 12, label_h: int = 28) -> Image.Image:
    widths = [img.width for img in images]
    heights = [img.height for img in images]
    canvas = Image.new("RGB", (sum(widths) + spacing * (len(images) - 1), max(heights) + label_h), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for img, label in zip(images, labels):
        canvas.paste(img, (x, label_h))
        draw.text((x + 8, 6), label, fill=(235, 235, 235))
        x += img.width + spacing
    return canvas


def add_legend(image: np.ndarray, legend_items: list[tuple[str, tuple[int, int, int]]]) -> np.ndarray:
    pil = Image.fromarray(image)
    draw = ImageDraw.Draw(pil)
    pad = 10
    sw = 18
    sh = 18
    line_h = 24
    box_w = 220
    box_h = pad * 2 + line_h * len(legend_items)
    draw.rectangle([pad, pad, pad + box_w, pad + box_h], fill=(0, 0, 0))
    for i, (label, color) in enumerate(legend_items):
        y = pad + 6 + i * line_h
        draw.rectangle([pad + 8, y, pad + 8 + sw, y + sh], fill=color)
        draw.text((pad + 8 + sw + 10, y), label, fill=(255, 255, 255))
    return np.asarray(pil)


def stack_rows(cells: list[Image.Image], out_path: Path) -> None:
    spacing = 20
    width = max(img.width for img in cells)
    height = sum(img.height for img in cells) + spacing * (len(cells) - 1)
    canvas = Image.new("RGB", (width, height), (8, 8, 8))
    y = 0
    for img in cells:
        canvas.paste(img, (0, y))
        y += img.height + spacing
    canvas.save(out_path)


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    review_dir = args.outdir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)

    thresholds = sorted({float(x) for x in args.thresholds}, reverse=True)
    if len(thresholds) < 2:
        raise ValueError("Need at least two thresholds")

    palette = [
        (255, 214, 10),
        (255, 140, 0),
        (255, 64, 128),
        (96, 180, 255),
        (0, 255, 140),
        (255, 0, 0),
    ]
    if len(thresholds) > len(palette):
        raise ValueError("Increase palette size for more thresholds")

    source = load_json(args.source_summary)
    rows = source["rows"]
    summary_rows: list[dict] = []
    overlay_cells: list[Image.Image] = []
    removed_cells: list[Image.Image] = []

    legend_items = [(f"thr={thr:.2f}m", palette[i]) for i, thr in enumerate(thresholds)]

    for row in rows:
        tile_tag = str(row["tile_tag"])
        result = row["render_result"]
        outputs = result["outputs"]

        front_rgb = np.asarray(Image.open(outputs["frontface_rgb_png"]).convert("RGB"))
        front_mask = np.asarray(Image.open(outputs["frontface_mask_png"]).convert("L")) > 0
        front_depth = np.load(outputs["frontface_depth_npy"]).astype(np.float32)
        zmono_depth = np.load(outputs["zmono_mesh_depth_npy"]).astype(np.float32)

        dark_bg = (front_rgb.astype(np.float32) * 0.35).astype(np.uint8)
        removed_only = np.zeros_like(front_rgb, dtype=np.uint8)

        masks_by_thr: dict[float, np.ndarray] = {}
        overlay = dark_bg.copy()
        for i, thr in enumerate(thresholds):
            invalid = compute_occlusion_invalid_mask(
                mesh_depth=zmono_depth,
                pc_depth=front_depth,
                pc_observed_mask=front_mask.astype(np.uint8) * 255,
                threshold_m=float(thr),
            )
            masks_by_thr[thr] = invalid
            color = np.asarray(palette[i], dtype=np.uint8)
            overlay[invalid] = color
            removed_only[invalid] = color

        overlay = add_legend(overlay, legend_items)
        removed_only = add_legend(removed_only, legend_items)

        overlay_path = review_dir / f"{tile_tag}_threshold_overlay.png"
        removed_only_path = review_dir / f"{tile_tag}_threshold_removed_only.png"
        Image.fromarray(overlay).save(overlay_path)
        Image.fromarray(removed_only).save(removed_only_path)

        threshold_stats = []
        prev_mask = np.zeros(front_mask.shape, dtype=bool)
        for thr in thresholds:
            mask = masks_by_thr[thr]
            added = mask & (~prev_mask)
            threshold_stats.append(
                {
                    "threshold_m": float(thr),
                    "removed_pixels": int(mask.sum()),
                    "added_pixels_vs_next_larger": int(added.sum()),
                }
            )
            prev_mask = mask

        before = Image.open(row["source_before_rgb"]).convert("RGB")
        final_rgb = Image.open(outputs["final_rgb_png"]).convert("RGB")
        overlay_cells.append(
            tile_to_cell_image(
                [before, final_rgb, Image.open(overlay_path).convert("RGB")],
                [f"{tile_tag} before", "final@current", "threshold overlay"],
            )
        )
        removed_cells.append(
            tile_to_cell_image(
                [Image.open(removed_only_path).convert("RGB")],
                [f"{tile_tag} removed-only"],
            )
        )

        summary_rows.append(
            {
                "tile_tag": tile_tag,
                "azimuth_deg": float(row["azimuth_deg"]),
                "threshold_stats": threshold_stats,
                "outputs": {
                    "threshold_overlay_png": str(overlay_path),
                    "threshold_removed_only_png": str(removed_only_path),
                },
            }
        )

    overlay_sheet = review_dir / "threshold_overlay_contact_sheet.png"
    removed_sheet = review_dir / "threshold_removed_only_contact_sheet.png"
    stack_rows(overlay_cells, overlay_sheet)
    stack_rows(removed_cells, removed_sheet)

    summary = {
        "role": "zmono_occlusion_threshold_sweep_visualization",
        "develop_only": True,
        "do_not_use_as_default": True,
        "source_summary": str(args.source_summary.resolve()),
        "thresholds_descending_m": thresholds,
        "legend_semantics": "larger-threshold removed pixels are painted first; smaller-threshold removed pixels are painted later and can overwrite",
        "outputs": {
            "threshold_overlay_contact_sheet_png": str(overlay_sheet),
            "threshold_removed_only_contact_sheet_png": str(removed_sheet),
        },
        "rows": summary_rows,
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
